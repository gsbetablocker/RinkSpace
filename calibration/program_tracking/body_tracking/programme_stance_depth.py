"""Infer continuous stance from calibrated boot observations and fit supported mass depth."""
import clarabel
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d

from .programme_height_support import acceleration_controls, minima
from .programme_held_pose import ease


def stance_series(model, camera, scan, photos, actions, jumps, spins, short_holds, config):
    t=model.times
    z=scan['z']
    n=len(t)
    ix=np.arange(n)
    centres=scan['gear'][:,:,4].copy()
    scale=camera.info['metres_per_scene_unit']
    # Estimate the relative film height using each shoe's own depth and calibrated projection.
    flat=centres.copy()
    flat[:,:,2]-=z
    image,jac=camera.with_jacobian(flat/scale,ix)
    derivative=jac[:,:,:,2]/scale
    raw=photos['bounds'][:,:,4]
    reliability=photos['bound_weight'].copy()
    projected=camera.project(scan['gear'].reshape(n,12,3)/scale,ix).reshape(n,2,6,2)
    offset=projected[:,:,3:,1].max(2)-projected[:,:,4,1]
    residual=(raw-offset-image[:,:,1])/np.minimum(-10.,derivative[:,:,1])
    reliability*=np.isfinite(residual)&(abs(residual-z)<.15)&(raw>0)
    h=z+np.clip(residual-z,-.065,.065)*np.clip(reliability,0,.65)
    cost=np.minimum((h-h.min(1)[:,None])/.023,15)
    names=['left','right'];named=np.full(n,-1)
    locked=list((r['source_s'],r['foot']) for r in short_holds)
    # A measured steel fragment identifies a shoe without necessarily identifying support.
    locked.extend((r['range'],r['support']) for r in spins)
    locked.extend((r['source_s'],r['stance']) for r in actions['actions'] if r['stance'] in names)
    for (a,b),name in locked:
        g=(t>=a-1e-8)&(t<=b+1e-8)
        side=names.index(name)
        if np.any((named[g]>=0)&(named[g]!=side)):
            raise ValueError(f'Conflicting visible supports at {a}')
        named[g]=side
        cost[g,1-side]+=100
    # Switching foot has a finite cost. This prevents a one-frame side flip at a crossing.
    back=np.zeros((n,2),int)
    dist=cost[0].copy()
    for i in range(1,n):
        transition=dist[:,None]+np.array([[0,2.5],[2.5,0]])
        back[i]=transition.argmin(0)
        dist=cost[i]+transition.min(0)
    side=np.zeros(n,int);side[-1]=dist.argmin()
    for i in range(n-2,-1,-1):
        side[i]=back[i+1,side[i+1]]
    start,end=config['stance_start_end_s']
    mask=ease((t-start)/.20)*ease((end-t)/.20)
    exclusions=[(a,b,.11) for a,b in actions['ambiguous_two_foot_clearance_s']]
    exclusions.extend((r['off'][0],r['on'][1],.105) for r in [*jumps,actions['split_jump_brackets']])
    exclusions.extend(config['non_skate_support_or_brush_s'])
    for a,b,ramp in exclusions:
        mask*=ease(np.maximum(a-t,t-b)/ramp)
    one=np.eye(2)[side]
    confidence=gaussian_filter1d(one,.9,axis=0)
    # During foot transfer, the outgoing shoe can start rising before the incoming one is loaded.
    weight=confidence*mask[:,None]
    return dict(side=side,named=named,weight=weight,scope=mask,observed_height=h)


def depth_curve(packet, model, camera, scan, stance):
    t=model.times;sel=stance['side'];ix=np.arange(len(t))
    z=scan['z'][ix,sel]
    mass=scan['gear'][ix,sel,4]
    cam=camera.camera_centres(ix)*camera.info['metres_per_scene_unit']
    raw=mass-cam
    ray=raw/np.minimum(raw[:,2,None],-.3)
    ht=packet['mass_height_pts']*(float(packet['time_base'][0])/packet['time_base'][1])
    zh=packet['mass_height_position_m'];vz=packet['mass_height_velocity_m_s'];az=packet['mass_height_acceleration_m_s2']
    native=np.zeros((len(t),3));reports=[]
    for shot in dict.fromkeys(camera.shot_ids):
        valid=np.flatnonzero((camera.shot_ids==shot)&(stance['scope']>.0001)&(t>=ht[0])&(t<=ht[-1]))
        for ids in np.split(valid,np.flatnonzero(np.diff(valid)>1)+1):
            if len(ids)<27:continue
            breaks=np.unique(np.r_[t[ids[::7]],t[ids[-1]]])
            knots=np.r_[[breaks[0]]*3,breaks,[breaks[-1]]*3]
            count=len(knots)-4
            if count<=6:continue
            basis=BSpline(knots,np.eye(count)[:,3:-3],3)
            lo,hi=breaks[[0,-1]];idx=np.flatnonzero((ht>=lo-1e-8)&(ht<=hi+1e-8))
            if len(idx)<2:continue
            b,d,a=[basis(t[ids],j) for j in range(3)]
            hh=ht[idx].clip(lo,hi)
            hA=basis(hh,2)
            base=minima(acceleration_controls(zh[idx],vz[idx],az[idx[:-1]],np.diff(hh)))
            # Limit both derivatives on each calibrated subinterval. A cubic spline
            # has linear acceleration, so the support inequality also holds inside it.
            lower=np.minimum(0.,-9.797-base)
            low=np.r_[lower[0],np.maximum(lower[:-1],lower[1:]),lower[-1]]
            r=gaussian_filter1d(ray[ids,:2],8,axis=0,mode='nearest')
            norm=np.linalg.norm(r,axis=1).clip(1)
            r*=np.minimum(1,9.5/norm)[:,None]
            ar=np.linalg.norm(r,axis=1).clip(1)
            # Long-wave common depth travels with the photographed subject. Leg
            # articulation handles brief changes and the remainder of the ray.
            obs=np.vstack((b/.012,d/.18,a/(3.0/ar[:,None])))
            goal=np.r_[-np.clip(z[ids]-.001,0,.19)/.012,np.zeros(2*len(ids))]
            pp=sparse.triu(sparse.csc_matrix(obs.T@obs),format='csc')
            A=sparse.vstack((-sparse.csc_matrix(hA),sparse.csc_matrix(a*ar[:,None]),-sparse.csc_matrix(a*ar[:,None])),format='csc')
            bound=np.r_[-low,np.full(2*len(ids),7.5)]
            settings=clarabel.DefaultSettings();settings.verbose=False
            sol=clarabel.DefaultSolver(pp,-obs.T@goal,A,bound,[clarabel.NonnegativeConeT(len(bound))],settings).solve()
            if str(sol.status) not in ('Solved','AlmostSolved'):raise ValueError(str(sol.status))
            x=np.asarray(sol.x)
            change=b@x
            r3=np.column_stack((r,np.ones(len(ids))))
            native[ids]=change[:,None]*r3
            packet['mass_plane_position_m'][ids]+=native[ids,:2]
            packet['mass_plane_velocity_m_s'][ids]+=(d@x)[:,None]*r+change[:,None]*np.gradient(r,t[ids],axis=0)
            zh[idx]+=basis(hh)@x;vz[idx]+=basis(hh,1)@x
            da=hA@x;az[idx[:-1]]+=np.column_stack((da[:-1],da[1:]))
            reports.append(dict(source_s=[float(lo),float(hi)],shift_z_m=float(change.min()),shift_xy_m=float(np.linalg.norm(native[ids,:2],axis=1).max())))
    return native,reports


def fit_flight_mass(packet, times, interval, joins):
    """Fit a local ballistic COM, joining position, velocity and acceleration outside the jump."""
    lo,hi=joins
    off,on=interval
    native=np.flatnonzero((times>=lo-1.e-8)&(times<=hi+1.e-8))
    ht=packet['mass_height_pts']*float(packet['time_base'][0])/packet['time_base'][1]
    z_id=np.flatnonzero((ht>=lo-1.e-8)&(ht<=hi+1.e-8))
    z=packet['mass_height_position_m'];vz=packet['mass_height_velocity_m_s'];az=packet['mass_height_acceleration_m_s2']
    xy=packet['mass_plane_position_m'];vxy=packet['mass_plane_velocity_m_s']
    from scipy.interpolate import CubicHermiteSpline
    old_plane=CubicHermiteSpline(times,xy,vxy)
    breaks=np.unique(np.round(np.r_[np.arange(lo,off,.06),off,on,np.arange(on+.06,hi,.06),hi],8))
    knots=np.r_[[lo]*3,breaks,[hi]*3]
    count=len(knots)-4
    curve=BSpline(knots,np.eye(count),3)
    settings=clarabel.DefaultSettings();settings.verbose=False
    for axis in range(3):
        vertical=axis==2
        ts=ht[z_id] if vertical else times[native]
        ids=z_id if vertical else native
        pos=z[ids] if vertical else xy[ids,axis]
        vel=vz[ids] if vertical else vxy[ids,axis]
        sides=[az[z_id[0]-1,1],az[z_id[-1],0]] if vertical else old_plane([lo,hi],2)[:,axis]
        b,d,a=[curve(ts,k) for k in range(3)]
        obs=np.vstack((b/.003,d/.18,a*.11))
        goal=np.r_[pos/.003,vel/.18,np.zeros(len(ts))]
        equality=np.vstack((curve([lo,hi]),curve([lo,hi],1),curve([lo,hi],2),curve([off,on],2)))
        rhs=np.r_[pos[[0,-1]],vel[[0,-1]],sides,[-9.80665 if vertical else 0.]*2]
        inequality=curve(breaks[1:-1],2)
        maxax=max(45.,np.max(np.abs(sides))+1.) if vertical else max(15.,np.max(np.abs(sides))+1.)
        lower=-9.80665 if vertical else -maxax
        A=sparse.csc_matrix(np.vstack((equality,inequality,-inequality)));lim=np.r_[rhs,np.full(len(inequality),maxax),np.full(len(inequality),-lower)]
        solver=clarabel.DefaultSolver(sparse.triu(sparse.csc_matrix(obs.T@obs),format='csc'),-obs.T@goal,A,lim,[clarabel.ZeroConeT(len(rhs)),clarabel.NonnegativeConeT(2*len(inequality))],settings)
        sol=solver.solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise ValueError('Jump mass '+str(sol.status))
        x=np.asarray(sol.x)
        if vertical:
            z[ids]=b@x;vz[ids]=d@x;acc=a@x;az[ids[:-1]]=np.column_stack((acc[:-1],acc[1:]))
        else:
            xy[ids,axis]=b@x;vxy[ids,axis]=d@x

