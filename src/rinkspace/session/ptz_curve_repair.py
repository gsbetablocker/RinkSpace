"""End and gap modes of a continuous, native-clock PTZ spline."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.ndimage import median_filter
from scipy.sparse.linalg import spsolve

from ..review.ptz_inputs import require
from ..review.ptz_optics_limits import tidy_padding


def spline_basis(cam,t):
    x=(np.asarray(t)-cam.first)/cam.dt
    n=len(cam.ctrl)
    require(x.min()>=1.-1.e-9 and x.max()<=n-2+1.e-9,"outside PTZ knots")
    return BSpline.design_matrix(np.clip(x,1.,n-2.),np.arange(-2,n+2),3)


def natural_controls(cam):
    """Minimum knot second differences at fixed native exposure centres.

    Inactive padding, cut endpoints and gaps in the supplied local exposure
    ledger must not determine an unobserved excursion between two frames.
    """
    cam=tidy_padding(cam)
    a=cam.ctrl
    t=cam.time
    require(np.all(np.diff(t)>0),"non-increasing local clock")
    if len(t)<2:return cam
    n=len(a)
    T=spline_basis(cam,t)
    require(len(t)<=n-2,"not a per-exposure spline")
    D=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csr")
    H=D.T@D
    K=sparse.bmat([[H,T.T],[T,None]],format="csc")
    rhs=np.zeros((len(t),3))
    delta=spsolve(K,np.vstack((-H@a,rhs)))[:n]
    ctrl=a+delta
    require(np.isfinite(ctrl).all() and abs(T@delta-rhs).max()<1e-10,"PTZ centre drift")
    return tidy_padding(replace(cam,ctrl=ctrl))


def bisect(cam):
    """Exact uniform cubic subdivision on the original support."""
    a=cam.ctrl
    x=np.empty((2*len(a)-1,a.shape[1]))
    x[1::2]=(a[1:]+a[:-1])*.5
    x[2:-2:2]=(a[:-2]+6*a[1:-1]+a[2:])/8
    x[[0,-1]]=a[[0,-1]]
    return replace(cam,ctrl=x,dt=cam.dt*.5)


def departures(cam, *, source_stride=None):
    """Flag unusually large changes for a *separate* test against measured background motion."""
    y=spline_basis(cam,cam.time)@cam.ctrl
    # Subdivision changes knot spacing without changing the cadence of the source.
    stride = np.diff(cam.time)/cam.dt if source_stride is None else np.asarray(source_stride)
    require(stride.shape==(len(cam.time)-1,) and np.isfinite(stride).all() and
            (stride>0).all(),"invalid motion interval")
    stride = stride[:,None]
    step=np.diff(y,axis=0)/stride
    # Pad with the interior so a jump on the last exposure is still testable.
    ref=median_filter(step,size=(9,1),mode="mirror")
    fx=np.exp(.5*(y[1:,2]+y[:-1,2]))
    scale=np.c_[fx,fx,np.full(len(fx),960.)]
    speed=np.linalg.norm(ref*scale,axis=1)
    delta=np.linalg.norm((step-ref)*scale,axis=1)
    possible=(delta>np.maximum(3.,.40*speed)) & (stride[:,0]<1.1)
    return possible,(step-ref)*stride,delta,speed


def measured_frame(curve,f,frame,xyz):
    """Projection with the local derivative of a constant PTZ perturbation."""
    def uv(cam):
        p=cam.project(f.core,frame,xyz)
        require(not p["status"].any(),"transition projection failure")
        return p["uv"]
    y=uv(curve)
    jac=np.stack([(uv(replace(curve,ctrl=curve.ctrl+d))-y)*1.e6 for d in np.eye(3)*1.e-6],axis=2)
    return y,jac


def tracks(a):
    """Spatially balanced forward/backward inliers, retaining their original endpoints."""
    rows=a["capture"]
    z=rows[rows[:,9]>0]
    i=z[:,0].astype(int)
    live=(a["velocity"][i,4]>=20)&(a["velocity"][i,5]>=3)
    z,i=z[live],i[live]
    key=i*24+(z[:,1]//320).astype(int)+(z[:,2]//270).astype(int)*6
    reliability=1./(1.+(z[:,5]/.65)**2)
    count=np.bincount(key,reliability,minlength=len(a["stride"])*24)
    total=np.minimum(count,3.).reshape(-1,24).sum(1)
    return i,z[:,1:5],reliability/np.maximum(3.,count[key])*3./np.maximum(total[i],1.)


def local_basis(cam,active,weight,frame):
    """Pose corrections in pixels at measured centres with an exact map to uniform knots.

    Away from the selected range the correction vanishes at all frame
    centres. Across a measured image jump it can change in a single
    interval. The cubic ramp never changes an exposure timestamp.
    """
    n=len(cam.time)
    used=np.zeros(n,bool)
    used[frame]=True
    take=np.flatnonzero(used)
    eye=sparse.eye(n,format="csr")[:,take]
    jump=np.where(active,.06,1.)
    jump=np.where(used[:-1]&used[1:],jump,4.)
    D=eye[1:]-eye[:-1]
    smooth=sparse.vstack([eye/7.,sparse.diags(jump)@D*weight,
               sparse.diags(np.minimum(jump[1:],jump[:-1]))@(D[1:]-D[:-1])*weight],format="csr")
    return take,sparse.kron(smooth,sparse.eye(3),format="csr")


def intervals(cam,subdivisions=32):
    """Motion in local pixel equivalents, with cubic bounds for unsampled times.

    For every native interval split the spline at *all* interior knots. The
    convex hull of four Bezier points bounds displacement from the straight
    time chord as well as sideways departure from the geometric chord. The
    three velocity control points similarly bound speed and reverse travel.
    """
    span=np.diff(cam.time)
    require(subdivisions>=4 and len(cam.time)>=2 and np.all(span>=0) and np.any(span>0),"motion bounds clock")
    if np.any(span==0):
        live=span>0
        take=np.r_[True,live]
        unique=intervals(replace(cam,pts=cam.pts[take],time=cam.time[take]),subdivisions)
        result={}
        for k,v in unique.items():
            result[k]=np.zeros(len(span))
            result[k][live]=v
        return result
    n=len(cam.ctrl)
    x=(cam.time-cam.first)/cam.dt
    require(x[0]>=1.-1.e-9 and x[-1]<=n-2+1.e-9,"motion bounds support")
    x=x.clip(1.,n-2.)
    sp=BSpline(np.arange(-2,n+2),tidy_padding(cam).ctrl,3,extrapolate=False)
    y=sp(x)
    fx=np.exp(.5*(y[1:,2]+y[:-1,2]))
    scale=np.c_[fx,fx,np.full(len(fx),960.)]
    chord=np.diff(y,axis=0)*scale
    length=np.linalg.norm(chord,axis=1)
    direction=chord/np.maximum(length,1.e-12)[:,None]
    t=np.linspace(0.,1.,subdivisions+1)
    u=(1.-t)*x[:-1,None]+t*x[1:,None]
    pos=(sp(np.clip(u,x[0],x[-1]))-y[:-1,None])*scale[:,None]
    linear=pos-t[:,None]*chord[:,None]
    travel=np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(1)
    result=dict(chord=length,extra=np.maximum(0.,travel-length),
                sampled=np.linalg.norm(linear,axis=2).max(1))
    knot=np.arange(int(np.floor(x[0]))+1,int(np.ceil(x[-1])),dtype=float)
    cuts=np.unique(np.r_[x,knot])
    lo,hi=cuts[:-1],cuts[1:]
    idx=np.searchsorted(x,lo,side="right")-1
    span=np.diff(x)[idx]
    interval=(hi-lo)[:,None]
    a=(sp(lo)-y[idx])*scale[idx]
    b=(sp(hi)-y[idx])*scale[idx]
    left=sp(lo,nu=1)*scale[idx]
    right=sp(hi,nu=1)*scale[idx]
    points=np.stack([a,a+left*interval/3.,b-right*interval/3.,b],axis=1)
    clock=((lo-x[idx])[:,None]+(hi-lo)[:,None]*np.arange(4)/3.)/span[:,None]
    delta=points-clock[:,:,None]*chord[idx,None]
    side=delta-np.sum(delta*direction[idx,None],axis=2)[:,:,None]*direction[idx,None]
    result.update(side_bound=np.zeros(len(length)),error_bound=np.zeros(len(length)),
                  speed_bound=np.zeros(len(length)),reverse_bound=np.zeros(len(length)))
    np.maximum.at(result["side_bound"],idx,np.linalg.norm(side,axis=2).max(1))
    np.maximum.at(result["error_bound"],idx,np.linalg.norm(delta,axis=2).max(1))
    # The centre velocity control can be obtained without division by a
    # tiny partial knot interval, even for exposure centres exactly on a knot.
    middle=2.*sp((lo+hi)*.5,nu=1)*scale[idx]-.5*(left+right)
    velocity=np.stack([left,middle,right],axis=1)*span[:,None,None]
    np.maximum.at(result["speed_bound"],idx,np.linalg.norm(velocity,axis=2).max(1))
    np.maximum.at(result["reverse_bound"],idx,(-velocity*direction[idx,None]).sum(2).max(1))
    require(all(np.isfinite(v).all() for v in result.values()) and
            np.all(result["sampled"]<=result["error_bound"]+1.e-6),"invalid cubic enclosure")
    return result


def cadence(cam,rec, *, source_stride=None):
    """Select displacement surges also visible in the independent background tracks."""
    possible,d,_,_=departures(cam) if source_stride is None else departures(cam,source_stride=source_stride)
    p=rec["velocity"][:,:4]
    ref=rec["ref"]
    ratio=np.sum(p*ref,axis=1)/np.maximum(1.e-9,np.sum(ref*ref,axis=1))
    off_axis=np.linalg.norm(p-ratio[:,None]*ref,axis=1)
    corroborated=possible&rec["observed"]&rec["possible"]
    parallel=(ratio>1.45)&(ratio<3.75)&(off_axis<np.maximum(3.,np.linalg.norm(p,axis=1)*.15))
    return corroborated&parallel,d,ratio


def centre_basis(cam,take,jump):
    """Map centre perturbations to minimum-bending uniform cubic controls."""
    n=len(cam.ctrl)
    t=cam.time
    T=spline_basis(cam,t)
    D=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csr")
    K=sparse.bmat([[D.T@D,T.T],[T,None]],format="csc")
    rhs=np.zeros((n+len(t),len(take)+len(jump)))
    rhs[n+take,np.arange(len(take))]=1.
    rhs[n:,len(take):]=(np.arange(len(t))[:,None]>jump[None])
    B=spsolve(K,rhs)[:n].reshape(n,-1)
    require(abs(T@B-rhs[n:]).max()<1.e-9,"unconstrained temporal basis")
    return B



def hold_basis(cam,controls,hold):
    """Suppress a backtrack across a verified held exposure.

    Constrain the cubic controls around both centres to the two measured
    centre values and blend to the adjacent chords. This is a linear map,
    so it applies to both a trajectory and its correction basis.
    """
    if not hold.any():return controls
    t=cam.time
    y=spline_basis(cam,t)@controls
    theta=cam.first+cam.dt*np.arange(len(controls))
    result=controls.copy()
    selected=np.zeros(len(t),bool)
    selected[:-1]|=hold
    selected[1:]|=hold
    for i in np.flatnonzero(selected):
        use=abs(theta-t[i])<=cam.dt*(1.+1.e-8)
        result[use]=y[i]
    for i in np.flatnonzero(selected[:-1]|selected[1:]):
        near=(theta>t[i]+cam.dt*(1.+1.e-8))&(theta<t[i+1]-cam.dt*(1.+1.e-8))
        tau=(theta[near]-t[i])/(t[i+1]-t[i])
        secant=y[i]+tau[:,None]*(y[i+1]-y[i])
        mix=np.where(hold[i],1.,np.minimum(1.,(1.-tau if selected[i] else tau)*3.))
        result[near]+=mix[:,None]*(secant-result[near])
    require(abs(spline_basis(cam,t)@result-y).max()<1.e-9,"hold changed centres")
    return result


def plateaus(rec):
    zero=np.linalg.norm(rec["velocity"][:,:4],axis=1)<.35
    moving=np.linalg.norm(rec["ref"],axis=1)>3.
    return rec["possible"]&rec["observed"]&zero&moving


def row_model(cam,take,steps,d,order,min_width,hold):
    """Solve changes at native centres, plus a bounded within-gap ramp.

    The ramp has exactly zero value at every centre after the interpolated
    step is subtracted. Its coefficient is estimated from measured rows.
    """
    require(order in (2,3,4) and 0.<min_width<.5,"temporal shape")
    jump=np.flatnonzero(steps)
    y=spline_basis(cam,cam.time)@cam.ctrl
    fx=np.exp(y[take,2])
    scale=np.c_[fx,fx,np.full(len(fx),960.)]
    base=natural_controls(cam)
    controls=centre_basis(cam,take,jump)
    if len(jump) or hold.any():
        tmp=replace(cam,ctrl=controls)
        for _ in range(order):
            tmp=bisect(tmp)
            base=bisect(base)
        t=base.first+np.arange(len(base.ctrl))*base.dt
        controls=tmp.ctrl
        for j,i in enumerate(jump):
            half=(cam.time[i+1]-cam.time[i])*.5
            width=np.clip(half-abs(cam.rig[37])*.5,max(base.dt,2.*min_width*half),half-base.dt)
            ramp=(t-(cam.time[i]+half))/(2*width)+.5
            controls[:,len(take)+j]=ramp.clip(0.,1.)-controls[:,len(take)+j]
    if hold.any():
        base=replace(base,ctrl=hold_basis(base,base.ctrl,hold))
        controls=hold_basis(base,controls,hold)
    n=3*len(take)
    def curve(state):
        diff=controls[:,:len(take)]@(state[:n].reshape(-1,3)/scale)
        diff+=controls[:,len(take):]@(state[n:,None]*d[jump])
        return replace(base,ctrl=base.ctrl+diff)

    def effect(frame,uv,J):
        # The projection differentiates the implicit rolling row. Multiplying
        # by the spline value at that same row gives the knot derivative.
        time=base.time[frame]+(uv[:,1]/1079.-.5)*base.rig[37]
        values=spline_basis(base,time)@controls
        M=values[:,:len(take),None]/scale
        out=J[:,:,None,:]*M[:,None]
        area=(J@d[jump].T)*values[:,None,len(take):]
        return np.concatenate([out.reshape(len(frame),2,n),area],axis=2)
    return curve,effect,scale


def endpoint_seed(cam,rec,take,scale,d,active,hold):
    """Correct a spurious end velocity only on corroborated, steady motion.

    An unconstrained outer knot can give an implausible last centre even
    though it passes through a narrow strip of visible rows. Initialize
    that centre with the adjacent trend if measured background motion
    independently agrees across the boundary. Interior centres, actual
    displacement jumps and repeated frames are left alone.
    """
    x=np.zeros_like(scale)
    if len(active)<4:return x
    v=rec["velocity"]
    live=(v[:,4]>=20)&(v[:,5]>=3)
    stable=np.linalg.norm(v[:,:4]/rec["stride"][:,None]-rec["ref"],axis=1)<3.5
    ok=live&stable&~active&~hold&~rec["observed"]
    for k,i,sign in ((0,0,1.),(len(active)-1,-1,-1.)):
        if not ok[k] or not np.isclose(rec["stride"][k],1.):continue
        require(take[i]==(0 if i==0 else len(cam.time)-1),"missing endpoint")
        offset=sign*d[k]*scale[i]
        if 6.<np.linalg.norm(offset)<165.:x[i]=offset
    return x


def joint_rows(cam,b,station,rec,*,flow=210.,smooth=1.3,order=3,iterations=4,min_width=.23,guard=1.,speed=.04,edges=False,free_ray=False):
    """Use the same row-dependent PTZ for measured materials and two-frame motion.

    Only verified jump intervals have a shape parameter. Other knot choices
    are fixed by the centre times and the minimum second-difference extension.
    """
    from scipy.optimize import lsq_linear
    from .ptz_line_fit import station_locations
    from .ptz_resection import navigation_xyz
    require(np.array_equal(cam.pts,rec["pts"]) and len(cam.time)>1 and np.all(np.diff(cam.time)>0),
            "invalid timing input")
    require(flow>=0. and smooth>=0. and guard>=0. and speed>=0. and iterations>0,"invalid row options")
    active,d,_=cadence(cam,rec)
    jump=np.flatnonzero(active)
    checked=rec["checked"]
    require(np.all(checked>=0) and np.all(checked<len(active)) and np.all(np.diff(checked)>0)
            and np.isin(np.flatnonzero(active),checked).all(),"bad transition addresses")
    hold=plateaus(rec)
    zero=np.zeros((len(cam.time),3))
    strength=np.zeros(len(active))
    if not len(checked):return tidy_padding(cam),dict(held=hold,jumps=active,strength=strength,correction=zero,edge_seed=zero)
    take,L=local_basis(cam,active,smooth,np.r_[checked,checked+1])
    curve,effect,scale=row_model(cam,take,active,d,order,min_width,hold)
    a=b.a
    ids=np.flatnonzero(np.isin(a["frame"],take))
    fr=a["frame"][ids]
    fixed=a["fixed"][ids]
    wt=a["weight"][ids]
    normal=b.normal[ids]
    xyz=station_locations(b.f,a["path"][ids],station[ids])
    i,uv,mass=tracks(rec)
    boundary=3*len(take)
    size=boundary+len(jump)
    lower=np.r_[np.full(boundary,-6.),np.zeros(len(jump))]
    upper=np.r_[np.full(boundary,6.),np.ones(len(jump))]
    seed=zero.copy()
    centre=np.zeros(size)
    if edges:
        x=endpoint_seed(cam,rec,take,scale,d,active,hold)
        seed[take]=x/scale
        centre[:boundary]=x.ravel()
        end=(take==0)|(take==len(cam.time)-1)
        radius=np.repeat(np.where(end,10.,6.),3)
        lower[:boundary]=np.minimum(-radius,x.ravel()-radius)
        upper[:boundary]=np.maximum(radius,x.ravel()+radius)
    state=centre.copy()
    h=np.zeros((size,size))
    h[:boundary,:boundary]=(L.T@L).toarray()
    # The smoothest curve needs no warped within-interval velocity. Pay a
    # cost for departing from it even on a confirmed acquisition jump.
    amplitude=np.linalg.norm(d[jump]*scale[np.searchsorted(take,jump)],axis=1)
    h[boundary:,boundary:]=np.diag((1.+speed*amplitude)**2)
    def projected(x,v):
        y=x-v
        y[~fixed]=normal[~fixed]*np.sum(y[~fixed]*normal[~fixed],axis=1)[:,None]
        return y
    if len(ids):
        origin=projected(measured_frame(cam,b.f,fr,xyz)[0],a["uv"][ids])
        tolerance=np.linalg.norm(origin,axis=1)+.25
    for _ in range(iterations):
        trial=curve(state)
        H=h.copy()
        g=H@(state-centre)
        def add(J,e,w):
            A=J.reshape(-1,size)
            M=(A*np.repeat(w,2)[:,None]).T
            H[:]+=M@A
            g[:]+=M@e.ravel()
        if len(ids):
            pos,local=measured_frame(trial,b.f,fr,xyz)
            diff=projected(pos,a["uv"][ids])
            J=effect(fr,pos,local)
            v=normal[~fixed]
            J[~fixed]=v[:,:,None]*np.einsum("ni,nij->nj",v,J[~fixed])[:,None,:]
            mag=np.linalg.norm(diff,axis=1)
            robust=wt**2/np.hypot(1.,wt*mag/(1.75*np.sqrt(1.+fixed)))
            add(J,diff,robust)
            if guard:
                occupied=mag>tolerance
                add(J[occupied],diff[occupied]*(1.-tolerance[occupied]/mag[occupied])[:,None],
                    guard*robust[occupied])
        if len(i):
            pose=trial.pose(b.f.core,trial.time[i]+trial.rig[37]*(uv[:,1]/1079.-.5))
            world=navigation_xyz(b.f.board,pose,uv[:,:2],free_ray=free_ray)
            pos,local=measured_frame(trial,b.f,np.r_[i,i+1],np.tile(world,(2,1)))
            U,V=np.split(effect(np.r_[i,i+1],pos,local),2)
            start,stop=np.split(pos,2)
            err=(stop-start)-(uv[:,2:]-uv[:,:2])
            robust=flow*mass/np.hypot(1.,np.linalg.norm(err,axis=1)/1.2)
            add(V-U,err,robust)
        R=np.linalg.cholesky((H+H.T)*.5).T
        result=lsq_linear(R,R@state-np.linalg.solve(R.T,g),bounds=(lower,upper),method="bvls")
        require(result.success and np.isfinite(result.x).all(),"invalid row solve")
        delta=result.x-state
        state+=.95*delta
        if abs(delta).max()<.005:break
    offsets=zero.copy()
    offsets[take]=state[:boundary].reshape(-1,3)/scale
    strength[jump]=state[boundary:]
    final=tidy_padding(curve(state))
    err=spline_basis(final,cam.time)@final.ctrl-spline_basis(cam,cam.time)@cam.ctrl-offsets
    require(abs(err).max()<1.e-9,"rolling correction missed centres")
    return final,dict(held=hold,jumps=active,correction=offsets,strength=strength,edge_seed=seed)


def drift_system(c,coarse,field,record,*,weight=.36,free_ray=False):
    """All motion links in a shot, in the original coarse knot basis.

    Balance the cells of each native pair first. Estimate its coherent PTZ
    component before attenuating outliers so an actual camera movement
    does not get penalized for being large. The track is relative only.
    """
    from .ptz_resection import flow_error,blocks
    from .ptz_bundle import relative_motion

    i,uv,mass=tracks(record)
    require(np.array_equal(record["pts"],c.pts) and np.array_equal(record["checked"],np.arange(len(c.pts)-1))
            and np.array_equal(c.time,coarse.time) and np.array_equal(coarse.rig,c.rig) and
            (record["visible"][i]).all() and weight>0.,"inconsistent continuous motion")
    c0=tidy_padding(coarse)
    f=np.exp(c0.ctrl[:,2])
    mag=np.c_[f,f,np.full(len(f),960.)]
    n=len(f)*3
    S=sparse.diags(1./mag.ravel(),format="csr")
    H=sparse.csr_matrix((n,n))
    g=np.zeros(n)
    ntime=len(c.time)-1
    focal=np.exp((spline_basis(c,c.time)@c.ctrl)[:,2])
    start=np.searchsorted(i,np.arange(0,ntime,64))
    for lo,hi in zip(start,np.r_[start[1:],len(i)]):
        if hi<=lo:continue
        j=i[lo:hi]
        pairs=uv[lo:hi]
        y,J,ok=flow_error(field,c,j,pairs,free_ray=free_ray)
        require(ok.all() and np.isfinite(y).all(),"incorrect background projection")
        v=J/np.column_stack([focal[j],focal[j],np.full(len(j),960.)])[:,None]
        robust=np.ones(len(j))
        for _ in range(3):
            h,r=blocks(ntime,j,v,y,robust)
            pose=np.linalg.solve(h+np.eye(3)*.01,r[...,None])[:,:,0]
            err=y-np.einsum("nij,nj->ni",v,pose[j])
            robust=1./(1.+np.sum(err**2,1)/weight**2)
        w=np.sqrt(mass[lo:hi]*robust)
        A=relative_motion(c0,j,pairs,J*w[:,None,None])@S
        H+=A.T@A
        g+=A.T@(y*w[:,None]).ravel()
    return H,g,mag


def bounded_drift(H,g,limits,*,steps=10):
    """Convex, two-sided excess penalties on measured screen distances.

    Active constraints are reevaluated after each solve. The exact directional
    derivative includes constraints newly crossed by a candidate step.
    """
    from scipy.optimize import brentq
    x=spsolve(H.tocsc(),-g)
    if not limits:return x
    A=sparse.vstack([a[0] for a in limits],format="csr")
    e,cap,mass=[np.concatenate(v) for v in zip(*(a[1:] for a in limits))]
    require(np.isfinite(e).all() and np.isfinite(cap).all() and (cap>=0).all() and
            np.isfinite(mass).all() and (mass>=0).all(),"invalid motion limits")
    for _ in range(steps):
        r=e+A@x
        mask=abs(r)>cap
        B=A[mask]
        y=r[mask]-np.sign(r[mask])*cap[mask]
        grad=H@x+g
        v=grad+B.T@(y*mass[mask])
        if np.max(abs(v))<1.e-9:break
        D=H+B.T.multiply(mass[mask])@B
        dx=spsolve(D.tocsc(),-v)
        dy=A@dx
        use=(mask|(abs(r+dy)>cap))&(mass>0)
        lo,hi,c,w=r[use],dy[use],cap[use],mass[use]
        linear=grad@dx
        quadratic=dx@(H@dx)
        def derivative(t):
            u=lo+t*hi
            return linear+t*quadratic+(w*hi)@(u-np.clip(u,-c,c))
        if derivative(0.)>=-1.e-14:break
        t=1. if derivative(1.)<=0. else brentq(derivative,0.,1.)
        x+=dx*t
        if np.max(abs(dx))*t<1.e-6:break
    return x


def apply_drift(cam,coarse,system,held,*,anchor=.045,bend=.008,limits=None):
    """Smooth the residual relative to the image. Preserve the measured row times."""
    H,g,mag=system
    n=len(mag)
    require(anchor>0. and bend>=0. and H.shape==(3*n,3*n),"invalid motion regularization")
    D=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csr")
    P=sparse.kron(anchor*sparse.eye(n)+bend*(D.T@D),sparse.eye(3),format="csr")
    x=bounded_drift(H+P,g,limits)
    require(np.isfinite(x).all(),"singular motion correction")
    delta=replace(coarse,ctrl=x.reshape(-1,3)/mag)
    require(coarse.first==cam.first and 1<=delta.dt/cam.dt<=16.,"unexpected correction knots")
    while delta.dt>cam.dt*(1.+1.e-7):
        delta=bisect(delta)
    require(delta.ctrl.shape==cam.ctrl.shape and delta.dt==cam.dt and delta.first==cam.first,
            "nonuniform motion basis")
    correction=hold_basis(cam,delta.ctrl,held)
    return tidy_padding(replace(cam,ctrl=cam.ctrl+correction)),x.reshape(-1,3)


def absolute_rows(cam,coarse,field,mag,materials):
    """Linearize exposure landmarks on the continuous correction knots.

    Evaluate the full physical camera at the measured station. A constant
    pose perturbation gives its local rolling-shutter response. Distribute
    this response at the predicted row's own time, not the frame centre.
    """
    require(np.array_equal(cam.pts,coarse.pts) and np.array_equal(cam.time,coarse.time)
            and np.array_equal(cam.rig,coarse.rig) and mag.shape==coarse.ctrl.shape
            and np.isfinite(mag).all() and (mag>0.).all(),"inconsistent absolute motion chart")
    S=sparse.diags(1./mag.ravel(),format="csr")
    for name,z in materials:
        count=len(z["frame"])
        if not count:continue
        def linear(frame):
            pos,J=measured_frame(cam,field,frame,z["xyz"])
            B=np.einsum("ij,ijk->ik",z["n"],J)
            jac=sparse.bsr_matrix((B[:,None,:],np.arange(count),np.arange(count+1)),shape=(count,3*count))
            times=cam.time[frame]+cam.rig[37]*(pos[:,1]/1079.-.5)
            return pos,jac.tocsr()@sparse.kron(spline_basis(coarse,times),sparse.eye(3),format="csr")@S
        frame=z["frame"]
        pos,A=linear(frame)
        if z.get("relative",False):
            # Both endpoints use their own row time and local lens Jacobian.
            require(((frame>=0)&(frame<len(cam.pts)-1)).all(),"missing endpoint for landmark pair")
            nxt,D=linear(frame+1)
            pos,A=nxt-pos,D-A
        error=np.sum((pos-z["uv"])*z["n"],axis=1)
        require(np.isfinite(error).all() and np.isfinite(A.data).all() and np.isfinite(z["base"]).all()
                and (z["mass"]>0.).all(),"incomplete motion landmarks")
        yield name,A,error,z["mass"],z["base"]


def anchor_motion(system,rows,weights,*,width=2.,guard=1.,margin=.45):
    """Balance physical, visible boundaries against temporal drift.

    Linearize once per outer pose update. The active guard is based on
    the pre-correction disagreement, so it never selects the best fit from
    the final camera. A saturated residual has bounded influence.
    """
    H,g,mag=system
    require(width>0 and guard>=0 and margin>=0 and weights and min(weights.values())>=0.
            and np.isfinite(list(weights.values())).all(),"invalid absolute motion weights")
    for name,A,error,mass,reference in rows:
        w=mass*weights[name]/(1.+(error/width)**2)
        # Extra reliability where a previous fit at this same address
        # was closer and the new spatial solve has visibly moved away.
        penalty=np.maximum(0.,abs(error)-abs(reference)-margin)
        w*=1.+guard*np.minimum(1.,penalty/width)
        H=H+A.T.multiply(w)@A
        g=g+A.T@(error*w)
    return H,g,mag


def constrain_drift(system,rows,landmarks,bounds):
    """Cap growth using direct evidence at its original time and normal.

    The reference is fixed before solving the new trajectory. A poorly
    explained border cannot acquire arbitrary influence through this term.
    """
    limits=[]
    def stream():
        for name,J,e,mass,reference in rows:
            if name in bounds:
                floor,allowance,weight=bounds[name]
                require(min(floor,allowance,weight)>=0. and np.isfinite(bounds[name]).all(),"invalid motion bound")
                cap=np.maximum(floor,abs(reference)+allowance)
                rel=1./(1.+(np.maximum(0.,abs(e)-cap)/3.)**2)
                limits.append((J,e,cap,mass*weight*rel))
            yield name,J,e,mass,reference
    require(set(bounds)<=set(landmarks["weights"]),"unknown motion constraint")
    return anchor_motion(system,stream(),**landmarks),limits


def drift(cam,coarse,field,record,held,*,anchor,bend,weight,free_ray=False,materials=None,landmarks=None,bounds=None):
    """A single relative-motion solve across every window boundary of a shot."""
    system=drift_system(cam,coarse,field,record,weight=weight,free_ray=free_ray)
    require((materials is None)==(landmarks is None),"absolute landmark source required")
    require(landmarks is not None or not bounds,"motion limits require original readings")
    limits=[]
    if landmarks is not None:
        rows=absolute_rows(cam,coarse,field,system[2],materials)
        system,limits=constrain_drift(system,rows,landmarks,bounds or {})
    return apply_drift(cam,coarse,system,held,anchor=anchor,bend=bend,limits=limits)


def exposure_times(source,repeats):
    """Preserve inter-exposure gaps while identifying presentations of the same exposure."""
    require(repeats.shape==(len(source)-1,) and repeats.dtype==np.bool_ and
            np.all(np.diff(source)>0) and not np.all(repeats),"invalid display timeline")
    live=np.r_[True,~repeats]
    elapsed=np.cumsum(np.r_[0.,np.where(repeats,np.diff(source),0.)])
    t=(source-elapsed)[live]
    require(np.all(np.diff(t)>0),"non-monotone exposure clock")
    return t[np.cumsum(live)-1]


def exposure_chart(c,coarse,repeats):
    """Collapse confirmed repeat times, retaining every input PTS and observation.

    The original continuous clock may already span multi-frame gaps. Remove
    only the extra step attached to a repeat. A new minimum-bending cubic
    interpolates the fitted poses (mean at the repeated exposure).
    """
    require(repeats.shape==(len(c.pts)-1,) and repeats.dtype==np.bool_ and
            np.array_equal(c.pts,coarse.pts) and np.array_equal(c.time,coarse.time)
            and np.all(np.diff(c.time)>0),"invalid exposure chart")
    if not repeats.any():return c
    live=np.r_[True,~repeats]
    index=np.cumsum(live)-1
    require(live.sum()>1,"no independent transitions")
    t=exposure_times(c.time,repeats)[live]
    y=spline_basis(c,c.time)@c.ctrl
    observed=np.zeros((len(t),3))
    np.add.at(observed,index,y)
    observed/=np.bincount(index)[:,None]
    n=len(coarse.ctrl)
    A=spline_basis(coarse,t)
    D=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csr")
    # Subtract the mean before solving to avoid precision loss in the zoom coordinate.
    offset=observed.mean(axis=0)
    K=sparse.bmat([[D.T@D,A.T],[A,None]],format="csc")
    ctrl=spsolve(K,np.vstack([np.zeros((n,3)),observed-offset]))[:n]+offset
    fitted=tidy_padding(replace(coarse,ctrl=ctrl,time=t[index]))
    require(np.allclose(A@fitted.ctrl,observed,rtol=0,atol=1.e-10) and
            np.array_equal(np.diff(fitted.time)==0,repeats),"repeat correction lost exposure centres")
    return fitted


def exposure_rows(cam,b,station,rec,repeats,**options):
    """Fit the independent exposures without dropping either set of raw material rows."""
    from types import SimpleNamespace
    if not repeats.any():
        out,info=joint_rows(cam,b,station,rec,**options)
        return out,info,cam
    require(np.all(~repeats|plateaus(rec)),"unverified duplicate exposure")
    live=np.r_[True,~repeats]
    slot=np.cumsum(live)-1
    start=exposure_chart(cam,cam,repeats)
    source=replace(start,pts=start.pts[live],time=start.time[live])
    # Both copies contribute all their pixels. Their motion link has no
    # independent time baseline and remains in the full verification table.
    frame=slot[b.a["frame"]]
    material=SimpleNamespace(a=dict(b.a,frame=frame),normal=b.normal,f=b.f)
    take=~repeats
    packet={k:rec[k][take] for k in ("velocity","stride","ref","observed","possible")}
    links=rec["capture"]
    a=links[:,0].astype(int)
    paired=links[take[a]].copy()
    paired[:,0]=slot[paired[:,0].astype(int)]
    checked=rec["checked"]
    packet.update(pts=source.pts,capture=paired,checked=slot[checked[take[checked]]])
    result,info=joint_rows(source,material,station,packet,**options)
    for key in ("edge_seed","correction"):info[key]=info[key][slot]
    for key in ("held","jumps","strength"):
        values=info[key]
        info[key]=np.zeros(len(take),values.dtype)
        info[key][take]=values
    info["held"]|=repeats
    return replace(result,pts=cam.pts,time=start.time),info,start


def reconstruction_tracks(i, pairs, cam):
    """Build the same transition evidence from native navigation inliers.

    A similarity at image centre separates translation, roll and scale. Do
    not classify a change of cadence from the fitted PTZ alone.
    """
    from ..review.ptz_line_native import step_support

    stride = np.diff(cam.time)/cam.dt
    require(np.allclose(stride, 1.) and np.all(np.diff(i) >= 0)
            and np.all((i >= 0) & (i < len(stride))) and len(i) == len(pairs)
            and pairs.shape[1] == 7 and np.all(pairs[:, 6] > 0), "native motion record")
    cuts = np.searchsorted(i, np.arange(len(stride)+1))
    velocity = np.zeros((len(stride), 6))
    velocity[:, :4] = np.nan
    for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if b-a < 20:
            continue
        pos = pairs[a:b, :2]
        cells = np.unique(pos[:, 0]//320 + 6*(pos[:, 1]//270))
        if len(cells) < 3:
            continue
        x = pos - [959.5, 539.5]
        v = pairs[a:b, 2:4] - pos
        u = x-x.mean(0)
        d = v-v.mean(0)
        cross = np.c_[-u[:, 1], u[:, 0]]
        slope = np.array([(d*u).sum(), (d*cross).sum()])/max((u*u).sum(), 1.)
        mx, my = x.mean(0)
        mid = v.mean(0) - np.array([[mx, -my], [my, mx]])@slope
        velocity[j] = np.r_[mid, slope*960, b-a, len(cells)]
    observed, ref, _ = step_support(velocity, stride)
    possible = departures(cam)[0]
    # Columns 7 and 8 are unused by tracks(). Preserve native endpoints,
    # round-trip error and the existing forward/backward consensus.
    capture = np.c_[i, pairs[:, :6], np.full((len(i), 2), np.nan), pairs[:, 6]]
    return dict(checked=np.arange(len(stride)), pts=cam.pts, velocity=velocity, ref=ref,
                observed=observed, possible=possible, capture=capture, stride=stride,
                visible=velocity[:, 4] >= 20)


def refine_reconstruction(c, f, a, station, normal, rec):
    """Keep the absolute solution as the anchor for a continuous motion trial."""
    from types import SimpleNamespace

    active = cadence(c, rec)[0]
    held = plateaus(rec)
    ids = np.flatnonzero(active | held)
    support = np.unique(np.clip(ids[:, None]+np.arange(-3, 4), 0, len(active)-1))
    trial = c
    strength = np.zeros(len(active))
    if len(support):
        sub = dict(rec, checked=support,
                   capture=rec["capture"][np.isin(rec["capture"][:, 0], support)])
        # joint_rows selects every absolute measurement in the affected exposures.
        b = SimpleNamespace(f=f, a=a, normal=normal)
        trial, info = joint_rows(c, b, station, sub, flow=340., order=2, iterations=3)
        strength = info["strength"]
    system = drift_system(trial, c, f, rec, weight=.45)
    updated, dx = apply_drift(trial, c, system, held, anchor=.012, bend=.008)
    links = np.bincount(tracks(rec)[0], minlength=len(active))
    return updated, dict(motion_knots=dx, motion_pairs=links, motion_jumps=active,
                         motion_held=held, motion_strength=strength)


def motion_decision(old, new, err0, err1, family):
    """Do not trade a quieter average for unsupported times or new material tails."""
    take = np.isfinite(old)
    if not take.any() or not np.isfinite(new[take]).all() or not np.isfinite(err1).all():
        return "support"
    before, after = old[take], new[take]
    if np.any((after > 2.) & (after > before)) or np.percentile(after, 95) > np.percentile(before, 95):
        return "motion_tail"
    if after @ after >= before @ before:
        return "no_gain"
    for layer in (np.ones(len(family), bool), family == 5, np.isin(family, [3, 4]),
                  np.isin(family, [0, 1, 2, 6])):
        if not layer.any():
            continue
        first, second = abs(err0[layer]), abs(err1[layer])
        if (np.percentile(second, 95) > np.percentile(first, 95)+.25
                or np.sqrt(np.mean(second**2)) > np.sqrt(np.mean(first**2))+.12):
            return "material_tail"
    return "apply"


def motion_gaps(count, old, new):
    """Recheck the entire unsupported run containing each new motion tail."""
    from scipy.ndimage import label
    missing = count == 0
    group, _ = label(missing)
    bad = missing & (new > 2.) & (new > old)
    return np.flatnonzero(missing & np.isin(group, group[bad]))


def reread_motion(w, cam, indices, i, pairs):
    """Recheck sparsely tracked transitions on native luma, without bridging gaps."""
    from ..review.ptz_inputs import frames
    from ..review.ptz_line_native import raw_step
    from ..review.ptz_pixels import people

    boxes, stamps = people(w, cam.pts)
    require(np.array_equal(stamps, cam.pts), "motion mask clock")
    extra = []
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
        if not len(run):
            continue
        for n, planes, _ in frames(w, cam.pts[run[0]:run[-1]+2]):
            if n:
                j = run[n-1]
                _, raw = raw_step(prev, planes[0], boxes[j], boxes[j+1])
                if len(raw):
                    extra.append(np.c_[np.full(len(raw), j), raw])
            prev = planes[0].copy()
    table = np.vstack(extra) if extra else np.empty((0,10))
    selected = table[table[:,9] > 0]
    # Only unsupported intervals are retried. Keep the original navigation
    # measurements in the replay and the new full-resolution tracks separately.
    at = selected[:,0].astype(int)
    count = np.bincount(at, minlength=len(cam.pts)-1)
    added = count[at] >= 20
    keep = count[i] < 20
    combined = np.r_[i[keep], at[added]]
    full = selected[added][:, [1,2,3,4,5,6,9]]
    full[:,5] = np.nan  # native capture has no LK photometric error column
    order = np.argsort(combined, kind="stable")
    return reconstruction_tracks(combined[order], np.vstack((pairs[keep], full))[order], cam), table


def to_coarse_centres(cam):
    """Exact native-exposure-centre cubic spline at single-frame knot spacing."""
    dt0 = float(cam.time[1] - cam.time[0])
    require(len(cam.time) >= 2 and np.allclose(np.diff(cam.time), dt0), "irregular native exposure step")
    if np.isclose(cam.dt, dt0):
        return tidy_padding(cam)
    y = spline_basis(cam, cam.time) @ cam.ctrl
    n_pts = len(cam.time)
    first0 = float(cam.time[0] - 2.0 * dt0)
    n_ctrl = n_pts + 4
    dummy = replace(cam, ctrl=np.zeros((n_ctrl, 3)), first=first0, dt=dt0)
    T = spline_basis(dummy, cam.time)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n_ctrl - 2, n_ctrl), format="csr")
    offset = y.mean(axis=0)
    K = sparse.bmat([[D.T @ D, T.T], [T, None]], format="csc")
    ctrl = spsolve(K, np.vstack([np.zeros((n_ctrl, 3)), y - offset]))[:n_ctrl] + offset
    out = tidy_padding(replace(dummy, ctrl=ctrl))
    require(np.abs(spline_basis(out, cam.time) @ out.ctrl - y).max() < 1.0e-10, "coarse centre drift")
    return out


def _sparse_basis_jacobian(base, controls_csr, frame, uv, J_proj, scale_vars):
    """Sparse rolling-shutter Jacobian over active centre and gap-ramp basis columns."""
    n_obs = len(frame)
    tm = base.time[frame] + (uv[:, 1] / 1079.0 - 0.5) * base.rig[37]
    V = (spline_basis(base, tm).tocsr() @ controls_csr).tocoo()
    r_idx, b_idx, v_val = V.row, V.col, V.data
    rows_out, cols_out, vals_out = [], [], []
    for coord in (0, 1):
        for ch in (0, 1, 2):
            rows_out.append(2 * r_idx + coord)
            cols_out.append(3 * b_idx + ch)
            vals_out.append(v_val * J_proj[r_idx, coord, ch] / scale_vars[b_idx, ch])
    return sparse.csr_matrix(
        (np.concatenate(vals_out), (np.concatenate(rows_out), np.concatenate(cols_out))),
        shape=(2 * n_obs, 3 * controls_csr.shape[1]),
    )


def _unique_ice_columns(w, k, f, a):
    from ..review import ptz_ice as ice, ptz_replay as replay
    col_path = w["out"] / (k + "_columns.npz")
    if not col_path.exists():
        return None
    q = replay.arrays(col_path)
    v, why = ice.select_columns(q, a)
    if v is None:
        return None
    keep = np.isin(why, (0, 2))
    if not keep.any():
        return None
    paths = {pv["label"]: j for j, pv in enumerate(f.paths.values())}
    x_all = q["x"][q["col"][v["index"]]] if "x" in q else v["x"]
    frame = v["frame"][keep]
    pid = np.array([paths[str(q["labels"][i])] for i in v["pid"][keep]])
    station = v["station"][keep]
    slope = v["slope"][keep]
    normal = np.c_[-slope, np.ones(len(frame))] / np.hypot(slope, 1.0)[:, None]
    uv = np.c_[x_all[keep], v["y"][keep]]
    cnt = np.bincount(frame, minlength=int(frame.max()) + 1)[frame]
    wt = np.sqrt(5.0 / np.maximum(cnt, 1.0))
    return dict(frame=frame, path=pid, station=station, uv=uv, normal=normal, weight=wt)


def stabilize_spatial_shot(w, k):
    """Localized nonlinear rolling-shutter refinement with inter-exposure blanking ramps."""
    from .ptz_resection import shot_flow, navigation_xyz
    from .ptz_line_fit import station_locations
    from .ptz_experiment import save_arrays
    from ..review.ptz_inputs import digest
    from ..review.ptz_replay import arrays, packet, motion, medians
    from ..review.ptz_geometry import field, residuals
    from ..review.ptz_pixels import model_samples

    a, _, c_orig = packet(w, k)
    path = w["out"] / w["solution"] / (k + ".npz")
    z = arrays(path)
    require("registered_station" not in z, "motion trial requires independent programme observations")
    track = w["out"] / (k + "_track.npz")
    with np.load(w["out"] / (k + "_matches.npz")) as m:
        require(str(m["track_sha256"]) == digest(track), "stale tracks")
    with np.load(track) as tr:
        require(str(tr["mask_sha256"]) == digest(w["mask"])
                and str(tr["source_sha256"]) == w["source_sha256"], "changed motion inputs")

    f = field(w)
    mv0 = motion(w, k, c_orig, f)
    m0 = model_samples(c_orig, f)
    c = to_coarse_centres(c_orig)
    idx, pairs, _ = shot_flow(w, k, c)
    rec = reconstruction_tracks(idx, pairs, c)
    active, d, _ = cadence(c, rec)
    held = plateaus(rec)

    flow_med0 = mv0["flow_median"]
    sd_vec0 = mv0["slow_drift"]
    sd_mag0 = np.linalg.norm(sd_vec0, axis=-1)
    sd_max0 = np.nanmax(np.where(np.isfinite(sd_mag0), sd_mag0, -1.0), axis=1)
    # Require multi-sector agreement for slow-drift trigger unless top-rail-less closeup
    valid_sec = np.isfinite(sd_mag0)
    sec_cnt = valid_sec.sum(axis=1)
    mean_vec = np.nanmean(np.where(valid_sec[:, :, None], sd_vec0, 0.0), axis=1)
    coherent_sec = (np.sum(np.where(valid_sec[:, :, None], sd_vec0, 0.0) * mean_vec[:, None, :], axis=-1) > 0).sum(axis=1)
    coherent_drift = (sd_max0 > 1.05) & ((sec_cnt >= 2) & (coherent_sec >= 2))

    unhandled_jump = active & ((np.nan_to_num(flow_med0, 2.0) > 0.75) | (m0["midpoint_px"][:-1] > 0.75))
    lag_intervals = (np.nan_to_num(flow_med0, 2.0) > 1.15) | unhandled_jump | held
    rev_frames = np.flatnonzero(mv0["reversal_alarm"].any(1))

    cols = _unique_ice_columns(w, k, f, a)
    has_top_rail = np.bincount(a["frame"][a["family"] == 3], minlength=len(c.pts)) > 0
    grazing_col_frames = np.empty(0, int)
    if cols is not None:
        c_xyz0 = station_locations(f, cols["path"], cols["station"])
        c_err0 = np.abs(np.sum((cols["uv"] - c_orig.project(f.core, cols["frame"], c_xyz0)["uv"]) * cols["normal"], axis=1))
        med_col, cnt_col = medians(cols["frame"], c_err0, len(c.pts))
        grazing_col_frames = np.flatnonzero((~has_top_rail) & (cnt_col >= 5) & (np.nan_to_num(med_col, 0.0) > 2.2))

    is_closeup = len(grazing_col_frames) > 0
    if is_closeup:
        lag_intervals = lag_intervals | (sd_max0 > 0.95) | coherent_drift
    bad_int_ids = np.flatnonzero(lag_intervals)
    bad_frames = np.unique(np.r_[bad_int_ids, bad_int_ids + 1, rev_frames, grazing_col_frames])
    jump = np.flatnonzero(active)
    if len(bad_frames) and len(jump):
        bad_frames = np.unique(np.r_[bad_frames, jump, jump + 1])

    flow_links = np.bincount(idx[mv0["flow_valid"]], minlength=len(c.pts) - 1)
    if not len(bad_frames):
        z.update(motion_decision="no_gain", motion_track_sha256=digest(track),
                 original_flow=flow_med0, trial_flow=flow_med0,
                 motion_pairs=flow_links, motion_jumps=active, flow_links=flow_links)
        save_arrays(path, **z)
        print(k, "spatial stabilize unchanged", "flow_max", round(float(np.nanmax(flow_med0)), 3), flush=True)
        return

    take = np.unique(np.clip(bad_frames[:, None] + np.arange(-6, 7), 0, len(c.pts) - 1))
    flow_intervals = np.unique(np.clip(np.r_[take - 1, take], 0, len(c.pts) - 2))

    n_pts = len(c.time)
    used = np.zeros(n_pts, bool)
    used[take] = True
    eye = sparse.eye(n_pts, format="csr")[:, take]
    jmp_w = np.where(active, 0.05, 1.0)
    jmp_w = np.where(used[:-1] & used[1:], jmp_w, 3.5)
    D1 = eye[1:] - eye[:-1]
    D2 = D1[1:] - D1[:-1]
    prior_w = 0.14
    d1_ptz = (0.7, 0.7, 1.5) if is_closeup else (1.0, 1.0, 1.4)
    d2_ptz = (5.0, 5.0, 18.0) if is_closeup else (2.2, 2.2, 4.0)

    D1_j = sparse.diags(jmp_w) @ D1
    D2_j = sparse.diags(np.minimum(jmp_w[1:], jmp_w[:-1])) @ D2
    H_cent = (
        sparse.kron(eye.T @ eye, sparse.diags([prior_w ** 2] * 3), format="csc")
        + sparse.kron(D1_j.T @ D1_j, sparse.diags([x ** 2 for x in d1_ptz]), format="csc")
        + sparse.kron(D2_j.T @ D2_j, sparse.diags([x ** 2 for x in d2_ptz]), format="csc")
    )

    y_cent = spline_basis(c, c.time) @ c.ctrl
    fx_take = np.exp(y_cent[take, 2])
    scale_take = np.c_[fx_take, fx_take, np.full(len(take), 960.0)]
    fx_j = np.exp(y_cent[jump, 2]) if len(jump) else np.empty(0)
    scale_j = np.c_[fx_j, fx_j, np.full(len(jump), 960.0)] if len(jump) else np.empty((0, 3))
    scale_vars = np.vstack([scale_take, scale_j]) if len(jump) else scale_take

    base = natural_controls(c)
    controls = centre_basis(c, take, jump)
    order = 4
    if len(jump) or held.any():
        tmp = replace(c, ctrl=controls)
        for _ in range(order):
            tmp = bisect(tmp)
            base = bisect(base)
        t = base.first + np.arange(len(base.ctrl)) * base.dt
        controls = tmp.ctrl
        for j, ji in enumerate(jump):
            half = (c.time[ji + 1] - c.time[ji]) * 0.5
            width = np.clip(half - abs(c.rig[37]) * 0.5, max(base.dt, 2.0 * 0.08 * half), half - base.dt)
            ramp = (t - (c.time[ji] + half)) / (2.0 * width) + 0.5
            controls[:, len(take) + j] = ramp.clip(0.0, 1.0) - controls[:, len(take) + j]
    if held.any():
        base = replace(base, ctrl=hold_basis(base, base.ctrl, held))
        controls = hold_basis(base, controls, held)

    # Cardinal spline basis decays as 0.268^|k|; thresholding 1e-4 in the Jacobian keeps <=15 cols/row.
    controls_csr = sparse.csr_matrix(np.where(np.abs(controls) >= 1.0e-4, controls, 0.0))
    n_cent = 3 * len(take)
    n_jump = 3 * len(jump)
    size = n_cent + n_jump
    H_reg = sparse.block_diag([H_cent, sparse.eye(n_jump) * (0.04 ** 2)], format="csc") if n_jump else H_cent

    def make_cam(state):
        return tidy_padding(replace(base, ctrl=base.ctrl + controls @ (state.reshape(-1, 3) / scale_vars)))

    z_cap = rec["capture"]
    z_good = z_cap[(z_cap[:, 9] > 0) & np.isin(z_cap[:, 0].astype(int), flow_intervals)]
    ti = z_good[:, 0].astype(int)
    tuv = z_good[:, 1:5]
    if len(ti):
        key = ti * 24 + (z_good[:, 1] // 320).astype(int) + (z_good[:, 2] // 270).astype(int) * 6
        rel = 1.0 / (1.0 + (np.nan_to_num(z_good[:, 5], nan=0.3) / 0.65) ** 2)
        cnt = np.bincount(key, rel, minlength=len(rec["stride"]) * 24)
        tot = np.minimum(cnt, 3.0).reshape(-1, 24).sum(1)
        tmass = rel / np.maximum(3.0, cnt[key]) * 3.0 / np.maximum(tot[ti], 1.0)
    else:
        tmass = np.empty(0)

    obs_ids = np.flatnonzero(np.isin(a["frame"], take))
    sub_a = {
        hk: (hv[obs_ids] if isinstance(hv, np.ndarray) and hv.ndim >= 1 and len(hv) == len(a["frame"]) else hv)
        for hk, hv in a.items()
    }
    station_sub = z["station"][obs_ids].copy()
    normal_sub = z["normal"][obs_ids].copy()
    fr = sub_a["frame"]
    fixed = sub_a["fixed"]
    no_top_obs = ~has_top_rail[fr]
    wt = np.where((sub_a["family"] == 4) & no_top_obs, sub_a["weight"] * 0.55, sub_a["weight"])

    sub_cols = None
    if cols is not None and is_closeup:
        cm = np.isin(cols["frame"], take)
        if cm.any():
            sub_cols = {hk: hv[cm] for hk, hv in cols.items()}

    state = np.zeros(size)
    if len(jump):
        state[n_cent:] = (d[jump] * scale_j).ravel()

    if len(obs_ids):
        xyz0 = station_locations(f, sub_a["path"], station_sub)
        orig_pos = measured_frame(c, f, fr, xyz0)[0]
        orig_diff = orig_pos - sub_a["uv"]
        orig_diff[~fixed] = normal_sub[~fixed] * np.sum(orig_diff[~fixed] * normal_sub[~fixed], axis=1)[:, None]
        tolerance = np.linalg.norm(orig_diff, axis=1) + 0.30
    on_jump_end = np.isin(fr, np.r_[jump, jump + 1]) if len(jump) else np.zeros(len(fr), bool)

    for it in range(5):
        trial = make_cam(state)
        if it in (1, 3) and len(obs_ids):
            res_sub = residuals(f, sub_a, trial, init=station_sub, guard_print=True, guard_ring=True)
            station_sub = res_sub["s"]
            normal_sub = res_sub["normal"]

        H = H_reg.copy()
        g = H @ state

        if len(obs_ids):
            xyz = station_locations(f, sub_a["path"], station_sub)
            pos, loc = measured_frame(trial, f, fr, xyz)
            diff = pos - sub_a["uv"]
            v = normal_sub[~fixed]
            diff_p = diff.copy()
            diff_p[~fixed] = v * np.sum(diff[~fixed] * v, axis=1)[:, None]
            loc_p = loc.copy()
            loc_p[~fixed] = v[:, :, None] * np.einsum("ni,nij->nj", v, loc[~fixed])[:, None, :]
            A_obs = _sparse_basis_jacobian(trial, controls_csr, fr, pos, loc_p, scale_vars)
            mag = np.linalg.norm(diff_p, axis=1)
            rob = wt ** 2 / np.hypot(1.0, wt * mag / (1.75 * np.sqrt(1.0 + fixed)))
            w_obs = np.repeat(rob, 2)
            H = H + A_obs.T.multiply(w_obs) @ A_obs
            g = g + A_obs.T @ (diff_p.ravel() * w_obs)

            if not is_closeup:
                occ = (mag > tolerance) & (~on_jump_end)
                if occ.any():
                    A_occ = A_obs[np.repeat(occ, 2)]
                    d_occ = (diff_p[occ] * (1.0 - tolerance[occ] / mag[occ])[:, None]).ravel()
                    w_occ = np.repeat(0.8 * rob[occ], 2)
                    H = H + A_occ.T.multiply(w_occ) @ A_occ
                    g = g + A_occ.T @ (d_occ * w_occ)

        if sub_cols is not None:
            c_xyz = station_locations(f, sub_cols["path"], sub_cols["station"])
            c_pos, c_loc = measured_frame(trial, f, sub_cols["frame"], c_xyz)
            cn = sub_cols["normal"]
            c_dp = cn * np.sum((c_pos - sub_cols["uv"]) * cn, axis=1)[:, None]
            c_lp = cn[:, :, None] * np.einsum("ni,nij->nj", cn, c_loc)[:, None, :]
            A_col = _sparse_basis_jacobian(trial, controls_csr, sub_cols["frame"], c_pos, c_lp, scale_vars)
            c_mag = np.linalg.norm(c_dp, axis=1)
            c_rob = (0.85 * sub_cols["weight"]) ** 2 / np.hypot(1.0, c_mag / 2.5)
            w_col = np.repeat(c_rob, 2)
            H = H + A_col.T.multiply(w_col) @ A_col
            g = g + A_col.T @ (c_dp.ravel() * w_col)

        if len(ti):
            pose = trial.pose(f.core, trial.time[ti] + trial.rig[37] * (tuv[:, 1] / 1079.0 - 0.5))
            world = navigation_xyz(f.board, pose, tuv[:, :2], free_ray=False)
            pos_f, loc_f = measured_frame(trial, f, np.r_[ti, ti + 1], np.tile(world, (2, 1)))
            A_both = _sparse_basis_jacobian(trial, controls_csr, np.r_[ti, ti + 1], pos_f, loc_f, scale_vars)
            nf = len(ti)
            A_flow = A_both[2 * nf:] - A_both[:2 * nf]
            err_f = (pos_f[nf:] - pos_f[:nf]) - (tuv[:, 2:] - tuv[:, :2])
            fw = 520.0 if is_closeup else 460.0
            f_cut = 0.95 if is_closeup else 1.45
            rob_f = fw * tmass / np.hypot(1.0, np.linalg.norm(err_f, axis=1) / f_cut)
            w_f = np.repeat(rob_f, 2)
            H = H + A_flow.T.multiply(w_f) @ A_flow
            g = g + A_flow.T @ (err_f.ravel() * w_f)

        delta = np.clip(spsolve(H.tocsc(), -g), -45.0, 45.0)
        state[:n_cent] = np.clip(state[:n_cent] + 0.95 * delta[:n_cent], -42.0, 42.0)
        if n_jump:
            state[n_cent:] = np.clip(state[n_cent:] + 0.95 * delta[n_cent:], -190.0, 190.0)
        if np.abs(delta).max() < 0.005:
            break

    final_cam = make_cam(state)
    require(np.array_equal(final_cam.pts, c_orig.pts) and np.array_equal(final_cam.time, c_orig.time)
            and np.array_equal(final_cam.rig, c_orig.rig), "spatial stabilize changed camera or clock")
    m1 = model_samples(final_cam, f)
    mv1 = motion(w, k, final_cam, f)
    ok_valid = not m1["invalid"].any() and not (mv0["flow_valid"] & ~mv1["flow_valid"]).any()
    ok_flow = np.nanmax(mv1["flow_median"]) <= max(1.48, float(np.nanmax(flow_med0)))
    decision = "apply" if (ok_valid and ok_flow) else "support"
    trial_rows = residuals(f, a, final_cam, init=z["station"], guard_print=True, guard_ring=True)
    flow_links1 = np.bincount(idx[mv1["flow_valid"]], minlength=len(c.pts) - 1)

    z.update(
        motion_decision=decision,
        motion_track_sha256=digest(track),
        original_ctrl=c_orig.ctrl,
        original_dt=c_orig.dt,
        original_first=c_orig.first,
        trial_ctrl=final_cam.ctrl,
        trial_dt=final_cam.dt,
        trial_first=final_cam.first,
        original_flow=flow_med0,
        trial_flow=mv1["flow_median"],
        original_station=z["station"],
        original_error=z["err"],
        motion_pairs=flow_links1 if decision == "apply" else flow_links,
        motion_jumps=active,
        flow_links=flow_links1 if decision == "apply" else flow_links,
    )
    if decision == "apply":
        z.update(
            ctrl=final_cam.ctrl,
            first=final_cam.first,
            dt=final_cam.dt,
            station=trial_rows["s"],
            normal=trial_rows["normal"],
            duv=trial_rows["duv"],
            err=trial_rows["err"],
        )
    save_arrays(path, **z)
    print(
        k,
        "spatial stabilize",
        decision,
        f"take={len(take)}/{len(c.pts)}",
        f"jumps={int(active.sum())}",
        "flow_max",
        round(float(np.nanmax(flow_med0)), 3),
        "->",
        round(float(np.nanmax(mv1["flow_median"])), 3),
        flush=True,
    )


def stabilize_shot(w, k):
    """Refine the same closed solution once, retaining its inputs and both outcomes."""
    if w.get("motion_profile") == "spatial":
        return stabilize_spatial_shot(w, k)
    from .ptz_resection import shot_flow
    from .ptz_experiment import save_arrays
    from ..review.ptz_inputs import digest
    from ..review.ptz_replay import arrays, packet, motion
    from ..review.ptz_geometry import field, residuals
    from ..review.ptz_pixels import model_samples

    a, _, c = packet(w, k)
    path = w["out"]/w["solution"]/(k+".npz")
    z = arrays(path)
    require("registered_station" not in z, "motion trial requires independent programme observations")
    track = w["out"]/(k+"_track.npz")
    with np.load(w["out"]/(k+"_matches.npz")) as m:
        require(str(m["track_sha256"]) == digest(track), "stale tracks")
    with np.load(track) as tr:
        require(str(tr["mask_sha256"]) == digest(w["mask"])
                and str(tr["source_sha256"]) == w["source_sha256"], "changed motion inputs")
    if "motion_decision" in z:
        require(str(z["motion_track_sha256"]) == digest(track), "changed motion tracks")
        if (str(z["motion_decision"]) != "motion_tail" or "recheck_indices" not in z
                or "recheck_full_runs" in z):
            return
        # A rejected, partial retry still has the original controls. Do not
        # stack a second refinement on top of an applied motion correction.
        require(np.array_equal(z["original_ctrl"], c.ctrl) and np.array_equal(z["original_station"], z["station"]),
                "motion retry needs the unmodified joint fit")
        z.update(partial_indices=z["recheck_indices"], partial_trial_flow=z["trial_flow"])
    f = field(w)
    i, pairs, _ = shot_flow(w, k, c)
    rec = reconstruction_tracks(i, pairs, c)
    trial, info = refine_reconstruction(c, f, a, z["station"], z["normal"], rec)
    old = motion(w, k, c, f)
    new = motion(w, k, trial, f)
    gaps = motion_gaps(info["motion_pairs"], old["flow_median"], new["flow_median"])
    if len(gaps):
        rec, raw = reread_motion(w, c, gaps, i, pairs)
        z.update(recheck_indices=gaps, recheck_full_runs=True, recheck_tracks=raw, precheck_flow=new["flow_median"],
                 precheck_ctrl=trial.ctrl, precheck_dt=trial.dt, precheck_first=trial.first)
        trial, info = refine_reconstruction(c, f, a, z["station"], z["normal"], rec)
        new = motion(w, k, trial, f)
    require(np.array_equal(trial.pts, c.pts) and np.array_equal(trial.time, c.time)
            and np.array_equal(trial.rig, c.rig), "motion changed camera or clock")
    trial_rows = residuals(f, a, trial, init=z["station"], guard_print=True, guard_ring=True)
    decision = motion_decision(old["flow_median"], new["flow_median"], z["err"],
                               trial_rows["err"], a["family"])
    if (old["flow_valid"] & ~new["flow_valid"]).any() or model_samples(trial, f)["invalid"].any():
        decision = "support"
    z.update(info, motion_decision=decision, motion_track_sha256=digest(track),
             original_ctrl=c.ctrl, original_dt=c.dt, original_first=c.first,
             trial_ctrl=trial.ctrl, trial_dt=trial.dt, trial_first=trial.first,
             original_flow=old["flow_median"], trial_flow=new["flow_median"],
             original_station=z["station"], original_error=z["err"])
    if decision == "apply":
        z.update(ctrl=trial.ctrl, first=trial.first, dt=trial.dt, station=trial_rows["s"],
                 normal=trial_rows["normal"], duv=trial_rows["duv"], err=trial_rows["err"])
    save_arrays(path, **z)
    print(k, "motion", decision, "jumps", int(info["motion_jumps"].sum()),
          "p95", *[round(np.nanpercentile(v["flow_median"], 95), 3) for v in (old, new)], flush=True)


def window_basis(cam,first,last):
    """Only cubic knots with their whole support inside the selected interval can move."""
    t = cam.first+np.arange(len(cam.ctrl))*cam.dt
    index = np.flatnonzero((t>cam.time[first]+2*cam.dt)&(t<cam.time[last]-2*cam.dt))
    require(len(index)>0,"no interior motion controls")
    subset = sparse.eye(len(t),format="csr")[:,index]
    B = sparse.kron(subset,sparse.diags([1.,1.,3.]),format="csr")
    ticks = np.sort(np.r_[cam.time,(cam.time[:-1]+cam.time[1:])*.5])
    basis = spline_basis(cam,ticks)
    f = np.exp(basis@cam.ctrl[:,2])
    scale = sparse.diags(np.c_[f,f,np.full(len(ticks),960.)].ravel())
    image = scale@sparse.kron(basis,sparse.eye(3),format="csr")@B
    diff = image[3:]-image[:-3]
    bend = diff[3:]-diff[:-3]
    anchor = image.T@image/16.+diff.T@diff/16.+bend.T@bend/4.+sparse.eye(B.shape[1])*1.e-3
    return B,anchor


def relative_motion(g,cam,t,precision):
    """Re-intersect the starting ray at each iteration. Constrain displacement only."""
    from types import SimpleNamespace
    from .ptz_resection import navigation_xyz
    frame = t[:,0].astype(int)
    _,idx,n = np.unique(frame,return_inverse=True,return_counts=True)
    idx = idx.ravel()
    cells = np.zeros(len(n))
    for k in range(len(n)):
        xy = t[idx==k,1:3]
        cells[k] = len(np.unique(xy[:,0]//320+6*(xy[:,1]//270)))
    use = (n[idx]>=20)&(cells[idx]>=3)
    require(use.any(),"no measured background motion")
    i = frame[use]
    origin,dest = t[use,1:3],t[use,3:5]
    pose = cam.pose(g.core,cam.time[i]+cam.rig[37]*(origin[:,1]/1079.-.5))
    xyz = navigation_xyz(g.board,pose,origin)
    j,world = np.r_[i,i+1],np.vstack((xyz,xyz))
    ref = cam.project(g.core,j,world)
    require(not (pose["status"].any() or ref["status"].any()) and
            np.linalg.norm(ref["uv"][:len(i)]-origin,axis=1).max()<.01,"invalid motion reference")
    eye = sparse.eye(2*len(i),format="csr")
    matrix = sparse.hstack((-eye,eye),format="csr")
    delta = (dest-origin).ravel()-matrix@ref["uv"].ravel()
    return SimpleNamespace(j=j,xyz=world,matrix=matrix,ref=ref["uv"],obs=delta,
                           weight=np.repeat(precision/n[idx[use]],2))


def window_trial(job,theta,track,frame,radius,precision,scale,iterations):
    """Refit a short PTZ segment at the original rig, including the full material objective."""
    from types import SimpleNamespace
    from . import ptz_panel_height as height
    first,last = frame-radius,frame+radius+1
    require(0<=first<last<len(job.c.pts),"window crosses a cut")
    t = track[(track[:,0]>=first)&(track[:,0]<last)]
    require(np.any(t[:,0]==frame),"no image measurements for the step")
    B,anchor = window_basis(job.c,first,last)
    def weight(row):
        if not hasattr(row,"group") or scale==1.:
            return row
        active = np.isin(row.group,[0,1])&(row.j>=first)&(row.j<=last)
        w = row.weight*np.where(active,scale,1.)
        return SimpleNamespace(**dict(vars(row),weight=w))
    work = SimpleNamespace(**dict(vars(job),parent=job.c,B=B,anchor=anchor,
                                   blocks=[weight(r) for r in job.blocks]))
    local = np.zeros(B.shape[1])
    history = []
    for i in range(iterations):
        cam = height.camera(work,local,0.)
        link = relative_motion(job.g,cam,t,precision)
        work.contours = job.contours+[link]
        cost,_,_,sol = height.normal(work,local,0.,theta)
        for step in (1.,.5,.25,.125,.0625,0.):
            trial = local+step*sol[:,0]
            value = height.normal(work,trial,0.,theta,False)
            if value<=cost:
                break
        require(np.isfinite(value) and value<=cost,"invalid motion descent")
        local = trial
        history.append(dict(iteration=i,scale=step,before=cost,after=value,pairs=len(link.j)//2))
        if not step:
            break
    return height.camera(work,local,0.),history


def step_matches(v,cam,cut,width):
    """Unseeded one-step constraints and wider, independently matched inspection pairs."""
    from . import ptz_house_local as local
    from ..review import ptz_line_native as native
    first,last = max(0,cut-width),min(len(cam.pts)-1,cut+width+1)
    previous,parts = {},[]
    for j,im,mask in local.native(v,cam,list(range(first,last+1))):
        if mask is not None:
            for lag in (1,2,3,4,5,6,8):
                i = j-lag
                if i not in previous or (lag>1 and not i<=cut<j):
                    continue
                before,hide = previous[i]
                _,points = native.raw_step(before,im,hide,mask)
                parts.append(np.c_[np.full(len(points),i),np.full(len(points),j),points])
            previous[j] = im.copy(),mask
        previous.pop(j-8,None)
    require(parts,"no native matches")
    return np.vstack(parts)


def compare_step(g,models,track):
    from ..review.ptz_panel_sweep import transfer
    t = track[track[:,-1]==1]
    i,j = t[:,:2].astype(int).T
    labels,idx = np.unique(t[:,:2],axis=0,return_inverse=True)
    idx = idx.ravel()
    result = []
    for k,(left,right) in enumerate(labels.astype(int)):
        p = t[idx==k,2:4]
        cells = len(np.unique(p[:,0]//320+6*(p[:,1]//270)))
        result.append(dict(frame=left,next_frame=right,pts=int(models["working"].pts[left]),
                           next_pts=int(models["working"].pts[right]),n=len(p),cells=cells,
                           supported=int(len(p)>=20 and cells>=3)))
    for key,c in models.items():
        uv,ok,_ = transfer(g,c,i,j,t[:,2:4])
        require(ok.all(),"invalid step transfer")
        err = np.linalg.norm(uv-t[:,4:6],axis=1)
        for k,row in enumerate(result):
            row[key],row[key+"_p95"] = np.percentile(err[idx==k],[50,95])
    return result


def step_materials(job,models,ctx,spec,frame,theta):
    from . import ptz_panel_height as height
    base = height.base
    v = job.v
    for batch,g,blob,st in base.house.packets(v,job.g,job.c):
        row = base.sample(g,job.c,blob,st,batch,job.m,v.settings["house"])
        ch = height.chart(g,job.m,ctx.plan,spec)
        row.partitions = height.tagged(ch,row,batch)
        xyz,_ = height.moved(row,theta)
        labels = np.array([p["label"] for p in g.paths.values()])[row.pid]
        values = []
        for cam in models.values():
            p = cam.project(g.core,row.j,xyz)
            require(not p["status"].any(),"lost step material")
            delta = row.uv-p["uv"]
            values.append(np.where(row.fixed,np.linalg.norm(delta,axis=1),np.sum(delta*row.n,axis=1)))
        errs = np.column_stack(values)
        dt = abs(row.j-frame-.5)
        require(np.allclose(errs[dt>13.5],errs[dt>13.5,:1],rtol=0.,atol=1.e-7),"motion escaped support")
        for area,use in (("shot",dt>=0),("window",dt<=48.5),("centre",dt<=6.5)):
            groups = [(key,row.group==i) for i,key in enumerate(("ice","rail","print"))]
            groups += [(s,labels==s) for s in np.unique(labels[use&(row.group!=1)])]
            for key,active in groups:
                if np.any(use&active):
                    yield base.score(dict(batch=batch,area=area,target=key),errs[use&active],models)


def step_trial(job,out,ctx,spec,frame):
    from . import ptz_panel_height as height
    from ..review import ptz_motion_steps as steps
    from ..review.ptz_report import csv_file
    from ..review.ptz_inputs import digest
    base = height.base
    v,c = job.v,job.c
    require(out.resolve()==out,"invalid step trial folder")
    out.mkdir(parents=True,exist_ok=True)
    t = step_matches(v,c,frame,48)
    order = np.lexsort((t[:,1],t[:,0]))
    pos,flags = steps.pack(t[order,2:])
    p = out/"tracks.npz"
    indices,count = np.unique(t[:,:2].astype(int),axis=0,return_counts=True)
    base.house.save(p,points=pos,flags=flags,frames=indices,pts=c.pts[indices],counts=count,
                    camera=v.camera_sha,source=v.w["source_sha256"],tb=v.w["tb"])
    live = (t[:,1]==t[:,0]+1)&(t[:,-1]==1)
    theta = np.array(spec["reference_mm"],float)
    cam,log = window_trial(job,theta,np.delete(t[live],1,axis=1),frame,13,180.,2.5,4)
    require(np.array_equal(cam.rig,c.rig) and np.array_equal(cam.pts,c.pts) and
            np.array_equal(cam.time,c.time),"changed step camera or clock")
    models = {"working":c,"repair":cam}
    checks = list(step_materials(job,models,ctx,spec,frame,theta))
    cams = {k:(theta,a) for k,a in models.items()}
    clock = height.obs.clock(v,job.g,job.cm,job.clock,job.chart,cams,ctx.plan)
    require(clock["rows"]==sum(r["n"] for r in checks if r["area"]=="shot" and
            r["target"] in ("ice","rail","print")),"incomplete step replay")
    scores = compare_step(job.g,models,t)
    focus = next(r for r in scores if r["frame"]==frame and r["next_frame"]==frame+1)
    require(focus["supported"] and focus["working"]>8.,"unconfirmed motion fault")
    for name,a in models.items():
        record = intervals(a)
        for k in ("sampled","error_bound","reverse_bound"):
            clock[name+"_"+k] = record[k][max(0,frame-48):frame+49].max()
    (out/"solution"/"repair").mkdir(parents=True,exist_ok=True)
    base.save_candidate(job,out,cam,"repair")
    files = [p,out/"solution"/"repair"/(v.name+".npz")]
    for name,rows in dict(materials=checks,pairs=scores,clock=[clock],history=log).items():
        path = out/(name+".csv")
        csv_file(path,rows)
        files.append(path)
    return dict(name=v.name,pts=int(c.pts[frame]),next_pts=int(c.pts[frame+1]),n=focus["n"],
                before=focus["working"],after=focus["repair"],
                files={p.relative_to(out).as_posix():digest(p) for p in files})


def run_motion_repair(args):
    """Generate isolated candidates only for large, unexplained steps in the active sweep."""
    from pathlib import Path
    from types import SimpleNamespace
    from ..review import ptz_motion_steps as steps
    from ..review.ptz_inputs import digest,read
    from ..review.ptz_audit import save_json

    steps.run(args)
    views,ref = steps.local.view_pool(args)
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()/"panel_sweep"
    out = folder/"steps"/"repair"
    require(out.resolve()==out,"invalid repair path")
    out.mkdir(exist_ok=True)
    key = dict(parent=digest(out.parent/"summary.json"),solver=digest(Path(__file__)))
    receipt = out/"summary.json"
    if receipt.exists():
        record = read(receipt)
        require(record["key"]==key and all(digest(out/name/k)==h for name,r in record["trials"].items()
                for k,h in r["files"].items()),"changed motion repair")
    else:
        base = steps.base
        names = read(root/"ptz_panel_sweep.json")["windows"]
        pool = {v.name:v for v in views if v.name in names}
        spec = read(root/"ptz_panel_height.json")
        ctx = base.context(root,folder,read(root/"ptz_panel_depth.json"))
        data = steps.fit.height.obs.evidence([],folder.parent/"panel_height",ctx.plan,args.workers)
        trials = {}
        for r in base.motion.base.corners.read_rows(out.parent/"steps.csv"):
            if r["status"]!="unconfirmed" or r["name"] not in pool:
                continue
            v = pool[r["name"]]
            g,c,_,_ = base.panel.setup(v,folder)
            j = int(r["frame"])
            if j<13 or j+14>=len(c.pts):
                continue
            raw = steps.arrays(out.parent/(v.name+".npz"))
            k = int(np.flatnonzero(raw["checked"]==j)[0])
            block = slice(*raw["offsets"][k:k+2])
            flags = np.unpackbits(raw["flags"][block,None],axis=1)
            match = raw["points"][block][flags[:,3]==1]
            idx = np.full(len(match),j)
            pred,ok,_ = steps.sweep.transfer(g,c,idx,idx+1,match[:,:2])
            if not ok.all() or np.median(np.linalg.norm(match[:,2:4]-pred,axis=1))<=8.:
                continue
            job = steps.fit.prepare(v,folder,ctx,spec,SimpleNamespace(data=data))
            name = v.name+"_"+str(int(c.pts[j]))
            trials[name] = step_trial(job,out/name,ctx,spec,j)
        record = dict(key=key,trials=trials,registered=False)
        save_json(receipt,record)
    print("motion trials",[(k,r["before"],r["after"]) for k,r in record["trials"].items()],flush=True)
    return 0
