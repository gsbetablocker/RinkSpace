"""Estimate takeoff/landing on the broadcast clock and fit the shared airborne mass curve."""
import json

import numpy as np
from scipy.interpolate import BPoly
from scipy.optimize import Bounds, LinearConstraint, minimize

from .action_clip_input import _sha256
from .programme_mass_height import synchronize_native_root
from .programme_seed import log, write_packet
from .programme_world_flight import edge
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def read_transitions(reg, trajectory, measurements):
    source, pts, _, camera = calibration(reg)
    model = ProgrammeMotion(trajectory)
    doc = json.loads(measurements.read_text(encoding='utf8'))
    if doc['source_sha256'] != source['source']['sha256'] or doc['source_sha256'] != str(model.packet['source_sha256']):
        raise ValueError('Jump image readings and motion have different sources')
    np.testing.assert_array_equal(model.packet['pts'], pts)
    scale = camera.info['metres_per_scene_unit']
    records = []
    for name, brackets in doc['brackets'].items():
        record = {'name': name}
        for phase, field, direction, bounds in zip(('off','on'),('takeoff','landing'),(1,-1),brackets):
            side = doc['takeoff_side'][name] if phase=='off' else 1
            rows = sorted((r for r in doc['rows'] if r['jump']==name and r['phase']==phase and r['role']=='fit'),
                          key=lambda r:r['pts'])
            clock = np.array([r['pts'] for r in rows])
            ids = np.searchsorted(pts,clock)
            np.testing.assert_array_equal(pts[ids],clock)
            pixels = np.array([max(r['uv'],key=lambda xy:xy[1]) for r in rows])
            # A virtual intersection with z=0 is used only to remove camera pan
            # and zoom. It is not the airborne skate's true ice position.
            xy = model(model.times[ids])['skates'][:,side,4:5].copy()
            xy[:,:,2]=0.
            for _ in range(5):
                uv,jac = camera.with_jacobian(xy/scale,ids)
                xy[:,0,:2] += np.linalg.solve(jac[:,0,:,:2]/scale,(pixels-uv[:,0])[:,:,None])[:,:,0]
            centre = camera.camera_centres(ids)*scale
            ray = (xy[:,0]-centre)[:,:2]
            ray /= np.linalg.norm(ray,axis=1)[:,None]
            radial = ray.mean(0)
            radial /= np.linalg.norm(radial)
            y = (xy[:,0,:2]-xy[:,0,:2].mean(0))@radial
            t = model.times[ids]
            quality = np.array([1. if r['kind']=='fragment' else .64 for r in rows])
            grid = np.linspace(*bounds,101)
            def change(selected):
                scores=[]
                for cut in grid:
                    x=direction*(t[selected]-cut)
                    design=np.column_stack((np.ones(len(x)),x,np.maximum(x,0),np.maximum(x,0)**2))
                    ridge=np.diag([0.,.003,.002,.001])
                    weights=quality[selected].copy()
                    for _ in range(3):
                        coeff=np.linalg.lstsq(np.vstack((design*weights[:,None],ridge)),
                                              np.r_[y[selected]*weights,np.zeros(4)],rcond=None)[0]
                        residual=design@coeff-y[selected]
                        weights=quality[selected]/np.maximum(1,abs(residual)/.035)**.5
                    scores.append(np.mean((weights*residual)**2)+.001*min(coeff[2],0.)**2)
                return grid[np.argmin(scores)]
            fit_time=change(np.arange(len(rows)))
            jack=np.array([change(np.delete(np.arange(len(rows)),k)) for k in range(len(rows))])
            core=[brackets[0][1],brackets[1][0]]
            prior,detail=edge(model,bounds,direction,['left','right'][side],core)
            film_sigma=max(.012,np.sqrt(np.mean((jack-fit_time)**2)))
            # A breakpoint censored by the exposure bracket has one-sided
            # uncertainty even when every delete-one fit hits the same end.
            if min(fit_time-bounds[0],bounds[1]-fit_time) < .002:
                film_sigma=max(film_sigma,.5*(bounds[1]-bounds[0]))
            prior_sigma=max(.025,detail['model_rms_m']/max(.5,abs(detail['emerging_speed_m_s'])))
            combined=np.average([fit_time,prior],weights=[film_sigma**-2,prior_sigma**-2])
            height_times=model.packet['mass_height_pts']*(model.packet['time_base'][0]/model.packet['time_base'][1])
            inside=height_times[(height_times>=bounds[0]-1e-9)&(height_times<=bounds[1]+1e-9)]
            timestamp=float(inside[np.argmin(abs(inside-combined))])
            record[field]=dict(foot=['left','right'][side],source_bracket_s=bounds,
                               filmed_steel_change_s=float(fit_time),continuous_steel_and_COM_change_s=prior,
                               joint_estimate_s=timestamp,source_delete_one_range_s=[float(jack.min()),float(jack.max())],
                               photographed_pts=clock.tolist(),prior_model=detail)
        records.append(record)
    return doc,records


def acceleration_basis(knots,t):
    """Integrated piecewise-linear acceleration, with exact segment endpoint velocity and position."""
    eye=np.eye(len(knots))
    pos=np.zeros_like(eye)
    vel=np.zeros_like(eye)
    for i,h in enumerate(np.diff(knots)):
        pos[i+1]=pos[i]+h*vel[i]+h*h*(2*eye[i]+eye[i+1])/6
        vel[i+1]=vel[i]+h*(eye[i]+eye[i+1])/2
    i=np.searchsorted(knots,t,side='right').clip(1,len(knots)-1)-1
    h=np.diff(knots)[i,None];s=(t-knots[i])[:,None]
    jerk=(eye[i+1]-eye[i])/h
    return (pos[i]+s*vel[i]+s**2*eye[i]/2+s**3*jerk/6,
            vel[i]+s*eye[i]+s**2*jerk/2,eye[i]+s*jerk)


def mass_arcs(reg,out,path,dest,measurements):
    doc,records=read_transitions(reg,path,measurements)
    m=ProgrammeMotion(path);p=m.packet
    zclock=p['mass_height_pts']*float(p['time_base'][0])/p['time_base'][1]
    g=9.80665
    for record in records:
        name=record['name']
        start,end=[record[k]['joint_estimate_s'] for k in ('takeoff','landing')]
        lo,hi=doc['windows'][name]
        native=np.flatnonzero((m.times>=lo-1e-8)&(m.times<=hi+1e-8))
        ts=m.times[native];ii=np.flatnonzero((zclock>=ts[0]-1e-8)&(zclock<=ts[-1]+1e-8))
        t=zclock[ii]
        knots=np.unique(np.round(np.r_[ts[::2],ts[-1],start,end],8))
        P,V,A=acceleration_basis(knots,t)
        z0=p['mass_height_position_m'][ii].copy();v0=p['mass_height_velocity_m_s'][ii].copy()
        dt=t-t[0];p0=z0[0]+v0[0]*dt-g*dt**2/2;speed=v0[0]-g*dt
        a0=m.xyz.height(knots,2)+g
        fixed=(knots>=start-1e-8)&(knots<=end+1e-8)
        fixed[[0,-1]]=True
        impulses=np.zeros(len(knots))
        impulses[[0,-1]]=np.maximum(0,a0[[0,-1]])
        free=~fixed
        # Fit height and speed to the photographic parent. Use unilateral
        # vertical force on the approach and exit, and zero force in the air.
        H=np.vstack((P/.012,V/.25,np.eye(len(knots))/.5/30,np.diff(np.eye(len(knots)),axis=0)/15))
        targets=np.r_[(z0-p0)/.012,(v0-speed)/.25,np.maximum(a0,0)/.5/30,np.zeros(len(knots)-1)]
        target=targets-H@impulses
        X=H[:,free];Q=X.T@X;b=X.T@target
        edges=np.stack((P[-1],V[-1]))
        rhs=np.array([z0[-1]-p0[-1],v0[-1]-speed[-1]])-edges@impulses
        sol=minimize(lambda x:.5*x@Q@x-b@x,np.maximum(0,a0[free]),jac=lambda x:Q@x-b,
                     bounds=Bounds(0,np.inf),constraints=[LinearConstraint(edges[:,free],rhs,rhs)],
                     method='SLSQP',options=dict(ftol=1e-9,maxiter=500))
        if np.max(abs(edges[:,free]@sol.x-rhs))>1e-7 or sol.x.min()<-1e-7:
            raise ValueError('Cannot join airborne mass curve for '+name+': '+sol.message)
        impulses[free]=sol.x
        p['mass_height_position_m'][ii]=p0+P@impulses
        p['mass_height_velocity_m_s'][ii]=speed+V@impulses
        acceleration=A@impulses-g
        p['mass_height_acceleration_m_s2'][ii[:-1]]=np.column_stack((acceleration[:-1],acceleration[1:]))
        # The native horizontal curve is Hermite. Start and finish the line
        # on neighbouring native knots, so the whole measured flight is linear.
        a=ts[ts<=start+1e-9][-1];btime=ts[ts>=end-1e-9][0];mid=.5*(start+end)
        xy=p['mass_plane_position_m'][native].copy();vel=p['mass_plane_velocity_m_s'][native].copy()
        air=(ts>=a-1e-8)&(ts<=btime+1e-8);coef=np.linalg.lstsq(np.c_[np.ones(air.sum()),ts[air]-mid],xy[air],rcond=None)[0]
        before=m.xyz.plane(ts[0]);after=m.xyz.plane(ts[-1])
        for x,y,left,right in [(ts[0],a,(before,vel[0],m.xyz.plane(ts[0]+1e-8,2)),(coef[0]+(a-mid)*coef[1],coef[1],np.zeros(2))),
                               (btime,ts[-1],(coef[0]+(btime-mid)*coef[1],coef[1],np.zeros(2)),(after,vel[-1],m.xyz.plane(ts[-1]-1e-8,2)))]:
            select=(ts>=x-1e-8)&(ts<=y+1e-8)
            # Interpolate the *correction* for locality. Preserve the measured
            # gliding acceleration away from the transition itself.
            parent=[(m.xyz.plane(k),m.xyz.plane(k,1),m.xyz.plane(k+sgn*1e-8,2)) for k,sgn in [(x,1),(y,-1)]]
            poly=BPoly.from_derivatives([x,y],[[v-r for v,r in zip(bound,old)] for bound,old in zip([left,right],parent)])
            p['mass_plane_position_m'][native[select]]=xy[select]+poly(ts[select])
            p['mass_plane_velocity_m_s'][native[select]]=vel[select]+poly(ts[select],1)
        p['mass_plane_position_m'][native[air]]=coef[0]+(ts[air,None]-mid)*coef[1]
        p['mass_plane_velocity_m_s'][native[air]]=coef[1]
        record['height_control_fit_max_change_m']=float(np.max(abs(p['mass_height_position_m'][ii]-z0)))
        log(out,'four_jump_mass_arc',name=name,transitions=[start,end],support_knots=int(free.sum()),
            height_change_m=record['height_control_fit_max_change_m'])
    original=p['pelvis_world_m'].copy();tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p);outside=np.ones(len(m.times),bool)
    for lo,hi in doc['windows'].values():outside&=(m.times<lo)|(m.times>hi)
    p['pelvis_world_m'][outside]=original[outside];p['pelvis_velocity_offset_m_s'][outside]=tangent[outside]
    p.update(filmed_jump_names=np.array(list(doc['brackets'])),filmed_jump_brackets_s=np.array(list(doc['brackets'].values())),
             filmed_jump_transitions_s=np.array([[r[k]['joint_estimate_s'] for k in ('takeoff','landing')] for r in records]),
             jump_steel_source_sha256=_sha256(measurements),jump_metrics_parent_sha256=_sha256(path))
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(z))
    detail=dest.with_suffix('');detail.mkdir(exist_ok=True)
    (detail/'source_transition_measurements.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
    return records

