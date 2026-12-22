"""Reconstruct near-straight knees with a continuous forward bend plane through occlusion."""
import json
import shutil
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation,RotationSpline
from runner_image_review import WORK,write,digest
from fit_single_motion import LEG,bind,prepared,save
from runner_leg_contact import unit,leg_geometry,solve_leg
from finish_crossing_tracks import transition,WINDOWS
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_metadata
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from calibration.program_tracking.body_tracking.skate_physics import batch_features

BASE=WORK/'tracked_ice'
OUT=WORK/'steady_motion'


def batches(indices,n=384):
    return [indices[i:i+n] for i in range(0,len(indices),n)]


def curve_for(q,t,v,compact=False):
    ids=np.r_[0,LEG] if compact else np.arange(q.rotation_controls.shape[1])
    detail=JointRotationDetail(np.arange(1,7) if compact else LEG,t,v)
    return AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,ids],
                              q.edge_reference_quaternion[:,ids],None if compact else q.axial_rotation,detail)


def support_at(t,src,support):
    return transition(np.stack([np.interp(t,src,support[:,f]) for f in (0,1)],axis=1))


def local_heights(ref,shell,rot):
    c=batch_features(ref.binding,rot,np.zeros(rot.shape[:2]+(3,)))
    ids=np.isin(c['semantics'],['runner','toe_pick'])
    steel=c['height'][...,ids].min(-1)
    top=np.einsum('nfj,fvj->nfv',rot[:,:,2],shell).min(-1)*ref.binding.ratio
    return steel,np.minimum(c['height'].min(-1),top)


def full_audit(ref,b,mode,shell):
    knots=b.curve.detail.seconds+b.source_origin
    # These fractions are tied to the final spline, not the uniform ice grid.
    t=(knots[:-1,None]+np.diff(knots)[:,None]*np.array([.211324865405,.5,.788675134595])).ravel()
    t=np.unique(np.r_[t,knots,47.243,187.509])
    t=t[(t>=b.domain[0])&(t<=b.domain[1])]
    src=mode['pts']/12800.;sup=mode['conditional_foot'].copy();sup[src<=23.96]=True
    residual=[];worst=0.;worstrow=None
    for group in batches(np.arange(len(t))):
        s=b(t[group]);rot=s['boot_rotation'];O=s['origin_m']
        steel,solid=local_heights(ref,shell,rot)
        on=support_at(t[group],src,sup)>.9999999
        dist=np.maximum(np.where(on,abs(steel+O[:,:,2]),0),-(solid+O[:,:,2]))
        residual.append(dist)
        i,f=np.unravel_index(dist.argmax(),dist.shape)
        if dist[i,f]>worst:worst=float(dist[i,f]);worstrow=[float(t[group[i]]),int(f)]
    err=np.concatenate(residual)
    return t,err,dict(samples=len(t)*2,worst_m=worst,time_and_foot=worstrow)


def run():
    OUT.mkdir(exist_ok=True)
    ref,_,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz');q=ref.absolute_curve
    b=BladeTrajectory(BASE/'trajectory.npz');old=BladeTrajectory(BASE/'trajectory.npz')
    with np.load(BASE/'modes.npz') as z:mode=dict(z)
    src=mode['pts']/12800.;sup=mode['conditional_foot'].copy();sup[src<=23.96]=True
    shell=ref.binding.deform(ref.binding.packet()['upper'],ref.binding.rigid_upper_shape[None])[0]
    audit_path=OUT/'incoming_clearance.npz'
    if audit_path.exists():
        with np.load(audit_path) as z:
            assert str(z['parent'])==digest(BASE/'candidate.npz')
            test,errors,initial=z['times'],z['err'],json.loads(str(z['summary']))
    else:
        test,errors,initial=full_audit(ref,b,mode,shell)
        np.savez_compressed(audit_path,times=test,err=errors,summary=json.dumps(initial),parent=digest(BASE/'candidate.npz'))
    print('incoming between controls',initial,flush=True)
    with np.load(BASE/'visible_observations.npz') as z:fix=z['affected'].copy()
    for f in (0,1):fix[np.clip(np.searchsorted(src,test[errors[:,f]>.00012]),0,len(src)-1),f]=True
    for lo,hi in WINDOWS:fix[(src>=lo)&(src<=hi),0]=True
    mask=gaussian_filter1d(maximum_filter1d(fix.astype(float),size=19,axis=0),2.,axis=0)
    native=[];mount=[];hinge=[];axis=authored_bases(ref.body.J)[:2,:,0]
    for ii in batches(np.arange(len(src))):
        s=old(src[ii]);(h,k,a),(_,gk,_)=leg_geometry(old,src[ii])
        line=unit(a-h);offset=k-h-line*((k-h)*line).sum(-1,keepdims=True)
        forward=unit(-np.cross(np.einsum('nfij,fj->nfi',gk,axis),line))
        confidence=transition(np.linalg.norm(offset,axis=-1)/.04)[...,None]
        hinge.append(unit(confidence*unit(offset)+(1-confidence)*forward))
        native.append(a);mount.append(s['boot_rotation'])
    positions=CubicSpline(src,np.concatenate(native),bc_type='natural')
    poles=CubicSpline(src,gaussian_filter1d(np.concatenate(hinge),1.3,axis=0),bc_type='natural')
    mats=np.concatenate(mount)
    angles=[RotationSpline(src,Rotation.from_matrix(mats[:,f])) for f in (0,1)]
    base_detail=CubicSpline(src,q.detail._spline(src-b.source_origin),bc_type='natural')
    times=q.detail.seconds;clock=np.clip(times+b.source_origin,*b.domain);vec=q.detail.vectors.copy()
    use=np.stack([np.interp(clock,src,mask[:,f]) for f in (0,1)],axis=1)
    selected=np.flatnonzero(use.max(1)>1.e-10)
    vec[selected]+=(base_detail(clock[selected])-vec[selected])*np.tile(use[selected],(1,3))[:,:,None]
    b.curve=curve_for(q,times,vec,True)
    for ii in batches(selected):
        t=clock[ii];w=use[ii];s=b(t);R=s['boot_rotation']
        (hip,knee,ankle),(_,_,ga)=leg_geometry(b,t)
        desired=np.stack([a(t).as_matrix() for a in angles],axis=1)
        delta=Rotation.from_matrix((R.swapaxes(-1,-2)@desired).reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
        newR=R@Rotation.from_rotvec((delta*w[:,:,None]).reshape(-1,3)).as_matrix().reshape(R.shape)
        target=ankle+w[:,:,None]*(positions(t)-ankle)
        stance=support_at(t,src,sup)
        def heights(rr):
            steel,solid=local_heights(ref,shell,rr)
            O=target-np.einsum('nfij,fj->nfi',rr,b.ankle_in_shoe*b.ratio)
            return O[:,:,2]+steel,solid-steel
        height,gap=heights(newR)
        need=(gap<-.000005)&(stance>.0001)&(w>.0001)
        if need.any():
            yaw=np.arctan2(newR[:,:,1,0],newR[:,:,0,0]);v=np.zeros((*yaw.shape,3));v[:,:,2]=yaw
            upright=Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(R.shape)
            d=Rotation.from_matrix((upright@newR.swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
            lo=np.zeros_like(w);hi=need.astype(float)
            for _ in range(16):
                mid=(lo+hi)/2;rot=Rotation.from_rotvec((d*mid[:,:,None]).reshape(-1,3)).as_matrix().reshape(R.shape)@newR
                wrong=heights(rot)[1]<-.000002
                lo=np.where(wrong,mid,lo);hi=np.where(wrong,hi,mid)
            newR=Rotation.from_rotvec((d*hi[:,:,None]).reshape(-1,3)).as_matrix().reshape(R.shape)@newR
            height,gap=heights(newR)
        safe=np.maximum(np.maximum(height,0)*(1-stance),-gap)
        target[:,:,2]+=(safe-height)*w
        # Keep the desired vertical coordinate while retracting only the
        # horizontal reach of an almost straight leg.
        leg=target-hip
        length=np.linalg.norm(knee-hip,axis=-1)+np.linalg.norm(ankle-knee,axis=-1)
        cap=np.sqrt(np.maximum(0,length**2-leg[:,:,2]**2))
        xy=np.linalg.norm(leg[:,:,:2],axis=-1)
        target[:,:,:2]=hip[:,:,:2]+leg[:,:,:2]*np.minimum(1.,cap/np.maximum(xy,1.e-10))[:,:,None]
        line=unit(ankle-hip);perp=knee-hip-line*((knee-hip)*line).sum(-1,keepdims=True)
        bend=unit((1-w[:,:,None])*unit(perp)+w[:,:,None]*poles(t));bend[w<1.e-10]=np.nan
        add=solve_leg(b,t,s['lowest_steel_m'][:,:,2],np.ones(len(t),bool),target-ankle,axis,bend_pole=bend,full_reach=True)[0]
        step=Rotation.from_matrix((ga.swapaxes(-1,-2)@newR@R.swapaxes(-1,-2)@ga).reshape(-1,3,3))
        add[:,4:]=(Rotation.from_rotvec(add[:,4:].reshape(-1,3))*step).as_rotvec().reshape(-1,2,3)
        add*=np.tile(w>1.e-10,(1,3))[:,:,None]
        vec[ii]=(Rotation.from_rotvec(vec[ii].reshape(-1,3))*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(-1,6,3)
    q=curve_for(q,times,vec);b.curve=curve_for(q,times,vec,True)
    _,_,final=full_audit(ref,b,mode,shell)
    print('final between controls',final,flush=True)
    report=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    report['inter_control_clearance']=dict(parent=initial,current=final)
    doc['single_programme_joint_trajectory']=report;write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(detail_vectors=vec,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(BASE/name,OUT/name)
    write(OUT/'fit_summary.json',report)


if __name__=='__main__':
    run()
