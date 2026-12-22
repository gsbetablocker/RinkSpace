"""Fit absolute skate motion through crossings with material and inertial observations."""
import json
import shutil
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, RotationSpline
from runner_image_review import WORK, digest, write
from fit_single_motion import LEG, save, bind, prepared
from joint_source_objective import tensor as T, matrix, qexp
from query_single_motion import ProgrammeMotion
from runner_leg_contact import leg_geometry, solve_leg, unit
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference, curve_metadata
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from calibration.program_tracking.body_tracking.skate_physics import batch_features

BASE=WORK/'crossing_motion'
OUT=WORK/'tracked_motion'
WINDOWS=((46.72,47.76),(186.94,188.10))


def transition(t):
    u=np.clip(t,0,1)
    return u*u*(3-2*u)


def fit(m,b,interval,marks,weights,cond):
    ids=np.flatnonzero((m.pts>=round(interval[0]*12800))&(m.pts<=round(interval[1]*12800)))
    src=m.pts[ids]/12800.;cam=m.camera
    samples=[];uv=[];jac=[]
    for i,sec in zip(ids,src):
        tau=cam.readout_times(np.array([i]))[0]
        grid=sec+tau*np.linspace(-.5,.5,5)
        _,shoe,line=m.nodes(grid)
        geo=np.concatenate([shoe[:,0,[0,1,5,3]],line[:,0,::4]],axis=1)
        variants=[geo]+[geo+.001*axis/b.ratio for axis in np.eye(3)]
        native=row_project(cam,i,np.concatenate(variants,axis=1))[0][:,:2]
        p,*d=np.split(native,4);uv.append(p);jac.append(np.stack([(j-p)/.001 for j in d],axis=-1))
        samples.append(sec+tau*(p[:,1].mean()/1079.-.5))
    times=np.array(samples);s=b(times);geom=leg_geometry(b,times)[0]
    hip,knee,ankle=(xyz[:,0] for xyz in geom)
    orig=s['origin_m'][:,0];rr=s['boot_rotation'][:,0];anchor=b.ankle_in_shoe[0]*b.ratio
    body,gear,line=m.nodes(times)
    verts=np.concatenate([gear[:,0,[0,1,5,3]],line[:,0,::4]],axis=1)*b.ratio
    rest=np.einsum('ij,vj->vi',rr[0].T,verts[0]-orig[0])
    template=m.ref.binding.packet()['template']
    metal=np.vstack([f['points'] for f in template['contact_point_groups'] if f['semantic'] in ('runner','toe_pick')])
    metal=T(metal[ConvexHull(metal).vertices]*b.ratio)
    p0=T(orig-orig[0]);h=T(hip-orig[0]);zero=orig[0,2]
    R0=T(rr);raw=T(marks[ids]);w=T(weights[ids]);J=T(jac);pixel=T(uv)
    base=T(verts-orig[0]);local=T(rest);anc=T(anchor)
    reach=T(np.linalg.norm(knee-hip,axis=1)+np.linalg.norm(ankle-knee,axis=1))
    on=T(cond[ids,0]);ramp=T(transition((times-times[0])/.12)*transition((times[-1]-times)/.12))
    p=torch.nn.Parameter(torch.zeros_like(p0));omega=torch.nn.Parameter(torch.zeros_like(p0))
    opt=torch.optim.Adam([p,omega],lr=.035)
    def rho(x,scale):
        return 2*scale**2*(torch.sqrt(1+x.square()/scale**2)-1)
    for step in range(361):
        R=R0@matrix(qexp(omega*ramp[:,None]))
        O=p0+.12*p*ramp[:,None]
        low=O[:,2]+zero+(R[:,2]@metal.T).min(1).values
        lift=(-low*on+(-low).clamp_min(0)*(1-on))*ramp
        O=O+torch.stack([lift*0,lift*0,lift],1)
        points=O[:,None]+torch.einsum('nij,vj->nvi',R,local)
        pix=pixel+torch.einsum('nvij,nvj->nvi',J,points-base)
        d=(pix[:,:4]-raw[:,:4]).norm(dim=-1)
        wp=w[:,:4]*T([.12,.75,2.,1.2])
        sem=(rho(d,4)*wp).sum()/wp.sum().clamp_min(1)
        e=pix[:,5:]-pix[:,4:-1];off=raw[:,4:,None]-pix[:,None,4:-1]
        frac=((off*e[:,None]).sum(-1)/e.square().sum(-1)[:,None].clamp_min(1.e-8)).clamp(0,1)
        dist=(off-frac[...,None]*e[:,None]).square().sum(-1).min(-1).values.clamp_min(1.e-8).sqrt()
        steel=(rho(dist,3)*w[:,4:]).sum()/w[:,4:].sum().clamp_min(1)
        no_mark=(1-w.max(1).values)
        screen=((pix-pixel).square().sum(-1).mean(1)*(.018+.10*no_mark)).mean()
        A=O+R@anc
        limit=((A-h).norm(dim=1)-reach+.001).clamp_min(0)
        # Differences of the world material path include the incoming motion.
        # Smoothing only a correction leaves inherited depth reversals intact.
        mass=(O.diff(n=2,dim=0).square().sum(1)*2.0e5).mean()
        turn=(R.diff(n=2,dim=0).square().sum((1,2))*1800).mean()
        steady=(O.diff(n=3,dim=0).square().sum(1)*7.e4).mean()
        pose=.8*(omega*ramp[:,None]).square().sum(1).mean()+120*(O-p0).square().sum(1).mean()
        loss=3*sem+3*steel+screen+mass+steady+turn+pose+1.e6*limit.square().mean()
        if step<360:
            opt.zero_grad();loss.backward();opt.step()
            if step in (180,280,335):opt.param_groups[0]['lr']*=.45
    O=O.detach().cpu().numpy()+orig[0];R=R.detach().cpu().numpy()
    return times,CubicSpline(times,O,bc_type='natural'),RotationSpline(times,Rotation.from_matrix(R))


def main():
    OUT.mkdir(exist_ok=True);m=ProgrammeMotion(BASE)
    b=BladeTrajectory(BASE/'trajectory.npz');q=m.ref.absolute_curve
    with np.load(BASE/'visible_observations.npz') as f:marks,weights=f['material_uv'],f['weight']
    with np.load(BASE/'modes.npz') as f:mode=dict(f)
    cond=mode['conditional_foot']
    vec=q.detail.vectors.copy();sec=q.detail.seconds+b.source_origin;src=mode['pts']/12800.
    axis=authored_bases(m.ref.body.J)[:2,:,0];plans=[]
    for interval in WINDOWS:
        times,location,rotation=fit(m,b,interval,marks,weights,cond)
        ids=np.flatnonzero((sec>=times[0])&(sec<=times[-1]));t=sec[ids]
        blend=transition((t-times[0])/.12)*transition((times[-1]-t)/.12)
        state=b(t);R=state['boot_rotation'][:,0];oldO=state['origin_m'][:,0]
        goalO=oldO+(location(t)-oldO)*blend[:,None]
        change=Rotation.from_matrix(R.swapaxes(-1,-2)@rotation(t).as_matrix()).as_rotvec()
        newR=R@Rotation.from_rotvec(change*blend[:,None]).as_matrix()
        _,(_,_,ga)=leg_geometry(b,t)
        rot=Rotation.from_matrix(ga[:,0].swapaxes(-1,-2)@newR@R.swapaxes(-1,-2)@ga[:,0])
        vec[ids,4]=(Rotation.from_rotvec(vec[ids,4])*rot).as_rotvec()
        plans.append((ids,goalO,newR,blend))
    part=np.r_[0,LEG]
    b.curve=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,part],q.edge_reference_quaternion[:,part],
                                detail=JointRotationDetail(np.arange(1,7),q.detail.seconds,vec))
    shell=m.ref.binding.deform(m.ref.binding.packet()['upper'],m.ref.binding.rigid_upper_shape[None])[0]
    for ids,origins,rotations,blends in plans:
        for ii in np.array_split(np.arange(len(ids)),(len(ids)+255)//256):
            ix=ids[ii];t=sec[ix];s=b(t);orig=origins[ii];rr=rotations[ii]
            (hip,knee,ankle),_=leg_geometry(b,t)
            shift=orig+(rr@(b.ankle_in_shoe[0]*b.ratio))-ankle[:,0]
            low=s['lowest_steel_m'][:,:,2]
            feat=batch_features(m.ref.binding,s['boot_rotation'],s['origin_m']/b.ratio)
            shell_low=s['origin_m'][:,:,2]+np.einsum('nfj,fvj->nfv',s['boot_rotation'][:,:,2],shell).min(-1)*b.ratio
            floor=np.minimum(feat['height'].min(-1),shell_low)[:,0]
            candidate=low[:,0]+shift[:,2];weight=np.interp(t,src,cond[:,0].astype(float))
            wanted=np.maximum(np.maximum(0,candidate)*(1-transition(weight)),low[:,0]-floor)
            target=low.copy();target[:,0]=wanted*blends[ii]+low[:,0]*(1-blends[ii])
            dx=np.zeros_like(ankle);dx[:,0,:2]=shift[:,:2]
            direction=unit(ankle-hip);pole=unit(knee-hip-direction*((knee-hip)*direction).sum(-1,keepdims=True))
            pole[:,1]=np.nan
            d=solve_leg(b,t,target,np.ones(len(t),bool),dx,axis,bend_pole=pole,full_reach=True)[0]
            for j in (0,2,4):vec[ix,j]=(Rotation.from_rotvec(vec[ix,j])*Rotation.from_rotvec(d[:,j])).as_rotvec()
    q=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,
                          JointRotationDetail(LEG,q.detail.seconds,vec))
    ref,_,_,doc,packet=bind(prepared,BASE/'source.json',BASE/'candidate.npz')
    report=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    report['crossing_world_motion']=dict(parent=digest(BASE/'candidate.npz'),intervals=WINDOWS)
    doc['single_programme_joint_trajectory']=report;write(OUT/'source.json',doc)
    save(OUT,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(BASE/'trajectory.npz') as z:compact=dict(z)
    compact.update(detail_vectors=vec,candidate_sha256=digest(OUT/'candidate.npz'))
    np.savez_compressed(OUT/'trajectory.npz',**compact)
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(BASE/name,OUT/name)
    write(OUT/'fit_summary.json',report)


def close_floor():
    from fit_single_motion import contact_projection
    final=WORK/'tracked_ice';final.mkdir(exist_ok=True)
    ref,_,_,doc,packet=bind(prepared,OUT/'source.json',OUT/'candidate.npz')
    report=json.loads((OUT/'fit_summary.json').read_text('utf8'))
    with np.load(OUT/'modes.npz') as z:mode=dict(z)
    src=mode['pts']/12800.;q=ref.absolute_curve;b=BladeTrajectory(OUT/'trajectory.npz')
    window=[(a-.12,c+.12) for a,c in WINDOWS]
    ts=np.concatenate([np.arange(round(a*1600),round(c*1600)+1)/1600 for a,c in window])
    shell=ref.binding.deform(ref.binding.packet()['upper'],ref.binding.rigid_upper_shape[None])[0]
    readings=[]
    for step in range(8):
        q=contact_projection(ref,q,mode,report['joint']['stature_ratio'],preserve_bend=True,windows=window)
        ids=np.r_[0,LEG]
        b.curve=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls[:,ids],q.edge_reference_quaternion[:,ids],
                                    detail=JointRotationDetail(np.arange(1,7),q.detail.seconds,q.detail.vectors))
        residual=[]
        for tt in np.array_split(ts,(len(ts)+255)//256):
            s=b(tt);R=s['boot_rotation'];O=s['origin_m']
            h=s['lowest_steel_m'][:,:,2]
            low=batch_features(ref.binding,R,O/b.ratio)['height'].min(-1)
            skin=O[:,:,2]+np.einsum('nfj,fvj->nfv',R[:,:,2],shell).min(-1)*b.ratio
            i=np.searchsorted(src,tt+1.e-10,'right')-1;j=i+1
            stable=mode['conditional_foot'][i]&mode['conditional_foot'][j]
            exact=abs(tt-src[i])<1.e-9;stable[exact]=mode['conditional_foot'][i[exact]]
            residual.extend(np.maximum(np.where(stable,abs(h),0),-np.minimum(low,skin)).max(1))
        residual=np.array(residual);maximum=float(residual.max())
        bad=ts[residual>.000075]-b.source_origin
        readings.append(dict(worst_m=maximum,failed_times=len(bad)))
        print('crossing contact',readings[-1],flush=True)
        if not len(bad):break
        knots=np.sort(np.r_[q.detail.seconds,bad]);knots=knots[np.r_[True,np.diff(knots)>1.e-9]]
        q=AbsoluteMotionCurve(q.knots,q.position_controls,q.rotation_controls,q.edge_reference_quaternion,q.axial_rotation,
                              JointRotationDetail(LEG,knots,q.detail._spline(knots)))
    report['crossing_contact_projection']=readings
    doc['single_programme_joint_trajectory']=report;write(final/'source.json',doc)
    save(final,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(OUT/'trajectory.npz') as z:compact=dict(z)
    compact.update(position=q.position_controls,detail_vectors=q.detail.vectors,detail_seconds=q.detail.seconds,
                   candidate_sha256=digest(final/'candidate.npz'))
    np.savez_compressed(final/'trajectory.npz',**compact)
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(OUT/name,final/name)
    write(final/'fit_summary.json',report)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contact',action='store_true')
    (close_floor if parser.parse_args().contact else main)()
