"""Fit the continuous distribution of limb axial rotation while preserving real distal rigid poses."""
import json,sys,shutil
from types import SimpleNamespace
import torch,numpy as np
from runner_image_review import ROOT,WORK,read_json,write,digest
from joint_programme import T,I,array,quat
from joint_source_objective import qmul,qexp,conj,Objective
from fit_transitions import bind,prepared
from source_joint_refit import save
from calibration.program_tracking.body_tracking.bone_axial_rotation import BoneAxialRotation
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,evaluate_curve,curve_metadata
from calibration.program_tracking.body_tracking.programme_joint_limits import JOINTS,NAMES,authored_bases
from calibration.program_tracking.body_tracking.skate_physics import fk_state

def run(suffix='',stage='native'):
    prefix={'guided':'optical_skates','observed':'visible_motion','shell':'reviewed_skates','paired':'rigid_edges','native':'whole_skates'}[stage]
    p=WORK/('skating_'+stage+suffix);dest=WORK/(prefix+suffix);dest.mkdir(exist_ok=True)
    ref,cam,_,doc,packet=bind(prepared,p/'source.json',p/'candidate.npz');curve=ref.absolute_curve
    chains=np.array([[1,4,7],[2,5,8],[16,18,20],[17,19,21]])
    axes=np.diff(ref.body.J[chains],axis=1);axes/=np.linalg.norm(axes,axis=2,keepdims=True)
    t=np.arange((len(ref.times)-1)*2+1)/100.+ref.times[0]
    # The global geometric constraints use actual time. Target neither an Euler angle
    # wrapping convention nor an independent per-frame hinge.
    eval0=evaluate_curve(curve,t);initial=T(quat(eval0['rotations']))
    B=curve.basis_sparse(t).tocsr();ix=np.clip(np.searchsorted(curve.knots,t,'right')-4,0,B.shape[1]-4)[:,None]+np.arange(4)
    wb=T(B[np.arange(len(t))[:,None],ix].toarray());idx=I(ix)
    state=SimpleNamespace(structure=(I(JOINTS),T(quat(authored_bases(ref.body.J)))),ranges=[])
    policy=read_json(ref.source_document['programme_structure']['policy'])['envelopes']
    for name in NAMES:
        cfg=policy[name.split('_')[-1]]
        state.ranges.append(tuple(T(np.deg2rad(cfg[k])) for k in ['flex_degrees','flex_grid_degrees','swing_axes_degrees','scale_degrees']))
    c=torch.nn.Parameter(torch.zeros((B.shape[1],4,2),device='cuda'))
    axis=T(axes);top,mid,end=chains.T
    fixed=np.unique(curve.basis_sparse(ref.times[ref.p['pts']/12800<=23.96]).indices)
    enable=np.ones((len(c),1,1),'f4');enable[fixed]=0.;enable=T(enable)
    opt=torch.optim.Adam([c],lr=.032)
    src=initial;history=[];best=None;best_score=float('inf')
    for it in range(301):
        opt.zero_grad(set_to_none=True)
        control=c*enable;angle=(wb[:,:,None,None]*control[idx]).sum(1)
        turns=qexp(angle[...,None]*axis)
        out=src.clone()
        upper=turns[:,:,0];lower=turns[:,:,1]
        out[:,top]=qmul(src[:,top],upper)
        out[:,mid]=qmul(qmul(conj(upper),src[:,mid]),lower)
        out[:,end]=qmul(conj(lower),src[:,end])
        domain=Objective.structure_loss(state,out)/len(t)
        # Among kinematically equivalent solutions favour small changes and a smooth
        # sharing of twist. All joint positions and the full distal frame remain fixed.
        prior=.010*angle.square().mean()+.9*angle.diff(dim=0).square().mean()+3.5*angle.diff(n=2,dim=0).square().mean()+.004*control.diff(dim=0).square().mean()
        loss=domain+prior
        if stage in ('paired','shell','observed','guided') and it%5==0 and float(loss.detach())<best_score:
            best_score=float(loss.detach());best=(control.detach().clone(),it)
        if it%50==0:
            history.append((it,float(domain.detach()),float(prior.detach())));print('anatomical rotation distribution',history[-1],flush=True)
        if it==300:break
        loss.backward();opt.step()
        if it in [165,245]:
            for g in opt.param_groups:g['lr']*=.45
    axial=BoneAxialRotation(chains,axes,array(best[0] if best else c*enable))
    fit=AbsoluteMotionCurve(curve.knots,curve.position_controls,curve.rotation_controls,curve.edge_reference_quaternion,axial)
    updated=absolute_reference(ref,fit);diff=0.;rot_error=0.;count=0
    grid=np.arange((len(ref.times)-1)*8+1)/400.+ref.times[0]
    for j in range(0,len(grid),160):
        tt=grid[j:j+160];zeros=np.zeros((len(tt),69));a=fk_state(ref,ref.at(tt),zeros);b=fk_state(updated,updated.at(tt),zeros)
        diff=max(diff,float(abs(a['native_world']-b['native_world']).max()*ref.binding.ratio),float(abs(a['O']-b['O']).max()*ref.binding.ratio))
        rot_error=max(rot_error,float(abs(a['R']-b['R']).max()),float(abs(a['frames'][:,[20,21]]-b['frames'][:,[20,21]]).max()));count+=len(tt)
    if max(diff,rot_error)>1e-8:raise ValueError(('axial invariance',diff,rot_error))
    proof=dict(method=digest(__file__),parent=digest(p/'candidate.npz'),domain_history=history,frame_samples=count,
        maximum_joint_boot_displacement_m=diff,maximum_distal_matrix_difference=rot_error,assumption='The distribution of long-axis rotation across a limb is weakly determined by a single view. Body surface, COM and joint envelope are evaluated again on the resulting native model.')
    if best:proof.update(retained_iteration=best[1],retained_total_objective=best_score)
    doc['limb_axial_rotation_fit']=proof;write(dest/'source.json',doc);write(dest/'axial_fit.json',proof)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None)
    prov.update(mode=dest.name,axial_fit=proof)
    save(dest,'candidate.npz',dict(packet,**{})|curve_metadata(fit),fit,updated,prov)
    with np.load(p/'trajectory.npz') as z:traj=dict(z)
    # Each chain has exactly unchanged distal origin and orientation for every real time.
    # The compact equipment function only needs the invariant lower-body base curve.
    traj['candidate_sha256']=digest(dest/'candidate.npz')
    np.savez_compressed(dest/'trajectory.npz',**traj)
    shutil.copyfile(p/'modes.npz',dest/'modes.npz');shutil.copyfile(p/'continuous_contact.json',dest/'continuous_contact.json')
if __name__=='__main__':run(*sys.argv[1:])
