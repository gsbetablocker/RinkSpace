"""Condition the same whole-body trajectory on competing support histories and retain both fits."""
import json
from pathlib import Path
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from joint_evidence import WORK,BASE,digest
from joint_branch_summary import write
from joint_programme import JointFit,contiguous,T,array,robust,mean_where,log,_exp,AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet

def schedules(fit,weights):
    cp=weights['contact'];uncertain=weights['uncertain_source'].copy()
    unobserved=((fit.support.sum(1)==0)&(fit.flight==0)&(fit.ambiguity))
    uncertain|=unobserved&(cp.max(1)<.55)
    intervals=[];solutions=np.broadcast_to(cp.argmax(1),(2,len(cp))).copy()
    for shot in np.unique(fit.shots):
        for a,b in contiguous(uncertain&(fit.shots==shot)):
            marginal=cp[a:b].mean(0);left=max(a-1,0);right=min(b,len(cp)-1)
            old=cp[left].argmax() if fit.shots[left]==shot else marginal.argmax()
            new=cp[right].argmax() if fit.shots[right]==shot else marginal.argmax()
            if old!=new:
                # Retain early and late switches from the observation-weighted distribution
                # of a single change (the endpoints agree with the neighbouring segment).
                l=np.log(cp[a:b,old].clip(1e-6));r=np.log(cp[a:b,new].clip(1e-6))
                likelihood=np.r_[0,np.cumsum(l)]+np.r_[np.cumsum(r[::-1])[::-1],0]
                ww=np.exp(likelihood-likelihood.max());cdf=np.cumsum(ww)/ww.sum()
                for j,q in enumerate((.15,.85)):
                    cut=int(np.searchsorted(cdf,q));solutions[j,a:a+cut]=old;solutions[j,a+cut:b]=new
            else:
                # When neighbours agree, allow a second state inside the disputed window.
                ranking=np.argsort(marginal)[::-1];first=ranking[0];second=ranking[1]
                solutions[0,a:b]=first;solutions[1,a:b]=second
            if np.any(solutions[0,a:b]!=solutions[1,a:b]):intervals.append((a,b))
    return intervals,solutions

def run():
    fit=JointFit('delivery');directory=WORK/'delivery'
    initialise_grip(fit)
    with np.load(directory/'candidate.npz') as z:main=curve_from_packet(z)
    with np.load(directory/'modes.npz') as z:w=dict(z)
    intervals,hyp=schedules(fit,w);n=fit.n;window=np.zeros(n,bool)
    for a,b in intervals:window[a:b]=True
    ops=np.zeros(len(fit.p),bool)
    ops[np.unique(array(fit.idx)[window])]=True
    fit.delta.register_hook(lambda d:d*T(ops[:,None,None]))
    # Include neighbouring source observations and physical finite differences on both sides.
    padded=np.zeros(n,bool)
    for a,b in intervals:padded[max(0,a-5):min(n,b+5)]=True
    blocks=list(contiguous(padded));support=fit.bits
    active_count=max(1,padded.sum())
    base=np.concatenate([((main.position_controls-fit.curve.position_controls)/.15)[:,None,:],
        Rotation.from_matrix((fit.curve.rotation_controls.transpose(0,1,3,2)@main.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(ops),22,3)],axis=1)
    series=[];observed=[];gravity=[];paths=[]
    for branch in range(2):
        with torch.no_grad():fit.delta.copy_(T(base))
        cp=w['contact'].copy();cp[window]=np.eye(4)[hyp[branch,window]]
        fit.contact=T(cp);fit.identity=T(w['identity'])
        adam=torch.optim.Adam([fit.delta],lr=.0015)
        # Optimize only controls touched by a disagreement; all other exposures retain their
        # full-data solution, including their exact continuity constraints at the interval boundaries.
        for it in range(65):
            adam.zero_grad();total=0.
            for a,b in blocks:
                s=fit.state(slice(a,b));weights=T(window[a:b,None]);on=fit.contact[a:b]@support
                lowcm=s['low']*100
                grounded=mean_where(robust(lowcm,.7),on*weights)
                clear=mean_where(robust((.20-lowcm).clamp_min(0),.6),(1-on)*weights)
                parts=fit.loss(a,b);loss=(sum(parts.values())+grounded*12+clear*6)*(b-a)/active_count
                loss.backward();total+=float(loss.detach())
            prior=fit.regularizer();prior.backward()
            if it in [0,32,64]:log('conditional_branch',branch=branch,step=it,windows=len(intervals),objective=total)
            if it<64:
                torch.nn.utils.clip_grad_norm_([fit.delta],22);adam.step()
                if it==38:adam.param_groups[0]['lr']*=.4
        d=array(fit.delta*fit.mask).astype('f8')
        # Keep the unmodified controls bit-for-bit from the native solution.
        position=main.position_controls.copy();rotation=main.rotation_controls.copy()
        position[ops]=fit.curve.position_controls[ops]+d[ops,0]*.15
        rotation[ops]=fit.curve.rotation_controls[ops]@_exp(d[ops,1:])
        change=AbsoluteMotionCurve(main.knots,position,rotation,main.edge_reference_quaternion)
        change.check_continuous_edge_update(main)
        path=directory/f'branch_{branch+1}_blades.npz';paths.append(str(path))
        with np.load(directory/'trajectory.npz') as z:traj=dict(z)
        native=directory/f'branch_{branch+1}_body_controls.npz'
        np.savez_compressed(native,parent_sha256=digest(directory/'candidate.npz'),control_ids=np.flatnonzero(ops),
            position=position[ops],rotation=rotation[ops],decision_mask=window,conditioned_states=hyp[branch])
        traj.update(position=position,rotations=rotation[:,[0,1,2,4,5,7,8]],candidate_sha256=digest(native));np.savez_compressed(path,**traj)
        from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
        lowest=BladeTrajectory(path)(fit.t)['lowest_steel_m'][...,2]*100;series.append(lowest)
        errs=np.full((n,17),np.nan);com=np.full((n,3),np.nan)
        with torch.no_grad():
            for a,b in blocks:
                s=fit.state(slice(a,b));delta=array(s['uv']-fit.target[a:b]);use=array(fit.use[a:b])>.5
                errs[a:b]=np.where(use,np.linalg.norm(delta,axis=-1),np.nan);com[a:b]=array(s['com'])
        gravity.append(com);observed.append(errs)
    rows=[]
    for a,b in intervals:
        gap=abs(series[0][a:b]-series[1][a:b])
        rows.append(dict(first_s=float(fit.t[a]),last_s=float(fit.t[b-1]),source_uncertain=bool(w['uncertain_source'][a:b].any()),
            n=b-a,states=[s[a:b].tolist() for s in hyp],peak_clearance_difference_cm=round(float(gap.max()),3),
            model_com_difference_cm=round(float(np.nanmax(np.linalg.norm(gravity[0][a:b]-gravity[1][a:b],axis=1))*100),3),
            raw_body_reprojection_median_px=[round(float(np.nanmedian(y[a:b])),3) if np.isfinite(y[a:b]).any() else None for y in observed]))
    np.savez_compressed(WORK/'support_branches.npz',pts=fit.pts,states=hyp,conditioned=window,lowest_cm=np.array(series),body_pixel_error=np.array(observed),com=np.array(gravity))
    write(WORK/'support_branches.json',dict(order=['腾空','左支撑','右支撑','双支撑'],n_ambiguous_exposures=int(window.sum()),
        optimization_steps=64,conditional_solutions=paths,interpretation='两条条件运动学解；状态权重及切换分位数均非统计置信度。',intervals=rows))
def initialise_grip(fit):
    # JointFit.run normally installs this native source mask before evaluating its loss.
    with np.load(BASE/'result.npz') as z:interval=json.loads(str(z['grasp_relations_json']))['grip_interval']
    fit.grip_left=torch.as_tensor((fit.pts>=interval['start_pts'])&(fit.pts<=interval['end_pts'])&fit.train,device='cuda')

if __name__=='__main__':run()
