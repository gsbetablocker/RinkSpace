"""Fit competing contact paths on the same full-body model with named material evidence."""
import json,torch,numpy as np
from scipy.spatial.transform import Rotation
from joint_named_refit import NamedFit
from joint_hypotheses import schedules,initialise_grip
from joint_programme import mv,mean_where,T,array,log,AbsoluteMotionCurve,_exp,robust
from joint_evidence import WORK,digest,write
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

def run():
    fit=NamedFit('delivery');initialise_grip(fit);path=WORK/'named_delivery'
    with np.load(path/'candidate.npz') as z:main=curve_from_packet(z)
    with np.load(path/'modes.npz') as z:w=dict(z)
    with np.load(WORK/'delivery/candidate.npz') as z:base=curve_from_packet(z)
    regions,hyp=schedules(fit,w);window=np.zeros(fit.n,bool)
    for a,b in regions:window[a:b]=True
    active=np.zeros(len(fit.p),bool);active[np.unique(array(fit.idx)[window])]=True
    fit.delta.register_hook(lambda d:d*T(active[:,None,None]))
    heights=[];coms=[];allerr=[];files=[]
    for branch in range(2):
        p=main.position_controls.copy();r=main.rotation_controls.copy()
        prior=WORK/'delivery'/f'branch_{branch+1}_body_controls.npz'
        if prior.exists():
            with np.load(prior) as old:
                ii=old['control_ids'];ok=active[ii];ii=ii[ok]
                p[ii]+=old['position'][ok]-base.position_controls[ii]
                r[ii]=r[ii]@(base.rotation_controls[ii].transpose(0,1,3,2)@old['rotation'][ok])
        delta=np.concatenate([((p-fit.curve.position_controls)/.15)[:,None],
            Rotation.from_matrix((fit.curve.rotation_controls.transpose(0,1,3,2)@r).reshape(-1,3,3)).as_rotvec().reshape(len(p),22,3)],1)
        with torch.no_grad():fit.delta.copy_(T(delta))
        fit.phase_update()
        cp=w['contact'].copy();cp[window]=np.eye(4)[hyp[branch,window]];fit.contact=T(cp);fit.identity=T(w['identity'])
        on=fit.contact@fit.bits;observed=T(window[:,None]);lag=torch.zeros_like(on);q=3.
        adam=torch.optim.Adam([fit.delta],lr=.002)
        for it in range(81):
            adam.zero_grad();tot=0.;current=[]
            for a in range(0,fit.n,768):
                b=min(fit.n,a+768);l=max(0,a-2);sl=slice(l,b)
                if not window[sl].any():continue
                part=fit.loss(l,b);s=fit.state(sl);h=s['low']*100
                foot=observed[sl]*on[sl];air=observed[sl]*(1-on[sl])
                # Each assumed contacting foot has an individual multiplier. If enforcing
                # contact contradicts the source, the resulting image residual is kept.
                ground=mean_where(lag[sl]*h+.5*q*h.square(),foot)
                clearance=mean_where(robust((.2-h).clamp_min(0),.6),air)
                loss=(b-a)/fit.n*sum(part.values())+(ground+clearance)*window[l:b].sum()/window.sum()*4.
                loss.backward();tot+=float(loss.detach());current.append((sl,h.detach()))
            prior_loss=fit.regularizer();prior_loss.backward()
            if it in [0,40,80]:log('named_conditional',branch=branch,step=it,objective=tot)
            if it==80:break
            torch.nn.utils.clip_grad_norm_([fit.delta],35);adam.step()
            if it in [24,49]:
                for sl,h in current:lag[sl]=torch.clamp(lag[sl]+q*h,-32,32)*observed[sl]*on[sl]
                q*=1.4;adam.param_groups[0]['lr']*=.7
        d=array(fit.delta*fit.mask).astype('f8');p=main.position_controls.copy();r=main.rotation_controls.copy()
        p[active]=fit.curve.position_controls[active]+.15*d[active,0];r[active]=fit.curve.rotation_controls[active]@_exp(d[active,1:])
        alt=AbsoluteMotionCurve(main.knots,p,r,main.edge_reference_quaternion);alt.check_continuous_edge_update(main)
        patch=path/f'branch_{branch+1}_body_controls.npz';shoe=path/f'branch_{branch+1}_blades.npz'
        np.savez_compressed(patch,parent_sha256=digest(path/'candidate.npz'),control_ids=np.where(active)[0],position=p[active],
            rotation=r[active],decision_mask=window,conditioned_states=hyp[branch])
        with np.load(path/'trajectory.npz') as z:traj=dict(z)
        traj.update(position=p,rotations=r[:,[0,1,2,4,5,7,8]],candidate_sha256=digest(patch));np.savez_compressed(shoe,**traj)
        files.append(str(shoe));heights.append(BladeTrajectory(shoe)(fit.t)['lowest_steel_m'][...,2]*100)
        com=[];err=[]
        with torch.no_grad():
            for a in range(0,fit.n,384):
                sl=slice(a,min(fit.n,a+384));s=fit.state(sl);com.extend(array(s['com']))
                err.extend(np.where(array(fit.use[sl])>.5,np.linalg.norm(array(s['uv']-fit.target[sl]),axis=-1),np.nan))
        coms.append(np.asarray(com));allerr.append(np.asarray(err))
    rows=[]
    for a,b in regions:
        rows.append(dict(first_s=float(fit.t[a]),last_s=float(fit.t[b-1]),source_uncertain=bool(w['uncertain_source'][a:b].any()),n=int(b-a),
            states=[s[a:b].tolist() for s in hyp],peak_clearance_difference_cm=float(abs(heights[0][a:b]-heights[1][a:b]).max()),
            model_com_difference_cm=float(np.linalg.norm(coms[0][a:b]-coms[1][a:b],axis=-1).max()*100),
            raw_body_reprojection_median_px=[float(np.nanmedian(e[a:b])) if np.isfinite(e[a:b]).any() else None for e in allerr]))
    tag='_named_delivery';np.savez_compressed(WORK/('support_branches'+tag+'.npz'),pts=fit.pts,states=hyp,conditioned=window,lowest_cm=heights,body_pixel_error=allerr,com=coms)
    write(WORK/('support_branches'+tag+'.json'),dict(order=['腾空','左支撑','右支撑','双支撑'],n_ambiguous_exposures=int(window.sum()),
        conditional_solutions=files,method=digest(__file__),intervals=rows))
if __name__=='__main__':run()
