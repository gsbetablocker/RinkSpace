"""Remove residual hand excursions in depth while retaining native shoe visibility."""
import json
import shutil

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, median_filter
from scipy.spatial.transform import Rotation

from articulation_refit import PARENT, UPPER, quats, ramp_from
from articulation_material_refit import MaterialReadback, mat
from fit_visible_flow import hub, wm
from joint_source_objective import matrix, qexp
from joint_validation import JUMPS
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write
from visual_body_controls import Projection, T, rotate
from whole_camera_overlay import row_project


SOURCE=WORK/'verified_articulation'
OUT=WORK/'final_articulation'


def fit(folder, out):
    out.mkdir(exist_ok=True)
    model=ProgrammeMotion(folder);pts=model.pts;clock=pts/12800.;n=len(pts)
    ratio=model.ref.binding.ratio;project=Projection(model)
    with np.load(folder/'trajectory.npz') as z:
        fields={k:z[k] for k in z if k.startswith('csk_')}
    with np.load(PARENT/'result.npz') as z:
        old=z['native22_world_mid'];root=z['Q_world_mid'];p=old[:,0]
    pose=mat(fields['csk_pose_quat'])
    parents=model.ref.body.parents;bones=(model.ref.body.J-model.ref.body.J[parents])*model.ref.body.scale*ratio
    ids={int(k):i for i,k in enumerate(UPPER)}
    def fk(local):
        R={0:root};J={0:p}
        for k in UPPER:
            par=parents[k];J[k]=J[par]+(R[par]@bones[k]);R[k]=R[par]@local[:,ids[k]]
        return J,R
    J,R=fk(pose)
    def accel(x):
        loc=np.einsum('nji,nkj->nki',root,x-p[:,None])
        return [np.linalg.norm(np.diff(v,n=2,axis=0),axis=-1) for v in (loc,x)]
    orig,orig_world=accel(old[:,[18,19,20,21]])
    pos=np.stack([J[k] for k in (18,19,20,21)],axis=1)
    amp,world=accel(pos)
    raised=(amp>np.maximum(.12,1.2*orig+.018))&(world>np.maximum(.08,1.15*orig_world+.012))
    isolated=(amp>.18)&(amp>median_filter(amp,size=(15,1))*2.5)&(world>.12)
    peaks=np.pad(raised|isolated,((1,1),(0,0)))
    exclude=np.logical_or.reduce([(clock>=a-.05)&(clock<=b+.05) for _,a,b in JUMPS])
    peaks[exclude]=False
    # Select each anatomical arm separately, including both sides of cuts.
    active=peaks[:,:2]|peaks[:,2:]
    gain=np.stack([1.-ramp_from(active[:,f],2,8) for f in (0,1)],axis=1)
    gain[exclude]=0.
    mask=gain.max(axis=1)>0
    if not np.any(mask):
        for name in ('candidate.npz','trajectory.npz','source.json','fit_summary.json','modes.npz','visible_observations.npz'):
            shutil.copyfile(folder/name,out/name)
        return False
    ix=np.flatnonzero(distance_transform_edt(~mask)<=3);count=len(ix)
    contiguous=T(np.diff(ix)==1);triplet=contiguous[:-1]*contiguous[1:]
    actual=[];xyz=[]
    for a in np.array_split(ix,max(1,(count+31)//32)):
        times=clock[a,None]+model.camera.readout_times(a)[:,None]*np.linspace(-.5,.5,5)
        def points(t):
            state=model.ref.at(t-model.start)
            coco=model.ref.world(state)['coco'][:,7:11]
            fingers=model.nodes(t)[0][:,[30,45]]
            return np.concatenate((coco,fingers),axis=1)
        full=points(times.ravel()).reshape(len(a),5,6,3)
        actual.extend([row_project(model.camera,i,j)[0][:,:2] for i,j in zip(a,full)])
        xyz.extend(points(clock[a])*ratio)
    xyz=np.asarray(xyz)
    nodeids=[18,19,20,21,20,21]
    offset=T(np.stack([(R[k][ix].transpose(0,2,1)@(xyz[:,v]-J[k][ix])[...,None])[...,0]
        for v,k in enumerate(nodeids)],axis=1))
    native0=T(np.array(actual));base_t=T(pose[ix]);roots=T(root[ix]);pelvis=T(p[ix])
    correction=native0-project.proj(T(xyz)/ratio,ix)
    observed=np.load(WORK/'visible_programme/wholebody133.npz')['raw'][ix,7:11]
    target=T(np.nan_to_num(observed[:,:,:2]));old_err=(native0[:,:4]-target).norm(dim=-1)
    quality=T((observed[:,:,2]>=2)&np.isfinite(observed[:,:,:2]).all(-1))
    gain_t=T(gain[ix]);x=torch.nn.Parameter(torch.zeros((count,6,3),device=roots.device))
    sec=T(model.camera.readout_times(ix)/.02)[:,None,None]
    def row_term(u):
        d=u.diff(dim=0)*contiguous[:,None,None]
        alpha=sec*(u[...,1:].detach().clamp(0,1079)/1079.-.5)
        return alpha*torch.where(alpha>0,torch.cat((d,d[-1:])),torch.cat((d[:1],d)))
    base_roll=row_term(project.proj(T(xyz)/ratio,ix)).detach()
    def forward():
        jr={k:T(J[k][ix]) for k in (16,17)}
        rr={k:T(R[k][ix]) for k in (13,14)}
        local=base_t[:,[ids[k] for k in range(16,22)]]@matrix(qexp(x*gain_t.repeat(1,3)[:,:,None]))
        for k in range(16,22):
            par=parents[k]
            if k>=18:jr[k]=jr[par]+rotate(rr[par],T(bones[k]))
            rr[k]=rr[par]@local[:,k-16]
        native=torch.stack([jr[k] for k in nodeids],1)
        skin=native+rotate(torch.stack([rr[k] for k in nodeids],1),offset)
        uv=project.proj(skin/ratio,ix)
        return local,uv+correction+row_term(uv)-base_roll,native,skin
    opt=torch.optim.Adam([x],lr=.018)
    for step in range(180):
        if step in (95,145):opt.param_groups[0]['lr']*=.4
        opt.zero_grad();local,uv,points,skin=forward()
        body=torch.cat((points[:,:4],skin[:,4:]),1)
        pelvis_frame=rotate(roots[:,None].transpose(-1,-2),body-pelvis[:,None])
        def kinematic(path):
            acc=path.diff(n=2,dim=0).norm(dim=-1)
            return wm((acc.square()+4*(acc-.065).clamp_min(0).square()).mean(-1),triplet)
        pix=(uv-native0).norm(dim=-1)
        err=(uv[:,:4]-target).norm(dim=-1)
        loss=2.5*hub(pix,3.).mean()+wm(hub(err,4.),quality)+6*wm((err-old_err).clamp_min(0).square(),quality)
        loss+=26000*kinematic(body)+39000*kinematic(pelvis_frame)+120*x.square().mean()
        rel=local[:-1].transpose(-1,-2)@local[1:]
        loss+=5000*wm(rel.diff(dim=0).square().mean((1,2,3)),triplet)
        if not torch.isfinite(loss):raise ValueError('Non-finite wrist correction')
        loss.backward();opt.step()
    local=forward()[0].detach().cpu().numpy()
    final=pose.copy();final[np.ix_(ix,[ids[k] for k in range(16,22)])]=local
    final[~mask]=pose[~mask]
    # Read the actual material at every exposure whose shutter can see an
    # affected pose. Recover the already verified fit around a new occluder.
    baseq=fields['csk_pose_quat'];proposed=quats(final)
    test=np.flatnonzero(distance_transform_edt(~mask)<=6)
    judge=MaterialReadback(model);before=judge.score(fields,test)
    retain=np.ones(n)
    for _ in range(3):
        curve=proposed.copy()
        curve*=np.where((curve*baseq).sum(-1)<0,-1.,1.)[...,None]
        curve=baseq+retain[:,None,None]*(curve-baseq)
        curve/=np.linalg.norm(curve,axis=-1,keepdims=True)
        curve=quats(mat(curve))
        after=judge.score(dict(fields,csk_pose_quat=curve),test)
        trouble=(after>np.maximum(.74,before+.01))
        if not trouble.any():break
        retain=np.minimum(retain,ramp_from(trouble,4,5))
    else:
        curve=baseq.copy()
        for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
            if not trouble[max(0,a-5):min(n,b+5)].any():curve[a:b]=proposed[a:b]
        curve=quats(mat(curve))
    final=mat(curve);actual_j,_=fk(final)
    now,now_w=accel(np.stack([actual_j[k] for k in (18,19,20,21)],axis=1))
    proof=dict(start=digest(folder/'candidate.npz'),flagged=clock[active.any(axis=1)].tolist(),
        changed_exposures=int((np.max(np.abs(final-pose),axis=(1,2,3))>1.e-6).sum()),
        maximum_flagged_hand_elbow_second_difference_m=dict(before=float(amp[peaks[1:-1]].max()),current=float(now[peaks[1:-1]].max())),
        source_material_checks=len(test))
    summary=json.loads((folder/'fit_summary.json').read_text('utf8'))
    summary['articulation_refit']['residual_hand_motion']=proof
    source=json.loads((folder/'source.json').read_text('utf8'));source['single_programme_joint_trajectory']=summary
    write(out/'source.json',source);write(out/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(folder/(name+'.npz')) as z:pkt=dict(z)
        pkt['csk_pose_quat']=curve
        if name=='candidate':pkt['source_evidence_sha256']=digest(out/'source.json')
        else:pkt['candidate_sha256']=digest(out/'candidate.npz')
        temp=out/(name+'.pending.npz');np.savez_compressed(temp,**pkt);temp.replace(out/(name+'.npz'))
    for k in ('modes.npz','visible_observations.npz'):shutil.copyfile(folder/k,out/k)
    print(json.dumps(proof),flush=True)
    return True


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--probe',action='store_true')
    args=cli.parse_args()
    fit(WORK/'observed_surface_motion' if args.probe else SOURCE,WORK/'arm_motion_probe' if args.probe else OUT)

