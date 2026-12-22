"""Read saved trajectories through the native rolling-shutter camera and compare to the original."""
import json
import numpy as np
from runner_image_review import WORK, write, digest
from query_single_motion import ProgrammeMotion
from whole_camera_overlay import row_project
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.rebuild_exposure_body import MovingBodyProjectionDomainError
from visible_skate_input import PROGRAMME_READINGS
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory

OUT=WORK/'visible_programme'
PRIOR=WORK/'tracked_ice'


def distances(line,xy):
    edges=np.diff(line,axis=0)
    delta=xy[:,None]-line[None,:-1]
    u=np.clip((delta*edges).sum(2)/np.maximum(.0001,(edges**2).sum(1)),0,1)
    return np.linalg.norm(delta-u[:,:,None]*edges,axis=2).min(1)


def check(folder=OUT, prior=PRIOR, observations=OUT):
    models=[ProgrammeMotion(p) for p in (prior,folder)]
    cases=[(sec,f,r) for f,read in enumerate(PROGRAMME_READINGS) for sec,r in read.items()]
    records=[]
    for sec,f,r in sorted(cases):
        row=dict(seconds=sec,foot=f)
        for name,m in zip(('previous','current'),models):
            i=np.searchsorted(m.pts,round(sec*12800))
            tt=sec+m.camera.readout_times([i])[0]*np.linspace(-.5,.5,5)
            _,nodes,line=m.nodes(tt)
            uv=row_project(m.camera,i,np.concatenate((nodes[:,f],line[:,f]),axis=1))[0][:,:2]
            steel=distances(uv[6:],np.array([x for x in r[4:] if x is not None]))
            row[name]=dict(steel_px=steel.mean(),**{k:np.linalg.norm(uv[j]-r[x]) for k,j,x in
                          [('pick_px',5,2),('tail_px',3,3),('toe_node_px',1,1)] if r[x] is not None})
        records.append(row)
    m=models[1];compact=BladeTrajectory(folder/'trajectory.npz')
    t=m.pts/12800.;mid=(t[1:]+t[:-1])/2
    samples=np.sort(np.r_[t,mid,47.243,187.509])
    discrepancy=0;attachment_error=0;material_error=0;contact_px=[];support_rows=[]
    quaternion_bound=None
    with np.load(folder/'trajectory.npz') as packet:
        anchor=packet['csk_anchor']
        if 'csk_pose_quat' in packet:
            from scipy.interpolate import CubicSpline
            sec=packet['csk_seconds'];quats=packet['csk_pose_quat']
            curve=CubicSpline(sec,quats,bc_type='natural');slope=curve(sec,1)
            step=np.diff(sec)[:,None,None]/3.
            hull=np.stack([quats[:-1],quats[:-1]+slope[:-1]*step,quats[1:]-slope[1:]*step,quats[1:]],axis=1)
            axis=quats[:-1]+quats[1:];axis/=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1.e-14)
            quaternion_bound=float((hull*axis[:,None]).sum(-1).min())
            if quaternion_bound<=0:raise ValueError('An articulated rotation interval could become singular')
    with np.load(folder/'modes.npz') as modes:
        support=modes['conditional_foot'].copy();support[t<=23.96]=True
    with np.load(observations/'feet_fit.npz') as z:
        bands={str(k):float(z['band_px'][z['shot']==k][0]) for k in np.unique(z['shot'])}
        band=z['band_px']
    for tt in np.array_split(samples,90):
        native,sk,line=m.nodes(tt)
        c=compact(tt)
        xyz=c['running_edges_m'].mean(axis=2)
        discrepancy=max(discrepancy,float(np.abs(xyz-line*m.ref.binding.ratio).max()))
        material=np.stack([c['rear_m'],xyz[:,:,xyz.shape[2]//2],c['toe_pick_m']],axis=2)
        material_error=max(material_error,float(np.abs(sk[:,:,3:6]*m.ref.binding.ratio-material).max()))
        fitted_ankle=c['origin_m']+(c['boot_rotation']@anchor[...,None])[...,0]
        attachment_error=max(attachment_error,float(np.abs(native[:,7:9]*m.ref.binding.ratio-fitted_ankle).max()))
        i=np.clip(np.searchsorted(t,tt,side='right')-1,0,len(t)-1)
        next_i=np.where(np.abs(tt-t[i])<1e-9,i,np.minimum(i+1,len(t)-1))
        low=c['lowest_steel_m']
        frame=np.where(tt-t[i]<.010,i,next_i)
        jac=m.camera.with_jacobian(low/m.ref.binding.ratio,frame)[1]
        signed=low[...,2]*np.linalg.norm(jac[:,:,:,2],axis=-1)/m.ref.binding.ratio
        stance=support[i]&support[next_i]
        contact_px.append(np.maximum(0,np.where(stance,np.abs(signed),-signed)-band[frame,None]))
        support_rows.append(stance)
        if not np.isfinite(sk).all():raise ValueError('Nonfinite shoe pose')
    if max(discrepancy,attachment_error,material_error)>2e-6:
        raise ValueError(('Skate assembly disagreement',discrepancy,attachment_error,material_error))
    surface=m([m.start,47.243,118.683,138.924,187.509,m.end])
    np.testing.assert_allclose(surface['native55_m'][:,:22],surface['native22_m'],rtol=0,atol=1.e-9)
    local=np.einsum('nfji,nfkj->nfki',surface['boot_rotation'],surface['shoe_nodes_m']-surface['boot_origin_m'][:,:,None])
    rigid=float(np.max(np.abs(local-local[:1])))
    if rigid>1e-9 or not np.isfinite(surface['body_vertices_m']).all():
        raise ValueError('Rigid shoe or full surface mismatch')
    key=digest(folder/'candidate.npz')
    excess=np.concatenate(contact_px);stance=np.concatenate(support_rows)
    def outside(mask):
        x=excess[mask]
        i,f=np.unravel_index(np.argmax(np.where(mask,excess,-1)),excess.shape)
        return dict(samples=len(x),inside_fraction=float(np.mean(x==0)),outside_p95_px=float(np.percentile(x,95)),
                    largest_px=float(excess[i,f]),source_seconds=float(samples[i]),foot=['left','right'][f])
    write(folder/'physical_readings.json',dict(candidate_sha256=key,source_seconds=[float(t[0]),float(t[-1])],
          source_exposures=len(t),probe_times=len(samples),compact_full_maximum_difference_model_m=discrepancy,
          full_compact_material_node_difference_model_m=material_error,
          rigid_mount_numerical_difference_m=attachment_error,soft_band_excess=dict(support=outside(stance),other=outside(~stance)),
          fixed_shoe_node_numerical_difference_m=rigid,full_surface_queries=surface['source_seconds'].tolist(),
          source_tolerance_px_by_shot=bands,contact_interpretation='支撑时序沿用节目判断。容差来自同镜头可见材料的回投残差，冰面仅有容差外软惩罚。'))
    record=folder/'programme_review.json'
    previous=json.loads(record.read_text('utf8')) if record.exists() else {}
    if previous.get('candidate_sha256')!=key:previous={}
    write(record,dict(previous,candidate_sha256=key,previous=digest(prior/'candidate.npz'),marks=records,
                      continuous_body_quaternion_norm_lower_bound=quaternion_bound))
    for r in records:print(r['seconds'],r['foot'],[round(r[k]['steel_px'],2) for k in ('previous','current')],flush=True)


def body_review(folder=OUT, prior=PRIOR, observations=OUT):
    from single_motion_hands import HAND
    from joint_validation import stat
    models=[ProgrammeMotion(p) for p in (prior,folder)]
    with np.load(observations/'wholebody133.npz') as z:raw=z['raw']
    source=raw[:,np.r_[np.arange(17),91+HAND,112+HAND]]
    series=[]
    for m in models:
        uv=[]
        for ii in np.array_split(np.arange(len(raw)),104):
            tt=m.pts[ii,None]/12800+m.camera.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
            s=m.ref.at(tt.ravel()-m.start)
            coco=m.ref.world(s)['coco']
            hands=m.nodes(tt.ravel())[0][:,25:55]
            xyz=np.concatenate([coco,hands],1).reshape(len(ii),5,-1,3)
            try:
                uv.append(moving_projection(m.camera,xyz,ii)['uv'])
            except MovingBodyProjectionDomainError:
                uv.append(np.stack([row_project(m.camera,i,row)[0][:,:2] for i,row in zip(ii,xyz)]))
        series.append(np.concatenate(uv))
    np.savez_compressed(folder/'body_projection_review.npz',pts=m.pts,previous=series[0],current=series[1])
    good=source[:,:,2]>=2.
    subset={'face':slice(0,5),'shoulders':slice(5,7),'elbows':slice(7,9),'wrists':slice(9,11),'knees':slice(13,15),'finger_joints':slice(17,None)}
    errors=[np.linalg.norm(v-source[:,:,:2],axis=-1) for v in series]
    groups={k:{label:stat(err[:,s][good[:,s]]) for label,err in zip(('previous','current'),errors)} for k,s in subset.items()}
    wrists=[]
    for sec,j,xy in [(47.24,9,[1153,412]),(90.06,9,None),(125.66,10,None),(138.92,9,[1013,327]),(138.92,10,[817,360])]:
        i=np.searchsorted(m.pts,round(sec*12800))
        src=source[i,j,:2] if xy is None else np.array(xy)
        wrists.append(dict(seconds=sec,foot_or_hand='left' if j==9 else 'right',source_uv=src.tolist(),
                      role='RTMW' if xy is None else 'visible cuff estimate',previous_px=float(np.linalg.norm(series[0][i,j]-src)),current_px=float(np.linalg.norm(series[1][i,j]-src))))
    p=folder/'programme_review.json'
    report=json.loads(p.read_text('utf8'))
    assert report['candidate_sha256']==digest(folder/'candidate.npz')
    report.update(source_body_pixels=groups,wrist_checks=wrists)
    write(p,report)
    print(groups,wrists,flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model',type=Path,default=OUT)
    cli.add_argument('--parent',type=Path,default=PRIOR)
    cli.add_argument('--observations',type=Path,default=OUT)
    args=cli.parse_args()
    check(args.model,args.parent,args.observations)
    body_review(args.model,args.parent,args.observations)
