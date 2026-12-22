"""Resolve restored knee/ankle reversals under the native per-foot visibility test."""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

from articulation_refit import UPPER, quats, ramp_from, unit
from articulation_material_refit import MaterialReadback, mat, post, logrot, score_batch, start_reader
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write


BASE=WORK/'final_articulation'
GUIDE=WORK/'observed_surface_motion'
OUT=WORK/'programme_pose'


def accel(r):
    inc=np.rad2deg(logrot(r[:-1].swapaxes(-1,-2)@r[1:]))
    return np.pad(np.linalg.norm(np.diff(inc,axis=0),axis=-1),((1,1),(0,0)))


def fit(pool):
    OUT.mkdir(exist_ok=True)
    m=ProgrammeMotion(BASE);clock=m.pts/12800.;n=len(clock)
    with np.load(BASE/'trajectory.npz') as z:fields={k:z[k] for k in z if k.startswith('csk_')}
    with np.load(GUIDE/'trajectory.npz') as z:
        wanted=mat(z['csk_leg_frame_quat'])
        wanted_pole=z['csk_pole']
    with np.load(BASE/'result.npz') as z,np.load(GUIDE/'result.npz') as g:
        lower=[0,1,3,4,6,7]
        prior=accel(z['local_R_mid'][:,lower]);reference=accel(g['local_R_mid'][:,lower])
        r=z['native_body_FK_world_R_mid']
        realized=r[:,0,None,None].swapaxes(-1,-2)@r[:,[[1,2],[4,5]]]
        pos=z['native22_world_mid'];axis=unit(pos[:,7:9]-pos[:,1:3])
        radial=pos[:,4:6]-pos[:,1:3]
        actual_pole=unit(radial-axis*(radial*axis).sum(-1,keepdims=True))
        elbow_frame=r[:,18];wrist=z['COCO_world_mid'][:,9]
    # Restore the registered left cuff at 138.92 s by a continuous small
    # elbow rotation. Its source observation is independent of the detector.
    with np.load(BASE/'body_projection_review.npz') as z:uv=z['current'][:,9]
    i=abs(clock-138.92).argmin();ratio=m.ref.binding.ratio
    jac=m.camera.with_jacobian(wrist[None,i:i+1]/ratio,[i])[1][0,0]/ratio
    d=jac@np.cross(elbow_frame[i].T,wrist[i]-pos[i,18]).T
    correction=d.T@np.linalg.solve(d@d.T+np.eye(2)*4,np.array([1013,327])-uv[i])
    local=mat(fields['csk_pose_quat']);k=list(UPPER).index(18)
    near=np.flatnonzero(abs(clock-138.92)<.19)
    local[near,k]=post(local[near,k],np.exp(-.5*((clock[near]-138.92)/.07)**2)[:,None]*correction)
    fields['csk_pose_quat']=quats(local)
    bad=((prior>45)&(prior>reference+16)).reshape(n,3,2).any(1)
    in_span=distance_transform_edt(~bad.any(1))<=12
    spans=np.flatnonzero(np.diff(np.r_[False,in_span,False])).reshape(-1,2)
    gain=np.stack([1.-ramp_from(bad[:,f],1,7) for f in (0,1)],axis=1)
    base_w=fields['csk_leg_fit_weight']
    fields['csk_axial_weight']=np.repeat(base_w[:,None],2,axis=1)
    base_guide=mat(fields['csk_leg_frame_quat'])
    changed=('csk_leg_frame_quat','csk_pole','csk_leg_fit_weight','csk_axial_weight')
    ids=np.flatnonzero(in_span)
    # Use the accepted candidate's exact camera/hip/boot curves for every
    # trial. Only the knee plane and the axial rotations about the two bones
    # need testing. A shin may hide the opposite skate during a crossover.
    mount=m.ref.continuous_skate_mount
    sec=fields['csk_seconds']
    broad=np.flatnonzero(distance_transform_edt(~in_span)<=2)
    def motion(data):
        mount.leg_frames=CubicSpline(sec,data['csk_leg_frame_quat'],bc_type='natural')
        mount.pole=CubicSpline(sec,data['csk_pole'],bc_type='natural')
        mount.leg_weight=CubicSpline(sec,data['csk_leg_fit_weight'],bc_type='natural')
        mount.axial_weight=CubicSpline(sec,data['csk_axial_weight'],bc_type='natural')
        v=m.ref.at(clock[broad]-clock[0])['local_R'][:,lower]
        result=prior.copy()
        for group in np.split(np.arange(len(broad)),np.flatnonzero(np.diff(broad)>1)+1):
            result[broad[group[1:-1]]]=accel(v[group])[1:-1]
        return result
    def merit(a):
        return np.array([.70*np.max(a[l:h])+.20*np.percentile(a[l:h],98)+.10*np.sqrt(np.mean(a[l:h]**2)) for l,h in spans])
    baseline_score=merit(prior)
    options=[];labels=[];energy=[]
    weight0=fields['csk_axial_weight']
    pole0=fields['csk_pole']
    phasor=np.arctan2((np.cross(wanted_pole,actual_pole)*axis).sum(-1),(wanted_pole*actual_pole).sum(-1))
    for anchor in ('free','peak','preceding','following'):
        # Pin the smooth guide's offset over the window, never reinstate
        # noisy samples between the measured times.
        candidate_guide=wanted.copy();candidate_pole=wanted_pole.copy()
        if anchor!='free':
            for l,h in spans:
                for f in (0,1):
                    peak=l+np.max(prior[l:h,f::2]-reference[l:h,f::2],axis=-1).argmax()
                    peak+=dict(peak=0,preceding=-1,following=1)[anchor]
                    delta=logrot(wanted[peak,:,f].swapaxes(-1,-2)@realized[peak,:,f])
                    candidate_guide[l:h,:,f]=post(wanted[l:h,:,f],np.broadcast_to(delta,(h-l,2,3)))
                    a=phasor[peak,f]
                    candidate_pole[l:h,f]=wanted_pole[l:h,f]*np.cos(a)+np.cross(axis[l:h,f],wanted_pole[l:h,f])*np.sin(a)
        for parts in ((1,1,1),(0,1,1),(1,1,0),(1,0,1),(1,0,0),(0,1,0),(0,0,1)):
            for scale in (1.,.62,.32):
                gp=gain*parts[0]*scale
                gw=gain[:,None]*np.array(parts[1:])[None,:,None]*scale
                wp=base_w+(1-base_w)*gp;wf=weight0+(1-weight0)*gw
                amount=gw/np.maximum(wf,1.e-12)
                # Optical support can fix the bend plane while the thigh and
                # shank turn continuously around their own long axes.
                guide=quats(post(base_guide,logrot(base_guide.swapaxes(-1,-2)@candidate_guide)*amount[...,None]))
                guide*=np.where((guide*fields['csk_leg_frame_quat']).sum(-1)<0,-1.,1.)[...,None]
                data=dict(fields,csk_leg_frame_quat=guide,csk_pole=pole0+(candidate_pole-pole0)*(gp/np.maximum(wp,1.e-12))[...,None],
                          csk_leg_fit_weight=wp,csk_axial_weight=wf)
                options.append({k:v[ids].copy() for k,v in data.items() if k in changed})
                energy.append(merit(motion(data)));labels.append((anchor,parts,scale))
    energy=np.array(energy)
    judge=MaterialReadback(m)
    choices=np.full(len(spans),-1);best=baseline_score.copy()
    ordered=np.argsort(energy,axis=0)
    settled=np.zeros(len(spans),dtype=bool)
    position=np.full(n,-1);position[ids]=np.arange(len(ids))
    def combine(nums):
        packet=fields.copy()
        for k in changed:packet[k]=fields[k].copy()
        for h,(a,b) in enumerate(spans):
            v=nums[h]
            if v<0:continue
            for k in changed:packet[k][a:b]=options[v][k][position[a:b]]
        return packet
    with np.load(BASE/'pixel_errors.npz') as z,np.load(WORK/'body_rotation/pixel_errors.npz') as parent:
        difference=np.nan_to_num(np.stack([z[k]-parent[k] for k in ('boot','steel')],1),nan=0.)
        allowance=np.maximum(.90,difference.max((1,2))+.015)
    # Order the actual raster trials by their predicted physical benefit.
    # Keep the best feasible curve separately for every disjoint interval.
    for row in ordered:
        trial=row.copy()
        for j,v in enumerate(trial):
            if energy[v,j]>=best[j]-.08:settled[j]=True
        if settled.all():break
        trial[settled]=-1
        check=np.concatenate([np.arange(a,b) for j,(a,b) in enumerate(spans) if not settled[j]])
        data=combine(trial)
        scores=score_batch(pool,judge,data,check)
        for j,(a,b) in enumerate(spans):
            if settled[j]:continue
            if np.all(scores[a:b]<=allowance[a:b]):
                choices[j]=trial[j];best[j]=energy[trial[j],j];settled[j]=True
    result=combine(choices)
    for k in ('csk_leg_frame_quat','csk_pose_quat'):result[k]=quats(mat(result[k]))
    proof=dict(parent=digest(BASE/'candidate.npz'),intervals=[dict(source_seconds=clock[[a,b-1]].tolist(),
        before=float(baseline_score[i]),after=float(best[i]),adjustment=None if choices[i]<0 else labels[choices[i]]) for i,(a,b) in enumerate(spans)])
    summary=json.loads((BASE/'fit_summary.json').read_text('utf8'));summary['articulation_refit']['independent_leg_axes']=proof
    source=json.loads((BASE/'source.json').read_text('utf8'));source['single_programme_joint_trajectory']=summary
    write(OUT/'fit_summary.json',summary);write(OUT/'source.json',source)
    for name in ('candidate','trajectory'):
        with np.load(BASE/(name+'.npz')) as z:pkt=dict(z)
        pkt.update(result)
        if name=='candidate':pkt['source_evidence_sha256']=digest(OUT/'source.json')
        else:pkt['candidate_sha256']=digest(OUT/'candidate.npz')
        temp=OUT/(name+'.pending.npz');np.savez_compressed(temp,**pkt);temp.replace(OUT/(name+'.npz'))
    for k in ('modes.npz','visible_observations.npz'):shutil.copyfile(BASE/k,OUT/k)
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4,initializer=start_reader,initargs=(BASE,)) as pool:fit(pool)

