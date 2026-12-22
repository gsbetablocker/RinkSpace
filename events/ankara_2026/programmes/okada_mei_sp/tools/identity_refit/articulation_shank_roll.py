"""Fit remaining axial shin flips against the actual rolling-row visible material."""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

import articulation_material_refit as material
from articulation_leg_motion import accel
from articulation_refit import quats, ramp_from, unit
from calibration.program_tracking.body_tracking.continuous_skate_mount import _swing
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write


BASE=WORK/'programme_pose'
OUT=WORK/'skater_replay'


def measure(trial):
    ids,foot,quat,weight=trial
    data=material.static_fields.copy()
    data['csk_leg_frame_quat']=data['csk_leg_frame_quat'].copy()
    data['csk_axial_weight']=data['csk_axial_weight'].copy()
    data['csk_leg_frame_quat'][ids,1,foot]=quat
    data['csk_axial_weight'][ids,1,foot]=weight
    return material.reader.score(data,ids)[ids]


def best_path(angle, original, allowed, gain, avoided):
    # State stores the last two rolls. Choose one path for the entire
    # interval, including the outgoing angular velocity at either end.
    effective=original[:,None]+gain[:,None]*(angle[None]-original[:,None])
    length,k=allowed.shape
    penalty=np.where(allowed,0.,1.e9)+avoided
    w=effective[1,:,None]-effective[0,None,:]
    cost=penalty[0,None,:]+penalty[1,:,None]+.05*w*w
    back=[]
    for t in range(2,length):
        v=effective[t,:,None]-effective[t-1,None,:]
        a=v[:,:,None]-w[None]
        trial=cost[None]+a*a
        pre=trial.argmin(-1)
        cost=np.take_along_axis(trial,pre[...,None],axis=-1)[...,0]+.05*v*v+penalty[t,:,None]+.006*effective[t,:,None]**2
        back.append(pre);w=v
    i,j=np.unravel_index(np.argmin(cost),cost.shape)
    path=[i,j]
    for pre in back[::-1]:
        i,j=j,pre[i,j]
        path.append(j)
    return np.array(path[::-1])


def run(pool):
    OUT.mkdir(exist_ok=True)
    m=ProgrammeMotion(BASE);clock=m.pts/12800.;n=len(clock)
    with np.load(BASE/'trajectory.npz') as z:fields={k:z[k] for k in z if k.startswith('csk_')}
    with np.load(BASE/'result.npz') as z,np.load(WORK/'observed_surface_motion/result.npz') as g:
        r=z['native_body_FK_world_R_mid'];current=z['local_R_mid'];reference=g['local_R_mid']
    with np.load(WORK/'observed_surface_motion/trajectory.npz') as z:guides=material.mat(z['csk_leg_frame_quat'])
    proof=[]
    for foot in (0,1):
        joints=[3+foot,6+foot]
        high=accel(current[:,joints]).max(1)
        earlier=accel(reference[:,joints]).max(1)
        bad=(high>70)&(high>earlier+28)
        if not bad.any():continue
        region=distance_transform_edt(~bad)<=12
        for lo,hi in np.flatnonzero(np.diff(np.r_[False,region,False])).reshape(-1,2):
            ix=np.arange(lo,hi)
            native=r[ix,0].transpose(0,2,1)@r[ix,4+foot]
            bone=unit(fields['csk_bones'][2,foot])
            target=guides[ix,1,foot]
            reference_frame=_swing(target@bone,native@bone)@target
            original=np.rad2deg(material.logrot(reference_frame.transpose(0,2,1)@native)@bone)
            gain=(1.-ramp_from(bad,2,7))[ix]
            # The shin and boot geometry meet at the same joint throughout.
            # Only rotation about that shin's own long axis is varied.
            old_guide=material.mat(fields['csk_leg_frame_quat'][ix,1,foot])
            old_weight=fields['csk_axial_weight'][ix,1,foot]
            weight=old_weight+(1-old_weight)*gain
            blend=gain/np.maximum(weight,1.e-12)
            def make(angle):
                goal=material.post(target,np.deg2rad(np.broadcast_to(angle,(len(ix),)))[:,None]*bone)
                actual=material.post(old_guide,material.logrot(old_guide.transpose(0,2,1)@goal)*blend[:,None])
                q=quats(actual)
                q*=np.where((q*fields['csk_leg_frame_quat'][ix,1,foot]).sum(-1)<0,-1.,1.)[:,None]
                return ix,foot,q,weight
            angle=np.unique(np.r_[np.arange(-140.,141.,5.),original.round(1)])
            grid=np.column_stack(list(pool.map(measure,[make(v) for v in angle])))
            base=material.reader.score(fields,ix)[ix] if hasattr(material,'reader') else material.MaterialReadback(m).score(fields,ix)[ix]
            threshold=np.maximum(.9,base+.01)
            best=(float(high[ix].max()),None,None)
            avoid=np.zeros_like(grid)
            for iteration in range(8):
                paths=[]
                for tolerance in (.08,.35,.65,.88):
                    permitted=grid<=np.minimum(threshold,tolerance)[:,None]+1.e-6
                    for j in range(len(ix)):
                        if not permitted[j].any():permitted[j]=grid[j]<=grid[j].min()+.05
                    path=best_path(angle,original,permitted,gain,avoid)
                    if not any(np.array_equal(p,path) for p in paths):paths.append(path)
                trials=[make(angle[path]) for path in paths]
                scores=list(pool.map(measure,trials))
                for path,trial,score in zip(paths,trials,scores):
                    _,_,qq,ww=trial
                    if np.any(score>threshold):
                        for j in np.where(score>threshold)[0]:avoid[j,np.abs(angle-angle[path[j]])<=3]+=18000.
                        continue
                    data=fields.copy()
                    for name in ('csk_leg_frame_quat','csk_axial_weight'):data[name]=fields[name].copy()
                    data['csk_leg_frame_quat'][ix,1,foot]=qq
                    data['csk_axial_weight'][ix,1,foot]=ww
                    from scipy.interpolate import CubicSpline
                    mount=m.ref.continuous_skate_mount
                    mount.leg_frames=CubicSpline(fields['csk_seconds'],data['csk_leg_frame_quat'],bc_type='natural')
                    mount.axial_weight=CubicSpline(fields['csk_seconds'],data['csk_axial_weight'],bc_type='natural')
                    fitted=m.ref.at(clock[ix]-clock[0])['local_R'][:,joints]
                    worst=float(accel(fitted)[2:-2].max())
                    if worst<best[0]:best=(worst,data,float(score.max()))
                if best[0]<55.:break
                if not np.any(avoid):break
            if best[1] is not None:fields=best[1]
            proof.append(dict(source_seconds=clock[[lo,hi-1]].tolist(),foot=foot,before=float(high[ix].max()),
                after=best[0],largest_source_material_worsening_px=best[2]))
    summary=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    summary['articulation_refit']['remaining_shank_roll']=proof
    source=json.loads((BASE/'source.json').read_text('utf8'));source['single_programme_joint_trajectory']=summary
    write(OUT/'source.json',source);write(OUT/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(BASE/(name+'.npz')) as z:pkt=dict(z)
        pkt.update(fields)
        if name=='candidate':pkt['source_evidence_sha256']=digest(OUT/'source.json')
        else:pkt['candidate_sha256']=digest(OUT/'candidate.npz')
        temp=OUT/(name+'.pending.npz');np.savez_compressed(temp,**pkt);temp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(BASE/name,OUT/name)
    print(proof,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4,initializer=material.start_reader,initargs=(BASE,)) as pool:run(pool)

