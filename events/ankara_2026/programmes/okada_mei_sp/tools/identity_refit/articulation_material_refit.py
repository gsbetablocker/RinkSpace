"""Refine the pose against native source readings where a limb hides a fitted shoe."""
import copy
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from articulation_refit import PARENT, UPPER, quats, ramp_from, unit
from fit_visible_flow import lift
from calibration.program_tracking.body_tracking.continuous_skate_mount import ContinuousSkateMount
from joint_review import Model
from query_single_motion import ProgrammeMotion
from review_single_motion import contour
from runner_image_review import ROOT, WORK, digest, write


BASE=WORK/'continuous_articulation'
OUT=WORK/'programme_articulation'


def log(event, **fields):
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(event=event,**fields))+'\n')
    print(event,fields,flush=True)


def mat(q):
    return Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)


def logrot(r):
    return Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec().reshape(*r.shape[:-2],3)


def post(r,delta):
    return r@Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(r.shape)


def source_bias(fields, model, pts, current, prior):
    clock=pts/12800.
    with np.load(BASE/'body_projection_review.npz') as z:uv=z['current']
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:raw=z['raw']
    with np.load(WORK/'visible_flow/limb_tracks.npz') as z:
        xy=z['xy'][:,13:15];ok=z['accepted'][:,13:15]
    knee=current['native22_world_mid'][:,4:6]
    hips=current['native22_world_mid'][:,1:3]
    ankles=current['native22_world_mid'][:,7:9]
    axis=unit(ankles-hips)
    ratio=model.ref.binding.ratio
    ids=np.arange(len(clock))
    jac=np.concatenate([model.camera.with_jacobian(knee[i]/ratio,i)[1] for i in np.array_split(ids,80)])/ratio
    d=np.cross(axis,knee-hips)
    deriv=(jac@d[...,None])[...,0]
    desired=raw[:,13:15,:2]-uv[:,13:15]
    err=np.linalg.norm(desired,axis=-1)
    trusted=ok&(raw[:,13:15,2]>=2)&(np.linalg.norm(raw[:,13:15,:2]-xy,axis=-1)<12)
    w=trusted*np.clip((err-10)/12,0,1)*np.clip((95-err)/35,0,1)
    z=fields['csk_leg_fit_weight']
    w*=z
    den=(deriv**2).sum(-1)
    angle=(np.nan_to_num(desired)*deriv).sum(-1)/(den+180)
    def blur(x):return gaussian_filter1d(x,2.0,axis=0,mode='nearest')
    angle=blur(w*angle.clip(-.14,.14))/(blur(w)+.35)*z
    pole=unit(fields['csk_pole']-axis*(fields['csk_pole']*axis).sum(-1,keepdims=True))
    fields['csk_pole']=pole*np.cos(angle[...,None])+np.cross(axis,pole)*np.sin(angle[...,None])
    upper=mat(fields['csk_pose_quat'])
    for sec,hand,point in [(47.24,0,[1153,412]),(125.66,1,None),(138.92,0,[1013,327]),(138.92,1,[817,360])]:
        i=abs(clock-sec).argmin()
        j=20+hand;elbow=18+hand
        xyz=current['COCO_world_mid'][i,9+hand]
        skin=current['native22_world_mid'][i,elbow]
        parent=current['native_body_FK_world_R_mid'][i,elbow]
        tangent=np.cross(parent.T,xyz-skin).T
        rows=model.camera.with_jacobian(xyz[None,None]/ratio,[i])[1][0,0]@tangent/ratio
        target=raw[i,9+hand,:2] if point is None else np.asarray(point)
        off=target-uv[i,9+hand]
        correction=rows.T@np.linalg.solve(rows@rows.T+np.eye(2)*16.,off)
        correction*=min(1.,.08/max(np.linalg.norm(correction),1.e-9))
        ids=np.flatnonzero(abs(clock-sec)<.2)
        k=list(UPPER).index(elbow)
        upper[ids,k]=post(upper[ids,k],correction[None]*np.exp(-.5*((clock[ids]-sec)/.055)**2)[:,None])
    fields['csk_pose_quat']=quats(upper)
    return axis


class MaterialReadback:
    def __init__(self,model):
        self.model=model
        self.renderer=Model.__new__(Model)
        self.renderer.ref=model.ref
        self.renderer.cam=model.camera
        self.renderer.raster=None
        self.renderer.ref._render_body_surface=copy.copy(model.ref.binding.surface)
        self.renderer.ref._render_body_surface._sample_double_cache=None
        with np.load(ROOT/'original_boot_envelopes.npz') as z:
            self.xy=z['contour'];self.ok=z['usable_points']
            np.testing.assert_array_equal(z['pts'],model.pts)
        with np.load(ROOT/'skater_motion_source_sides.npz') as z:self.sides=z['assigned']
        with np.load(WORK/'source_steel.npz') as z:self.steel=z['uv']
        with np.load(PARENT/'pixel_errors.npz') as z:
            self.previous=np.stack([z['boot'],z['steel']],axis=1)
            self.missing=np.stack([z['missed_boot'],z['missed_steel']],axis=1)

    def score(self, fields, ids):
        # Trials share the same rigid boot controls. Refresh only the
        # articulated curves, retaining the calibrated camera and boot splines.
        mount=self.model.ref.continuous_skate_mount
        sec=fields['csk_seconds']
        mount.pose=CubicSpline(sec,fields['csk_pose_quat'],bc_type='natural')
        mount.pole=CubicSpline(sec,fields['csk_pole'],bc_type='natural')
        mount.leg_frames=CubicSpline(sec,fields['csk_leg_frame_quat'],bc_type='natural')
        mount.leg_weight=CubicSpline(sec,fields['csk_leg_fit_weight'],bc_type='natural')
        mount.axial_weight=CubicSpline(sec,fields['csk_axial_weight'],bc_type='natural') if 'csk_axial_weight' in fields else None
        cost=np.zeros(len(self.model.pts))
        for chunk in np.array_split(ids,max(1,(len(ids)+15)//16)):
            if not len(chunk):continue
            for i,m in zip(chunk,self.renderer.masks(chunk)):
                for f in (0,1):
                    donors=np.flatnonzero(self.sides[i]==f)
                    for k in (0,1):
                        if k==0:
                            if not len(donors):continue
                            donor=donors[-1];points=self.xy[i,donor,self.ok[i,donor]]
                            if len(points)<8:continue
                            region=(m==2+f)|(m==4+f)
                        else:
                            points=self.steel[i,f];points=points[np.isfinite(points).all(-1)]
                            if not len(points):continue
                            region=m==4+f
                        tree=contour(region)
                        if tree is None:
                            if len(points)>self.missing[i,k,f]:cost[i]=max(cost[i],100.)
                        elif np.isfinite(self.previous[i,k,f]):
                            err=np.percentile(tree.query(points)[0],90)-self.previous[i,k,f]
                            cost[i]=max(cost[i],float(err))
        return cost


def start_reader(folder):
    global reader, static_fields
    cv2.setNumThreads(1)
    reader=MaterialReadback(ProgrammeMotion(folder))
    with np.load(folder/'trajectory.npz') as z:static_fields={k:z[k] for k in z if k.startswith('csk_')}


def read_chunk(data):
    updates,ids=data
    return ids,reader.score({**static_fields,**updates},ids)[ids]


def score_batch(pool, judge, controls, indices):
    if pool is None:return judge.score(controls,indices)
    dynamic={k:controls[k] for k in ('csk_pose_quat','csk_pole','csk_leg_fit_weight','csk_leg_frame_quat','csk_axial_weight') if k in controls}
    scores=np.zeros(len(judge.model.pts))
    for ids,part in pool.map(read_chunk,[(dynamic,v) for v in np.array_split(indices,4) if len(v)]):
        scores[ids]=part
    return scores


def correct(fields, baseline, axis, prior_leg, protected, which):
    data=fields.copy()
    if not np.any(protected):return data
    proximity=1.-ramp_from(protected,1,8)
    def smooth_offset(delta):
        w=protected.astype(float).reshape(-1,*([1]*(delta.ndim-1)))
        def blur(x):return gaussian_filter1d(x,2.0,axis=0,mode='nearest')
        mean=blur(w*delta)/np.maximum(blur(w),1.e-10)
        return mean*proximity.reshape(w.shape)
    if which in ('upper','both','fallback'):
        upper=mat(fields['csk_pose_quat'])
        d=logrot(upper.swapaxes(-1,-2)@mat(baseline['csk_pose_quat']))
        if which=='fallback':
            d=d*(1.-ramp_from(protected,3,8))[:,None,None]
        else:d=smooth_offset(d)
        data['csk_pose_quat']=quats(post(upper,d))
    if which in ('legs','both'):
        guide=mat(fields['csk_leg_frame_quat'])
        data['csk_leg_frame_quat']=quats(post(guide,smooth_offset(logrot(guide.swapaxes(-1,-2)@prior_leg))))
        p=unit(fields['csk_pole']-axis*(fields['csk_pole']*axis).sum(-1,keepdims=True))
        old=unit(baseline['csk_pole']-axis*(baseline['csk_pole']*axis).sum(-1,keepdims=True))
        phi=smooth_offset(np.arctan2((np.cross(p,old)*axis).sum(-1),(p*old).sum(-1)))[...,None]
        data['csk_pole']=p*np.cos(phi)+np.cross(axis,p)*np.sin(phi)
    if which=='fallback':
        data['csk_leg_fit_weight']=np.minimum(fields['csk_leg_fit_weight'],ramp_from(protected,3,8)[:,None])
    return data


def run(pool=None):
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    m=ProgrammeMotion(BASE);pts=m.pts
    with np.load(BASE/'trajectory.npz') as z:fields={k:z[k] for k in z if k.startswith('csk_')}
    with np.load(PARENT/'trajectory.npz') as z:baseline={k:z[k] for k in ('csk_pose_quat','csk_pole')}
    with np.load(PARENT/'result.npz') as prior,np.load(BASE/'result.npz') as current:
        frames=prior['native_body_FK_world_R_mid']
        prior_leg=frames[:,0,None,None].swapaxes(-1,-2)@frames[:,[[1,2],[4,5]]]
        axis=source_bias(fields,m,pts,current,prior)
    judge=MaterialReadback(m)
    if (BASE/'pixel_errors.npz').exists():
        with np.load(BASE/'pixel_errors.npz') as b:
            diff=np.nan_to_num(np.stack([b['boot'],b['steel']],axis=1)-judge.previous,nan=0.).max((1,2))
            lost=(np.stack([b['missed_boot'],b['missed_steel']],axis=1)>judge.missing).any((1,2))
        tests=np.flatnonzero(distance_transform_edt(~((diff>.32)|lost))<=3)
    else:tests=np.arange(len(pts))
    log('start',model=digest(BASE/'candidate.npz'),exposures_to_render=len(tests))
    score=score_batch(pool,judge,fields,tests)
    safeguard=.72
    log('source_readback',samples=len(tests),above=int((score>safeguard).sum()),largest=float(score.max()))
    variants=('upper','legs','both','fallback')
    for iteration in range(3):
        bad=score>safeguard
        if not bad.any():break
        region=distance_transform_edt(~bad)<=13
        spans=np.flatnonzero(np.diff(np.r_[False,region,False])).reshape(-1,2)
        # Compare the same model clock and all nearby shoe exposures. Only
        # choose the old per-frame branch if the smoothly transported offsets
        # still lose visible material in this neighbourhood.
        ids=np.flatnonzero(region)
        original=score.copy() if len(tests)==len(pts) and iteration==0 else score_batch(pool,judge,fields,ids)
        best=original.copy();choice=np.full(len(spans),-1,dtype=int)
        proposals=[]
        for alt,name in enumerate(variants):
            proposed=correct(fields,baseline,axis,prior_leg,bad,name)
            proposals.append(proposed)
            still=[(a,b) for a,b in spans if np.max(best[a:b])>safeguard]
            if not still:break
            checked=np.concatenate([np.arange(a,b) for a,b in still])
            scores=score_batch(pool,judge,proposed,checked)
            for h,(a,b) in enumerate(spans):
                if np.max(best[a:b])<=safeguard:continue
                def rank(v):
                    excess=np.maximum(0,v[a:b]-safeguard)
                    return (int((excess>0).sum()),round(float(excess.max()),2),round(float(excess.sum()),2))
                if rank(scores)<rank(best):
                    choice[h]=alt;best[a:b]=scores[a:b]
            if np.max(best[region])<=safeguard:break
        for h,(a,b) in enumerate(spans):
            if choice[h]<0:continue
            for k in ('csk_pose_quat','csk_pole','csk_leg_frame_quat','csk_leg_fit_weight'):
                if k.endswith('_quat'):
                    # Choose quaternion signs consistently across piece joins.
                    q=proposals[choice[h]][k][a:b].copy()
                    sign=np.where((q[0]*fields[k][a]).sum(-1)<0,-1.,1.)
                    fields[k][a:b]=q*sign[...,None]
                else:fields[k][a:b]=proposals[choice[h]][k][a:b]
        for k in ('csk_pose_quat','csk_leg_frame_quat'):fields[k]=lift(fields[k])
        score=score_batch(pool,judge,fields,ids)
        log('iteration',iteration=iteration,regions=len(spans),above=int((score>safeguard).sum()),largest=float(score.max()),
            choices={v:int((choice==k).sum()) for k,v in enumerate(variants)})
    prior_key=digest(PARENT/'candidate.npz')
    summary=json.loads((BASE/'fit_summary.json').read_text('utf8'))
    summary['articulation_refit'].update(native_material_refinement=dict(start=digest(BASE/'candidate.npz'),
        source=digest(ROOT/'original_boot_envelopes.npz'),source_steel=digest(WORK/'source_steel.npz'),
        control='Choose upper-body or leg offsets by native row-time depth rendering against source footwear, preserving boot controls.',parent=prior_key))
    source=json.loads((BASE/'source.json').read_text('utf8'))
    source['single_programme_joint_trajectory']=summary
    write(OUT/'source.json',source);write(OUT/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(BASE/(name+'.npz')) as z:p=dict(z)
        p.update(fields)
        if name=='candidate':p['source_evidence_sha256']=digest(OUT/'source.json')
        else:p['candidate_sha256']=digest(OUT/'candidate.npz')
        temp=OUT/(name+'.pending.npz');np.savez_compressed(temp,**p);temp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(BASE/name,OUT/name)
    log('saved',sha256=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--surface-motion',action='store_true')
    cli.add_argument('--image-motion',action='store_true')
    args=cli.parse_args()
    if args.surface_motion:
        BASE=WORK/'body_surface_motion'
        OUT=WORK/'verified_articulation'
    if args.image_motion:
        BASE=WORK/'observed_surface_motion'
        OUT=WORK/'verified_articulation'
    with ProcessPoolExecutor(max_workers=4,initializer=start_reader,initargs=(BASE,)) as pool:
        run(pool)

