"""Reuse verified identical original-time projection chunks across a translation-only refinement."""
import os
import shutil
from pathlib import Path
import sys
import numpy as np
from runner_image_review import ROOT,WORK,digest,write
from runner_rasters import run
from fit_transitions import prepared,bind


def reuse(name,parent):
    old=WORK/parent;new=WORK/name
    oldkey=digest(old/'candidate.npz');newkey=digest(new/'candidate.npz')
    source=Path(__file__).with_name('whole_camera_overlay.py')
    suffix='_'+digest(source)[:8]
    oldfolder=old/('video_'+oldkey[:12]+suffix);newfolder=new/('video_'+newkey[:12]+suffix);newfolder.mkdir(exist_ok=True)
    with np.load(old/'trajectory.npz') as a,np.load(new/'trajectory.npz') as b:
        for key in a.files:
            if key not in ('position','candidate_sha256','detail_vectors'):np.testing.assert_array_equal(a[key],b[key])
        knots=a['knots'];changed=np.flatnonzero((a['position']!=b['position']).any(axis=1));origin=float(a['origin_s'])
    with np.load(old/'candidate.npz') as a,np.load(new/'candidate.npz') as b:
        for key in a.files:
            if key not in ('absolute_position_controls','absolute_seed_position_controls','source_evidence_sha256','joint_source_fit_json','detail_vectors'):
                np.testing.assert_array_equal(a[key],b[key])
    ref,cam,*_=bind(prepared,new/'source.json',new/'candidate.npz')
    pts=ref.p['pts'];q=pts/12800-origin
    # Include every native readout knot and its row interpolation. A control is
    # identically zero outside [knot_i,knot_(i+4)] for the clamped cubic basis.
    half=abs(cam.readout_times(np.arange(len(pts))))*.5+.001
    same=np.ones(len(pts),bool)
    for i in changed:same&=(q+half<knots[i])|(q-half>knots[i+4])
    from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve
    previous,*_=bind(prepared,old/'source.json',old/'candidate.npz')
    for a in range(0,len(pts),60):
        ii=np.arange(a,min(a+60,len(pts)))
        sample=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        ra=evaluate_curve(ref.absolute_curve,sample.ravel());rb=evaluate_curve(previous.absolute_curve,sample.ravel())
        for field in ['P','rotations']:
            equal=(ra[field]==rb[field]).reshape(len(ii),-1).all(1);same[ii]&=equal
    with np.load(old/'result.npz') as a,np.load(new/'result.npz') as b:
        for key in ('source_pts','COCO_uv','equipment_uv','source_uv_native','source_observation_objective_use','native_body_local_R_mid'):
            left,right=a[key],b[key]
            if left.shape!=right.shape:raise ValueError(key)
            eq=(left==right)|((np.isnan(left))&(np.isnan(right)))
            same&=eq.reshape(len(pts),-1).all(1)
    chunks=[]
    for i in range(0,len(pts),224):
        j=min(len(pts),i+224);stem=f'{i:05}_{j:05}'
        if not same[i:j].all() or not all((oldfolder/(stem+ext)).exists() for ext in ('.mp4','.npz')):continue
        with np.load(oldfolder/(stem+'.npz')) as z:
            if not all(k in z for k in ('new_boot90','full_iou','steel90')):continue
        row=dict(first_pts=int(pts[i]),last_pts=int(pts[j-1]))
        for ext in ('.mp4','.npz'):
            src=oldfolder/(stem+ext);dst=newfolder/(stem+ext)
            if not dst.exists():
                try:os.link(src,dst)
                except OSError:shutil.copy2(src,dst)
            if digest(src)!=digest(dst):raise ValueError(('Different original-time chunk',stem))
            row[ext]=digest(dst)
        chunks.append(row)
    write(ROOT/(name+'_raster_reuse.json'),dict(parent=oldkey,candidate=newkey,identical_exposures=int(same.sum()),chunks=chunks,
        proof='Equal reference geometry, exact complete body pose at every one of the five exposure nodes used by the rasterizer, identical native camera, body and equipment projection crop controls, and matching original media and material measurement procedure.'))
    print('reused',len(chunks),'complete source intervals',flush=True)
    run(name)
if __name__=='__main__':reuse(*sys.argv[1:])
