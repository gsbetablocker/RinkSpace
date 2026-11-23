"""Select continuous corrections against native, depth-tested source pixels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
import review_single_motion as video
from runner_image_review import digest
from whole_pose_audit import BASE, OUT, log
from whole_pose_repair import save


def evaluate(task):
    global current
    file,block=task
    if current!=file:
        mount=video.motion.ref.continuous_skate_mount
        with np.load(file) as z:
            mount.set_anatomy(z['controls'],z['bones'])
            mount.pelvis_offset=None
            if 'pelvis_seconds' in z:mount.set_pelvis_offset(z['pelvis_seconds'],z['pelvis_offset_m'])
        current=file
    results=[]
    for i in range(0,len(block),6):
        ix=block[i:i+6]
        for j,mask in zip(ix,video.renderer.masks(ix)):
            obs,miss,iou=video.source_residual(j,mask)
            results.append([*obs.flatten(),*miss.flatten(),iou])
    return block,results


def initialize():
    global current
    video.start_worker(BASE);current=None


def baseline():
    with np.load(BASE/'pixel_errors.npz') as z:
        return np.column_stack([z[k] for k in ('boot','steel','missed_boot','missed_steel','body_iou')])


def scores(pool,file,ids,base):
    target=base.copy()
    jobs=[(file,ids[i:i+128]) for i in range(0,len(ids),128)]
    for i,rows in pool.map(evaluate,jobs):target[i]=rows
    return target


def gate():
    with np.load(OUT/'proposal.npz') as z:proposal=z['controls'];bones=z['bones']
    base=baseline();n=len(base);weights=np.ones(n)
    with np.load(BASE/'modes.npz') as z:t=z['pts']/12800.
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        previous=None
        iteration=0
        while True:
            path=OUT/f'optical_{iteration:02d}.npz'
            ctrl=proposal*weights[:,None]
            np.savez_compressed(path,controls=ctrl,bones=bones)
            # The shutter reads neighbouring Hermite segments. Recheck
            # their footprint after changing either end of an interval.
            changed=np.any(ctrl!=(0 if previous is None else previous),1)
            rows=np.flatnonzero(np.convolve(changed.astype(int),np.ones(7,dtype=int),'same')>0)
            if previous is None:actual=base.copy()
            result=scores(pool,path,rows,base)
            actual[rows]=result[rows]
            delta=np.nan_to_num(actual[:,:4]-base[:,:4],nan=0)
            missed=(actual[:,4:8]>base[:,4:8]).any(1)|(np.isfinite(base[:,:4])&~np.isfinite(actual[:,:4])).any(1)
            iou=np.nan_to_num(actual[:,8]-base[:,8])
            # Retain measured per-foot material fit. A whole-body silhouette
            # is a noisy foreground observation, so also compare its mean
            # and lower tail on each shot during final validation.
            bad=(delta.max(1)>1e-7)|missed|(iou<-.003)
            np.savez_compressed(OUT/f'residual_{iteration:02d}.npz',actual=actual,baseline=base,bad=bad)
            log('native source check',iteration=iteration,tested=len(rows),failing=int(bad.sum()),
                lower_iou=int((iou<-.003).sum()),boot_steel=int((delta.max(1)>1e-7).sum()),
                average_iou_delta=float(iou.mean()),lutz_failed=t[bad&(t>=116.74)&(t<=118.98)].tolist())
            if not bad.any():break
            dist=distance_transform_edt(~bad)
            # Compact taper; a failed observation and its exposure are
            # restored exactly. Fade over surrounding frames to avoid a kink.
            v=np.clip((dist-2.)/5.,0.,1.);v=v*v*(3.-2.*v)
            previous=ctrl;weights=np.minimum(weights,v)
            if np.array_equal(ctrl,proposal*weights[:,None]):
                raise RuntimeError('Source residual changed where the continuous correction is identically zero')
            iteration+=1
    np.savez_compressed(OUT/'accepted_controls.npz',controls=ctrl,bones=bones,weight=weights)
    save(ctrl,bones,OUT/'replay')


def taper(bad,width=5):
    if not bad.any():return np.ones(len(bad))
    s=np.clip((distance_transform_edt(~bad)-2.)/width,0.,1.)
    return s*s*(3.-2.*s)


def select_parts(scan=None):
    from jump_exit_refit import EXITS
    with np.load(OUT/'proposal.npz') as z:u=z['controls'];bones=z['bones']
    with np.load(OUT/'baseline_scan.npz') as z:t=z['pts']/12800.;old=z['counts'];pairs=z['pairs']
    base=baseline()
    ctrl=u.copy()
    # Preserve the continuous, previously verified two-leg landing exits.
    locked=np.logical_or.reduce([(t>=lo)&(t<=hi) for _,lo,hi,_,_ in EXITS])
    ctrl[:,:14]*=taper(locked)[:,None]
    if scan:
        with np.load(OUT/'part_controls.npz') as z:ctrl=z['controls'].copy()
    file=scan or OUT/'proposal_scan.npz'
    with np.load(file) as z:new=z['counts']
    groups=((1,3,12),(2,4,13),(5,7,9),(6,8,10),(0,11))
    slices=[slice(0,7),slice(7,14),slice(14,21),slice(21,28),slice(28,49)]
    clear=old.sum(1)==0
    for parts,cols in zip(groups,slices):
        relevant=np.isin(pairs,list(parts)).any(1)
        ctrl[:,cols]*=taper(clear&new[:,relevant].any(1))[:,None]
    if scan:
        ctrl*=taper(clear&new.any(1))[:,None]
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        previous=None;actual=base.copy();i=0
        while True:
            path=OUT/f'parts_{int(scan is not None)}_{i:02d}.npz'
            np.savez_compressed(path,controls=ctrl,bones=bones)
            changed=(ctrl!=(0 if previous is None else previous)).any(1)
            rows=np.flatnonzero(np.convolve(changed.astype(int),np.ones(7,int),'same')>0)
            actual[rows]=scores(pool,path,rows,base)[rows]
            loss=(np.nan_to_num(actual[:,:4]-base[:,:4])>1e-7)|(actual[:,4:8]>base[:,4:8])|(np.isfinite(base[:,:4])&~np.isfinite(actual[:,:4]))
            diff=np.nan_to_num(actual[:,8]-base[:,8])
            # Preserve each observed shoe individually. In the Lutz the noisy
            # source mask is judged across the whole phase as well as at its low tail.
            lutz=(t>=116.74)&(t<=118.98)
            body=diff<np.where(lutz,-.017,-.004)
            bad=loss.any(1)|body
            log('part source check',round=i,tested=len(rows),bad=int(bad.sum()),iou=float(diff.mean()),
                lutz_iou=float(diff[lutz].mean()),boot_steel=int(loss.any(1).sum()))
            if not bad.any():break
            previous=ctrl.copy()
            for foot in (0,1):
                miss=loss[:,[foot,foot+2]].any(1)
                ctrl[:,slices[foot]]*=taper(miss)[:,None]
            ctrl*=taper(body)[:,None]
            if i>=1:
                # At crossings the opposite leg can hide the visible shoe.
                ctrl[:,:14]*=taper(loss.any(1))[:,None]
            if i>=2:ctrl*=taper(bad)[:,None]
            if np.array_equal(ctrl,previous):raise RuntimeError('Unchanged correction with source loss')
            i+=1
    np.savez_compressed(OUT/'part_controls.npz',controls=ctrl,bones=bones)
    np.savez_compressed(OUT/'part_source.npz',actual=actual,baseline=base)
    save(ctrl,bones,OUT/'selected')


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--parts',action='store_true');cli.add_argument('--scan',type=Path)
    args=cli.parse_args()
    if args.parts:select_parts(args.scan)
    else:gate()
