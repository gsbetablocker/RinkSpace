"""Score every exposure in the fresh continuous source holdout using native, depth-tested geometry."""
import numpy as np
from runner_image_review import WORK,ROOT,OBS,read_json,write,digest
from runner_rasters import Complete
from joint_review import Model
from joint_validation import stat
from motion_overlay import moving_projection

def group(arr,ii):
    result={}
    for k,v in arr.items():
        a=v[ii]
        if a.ndim==1:result[k]=stat(a)
        else:result[k]=[stat(a[:,f]) for f in range(a.shape[1])]
    return result

def scores(name,ranges=None,tag='fresh'):
    p=WORK/name;m=Model(p)
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'];region=z['region'];use=z['boundary_valid']&np.isfinite(region).all(-1)&(z['visible']&(z['role']==1))[:,:,None]
        partial=z['partial_boundary']|(z['source_pair_overlap'][:,None]>.1)
    r=Complete(m,region,use);r.partial=partial
    if name.startswith(('seated_skates','mounted_final','programme_motion','reviewed_motion','skater_motion')):
        with np.load(ROOT/'original_boot_envelopes.npz') as z:r.original_boot=z['contour'];r.boot_usable=z['usable_points']
    with np.load(ROOT/'mount_observations.npz') as z:r.mount=z['runner'];r.hasmount=z['use']
    with np.load(OBS/'body_track_source.npz') as z:
        ix=z['model_joint_ids'].argsort(1);target=np.take_along_axis(z['uv'],ix[:,:,None],1);valid=np.take_along_axis(z['use'],ix,1)
    if ranges is None:ranges=read_json(ROOT/'cold_method.json')['ranges']
    sec=pts/12800
    selected=np.zeros(len(pts),bool)
    for a,b in ranges:selected|=(sec>=a)&(sec<=b)
    jj=np.flatnonzero(selected);err=np.full((len(pts),17),np.nan)
    r.reset(0,len(pts))
    for i in range(0,len(jj),5):
        ii=jj[i:i+5];r.masks(ii)
        t=m.ref.times[ii,None]+m.cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        uv=moving_projection(m.cam,m.ref.world(m.ref.at(t.ravel()))['coco'].reshape(len(ii),5,17,3),ii)['uv']
        err[ii]=np.where(valid[ii],np.linalg.norm(uv-target[ii],axis=-1),np.nan)
    arrays=dict(upper_joint_px=err[:,5:11],knee_px=err[:,13:15],ankle_px=err[:,15:],shoe_px=r.arc,steel_px=r.metal,**r.extra)
    with np.load(p/'modes.npz') as z:
        if name.endswith('cold'):assert z['excluded'][selected].all()
    results=dict(frames=len(jj),candidate=digest(p/'candidate.npz'),roles='source detector/segmentation and visible metal readings; camera and shared geometry conditional',
                 total=group(arrays,selected),by_window=[])
    for a,b in ranges:
        use=(sec>=a)&(sec<=b)
        results['by_window'].append(dict(seconds=[a,b],n=int(use.sum()),metrics=group(arrays,use)))
    write(ROOT/(name+'_'+tag+'.json'),results)
    np.savez_compressed(ROOT/(name+'_'+tag+'.npz'),pts=pts[jj],**{k:v[jj] for k,v in arrays.items()})
    print(name,len(jj),results['total']['arc90'],results['total']['full_iou'],flush=True)
if __name__=='__main__':
    import sys
    scores(sys.argv[1])
