"""Native rolling-exposure correspondence between the actual SMPL-X boundary and source matte."""
import sys
import numpy as np
import cv2
from scipy.spatial import cKDTree
from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
from .body_prior import SMPLX_MODEL
from .programme_motion_overlay import Outline,camera_nodes,optical
from .programme_world_fit import calibration
from .programme_seed import log,write_packet
from .action_clip_input import _sha256
from .programme_world_motion import ProgrammeMotion


def boundary(mask):
    contour,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    curves=[c[:,0] for c in contour if len(c)>8]
    if not curves:return np.empty((0,2)),np.empty((0,2))
    pt=np.vstack(curves)
    blurred=cv2.GaussianBlur(mask.astype('float32'),(5,5),.85)
    dx=cv2.Sobel(blurred,cv2.CV_32F,1,0);dy=cv2.Sobel(blurred,cv2.CV_32F,0,1)
    n=-np.column_stack((dx[pt[:,1],pt[:,0]],dy[pt[:,1],pt[:,0]]))
    n/=np.linalg.norm(n,axis=1,keepdims=True).clip(.001)
    return pt,n


def source_mask(out,shot):
    wide=out/'subject_review'/(shot+'_wide_mask.npz')
    return wide if wide.is_file() else out/'subject_review'/(shot+'_mask.npz')


def measure(reg,out,path):
    from rinkspace.storage import configured_data_root
    from pathlib import Path
    sys.path.append(str(Path(configured_data_root(reg.parents[4]))/'runtime_tools/results3d/Lib/site-packages'))
    _,clock,shots,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    if cat.variants[0]['parameter_sha256']!=_sha256(path):raise ValueError('Wrong outline source')
    seq=CachedSequence.from_variant(cat,cat.variants[0]);poses=camera_nodes(cam)
    with np.load(SMPLX_MODEL) as z:mesh=Outline(z['f']);segment=z['weights'].argmax(1)
    pts=[];normals=[];bones=[];offsets=[];weight=[];target=[];fn=ProgrammeMotion(path)
    n=len(clock);ns=96;cv2.setNumThreads(1)
    for shot in shots:
        ids=np.flatnonzero(cam.shot_ids==shot)
        with np.load(source_mask(out,shot)) as z:
            roi,bits,quality=z['roi'],z['mask_bits'],z['quality']
            np.testing.assert_array_equal(z['pts'],clock[ids])
            if 'source_sha256' in z and str(z['source_sha256'])!=str(fn.packet['source_sha256']):
                raise ValueError('Foreground belongs to another source film')
        for start in range(0,len(ids),16):
            ix=ids[start:start+16];tau=cam.readout_times(ix)
            vs=seq.vertices[ix]
            speed=(seq.vertices[np.minimum(ix+1,n-1)]-seq.vertices[np.maximum(ix-1,0)])/.04
            base=optical(vs,poses[1],ix,scale)
            half=tau[:,None,None]*speed*.5
            low=optical(vs-half,poses[0],ix,scale);high=optical(vs+half,poses[2],ix,scale)
            uv=base
            for _ in range(3):
                row=(2*uv[:,:,1:]/1079-1).clip(-1,1)
                uv=base+.5*row*(high-low)+.5*row**2*(high+low-2*base)
            state=fn(fn.times[ix])
            for k,i in enumerate(ix):
                h=start+k;r=roi[h];obs=np.unpackbits(bits[h],axis=1);ratio=len(obs)/r[2]
                silhouette=mesh.draw(uv[k])
                affine=np.array([[ratio,0,-r[0]*ratio],[0,ratio,-r[1]*ratio]])
                model=cv2.warpAffine(silhouette,affine,obs.shape[::-1],flags=cv2.INTER_NEAREST)
                mc,mn=boundary(model);oc,on=boundary(obs);uv_crop=(uv[k]-r[:2])*ratio
                ids3=np.zeros(ns,int);dest=np.zeros((ns,2));directions=np.zeros((ns,2));w=np.zeros(ns)
                if len(mc)>5 and len(oc)>5:
                    tree=cKDTree(uv_crop);mt=cKDTree(mc);ot=cKDTree(oc)
                    halves=[]
                    for a,na,b,nb,query,rev in ((mc,mn,oc,on,ot,False),(oc,on,mc,mn,mt,True)):
                        sample=np.linspace(0,len(a)-1,ns//2).astype(int)
                        dist,ind=query.query(a[sample],k=min(8,len(b)))
                        dots=(nb[ind]*na[sample,None]).sum(2)
                        pick=np.argmin(dist+3*(1-dots),axis=1);idx=ind[np.arange(len(sample)),pick]
                        src,tar=(b[idx],a[sample]) if rev else (a[sample],b[idx])
                        normal=na[sample] if rev else nb[idx]
                        ids3d=tree.query(src)[1];label=segment[ids3d]
                        agree=(nb[idx]*na[sample]).sum(1).clip(0,1)
                        srcuv=src/ratio+r[:2];taruv=tar/ratio+r[:2]
                        v=((srcuv>[3,3])&(srcuv<[1916,1076])&(taruv>[3,3])&(taruv<[1916,1076])).all(1)
                        conf=v*agree**2*np.clip((quality[h]-.5)/.27,0,1)*np.exp(-.5*(np.linalg.norm(src-tar,axis=1)/(len(obs)*.082))**2)
                        conf[np.isin(label,[7,8,10,11])]=0
                        conf[np.isin(label,[0,1,2])]*=.48
                        if shot=='s20':conf*=.30
                        halves.append((ids3d,taruv-srcuv,normal,conf))
                    ids3,dest,directions,w=map(np.concatenate,zip(*halves))
                b=segment[ids3]
                source3=vs[k,ids3]
                offset=(state['rotations'][k,b].transpose(0,2,1)@(source3-state['joints'][k,b])[:,:,None]).squeeze(-1)
                pts.append(source3);bones.append(b);offsets.append(offset);normals.append(directions);target.append(dest);weight.append(w)
        log(out,'exact_native_boundary',shot=shot,frames=len(ids))
    write_packet(path.with_suffix('')/'boundary_observations.npz',pts=clock,material_world=np.asarray(pts,np.float32),
                joint=np.asarray(bones,np.int16),offset=np.asarray(offsets,np.float32),normal=np.asarray(normals,np.float32),
                displacement=np.asarray(target,np.float32),weight=np.asarray(weight,np.float32),parameter_sha256=_sha256(path))
