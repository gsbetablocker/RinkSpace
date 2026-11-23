"""Native same-foot silhouette correspondences on the original warm start."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.spatial import cKDTree
import review_single_motion as raster
from runner_image_review import WORK,digest

PARENT=WORK/'tracked_motion'
DEST=WORK/'visible_programme'/'native_outline_factors.npz'


def measure(bounds):
    a,b=bounds
    size=(b-a,2,24)
    image=np.zeros((*size,2),'f4');edge=image.copy();normals=image.copy();w=np.zeros(size,'f4')
    for i0 in range(a,b,6):
        ii=np.arange(i0,min(i0+6,b))
        for i,mask in zip(ii,raster.renderer.masks(ii)):
            for donor,f in enumerate(raster.physical[i]):
                if f<0:continue
                path=raster.points[i,donor];ok=raster.usable[i,donor]
                if ok.sum()<8:continue
                crop=path[ok]
                x,y=np.maximum(np.floor(crop.min(0)-55).astype(int),0)
                r,t=np.minimum(np.ceil(crop.max(0)+56).astype(int),[1920,1080])
                if r<=x or t<=y:continue
                zone=mask[y:t,x:r];own=(zone==2+f)|(zone==4+f)
                loops=cv2.findContours(own.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
                if not loops:continue
                border=np.concatenate(loops)[:,0]+[x,y];tree=cKDTree(border)
                sub=np.floor(np.arange(24)*len(path)/24).astype(int)
                dst=path[sub];dist,hit=tree.query(dst)
                tangent=path[(sub+2)%len(path)]-path[(sub-2)%len(path)]
                normal=tangent[:,::-1]*[-1.,1.];normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),.1)
                true=ok[sub]&(dist<np.maximum(18.,.33*np.ptp(crop,axis=0).max()))
                if true.sum()<5:continue
                # Disjoint shin masks and wrong-side assignments provide no
                # silhouette constraint even when a few points approach the boot.
                if np.median(dist[ok[sub]])>np.maximum(13.,.18*np.ptp(crop,axis=0).max()):continue
                image[i-a,f]=dst;edge[i-a,f]=border[hit];normals[i-a,f]=normal;w[i-a,f]=true
    return image,edge,normals,w


def run():
    with np.load(PARENT/'modes.npz') as z:pts=z['pts']
    spans=[(i,min(i+160,len(pts))) for i in range(0,len(pts),160)]
    with ProcessPoolExecutor(5,initializer=raster.start_worker,initargs=(PARENT,)) as pool:
        blocks=[]
        for i,r in enumerate(pool.map(measure,spans)):
            blocks.append(r)
            if i%12==0:print('native boot silhouette',i+1,len(spans),flush=True)
    src,edge,normal,w=map(np.concatenate,zip(*blocks))
    np.savez_compressed(DEST,pts=pts,source_uv=src,edge_uv=edge,normal=normal,weight=w,parent=digest(PARENT/'candidate.npz'))


if __name__=='__main__':run()
