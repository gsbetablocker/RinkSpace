"""Pair native same-foot leather and steel boundaries with original source pixels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import review_single_motion as raster
from runner_image_review import WORK,digest


def measure(span):
    a,b=span
    count=32
    source=np.zeros((b-a,2,2,count,2),'f4')
    boundary=source.copy()
    good=np.zeros(source.shape[:-1],bool)
    for ii in np.array_split(np.arange(a,b),(b-a+5)//6):
        for i,mask in zip(ii,raster.renderer.masks(ii)):
            for f in range(2):
                own=np.flatnonzero(raster.physical[i]==f)
                pixels=np.empty((0,2))
                if len(own)==1:
                    donor=own[0]
                    pixels=raster.points[i,donor,raster.usable[i,donor]]
                    if len(pixels)<8:pixels=pixels[:0]
                rail=raster.steel[i,f]
                rail=rail[np.isfinite(rail).all(1)]
                for k,pts in enumerate((pixels,rail)):
                    if not len(pts):continue
                    # Restrict contour extraction to a padded source region. Discard
                    # correspondences at its border and outside the trusted material.
                    x,y=np.maximum(0,np.floor(pts.min(0)-65).astype(int))
                    r,v=np.minimum([1920,1080],np.ceil(pts.max(0)+66).astype(int))
                    if x>=r or y>=v:continue
                    crop=mask[y:v,x:r]
                    zone=(crop==4+f) if k else ((crop==2+f)|(crop==4+f))
                    tree=raster.contour(zone)
                    if tree is None:continue
                    sel=pts[np.arange(min(len(pts),count))*len(pts)//min(len(pts),count)]
                    delta,nearest=tree.query(sel-[x,y])
                    if np.median(delta)>max(17,.23*np.ptp(sel,axis=0).max()):continue
                    j=(i-a,f,k,slice(0,len(sel)))
                    source[j]=sel
                    boundary[j]=tree.data[nearest]+[x,y]
                    good[j]=delta<max(23,.39*np.ptp(sel,axis=0).max())
    return source,boundary,good


def build(folder,destination,workers):
    with np.load(folder/'modes.npz') as z:pts=z['pts']
    spans=[(i,min(i+160,len(pts))) for i in range(0,len(pts),160)]
    with ProcessPoolExecutor(workers,initializer=raster.start_worker,initargs=(folder,)) as pool:
        chunks=[]
        for j,result in enumerate(pool.map(measure,spans)):
            chunks.append(result)
            if j%10==0:print('visible material',j+1,len(spans),flush=True)
    src,edge,ok=map(np.concatenate,zip(*chunks))
    target=destination.with_suffix('.pending.npz')
    np.savez_compressed(target,source=src,edge=edge,use=ok,pts=pts,reference=digest(folder/'candidate.npz'))
    target.replace(destination)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reference',type=Path,default=WORK/'visible_programme')
    cli.add_argument('--output',type=Path,default=WORK/'blade_motion'/'source_raster.npz')
    cli.add_argument('--workers',type=int,default=4)
    opt=cli.parse_args()
    build(opt.reference,opt.output,opt.workers)
