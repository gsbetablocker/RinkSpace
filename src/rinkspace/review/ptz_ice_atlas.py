"""Sample an unlabelled metric lattice through the time-varying camera.

No line identifiers, past measurements or thresholded ridges select the samples.
All coordinates refer to the apparent paint surface. Store the sampled source
values and provenance separately from any contrast or multi-view statistic.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import ptz_circle_views as cv, ptz_line_native as nt
from .ptz_geometry import marking_surface
from .ptz_inputs import digest, frames, read, require
from .ptz_profiles import footprint
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays

STEP = np.array([.04,.02])
BLOCK = np.array([8,16])
TILE = STEP*BLOCK


def basis(t):
    """Quadratic interpolation on 0, 1/2, 1. Exact for a planar affine warp."""
    return np.stack(((1-t)*(1-2*t),4*t*(1-t),t*(2*t-1)),axis=-1)


class Lattice:
    def __init__(self,half_extent):
        half_extent=np.asarray(half_extent)
        require(half_extent.shape==(2,) and np.isfinite(half_extent).all() and min(half_extent)>0,
                "invalid plane bounds")
        nx,ny=np.ceil(half_extent/TILE).astype(int)
        self.extent=np.array([nx,ny])*TILE
        self.shape=(2*ny*BLOCK[1],2*nx*BLOCK[0])
        x,y=np.meshgrid(np.arange(-2*nx,2*nx+1),np.arange(-2*ny,2*ny+1))
        self.grid=np.stack([x*TILE[0]/2,y*TILE[1]/2,x*0.],axis=2)
        self.centres=np.stack([x[1::2,1::2],y[1::2,1::2]],axis=-1).reshape(-1,2)*TILE*.5
        i,j=np.meshgrid(np.arange(BLOCK[0]),np.arange(BLOCK[1]))
        self.local=np.column_stack([i.ravel(),j.ravel()])
        u,v=((self.local+.5)/BLOCK).T
        self.basis=(basis(v)[:,:,None]*basis(u)[:,None,:]).reshape(len(i.ravel()),9)
        k=np.arange(x.size).reshape(x.shape)
        self.indices=k[::2,::2][:-1,:-1].reshape(-1,1)+k[:3,:3].ravel()
        self.origin=np.column_stack(np.unravel_index(np.arange(len(self.centres)),(2*ny,2*nx)))[:,::-1]*BLOCK

    def projected(self,project):
        """Interpolate small tiles. Independently check two interior rays per visible tile.
        Use direct projections for any tile exceeding 0.04 pixels at either probe."""
        uv,valid=project(self.grid.reshape(-1,3))
        block=uv[self.indices]
        use=(valid[self.indices].all(1)&(block.max(1)>-2).all(1)&(block.min(1)<[1922,1082]).all(1))
        t=np.flatnonzero(use)
        pixels=self.basis@block[t]
        xy=(self.origin[t,None]+self.local).astype(np.int32)
        if not len(t):return xy,pixels,np.zeros(0)
        corners=[BLOCK[0]*3+1,BLOCK[0]*12+6]
        def verify(grid):
            points=grid.reshape(-1,2)
            at=(points+.5)*STEP-self.extent
            exact,ok=project(np.column_stack([at,np.zeros(len(at))]))
            return exact.reshape(grid.shape),ok.reshape(grid.shape[:-1])
        exact,ok=verify(xy[:,corners])
        err=np.linalg.norm(pixels[:,corners]-exact,axis=2).max(1)
        bad=~ok.all(1)|(err>.04)
        if bad.any():
            p,k=verify(xy[bad])
            pixels[bad]=np.where(k[:,:,None],p,-100.)
            err[bad]=0.
        return xy,pixels,err

    def sample(self,project,planes,boxes):
        xy,uv,err=self.projected(project)
        loc=uv.reshape(-1,2)
        mask=((loc>=2)&(loc<[1917,1077])).all(1)
        mask[mask] &=~footprint(loc[mask],np.array([2.,2.]),boxes)
        coords=xy.reshape(-1,2)[mask]
        address=(coords[:,1]*self.shape[1]+coords[:,0]).astype(np.int32)
        source=loc[mask].astype("f")
        values=np.empty((len(source),3),np.uint8)
        for i in range(0,len(source),30000):
            sel=slice(i,i+30000)
            grid=source[sel,None]
            for j,plane in enumerate(planes):
                values[sel,j]=cv2.remap(plane,grid if j==0 else (grid-.5)*.5,None,cv2.INTER_LINEAR)[:,0]
        return address,values,np.max(err,initial=0.)


def ice_mask(lattice,board,metres):
    """Clip the rectangular raster to the inside of the rounded boards."""
    a,b,rx,ry,p=board[:5]
    y,x=lattice.shape
    u=np.abs((np.arange(x)+.5)*STEP[0]-lattice.extent[0])/metres
    v=np.abs((np.arange(y)+.5)*STEP[1]-lattice.extent[1])/metres
    h=(np.maximum(0.,u-a+rx)/rx)**p
    k=(np.maximum(0.,v-b+ry)/ry)**p
    return (h[None,:]+k[:,None]<1.).ravel()


def sample_shot(item,c,g,w,lattice,stride,path):
    boxes,mask=nt.people(w,c.pts)
    require(np.array_equal(mask,c.pts),"incomplete atlas occlusion clock")
    inside=ice_mask(lattice,g.board,w["metres"])
    indices=[]
    readings=[]
    trace=[]
    offsets=[0]
    for i,planes,_ in frames(w,c.pts):
        if i%stride:continue
        def project(xyz):
            surface=marking_surface(xyz/w["metres"],g.marking_plane)
            z=c.project(g.core,np.full(len(xyz),i),surface)
            return z["uv"],(z["status"]==0)&np.isfinite(z["uv"]).all(1)
        if boxes[i]:
            ids,raw,err=lattice.sample(project,planes,boxes[i]+w["hud"])
            keep=inside[ids]
            ids,raw=ids[keep],raw[keep]
            indices.append(ids)
            readings.append(raw)
            trace.append(err)
            offsets.append(offsets[-1]+len(ids))
        else:
            trace.append(0.)
            offsets.append(offsets[-1])
    path.parent.mkdir(exist_ok=True,parents=True)
    save_arrays(path,pts=c.pts[::stride],clock=c.pts,tb=w["tb"],offsets=offsets,metres=w["metres"],error=trace,
                programme=item[0],shot=item[1],mount=item[2],source=w["source_sha256"],step=STEP,shape=lattice.shape,
                index=np.concatenate(indices) if indices else np.empty(0,np.int32),
                raw=np.vstack(readings) if readings else np.empty((0,3),np.uint8))
    return dict(sha=digest(path),samples=offsets[-1],frames=len(trace),clear=int(np.count_nonzero(np.diff(offsets))),
                max_probe=float(np.max(trace,initial=0.)))


def capture(ctx,job,cfg,out,trial,dest,workers,*,stride=20):
    """Replay independently from the registered controls. Fail closed on a changed input."""
    from .ptz_line_report import installed
    require(isinstance(stride,int) and stride>0,"atlas stride")
    root=dest/"atlas"
    root.mkdir(exist_ok=True,parents=True)
    occlusion=read(out/"occlusion/files.json")
    state=np.array(read(trial/"proposal.json")["state"])
    key=root/"files.json"
    info=dict(schema="rinkspace.ice-atlas/1",stride=stride,step=STEP.tolist(),block=BLOCK.tolist(),
              proposal=digest(trial/"proposal.json"),replay=digest(trial/"replay.json"),
              masks=digest(out/"occlusion/files.json"))
    if (root/"inputs.json").exists():require(read(root/"inputs.json")==info,"changed atlas inputs")
    else:save_json(root/"inputs.json",info)
    saved=read(key) if key.exists() else {}
    def task(item):
        w=nt.work_for(item,out,occlusion)
        name="/".join(item[:2])+".npz"
        target=root/name
        rig=trial/"fit"/name
        proof=dict(fit=digest(rig),source=w["source_sha256"],mask=digest(w["mask"]),hud=np.asarray(w["hud"]).tolist())
        if name in saved:
            rec=saved[name]
            require(rec["input"]==proof and digest(target)==rec["sha"],"atlas sample changed")
            return name,rec
        c,g=installed(ctx,cfg,item,rig,state)
        lattice=Lattice(np.asarray(g.board[:2])*w["metres"])
        return name,dict(input=proof,**sample_shot(item,c,g,w,lattice,stride,target))
    seen=set()
    with ThreadPoolExecutor(workers) as pool:
        for name,record in pool.map(task,cv.items(ctx,job)):
            require(name not in seen,"duplicate atlas source")
            seen.add(name)
            saved[name]=record
            save_json(key,saved)
            if len(seen)%10==0:print("atlas",len(seen),name,flush=True)
    require(set(saved)==seen,"foreign atlas sample")
    return saved

def samples(path,record,shape=None):
    """Yield exact source YUV on a metric grid. A cell occurs once per exposure."""
    require(digest(path)==record["sha"],"changed ice raster")
    with np.load(path) as z:
        idx,val,off=z["index"],z["raw"],z["offsets"]
        size=tuple(z["shape"])
        require((shape is None or size==tuple(shape)) and np.array_equal(z["step"],STEP)
             and val.shape==(len(idx),3) and len(idx)==record["samples"]
             and off[0]==0 and off[-1]==len(idx) and (np.diff(off)>=0).all()
             and len(z["pts"])==len(off)-1 and (idx>=0).all() and (idx<np.prod(size)).all(),
             "invalid ice raster")
        return size,idx,val


def local_contrast(frame,count,*,radius=.22):
    """Remove broad illumination on a metric scale using only covered cells."""
    den=np.minimum(count,5).astype("f")
    def blurred(a):
        return cv2.GaussianBlur(a,(0,0),sigmaX=radius/STEP[0],sigmaY=radius/STEP[1])
    low=blurred(frame*den)/np.maximum(blurred(den),1.e-6)
    return np.where(count>0,low-frame,0.)


def projected_summary(root,manifest):
    """Capped exposure counts prevent long shots dominating a painted ridge."""
    shape=None
    for name,record in manifest.items():
        size,idx,val=samples(root/name,record,shape)
        if shape is None:
            shape=size
            total=np.zeros((*shape,4),dtype=np.float64)
            weight=np.zeros(shape,dtype=np.float64)
            count=np.zeros(shape,dtype=np.int32)
        cells=np.prod(shape)
        n=np.bincount(idx,minlength=cells).reshape(shape)
        scales=np.minimum(n,5)
        weight+=scales
        frame=np.zeros((*shape,3),np.float32)
        for channel in range(3):
            # Suppress occluders missed by the person boxes without excluding
            # the dark extent from the source packet.
            v=np.clip(val[:,channel],75 if channel==0 else 85,245 if channel==0 else 170)
            frame[:,:,channel]=np.bincount(idx,v,minlength=cells).reshape(shape)/np.maximum(1,n)
        total[:,:,:3]+=frame*scales[:,:,None]
        total[:,:,3]+=np.clip(local_contrast(frame[:,:,0],n),-25,25)*scales
        count+=n.astype(count.dtype)
    require(shape is not None,"empty ice atlas")
    return dict(count=count,weight=weight.astype(np.float32),
                channels=(total/np.maximum(weight[:,:,None],1.)).astype(np.float32),step=STEP)
