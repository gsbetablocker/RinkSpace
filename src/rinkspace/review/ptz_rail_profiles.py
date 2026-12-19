"""Repeated vertical scans of the two rails at matched physical stations.

Projection only defines the search columns. The colour detectors never
receive the signed residual, the trial camera or a prior observation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from . import ptz_circle_views as cv,ptz_line_native as nt
from .ptz_inputs import frames,require,digest,read
from .ptz_pixels import people
from .ptz_profiles import footprint
from .ptz_conflicts import inward
from .ptz_audit import save_json
from ..session.ptz_experiment import save_arrays

X=np.array([-8.,0.,8.],np.float32)
# Increasing scan coordinate goes from the exterior of the board into the print.
U=np.arange(-48,97,dtype=np.float32)
SIGNS=np.array([1.,-1.])
LABELS=("board.top","board.bottom")


def rails(f):
    ids=[next(i for i,k in enumerate(f.keys) if f.paths[k]["kind"]==7 and f.paths[k]["label"]==label)
         for label in LABELS]
    return np.array(ids)


def paired_grid(f,c,metres,spacing=.17,cell=92):
    """Choose stations on the rink, then thin in image x. Never centre on old points."""
    code=rails(f)
    count=int(np.ceil(f.period*metres/spacing))
    s=(np.arange(count)+.5)*f.period/count
    points,axes=zip(*(f.at(f.keys[j],s) for j in code))
    xyz=np.stack(points,axis=1)
    require(np.allclose(xyz[:,0,:2],xyz[:,1,:2]) and np.all(xyz[:,0,2]>xyz[:,1,2]),"nonvertical board")
    tangent=np.stack(axes,axis=1)
    mid=xyz.mean(1)
    front=inward(mid[:,:2],axes[0][:,:2])
    pose=c.pose(f.core,c.time)
    batches=[]
    for j in range(0,len(c.time),64):
        sl=slice(j,j+64)
        centre=pose["centre"][sl]
        d=mid[None]-centre[:,None]
        pos=d@pose["rotation"][sl].transpose(0,2,1)
        visible=((pos[:,:,2]>0)&(abs(pos[:,:,0])*pose["fx"][sl,None]<1490.*pos[:,:,2])&
                 (abs(pos[:,:,1])*pose["fy"][sl,None]<1350.*pos[:,:,2])&
                 (np.sum(-d[:,:,:2]*front,2)>.001))
        t,v=np.nonzero(visible)
        if not len(t):continue
        t+=j
        p=c.project(f.core,t.repeat(2),xyz[v].reshape(-1,3),jac=True)
        loc=p["uv"].reshape(-1,2,2)
        vec=np.einsum("nij,nj->ni",p["jacobian_xyz"],tangent[v].reshape(-1,3)).reshape(-1,2,2)
        slope=vec[:,:,1]/np.where(abs(vec[:,:,0])>.001,vec[:,:,0],.001)
        x=loc[:,:,0].mean(1)
        size=loc[:,1,1]-loc[:,0,1]
        ok=~p["status"].reshape(-1,2).any(1)&(x>=0)&(x<1920)&(size>35)&(size<1050)&(abs(slope)<.58).all(1)
        iy=np.flatnonzero(ok)
        # The measurement with the best horizontal cell coverage wins, independent of image colour.
        order=iy[np.argsort(abs(x[iy]%cell-.5*cell),kind="stable")]
        bins=int(np.ceil(1920/cell))
        _,ix=np.unique(t[order]*bins+(x[order]//cell).astype(int),return_index=True)
        u=order[ix]
        if len(u):batches.append((t[u],s[v[u]],loc[u],slope[u]))
    if not batches:return np.empty(0,int),np.empty(0),np.empty((0,2,2)),np.empty((0,2))
    return tuple(np.concatenate(a) for a in zip(*batches))


def capture(item,cfg,out,masks,path):
    w=nt.work_for(item,out,masks)
    f,c=item[5:7]
    boxes,clock=people(w,c.pts)
    require(np.array_equal(clock,c.pts),"wrong rail mask times")
    hud=list(w["hud"])+list(cfg["calibration"]["hud"])
    result=scan(w,f,c,boxes,hud)
    save_arrays(path,clock=c.pts,tb=w["tb"],mask=digest(w["mask"]),camera=item[7],source=w["source_sha256"],
                **result)
    return digest(path)


def scan(w,f,c,boxes,hud,*,visit=None,spacing=.17,cell=92):
    """Share a native decode with other readers, including frames without rails."""
    frame,s,uv,slope=paired_grid(f,c,w["metres"],spacing=spacing,cell=cell)
    pos=uv.reshape(-1,2)
    peak=np.tile(SIGNS,len(s))
    centre=pos+np.c_[np.zeros(len(pos)),peak*24.]
    extent=np.c_[np.full(len(pos),11.),75.+8.*abs(slope.ravel())]
    safe=((centre>=extent)&(centre+extent<[1920.,1080.])).all(1)
    flags=np.zeros(len(centre),np.uint8)
    offset=np.searchsorted(frame,np.arange(len(c.pts)+1))*2
    for i,(lo,hi) in enumerate(zip(offset,offset[1:])):
        if lo>=hi:continue
        sl=slice(lo,hi)
        if not boxes[i]:flags[sl]=1
        else:flags[sl]=np.where(safe[sl]&~footprint(centre[sl],extent[sl],list(boxes[i])+hud),3,2)
    use=np.flatnonzero(flags==3)
    raw=np.empty((len(use),len(X),3,len(U)),np.uint8)
    if len(use) or visit is not None:
        cuts=np.searchsorted(use,offset)
        for i,planes,_ in frames(w,c.pts):
            if visit is not None:
                visit(i,planes)
            sl=slice(cuts[i],cuts[i+1])
            if sl.start==sl.stop:continue
            j=use[sl]
            base=pos[j,None,:]+X[None,:,None]*np.c_[np.ones(len(j)),slope.ravel()[j]][:,None,:]
            xy=base[:,:,None,:]+peak[j,None,None,None]*np.stack([U*0,U],1)[None,None]
            grid=xy.astype("f").reshape(-1,len(U),2)
            for h,plane in enumerate(planes):
                v=cv2.remap(plane,grid if h==0 else (grid-.5)*.5,None,cv2.INTER_LINEAR)
                raw[sl,:,h]=v.reshape(-1,len(X),len(U))
    return dict(raw=raw,use=use,flags=flags.reshape(-1,2),frame=frame,station=s,uv=uv,slope=slope,
                path=rails(f),pts=c.pts[frame])


def collect(ctx,job,cfg,out,masks,workers):
    dest=out/"rail_profiles"
    dest.mkdir(exist_ok=True)
    bind=dict(schema="rinkspace.rail-profiles/1",inputs=digest(out/"scan"/"inputs.json"),
              sources=digest(out/"scan"/"sources.json"),masks=digest(out/"occlusion"/"files.json"),
              x=X.tolist(),u=U.tolist(),sign=SIGNS.tolist(),cell=92,spacing=.17)
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"different rail anchors")
    else:save_json(dest/"inputs.json",bind)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    names=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=dest/name
            require(path.resolve().parent.parent==dest and name not in names,"invalid rail location")
            names.add(name)
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed rail capture")
            else:pending[name]=pool.submit(capture,item,cfg,out,masks,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("paired rail profiles",len(saved),flush=True)
    require(names==set(saved),"incomplete rail scan")
    return saved



def detector(raw,top,size):
 # chroma contrast directed into the rail
 n=len(raw)
 require(n and raw.shape==(n,len(X),3,len(U)) and size.shape==(n,),"invalid rail window")
 y,u,v=np.moveaxis(raw.astype("f").reshape(-1,3,len(U)),1,0)
 u=cv2.GaussianBlur(u,(5,1),.86);v=cv2.GaussianBlur(v,(5,1),.86)
 y=cv2.GaussianBlur(y,(5,1),.86)
 u-=128.;v-=128.
 q=(u-.45*v) if top else -(u-.25*v)
 h=np.repeat(size,3)
 flip=1. if top else -1.
 idx=np.arange(len(q))
 # Search bright or dark chroma peaks followed by a white shoulder.
 peak=(q[:,1:-1]>=q[:,:-2])&(q[:,1:-1]>q[:,2:])&(q[:,1:-1]>(8. if top else 5.))
 peak&=(flip*u[:,1:-1]>4.5)&(abs(U[1:-1])<46)
 if top:peak&=y[:,1:-1]<165.
 first=np.where(peak,q[:,1:-1],-1000)
 counts=np.zeros(len(q),int)
 def value(k):return q[idx,k.clip(0,len(U)-1)]
 def derive(p):
  pk=value(p)
  reach=np.arange(0,70,dtype=int)
  level=np.maximum(3.,.49*pk)
  def end(sign):
   loc=p[:,None]+sign*reach
   row=q[idx[:,None],loc.clip(0,len(U)-1)]
   # cross below half-height
   cross=row<level[:,None]
   j=cross.argmax(1)
   lower=p+sign*j
   a=value(lower-sign)
   b=value(lower)
   return lower-sign*np.clip((level-b)/np.maximum(a-b,.001),0,1),lower
  x,l=end(-1)
  z,r=end(1)
  col=(len(U)-1)
  lo=l.clip(5,col-5);hi=r.clip(5,col-5)
  bg=q[idx[:,None],lo[:,None]-np.arange(2,6)].mean(1)
  shoulder=q[idx[:,None],hi[:,None]+np.arange(2,6)].mean(1)
  white=y[idx[:,None],hi[:,None]+np.arange(2,6)].mean(1)
  good= (pk>(8 if top else 5))&(pk-bg>(7 if top else 4.5))&(pk-shoulder>(7 if top else 4.5))&(white>135.)
  good&=(l>=6)&(r<col-6)&(abs(shoulder)<7.5)&(abs(bg)<12.)
  good&=(z-x>=2.5)&(z-x<=57)&(np.abs(x-48.)<36)
  if top:good&=(white-y[idx,p]>31)
  good&=(z-x<np.maximum(12.,.112*h))
  good&=(z-x>np.maximum(2.5,.010*h))
  return good,np.c_[x-48.,z-48.,z-x,pk,bg,shoulder,white,y[idx,p]]
 use=np.zeros(len(q),bool)
 values=np.zeros((len(q),8))
 for j in range(3):
  p=first.argmax(1)+1
  ok,r=derive(p)
  ok&=first[idx,p-1]>0
  good=ok&(~use)
  values[good]=r[good]
  counts+=ok
  use|=ok
  first[(U[None,1:-1]>=np.minimum(r[:,0]-3,U[p]-3)[:,None])&(U[None,1:-1]<=np.maximum(r[:,1]+3,U[p]+3)[:,None])]=-1000.
  if first.max()<0:break
 dual=use&(counts>1)
 combined=values.reshape(n,3,-1)
 med=np.median(combined,axis=1)
 ok=use.reshape(n,3).all(1)&~dual.reshape(n,3).any(1)&(np.ptp(combined[:,:,0],axis=1)<2.6)&(np.ptp(combined[:,:,1],axis=1)<2.6)
 spread=np.ptp(combined[:,:,:2],axis=1).max(1)
 return dict(values=med,valid=ok,dual=dual.reshape(n,3).any(1),found=use.reshape(n,3).sum(1),spread=spread)

def detect_rows(a):
    uv=a["uv"]
    h=uv[:,1,1]-uv[:,0,1]
    use=a["use"]
    require(np.array_equal(use,np.flatnonzero(a["flags"].ravel()==3)),"other rail sites")
    raw=a["raw"]
    rows=dict(values=np.zeros((len(raw),8)),valid=np.zeros(len(raw),bool),dual=np.zeros(len(raw),bool),
              found=np.zeros(len(raw),np.int8),spread=np.zeros(len(raw)))
    for tag in range(2):
        columns=np.flatnonzero(use%2==tag)
        for j in range(0,len(columns),2800):
            i=columns[j:j+2800]
            result=detector(raw[i],tag==0,h[use[i]//2])
            for k,v in result.items():rows[k][i]=v
    return rows


def detect(path,dest):
    """Preserve all captured rows, competing transitions and coverage counters."""
    with np.load(path) as a:
        rows=detect_rows(a)
        other={k:a[k] for k in a.files if k!="raw"}
    save_arrays(dest,**other,**rows,profiles=digest(path))
    return digest(dest)


def resolve(out,workers):
    dest=out/"rails"
    dest.mkdir(exist_ok=True)
    root=out/"rail_profiles"
    sources=read(root/"files.json")
    bind=dict(schema="rinkspace.rail-boundaries/1",profiles=digest(root/"files.json"))
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"different rail sources")
    else:save_json(dest/"inputs.json",bind)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for name,sha in sources.items():
            path=dest/name
            require(path.resolve().parent.parent==dest and digest(root/name)==sha,"invalid rail source")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed rail measurement")
            else:pending[name]=pool.submit(detect,root/name,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%15==0:print("rail boundaries",len(saved),flush=True)
    require(set(sources)==set(saved),"partial rail measurement")
    return saved



def rail_projection(f,c,frame,pid,station,uv,z_cm,metres):
    """Compare at fixed measured x using physical row time. g is positive px/cm upward."""
    xyz=np.empty((len(frame),3))
    tangent=np.empty_like(xyz)
    for code in np.unique(pid):
        pick=pid==code
        xyz[pick],tangent[pick]=f.at(f.keys[code],station[pick])
    xyz[:,2]+=np.asarray(z_cm)/ (100.*metres)
    if not len(frame):return xyz,np.empty((0,2)),np.empty(0),np.empty(0)
    p=c.project(f.core,frame,xyz,jac=True)
    require(not p["status"].any(),"lost rail projection")
    t=np.einsum("nij,nj->ni",p["jacobian_xyz"],tangent)
    slope=t[:,1]/t[:,0]
    normal=np.c_[-slope,np.ones(len(t))]
    g=-np.sum(normal*p["jacobian_xyz"][:,:,2],axis=1)/(100.*metres)
    error=np.sum((uv-p["uv"])*normal,axis=1)
    require(np.isfinite(error).all() and np.isfinite(g).all() and (g>0.).all(),"inverted rail profile")
    return xyz,normal,g,error


def rail_sites(item,a):
    """Recover one measured edge per three parallel YUV transects."""
    pg,k,m,_,w,f,c,sha=item
    require(str(a["camera"])==sha and str(a["source"])==w["source_sha256"] and
            np.array_equal(a["clock"],c.pts) and np.array_equal(a["pts"],c.pts[a["frame"]]) and
            np.array_equal(a["tb"],w["tb"]) and np.array_equal(a["path"],rails(f)),"foreign rail scan")
    sel=np.flatnonzero(a["valid"])
    code=a["use"][sel]
    i,side=code//2,code%2
    frame=a["frame"][i]
    pid=a["path"][side]
    s=a["station"][i]
    uv=a["uv"][i,side].copy()
    v=a["values"][sel]
    uv[:,1]+=SIGNS[side]*v[:,0]
    xyz,n,g,e=rail_projection(f,c,frame,pid,s,uv,0.,w["metres"])
    require(np.allclose(e,SIGNS[side]*v[:,0],atol=.0001,rtol=0),"wrong vertical phase")
    # Reliable widths need a resolved board height. Use the same station on both rims.
    h=np.diff(a["uv"][i,:,1],axis=1)[:,0]
    return dict(frame=frame,pts=c.pts[frame],pid=pid,station=s,uv=uv,n=n,g=g,side=side,code=code,
                course=s*w["metres"],height=h,shift=-e/g,width=v[:,2]/g,contrast=v[:,3],
                raw=e,origin=xyz,spread=a["spread"][sel])


def paired_rails(packet,min_height=160.):
    """Any common vertical translation cancels in the upper-to-lower height difference."""
    code=packet["code"]
    require(np.all(np.diff(code)>0),"rail scan ordering")
    top=np.flatnonzero((code[:-1]%2==0)&(np.diff(code)==1)&(packet["height"][:-1]>=min_height))
    b=top+1
    relative=packet["shift"][b]-packet["shift"][top]
    return top,np.c_[packet["shift"][top],packet["shift"][b],relative,
                     packet["width"][b],relative+packet["width"][b],packet["width"][top]]


def pooled_rails(groups,*,step=.5):
    """Build a repeatable *visible* yellow edge. Retain unsupported positions at zero.

    First pool by exposure, then by programme and physical view. A vertical
    camera error alone would shift both rims together and leave the measured
    colour width unchanged. Require both effects in multiple independent views.
    """
    from collections import defaultdict
    rows=[]
    table=defaultdict(list)
    for (pg,m),group in sorted(groups.items()):
        a=np.vstack(group)
        # A station contributes once per frame even when several profiles intersect it.
        key,counts=np.unique(a[:,:2].astype(np.int64),return_counts=True,axis=0)
        if np.any(counts>1):
            order=np.lexsort((a[:,1],a[:,0]))
            require(np.array_equal(a[order,:2].astype(int),np.repeat(key,counts,axis=0)),"rail ordering")
            starts=np.r_[0,np.cumsum(counts)[:-1]]
            a=np.c_[key,np.add.reduceat(a[order,2:],starts,axis=0)/counts[:,None]]
        order=np.argsort(a[:,0])
        a=a[order]
        for v in np.split(a,np.flatnonzero(np.diff(a[:,0]))+1):
            if not len(v):continue
            k=int(v[0,0])
            value=np.median(v[:,2:],axis=0)
            rows.append(dict(programme=pg,mount=m,station_m=(k+.5)*step,exposures=len(v),
                             **dict(zip(RAIL_FIELDS,value))))
            if len(v)>=6:table[k].append((pg,m,value))
    require(table,"no resolved rail pairs")
    keys=sorted(table)
    values=np.array([np.median([m[2] for m in table[k]],axis=0) for k in keys])
    common=np.array([len({x[0] for x in table[k]})>=3 and len({x[1] for x in table[k]})>=2 for k in keys])
    reference=np.percentile(values[common,3],75) if common.any() else 0.
    cap=np.zeros(max(keys)+1)
    records=[]
    for k,row,known in zip(keys,values,common):
        v=table[k]
        block=np.stack([x[2] for x in v])
        agrees=(block[:,2]>.35)&(block[:,3]<reference-.35)
        supported=bool(known and agrees.mean()>=.70 and row[2]>.60 and reference-row[3]>.60)
        if supported:cap[k]=min(row[2],reference-row[3])
        records.append(dict(station_m=(k+.5)*step,programmes=len({q[0] for q in v}),mounts=len({q[1] for q in v}),
                            groups=len(v),agree=int(agrees.sum()),reference_cm=reference,supported=int(supported),
                            **dict(zip(RAIL_FIELDS,row))))
    radii=np.arange(len(cap))
    # No extrapolation into unmeasured segments, including the seam at station zero.
    smooth=np.convolve(np.pad(cap,1),[.2,.6,.2],mode="valid")*(cap>0.)
    for k,r in zip(keys,records):r["visible_cm"]=smooth[k]
    return dict(axis=(radii+.5)*step,rise=smooth),rows,records


RAIL_FIELDS=("top_cm","bottom_cm","relative_cm","width_cm","yellow_top_cm","blue_width_cm")


def height_map(ctx,job,out,workers):
    from .ptz_replay import arrays
    from .ptz_report import csv_file
    from collections import defaultdict
    folder=out/"rail_model"
    folder.mkdir(exist_ok=True)
    root=out/"rails"
    sources=read(root/"files.json")
    inputs=dict(schema="rinkspace.rail-map/1",readings=digest(root/"files.json"),step=.5,minimum=160.)
    key=folder/"height.npz"
    if (folder/"inputs.json").exists():
        check=read(folder/"inputs.json")
        require(all(check[k]==v for k,v in inputs.items()) and check["height"]==digest(key) and
                check["groups"]==digest(folder/"groups.csv") and check["stations"]==digest(folder/"stations.csv"),
                "changed elevation evidence")
        return arrays(key)
    g=defaultdict(list)
    def collect_one(item):
        name=item[0]+"/"+item[1]+".npz"
        path=root/name
        require(digest(path)==sources[name],"changed rail evidence")
        a=arrays(path)
        v=rail_sites(item,a)
        i,y=paired_rails(v,min_height=inputs["minimum"])
        return item[0],item[2],np.c_[np.floor(v["course"][i]/inputs["step"]),v["pts"][i],y]
    with ThreadPoolExecutor(workers) as pool:
        for pg,m,a in pool.map(collect_one,cv.items(ctx,job)):
            if len(a):g[pg,m].append(a)
    model,rows,summary=pooled_rails(g,step=inputs["step"])
    csv_file(folder/"groups.csv",rows)
    csv_file(folder/"stations.csv",summary)
    save_arrays(key,**model)
    save_json(folder/"inputs.json",dict(**inputs,height=digest(key),groups=digest(folder/"groups.csv"),
                                        stations=digest(folder/"stations.csv")))
    return model


def height_at(model,s):
    return np.interp(s,model["axis"],model["rise"],left=0.,right=0.)



def band_scales(out):
    """Typical colour width in resolved views. Fixed before any new PTZ adjustment."""
    from .ptz_parallax import rows
    table=rows(out/"rail_model"/"stations.csv")
    good=[r for r in table if int(r["programmes"])>=3 and int(r["mounts"])>=2]
    require(good,"no independent reference band widths")
    v=np.array([[r["blue_width_cm"],r["reference_cm"]] for r in good],float)
    scale=np.median(v,axis=0)
    require(np.isfinite(scale).all() and (scale>0.).all(),"invalid reference band width")
    return scale


def band_correction(p,bias,scale):
    """Bound the outward spread of the half-height edge using both observed flanks.

    A narrow unresolved strip can be wider in the image than its geometric
    projection. For a symmetric spread, each edge moves half that excess.
    Use a half correction on the blue top, whose exterior is heterogeneous.
    The sign and magnitude of the edge's reprojection residual are never used.
    """
    width=scale[p["side"]]-bias
    excess=np.maximum(p["width"]-width,0.)*p["g"]
    return SIGNS[p["side"]]*np.minimum(3.2,.5*excess)*np.where(p["side"]==0,.5,1.)


def probes(item,a,model,scale=None):
    """Use measured blue and yellow fronts. The kick plate may be partly covered."""
    from .ptz_line_replay import BOARD
    p=rail_sites(item,a)
    if not len(p["frame"]):return None
    top=p["side"]==0
    bias=np.where(top,0.,height_at(model,p["course"]))
    if scale is not None:p["uv"][:,1]+=band_correction(p,bias,scale)
    xyz,n,g,e=rail_projection(item[5],item[6],p["frame"],p["pid"],p["station"],p["uv"],bias,item[4]["metres"])
    group=p["frame"]*2+p["side"]
    # Keep thin bands as measurements with reduced precision.
    width=p["width"]*p["g"]
    mass=np.clip(width/8.,.20,1.)/(1.+(p["spread"]/2.)**2)
    mass/=np.maximum(8.,np.bincount(group)[group])
    return dict(frame=p["frame"],xyz=xyz,uv=p["uv"],n=n,base=e,label=p["pid"],kind=np.full(len(top),BOARD),
                mass=mass,ink=top)



def matched_yellow(item,cam,model,out,path):
    """Test the visible edge on the original, independently located chroma transects."""
    from scipy.spatial import cKDTree
    from .ptz_line_replay import BOARD
    pg,k,m,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    src=out/"native"/name
    with np.load(src) as z,np.load(path) as d:
        require(str(d["native_proof"])==digest(src) and str(z["source"])==sha and
                np.array_equal(z["clock"],c.pts),"changed yellow evidence")
        if not len(z["base"]):return
        pick=np.flatnonzero(z["kind"]==BOARD)
        if not len(pick):return
        frame,xyz,uv,n=(z[h][pick] for h in ("frame","xyz","uv","n"))
        e0=z["base"][pick]
        e1=d["native_error"][pick]
    key=f.keys[rails(f)[1]]
    grid,vertices,_=f.table(key)
    dist,i=cKDTree(vertices).query(xyz)
    require(np.max(dist)*w["metres"]<.005,"not a ground rail")
    s=grid[i]
    # Refine each course coordinate on the native polycurve. Keep the original xyz.
    r,v=f.at(key,s)
    s+=np.sum((xyz-r)*v,axis=1)/np.sum(v*v,axis=1)
    bias=height_at(model,(s%f.period)*w["metres"])
    actual=xyz.copy()
    actual[:,2]+=bias/(100.*w["metres"])
    def at(camera,points):
        p=camera.project(f.core,frame,points)
        require(not p["status"].any(),"lost native yellow profile")
        return np.sum((uv-p["uv"])*n,axis=1)
    b0,b1=at(c,actual),at(cam,actual)
    require(np.allclose(b0[bias==0],e0[bias==0],rtol=0,atol=.0001)
            and np.allclose(b1[bias==0],e1[bias==0],rtol=0,atol=.0001),"changed untouched rail")
    return np.c_[e0,e1,b0,b1],bias


def matched_alerts(item,trial,p,e,corrected):
    """Recheck the actual station of each flagged rail observation on the same PTS."""
    from .ptz_parallax import rows
    pg,k,m,_,w,f,c,_=item
    path=trial/"fit"/pg
    alerts=[r for r in rows(path/(k+"_spans.csv")) if r["name"] in ("board.bottom","board.top")]
    if not alerts:return
    with np.load(path/(k+".npz"))as fit:
        z={h:fit[h] for h in ("pid","frame","station","err","primary")}
    n=int(z["primary"])
    pts=c.pts[z["frame"][:n]]
    for r in alerts:
        pid=int(r["pid"])
        first,last=int(r["first_pts"]),int(r["last_pts"])
        obs=np.flatnonzero((z["pid"][:n]==pid)&(pts>=first)&(pts<=last))
        require(len(obs)==int(r["observations"]),"incorrect rail span")
        if r["flag"]=="persistent":obs=obs[abs(z["err"][obs])>=6.]
        scans=np.flatnonzero((p["pid"]==pid)&(p["pts"]>=first)&(p["pts"]<=last))
        found=[]
        for frame in np.intersect1d(p["frame"][scans],z["frame"][obs]):
            j=scans[p["frame"][scans]==frame]
            h=obs[z["frame"][obs]==frame]
            dist=abs(z["station"][h,None]-p["station"][j])
            distance=np.minimum(dist,abs(f.period-dist))*w["metres"]
            ii=np.flatnonzero(distance.min(1)<=.25)
            if len(ii):
                idx=j[np.argmin(distance[ii],axis=1)]
                found.extend(zip(h[ii],idx))
        q=np.array(found,dtype=int).reshape(-1,2)
        ix=np.unique(q[:,1])
        def mid(a):
            return np.median(abs(a[ix])) if len(ix) else None
        yield dict(programme=pg,shot=k,mount=m,pid=pid,label=r["name"],flag=r["flag"],first_pts=first,last_pts=last,
                   selected=len(obs),matched=len(found),samples=len(ix),frames=len(np.unique(p["frame"][ix])),
                   physical_before=mid(e[:,0]),physical_after=mid(e[:,1]),edge_before=mid(e[:,2]),
                   edge_after=mid(e[:,3]),band_before=mid(corrected[:,0]),band_after=mid(corrected[:,1]))


def audit_rails(ctx,job,cfg,out,trial,dest,workers):
    from .ptz_line_report import installed,change
    from .ptz_report import csv_file
    from .ptz_replay import arrays
    from collections import defaultdict
    model=height_map(ctx,job,out,workers)
    scale=band_scales(out)
    inputs=read(out/"rails/files.json")
    state=np.asarray(read(trial/"proposal.json")["state"])
    def measure(item):
        pg,k,m,_,w,f,c,source=item
        name=pg+"/"+k+".npz"
        cam,_=installed(ctx,cfg,item,trial/"fit"/name,state)
        path=out/"rails"/name
        require(digest(path)==inputs[name],"rail evidence changed")
        a=arrays(path)
        p=rail_sites(item,a)
        side=p["side"]
        rise=np.where(side==1,height_at(model,p["course"]),0.)
        def replay(camera,lift):
            return rail_projection(f,camera,p["frame"],p["pid"],p["station"],p["uv"],lift,w["metres"])[3]
        e=np.c_[p["raw"],replay(cam,0.),replay(c,rise),replay(cam,rise)]
        end=side==1
        primary=rise>=.5
        shift=band_correction(p,rise,scale)
        corrected=e[:,2:]+shift[:,None]
        metrics=dict(blue=e[~end,:2],yellow_ground=e[end,:2],yellow_visible=e[end,2:],
                     blue_band=corrected[~end],yellow_band=corrected[end],
                     phase_blue=np.c_[e[~end,3],corrected[~end,1]],
                     phase_yellow=np.c_[e[end,3],corrected[end,1]],
                     raised_low_band=np.c_[e[:,1],corrected[:,1]][primary&(p["height"]<160)],
                     raised_band=np.c_[e[:,1],corrected[:,1]][primary],
                     visible_change=e[end][:,[0,3]],raised_fit=e[primary][:,[1,3]],
                     raised_low_resolution=e[primary&(p["height"]<160)][:,[1,3]],
                     raised_large=e[rise>=2.][:,[1,3]],blue_low=e[~end&(p["height"]<160),:2],
                     blue_high=e[~end&(p["height"]>=160),:2])
        native=matched_yellow(item,cam,model,out,trial/"direct"/name)
        if native is not None:
            values,d=native
            metrics.update(yellow_original=values[:,:2],yellow_remeasured=values[:,2:],
                           yellow_separate_scan=values[d>=.5][:,[1,3]])
        top,_=paired_rails(p)
        row=dict(programme=pg,shot=k,mount=m,sites=len(a["flags"]),captured=len(a["use"]),
                 ambiguous=int(a["dual"].sum()),pairs=len(top),accepted=len(e),blue=int((~end).sum()),
                 yellow=int(end.sum()),adjusted=int(primary.sum()))
        return row,metrics,list(matched_alerts(item,trial,p,e,corrected))
    by=defaultdict(list)
    rows=[]
    matches=[]
    with ThreadPoolExecutor(workers) as pool:
        for record,metrics,alerts in pool.map(measure,cv.items(ctx,job)):
            rows.append(record)
            matches.extend(alerts)
            for key,y in metrics.items():by[record["programme"],record["mount"],key].append(y)
    short=[]
    for pg in ["all",*sorted({k[0] for k in by})]:
        for m in ["all",*sorted({k[1] for k in by})]:
            for label in sorted({k[2] for k in by}):
                v=[r for (g,t,h),group in by.items() if pg in (g,"all") and m in (t,"all") and label==h for r in group]
                if not v:continue
                short.append(dict(programme=pg,mount=m,measure=label,**change(np.vstack(v))))
    csv_file(dest/"rail_checks.csv",rows)
    csv_file(dest/"rail_alerts.csv",matches)
    csv_file(dest/"rail_scores.csv",short)
    # This is an estimate of the exposed colour edge, never a change to the
    # board contact surface or to the plane used for the skater's blades.
    save_arrays(dest/"visible_rails.npz",**model,scale_cm=scale,
                source=digest(out/"rail_model/inputs.json"))
    from .ptz_parallax import rows as table
    for old,new in (("stations","rail_stations"),("groups","rail_groups")):
        csv_file(dest/(new+".csv"),table(out/"rail_model"/(old+".csv")))
    return dict(counts={k:sum(int(r[k]) for r in rows) for k in rows[0] if k not in ("programme","mount","shot")},
                map=digest(out/"rail_model/height.npz"),source=digest(out/"rails/files.json"),scale_cm=scale.tolist(),
                visible=digest(dest/"visible_rails.npz"),supported=int(np.count_nonzero(model["rise"])),
                scores=[r for r in short if r["programme"]==r["mount"]=="all"])
