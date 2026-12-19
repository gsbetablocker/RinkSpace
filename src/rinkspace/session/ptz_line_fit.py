"""Common physical ice coordinates with continuous PTZ on registered source packets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np
from scipy import sparse

from . import ptz_bundle as ba,ptz_circle_fit as cf,ptz_faceoff as fa,ptz_joint as pj,ptz_parallax as pa
from .ptz_experiment import eliminate,save_arrays
from .ptz_factors import backend
from ..review import ptz_circle_metric as mt,ptz_circle_views as cv
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field,residuals
from ..review.ptz_inputs import digest,read,require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..storage import AssetStore


def lane_directions(values,metres,code,*,across):
    """Move one carrier in the native chart without tearing its junctions."""
    require(metres>0 and values[15]>0,"metric lane scale")
    cm=.01/(metres*values[15])
    base=6+39
    D=np.zeros((len(values),2))
    if across:
        if 320<=code<324:
            start=64+code-320
        else:
            row,edge=divmod(code-300,3)
            require(0<=row<4 and edge==1,"transverse carrier required")
            start=56+row
        D[base+start,0]=cm
        D[base+start+4,1]=.005
    else:
        row,edge=divmod(code-312,2)
        require(0<=row<4,"longitudinal carrier required")
        for j in range(2):
            # The two offsets live at the house stations, not at the clipped endpoints.
            D[base+48+row+4*j,j]=(1-2*edge)*cm
            D[6+147+row+4*j,j]=.5*cm
    return D


def line_directions(raw,values,labels,metres):
    """Carrier shift, drift per 10 m, cross-line shift, drift per 2 m, two side anchors (cm)."""
    codes = {p["label"]:p.get("generated_code",-1) for p in raw["paths"]}
    require(len(labels)==3 and all(h in codes for h in labels) and raw["shared_geometry_options"]==1023
            and len(raw["shared_layout"])==155,"line layout")
    carrier,cross,side = [codes[h] for h in labels]
    j,r = carrier-400,cross-320
    require(j in (1,2) and 0<=r<4 and side in (312+2*r,313+2*r),"incompatible lines")
    require(metres>0 and values[25]>0 and values[15]>0,"metric scale")
    cm = .01/metres
    D = np.zeros((len(values),6))
    base = 6+39
    D[base+72+j,0]=cm/values[25]
    D[base+77+j,1]=.001
    D[:,2:4]=lane_directions(values,metres,cross,across=True)
    D[:,4:6]=lane_directions(values,metres,side,across=False)
    return D


def inner_directions(raw,values,labels,metres):
    """Release the existing inner colour boundary without changing any other radius."""
    codes={p["label"]:p.get("generated_code",-1) for p in raw["paths"]}
    D=np.zeros((len(values),len(labels)))
    require(values[10]>0 and values[12]>0 and metres>0,"inner scale")
    for j,h in enumerate(labels):
        row,band=divmod(codes[h]-100,4)
        require(0<=row<4 and band==1,"front inner ring required")
        D[6+39+16+4*row+band,j]=.01/(metres*values[10]*values[12])
    return D


def paint_layout(paint):
    """Ordered coordinates of neighbouring markings. All limits are in centimetres."""
    sizes={"rear":5,"front":5,"stripes":3,"sides":2,"cross":2}
    require(not set(paint)-set(sizes)-{"plane"},"unknown neighbouring marking")
    for family,size in sizes.items():
        for h,limits in sorted(paint.get(family,{}).items()):
            require(isinstance(h,str) and (len(limits)==size or (family=="sides" and len(limits)==1))
                    and np.isfinite(limits).all() and min(limits)>=0,"invalid marking bounds")
            yield family,h,limits
    if "plane" in paint:
        limits=paint["plane"]
        require(isinstance(limits,dict) and set(limits)=={"centre_cm","per_15m_cm"},"marking plane axes")
        bounds=[limits["centre_cm"],limits["per_15m_cm"]]
        require(np.isfinite(bounds).all() and min(bounds)>=0,"invalid marking plane limits")
        yield "plane","ice",bounds


def field_axes(rear,cfg):
    """Stable metric coordinate names, in the same order as extended()."""
    axes=[]
    def add(h,*keys):
        axes.extend(h+"."+k for k in keys)
    for h in rear:add(h,"x","y","inner","middle","outer")
    for h in rear:add(h,"lane_offset")
    add(cfg["faceoff"],"x","y","radius")
    add(cfg["labels"][0],"x","y","radius")
    front=[cfg[k][1].rsplit(":",1)[0] for k in ("labels","control")]
    for h in front:add(h,"x","y","outer","middle")
    carrier,cross,side=cfg["focus"]
    add(carrier,"offset","per_10m")
    add(cross,"offset","per_2m")
    add(side,"front","rear")
    for h in front:add(h,"inner")
    for family,h,limits in paint_layout(cfg.get("paint",{})):
        if family=="rear":add(h,"x","y","inner","middle","outer")
        elif family=="front":add(h,"x","y","inner","outer","middle")
        elif family=="stripes":add(h,"x","y","radius")
        elif family=="sides":add(h,*("front","rear")[:len(limits)])
        elif family=="cross":add(h,"offset","per_2m")
        else:add(h,"marking_z","marking_z_per_15m_y")
    require(len(set(axes))==len(axes),"duplicate field axis")
    return axes


def paint_directions(scene,metres,cfg):
    """Additional native geometry derivatives, retaining independent lane anchors."""
    v=scene.values
    paths={p["label"]:p for p in scene.raw["paths"]}
    cm=.01/metres
    for family,h,limits in paint_layout(cfg["paint"]):
        if family=="plane":continue
        if family in ("sides","cross"):
            require(h in paths,"unmapped lane")
            # Rows with an independent rear centre already have both rear
            # degrees of freedom once one side is released. Release only the
            # front station of the opposite side there.
            yield lane_directions(v,metres,paths[h].get("generated_code",-1),across=family=="cross")[:,:len(limits)]
            continue
        if family=="stripes":
            D=pa.faceoff_directions(scene.raw,v,h,metres)
        elif family=="rear":
            house=(paths[h+":inner"]["generated_code"]-100)//4
            D=np.zeros((len(v),5))
            D[:,:3]=pa.coords(scene.raw,v,[h],metres)
            D[6+147+house,1]=-cm/v[15]
            for j,scale in ((2,v[13]),(3,1.)):
                D[6+39+16+4*house+j,j+1]=cm/(v[10]*scale)
        else:
            tags=[cfg["labels"][0],h+":outer",h+":middle",h+":inner"]
            main=cf.directions(scene.raw,v,tags,metres)[:,3:]
            inner=inner_directions(scene.raw,v,tags[3:],metres)
            D=np.c_[main[:,:2],inner,main[:,2:]]
        if family!="stripes":
            # Evaluate the old side carriers at the moved house anchors. The
            # already measured independent lanes retain their slope, width and
            # intersection with both transverse carriers exactly.
            hidx=(paths[h+":inner"]["generated_code"]-100)//4
            r=hidx%4
            q=v[6:161]
            d=q[39:]
            run=q[1]-q[0]+q[3]*(d[8+r]-d[4+r])
            require(run>0 and q[9]>0,"degenerate ice lane")
            centre=q[3]*d[12+r]+q[9]*(q[151+r]-q[147+r])
            D[6+147+hidx,0]=cm*centre/(run*q[9])
            D[6+39+48+hidx,0]=cm*(d[52+r]-d[48+r])/run
            if family=="front":
                for column in (56,64):
                    D[6+39+column+r,1]=cm*d[column+4+r]/q[9]
        yield D


def expanded(scene,metres,cfg):
    if not cfg.get("paint"):return scene
    D=np.hstack([scene.directions,*paint_directions(scene,metres,cfg)])
    require(np.linalg.matrix_rank(D)==D.shape[1],"overlapping marking coordinates")
    if "plane" in cfg["paint"]:
        # The last two coordinates only affect optical z. None of the native
        # rink entries or board stations encode this material-specific offset.
        require(metres>0 and np.isfinite(metres),"invalid marking units")
        return replace(scene,directions=np.c_[D,np.zeros((len(D),2))],
                       plane_basis=np.array([.01/metres,.01/15.]))
    return replace(scene,directions=D)


def expanded_path(previous,ledger,weights,cfg):
    folder=previous/("refined" if weights is None else "corrected" if ledger=="material_conflicts" else "reweighted")
    if not cfg.get("paint"):return folder
    import json
    code=hashlib.sha256(json.dumps(cfg["paint"],sort_keys=True).encode()).hexdigest()[:16]
    return folder/("paint_"+code)


def extended(scene,metres,cfg):
    other = cfg["control"]
    require(len(scene.circles)==4 and other[0]==scene.circles[0] and set(scene.circles[1:]).isdisjoint(other),
            "separate neighbouring house required")
    second = cf.directions(scene.raw,scene.values,other,metres)[:,3:]
    line = line_directions(scene.raw,scene.values,cfg["focus"],metres)
    inner=inner_directions(scene.raw,scene.values,[scene.circles[3],other[3]],metres)
    return expanded(replace(scene,directions=np.c_[scene.directions,second,line,inner]),metres,cfg)


def configure(ctx,metric,cfg):
    tasks,groups,side,spec,ref,src,borders,old,parent = ctx
    params = read(metric/"inputs.json")
    cfg = dict(cfg,labels=params["labels"],control=params["control"],faceoff=next(iter(tasks.values()))["faceoff"])
    require(len(spec["targets"])==2 and len(cfg["labels"])==len(cfg["control"])==4,"scene coordinates")
    active = {pg:dict(w,circle_labels=cfg["labels"],guard_root=old.parent,material_ledger=old/"materials.csv")
              for pg,w in tasks.items()}
    base = (active,groups,side,spec,ref,src,borders,parent,None)
    return base,cfg


class RegisteredShot(ba.BundleShot):
    """The earlier registrations already have a camera and closest-point audit.
    Use the full native control net, and a prior on increments about that camera.
    """
    def __init__(self,w,f,c,spec):
        self.w,self.k,self.f,self.c=dict(w,closed=True),w["shot"],f,c
        lib=spec["native_library"]
        self.core=backend(lib["path"],lib["sha256"])
        self.units=ba.lateral_scales(w["metres"])
        self.options=1023
        data=AssetStore(Path.cwd()).data
        folder=data/"events"/w["event"]/spec["audit"]/w["programme"]/self.k
        audit=read(folder/"geometry.json")
        require(digest(folder/"rows.npz")==audit["hashes"]["rows.npz"],"registered audit changed")
        with np.load(folder/"rows.npz") as z:
            ids=np.flatnonzero(z["keep"] & z["current"])
            self.a={h:z[h][ids] for h in ("frame","path","uv","normal","fixed","station","radius","keep","row","gate_row")}
            self.a["protected"]=protected_material(z["material"])[z["mat"][ids]]
            self.station=z["s"][ids]
            self.normal=self.a["normal"]
            self.n_current=len(ids)
            self.base_error=z["err"][ids]
            self.rejected=int((z["current"]&~z["keep"]).sum())
        a=self.a
        # Stay on the registered glyph stroke, including when the packet only
        # stored an uninitialized station. Preserve the original UV and normal.
        print_row=np.array([f.paths[h]["kind"]==8 for h in f.keys])[a["path"]]
        a["station"][print_row]=self.station[print_row]
        # Retain a rank-one normal residual. Even an orientation check can
        # accept the parallel stroke on the far side of a narrow letter.
        a["radius"][print_row]=0.
        with np.load(w["packet"]) as z:
            use=z.get("eligible",np.ones(len(z["pts"]),bool)).astype(bool)
            # Honour the registration's existing admission ledger. No new fold
            # split, including for frames with a previous failed reading.
            if w["roles"] is not None and "fold" in z:
                use &= np.isin(z["fold"],w["roles"])
            require(np.array_equal(a["row"],np.flatnonzero(use))
                    and np.array_equal(c.pts[a["frame"]],z["pts"][use])
                    and np.array_equal(a["uv"],z["uv"][use])
                    and np.array_equal(np.array(f.keys)[a["path"]],z["path"][use]),"incomplete registered packet")
        require(np.isfinite(self.station).all() and np.isfinite(self.base_error).all() and (a["path"]>=0).all(),
                "unresolved registered rows")
        _,group = np.unique([f.paths[h]["label"] for h in f.keys],return_inverse=True)
        key = group[a["path"]]*len(c.pts)+a["frame"]
        a["weight"]=1./np.sqrt(np.maximum(1.,np.bincount(key)[key]/12))
        a["weight"][a["fixed"]]=1.5
        a["weight"][a["gate_row"]]*=.05
        self.ground_rows=np.zeros(0,int)
        self.ground_matrix=np.empty((0,2,2))
        self.pan_bounds=None
        n=len(c.ctrl)
        mag=np.exp(np.clip(c.ctrl[:,2],-700.,700.))
        self.mag=np.c_[mag,mag,np.full(n,800.)]
        self.motion=sparse.diags(1./self.mag.ravel(),format="csr")
        d=ba.difference(n)
        self.L=sparse.vstack((sparse.eye(3*n)/16.,d/.22,(ba.difference(n-1)@d)/.24),format="csr")
        self.prior=self.L.T@self.L
        self.offset=np.zeros(self.L.shape[0])
        self.prior_gradient=np.zeros(3*n)


def restore(base,cfg,item):
    pg,k,m,primary,w,f,c,sha = item
    if primary:
        p,cam,raw,audit=fa.restore(base,pg,k)
        b=p.b
        require(np.array_equal(c.pts,cam.pts) and np.array_equal(c.ctrl,cam.ctrl)
                and np.array_equal(c.rig,cam.rig),"parent camera changed")
        p.scene=extended(p.scene,w["metres"],cfg)
        p.delta=np.r_[p.delta,np.zeros(p.scene.directions.shape[1]+pj.NC-len(p.delta))]
        b.base_error=raw["err"]
        b.rejected=0
        sc=p.set_scene(p.delta)
    else:
        w=dict(w,faceoff=cfg["faceoff"],circle_labels=cfg["labels"])
        b=RegisteredShot(w,f,c,base[3])
        sc=extended(pa.ring_directions(b,base[3]["targets"]),w["metres"],cfg)
        b.layout=sc.values[6:161]
        audit={}
        p=SimpleNamespace(b=b,scene=sc,controls=np.zeros(c.ctrl.size),delta=np.zeros(pj.NC+sc.directions.shape[1]))
    b.w=dict(b.w,guard_ring=True)
    require(len(p.delta)==pj.NC+34+sum(len(x) for _,_,x in paint_layout(cfg.get("paint",{}))) and len(b.base_error)==len(b.a["row"])
            and np.all(b.a["weight"]>0) and b.a["keep"].all(),"line fit dimensions")
    return p,sc,audit


def store_matrix(values,name,matrix):
    M=matrix.tocsr()
    M.eliminate_zeros()
    for h in ("data","indices","indptr","shape"):
        values[name+h]=getattr(M,h)


def matrix(z,name):
    return sparse.csr_matrix(tuple(z[name+h] for h in ("data","indices","indptr")), shape=tuple(z[name+"shape"]))


def stamp(sc):
    basis=getattr(sc,"plane_basis",None)
    return hashlib.sha256(sc.values.tobytes()+sc.directions.tobytes()+
                          (b"" if basis is None else basis.tobytes())).hexdigest()


def build(base,cfg,item,path):
    pg,k,m,primary,w,f,c,sha=item
    p,sc,audit=restore(base,cfg,item)
    b=p.b
    nc=sc.directions.shape[1]
    (H,g),cost=b.linearize(p.controls,c.rig,p.delta[:pj.NC],scene=sc,reduce=False)
    values={}
    if primary:
        from .ptz_ice_marks import local_response
        for R,weight in fa.supplemental(p,c,audit,derivative=True):
            A=sparse.hstack((R,sparse.csr_matrix((len(weight),nc))),format="csr")
            H=H+A.T.multiply(weight)@A
        A,local=local_response((*base[:-1],base[-2]),p,c,[dict(row=i) for i in audit.get("reweighted",[])],
                                include_head=True,growth=.65)
    else:
        A,local=sparse.csr_matrix((0,len(g)-nc)),np.empty(0)
    for name,M in (("H",H),("A",A),("P",b.prior)):store_matrix(values,name,M)
    require(np.isfinite(g).all() and np.isfinite(H.data).all(),"nonfinite normal block")
    save_arrays(path,**values,local=local,g=g,nv=len(p.controls),nc=nc,clock=c.pts,source=sha,
                delta=p.delta,units=b.units,total=len(b.a["row"]),primary=b.n_current,rejected=b.rejected,
                cost=cost,scene=stamp(p.scene),rig=c.rig)
    return digest(path)


def normals(ctx,job,base,cfg,folder,workers):
    folder.mkdir(exist_ok=True,parents=True)
    key=folder/"normal.json"
    seen=read(key) if key.exists() else {}
    planned=set()
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            target=folder/pg/(k+".npz")
            require(target.resolve().parent.parent==folder,"normal destination")
            name=target.relative_to(folder).as_posix()
            target.parent.mkdir(exist_ok=True)
            planned.add(name)
            if name in seen:
                require(digest(target)==seen[name],"line normals changed")
            else:
                pending[name]=pool.submit(build,base,cfg,item,target)
        for name,t in pending.items():
            seen[name]=t.result()
            save_json(key,seen)
            print(len(seen),name,"joint normal",flush=True)
    require(set(seen)==planned,"extra shot")
    return seen


def run(args,ctx,job,cfg,out,index):
    base,cfg=configure(ctx,ctx[-1]/cfg["metric"],cfg)
    folder=out/"equations"
    folder.mkdir(exist_ok=True)
    key=dict(schema="rinkspace.line-normals/2",inputs=digest(out/"scan"/"inputs.json"),
             controls=digest(out/"scan"/"controls.json"),arcs=digest(out/"arc_review"/"checks.json"))
    if (folder/"inputs.json").exists():
        require(read(folder/"inputs.json")==key,"line fit receipts")
    else:
        save_json(folder/"inputs.json",key)
    normals(ctx,job,base,cfg,folder,args.workers)
    if args.stage!="normals":
        return refinement(args,ctx,job,base,cfg,out,index)

def flow_block(w,c,f,motion,spec,*,origin=None):
    """Row-timed legacy flow, reduced over occupied image regions only."""
    folder=AssetStore(Path.cwd()).data/"events"/w["event"]/spec["audit"]/w["programme"]/w["shot"]
    path=folder/"pixels.npz"
    require(digest(path)==read(folder/"pixels.json")["hashes"]["pixels.npz"],"registration motion changed")
    with np.load(path) as z:
        flow=z["flow"]
        require(np.array_equal(z["pts"],c.pts) and np.array_equal(z["rig"],c.rig if origin is None else origin.rig),"flow registration")
    if not len(flow):
        return sparse.csr_matrix((c.ctrl.size,c.ctrl.size)),np.zeros(c.ctrl.size)
    i=flow[:,0].astype(int)
    world=flow[:,14:17].astype(float)
    def at(cam,fr):
        p=cam.project(f.core,fr,world)
        require(not p["status"].any(),"invalid background projection")
        return p["uv"]
    end=at(c,i+1)
    e=end-at(c,i)-flow[:,4:6]
    jac=np.stack([(at(replace(c,ctrl=c.ctrl+d),i+1)-end)*1.e6 for d in np.eye(3)*1.e-6],axis=2)
    # A smooth edge only observes normal motion. Both axes of a texture
    # point are measured by the bidirectional tracking audit.
    take=flow[:,11]<.5
    n=flow[take,12:14].astype(float)
    e[take]=n*np.sum(e[take]*n,axis=1)[:,None]
    jac[take]=n[:,:,None]*np.einsum("ni,nij->nj",n,jac[take])[:,None,:]
    bins=(flow[:,2]//320+6*(flow[:,3]//270)).astype(int)
    cell=i*24+bins
    quality=1./(1.+np.sum(e*e,axis=1)/.38**2)
    count=np.bincount(cell,quality,minlength=len(c.pts)*24)
    support=np.sum(count.reshape(-1,24)>=1.,axis=1)
    mass=quality/np.maximum(count[cell],1.)
    mass*=np.where(support[i]>=3,1.,.1)/np.maximum(support[i],3)
    weight=np.sqrt(mass)/.045
    pairs=np.c_[flow[:,2:4],flow[:,2:4]+flow[:,4:6]]
    R=ba.relative_motion(c,i,pairs,jac*weight[:,None,None])@motion
    return (R.T@R).tocsr(),R.T@(e*weight[:,None]).ravel()


def representatives(frame,path,error,fixed):
    """Use the actual middle observation(s) of every well-fitted region."""
    n=int(frame.max(initial=0))+1
    code=path.astype(np.int64)*n+frame
    index=np.flatnonzero(~fixed)
    order=index[np.lexsort((abs(error[index]),code[index]))]
    if not len(order):
        return np.empty(0,int),np.empty(0)
    i=np.r_[0,np.flatnonzero(np.diff(code[order]))+1]
    count=np.diff(np.r_[i,len(order)])
    middle=order[i[:,None]+np.c_[(count-1)//2,count//2]]
    med=abs(error[middle]).mean(1)
    use=(count>=3)&(med<=2.75)
    return middle[use].ravel(),np.repeat(med[use],2)


def evidence(base,cfg,item,path):
    from . import ptz_shift as ps
    from ..review import ptz_line_replay as lr

    pg,k,m,primary,w,f,c,sha=item
    p,sc,_=restore(base,cfg,item)
    b=p.b
    n=b.n_current
    ids,med=representatives(b.a["frame"][:n],b.a["path"][:n],b.base_error[:n],b.a["fixed"][:n])
    # Verified point correspondences use two independent screen coordinates.
    fixed=np.flatnonzero(b.a["fixed"][:n] & (abs(b.base_error[:n])<=2.75))
    nr=len(ids)
    ids=np.r_[ids,np.repeat(fixed,2)]
    med=np.r_[med,np.repeat(abs(b.base_error[fixed]),2)]
    frame=b.a["frame"][ids]
    normal=b.normal[ids].copy()
    normal[nr:]=np.tile(np.eye(2),(len(fixed),1))
    xyz=np.empty((len(ids),3))
    code=b.a["path"][ids]
    static=np.ones(len(code),bool)
    known={r["id"] for r in sc.raw["paths"] if "generated_code" in r}
    names=np.array([b.f.paths[h]["label"] for h in b.f.keys])
    for j in np.unique(code):
        key=b.f.keys[j]
        pick=code==j
        xyz[pick]=b.f.at(key,b.station[ids[pick]])[0]
        if key in known and b.f.paths[key]["kind"] in (0,1):
            static[pick]=False
    def error(cam):
        r=cam.project(f.core,frame,xyz)
        require(not r["status"].any(),"invalid regional response")
        return np.sum(normal*(b.a["uv"][ids]-r["uv"]),1)
    if len(ids):
        e,A=ps.local_jacobian(b,c,p.delta[:pj.NC],frame,error)
        require(np.allclose(e[:nr],b.base_error[ids[:nr]],rtol=0,atol=1.e-5),"regional replay")
        v=c.project(f.core,frame,xyz,jac=True)
        J=-np.einsum("ni,nij->nj",normal,v["jacobian_xyz"])
        z=dict(kind=np.where(static,lr.CORNER,0),label=names[code],xyz=xyz)
        B=lr.field_jacobian(z,J,p.scene,p.delta[pj.NC:],b.f)
        R=sparse.hstack((A,B),format="csr")
    else:
        e=np.empty(0)
        R=sparse.csr_matrix((0,c.ctrl.size+len(p.delta)))
    data={}
    store_matrix(data,"R",R)
    if not primary:
        H,g=flow_block(w,c,f,b.motion,base[3])
        store_matrix(data,"F",H)
        data["fg"]=g
    save_arrays(path,**data,e=e,med=med,ids=ids,station=b.station[ids],clock=c.pts,source=sha,
                delta=p.delta,scene=stamp(p.scene),frame=frame,path=code,normal=normal)
    return digest(path)


def guards(ctx,job,base,cfg,out,workers):
    folder=out/"guards"
    folder.mkdir(exist_ok=True)
    key=folder/"files.json"
    seen=read(key) if key.exists() else {}
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            path=folder/pg/(k+".npz")
            require(path.resolve().parent.parent==folder,"regional output")
            path.parent.mkdir(exist_ok=True)
            name=path.relative_to(folder).as_posix()
            if name in seen:
                require(digest(path)==seen[name],"different regional evidence")
            else:
                pending[name]=pool.submit(evidence,base,cfg,item,path)
        for name,t in pending.items():
            seen[name]=t.result()
            save_json(key,seen)
            if len(seen)%10==0:print("regional & motion",len(seen),flush=True)
    require(set(seen)==set(read(out/"equations"/"normal.json")),"missing regional blocks")
    return seen


def installation_heads(ctx,job):
    """A common rig is an explicit hypothesis, initialized with the two current calibrations."""
    bank={}
    for pg,k,m,primary,w,f,c,sha in cv.items(ctx,job):
        if not primary:continue
        old=bank.setdefault(m,{}).setdefault(pg,c.rig)
        require(np.array_equal(old,c.rig),"inconsistent anchor rig")
    result={}
    for m,rigs in bank.items():
        base=next(iter(rigs.values()))
        offsets=[pa.rig_difference(base,r) for r in rigs.values()]
        result[m]=ba.mount(base,np.mean(offsets,axis=0))
    return result



def ranged_heads(ctx,job):
    """Start with the current two calibrations. Repair only out-of-range radial extrapolation."""
    from ..review.ptz_optics_limits import disk_margin,zoom_interval
    target=installation_heads(ctx,job)
    bank={m:[] for m in target}
    for pg,k,m,_,w,f,c,sha in cv.items(ctx,job):
        lo,hi=zoom_interval(c)
        bank[m].append((lo,hi,pg+"/"+k,c.rig))
    record={}
    radial=np.array([31,32,33,34,39,40])
    for m,rows in bank.items():
        rig=target[m]
        low,high=min(t[0] for t in rows),max(t[1] for t in rows)
        margin=disk_margin(rig,(low,high),steps=4096)[0]
        info=dict(log_f=[low,high],before=margin,reference=None,fraction=0.)
        if margin<.005:
            # Re-use the widest compatible observation. The hinge and
            # reference focal must be identical for convex interpolation.
            for _,_,name,other in sorted(rows,key=lambda x:x[:3]):
                if not np.array_equal(rig[[24,25,38]],other[[24,25,38]]):
                    continue
                for alpha in np.linspace(.05,1.,20):
                    r=rig.copy()
                    r[radial]+=alpha*(other[radial]-r[radial])
                    if disk_margin(r,(low-.05,high+.05),steps=4096)[0]>.02:
                        target[m]=r
                        info.update(reference=name,fraction=float(alpha))
                        break
                if info["reference"] is not None:
                    break
        info["after"]=disk_margin(target[m],(low,high),steps=4096)[0]
        info["rig"]=target[m].tolist()
        require(info["after"]>=.005,"no full-field shared optical seed")
        record[m]=info
    return target,record

def station_locations(f,code,station):
    xyz=np.empty((len(code),3))
    for h in np.unique(code):
        i=np.flatnonzero(code==h)
        xyz[i]=f.at(f.keys[h],station[i])[0]
    return xyz


def transport(item,target,guard,path):
    """Re-estimate each continuous trajectory before using a shared installation.

    The first image transfer only initializes pan, tilt and log-focal. Restore
    the observed normal distances using exact exposure and readout times.
    """
    from scipy.sparse.linalg import spsolve
    from .ptz_factors import bind_mount
    from .ptz_shift import local_jacobian

    pg,k,m,primary,w,f,c,sha=item
    require(sha==str(guard["source"]) and np.array_equal(c.pts,guard["clock"]),"installation reference")
    from ..review.ptz_optics_limits import tidy_padding,zoom_interval,disk_margin
    c=tidy_padding(c)
    cam=bind_mount(c,None,target,f.core)
    xyz=station_locations(f,guard["path"],guard["station"])
    idx,n=guard["frame"],guard["normal"]
    def project(h):
        if not len(idx):return np.empty((0,2))
        p=h.project(f.core,idx,xyz)
        require(not p["status"].any(),"invalid installation")
        return p["uv"]
    ref=project(c)
    def error(h):
        return guard["e"]-np.sum(n*(project(h)-ref),1)
    scale=np.exp(c.ctrl[:,2])
    b=SimpleNamespace(mag=np.c_[scale,scale,np.full(len(scale),800.)])
    seed=cam.ctrl
    D=ba.difference(len(seed))
    L=sparse.vstack([sparse.eye(seed.size)/60.,D/.9,(ba.difference(len(seed)-1)@D)/.45],format="csr")
    H=L.T@L
    start=error(cam)
    x=np.zeros(seed.size)
    for j in range(6 if len(idx) else 0):
        if j in (0,2):
            at,A=local_jacobian(b,cam,None,idx,error,controls_only=True)
            e=at-A@x
        residual=e+A@x
        weight=1./np.hypot(1.,residual/(10. if not j else 2.))
        x=spsolve(H+A.T.multiply(weight)@A,-A.T@(weight*e))
        cam=replace(cam,ctrl=seed+x.reshape(-1,3)/b.mag)
    cam=tidy_padding(cam)
    final=error(cam)
    span=zoom_interval(cam)
    margin=disk_margin(cam.rig,span,steps=4096)[0]
    require(np.isfinite(final).all() and np.array_equal(cam.pts,c.pts) and np.array_equal(cam.rig,target),
            "invalid physical transfer")
    save_arrays(path,pts=c.pts,tb=w["tb"],source=sha,ctrl=cam.ctrl,rig=cam.rig,seed=seed,initial=start,
                original=guard["e"],fitted=final,shift=project(cam)-ref,span=span,margin=margin)
    require(margin>0.,"shared installation misses a corner")
    return digest(path)


def head_root(out,profile):
    require(profile in (None,"metered","unified"),"unknown camera initialization")
    return out/profile if profile else out


def timing_table(out):
    from ..review.ptz_parallax import rows
    return {r["mount"]:float(r["ms"])*.001 for r in rows(out/"uprights"/"readout.csv")
            if r["programme"]==r["shot"]=="all"}


def installations(ctx,job,out,workers,*,profile=None):
    folder=head_root(out,profile)/"heads"
    folder.mkdir(exist_ok=True,parents=True)
    if profile=="metered":
        target,record={},{}
    else:target,record=ranged_heads(ctx,job)
    receipt=dict(schema="rinkspace.ranged-heads/1",guards=digest(out/"guards"/"files.json"),heads=record)
    if profile:
        timing=timing_table(out)
        require(timing and all(0.<s<.0189 for s in timing.values()),"unsupported global readout")
        receipt.update(profile=profile,timing=timing,verticals=digest(out/"uprights"/"files.json"),
                       fits=digest(out/"uprights"/"readout.csv"))
    def camera(item):
        if not profile:return target[item[2]]
        base=target[item[2]] if profile=="unified" else item[6].rig
        result=base.copy()
        result[37]=timing[item[2]]
        return result
    if (folder/"inputs.json").exists():
        require(receipt==read(folder/"inputs.json"),"shared installation changed")
    else:
        save_json(folder/"inputs.json",receipt)
    guards=read(out/"guards"/"files.json")
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    def one(item,name,path):
        source=out/"guards"/name
        require(digest(source)==guards[name],"regional evidence changed")
        return transport(item,camera(item),arrays(source),path)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k,m=item[:3]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder and name in guards,"installation output")
            if name in saved:
                require(digest(path)==saved[name],"changed installation")
                with np.load(path) as z:
                    require(np.array_equal(z["rig"],camera(item)),"changed shared head")
            else:
                path.parent.mkdir(exist_ok=True)
                pending[name]=pool.submit(one,item,name,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
            if len(saved)%10==0:print("installation trajectories",len(saved),flush=True)
    require(set(saved)==set(guards),"missing head")
    return saved



def protected_material(names):
    """Retain confirmations even when the original stroke was not station locked."""
    return np.array([any(k in str(name).lower() for k in
            ("review","accepted","confirm","manual","user","frozen","protected")) for name in names],bool)


def apply_identity(b,c,identity):
    """Apply each evidenced conflict once. No address, clock or path edits."""
    a=b.a
    i=identity["index"]
    scale=identity["factor"]
    require(i.dtype.kind in "iu" and i.ndim==1 and scale.shape==i.shape and
            (i>=0).all() and (i<b.n_current).all() and np.all(i[1:]>i[:-1]) and
            np.array_equal(identity["clock"],c.pts) and
            np.array_equal(identity["pts"],c.pts[a["frame"][i]]) and
            all(np.array_equal(identity[k],a[k][i]) for k in ("row","frame","uv","path")) and
            np.array_equal(identity["before"],a["weight"][i]) and
            not a["fixed"][i].any() and not np.isfinite(a["radius"][i]).any() and
            not ("protected" in a and a["protected"][i].any()) and
            (scale>0.).all() and (scale<1.).all(),"unbound or protected identity change")
    a["weight"][i]*=scale
    require(np.all(a["weight"]>0.),"nonpositive original weight")


def marking_columns(record,ctx,cfg,item,out,n,profile,shared):
    """Augment the scalar source derivatives without reselecting any native address."""
    from ..review import ptz_line_replay as lr
    pg,k,m,primary,w,f,c,sha=item
    parent=head_root(out,profile)
    name=pg+"/"+k+".npz"
    moved=bool(profile or shared)
    if moved:
        b,sc,delta=lr.installation_chart(ctx,cfg,item,arrays(parent/"heads"/name))
        c=b.c
    else:b,sc,delta=lr.chart(ctx,cfg,item)
    small=replace(sc,directions=sc.directions[:,:-n],plane_basis=None)
    scene=replace(sc,values=sc.values+sc.directions@delta[pj.NC:],directions=sc.directions[:,-n:])
    delta=np.zeros(n)
    # The XY parameters of the preceding targets are independent of the neighbours.
    for _,_,_,J in lr.parametric(scene,delta,f.core,f.board,cfg["labels"]+cfg["control"][1:]):
        require(np.max(abs(J))<1.e-9,"extra coordinates move a primary target")
    record.update(expanded=stamp(sc),extra=n)
    guard=arrays(out/"guards"/name)
    path=guard["path"]
    require(str(guard["source"])==sha and str(guard["scene"])==stamp(small),"different guard origin")
    labels=np.array([f.paths[h]["label"] for h in f.keys])
    dynamic=np.array([f.paths[h]["kind"] in (0,1) and f.paths[h]["layer"]=="ice" for h in f.keys])
    xyz=station_locations(f,path,guard["station"])
    z=dict(kind=np.where(dynamic[path],0,lr.CORNER),label=labels[path],xyz=xyz,
           ice=np.array([f.paths[h]["layer"]=="ice" for h in f.keys])[path])
    if len(path):
        p=c.project(f.core,guard["frame"],xyz,jac=True)
        require(not p["status"].any(),"regional marking projection")
        J=-np.einsum("ni,nij->nj",guard["normal"],p["jacobian_xyz"])
        B=lr.field_jacobian(z,J,scene,delta,f)
    else:B=np.zeros((0,n))
    store_matrix(record,"extra_G",sparse.csr_matrix(B))
    for kind,src in (("native","dense"),("neighbours","wider")):
        grid=out/kind/name
        camera=(parent/"shared" if moved else out)/src/name
        with np.load(grid) as u,np.load(camera) as d:
            if not len(u["base"]):continue
            require(str(d["source"])==sha and str(d["scene"])==stamp(small)
                    and np.array_equal(u["clock"],c.pts),"different native source origin")
            J=d["jac"]*(100*w["metres"])
            z={key:u[key] for key in ("kind","label","xyz")}
            B=lr.field_jacobian(z,J,scene,delta,f)
            store_matrix(record,"extra_"+src,sparse.csr_matrix(B))
    return stamp(small)


def relinearize(base,cfg,item,step,fit,path,*,identity=None,head=None,augment=None):
    """Native robust blocks at the new station and camera, still in the original chart."""
    pg,k,m,primary,w,f,c,sha=item
    p,sc,audit=restore(base,cfg,item)
    b=p.b
    z=arrays(fit)
    if head is not None:
        require(str(head["source"])==sha and np.array_equal(head["tb"],w["tb"]),"changed normal origin")
        anchor_installation(p,head,c,primary)
    nv=len(p.controls)
    extra=nv+len(p.delta)-len(step)
    require(extra==0 or (extra>0 and augment is not None),"unbound extra columns")
    if extra:step=np.r_[step,np.zeros(extra)]
    delta=p.delta+step[nv:]
    x=p.controls+step[:nv]
    rig=ba.mount(b.c.rig,b.units*delta[:pj.NC])
    require(str(z["origin"])==sha and np.array_equal(z["pts"],c.pts) and
            np.array_equal(z["pid"],b.a["path"]) and np.array_equal(z["frame"],b.a["frame"])
            and np.allclose(z["delta"],delta[:len(z["delta"])],rtol=0,atol=1.e-10) and len(z["delta"])+extra==len(delta)
            and np.allclose(z["x"],x,rtol=0,atol=1.e-12)
            and np.array_equal(z["rig"],rig) and np.array_equal(z["ctrl"],b.camera(x,rig).ctrl),
            "wrong expansion point")
    if primary:
        sc=p.set_scene(delta)
    else:
        b.f=p.scene.shifted(b,delta[pj.NC:])
        sc=replace(p.scene,values=p.scene.values+p.scene.directions@delta[pj.NC:])
        b.layout=sc.values[6:161]
    require(np.allclose(z["scene_values"],sc.values,rtol=0,atol=1.e-12),"wrong common geometry")
    b.normal=z["normal"].copy()
    b.station=z["station"].copy()
    if identity is not None:apply_identity(b,c,identity)
    (H,g),cost=b.linearize(x,rig,delta[:pj.NC],scene=sc,reduce=False)
    if primary:
        p.delta=delta
        p.controls=x
        cam=b.camera(x,rig)
        list(fa.supplemental(p,cam,audit,derivative=False))
        auxiliary=[h for h in ("blue_after","mark_end") if h in audit]
        derivatives=list(fa.supplemental(p,cam,audit,derivative=True))
        for (R,weight),h in zip(derivatives,auxiliary,strict=True):
            e=audit[h]
            B=np.zeros((len(weight),sc.directions.shape[1]))
            if h=="mark_end" and sc.plane_basis is not None:
                xyz=audit["mark_xyz"]
                proj=cam.project(f.core,b.a["frame"][audit["mark_ids"]],xyz,jac=True)
                require(not proj["status"].any(),"lost supplemental mark")
                J=-np.einsum("ni,ni->n",audit["mark_n"],proj["jacobian_xyz"][:,:,2])
                B[:,-2:]=J[:,None]*np.c_[np.ones(len(J)),xyz[:,1]]*sc.plane_basis
            A=sparse.hstack((R,sparse.csr_matrix(B)),format="csr")
            H+=A.T.multiply(weight)@A
            g+=A.T@(weight*e)
            cost+=.5*float(weight@(e*e))
    g-=H@step
    require(np.isfinite(H.data).all() and np.isfinite(g).all() and np.isfinite(cost),"invalid refit normal")
    record={}
    store_matrix(record,"H",H)
    signature=stamp(p.scene)
    if extra:
        ctx,out,profile,shared=augment
        signature=marking_columns(record,ctx,cfg,item,out,extra,profile,shared)
        require(record["expanded"]==stamp(p.scene),"marking chart mismatch")
        if sc.plane_basis is not None:
            from ..review.ptz_line_replay import inverse_plane_columns
            name=pg+"/"+k+".npz"
            parent=fit.parents[2]/"diameters"
            if parent.exists():
                source=parent/name
                require(digest(source)==read(parent/"files.json")[name],"changed inverse input")
                a=arrays(source)
                require(str(a["origin"])==digest(fit) and str(a["native"])==digest(out/"native"/name),
                        "wrong inverse frame")
                record["extra_ray"]=inverse_plane_columns(a,out/"native"/name,b.f,b.camera(x,rig),sc.plane_basis,w["metres"])
                record["ray_origin"]=digest(source)
    save_arrays(path,**record,g=g,step=step,objective=cost,clock=c.pts,source=sha,
                scene=signature,total=len(b.a["row"]),origin=digest(fit))
    return digest(path)


def refresh(ctx,job,base,cfg,out,trial,workers,identities=None,*,ledger="identity"):
    """Repeat station search and robust weighting on every original admitted observation."""
    record=read(trial/"replay.json")
    require(digest(trial/"steps.npz")==record["steps"] and digest(trial/"proposal.json")==record["proposal"],
            "mismatched expansion point")
    steps=arrays(trial/"steps.npz")
    require(ledger in ("identity","material_conflicts"),"unknown evidence")
    folder=expanded_path(trial,ledger,identities,cfg)
    folder.mkdir(parents=True,exist_ok=True)
    key=folder/"normal.json"
    saved=read(key) if key.exists() else {}
    ref=dict(schema="rinkspace.line-refresh/1",normal=digest(out/"equations"/"normal.json"),
             fit=digest(trial/"replay.json"),identity=identities)
    if identities is not None and ledger!="identity":ref["ledger"]=ledger
    prop=read(trial/"proposal.json")
    profile=prop.get("profile")
    shared=prop["params"].get("share",False)
    require(record.get("timing") is None,"temporal repair must follow spatial refinement")
    heads=None
    if shared or profile:
        source=head_root(out,profile)/"heads"
        heads=read(source/"files.json")
        ref.update(profile=profile,share=shared,heads=digest(source/"files.json"))
        require(prop["proof"][source.relative_to(out).as_posix()+"/files.json"]==ref["heads"],"other origin")
    if cfg.get("paint"):
        require(not prop.get("paint"),"add neighbouring markings only once")
        if "plane" in cfg["paint"] and (trial/"diameters").exists():
            ref["diameters"]=digest(trial/"diameters/files.json")
        root=head_root(out,profile)/"shared" if shared or profile else out
        ref.update(paint=cfg["paint"],guard=digest(out/"guards/files.json"),
                   dense=digest(root/"dense/files.json"),wider=digest(root/"wider/files.json"))
    if (folder/"inputs.json").exists():require(read(folder/"inputs.json")==ref,"refit source changed")
    else:save_json(folder/"inputs.json",ref)
    pending={}
    def one(item,name,src,path):
        ident=None
        if identities is not None:
            ipath=out/ledger/name
            require(digest(ipath)==identities[name],"material ledger changed")
            ident=arrays(ipath)
        head=None
        if heads is not None:
            require(heads[name]==digest(source/name),"different transfer")
            head=arrays(source/name)
        return relinearize(base,cfg,item,steps[name],src,path,identity=ident,head=head,augment=(ctx,out,profile,shared))
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            src=trial/"fit"/name
            require(path.resolve().parent.parent==folder and digest(src)==record["files"][name],"invalid expansion shot")
            if name in saved:require(digest(path)==saved[name],"refit normals changed")
            else:
                path.parent.mkdir(exist_ok=True)
                pending[name]=pool.submit(one,item,name,src,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
            if len(saved)%10==0:print("refresh",len(saved),name,flush=True)
    require(set(saved)==set(steps),"incomplete refresh")
    return saved
def anchor_installation(p,head,original,primary):
    """Move the origin of both the rolling PTZ and its prior to the shared installation."""
    from .ptz_balance import motion_refresh

    b=p.b
    cam=replace(original,ctrl=head["ctrl"],rig=head["rig"])
    require(np.array_equal(original.pts,head["pts"]) and head["margin"]>0. and
            np.all(np.isfinite(cam.ctrl)),"unusable shared head")
    b.c=cam
    n=len(cam.ctrl)
    fx=np.exp(cam.ctrl[:,2])
    b.mag=np.c_[fx,fx,np.full(n,800.)]
    b.motion=sparse.diags(1./b.mag.ravel(),format="csr")
    p.controls=np.zeros(cam.ctrl.size)
    p.delta[:pj.NC]=0.
    b.offset=np.zeros_like(b.offset)
    b.prior_gradient=np.zeros_like(b.prior_gradient)
    if primary:motion_refresh(b,cam,p.controls)
    return cam


def installation_block(base,cfg,item,out,path,*,profile=None):
    """Independent experiment with a single absolute head per mount."""
    from ..review import ptz_line_replay as lr

    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    head=arrays(head_root(out,profile)/"heads"/name)
    p,sc,audit=restore(base,cfg,item)
    b=p.b
    cam=anchor_installation(p,head,c,primary)
    b.evaluate(p.controls,cam.rig,update=True)
    (H,g),cost=b.linearize(p.controls,cam.rig,p.delta[:pj.NC],scene=sc,reduce=False)
    nc=sc.directions.shape[1]
    data={}
    if primary:
        list(fa.supplemental(p,cam,audit,derivative=False))
        aux=[audit[h] for h in ("blue_after","mark_end") if h in audit]
        for (R,weight),e in zip(fa.supplemental(p,cam,audit,derivative=True),aux,strict=True):
            A=sparse.hstack((R,sparse.csr_matrix((len(weight),nc))),format="csr")
            H+=A.T.multiply(weight)@A
            g+=A.T@(weight*e)
            cost+=.5*float(weight@(e*e))
    else:
        F,fg=flow_block(w,cam,f,b.motion,base[3],origin=c)
        store_matrix(data,"F",F)
        data["fg"]=fg
    a=arrays(out/"guards"/name)
    require(str(head["source"])==str(a["source"])==sha and np.array_equal(a["clock"],cam.pts),"foreign shared head")
    code=a["path"]
    labels=np.array([f.paths[h]["label"] for h in f.keys])
    dynamic=np.array([f.paths[h]["kind"] in (0,1) and f.paths[h]["layer"]=="ice" for h in f.keys])
    z=dict(frame=a["frame"],uv=b.a["uv"][a["ids"]],n=a["normal"],label=labels[code],
           xyz=station_locations(f,code,a["station"]),kind=np.where(dynamic[code],0,lr.CORNER))
    if len(code):
        ge,G,_=lr.response(z,b,cam,p.scene,p.delta,w["metres"])
        require(np.allclose(ge,head["fitted"],atol=1.e-6,rtol=0),"lost shared rig evidence")
    else:
        ge,G=head["fitted"],matrix(a,"R")
    for key,A in (("H",H),("P",b.prior),("G",G)):store_matrix(data,key,A)
    require(np.isfinite(g).all() and np.isfinite(H.data).all(),"unusable shared normal")
    save_arrays(path,**data,g=g,ge=ge,total=len(b.a["frame"]),scene=stamp(p.scene),cost=cost,
                rig=cam.rig,source=sha,clock=c.pts,delta=p.delta,units=b.units,scale=b.mag)
    return digest(path)


def shared_blocks(ctx,job,base,cfg,out,workers,*,profile=None):
    root=head_root(out,profile)
    folder=root/"shared"
    folder.mkdir(exist_ok=True)
    key=folder/"normal.json"
    saved=read(key) if key.exists() else {}
    heads=read(root/"heads"/"files.json")
    guards=read(out/"guards"/"files.json")
    info=dict(schema="rinkspace.shared-installation/1",heads=digest(root/"heads"/"files.json"),
              guards=digest(out/"guards"/"files.json"),normal=digest(out/"equations"/"normal.json"))
    if (folder/"inputs.json").exists():require(read(folder/"inputs.json")==info,"shared normal inputs changed")
    else:save_json(folder/"inputs.json",info)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder and digest(root/"heads"/name)==heads[name]
                    and digest(out/"guards"/name)==guards[name],"invalid shared block")
            if name in saved:require(digest(path)==saved[name],"changed shared normal")
            else:
                path.parent.mkdir(exist_ok=True)
                pending[name]=pool.submit(installation_block,base,cfg,item,out,path,profile=profile)
        for name,task in pending.items():
            saved[name]=task.result()
            save_json(key,saved)
            if len(saved)%10==0:print("shared head",len(saved),name,flush=True)
    require(set(saved)==set(heads)==set(guards),"missing joint camera")
    return saved


def recipe_parameters(recipe):
    """One spatial chart per experiment. Time refinement is deliberately last."""
    import re
    require(recipe["schema"]=="rinkspace.line-recipe/1" and
            re.fullmatch(r"[a-z][a-z0-9_-]{0,47}",recipe["name"]) and
            recipe["origin"] in ("registered","metered","common","unified"),
            "invalid line recipe")
    stages=recipe["rounds"]
    timing=(recipe.get("timing") or {}).get("continuous") or {}
    require(not recipe.get("letter_windows") or recipe.get("lettering"),"missing print groups")
    require(not recipe.get("letter_motion") or (recipe.get("letter_windows") and
            (recipe.get("continuous") or timing)),"word smear requires independent windows and motion")
    require(not recipe.get("letter_pairs") or recipe.get("letter_motion"),"pair checks need complete word readings")
    if "letter_lag_ms" in recipe:
        require(recipe.get("letter_pairs") and type(recipe["letter_lag_ms"]) is int
                and 0<recipe["letter_lag_ms"]<=250,"invalid lag for local motion")
    require(not any(r["options"].get("word_mass") for r in stages) or recipe.get("letter_motion"),
            "spatial word anchors require motion-checked contours")
    if timing.get("words"):
        require(recipe.get("letter_pairs") and timing.get("landmarks")
                and "ink_motion" in timing["landmarks"]["weights"] and timing["words"] in ("pairs","absolute"),
                "physical movement needs local pair measurements")
    if timing.get("landmarks") is not None:
        require(recipe.get("colour") and recipe.get("panels") and stages and stages[-1].get("identity"),
                "temporal landmarks need independent material evidence")
    require(not any(r["options"].get("adaptive") for r in stages) or recipe.get("colour"),
            "adaptive print readings need colour profiles")
    require(not recipe.get("columns") or recipe.get("colour"),"column checks require colour profiles")
    require(not any(r["options"].get("rail_mass") for r in stages) or recipe.get("rails"),
            "paired rail weights require measured rails")
    require(not any(r.get("paint") for r in stages[:-1]) and (not stages or not stages[0].get("paint")),
            "additional markings require a prior physical replay")
    require(stages and not stages[0].get("identity") and not stages[0]["options"].get("pool")
            and all(type(r["neighbours"]) is bool and type(r.get("identity",False)) is bool
                    and len(r["options"]["mass"]) in (10,11) for r in stages),
            "radial and identity controls require a physical first round")
    for a,b in zip(stages,stages[1:]):
        require(not a.get("identity") or b.get("identity"),"cannot undo the material ledger")
    shared=recipe["origin"] in ("common","unified")
    profile=recipe["origin"] if recipe["origin"] in ("metered","unified") else None
    return stages,shared,profile


def refinement(args,ctx,job,base,cfg,out,index):
    from ..review import ptz_line_controls as lc,ptz_line_native as nt,ptz_line_replay as lr,ptz_line_report as rt
    from ..review import ptz_panel_rows as pr
    from . import ptz_line_solve as ls

    recipe=read(args.line_recipe)
    stages,shared,profile=recipe_parameters(recipe)
    workers=args.workers
    data=AssetStore(Path.cwd()).data.resolve()
    def source(path):
        folder=(data/path).resolve()
        require(folder.is_relative_to(data) and not out.is_relative_to(folder)
                and not folder.is_relative_to(out),"invalid line evidence root")
        return folder
    prior=source(args.line_identity) if args.line_identity else None
    oblique=source(args.oblique_from)
    dest=out/"candidates"/recipe["name"]
    require(dest.resolve().parent.parent==out,"unsafe candidate destination")
    meta=dict(schema="rinkspace.line-candidate/1",recipe=digest(args.line_recipe),
              initial=digest(out/"equations"/"inputs.json"),normal=digest(out/"equations"/"normal.json"),
              prior=digest(prior/"manifest.json") if prior else None,
              oblique=digest(oblique/"resolved"/"ridges.json"))
    key=dest/"inputs.json"
    if key.exists():require(read(key)==meta,"line candidate inputs changed")
    else:
        require(args.stage in ("fit","all"),"fit the requested candidate first")
        dest.mkdir(parents=True,exist_ok=True)
        save_json(key,meta)
    guards(ctx,job,base,cfg,out,workers)
    lr.derivatives(ctx,cfg,job,out,workers)
    masks=lc.native_masks(ctx,job,out,index)
    for extend in (False,True):
        nt.collect(ctx,job,base,cfg,out,masks,workers,extend=extend)
        lr.derivatives(ctx,cfg,job,out,workers,native=True,extend=extend)
    nt.check_motion(ctx,job,out,masks,workers)
    if recipe.get("continuous") or (recipe.get("timing") or {}).get("continuous") is not None:
        nt.check_motion(ctx,job,out,masks,workers,full=True)
    nt.background(out)
    nt.flanks(out,workers)
    nt.verticals(ctx,job,out)
    nt.tall(ctx,job,out,masks,workers)
    if recipe.get("colour"):
        chroma=nt.tall(ctx,job,out,masks,workers,colour=True)
        nt.chromatic(out,chroma,workers)
        nt.chromatic(out,chroma,workers,phase=True)
        if recipe.get("columns"):nt.chromatic(out,chroma,workers,columns=True)
    rt.compare_verticals(ctx,job,base,cfg,out,workers)
    identities=nt.identity(ctx,job,base,cfg,out,prior,oblique,workers)
    if recipe.get("panels",False):
        pr.collect(ctx,job,base,cfg,out,masks,workers)
        identities=pr.evaluate(ctx,job,out,prior,workers)
    if recipe.get("rails"):
        from ..review import ptz_rail_profiles as rail
        rail.collect(ctx,job,cfg,out,masks,workers)
        rail.resolve(out,workers)
        rail.height_map(ctx,job,out,workers)
    if recipe.get("lettering"):
        from ..review import ptz_print_audit as lettering
        lettering.collect(ctx,job,cfg,out,masks,workers,recipe["lettering"])
        if recipe.get("letter_windows"):
            lettering.detail(ctx,job,cfg,out,masks,workers,recipe["lettering"])
            if recipe.get("letter_motion"):
                lettering.detail(ctx,job,cfg,out,masks,workers,recipe["lettering"],exposure=True)
        if recipe.get("letter_pairs"):
            lettering.local_tracks(ctx,job,cfg,out,masks,workers)
            if recipe.get("letter_lag_ms"):
                lettering.local_tracks(ctx,job,cfg,out,masks,workers,ms=recipe["letter_lag_ms"])
        if recipe.get("print_reference"):
            lettering.collect(ctx,job,cfg,out,masks,workers,recipe["lettering"],reference=recipe["print_reference"])
            if recipe.get("letter_windows"):
                lettering.detail(ctx,job,cfg,out,masks,workers,recipe["lettering"],reference=recipe["print_reference"])
                if recipe.get("letter_motion"):
                    lettering.detail(ctx,job,cfg,out,masks,workers,recipe["lettering"],
                                     reference=recipe["print_reference"],exposure=True)
    if shared or profile:
        installations(ctx,job,out,workers,profile=profile)
        shared_blocks(ctx,job,base,cfg,out,workers,profile=profile)
        for extend in (False,True):
            lr.shared_derivatives(ctx,job,cfg,out,workers,profile=profile,extend=extend)
    if any(len(r["options"]["mass"])==11 for r in stages):
        lr.stroke_derivatives(ctx,job,cfg,out,workers,shared=shared,profile=profile)
    if any(r["options"].get("adaptive") for r in stages):
        lr.stroke_derivatives(ctx,job,cfg,out,workers,shared=shared,profile=profile,adaptive=True)
    if any(r["options"].get("panel_mass") for r in stages):
        require(recipe.get("panels"),"lower edge responses require a panel scan")
        lr.stroke_derivatives(ctx,job,cfg,out,workers,shared=shared,profile=profile,panels=True)
    for bands in sorted({s["options"].get("rail_bands",False) for s in stages if s["options"].get("rail_mass")}):
        lr.stroke_derivatives(ctx,job,cfg,out,workers,shared=shared,profile=profile,rails=True,bands=bands)
    if any(r["options"].get("word_mass") for r in stages):
        lr.stroke_derivatives(ctx,job,cfg,out,workers,shared=shared,profile=profile,words=True)
    if any(r["options"].get("tracking") for r in stages):
        relative_tracks(ctx,job,cfg,out,workers,shared=shared,profile=profile)
    previous=None
    for i,r in enumerate(stages,1):
        trial=dest/("round_%02d"%i)
        expansion=None
        if previous is not None:
            weights=identities if r.get("identity") else None
            ledger="material_conflicts" if recipe.get("panels",False) else "identity"
            if r["options"].get("pool"):lr.diameters(ctx,job,cfg,out,previous,workers)
            if (r["options"].get("pool") or {}).get("bearings"):
                lr.diameters(ctx,job,cfg,out,previous,workers,bearings=True)
            if r.get("paint"):
                require(i==len(stages) and r["neighbours"],"adjacent paint is a final spatial refinement")
                cfg=dict(cfg,paint=r["paint"])
            refresh(ctx,job,base,cfg,out,previous,workers,weights,ledger=ledger)
            expansion=expanded_path(previous,ledger,weights,cfg)
        if args.stage in ("compare","replay"):
            require((trial/"proposal.json").is_file(),"missing earlier fit")
        ls.fit(out,cfg,trial,r["options"],workers,expansion=expansion,shared=shared,
               profile=profile,extend=r["neighbours"],variant=r.get("variant","joint"),
               rig=r.get("rig"),free=r.get("free",True))
        if i==len(stages) and args.stage=="fit":return
        if args.stage=="compare":require((trial/"replay.json").is_file(),"missing replay")
        lr.replay(ctx,job,base,cfg,out,trial,workers,timing=recipe.get("timing") if i==len(stages) else None)
        previous=trial
    if args.stage=="replay":return
    rt.dense(ctx,job,cfg,out,trial,workers)
    rt.compare_verticals(ctx,job,base,cfg,out,workers,trial)
    return rt.report(ctx,job,base,cfg,out,trial,dest,index,recipe,workers)


def relative_tracks(ctx,job,cfg,out,workers,*,shared=False,profile=None):
    """Extra relative-only constraints at measured row times of the primary shots.

    Include the residual at the transferred origin. A prior on increments
    alone can preserve small jumps from an already misaligned starting PTZ.
    """
    from ..review import ptz_line_replay as lr
    parent=head_root(out,profile)
    rebase=bool(shared or profile)
    folder=(parent/"shared" if rebase else parent)/"relative"
    folder.mkdir(exist_ok=True)
    if rebase:heads=read(parent/"heads"/"files.json")
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    wanted=set()
    pending={}
    def one(item,path):
        pg,k,_,_,w,f,c,sha=item
        name=pg+"/"+k+".npz"
        if rebase:
            head=arrays(parent/"heads"/name)
            b,sc,delta=lr.installation_chart(ctx,cfg,item,head)
            c=b.c
        else:b,sc,delta=lr.chart(ctx,cfg,item)
        motion=sparse.diags(1./b.mag.ravel(),format="csr")
        R,d,count=ba.motion_prior(w,k,f,c,motion,intermittent=True)
        v=dict(fg=R.T@d,clock=c.pts,source=sha,delta=delta,rig=c.rig,scale=b.mag,links=count,
               tracks=digest(w["out"]/(k+"_track.npz")),matches=digest(w["out"]/(k+"_matches.npz")))
        store_matrix(v,"F",R.T@R)
        save_arrays(path,**v)
        return digest(path)
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k,_,primary,w,f,c,sha=item
            if not primary:continue
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder,"relative motion path")
            if rebase:require(digest(parent/"heads"/name)==heads[name],"other tracking chart")
            path.parent.mkdir(exist_ok=True)
            wanted.add(name)
            if name in saved:
                require(digest(path)==saved[name],"relative motion changed")
                with np.load(path) as z:
                    require(str(z["tracks"])==digest(w["out"]/(k+"_track.npz")) and
                            str(z["matches"])==digest(w["out"]/(k+"_matches.npz")) and
                            str(z["source"])==sha and np.array_equal(z["clock"],c.pts),"relative tracks changed")
            else:pending[name]=pool.submit(one,item,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
    require(set(saved)==wanted,"partial relative motion")
    return saved
