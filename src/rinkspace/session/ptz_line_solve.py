"""Block elimination for one scene and installation increments across complete programmes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

from . import ptz_joint as pj,ptz_parallax as pa,ptz_line_fit as lf
from .ptz_experiment import eliminate,save_arrays
from ..review import ptz_line_replay as lr
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import read,require,digest
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def angles(z,group):
    """Angular changes in pixels per 1000 px. A remote line has exactly zero intercept weight."""
    take=np.flatnonzero(z["angle"])
    if not len(take):
        return sparse.csr_matrix((0,len(group))),np.empty(0,int)
    _,ix,count=np.unique(group[take],return_inverse=True,return_counts=True)
    uv=z["uv"][take]-z["base"][take,None]*z["n"][take]
    n=z["n"][take]
    centre=np.column_stack([np.bincount(ix,values)/count for values in uv.T])
    delta=uv-centre[ix]
    x=delta[:,0]*n[:,1]-delta[:,1]*n[:,0]
    weight=np.ones(len(take))
    y=z["base"][take]
    for _ in range(6):
        denom=np.bincount(ix,weight)
        mean=np.bincount(ix,weight*x)/denom
        bias=np.bincount(ix,weight*y)/denom
        dx=x-mean[ix]
        slope=weight*dx/np.maximum(1.,np.bincount(ix,weight*dx*dx)[ix])
        pred=np.bincount(ix,slope*y)
        weight=1./np.hypot(1.,(y-bias[ix]-dx*pred[ix])/.8)
    M=sparse.csr_matrix((1000.*slope,(ix,take)),shape=(len(count),len(group)))
    require(np.max(abs(M@np.ones(len(group))))<1.e-8,"nonzero direction bias")
    return M,take[np.unique(ix,return_index=True)[1]]


def opposite(z,group,keep):
    """One diameter requires two accepted sectors from one exposure of one ring.

    The two normals have opposite signs for a rigid image translation. Use
    the local cm-to-pixel response at each end before averaging, then express
    the resulting radius error in pixels at the harmonic mean sensitivity.
    """
    from ..review.ptz_circle_views import ANGLES
    n=len(group)
    use=np.flatnonzero(keep & (z["kind"]==lr.ARC) & ~np.char.endswith(z["label"],":centreline"))
    if not len(use):
        return sparse.csr_matrix((0,n)),np.empty(0)
    s=z["id"][use]
    require(ANGLES%2==0 and ((s>=0)&(s<ANGLES)).all(),"invalid angular sector")
    code=group[use]*ANGLES+s
    require(len(np.unique(code))==len(code),"duplicated sector")
    half=ANGLES//2
    order=np.argsort(code)
    lo=np.flatnonzero(s<half)
    hi=order[np.searchsorted(code[order],code[lo]+half).clip(0,len(code)-1)]
    valid=code[hi]==code[lo]+half
    i,j=use[lo[valid]],use[hi[valid]]
    gain=np.linalg.norm(z["jac"][:,:2],axis=1)
    require((gain[i]>0).all() and (gain[j]>0).all(),"zero radial sensitivity")
    weights=np.c_[gain[j],gain[i]]/(gain[i]+gain[j])[:,None]
    matrix=sparse.csr_matrix((weights.ravel(),np.c_[i,j].ravel(),2*np.arange(len(i)+1)),shape=(len(i),n))
    _,ix,counts=np.unique(group[i],return_inverse=True,return_counts=True)
    return matrix,1./np.maximum(3,counts[ix])


def coincident(frame,code,labels,accepted,minimum=3):
    """A centreline and two distinct outer contours resolved in the same exposure."""
    n=int(frame.max(initial=0))+1
    outer=np.char.endswith(labels,":outer")
    stripe=np.char.endswith(labels,":centreline")
    use=accepted&(outer|stripe)[code]
    group=code[use].astype(np.int64)*n+frame[use]
    ids,count=np.unique(group,return_counts=True)
    clear=ids[count>=minimum]
    frame_id,material=clear%n,clear//n
    line=np.bincount(frame_id[stripe[material]],minlength=n)
    circles=np.bincount(frame_id[outer[material]],minlength=n)
    visible=(line>0)&(circles>=2)
    match=np.zeros(len(frame),bool)
    match[use]=visible[frame[use]]&np.isin(group,clear)
    return match


def probes(z,R,cfg,native):
    kind=z["kind"]
    label,code=np.unique(z["label"],return_inverse=True)
    group=(z["frame"].astype(np.int64)*6+kind)*len(label)+code
    _,ix,count=np.unique(group,return_inverse=True,return_counts=True)
    blocked=z.get("blocked")
    if blocked is not None:count=np.bincount(ix,weights=(~blocked).astype(float))
    mass=1./np.maximum(8,count[ix])
    focus=np.isin(z["label"],cfg["focus"])
    tag=np.select([kind==lr.BOARD,kind==lr.CORNER,kind==lr.HISTORY,kind==lr.ARC,kind==lr.REMOTE,focus],
                  [8,5,4,3,2,0],1)
    history=tag==4
    mass[history]*=z["confirmed"][history]
    mass[np.isin(kind,[lr.ARC,lr.HISTORY]) & ~(z["branch"]>1.25)]=0
    mass[tag==2]=0
    mass[tag==5]=1.
    if blocked is not None:
        mass[blocked]=0.
        z=dict(z,angle=z["angle"] & ~blocked)
    t=z.get("observed",z["base"]).copy()
    t[history & z["confirmed"]]+=z["shift"][history & z["confirmed"]]
    G,sample=angles(z,z["frame"].astype(np.int64)*len(label)+code)
    keep=mass>0
    O,dw=opposite(z,group,keep) if native else (sparse.csr_matrix((0,len(t))),np.empty(0))
    extra=len(sample)+len(dw)
    stripes=np.char.endswith(label,":centreline")[code] & np.isin(kind,[lr.ARC,lr.HISTORY])
    radius=np.linalg.norm(z["jac"][:,:2],axis=1)
    gain=np.where(np.isin(kind,[lr.ARC,lr.HISTORY]),radius,0.)
    inner=np.char.endswith(label,":inner")[code] & np.isin(kind,[lr.ARC,lr.HISTORY])
    middle=np.char.endswith(label,":middle")[code] & np.isin(kind,[lr.ARC,lr.HISTORY])
    origin=t+z["base"]-z.get("observed",z["base"])
    opp_gain=O@radius
    simultaneous=coincident(z["frame"],code,label,(tag==3)&keep)
    return dict(R=sparse.vstack([R[keep],G@R,O@R],format="csr"),e=np.r_[t[keep],G@t,O@t],
                simultaneous=np.r_[simultaneous[keep],np.zeros(extra,bool)],
                reference=np.r_[origin[keep],G@origin,O@origin],
                tag=np.r_[tag[keep],np.where(focus[sample],6,7),np.full(len(dw),9,int)],
                mass=np.r_[mass[keep],np.ones(len(sample)),dw],
                confirmed=np.r_[(history & (abs(origin)>=6.))[keep],np.zeros(extra,bool)],
                stripe=np.r_[stripes[keep],np.zeros(extra,bool)],
                inner=np.r_[inner[keep],np.zeros(extra,bool)],
                middle=np.r_[middle[keep],np.zeros(len(sample),bool),O@middle.astype(float)>.5],
                opposite=np.r_[np.zeros(keep.sum()+len(sample)),opp_gain],
                gain=np.r_[gain[keep],np.zeros(extra)])



def stroke_probes(z):
    """Five scans share a single edge's information budget."""
    e=z["observed"]
    n=len(e)
    require(n>0 and n%5==0 and np.all(z["mass"]>0) and np.all(z["mass"].reshape(-1,5).sum(1)<=1.+1.e-9),
            "bad vertical budget")
    flags={k:np.zeros(n,bool) for k in ("confirmed","stripe","inner","middle","adjacent","simultaneous")}
    return dict(R=lf.matrix(z,"R"),e=e,reference=z["reference"],tag=np.full(n,10,int),mass=z["mass"],
                opposite=np.zeros(n),gain=np.zeros(n),**flags)


def pad_columns(matrix,extra):
    if not extra:return matrix
    return sparse.hstack((matrix,sparse.csr_matrix((matrix.shape[0],extra))),format="csr")


def load(name,d,out,cfg,*,native=False,expansion=None,shared=False,extend=False,profile=None,uprights=False,adaptive=False):
    rebase=bool(shared or profile)
    parent=lf.head_root(out,profile)
    require(not rebase or native,"rebased camera requires raw controls")
    require(not extend or native,"neighbouring paint requires native profiles")
    raw=arrays(out/"equations"/name)
    a=arrays(out/"guards"/name)
    require(str(a["source"])==str(raw["source"])==d["camera"] and str(a["scene"])==str(raw["scene"])
            and np.array_equal(a["clock"],raw["clock"]) and np.array_equal(a["delta"],raw["delta"]),
            "regional evidence changed")
    nv,nc=int(raw["nv"]),int(raw["nc"])
    if rebase:
        head=arrays(parent/"shared"/name)
        require(str(head["scene"])==str(raw["scene"]) and int(head["total"])==int(raw["total"])
                and np.array_equal(head["delta"][pj.NC:],raw["delta"][pj.NC:]) and
                np.array_equal(head["clock"],raw["clock"]) and str(head["source"])==d["camera"],
                "different absolute head")
    else:head=raw
    origin=arrays(expansion/name) if expansion else head
    require(str(origin["source"])==d["camera"] and np.array_equal(origin["clock"],raw["clock"])
            and int(origin["total"])==int(raw["total"]) and str(origin["scene"])==str(raw["scene"]),
            "different refit origin")
    extra=int(origin.get("extra",0))
    require(extra==sum(len(limits) for _,_,limits in lf.paint_layout(cfg.get("paint",{}))),
            "different neighbouring geometry")
    q=dict(name=name,pg=d["programme"],mount=d["mount"],primary=d["primary"],nv=nv,nc=nc+extra,extra=extra,
           n=int(raw["total"]),H=lf.matrix(origin,"H"),g=origin["g"],P=lf.matrix(head,"P"),
           A=lf.matrix(raw,"A"),local=np.empty(0) if rebase else raw["local"],delta=np.r_[head["delta"],np.zeros(extra)],source_delta=head["delta"],
           scene=str(head["scene"]),rig=head["rig"])
    q.update(G=lf.matrix(head,"G") if rebase else lf.matrix(a,"R"),ge=head["ge"] if rebase else a["e"],
             go=a["e"],gm=a["med"])
    if extra:q["G"]=sparse.hstack([q["G"],lf.matrix(origin,"extra_G")],format="csr")
    if "plane" in cfg.get("paint",{}):
        q["ray_plane"]=origin.get("extra_ray")
        q["ray_origin"]=str(origin.get("ray_origin",""))
    if not q["primary"]:
        flow=head if rebase else a
        q.update(F=lf.matrix(flow,"F"),fg=flow["fg"])
    probes_folder="dense" if native else "responses"
    def probes_at(source):
        if not rebase:return arrays(out/source/name)
        z=arrays(out/("neighbours" if source=="wider" else "native")/name)
        z.update(arrays(parent/"shared"/source/name))
        z["units"]=head["units"]
        return z
    z=probes_at(probes_folder)
    def check(z):
        require(str(z["source"])==str(head["source"]) and np.array_equal(head["clock"],z["clock"])
                and str(head["scene"])==str(z["scene"]) and np.array_equal(head["delta"],z["delta"])
                and np.array_equal(head["units"],z["units"]),"different measurement and camera")
    check(z)
    parts=[]
    for additional in ([False,True] if extend else [False]):
        if additional:
            z=probes_at("wider")
            check(z)
        if not len(z["base"]):continue
        A=lf.matrix(z,"R")
        if extra:A=sparse.hstack((A,lf.matrix(origin,"extra_"+("wider" if additional else probes_folder))),format="csr")
        if cfg.get("screen") is not None:
            _,z["blocked"]=lr.overlay_pixels(z,cfg["screen"])
            if not additional:q["screen"]=z["blocked"]
            q["excluded"]=q.get("excluded",0)+int(z["blocked"].sum())
        v=probes(z,A,cfg,native)
        v["adjacent"]=np.full(len(v["e"]),additional,bool)
        parts.append(v)
    if uprights:
        folder=parent/"shared" if rebase else out
        z=arrays(folder/("blur_response" if adaptive else "upright_response")/name)
        check(z)
        if len(z["observed"]):
            stroke=stroke_probes(z)
            stroke["R"]=pad_columns(stroke["R"],extra)
            parts.append(stroke)
    if not parts:
        return dict(**q,R=sparse.csr_matrix((0,nv+pj.NC+nc+extra)),e=np.empty(0),tag=np.empty(0,int),
                    mass=np.empty(0),confirmed=np.empty(0,bool))
    if len(parts)==1:return dict(**q,**parts[0])
    return dict(**q,**{h:(sparse.vstack if h=="R" else np.concatenate)([v[h] for v in parts]) for h in parts[0]})


def blocks(out,index,cfg,*,native=False,expansion=None,shared=False,extend=False,profile=None,uprights=False,tracking=False,adaptive=False):
    deriv="dense" if native else "responses"
    sources=[(out/"equations","normal.json"),(out/"guards","files.json"),(out/deriv,"files.json")]
    if expansion:sources.append((expansion,"normal.json"))
    parent=lf.head_root(out,profile)
    if shared or profile:
        sources.extend([(parent/"shared","normal.json"),(parent/"shared"/deriv,"files.json")])
    if extend:sources.append(((parent/"shared" if shared or profile else out)/"wider","files.json"))
    if uprights:sources.append(((parent/"shared" if shared or profile else out)/("blur_response" if adaptive else "upright_response"),"files.json"))
    records=[(path,read(path/file)) for path,file in sources]
    names={k for k,v in index.items() if not v["archive"]}
    require(all(set(r)==names for p,r in records),"incomplete programme list")
    b={}
    for name in records[0][1]:
        for folder,key in records:
            require(digest(folder/name)==key[name],"block hash mismatch")
        b[name]=load(name,index[name],out,cfg,native=native,expansion=expansion,shared=shared,extend=extend,profile=profile,
                     uprights=uprights,adaptive=adaptive)
    require(len({q["scene"] for q in b.values()})==1,"different scene definitions")
    if tracking:
        path=(parent/"shared" if shared or profile else out)/"relative"
        links=read(path/"files.json")
        require(set(links)=={n for n,q in b.items() if q["primary"]},"partial motion chart")
        for n,h in links.items():
            q=b[n]
            require(digest(path/n)==h,"changed tracking normal")
            z=arrays(path/n)
            require(str(z["source"])==index[n]["camera"] and np.array_equal(q["source_delta"],z["delta"]) and
                    len(z["clock"])==index[n]["exposures"] and len(z["fg"])==q["nv"],"different motion chart")
            q.update(F=lf.matrix(z,"F"),fg=z["fg"])
    if shared:
        rigs={}
        for q in b.values():
            require(np.array_equal(rigs.setdefault(q["mount"],q["rig"]),q["rig"]),"split physical head")
    return b

def options():
    return dict(mass=[16.,5.,0.,15.,10.,6.,10.,4.,42.,30.],tail=2.,control=12.,motion=1.,regional=100.,
                camera_gain=1.,heritage=.45,protect=0.,margin=.45,
                field=650.,mount=14000.,cap=.65,iterations=4,flow=0.,guard=0.,slack=1.4,limit=2.55,
                guard_weight=0.,stripe=1.,stripe_tail=1.,inner=1.,sight=0.)



def connect_views(blocks,folder,settings):
    """Restrict cross-view terms to native, repeatable *physical* directions.

    Every direct/legacy measurement stays in the ordinary objective, even
    when it has no independently supported direction on another head.
    """
    from ..review.ptz_circle_views import ANGLES

    files=read(folder/"files.json")
    require(set(blocks)==set(files),"incomplete diameter evidence")
    mounts=sorted({q["mount"] for q in blocks.values()})
    programmes=sorted({q["pg"] for q in blocks.values()})
    tally=[]
    for name,q in blocks.items():
        path=folder/name
        require(digest(path)==files[name],"diameter evidence changed")
        z=arrays(path)
        if not len(z["observed"]):continue
        key=z["sector"]+ANGLES*z["label"]
        if settings.get("within",True):
            key+=programmes.index(q["pg"])*len(z["tags"])*ANGLES
        group=key*len(mounts)+mounts.index(q["mount"])
        angle=abs(z["angle"]).max(1)
        quality=np.minimum(z["gain"],settings.get("max_gain",.42))**2
        quality/=1.+(angle/settings["angle"])**2
        extra=q.get("extra",0)
        if settings.get("bearings") and "ray_plane" in q:
            require(extra>=2 and z["height"].shape==(len(group),2)
                    and z["indices"].shape==z["coefficients"].shape==(len(group),4)
                    and np.allclose(z["coefficients"].sum(1),np.where(z["left"]==z["right"],1.,2.),
                                    atol=1.e-12,rtol=0.),
                    "missing bearing derivatives")
            R=sparse.hstack([pad_columns(lf.matrix(z,"R"),extra-2),sparse.csr_matrix(z["height"])],format="csr")
        elif "ray_plane" in q:
            require(extra>=2 and q["ray_origin"]==files[name] and q["ray_plane"].shape==(len(group),2),
                    "missing height derivative for opposite rays")
            R=sparse.hstack([pad_columns(lf.matrix(z,"R"),extra-2),sparse.csr_matrix(q["ray_plane"])],format="csr")
        else:R=pad_columns(lf.matrix(z,"R"),extra)
        eligible=np.ones(len(group),bool)
        if "screen" in q:
            addresses=z["indices"] if "indices" in z else np.c_[z["left"],z["right"]]
            require((addresses>=0).all() and (addresses<len(q["screen"])).all(),"unknown radial footprint")
            eligible &= ~q["screen"][addresses].any(1)
        q["ray"]=dict(group=group,key=key,quality=quality,e=z["e"],R=R,initial=z["observed"],
                      stripe=z["left"]==z["right"],eligible=eligible)
        tally.append(group[eligible])
    require(tally and len(mounts)>1,"no common circle views")
    counts=np.bincount(np.concatenate(tally),minlength=1+max(q["ray"]["group"].max() for q in blocks.values() if "ray" in q))
    active=counts>=settings.get("min_count",2)
    covered=np.bincount(np.flatnonzero(active)//len(mounts),minlength=len(counts)//len(mounts)+1)>=2
    for q in blocks.values():
        if "ray" not in q:continue
        a=q["ray"]
        group=a["group"]
        ok=a["eligible"]&active[group]&covered[a["key"]]
        mult=np.where(a["stripe"],settings["single"],settings["diameter"])
        # Head, programme and angle have bounded influence regardless of cut length.
        a["weight"]=np.where(ok,mult*a["quality"]/np.maximum(counts[group],settings["floor"]),0.)
        a["size"]=len(covered)
    return int(covered.sum())


def consensus(blocks,steps,settings):
    """An IRLS upper bound on robust scatter about a shared radial residual.

    Minimizing out the per-direction intercept removes the common radius
    component. An equal shift of all radial errors in one direction has
    exactly zero influence on the cross-view cost. Each surrogate is tight
    at its current intercept, hence it remains separable by shot.
    """
    rows=[]
    for name,q in blocks.items():
        if "ray" not in q:continue
        a=q["ray"]
        y=a["e"]+a["R"]@steps[name] if steps else a["initial"]
        rows.append((q,a,y))
    require(rows,"missing directional terms")
    n=rows[0][1]["size"]
    key=np.concatenate([a["key"] for q,a,y in rows])
    target=np.concatenate([y for q,a,y in rows])
    weights=np.concatenate([a["weight"] for q,a,y in rows])
    width=settings["robust_cm"]
    w=weights
    for _ in range(30):
        mag=np.bincount(key,w,minlength=n)
        loc=np.bincount(key,w*target,minlength=n)/np.maximum(mag,1.e-12)
        new=weights/np.hypot(1.,(target-loc[key])/width)
        if np.max(abs(w-new))<1.e-6:break
        w=new
    # Penalize scatter only. Do not move the common field by a consensus
    # intercept. It is a nuisance parameter, never part of the delivered model.
    for q,a,y in rows:
        x=loc[a["key"]]
        w=a["weight"]/np.hypot(1.,(y-x)/width)
        R=a["R"]
        q["crossH"]=R.T.multiply(w)@R
        q["crossg"]=R.T@(w*(a["e"]-x))


def quadratic(q,opt):
    nv,ng=q["nv"],pj.NC+q["nc"]
    primary=q["primary"]
    scale=1. if primary else opt["heritage"]
    weight=opt["control"]*sparse.eye(nv)+opt["motion"]*q["P"]
    H=scale*(q["H"]+sparse.block_diag((weight,sparse.csr_matrix((ng,ng))),format="csr"))
    g=scale*q["g"]
    g[:-q["nc"]]*=opt["camera_gain"]
    flow=opt.get("tracking",0.) if primary else opt["flow"]
    if flow:
        H+=sparse.block_diag((flow*q["F"],sparse.csr_matrix((ng,ng))),format="csr")
        g[:nv]+=flow*q["fg"]
    if len(q["local"]):
        v=q["local"]
        guard=opt["regional"]*np.clip((v-.75)/.45,0.,1.)/np.maximum(.20,2.-v)**2
        A=q["A"]
        H+=sparse.block_diag((A.T.multiply(guard)@A,sparse.csr_matrix((q["nc"],q["nc"]))),format="csr")
    if opt["guard_weight"]:
        H+=q["G"].T@q["G"]*opt["guard_weight"]
        if "go" in q:g+=opt["guard_weight"]*(q["G"].T@(q["ge"]-q["go"]))
    if "crossH" in q:
        H+=q["crossH"]
        g+=q["crossg"]
    return H,g


def limits(q,opt):
    # Keep the two central readings of an even-sized sample independent.
    # The worse of them can already be above the regional median limit.
    x=abs(q.get("go",q["ge"]))
    return np.maximum(x+.45,np.minimum(x+opt["slack"],opt["limit"]))


def barriers(q,opt):
    if opt["guard"]:
        yield limits(q,opt),opt["guard"]
    if opt.get("barrier",0.):
        # Crossing this second threshold is expensive even when the
        # original regional median is much better than the permitted limit.
        e=abs(q.get("go",q["ge"]))
        yield np.maximum(e+.75,opt.get("barrier_px",3.1)),opt["barrier"]


def weights(q,opt):
    w=np.asarray([*opt["mass"],*opt.get("panel_mass",[]),*opt.get("rail_mass",[]),*opt.get("word_mass",[])])[q["tag"]]*q["mass"]
    w*=np.where(q["confirmed"],opt["tail"],1.)
    if "stripe" in q:
        w*=np.where(q["stripe"],opt["stripe"],1.)
        w*=np.where(q["stripe"]&q["confirmed"],opt["stripe_tail"],1.)
        w*=np.where(q["inner"],opt["inner"],1.)
        if opt["sight"]:
            w*=np.clip(.5/np.maximum(.5,q["gain"]),.3,1.)**opt["sight"]
        if "adjacent" in q:w*=np.where(q["adjacent"],opt.get("adjacent",.4),1.)
        if "middle" in q:w*=np.where(q["middle"],opt.get("middle",1.),1.)
        if opt.get("area",0.):
            gp=q["opposite"]
            w*=np.where(gp>0,np.clip(.46/np.maximum(gp,.16),.38,2.5)**opt["area"],1.)
        if opt.get("camera_weight"):
            mult=opt["camera_weight"][q["mount"]]
            w*=np.asarray([*mult,1.,1.,1.,1.,1.,1.,1.,1.])[q["tag"]]
    return w



def edge_penalty(q,opt):
    """Preserve measured corners and lower rail positions while changing the ice."""
    a=abs(q.get("reference",q["e"]))
    tag=q["tag"]
    active=((tag==8)|(tag==5)|((tag>=10)&(tag<15)))
    gain=opt["protect"]+np.where(active,opt.get("wall_guard",0.),0.)
    margin=opt["margin"]
    if opt.get("same_guard"):
        mask=q["simultaneous"]&~q["adjacent"]
        gain[mask]+=opt["same_guard"]
        margin=np.where(mask,opt["same_margin"],margin)
    if opt.get("lower_guard",0.):
        # A source-confirmed lower edge can still move toward the
        # measurement. Penalize only additional disagreement, at all venues.
        mask=(tag==8)|(tag==12)|(tag==14)
        gain[mask]+=opt["lower_guard"]
        margin=np.where(mask,opt.get("lower_margin",margin),margin)
    return a+margin,gain


def reduce(q,opt,d=None):
    H,g=quadratic(q,opt)
    nv=q["nv"]
    if d is not None and (opt["guard"] or opt.get("barrier",0.)):
        G=q["G"]
        e=q["ge"]
        y=e+G@d
        for cap,amount in barriers(q,opt):
            pick=np.flatnonzero(abs(y)>cap)
            if len(pick):
                A=G[pick]
                H+=amount*(A.T@A)
                g+=amount*(A.T@(e[pick]-np.sign(y[pick])*cap[pick]))
    R=q["R"]
    if R.shape[0]:
        e=q["e"]
        y=e if d is None else e+R@d
        w=weights(q,opt)
        g1=w/np.hypot(1.,y/2.5)
        rhs=g1*e
        if d is not None and (opt["protect"] or opt.get("wall_guard") or opt.get("lower_guard") or opt.get("same_guard")):
            cap,gain=edge_penalty(q,opt)
            more=w*gain*(abs(y)>cap)
            rhs+=more*(e-np.sign(y)*cap)
            g1+=more
        H+=R.T.multiply(g1)@R
        g+=R.T@rhs
    return eliminate(H,g,nv)


def reduced(blocks,opt,step,workers):
    with ThreadPoolExecutor(workers) as pool:
        def one(k):
            return reduce(blocks[k],opt,step.get(k))
        return dict(zip(blocks,pool.map(one,blocks)))


def bounds(variant,cap,rig):
    # Physical limits are centred at the common registration, even when the
    # incoming diagnostics already used a different rear-house solution.
    h=np.array([cap if p!="readout" and (rig is None or p in rig) else 0. for p in pa.CAMERA])
    rear=np.r_[np.tile([9.,9.,4.,4.,4.],2),7.,7.,5.,5.,2.]
    focus=np.array([5.,4.,6.,3.,5.,5.])
    front=np.r_[6.,6.,4.,np.tile([8.,8.,8.,8.],2)]
    lim=np.r_[rear,front,focus,7.,7.]
    if variant in ("common","camera","lines"):
        lim[15:26]=0
        lim[32:]=0
    if variant in ("common","camera","arcs"):
        lim[26:32]=0
    if variant=="locked":
        lim[:]=0.
    require(variant in ("common","camera","lines","arcs","joint","locked"),"field release")
    return h,lim


def camera_layout(blocks,share,opt):
    """Map a physical chart coordinate to a common or programme-specific column.

    Programme offsets require a single absolute calibration as the origin.
    The exposure readout never has a fitted offset. Shared priors count once
    per head, independently released ones once per (programme, head).
    """
    individual=opt.get("individual",[])
    require(isinstance(individual,list) and all(isinstance(x,str) for x in individual)
            and len(set(individual))==len(individual)
            and set(individual)<=set(pa.CAMERA)-{"readout"} and (share or not individual),
            "invalid per-programme camera release")
    pos,axes,precision={},{},[]
    for k,q in blocks.items():
        indices=[]
        for j,p in enumerate(pa.CAMERA):
            shared=share and p not in individual
            key=(q["mount"],None if shared else q["pg"],j)
            if key not in axes:
                axes[key]=len(axes)
                precision.append(opt["mount"]*(4. if shared else 1.))
            indices.append(axes[key])
        pos[k]=np.asarray(indices)
    return pos,np.array([key[2] for key in axes],int),np.array(precision)


def solve(blocks,reduced,opt,*,variant="joint",rig=None,share=False,free=True):
    groups,axis,precision=camera_layout(blocks,share,opt)
    head,field=bounds(variant,opt["cap"],rig)
    if opt.get("paint"):
        require(variant=="joint","extended target chart needs a joint solve")
        field=np.r_[field,np.concatenate([v for _,_,v in lf.paint_layout(opt["paint"])])]
    if "plane_mode" in opt:
        # Reuse exactly the same observations and normal matrix across ablations.
        # The limits apply to the absolute solution, including a nonzero parent.
        released={"flat":(0,0),"constant":(1,0),"slope":(0,1),"free":(1,1)}
        mode=opt["plane_mode"]
        require("plane" in opt.get("paint",{}) and isinstance(mode,str) and mode in released,
                "invalid marking plane release")
        field[-2:]*=released[mode]
    nc=len(field)
    n=len(axis)+nc
    cap=np.r_[head[axis],field]
    prior=np.r_[precision,np.full(nc,opt["field"])]
    H=np.diag(prior)
    g=np.zeros(n)
    pos={}
    for k,q in blocks.items():
        ids=np.r_[groups[k],n-nc:n]
        pos[k]=ids
        r=reduced[k]
        previous=q["delta"][pj.NC:]
        require(len(previous)==nc,"field length")
        # Reduced matrices use a step relative to each incumbent. Shift the
        # origin of the quadratic, including the camera/field cross-terms.
        A,b=(r["H"],r["g"]) if free else (r["raw_H"],r["raw_g"])
        H[np.ix_(ids,ids)]+=A
        g[ids]+=b-A[:,-nc:]@previous
    use=cap>0
    t=np.zeros(n)
    if use.any():
        HH=H[use][:,use]
        R=np.linalg.cholesky(.5*(HH+HH.T)).T
        result=lsq_linear(R,np.linalg.solve(R.T,-g[use]),bounds=(-cap[use],cap[use]),method="bvls",max_iter=800)
        require(result.success and np.isfinite(result.x).all(),"infeasible line step")
        t[use]=result.x
    updates={}
    for k,q in blocks.items():
        d=t[pos[k]].copy()
        d[-nc:]-=q["delta"][pj.NC:]
        y=reduced[k]["conditional"]
        step=y[:,0]+y[:,1:]@d if free else np.zeros(len(y))
        updates[k]=np.r_[step,d]
    return updates,t[-nc:]


def step_length(blocks,opt,prev,trial,share):
    """Minimize the convex robust objective along a feasible Schur step.

    A hard switch of active regional constraints can make plain IRLS oscillate.
    The one-dimensional derivative includes all PTZ priors and counts each
    installation and the common field only once.
    """
    from scipy.optimize import brentq
    quad=np.zeros(2)
    groups,_,precision=camera_layout(blocks,share,opt)
    counted=np.zeros(len(precision),bool)
    robust=[]
    limits_=[]
    def prior(x,v,w):
        quad[:]+=w*np.array([x@v,v@v])

    def hinge(y,d,cap,w):
        ix=np.flatnonzero(np.maximum(abs(y),abs(y+d))>cap)
        if len(ix):
            limits_.append((y[ix],d[ix],cap[ix],w if np.isscalar(w) else w[ix]))
    for k,q in blocks.items():
        x=prev[k]
        v=trial[k]-x
        n=q["nv"]
        if not counted.any():
            prior(x[n+pj.NC:]+q["delta"][pj.NC:],v[n+pj.NC:],opt["field"])
        ids=groups[k]
        use=~counted[ids]
        if use.any():
            counted[ids]=True
            for w in np.unique(precision[ids[use]]):
                columns=n+np.flatnonzero(use&(precision[ids]==w))
                prior(x[columns],v[columns],w)
        H,g=quadratic(q,opt)
        row=H@v
        quad+=[v@g+row@x,row@v]
        if opt["guard"] or opt.get("barrier",0.):
            base,delta=q["ge"]+q["G"]@x,q["G"]@v
            for cap,amount in barriers(q,opt):
                hinge(base,delta,cap,amount)
        if len(q["e"]):
            y=q["e"]+q["R"]@x
            d=q["R"]@v
            w=weights(q,opt)
            robust.append((y,d,w*d))
            if opt["protect"] or opt.get("wall_guard") or opt.get("lower_guard") or opt.get("same_guard"):
                cap,gain=edge_penalty(q,opt)
                hinge(y,d,cap,w*gain)
    def derivative(t):
        result=quad[0]+t*quad[1]
        for y,d,w in robust:
            e=y+t*d
            result+=w@(e/np.sqrt(1.+(e/2.5)**2))
        for y,d,cap,w in limits_:
            e=y+t*d
            result+=d@(w*(e-np.clip(e,-cap,cap)))
        return result
    if derivative(1.)<=0:return 1.
    if derivative(0.)>=0:return 0.
    return brentq(derivative,0.,1.,xtol=1.e-6)


def iterate(blocks,opt,workers,**kwargs):
    prev={}
    log=[]
    for step in range(opt["iterations"]):
        if opt.get("pool"):consensus(blocks,prev,opt["pool"])
        red=reduced(blocks,opt,prev,workers)
        trial,x=solve(blocks,red,opt,**kwargs)
        mix=1. if not prev else step_length(blocks,opt,prev,trial,kwargs.get("share",False))
        diff=max(float(abs(trial[k]-prev.get(k,0.)).max()) for k in trial)
        prev={k:mix*v+(1.-mix)*prev.get(k,0.) for k,v in trial.items()}
        q=next(iter(blocks))
        x=prev[q][-len(x):]+blocks[q]["delta"][pj.NC:]
        require(all(np.allclose(d[-len(x):]+blocks[k]["delta"][pj.NC:],x,atol=1.e-10,rtol=0)
                    and np.isfinite(d).all() for k,d in prev.items()),"split field")
        log.append(dict(state=x.tolist(),change=diff,mix=mix))
        if diff<1.e-5 or mix==0.:break
    return prev,log


def guard_scale(frame,horizontal,ink,scans,width,amount):
    """Only a measured blur can relax the extra print-edge protection.

    The original point keeps its normal, address and weight. The uncertainty
    projected onto a horizontal rail is zero, even on a very fast pan.
    """
    require(np.isfinite(width).all() and np.min(width,initial=0.)>=0. and amount>=0.,"invalid blur width")
    support=np.zeros(int(max(frame.max(initial=0),scans.max(initial=0)))+1)
    for i in np.unique(scans):
        support[i]=np.median(width[scans==i])
    noise=np.where(ink,support[frame]*horizontal*amount,0.)
    return 1./np.minimum(2.5,np.hypot(1.,noise))


def parent_trial(expansion):
    return expansion.parent.parent if read(expansion/"inputs.json").get("paint") else expansion.parent


def adapt_guards(cases,out,expansion,amount):
    replay=parent_trial(expansion)/"replay.json"
    require(digest(replay)==read(expansion/"inputs.json")["fit"],"changed guard origin")
    files=read(replay)["files"]
    up=read(out/"uprights"/"files.json")
    for name,q in cases.items():
        rail=out/"uprights"/name
        path=parent_trial(expansion)/"fit"/name
        require(digest(rail)==up[name] and files[name]==digest(path),"different blur or region map")
        with np.load(out/"guards"/name) as a,np.load(rail) as z,np.load(path) as r:
            ok=z["accepted"]
            require(np.array_equal(a["clock"],z["clock"]) and np.array_equal(a["clock"],r["pts"]) and
                    str(a["source"])==str(z["camera"])==str(r["origin"]),"different frames for blur")
            if not ok.any():continue
            ink=r["layers"][a["path"]]=="advertisement"
            weight=guard_scale(a["frame"],a["normal"][:,0],ink,z["frame"][ok],z["blur"][ok],amount)
        q["G"]=q["G"].multiply(weight[:,None]).tocsr()
        for key in ("go","ge"):q[key]=q[key]*weight


def sources(out,*,expansion=None,shared=False,extend=False,profile=None,uprights=False,tracking=False,adaptive=False):
    manifests=["scan/sources.json","equations/normal.json","guards/files.json","responses/files.json",
               "native/sources.json","dense/files.json"]
    if expansion:
        part=expansion.resolve().relative_to(out.resolve()).as_posix()
        manifests.extend([part+"/normal.json",part+"/inputs.json"])
        key=read(expansion/"inputs.json")
        require(key.get("profile")==profile and key.get("share",False)==shared,
                "different origin of spatial expansion")
        if shared or profile:
            require(key["heads"]==digest(lf.head_root(out,profile)/"heads"/"files.json"),"different initial head")
        if key["identity"] is not None:
            ledger=key.get("ledger","identity")
            require(ledger in ("identity","material_conflicts"),"unknown evidence")
            manifests.extend(["identity/inputs.json","identity/files.json"])
            if ledger=="material_conflicts":
                manifests.extend(["panel_rows/files.json","panel_rows/inputs.json",
                                  "material_conflicts/files.json","material_conflicts/inputs.json"])
                bind=read(out/ledger/"inputs.json")
                require(bind["panels"]==digest(out/"panel_rows"/"files.json") and
                        bind["ice"]==digest(out/"identity"/"files.json"),"different material evidence")
            require(key["identity"]==read(out/ledger/"files.json"),"identity normal changed")
    if extend:manifests.extend(["neighbours/sources.json","wider/files.json"])
    if shared or profile:
        paths=["heads/files.json","shared/normal.json","shared/dense/files.json"]
        if extend:paths.append("shared/wider/files.json")
        prefix=profile+"/" if profile else ""
        manifests.extend(prefix+h for h in paths)
    folder=lf.head_root(out,profile)/"shared" if shared or profile else out
    if tracking:manifests.append((folder/"relative"/"files.json").relative_to(out).as_posix())
    if adaptive:
        require(uprights,"missing vertical responses")
        manifests.extend(["colour/files.json","colour_edges/files.json","blur_edges/files.json",
                          "colour_edges/inputs.json","blur_edges/inputs.json"])
        bind=read(folder/"blur_response/inputs.json")
        require(bind["colour"]==digest(out/"colour_edges/files.json") and bind["luma"]==digest(out/"uprights/files.json")
                and bind["source"]==digest(out/"blur_edges/files.json"),"different adaptive vertical response")
    if uprights:
        manifests.append("uprights/files.json")
        manifests.extend((folder/("blur_response" if adaptive else "upright_response")/h).relative_to(out).as_posix() for h in ("inputs.json","files.json"))
    return {h:digest(out/h) for h in manifests}


def attach_panels(cases,folder,*,first=11):
    """Append independent print, rail or word readings to the spatial objective."""
    source=read(folder/"files.json")
    require(set(source)==set(cases),"incomplete panel response")
    for name,q in cases.items():
        path=folder/name
        require(digest(path)==source[name],"different panel response")
        z=arrays(path)
        require(str(z["scene"])==q["scene"] and np.array_equal(z["delta"],q["source_delta"]),
                "wrong physical panel origin")
        e=z["observed"]
        n=len(e)
        if not n:continue
        before=len(q["e"])
        require(np.all(z["mass"]>0) and np.isfinite(e).all(),"invalid panel readings")
        q["R"]=sparse.vstack((q["R"],pad_columns(lf.matrix(z,"R"),q.get("extra",0))),format="csr")
        if first==15:
            require(z["axis"].shape==(n,) and np.isin(z["axis"],[0,1,2]).all(),"invalid word axes")
            tags=first+z["axis"]
        else:tags=np.where(z["ink"],first,first+1)
        q["tag"]=np.r_[q["tag"],tags]
        for h,data in (("e",e),("reference",z["reference"]),("mass",z["mass"])):
            q[h]=np.r_[q.get(h,np.zeros(before)),data]
        for h in ("confirmed","stripe","inner","middle","adjacent","simultaneous","opposite","gain"):
            dtype=float if h in ("opposite","gain") else bool
            q[h]=np.r_[q.get(h,np.zeros(before,dtype=dtype)),np.zeros(n,dtype=dtype)]


def fit(out,cfg,trial,opt,workers,*,expansion=None,shared=False,extend=False,profile=None,variant="joint",rig=None,free=True):
    """Fit all shots in one Schur system. Each result binds its exact parent and material ledgers."""
    require(trial.resolve().is_relative_to(out.resolve()) and trial.resolve()!=out.resolve(),"invalid trial directory")
    trial.mkdir(parents=True,exist_ok=True)
    steps=trial/"steps.npz"
    file=trial/"proposal.json"
    args=dict(expansion=expansion,shared=shared,extend=extend,profile=profile,uprights=len(opt["mass"])==11,
              tracking=bool(opt.get("tracking")),adaptive=bool(opt.get("adaptive")))
    manifests=sources(out,**args)
    if cfg.get("paint") and not opt.get("paint"):opt=dict(opt,paint=cfg["paint"])
    if cfg.get("paint") or opt.get("paint"):
        require(expansion is not None and extend and cfg.get("paint")==opt.get("paint")
                and read(expansion/"inputs.json").get("paint")==cfg["paint"],"different paint support")
    panel=opt.get("panel_mass",[])
    if panel:
        require(len(opt["mass"])==11 and len(panel)==2 and np.isfinite(panel).all() and min(panel)>=0
                and "material_conflicts/files.json" in manifests,"missing lower material ledger")
        parent=lf.head_root(out,profile)
        panels=(parent/"shared" if shared or profile else parent)/"panel_response"
        info=read(panels/"inputs.json")
        require(info["source"]==manifests["material_conflicts/files.json"] and
                info["pictures"]==manifests["panel_rows/files.json"],"panel response identity")
        for h in ("files.json","inputs.json"):
            path=panels/h
            manifests[path.relative_to(out).as_posix()]=digest(path)
    rails=opt.get("rail_mass",[])
    bands=opt.get("rail_bands",False)
    require(not bands or rails,"missing rail weights")
    if rails:
        require(panel and len(rails)==2 and np.isfinite(rails).all() and min(rails)>=0,"invalid rail releases")
        folder=(parent/"shared" if shared or profile else parent)/("rail_band_response" if bands else "rail_response")
        for d,keys in ((out/"rail_profiles",("files.json","inputs.json")),
                       (out/"rails",("files.json","inputs.json")),
                       (out/"rail_model",("height.npz","inputs.json","groups.csv","stations.csv")),
                       (folder,("files.json","inputs.json"))):
            for h in keys:
                src=d/h
                manifests[src.relative_to(out).as_posix()]=digest(src)
        info=read(folder/"inputs.json")
        require(bands==("band_scales" in info),"unexpected rail photometry")
        require(info["source"]==manifests["rails/files.json"] and info["model"]==manifests["rail_model/inputs.json"]
                and read(out/"rails"/"inputs.json")["profiles"]==manifests["rail_profiles/files.json"]
                and read(out/"rail_model"/"inputs.json")["height"]==manifests["rail_model/height.npz"],
                "wrong visible rail estimates")
    words=opt.get("word_mass",[])
    if words:
        from ..review import ptz_print_audit as ta
        require(rails and len(words)==3 and np.isfinite(words).all() and min(words)>=0,"invalid word weights")
        word_dir=(parent/"shared" if shared or profile else parent)/"word_response"
        info=read(word_dir/"inputs.json")
        _,bind=ta.reading_source(out)
        require(info["measurements"]==bind and info["scan"]==manifests["scan/sources.json"] and
                info.get("heads")==manifests.get((parent/"heads"/"files.json").relative_to(out).as_posix()),
                "word response identity")
        manifests.update(bind)
        for h in ("files.json","inputs.json"):
            path=word_dir/h
            manifests[path.relative_to(out).as_posix()]=digest(path)
    if opt.get("blur_sigma"):
        require(expansion is not None and args["uprights"],"blur guards need measured uprights and a replay")
        p=parent_trial(expansion)/"replay.json"
        manifests[p.relative_to(out).as_posix()]=digest(p)
    if opt.get("pool"):
        require(expansion is not None,"missing radial expansion")
        bearing=opt["pool"].get("bearings",False)
        diameters=parent_trial(expansion)/("ray_pairs" if bearing else "diameters")
        require(bool(read(diameters/"inputs.json").get("brackets"))==bool(bearing),
                "wrong direction sampling")
        for h in ("files.json","inputs.json"):
            src=diameters/h
            manifests[src.relative_to(out).as_posix()]=digest(src)
        require(read(diameters/"inputs.json")["replay"]==read(expansion/"inputs.json")["fit"],
                "different radial and source expansions")
    params=dict(share=shared,variant=variant,rig=sorted(rig) if rig is not None else None,free=free)
    record=dict(schema="rinkspace.line-fit/1",normal=manifests["equations/normal.json"],
                controls=manifests["responses/files.json"],proof=manifests,params=params,options=opt)
    if profile:record["profile"]=profile
    if cfg.get("paint"):record["paint"]=cfg["paint"]
    if file.exists():
        old=read(file)
        require(all(old[h]==v for h,v in record.items()) and digest(steps)==old["steps"],"trial changed")
        return old
    require(int(opt["iterations"])>=1 and len(opt["mass"]) in (10,11) and np.min(opt["mass"])>=0,"solver options")
    cases=blocks(out,read(out/"scan"/"sources.json"),dict(cfg,screen=opt.get("screen")),native=True,**args)
    if opt.get("screen") is not None:
        record["excluded"]=sum(q.get("excluded",0) for q in cases.values())
    if panel:attach_panels(cases,panels)
    if rails:attach_panels(cases,folder,first=13)
    if words:attach_panels(cases,word_dir,first=15)
    if opt.get("blur_sigma"):adapt_guards(cases,out,expansion,opt["blur_sigma"])
    if opt.get("pool"):
        record["directions"]=connect_views(cases,diameters,opt["pool"])
    columns=len(opt["mass"])+len(panel)+len(rails)+len(words)
    record["evidence"]=evidence_counts(cases,columns)
    print("full joint solve",len(cases),sum(q["n"] for q in cases.values()),trial.name,flush=True)
    changes,log=iterate(cases,opt,workers,**params)
    save_arrays(steps,**changes)
    record.update(state=log[-1]["state"],steps=digest(steps),iterations=log,
                  originals=sum(q["n"] for q in cases.values()))
    save_json(file,record)
    return record


def evidence_counts(cases,columns):
    counts=np.zeros(columns,np.int64)
    for q in cases.values():
        tags=q["tag"]
        require(np.all((tags>=0)&(tags<columns)),"untabulated measurement channel")
        counts+=np.bincount(tags,minlength=columns)
    return counts.tolist()
