"""Independent vertical photometry of print bottoms, white gaps and the kick plate.

All locations refer to immutable original packet addresses. The two projections
below only place a wide search strip and never select a transition within it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

from . import ptz_circle_views as cv,ptz_line_native as nt
from .ptz_inputs import frames,require,digest,read
from .ptz_pixels import people
from .ptz_profiles import footprint
from .ptz_audit import save_json
from ..session import ptz_line_fit as lf
from ..session.ptz_experiment import save_arrays

Y=np.arange(-88,53,dtype=np.float32)
X=np.array([-8.,0.,8.],dtype=np.float32)


def foot_keys(f):
    """Select long lower panel edges from their physical heights and extents."""
    blocks={}
    for key,p in f.paths.items():
        if p["kind"]!=8:continue
        h=p["label"]
        blocks.setdefault(h,[]).extend(p["vertices"])
    spans={h:np.array([np.min(a,0),np.max(a,0)]) for h,a in blocks.items()}
    ids=np.zeros(len(f.keys),np.int8)
    for i,key in enumerate(f.keys):
        p=f.paths[key]
        if p["kind"]==7 and p["label"]=="board.bottom":
            ids[i]=1
        if p["kind"]!=8 or len(p["vertices"])!=2:continue
        v=np.array(p["vertices"])
        lo,hi=spans[p["label"]]
        dx,dy=np.ptp(v,axis=0)
        dz=hi[1]-lo[1]
        if dz>0. and dx>.6*dz and dy<.035*dx and v[:,1].max()-lo[1]<.09*dz:
            ids[i]=2
    return ids


def anchors(item,b,audit):
    f,c=item[5:7]
    a=b.a
    n=b.n_current
    kind=foot_keys(f)[a["path"][:n]]
    i=np.flatnonzero(kind>0)
    i=i[np.argsort(a["frame"][i],kind="stable")]
    frame=a["frame"][i]
    pid=a["path"][i]
    s=b.station[i]
    xyz=np.empty((len(i),3))
    axis=np.empty_like(xyz)
    for code in np.unique(pid):
        use=pid==code
        key=f.keys[code]
        xyz[use],axis[use]=f.at(key,s[use])
    ground=xyz.copy()
    ground[:,2]=0
    # A projected upright may have visible lean, particularly during fast pans.
    # Orthogonalize both measurements to the very same screen column.
    if len(i):
        p=c.project(f.core,frame,ground,jac=True)
        q=c.project(f.core,frame,xyz,jac=True)
        require(not p["status"].any() and not q["status"].any(),"invalid kick plate origin")
        def projection(row):
            u=np.einsum("nij,nj->ni",row["jacobian_xyz"],axis)
            rate=u[:,1]/np.where(abs(u[:,0])>1.e-10,u[:,0],1.e-10)
            return row["uv"][:,1]+rate*(a["uv"][i,0]-row["uv"][:,0]),rate
        y,slope=projection(p)
        ad,edge=projection(q)
    else:y=slope=ad=edge=np.empty(0)
    locked=a["fixed"][i].copy()
    for h in ("gate_row","protected"):
        if h in a:locked|=a[h][i]
    locked|=np.isin(i,audit.get("reweighted",[]))
    return dict(index=i,row=a["row"][i],frame=frame,pts=c.pts[frame],path=pid,uv=a["uv"][i],kind=kind[i],
                base=b.base_error[i],station=s,weight=a["weight"][i],locked=locked,limit=a["radius"][i],
                y=y,ad=ad,slope=slope,edge=edge)


def capture(item,base,cfg,out,masks,path):
    w=nt.work_for(item,out,masks)
    c=item[6]
    boxes,clock=people(w,c.pts)
    require(np.array_equal(clock,c.pts),"incomplete panel mask")
    p,_,audit=lf.restore(base,cfg,item)
    a=anchors(item,p.b,audit)
    pos=np.c_[a["uv"][:,0],a["y"]]
    slope=a["slope"]
    safe=(abs(slope)<.46)&(abs(a["edge"])<.46)
    delta=np.c_[np.full(len(pos),12.),92.+abs(slope)*8.]
    safe&=((pos>=delta)&(pos+delta<[1920.,1080.])).all(1)
    start=np.searchsorted(a["frame"],np.arange(len(c.pts)+1))
    flags=np.zeros(len(pos),np.uint8)
    hud=list(w["hud"])+list(cfg["calibration"]["hud"])
    for i,(lo,hi) in enumerate(zip(start,start[1:])):
        if lo==hi:continue
        sl=slice(lo,hi)
        if not boxes[i]:
            flags[sl]=1
            continue
        ok=safe[sl]&~footprint(pos[sl],delta[sl],list(boxes[i])+hud)
        flags[sl]=np.where(ok,3,2)
    take=np.flatnonzero(flags==3)
    raw=np.empty((len(take),len(X),3,len(Y)),np.uint8)
    if len(take):
        edges=np.searchsorted(a["frame"][take],np.arange(len(c.pts)+1))
        for i,planes,_ in frames(w,c.pts):
            sl=slice(edges[i],edges[i+1])
            if sl.start==sl.stop:continue
            j=take[sl]
            t=pos[j,None,:]+X[None,:,None]*np.c_[np.ones(len(j)),slope[j]][:,None,:]
            xy=(t.reshape(-1,1,2)+np.stack([Y*0,Y],1)[None]).astype("f")
            for m,r in enumerate(planes):
                v=cv2.remap(r,xy if m==0 else (xy-.5)*.5,None,cv2.INTER_LINEAR)
                raw[sl,:,m]=v.reshape(-1,len(X),len(Y))
    save_arrays(path,**a,clock=c.pts,tb=w["tb"],mask=digest(w["mask"]),camera=item[7],
                source=w["source_sha256"],flags=flags,take=take,raw=raw,along=X,offset=Y)
    return digest(path)


def collect(ctx,job,base,cfg,out,masks,workers):
    dest=out/"panel_rows"
    dest.mkdir(exist_ok=True)
    bind=dict(schema="rinkspace.panel-rows/1",inputs=digest(out/"scan"/"inputs.json"),
              sources=digest(out/"scan"/"sources.json"),masks=digest(out/"occlusion"/"files.json"),
              x=X.tolist(),y=Y.tolist())
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"changed panel profile grid")
    else:save_json(dest/"inputs.json",bind)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    names=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=dest/name
            require(path.resolve().parent.parent==dest and name not in names,"invalid panel location")
            names.add(name)
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed panel capture")
            else:pending[name]=pool.submit(capture,item,base,cfg,out,masks,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("kick plate and print",len(saved),flush=True)
    require(names==set(saved),"missing panel profiles")
    return saved


def boundaries(raw):
    """Find the print-to-white transition followed by the yellow-to-ice transition.

    The blue-difference channel distinguishes a yellow strip below red print
    even when the red-minus-blue signal peaks inside the print itself.
    No residual or target edge height is used to choose a crossing.
    """
    if not len(raw):return np.empty((0,7)),np.empty(0,bool)
    require(raw.shape[1:]==(3,3,len(Y)),"panel scan dimensions")
    scan=raw.reshape(-1,3,len(Y)).astype(np.float32)
    luma,u,v=(cv2.GaussianBlur(col,(5,1),.9) for col in scan.transpose(1,0,2))
    k=np.arange(len(Y))[None]
    row=np.arange(len(u))
    peak=np.argmin(np.where((Y>=-48)&(Y<=22),u,999.),axis=1)
    low=u[row,peak]
    far=np.median(u[:,-13:],axis=1)
    level=.5*(low+far)
    inside=u<level[:,None]
    right=(k>peak[:,None])&~inside
    end=np.argmax(right,axis=1).clip(1,len(Y)-1)
    left=(k<peak[:,None])&~inside
    start=len(Y)-1-np.argmax(left[:,::-1],axis=1)
    def crossing(profile,i,target):
        p=profile[row,i-1]
        q=profile[row,i]
        return Y[i-1]+((target-p)/np.maximum(q-p,.01)).clip(0.,1.)
    bottom=crossing(u,end,level)
    width=end-start-1
    strength=far-low
    valid=((strength>=5.) & (v[row,peak]-low>=10.) & (low<124.) &
           (luma[row,peak]>=82.) & (width>=4) & (width<=50) & (abs(bottom)<32.) &
           (np.ptp(u[:,-13:],axis=1)<6.))
    # The end of the white gap must precede the colour minimum. A rising
    # edge inside an earlier white letter cannot skip another dark patch.
    bright=(luma>135.)&(u>low[:,None]+4.)
    gap=np.where(bright&(k<peak[:,None]),k,-1).max(axis=1).clip(0,len(Y)-1)
    middle=(k<=gap[:,None])&(k>=gap[:,None]-13)
    dy=np.roll(luma,-2,axis=1)-np.roll(luma,2,axis=1)
    loc=np.argmax(np.where(middle,dy,-1000.),axis=1).clip(4,len(Y)-5)
    dark=luma[row,loc-3]
    white=np.maximum(luma[row,loc+2],luma[row,loc+3])
    threshold=(dark+white)*.5
    ok=(k>=loc[:,None]-2)&(k<=loc[:,None]+3)&(luma>=threshold[:,None])
    i=np.argmax(ok,axis=1).clip(1,len(Y)-1)
    ink=crossing(luma,i,threshold)
    contrast=white-dark
    valid&=(loc>=6)&(contrast>19.)&(dy[row,loc]>=16.)&(white>140.)
    valid&=(gap>loc)&(gap>=peak-24)&(ink<bottom-6.)&(ink>bottom-63.)&(Y[loc]<Y[peak]-3.)
    valid&=np.min(np.where((k>=loc[:,None]+3)&(k<=gap[:,None]),luma,255.),axis=1)>threshold-2.
    values=np.c_[ink,bottom,width,contrast,strength,Y[peak],Y[gap]].reshape(-1,3,7)
    agree=(np.ptp(values[:,:,0],axis=1)<=2.8)&(np.ptp(values[:,:,1],axis=1)<=3.5)
    return np.median(values,axis=1),valid.reshape(-1,3).all(1)&agree


def decisions(a,readings,accepted):
    """Report contradictory old addresses, including protected ones, without rewriting them."""
    take=a["take"]
    require(len(readings)==len(accepted)==len(take) and
            np.array_equal(take,np.flatnonzero(a["flags"]==3)),"incomplete panel measurements")
    y=a["uv"][take,1]-a["y"][take]
    print_edge,foot=readings[:,:2].T
    ink=a["kind"][take]==2
    mixed=accepted&(~ink)&(abs(y-print_edge)<=3.25)&(foot-y>=7.)
    # A distinct band of letter readings well above the lower panel border.
    high=accepted&ink&(print_edge-y>8.)&(y>Y[0]+2.)&(print_edge-y<128.)
    which=np.select([mixed,high],[1,2],-1)
    confirmed=nt.repeated(a["frame"][take],a["path"][take],a["uv"][take],which,len(a["clock"]))
    # Only unlocked bottom-rail observations can be attenuated. A bounded
    # print stroke keeps the original status even when the assignment conflicts.
    locked=a["locked"][take]|np.isfinite(a["limit"][take])
    return dict(indices=take,readings=readings,clear=accepted,problem=which,confirmed=confirmed,
                lower=foot-y,print_delta=print_edge-y,soft=confirmed&mixed&~locked)


def read_packet(a):
    require(np.array_equal(a["along"],X) and np.array_equal(a["offset"],Y),"different scan support")
    raw=a["raw"]
    parts=[boundaries(raw[i:i+3500]) for i in range(0,len(raw),3500)]
    measurements,keep=(map(np.concatenate,zip(*parts)) if parts else boundaries(raw))
    return decisions(a,measurements,keep)


def merge(a,r,old,forbidden):
    """Retain one positive vote per original address, including the disputed ones."""
    k=r["indices"]
    ids=a["index"][k]
    require(np.array_equal(old["clock"],a["clock"]) and np.array_equal(a["pts"],a["clock"][a["frame"]])
            and len(np.unique(ids))==len(ids) and np.all(ids>=0),"changed panel address")
    protected=np.isin(ids,np.r_[forbidden,old["blocked"],old["index"]])
    use=r["soft"]&~protected
    new=k[use]
    require(not a["locked"][new].any() and not np.isfinite(a["limit"][new]).any() and
            (a["kind"][new]==1).all() and r["confirmed"][use].all() and
            (r["problem"][use]==1).all(),"protected panel point")
    edits=a["index"][new]
    order=np.argsort(np.r_[old["index"],edits])
    merged=dict(old)
    fields={h:a[h][new] for h in ("row","path","uv","frame","pts")}
    fields.update(index=edits,before=a["weight"][new],factor=np.full(len(new),.10),
                  reason=np.full(len(new),16,np.uint8))
    for h,q in fields.items():
        merged[h]=np.concatenate([old[h],q])[order]
    require(np.all(np.diff(merged["index"])>0),"multiple edits to the same material row")
    merged.update(panel_index=ids,panel_data=r["readings"],panel_clear=r["clear"],panel_problem=r["problem"],
                  panel_repeat=r["confirmed"],panel_used=use,panel_lower=r["lower"],panel_ink=r["print_delta"],
                  panel_lock=protected|a["locked"][k]|np.isfinite(a["limit"][k]))
    return merged


def material_file(item,out,prior,plate,ice,path):
    pg,k,_,primary,w,_,c,sha=item
    name=pg+"/"+k+".npz"
    scans=out/"panel_rows"/name
    previous=out/"identity"/name
    require(digest(scans)==plate and digest(previous)==ice,"changed material evidence")
    a=nt.arrays(scans)
    old=nt.arrays(previous)
    require(str(old["source"])==str(a["camera"])==sha and str(a["source"])==w["source_sha256"]
            and np.array_equal(a["tb"],w["tb"]) and np.array_equal(a["clock"],c.pts)
            and np.array_equal(old["tb"],w["tb"]),"wrong panel source or clock")
    forbidden=np.empty(0,dtype=np.int64)
    if not primary and prior is not None:
        record=prior/pg/k/"change.npz"
        require(str(old["old"])==digest(record),"wrong panel protections")
        with np.load(record) as z:
            # The previous audit may also have surveyed other layers. Use
            # packet addresses, not indices in the panel-only capture.
            locked=z["row"][z["locked"]]
            forbidden=a["index"][np.isin(a["row"],locked)]
    merged=merge(a,read_packet(a),old,forbidden)
    save_arrays(path,**merged,plate=plate,ice=ice)
    return digest(path)


def evaluate(ctx,job,out,prior,workers):
    dest=out/"material_conflicts"
    dest.mkdir(exist_ok=True)
    sources=out/"panel_rows"/"files.json"
    ice=out/"identity"/"files.json"
    plate=read(sources)
    initial=read(ice)
    bind=dict(schema="rinkspace.panel-conflicts/1",panels=digest(sources),ice=digest(ice),
              prior=digest(prior/"manifest.json") if prior is not None else None)
    require(bind["prior"]==read(ice.with_name("inputs.json"))["prior"],"different historical protections")
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"changed panel evidence")
    else:save_json(dest/"inputs.json",bind)
    file=dest/"files.json"
    saved=read(file) if file.exists() else {}
    pending={}
    names=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            name=item[0]+"/"+item[1]+".npz"
            path=dest/name
            require(path.resolve().parent.parent==dest and name not in names,"invalid conflict location")
            names.add(name)
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed panel audit")
            else:pending[name]=pool.submit(material_file,item,out,prior,plate[name],initial[name],path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(file,saved)
            if len(saved)%10==0:print("panel audit",len(saved),flush=True)
    require(names==set(saved)==set(initial)==set(plate),"missing panel decisions")
    return saved


def projected_rows(f,c,a,i):
    """Project the same physical panel station at the measured image column."""
    frame=a["frame"][i]
    station=a["station"][i]
    key=a["path"][i]
    xyz=np.empty((len(key),3))
    tangent=np.empty_like(xyz)
    for j in np.unique(key):
        take=key==j
        xyz[take],tangent[take]=f.at(f.keys[j],station[take])
    if not len(key):return np.empty(0)
    p=c.project(f.core,frame,xyz,jac=True)
    require(not p["status"].any(),"panel projection failed")
    dv=np.einsum("nij,nj->ni",p["jacobian_xyz"],tangent)
    require((abs(dv[:,0])>1.e-10).all(),"vanishing panel tangent")
    return p["uv"][:,1]+dv[:,1]/dv[:,0]*(a["uv"][i,0]-p["uv"][:,0])


def audit(out,name,f,cam,z,v):
    """Compare frozen and reconstructed cameras to both physical transitions."""
    path=out/"panel_rows"/name
    require(digest(path)==str(v["plate"]),"other panel scan")
    with np.load(path) as raw:a={h:raw[h] for h in raw.files if h!="raw"}
    require(str(a["camera"])==str(z["origin"]) and np.array_equal(cam.pts,a["clock"])
            and np.array_equal(a["index"][a["take"]],v["panel_index"])
            and np.array_equal(z["frame"][a["index"]],a["frame"])
            and np.array_equal(z["pid"][a["index"]],a["path"]),"other panel address")
    ok=v["panel_clear"]
    i=a["take"][ok]
    kind=a["kind"][i]
    px=v["panel_data"][ok]
    expected=a["y"][i]+np.where(kind==1,px[:,1],px[:,0])
    frozen=expected-a["ad"][i]
    after=expected-projected_rows(f,cam,a,i)
    pair=np.c_[frozen,after]
    require(np.isfinite(pair).all() and np.isin(kind,[1,2]).all(),"bad transition pair")
    flag=v["panel_repeat"][ok]
    applied=v["panel_used"][ok]
    groups=dict(yellow_exit=kind==1,print_exit=kind==2,wrong_rail=flag&(kind==1),
                high_print=flag&(kind==2),corrected_rail=applied)
    scores={"panel_"+h:pair[j] for h,j in groups.items()}
    report=dict(original=len(a["index"]),available=len(ok),resolved=len(i),used=int(applied.sum()),
                wrong=int(groups["wrong_rail"].sum()),high=int(groups["high_print"].sum()),
                locked=int((flag&v["panel_lock"][ok]).sum()))
    locked=v["panel_lock"][ok]
    evidence=[]
    for j in np.flatnonzero(flag):
        t=i[j]
        evidence.append(dict(pts=a["pts"][t],row=a["row"][t],id=a["index"][t],path=a["path"][t],
                             x=a["uv"][t,0],old_y=a["uv"][t,1],print_y=a["y"][t]+px[j,0],
                             foot_y=a["y"][t]+px[j,1],print_contrast=px[j,3],plate_contrast=px[j,4],
                             material="rail" if kind[j]==1 else "print",
                             locked=int(locked[j]),attenuated=int(applied[j]),
                             old_projection=expected[j]-frozen[j],new_projection=expected[j]-after[j]))
    return report,scores,evidence



def colour_estimates(out,name):
    """The same scan rows for every estimate, even when the blur fit falls back."""
    from .ptz_replay import arrays
    a=arrays(out/"colour_edges"/name)
    p=arrays(out/"blur_edges"/name)
    a["accepted"]=a["accepted"]|a["ends"]
    require(str(p["readings"])==digest(out/"colour_edges"/name) and str(p["profiles"])==str(a["profiles"])
            and np.array_equal(p["accepted"],a["accepted"]),"changed colour rows")
    return a,p

def edge_checks(item,ctx,cfg,out,trial,proof,state):
    from . import ptz_line_report as rt
    pg,k,m,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    require(proof[name]==digest(out/"blur_edges"/name),"changed blur estimates")
    a,p=colour_estimates(out,name)
    require(str(a["camera"])==sha and str(a["source"])==w["source_sha256"]
            and np.array_equal(a["clock"],c.pts) and np.array_equal(a["tb"],w["tb"]),"different colour clock")
    sel=a["accepted"]
    if not sel.any():return [],[]
    cam,after=rt.installed(ctx,cfg,item,trial/"fit"/name,state)
    valid=a["valid"][sel]
    count=valid.sum(1)
    supported=(p["supported"][sel]&valid).sum(1)
    def mean(x):return np.sum(np.where(valid,x[sel],0.),axis=1)/count
    raw=mean(a["centre"])
    left=mean(a["uv"][:,:,0])+raw
    delta={h:mean(p[h])-raw for h in ("half","symmetric","outer","quadratic","adaptive")}
    delta["dual"]=np.zeros(len(count))
    baseline=rt.vertical_stats(a,c,f)
    candidate=rt.vertical_stats(a,cam,after)
    before,final=[rt.vertical_stats(dict(a,centre=p["adaptive"]),camera,scene)
                  for camera,scene in ((c,f),(cam,after))]
    require(np.allclose(baseline[:,0]+delta["adaptive"],before[:,0],rtol=0,atol=.0001) and
            np.allclose(candidate[:,0]+delta["adaptive"],final[:,0],rtol=0,atol=.0001),"different blur stations")
    edges=[]
    base=dict(programme=pg,shot=k,mount=m)
    for j,i in enumerate(np.flatnonzero(sel)):
        pid=int(a["path"][i])
        fr=a["frame"][i]
        edges.append(dict(**base,frame=fr,pts=c.pts[fr],label=f.paths[f.keys[pid]]["label"],pid=pid,
                         n=count[j],x=left[j],sign=int(a["sign"][i]),blur=a["blur"][i],
                         supported=int(supported[j]),ends=int(a["ends"][i]),legacy=int(a["legacy"][i]),
                         slope_before=before[j,2],slope_after=final[j,2],
                         **{h+"_"+t:val[j,0]+d[j] for h,d in delta.items()
                             for t,val in (("before",baseline),("after",candidate))}))
    return edges,panel_widths(edges)

def panel_widths(edges):
    """Signed right minus left residuals. Require two independent borders of the same print."""
    groups={}
    for row in edges:
        key=tuple(row[h] for h in ("programme","shot","frame","pts","label"))
        groups.setdefault(key,[]).append(row)
    pairs=[]
    for block in groups.values():
        if len(block)!=2:continue
        u,v=sorted(block,key=lambda r:r["x"])
        if (u["sign"]>=0 or v["sign"]<=0 or v["x"]-u["x"]<=90 or u["pid"]==v["pid"] or
            min(u["supported"],v["supported"])<5):continue
        base={key:u[key] for key in ("programme","shot","mount","frame","pts","label")}
        require(u["mount"]==v["mount"],"different cameras")
        pairs.append(dict(**base,left=u["pid"],right=v["pid"],blur=.5*(u["blur"]+v["blur"]),
                     **{h:v[h]-u[h] for h in u if h.endswith(("_before","_after")) and not h.startswith("slope")}))
    return pairs

def edge_summary(rows,scope):
    from .ptz_line_report import change
    if not rows:return
    pg=np.array([r["programme"] for r in rows])
    blur=np.array([r["blur"] for r in rows])
    for h in ("dual","half","symmetric","outer","quadratic","adaptive","slope"):
        if h+"_before" not in rows[0]:continue
        v=np.array([[r[h+"_before"],r[h+"_after"]] for r in rows])
        for name in ["all",*sorted(set(pg))]:
            for label,take in (("all",np.ones(len(rows),bool)),("sharp",blur<6),
                               ("medium",(blur>=6)&(blur<14)),("blurred",blur>=14)):
                if name!="all":take=take&(pg==name)
                if take.any():yield dict(scope=scope,programme=name,method=h,blur=label,**change(v[take]))

def colour_audit(ctx,job,cfg,out,trial,dest,workers):
    from .ptz_report import csv_file
    state=np.array(read(trial/"proposal.json")["state"])
    proof=read(out/"blur_edges/files.json")
    edges=[]
    pairs=[]
    with ThreadPoolExecutor(workers) as pool:
        def one(item):return edge_checks(item,ctx,cfg,out,trial,proof,state)
        for a,b in pool.map(one,cv.items(ctx,job)):
            edges.extend(a)
            pairs.extend(b)
    csv_file(dest/"colour_edges.csv",edges)
    csv_file(dest/"colour_pairs.csv",pairs)
    summary=[*edge_summary(edges,"edge"),*edge_summary(pairs,"width")]
    csv_file(dest/"colour_scores.csv",summary)
    return dict(measured=len(edges),pairs=len(pairs),short=sum(q["ends"] for q in edges),
                overlap=sum(q["legacy"] for q in edges),rows=sum(int(q["n"]) for q in edges),
                supported=sum(q["supported"] for q in edges),proof=digest(out/"blur_edges/files.json"),
                scores=[r for r in summary if r["programme"]=="all" and r["method"] in ("dual","adaptive","slope")])


def column_rows(item,ctx,cfg,out,trial,proof,state):
    from . import ptz_line_report as rt
    from .ptz_balance import trace
    from .ptz_print_audit import local_velocity
    from .ptz_replay import arrays
    pg,k,m,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    path=out/"column_edges"/name
    require(digest(path)==proof[name],"changed column profiles")
    r=arrays(path)
    a,p=colour_estimates(out,name)
    require(str(r["readings"])==digest(out/"colour_edges"/name)
            and str(r["profiles"])==str(a["profiles"]) and str(a["source"])==w["source_sha256"]
            and str(a["camera"])==sha and np.array_equal(c.pts,a["clock"])
            and np.array_equal(a["tb"],w["tb"]),"different column reads")
    ids=np.flatnonzero(r["accepted"])
    if not len(ids):return []
    cam,after=rt.installed(ctx,cfg,item,trial/"fit"/name,state)
    fi=a["frame"][ids]
    code=a["path"][ids]
    xy=a["uv"][ids]
    target=trace(cam,after,fi,code)
    h=np.gradient(target,axis=1)
    delta=target[:,:,0]-xy[:,:,0]+(xy[:,:,1]-target[:,:,1])*h[:,:,0]/h[:,:,1]
    require(np.isfinite(delta).all(),"lost column station")
    left=xy[:,17,0]
    rate=np.full(len(fi),np.nan)
    if (out/"continuous"/name).is_file():
        with np.load(out/"continuous"/name)as z:
            require(np.array_equal(c.pts,z["pts"]) and str(z["camera"])==sha,"different local flow")
            rate=local_velocity(dict(frame=fi,x=left,y=xy[:,17,1]),z["velocity"])[:,0]
    result=[]
    for j,i in enumerate(ids):
        pid=int(code[j])
        ref=r["location"][i]
        row=dict(programme=pg,shot=k,mount=m,frame=fi[j],pts=c.pts[fi[j]],
                 label=f.paths[f.keys[pid]]["label"],pid=pid,sign=int(r["sign"][i]),x=left[j],
                 speed=rate[j],width=r["width"][i],gap=r["gap"][i],separation=r["half_difference"][i],
                 luma=r["levels"][i,0,0],chroma=r["levels"][i,1,0],
                 overlap=int(a["accepted"][i]),before=ref,after=ref-delta[j,17],
                 mid_before=r["central"][i],mid_after=r["central"][i]-delta[j,17],
                 flank1_before=r["lower"][i],flank1_after=r["lower"][i]-delta[j,8],
                 flank2_before=r["upper"][i],flank2_after=r["upper"][i]-delta[j,26],
                 adaptive_before=np.nan,adaptive_after=np.nan)
        if row["overlap"]:
            mask=a["valid"][i]
            row.update(adaptive_before=np.mean(p["adaptive"][i,mask]),
                       adaptive_after=np.mean((p["adaptive"][i]-delta[j])[mask]))
        result.append(row)
    return result


def column_audit(ctx,job,cfg,out,trial,dest,workers):
    """Independent full transition and half-level errors, never a label replacement."""
    from .ptz_line_report import change
    from .ptz_report import csv_file
    state=np.array(read(trial/"proposal.json")["state"])
    proof=read(out/"column_edges"/"files.json")
    def one(item):return column_rows(item,ctx,cfg,out,trial,proof,state)
    with ThreadPoolExecutor(workers) as pool:
        rows=[r for batch in pool.map(one,cv.items(ctx,job)) for r in batch]
    require(rows,"no visible column transitions")
    wide=np.array([r["width"] for r in rows])
    overlap=np.array([r["overlap"] for r in rows],bool)
    pg=np.array([r["programme"] for r in rows])
    metrics=[]
    for method,prefix in (("full",""),("mid","mid_"),("adaptive","adaptive_")):
        y=np.array([[v[prefix+"before"],v[prefix+"after"]] for v in rows])
        for name in ["all",*sorted(set(pg))]:
            for group,a in (("overlap",overlap),("additional",~overlap)):
                if method=="adaptive" and group=="additional":continue
                for scope,b in (("all",a),("smeared",a&(wide>=15.)),("sharp",a&(wide<8.))):
                    if name!="all":b=b&(pg==name)
                    if b.any():metrics.append(dict(programme=name,group=group,scope=scope,
                                            method=method,**change(y[b])))
    csv_file(dest/"column_edges.csv",rows)
    csv_file(dest/"column_scores.csv",metrics)
    return dict(accepted=len(rows),additional=int((~overlap).sum()),proof=digest(out/"column_edges"/"files.json"),
                scores=[r for r in metrics if r["programme"]=="all"])
