"""Independent straight paint checks from programme and reviewed native exposures."""

from __future__ import annotations

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from collections import defaultdict
import hashlib

import cv2
import numpy as np

from . import ptz_circle_scale as cs, ptz_circle_views as cv
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import Camera, digest, frames, read, require
from .ptz_parallax import rows
from .ptz_profiles import footprint, strips
from .ptz_replay import arrays
from .ptz_report import csv_file, summary
from ..session import ptz_faceoff as fa
from ..session.ptz_experiment import save_arrays
from ..storage import AssetStore


def setup(args):
    data = AssetStore(Path.cwd()).data.resolve()
    out = (data / args.out).resolve()
    cfg = read(args.line_controls)
    require(cfg["schema"] == "rinkspace.ptz-line-controls/1" and type(cfg["stride"]) is int
            and cfg["stride"] > 0, "line controls/stride")
    ctx = fa.setup(Namespace(**{**vars(args), "out": args.line_from, "stage": "compare", "resume": True}))
    fa.checked_solution(ctx[-1], ctx[1])
    job = args.spec.resolve().parent / ctx[3]["job"]
    cal = (data / cfg["calibration"]["root"]).resolve()
    require(cal.is_relative_to(data) and out.is_relative_to(data)
            and all(not p.is_relative_to(out) and not out.is_relative_to(p)
                    for p in (cal, *ctx[4:], *[w["out"] for w in ctx[0].values()])), "separate line output required")
    key = dict(schema="rinkspace.line-inputs/1", fit=digest(ctx[-1] / "fit.json"), job=digest(job),
               experiment=digest(args.spec), controls=digest(args.line_controls))
    root = out / "scan"
    if root.exists() and any(root.iterdir()):
        require(args.resume and read(root / "inputs.json") == key, "changed line inputs")
    else:
        require(args.stage in ("all", "lines"), "start with lines")
        root.mkdir(parents=True, exist_ok=True)
        save_json(root / "inputs.json", key)
    return ctx, job, cfg, cal, out


def archive(cal, a):
    def checked(name):
        spec = a[name]
        path = (cal / spec["path"]).resolve()
        require(path.is_relative_to(cal) and digest(path) == spec["sha256"], name)
        return path

    z = arrays(checked("solution"))
    book = read(checked("dataset"))
    decisions = rows(checked("review"))
    review = {d["frame"]: d for d in decisions}
    require(len(review) == len(decisions) == len(book["frames"]) == len(z["frame_ids"]), "calibration count")
    sources = {row["video_path"]: row["file_sha256"] for row in book["native_sources"]}
    for path, sha in sources.items():
        require(digest(Path(path)) == sha, "changed calibration video")
    for j, row in enumerate(book["frames"]):
        fid = str(z["frame_ids"][j])
        camera = np.unique(z["camera_index"][z["frame_index"] == j])
        require(len(camera) == 1 and 0 <= camera[0] < len(a["mounts"]), "archive mount")
        mount = a["mounts"][int(camera[0])]
        d = review[fid]
        require(row["frame_id"] == fid and row["pts"] == z["pts"][j] == int(d["pts"]) and
                row["time_base"] == d["time_base"] == z["time_base"][j] and mount == d["rig"]
                and sources[row["video_path"]] == row["source_video_sha256"] == z["video_hashes"][j], fid)
        c = Camera(z["pts"][j:j+1], z["rigs"][camera[0]], np.repeat(z["poses"][j:j+1], 6, axis=0),
                   np.zeros(1), -2., 1.)
        yield fid, row, c, mount, z


def archive_scan(cal, row, a, f, w, c, paths, dest, *, circles=False):
    fid = row["frame_id"]
    meta = read(cal / "observations/frames" / (fid + ".json"))
    gate = meta["source"]
    require(gate["pts"] == row["pts"] and gate["video_path"] == row["video_path"]
            and gate["time_base"] == row["time_base"] and gate["decoded_bgr_sha256"] == row["decoded_bgr_sha256"]
            and meta["frame_id"] == fid, "source identity")
    tb = Fraction(row["time_base"])
    clock = dict(gates=[gate], tb=[tb.numerator, tb.denominator], source=row["video_path"])
    _, planes, _ = next(frames(clock, c.pts))
    if circles:
        labels=paths
        params=cv.layout(f,labels)
        z=cv.circle_grid(f,c,params,w["metres"],stride=1)
    else:
        labels, params, z = cs.line_grid(f, c, w["metres"], np.zeros(2), np.array([0]), reach=36., labels=paths)
    uv, n = z["uv"], z["norm"]
    mask = np.unpackbits(arrays(cal / "observations/masks" / row["packed_mask_file"])["mask"], axis=1)
    require(mask.shape == (1080,1920), "mask shape")
    hud = a["hud"] + meta.get("additional_hud_boxes", []) + meta.get("exclusion_boxes", [])
    span = abs(n)*33 + abs(n[:,::-1])*8 + 2
    blocked = footprint(uv, span, hud)
    x,y = np.floor(uv-span).astype(int).T
    r,b = np.ceil(uv+span).astype(int).T
    valid = (x>0)&(y>0)&(r<1919)&(b<1079)
    ix = np.flatnonzero(valid)
    s = cv2.integral(mask)
    blocked[ix] |= (s[b[ix]+1,r[ix]+1] - s[b[ix]+1,x[ix]] - s[y[ix],r[ix]+1] + s[y[ix],x[ix]]) > 0
    flags = np.where(valid, np.where(blocked,2,3), 1)
    raw = np.zeros((len(uv), 2, 5, cv.pq.W), np.uint8)
    take = np.flatnonzero(flags == 3)
    if len(take):
        for j,(offset,size) in enumerate(((-2.,1.),(2.,1.2))):
            raw[take,j] = strips(planes, (uv[take]+offset*n[take]).astype("f"), (n[take]*size).astype("f"))
    save_arrays(dest, **z, raw=raw, flags=flags, labels=labels, params=params, clock=c.pts, tb=clock["tb"],
                source_sha256=row["source_video_sha256"], source=a["solution"]["sha256"])
    return digest(dest)


def programme_scan(f, w, c, paths, dest, cam, stride):
    parts = []
    for start in range(0,len(c.pts),stride*96):
        labels,params,z = cs.line_grid(f,c,w["metres"],np.zeros(2),
                                      np.arange(start,min(len(c.pts),start+stride*96),stride),
                                      reach=36.,labels=paths)
        parts.append(z)
    grid = {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}
    return cv.capture_grid(w,c,grid,labels,params,dest,cam)


def collect(ctx, job, cfg, cal, root, workers):
    a = cfg["calibration"]
    paths = set().union(*(cfg[k] for k in ("focus", "carriers", "transverse","nearby")))
    manifest = root / "sources.json"
    index = read(manifest) if manifest.exists() else {}
    pending = {}
    seen = set()

    def process(dest, name, w, f, c, cam, row):
        raw = (archive_scan(cal,row,a,f,w,c,paths,dest) if row is not None
               else programme_scan(f,w,c,paths,dest,cam,cfg["stride"]))
        return dict(raw=raw,readings=cs.line_readings(w,f,c,dest,root/"readings"/name))

    def add(pg,k,mount,primary,w,f,c,cam,row=None):
        dest = root / pg / (k + ".npz")
        require(dest.resolve().parent.parent == root and dest.parent.name == pg, "invalid shot")
        name = dest.relative_to(root).as_posix()
        require(name not in seen, "duplicate line source")
        seen.add(name)
        dest.parent.mkdir(exist_ok=True)
        q = root / "readings" / name
        q.parent.mkdir(exist_ok=True,parents=True)
        d = dict(programme=pg,shot=k,mount=mount,primary=primary,archive=row is not None,camera=cam,
                 metres=w["metres"], exposures=len(c.pts))
        if row is None:
            d.update(source=w["source_sha256"],tb=list(w["tb"]),mask=digest(w["mask"]))
        else:
            tb = Fraction(row["time_base"])
            d.update(source=row["source_video_sha256"],tb=[tb.numerator,tb.denominator], binding=row["programme"],
                     mask=digest(cal/"observations/masks"/row["packed_mask_file"]),
                     gate=digest(cal/"observations/frames"/(k+".json")))
        if name in index:
            require(index[name] == dict(d,raw=digest(dest),readings=digest(q)), "changed line scan " + name)
        else:
            pending[name] = (d,pool.submit(process,dest,name,w,f,c,cam,row))

    w = next(iter(ctx[0].values()))
    f = field(w)
    with ThreadPoolExecutor(workers) as pool:
        for fid,row,c,mount,z in archive(cal,a):
            require(hashlib.sha256(z["scene_values"].tobytes()).hexdigest() == w["field"], "calibration geometry")
            add("archive",fid,mount,False,w,f,c,a["solution"]["sha256"],row)
        for item in cv.items(ctx,job):
            add(*item)
        require(set(index) <= seen, "orphan scan")
        for name,(d,task) in pending.items():
            index[name] = dict(d,**task.result())
            save_json(manifest,index)
            if len(index)%20 == 0 or len(index) == len(seen):
                print("line scan",len(index),name,flush=True)
    return index


def run(args):
    ctx,job,cfg,cal,out = setup(args)
    if args.stage in ("cache-check", "cache-trim", "cache-restore"):
        from . import ptz_derivative_cache
        return ptz_derivative_cache.run(ctx,job,cfg,out,args.workers,args.stage)
    if args.stage=="grazing":
        from . import ptz_grazing
        return ptz_grazing.run(ctx,job,cfg,out,ptz_grazing.recipe(args.grazing),args.workers)
    root = out / "scan"
    index = collect(ctx,job,cfg,cal,root,args.workers)
    describe(root,index)
    historic(ctx,job,cfg,cal,out,index)
    from . import ptz_arc_review as ar
    metric = ar.bind(ctx[-1],cfg)
    reference_arcs(ctx,cfg,cal,metric,out,args.workers)
    arcs = ar.collect(ctx,job,metric,out,args.workers)
    ar.score(out/"arc_review",arcs)
    if args.stage == "lines":
        return
    from ..session import ptz_line_fit
    return ptz_line_fit.run(args,ctx,job,cfg,out,index)

def cuts(z,q):
    """Only strong distant observations may contribute to an angle, never to a metric offset."""
    used = q["used"]
    ids = q["index"][used]
    m = q["measurements"][used]
    width = m[:,:,2].mean(1)
    isolated = np.isfinite(q["cm"]) & ~q["covered"] & (q["nearest"] >= width*.5 + 4.)
    metric = isolated & (z["gain"][ids] >= .16)
    require(np.array_equal(q["clean"],metric), "line gate changed")
    direction = isolated & ~metric & (z["gain"][ids] >= .045)
    direction &= (m[:,:,1].min(1) >= 8.) & (abs(m[:,0,0]-m[:,1,0]) <= .6)
    return ids,metric,direction


def linear(x,y,noise=.8):
    """Robust line in centred coordinates. Return the intercept, slope and unsigned median residual."""
    x = x - np.mean(x)
    y = np.asarray(y,dtype=float)
    b0, b1 = np.median(y), 0.
    for _ in range(10):
        w = 1./np.hypot(1.,(y-b0-b1*x)/noise)
        w /= w.sum()
        mean = w@x
        slope = (w*(x-mean)) @ y / max((w*(x-mean)) @ x, 1.e-12)
        intercept = w@y - mean*slope
        if abs(slope-b1)*np.ptp(x)+abs(intercept-b0)<1.e-6:
            b0,b1 = intercept,slope
            break
        b0,b1 = intercept,slope
    return b0,b1,float(np.median(abs(y-b0-b1*x)))


def orientation(uv,normal,px):
    # Clockwise image rotation of (u,v) has derivative (-v,u). Work at
    # the barycentre so translations and roll need not share an origin.
    delta = uv - np.mean(uv,axis=0)
    x = (delta[:,0]*normal[:,1]-delta[:,1]*normal[:,0])*np.pi/180.
    span = np.ptp(x)*180./np.pi
    b,r,mad = linear(x,px)
    return b,r,mad,span


def samples(root,name,meta):
    """Read the immutable profile addresses, including all failed gates."""
    q = arrays(root/"readings"/name)
    with np.load(root/name) as data:
        z = {k:data[k] for k in data.files if k!="raw"}
    base = dict(pg=meta["programme"],shot=meta["shot"],mount=meta["mount"],cal=int(meta["archive"]))
    require(str(z["source_sha256"])==meta["source"] and list(z["tb"])==meta["tb"]
            and str(z["source"])==meta["camera"] and np.array_equal(z["pts"],z["clock"][z["frame"]]),
            "wrong line provenance")
    counts = dict(**base,grid=len(z["frame"]),masked=int(np.sum(z["flags"]==2)),
                  missing=int(np.sum(z["flags"]==1)),checked=len(q["index"]),both=int(q.get("used",np.zeros(0)).sum()),
                  clear=0,metric=0,far=0)
    if "clean" not in q:
        return z,q,None,counts
    ids,metric,far = cuts(z,q)
    sp = metric | far
    rows = np.flatnonzero(q["used"])[sp]
    ids = ids[sp]
    m = q["measurements"][rows]
    sel = {k:z[k][ids] for k in ("frame","pts","station","label","norm","normal","world","uv","gain")}
    sel.update(idx=ids,metric=metric[sp],px=q["centre"][rows],obs=q["xy"][sp],xy=q["ice"][sp]*meta["metres"],
               cm=q["cm"][sp],amp=m[:,:,1].mean(1),width=m[:,:,2].mean(1),spread=abs(m[:,0,0]-m[:,1,0]),
               near=q["nearest"][sp],colour=q["colour"][rows],aligned=np.zeros(len(ids),bool))
    counts.update(clear=int(sp.sum()),metric=int(metric.sum()),far=int(far.sum()))
    return z,q,sel,counts


def segments(z,sel,meta):
    ids = sel["frame"]*len(z["labels"])+sel["label"]
    # Grid is in chronological, path, station order, before and after filtering.
    require((np.diff(ids)>=0).all(), "unordered line addresses")
    starts = np.r_[0,1+np.flatnonzero(np.diff(ids)),len(ids)]
    for a,b in zip(starts,starts[1:]):
        if b-a < 4: continue
        sl = slice(a,b)
        uv,n,px = (sel[h][sl] for h in ("uv","norm","px"))
        offset,roll,mad,span = orientation(uv,n,px)
        if span<175.:continue
        ratio = np.linalg.norm(np.diff(uv,axis=0),axis=1).max()/span
        good = b-a>=6 and span>=480. and mad<1.5 and ratio<=.55
        if good:
            sel["aligned"][sl] = True
        x,y = np.median(sel["xy"][sl],0)
        u,v = np.mean(uv,0)
        val = dict(pg=meta["programme"], shot=meta["shot"], cal=int(meta["archive"]),pts=int(sel["pts"][a]),
                   label=z["labels"][sel["label"][a]], mount=meta["mount"], n=b-a, metric=int(sel["metric"][sl].sum()),
                   offset=offset,roll=roll,mad=mad,span=span,gap=ratio,stable=int(good),X=x,Y=y,u=u,v=v)
        for h in ("gain","amp","spread","colour","width"):
            val[h] = np.median(sel[h][sl])
        yield val


def pairs(turns):
    by_frame = defaultdict(dict)
    for r in turns:
        if r["stable"]:
            by_frame[(r["pg"],r["shot"],r["mount"],r["cal"],r["pts"])][r["label"]]=r
    values = defaultdict(list)
    for (pg,k,m,cal,pts),d in by_frame.items():
        for label,r in d.items():
            for other,q in d.items():
                if label>=other:continue
                values[(m,cal,label,other)].append((pg,k,pts,r["roll"],q["roll"]))
    for (m,cal,h,g),v in sorted(values.items()):
        x,y=np.array([r[3:] for r in v]).T
        yield dict(mount=m,cal=cal,first=h,second=g,n=len(v),shots=len({r[:2] for r in v}),
                   programmes=len({r[0] for r in v}) if not cal else "",first_deg=np.median(x),
                   second_deg=np.median(y),p50_deg=np.median(abs(x-y)),p90_deg=np.percentile(abs(x-y),90),
                   diff_deg=np.median(x-y))


def describe(root,index):
    source = digest(root/"sources.json")
    folder = root/"clean"
    folder.mkdir(exist_ok=True)
    ledger = root/"controls.json"
    if ledger.is_file():
        saved = read(ledger)
        require(saved["source"]==source and all(digest(root/n)==s for n,s in saved["hashes"].items()),
                "line controls changed")
        return saved
    turns,counts,hashes = [],[],{}
    for name,meta in index.items():
        z,q,sel,stats = samples(root,name,meta)
        counts.append(stats)
        if sel is None:continue
        turns.extend(segments(z,sel,meta))
        dest = folder/name
        dest.parent.mkdir(exist_ok=True)
        save_arrays(dest,**sel,labels=z["labels"],clock=z["clock"],params=z["params"])
        hashes[dest.relative_to(root).as_posix()] = digest(dest)
    for name,table in (("counts",counts),("directions",turns),("pairs",list(pairs(turns)))):
        path = root/(name+".csv")
        csv_file(path,table)
        hashes[path.name] = digest(path)
    result = dict(source=source,hashes=hashes)
    save_json(ledger,result)
    return result

def match_centres(z,tag,frame,uv,label,ids):
    """Nearest tangent station on the same marking, never selected by normal error."""
    parts=[]
    for h in np.unique(tag):
        ix=np.flatnonzero(tag==h)
        js=np.flatnonzero(label==h)
        if not len(js):continue
        # Pick the longer image coordinate within each frame. Lexicographic
        # station lookup has no residual cutoff, including on the lateral side.
        n=z["norm"][ix]
        for axis in (0,1):
            t=ix[abs(n).argmin(axis=1)==axis]
            if not len(t):continue
            x=uv[js,axis]+frame[js]*10000.
            order=np.argsort(x)
            y=z["obs"][t,axis]+z["frame"][t]*10000.
            at=np.searchsorted(x[order],y)
            around=js[order[np.clip(at[:,None]+[-1,0],0,len(js)-1)]]
            delta=uv[around]-z["obs"][t,None]
            step=np.sum(delta*z["norm"][t,None,::-1]*[1.,-1.],axis=2)
            ok=(frame[around]==z["frame"][t,None])&(abs(delta[:,:,axis])<=20.)
            along=np.where(ok,abs(step),np.inf)
            near=along.argmin(1)
            valid=np.min(along,axis=1)<=10.
            ref=around[np.arange(len(t)),near][valid]
            t=t[valid]
            if not len(t):continue
            error=np.sum((uv[ref]-z["obs"][t])*z["norm"][t],axis=1)
            parts.append(dict(tag=tag[t],id=ids[ref],idx=z["idx"][t],pts=z["pts"][t],width=z["width"][t],
                              delta=error,base=z["px"][t],gain=z["gain"][t],station=z["station"][t]))
    if parts:
        return {h:np.concatenate([p[h] for p in parts]) for h in parts[0]}


def historic(ctx,job,cfg,cal,out,index):
    """Keep the original normal bias distinct from fresh paint centre errors."""
    from . import ptz_circle_metric as mt
    root=out/"scan"
    key=root/"comparison.json"
    if key.exists():
        old=read(key)
        require(old["profiles"]==digest(root/"controls.json") and digest(root/"comparison.npz")==old["data"],
                "line comparison changed")
        return
    w=next(iter(ctx[0].values()))
    f=field(w)
    names=set(cfg["focus"]+cfg["carriers"]+cfg["transverse"]+cfg["nearby"])
    labels={k:v["label"] for k,v in f.paths.items() if v["label"] in names}
    calbase=arrays(cal/cfg["calibration"]["solution"]["path"])
    pt=np.array([labels.get(k,"") for k in calbase["paths"]])[calbase["path_codes"]]
    parts=[]
    def add(name,frame,uv,tag,row):
        path=root/"clean"/name
        if not path.exists():return
        z=arrays(path)
        pick=np.isin(frame,np.unique(z["frame"])) & np.isin(tag, list(names))
        a=match_centres(z,z["labels"][z["label"]],frame[pick],uv[pick],tag[pick],row[pick])
        if a:
            a["source"]=np.full(len(a["id"]),name)
            parts.append(a)
    for j,k in enumerate(calbase["frame_ids"]):
        use=np.flatnonzero((calbase["frame_index"]==j)&(pt!=""))
        add("archive/"+k+".npz",np.zeros(len(use),int),calbase["obs"][use],pt[use],use)
    for pg,k,m,primary,w,f,c,sha in cv.items(ctx,job):
        name=pg+"/"+k+".npz"
        require(index[name]["camera"]==sha,"changed line comparison camera")
        if not (root/"clean"/name).exists():continue
        a=mt.archived(ctx,pg,k,primary,w,f,c)
        lut=np.array([labels.get(h,"") for h in f.keys])
        valid=a["keep"]&~a["fixed"]&(a["path"]>=0)
        ids=a["path"][valid]
        add(name,a["frame"][valid],a["uv"][valid],lut[ids],a["row"][valid])
    data=mt.stacked(parts)
    save_arrays(root/"comparison.npz",**{h:data[h] for h in data.dtype.names})
    save_json(key,dict(profiles=digest(root/"controls.json"),data=digest(root/"comparison.npz")))

def reference_arcs(ctx,cfg,cal,metric,out,workers):
    """Re-read calibration exposures at fixed angles, using the reviewed mounting decisions."""
    root=out/"reference"
    root.mkdir(exist_ok=True)
    path=root/"arcs.json"
    settings=read(metric/"inputs.json")
    labels=settings["labels"]+settings["control"][1:]
    key=dict(labels=labels,inputs=digest(out/"scan"/"inputs.json"),camera=cfg["calibration"]["solution"]["sha256"])
    if path.exists():
        seen=read(path)
        require(seen["source"]==key and all(digest(root/n)==s for n,s in seen["files"].items()),"changed archive arcs")
        return
    a=cfg["calibration"]
    w=next(iter(ctx[0].values()))
    f=field(w)
    def capture(entry):
        fid,row,c,m,z0=entry
        dest=root/(fid+".npz")
        hashes={dest.name:archive_scan(cal,row,a,f,w,c,labels,dest,circles=True)}
        z=arrays(dest)
        if (z["flags"]==3).any():
            q=cv.readout(z)
            save_arrays(root/(fid+"_read.npz"),**q)
            hashes[fid+"_read.npz"]=digest(root/(fid+"_read.npz"))
            if q["used"].any():
                v=cv.clearance(f,c,z,q)
                i=v["index"]
                width=q["measurements"][q["used"],:,2].mean(1)
                line=z["label"][i]==0
                isolated=(~v["inside"])&(v["nearest"]>=np.where(line,.5*width+4.,7.))
                ok=isolated & np.isfinite(v["radius"]) & (z["radial"][i]>=.16) & (v["branch_px"]>1.25)
                save_arrays(root/(fid+"_check.npz"),**v,clean=ok,frame=fid,rig=m,source=row["programme"],
                            pts=z["pts"][i],uv=z["uv"][i],norm=z["norm"][i],label=z["labels"][z["label"][i]],
                            sector=z["sector"][i],gain=z["radial"][i],cm=v["radius"]*w["metres"]*100.,
                            px=q["centre"][q["used"]],colour=q["colour"][q["used"]])
                hashes[fid+"_check.npz"]=digest(root/(fid+"_check.npz"))
        return hashes
    files={}
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(capture,archive(cal,a)):
            files.update(result)
    save_json(path,dict(source=key,files=files))

def native_masks(ctx,job,out,index):
    """Generate missing exposure boxes locally. Never substitute the previous exposure."""
    from ..session.ptz_reconstruct import masks
    from ..review.ptz_inputs import plan, cameras, checked

    root=out/"occlusion"
    root.mkdir(exist_ok=True)
    book=root/"files.json"
    prior=read(book) if book.exists() else {}
    tasks=ctx[0]
    spec=next(iter(tasks.values()))["spec"]
    data=AssetStore(Path.cwd()).data.resolve()
    model=digest(checked(spec["person_weights"],data))
    registry=defaultdict(list)
    for w in plan(job):
        if w["programme"] not in tasks:
            registry[w["programme"]].append(w)
    result={}
    for pg,items in registry.items():
        w=items[0]
        sha=w["source_sha256"]
        path=root/(pg+".npz")
        require(path.resolve().parent==root,"mask location")
        shots={s["shot"]:dict(pts=cameras(s)[0].pts) for s in items}
        pts=np.concatenate([s["pts"] for s in shots.values()])
        require(all(index[pg+"/"+k+".npz"]["source"]==sha and
                    index[pg+"/"+k+".npz"]["exposures"]==len(s["pts"]) for k,s in shots.items())
                and (np.diff(pts)==w["step"]).all(),"native programme clock")
        if pg not in prior:
            masks(dict(w,mask=str(path),spec=spec,data=data,shots=shots))
        with np.load(path) as z:
            require(np.array_equal(pts,z["pts"]) and str(z["source_sha256"])==sha and str(z["model_sha256"])==model
                    and len(z["offsets"])==len(pts)+1 and z["offsets"][-1]==len(z["boxes"]),"missing masks")
            result[pg]=dict(sha=digest(path),source=sha,model=model,n=len(pts),empty=int((np.diff(z["offsets"])==0).sum()))
        if pg in prior:
            require(prior[pg]==result[pg],"changed native occlusion")
        else:
            prior[pg]=result[pg]
            save_json(book,prior)
            print(pg,result[pg]["n"],"native occlusions",flush=True)
    require(result==prior,"additional masks")
    return result
