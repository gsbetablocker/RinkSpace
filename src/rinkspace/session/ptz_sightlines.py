"""Joint native-clock head and curve update using source-only supplementary readings."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse

from . import ptz_motion_recovery as fit, ptz_motion_fit as model, ptz_curve_repair as curve
from . import ptz_bundle as bundle, ptz_shared_calibration as shared
from .ptz_experiment import save_arrays
from .. import ptz_storage
from ..review import ptz_sightlines as sight, ptz_ground_motion as ground, ptz_replay as replay
from ..review.ptz_quality import family
from ..review.ptz_audit import save_json
from ..review.ptz_inputs import digest, require, read


def supplement(w, k, f, c, path):
    """Retain all original rows, including both coordinates of fixed point features."""
    folder = w["destination"]
    raw = w["out"]/(k+"_final_data.npz")
    a, z = replay.arrays(raw), replay.arrays(path)
    prof = folder/"profiles"/(k+".npz")
    rp = folder/"readings"/(k+".npz")
    r = replay.arrays(rp)
    with np.load(prof) as p:
        require(p["camera"]==digest(path) and p["mask"]==w["mask_hash"] and p["field"]==w["field"]
                and p["source"]==w["source_sha256"] and p["motif"]==w["motif"]
                and r["profiles"]==digest(prof) and np.array_equal(r["pts"],c.pts), "profile binding")
        rec = r["records"]
        rec = rec[r["confirmed"][rec[:,3].astype(int)]]
        x = p["sites"][rec[:,0].astype(int)]
    require(a["keep"].all() and np.array_equal(a["pts"],c.pts[a["frame"]])
            and z["data_sha256"]==digest(raw), "original source rows changed")
    ii, pid, kind = x[:,:3].astype(int).T
    fam = np.array([family(w["materials"],p["label"],p["layer"]) for p in f.paths.values()])
    more = dict(path=pid,frame=ii,station=x[:,3],uv=x[:,4:6]+rec[:,1:2]*x[:,6:8],
                normal=x[:,6:8],fixed=np.zeros(len(x),bool),keep=np.ones(len(x),bool),
                pts=c.pts[ii],family=fam[pid],weight=np.ones(len(x)))
    a.update(normal=z["normal"],station=z["station"])
    data = {key:np.concatenate((a[key],val)) for key,val in more.items()}
    for key in ("trim_inferred","ring_ambiguous","patch_ambiguous"):
        if key in a:
            data[key] = np.r_[a[key],np.zeros(len(x),bool)]
    data.update(raw_sha256=digest(raw), readings_sha256=digest(rp), camera_sha256=digest(path),
                origin=np.r_[np.full(len(a["frame"]),-1,np.int8),kind.astype(np.int8)],
                original=len(a["frame"]),site=rec[:,0].astype(int),strength=rec[:,2],direction=x[:,6:8])
    return data


def move(c, step, metres):
    # milliradians about the optical axis and centimetres in world coordinates
    x = np.zeros(len(bundle.PARAMS))
    x[0],x[1:4] = step[0]*.001, step[1:4]*.01/metres
    return replace(c,rig=bundle.mount(c.rig,x)) if np.any(step) else c


def linearize(w,k):
    cv2.setNumThreads(1)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    root = w["destination"]
    c, path = ground.original(w,k)
    data = root/"observations"/(k+".npz")
    a = supplement(w,k,f,c,path)
    xyz,t = shared.stations(f,a["path"],a["station"])
    ii = a["frame"]
    p = c.project(f.core,ii,xyz,jac=True)
    require(not p["status"].any(),"source projection")
    tangent = np.einsum("nij,nj->ni",p["jacobian_xyz"],t)
    normal = tangent[:,::-1]*[-1.,1.]/np.linalg.norm(tangent,axis=1)[:,None]
    a["normal"] = normal
    save_arrays(data,**a)
    # Each contour contributes one normal equation, a corner contributes an x,y pair.
    fixed = a["fixed"]
    ids = np.r_[np.arange(len(ii)),np.flatnonzero(fixed)]
    n = normal[ids].copy()
    n[fixed.nonzero()[0]] = [1.,0.]
    n[len(ii):] = [0.,1.]
    def dot(arr):
        return np.einsum("ij,ij...->i...",n,arr[ids])
    target = dot(a["uv"]-p["uv"])
    _,local = curve.measured_frame(c,f,ii,xyz)
    roll = move(c,np.array([.01,0.,0.,0.]),w["metres"]).project(f.core,ii,xyz)
    require(not roll["status"].any(), "roll projection")
    head = np.c_[dot(roll["uv"]-p["uv"])*100.,-dot(p["jacobian_xyz"])*.01/w["metres"]]
    times = c.time[ii]+c.rig[37]*(p["uv"][:,1]/1079.-.5)
    save_arrays(root/"linear"/(k+".npz"), obs=digest(data),ids=ids,frame=ii[ids],times=times[ids],
                origin=a["origin"][ids],family=a["family"][ids],wt=a["weight"][ids],
                b=target,J=dot(local),R=head,n=n)
    return k,len(ii),len(ii)-int(a["original"]),np.percentile(abs(target),95)


def jobs(w,workers,fn):
    with ProcessPoolExecutor(workers) as pool:
        todo = sorted(w["shots"],key=lambda k:-len(w["shots"][k]["pts"]))
        tasks = [pool.submit(fn,w,k) for k in todo]
        result = {}
        for task in as_completed(tasks):
            item = task.result()
            print(*item,flush=True)
            result[item[0]] = item[1:]
    return result

def image_steps(idx,pairs,n):
    """Fit image similarities to masked, bidirectional matches without using PTZ."""
    table = np.zeros((n-1,6))
    table[:,:4] = np.nan
    mid = np.array([959.5,539.5])
    order = np.argsort(idx,kind="stable")
    for j,ix in enumerate(np.split(order,np.cumsum(np.bincount(idx,minlength=n-1))[:-1])):
        if len(ix)<12:
            continue
        a = pairs[ix,:4].copy()
        A,mask = cv2.estimateAffinePartial2D(a[:,:2].copy(),a[:,2:].copy(),ransacReprojThreshold=2.25)
        if A is None:
            continue
        q = a[mask.ravel()>0]
        cells = np.unique(q[:,0]//320+6*(q[:,1]//270))
        table[j] = np.r_[A@np.r_[mid,1.]-mid,(A[:,0]-[1.,0.])*960.,len(q),len(cells)]
    return table


def trace(w,k,c):
    tr = replay.arrays(Path(w["track_dir"])/(k+".npz"))
    require(np.array_equal(tr["pts"],c.pts) and tr["source"]==w["source_sha256"]
            and tr["mask"]==w["mask_hash"],"unmatched image tracks")
    return tr


def cadence(w,k):
    from ..review import ptz_exposure_clock as clock
    c,_ = ground.original(w,k)
    tr = trace(w,k,c)
    tab = image_steps(*fit.consensus(tr),len(c.pts))
    period = w["step"]*w["tb"][0]/w["tb"][1]
    stride = np.diff(c.time)/period
    flags = clock.classify(tab,stride)
    large = curve.departures(c,source_stride=stride)[0]
    change = np.zeros(len(tab),int)
    estimates = {}
    for i in np.flatnonzero(flags.surge&large):
        m,rat = clock.multiplier(tab,i,flags.ratio[i])
        estimates[int(c.pts[i])] = float(np.round(rat,3))
        if (0<i<len(tab)-1 and abs(m-rat)<.30 and np.linalg.norm(flags.ref[i])>3.
                and (tab[[i-1,i,i+1],4:] >= [20,3]).all()):
            change[i] = m-1
    save_arrays(w["destination"]/"clocks"/(k+".npz"),pts=c.pts,velocity=tab,reference=flags.ref,
                changes=change,ratio=flags.ratio,surge=flags.surge,held=flags.held,possible=large)
    return k,estimates,int(change.sum()),int(flags.held.sum())


def clock_scan(w,workers):
    (w["destination"]/"clocks").mkdir(exist_ok=True)
    jobs(w,workers,cadence)

def coherent_edges(j):
    """Persistent horizontal print residuals give position where parallel rails cannot."""
    from scipy.ndimage import median_filter,maximum_filter1d
    ix = j["frame"]
    active = (j["origin"]<0)&(j["family"]==5)&(abs(j["n"][:,0])>.82)
    signed = j["b"]*np.sign(j["n"][:,0])
    val,count = replay.medians(ix[active],signed[active],1+ix.max())
    agree = active & (abs(val[ix]-signed)<3.5)
    votes = np.bincount(ix[agree],minlength=len(val))
    strong = (votes>=6)&(votes>=.65*count)
    alarm = median_filter(np.where(strong,abs(val),0.),size=5)>7.
    support = strong & (abs(val)>5.) & (maximum_filter1d(alarm,size=9)>0)
    return agree&support[ix],alarm


def flow_block(w,k):
    """Use all valid tracks for PTZ velocity. Keep two-exposure template tests separate."""
    from scipy.ndimage import maximum_filter1d,gaussian_filter1d
    cv2.setNumThreads(1)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    c,_ = ground.original(w,k)
    base,mag,_ = model.chart(c)
    folder = w["destination"]
    idx,pairs = fit.consensus(trace(w,k,c))
    j = replay.arrays(folder/"linear"/(k+".npz"))
    _,alarm = coherent_edges(j)
    risk = np.zeros(len(c.pts))
    risk[:len(alarm)] = alarm
    med,_ = fit.flow_summary(f,c,idx,pairs)
    risk[:-1] = np.maximum(risk[:-1],(med>1.45)&np.isfinite(med))
    boost = gaussian_filter1d(maximum_filter1d(risk,25),5)
    rate = 1.+boost[:-1]*23.
    H,g = fit.motion_equations(f,c,base,mag,idx,pairs,rate)
    H = H.tocsr()
    save_arrays(folder/"linear"/(k+"_links.npz"),data=H.data,indices=H.indices,
                indptr=H.indptr,g=g,boost=boost,rate=rate,flow=med)
    return k,int(alarm.sum()),int((boost>.5).sum()),len(idx)


def prepare(w,workers):
    for sub in ("observations","linear"):
        (w["destination"]/sub).mkdir(parents=True,exist_ok=True)
    jobs(w,workers,linearize)

def design(base,mag,times,jac):
    basis = curve.spline_basis(base,times).tocsr()
    require(np.all(np.diff(basis.indptr)==4), "unexpected spline basis")
    col = (basis.indices[:,None]*3+np.arange(3)).ravel()
    v = (basis.data[:,None]*np.repeat(jac,4,axis=0)).ravel()/mag.ravel()[col]
    return sparse.csr_matrix((v,col,basis.indptr*3),shape=(len(times),mag.size))


def smooth(n,first,second,anchor):
    eye = sparse.eye(n,format="csr")
    d = eye[1:]-eye[:-1]
    dd = d[1:]-d[:-1]
    return sparse.kron(first*(d.T@d)+second*(dd.T@dd)+anchor*eye,sparse.eye(3),format="csc")


def weights(j, rates):
    cat, i, y = j["origin"],j["frame"],j["b"]
    wt = np.zeros(len(i))
    for label,rate in zip((-1,0,1,2),rates):
        sel = cat==label
        index = i[sel]
        if label==-1:
            # Limit single moving, mismatched features without excluding original constraints.
            mass = (.45+.55*np.sqrt(j["wt"][sel]))/np.hypot(1.,y[sel]/6.)
            floor = 28.
        else:
            mass = np.ones(len(index))
            floor = (12.,25.,26.)[label]
        wt[sel] = rate*mass/np.maximum(floor,np.bincount(index,mass)[index])
    require((wt>0).all(),"unweighted source constraint")
    return wt


def eliminate(A,R,wt,b,regular,flow_gradient):
    """Remove per-shot spline corrections before pooling the static camera across cuts."""
    WA = A.T.multiply(wt).tocsr()
    rhs = np.column_stack([b,R])
    rhs[:,1:] *= -1.
    normal = WA@rhs
    normal[:,0] -= flow_gradient
    linear = sparse.linalg.spsolve((WA@A+regular).tocsc(),normal)
    residual = rhs-A@linear
    return R.T@(wt[:,None]*residual),linear


def systems(w,k):
    params = w["rates"]
    c,_ = ground.original(w,k)
    base,mag,_ = model.chart(c)
    folder = w["destination"]
    j = replay.arrays(folder/"linear"/(k+".npz"))
    require(j["obs"]==digest(folder/"observations"/(k+".npz")),"measurement binding")
    A = design(base,mag,j["times"],j["J"])
    j["b"] = j["b"]-optical_shift(w,k,j)
    wt = weights(j,params["materials"])
    b = j["b"]*np.where(j["origin"]<0,params["old"],1.)
    # Sensitive ice residuals can dominate the backprojected position at
    # shallow incidence. Give these a separate metric cost on the original rows.
    ice = (j["origin"]<0)&np.isin(j["family"],(0,1,2,6))
    scale = 10./np.maximum(.04,np.linalg.norm(j["R"][ice,1:3],axis=1))
    wt[ice] *= 1.+params["metric"]*np.minimum(3.,(scale/70.)**2)
    links = replay.arrays(folder/"linear"/(k+"_links.npz"))
    H = sparse.csr_matrix((links["data"],links["indices"],links["indptr"]),shape=(mag.size,mag.size))
    active,_ = coherent_edges(j)
    idx = j["frame"][active]
    if len(idx):
        wt[active] += params["coherent"]/np.bincount(idx)[idx]
        b[active] = j["b"][active]
    reg = smooth(len(mag),*params["penalty"])+H*params["flow"]
    mat,sol = eliminate(A,j["R"],wt,b,reg,links["g"]*params["flow"])
    save_arrays(folder/"linear"/(k+"_system.npz"),delta=sol,matrix=mat)
    return k,round(float(np.max(abs(sol[:,0]))),2)


def solve(w,workers,rates):
    paint_model(w)
    w = dict(optics(w),rates=rates)
    jobs(w,workers,systems)
    steps = {}
    root = w["destination"]
    for mount in sorted({s["mount"] for s in w["shots"].values()}):
        keys = [k for k in w["shots"] if w["shots"][k]["mount"]==mount]
        blocks = [replay.arrays(root/"linear"/(k+"_system.npz")) for k in keys]
        h = np.sum([u["matrix"] for u in blocks],axis=0)
        R = -h[:,1:]+np.diag(rates["prior"])
        step = np.linalg.solve(R,h[:,0])
        step /= max(1.,np.max(abs(step)/rates["limit"]))
        print(mount,step.round(4),flush=True)
        steps[mount] = step.tolist()
        for k,sys in zip(keys,blocks):
            delta = sys["delta"]@np.r_[1.,step]
            save_arrays(root/"linear"/(k+"_delta.npz"),step=step,delta=delta)
    save_json(root/"adjustments.json",dict(steps=steps,settings=rates,reference=w["ref_sha"]))


def changed(w,k,c):
    steps = replay.arrays(w["destination"]/"linear"/(k+"_delta.npz"))
    new = model.apply(c,*model.chart(c),steps["delta"])
    return move(new,steps["step"],w["metres"])

def optical_basis(s):
    g = 2.*np.asarray(s)-1.
    return np.column_stack((np.ones(len(g)),g,g*g))


def paint_model(w):
    """Estimate one apparent line profile per physical line from the whole programme.

    This is a nuisance model for paint, never a change to the contact plane.
    Cross-shot corroboration is required. Clamp extrapolation at the actual
    coverage of direct readings. The fit itself retains all original rows.
    """
    root = w["destination"]
    f = fit.field(w)
    models = {}
    sample = {}
    source = [pid for pid,kind in sight.paths(f,w["motif"]) if kind==sight.PAINT]
    for shot,k in enumerate(w["shots"]):
        j = replay.arrays(root/"linear"/(k+".npz"))
        with np.load(root/"observations"/(k+".npz")) as z:
            p,s = z["path"][j["ids"]],z["station"][j["ids"]]
        for pid in source:
            t = p==pid
            if not t.any():
                continue
            sample.setdefault(pid,[]).append(np.c_[np.full(t.sum(),shot),j["frame"][t],
                                                  s[t],j["origin"][t],j["b"][t],j["R"][t,3]])
    for pid,blocks in sample.items():
        shot,i,s,org,b,slope = np.vstack(blocks).T
        confirmed = org==sight.PAINT
        if len(np.unique(shot[confirmed]))<2 or np.ptp(s[confirmed])<.4:
            continue
        lo,hi = np.percentile(s[confirmed],[.5,99.5])
        _,index,count = np.unique(np.c_[shot,i],axis=0,return_inverse=True,return_counts=True)
        base = np.where(confirmed,1.,.5)/np.maximum(15,count[index.ravel()])
        X = optical_basis(s.clip(lo,hi))*slope[:,None]
        beta = np.zeros(3)
        for _ in range(10):
            wt = base/np.hypot(1.,(b-X@beta)/2.5)
            beta = np.linalg.solve(X.T@(X*wt[:,None])+7.*np.eye(3),X.T@(wt*b))
        depth = np.clip(optical_basis(s.clip(lo,hi))@beta,-4.,4.)
        gain = {}
        for part in np.unique(shot[confirmed]):
            t = (shot==part)&confirmed
            gain[list(w["shots"])[int(part)]] = [float(np.median(abs(u[t]))) for u in (b,b-depth*slope)]
        if sum(a>v+.5 for a,v in gain.values())>=2 and np.sum(base*abs(b-depth*slope))<.7*np.sum(base*abs(b)):
            models[f.keys[pid]] = dict(coeff_cm=beta.tolist(),coverage=[float(lo),float(hi)],
                                       median_comparison=gain)
    report = dict(field=w["field"], reference=w["ref_sha"],paint=models,lip=lip_model(w))
    save_json(root/"paint.json",report)
    return models

def lip_basis(s,period,centres,width):
    gap = abs(s[:,None]-np.asarray(centres))
    return np.exp(-.5*(np.minimum(gap,period-gap)/width)**2)


def lip_model(w):
    """Fit an ice-facing edge offset in world coordinates along the closed rail.

    The blue lip and the advertising face have different silhouettes. The
    spline is shared by every view, including front views of the same section.
    No unsupported section or second copy is fitted on an individual shot.
    """
    root = w["destination"]
    f = fit.field(w)
    blocks = []
    key = next(f.keys[p] for p,kind in sight.paths(f,w["motif"]) if kind==sight.RAIL)
    width = 2.2/w["metres"]
    for shot,k in enumerate(w["shots"]):
        j = replay.arrays(root/"linear"/(k+".npz"))
        with np.load(root/"observations"/(k+".npz")) as a:
            t = a["path"][j["ids"]]==f.ids[key]
            s = a["station"][j["ids"][t]]
        if not t.any():
            continue
        xy,tangent = f.at(key,s)
        direction = sight.inward(xy[:,:2],tangent[:,:2])
        slope = -np.sum(direction*j["R"][t,1:3],axis=1)
        blocks.append(np.c_[np.full(len(s),shot),j["frame"][t],s,j["origin"][t],j["b"][t],slope])
    if not blocks:
        return {}
    shot,i,s,org,b,slope = np.vstack(blocks).T
    direct = org==sight.RAIL
    if len(np.unique(shot[direct]))<2:
        return {}
    grid = np.arange(0.,f.period,width)
    live = np.any(lip_basis(s[direct],f.period,grid,width)>.4,axis=0)
    grid = grid[live]
    near = np.any(lip_basis(s,f.period,grid,width)>.001,axis=1)
    shot,i,s,org,b,slope = (v[near] for v in (shot,i,s,org,b,slope))
    direct = org==sight.RAIL
    _,ix,cnt = np.unique(np.c_[shot,i],axis=0,return_inverse=True,return_counts=True)
    base = 1./np.maximum(12,cnt[ix.ravel()])
    B = lip_basis(s,f.period,grid,width)
    A = B*slope[:,None]
    params = np.zeros(len(grid))
    for _ in range(12):
        wt = base/np.hypot(1.,(b-A@params)/3.)
        params = np.linalg.solve(A.T@(wt[:,None]*A)+np.eye(len(grid))*1.5,A.T@(wt*b))
    shift = slope*np.clip(B@params,0.,4.)
    if np.sum(base*abs(b-shift))>=.70*np.sum(base*abs(b)):
        return {}
    return {key:dict(centres=grid.tolist(),width=width,coeff_cm=params.tolist(),
                median_px=[float(np.median(abs(v[direct]))) for v in (b,b-shift)])}


def optics(w):
    data = read(w["destination"]/"paint.json")
    require(data["field"]==w["field"] and data["reference"]==w["ref_sha"],"unbound optical observations")
    return dict(w,goal_optics=data["paint"],lip_optics=data["lip"],house_optics=data.get("houses_cm",{}))


def optical_shift(w,k,j):
    result = np.zeros(len(j["ids"]))
    if w.get("goal_optics") or w.get("lip_optics"):
        f = fit.field(dict(w,goal_optics={},lip_optics={}))
        with np.load(w["destination"]/"observations"/(k+".npz")) as a:
            p,s = a["path"][j["ids"]],a["station"][j["ids"]]
        for key,row in w["goal_optics"].items():
            t = p==f.ids[key]
            x = optical_basis(np.clip(s[t],*row["coverage"]))
            result[t] = j["R"][t,3]*np.clip(x@row["coeff_cm"],-4.,4.)
        for key,row in w["lip_optics"].items():
            t = p==f.ids[key]
            xy,tangent = f.at(key,s[t])
            direction = sight.inward(xy[:,:2],tangent[:,:2])
            slope = -np.sum(direction*j["R"][t,1:3],axis=1)
            x = lip_basis(s[t],f.period,row["centres"],row["width"])
            result[t] = slope*np.clip(x@row["coeff_cm"],0.,4.)
    return result

def motion_check(f,c,tr):
    ix,uv = fit.consensus(tr)
    lk,_,links,_,_ = ground.intervals(f,c,ix,uv,1,12)
    two = tr["double"]
    match,_,count,_,_ = ground.intervals(f,c,two[:,0].astype(int),two[:,1:],2,4)
    return dict(flow_median=lk,flow_n=links,template=match,template_n=count)


def curve_check(f,c):
    """Check continuous motion, including extrema inside every shutter interval."""
    t = c.time
    times = t[:-1,None]+np.diff(t)[:,None]*np.linspace(0.,1.,17)
    pose = c.pose(f.core,times.ravel())
    rot = pose["rotation"]
    require(not pose["status"].any() and np.isfinite(rot).all() and
            np.max(abs(rot@rot.transpose(0,2,1)-np.eye(3)))<1.e-6 and
            np.min(np.linalg.det(rot))>.999999 and np.min(pose["fx"])>0. and
            np.min(pose["fy"])>0. and np.min(pose["centre"][:,2])>0.,"non-physical pose")
    curve_values = np.column_stack([pose[k] for k in ("pan","tilt","log_f")]).reshape(len(t)-1,17,3)
    speed = np.diff(curve_values,axis=1)*16/np.diff(t)[:,None,None]
    accel = np.diff(speed,axis=1)*16/np.diff(t)[:,None,None]
    bound = curve.intervals(c)
    return dict(rates=np.max(abs(speed),axis=1),accel=np.max(abs(accel),axis=1),
                side=bound["side_bound"],bend=bound["sampled"],reverse=bound["reverse_bound"])


def details(a,z,c):
    frame = a["frame"]
    n = len(c.pts)
    groups = np.c_[np.isin(a["family"],[0,1,2,6]),np.isin(a["family"],[3,4]),
                   a["family"]==5,a["family"]==7]
    require(np.all(groups.sum(1)==1),"unknown material")
    layers = np.stack([np.bincount(frame[u],minlength=n) for u in groups.T],axis=1)
    counts = layers.sum(axis=1)
    runs = np.split(np.argsort(frame,kind="stable"),np.cumsum(counts)[:-1])
    def pct(err):
        return np.array([np.percentile(abs(err[g]),95) if len(g) else np.nan for g in runs])
    a["normal"] = z["normal"]
    return dict(pts=c.pts,count=counts,layers=layers,p95=pct(z["err"]),ratio=replay.information(a,c.pts))


def timed(w,k,c):
    from .ptz_exposure_clock import retime
    src = replay.arrays(w["destination"]/"clocks"/(k+".npz"))
    require(np.array_equal(src["pts"],c.pts),"exposure clock mismatch")
    adjustment = src["changes"]
    period = w["step"]*w["tb"][0]/w["tb"][1]
    return retime(c,adjustment,period),adjustment


def evaluate(w,k):
    cv2.setNumThreads(1)
    root = w["destination"]
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    old,path = ground.original(w,k)
    src = root/"observations"/(k+".npz")
    a = replay.arrays(src)
    require(a["camera_sha256"]==digest(path) and a["raw_sha256"]==digest(w["out"]/(k+"_final_data.npz"))
            and a["readings_sha256"]==digest(root/"readings"/(k+".npz"))
            and not fit.house_centers(f)[a["path"]].any(),"source changed or centre included")
    tr = trace(w,k,old)
    candidate = changed(w,k,old)
    c,gaps = timed(w,k,candidate)
    old_result = replay.arrays(path)
    c = refine(w,k,c,a,old_result,tr,gaps)
    return store_review(w,k,f,old,path,a,src,tr,c,gaps,old_result)


def store_review(w,k,f,old,path,a,src,tr,c,gaps,old_result):
    from .ptz_ground_fit import ice_scale
    root = w["destination"]
    original = int(a["original"])
    result = fit.station_replay(f,a,c,a["station"])
    mid = ground.projection_checks(w,f,c,a,result)
    dyn = motion_check(f,c,tr)
    review = details(a,result,c)
    physical = curve_check(f,c)
    old_physical = curve_check(f,old)
    stats = dict(old_bend=old_physical["bend"],old_accel=old_physical["accel"],
                 old_rates=old_physical["rates"],old_reverse=old_physical["reverse"])
    mm = ice_scale(f,c,a,result,w["metres"])
    ice = np.isfinite(mm)&(a["origin"]<0)
    ice_mm,_ = replay.medians(a["frame"][ice],abs(result["err"][ice]*mm[ice]),len(c.pts))
    prior = abs(old_result["err"][:original])
    err = abs(result["err"][:original])
    file = root/"solution"/(k+".npz")
    save_arrays(file,pts=c.pts,time=c.time,ctrl=c.ctrl,first=c.first,dt=c.dt,rig=c.rig,
                data_sha256=digest(src),parent_camera=digest(path),optics=digest(root/"paint.json"),
                flow_links=dyn["flow_n"][:-1],**result)
    sha = digest(file)
    save_arrays(root/"review"/(k+".npz"),camera_sha256=sha,fx=c.pose(f.core,c.time)["fx"],gaps=gaps,
                mid=mid,ice_mm=ice_mm,**dyn,**physical,**stats,**review)
    save_json(root/"evidence"/k/"verified.json",dict(summary=dict(camera=sha,old=digest(path),
              source_rows=original,extra=len(a["frame"])-original,data=digest(src),
              review=digest(root/"review"/(k+".npz")),held_out=0)))
    return (k,int((err>=4).sum()-(prior>=4).sum()),round(float(np.nanmax(review["p95"])),2),
            round(float(np.nanmax(dyn["flow_median"])),2),int((dyn["template"]>=3).sum()),
            round(float(max(physical["bend"])),2))


def verify(w,workers):
    root = w["destination"]
    for k in w["shots"]:
        (root/"evidence"/k).mkdir(exist_ok=True,parents=True)
    for sub in ("solution","review","export"):
        (root/sub).mkdir(exist_ok=True)
    jobs(optics(w),workers,evaluate)

def refine(w,k,c,a,old_result,tr,gaps):
    """Refit weak intervals on the inferred exposure clock, bounding collateral drift."""
    from scipy.ndimage import maximum_filter1d
    f = fit.field(w)
    idx,pairs = fit.consensus(tr)
    basis = replace(c,ctrl=c.ctrl.copy())
    focal = np.exp(curve.tidy_padding(c).ctrl[:,2])
    mag = np.c_[focal,focal,np.full(len(focal),960.)]
    ix = a["frame"]
    history = old_result["err"]
    # Re-evaluate true material residuals at their original stations, not
    # at newly selected convenient pixels. Exclude the supplemental readings
    # only from the old-vs-new deterioration test.
    j = replay.arrays(w["destination"]/"linear"/(k+".npz"))
    ids = j["ids"]
    t = c.time[ix]+c.rig[37]*(a["uv"][:,1]/1079.-.5)
    A = design(basis,mag,t[ids],j["J"])
    wt = weights(j,[1.,.38,.16,.34])
    H = smooth(len(focal),2.,4.,.035)
    med,_ = fit.flow_summary(f,c,idx,pairs)
    bad = np.maximum(np.nan_to_num(med,nan=0.)>1.20,gaps>0)
    coherent,alarm = coherent_edges(j)
    conflict = np.zeros(len(c.pts),bool)
    conflict[:len(alarm)] = maximum_filter1d(alarm,size=61)
    focus = maximum_filter1d(bad,size=11)|conflict[:-1]
    if focus.any():
        take = focus[idx]
        P,y = fit.motion_equations(f,c,basis,mag,idx[take],pairs[take],
                                   np.where(bad|conflict[:-1],18.,6.))
        H = H+P
    else:
        y = np.zeros(mag.size)
    current = fit.station_replay(f,a,c,a["station"])
    # Corner constraints have two axes. The signed contour component follows
    # the current projection normal; orientation is unchanged by small corrections.
    b = np.einsum("ni,ni->n",current["duv"][ids],j["n"])
    bound = np.zeros(len(ids))
    old = (j["origin"]<0)
    before = abs(history[ids[old]])
    bound[old] = np.maximum(3.7,before+.85)
    ice = old & np.isin(j["family"],(0,1,2,6))
    ice_scale = 10./np.maximum(.04,np.linalg.norm(j["R"][ice,1:3],axis=1))
    wt[ice] *= 1.65+np.minimum(3.,(ice_scale/85.)**2)
    bound[ice] = np.minimum(bound[ice],abs(history[ids[ice]])+.45+30./ice_scale)
    wt[coherent] += .04
    trusted = old.copy()
    trusted[old] = before<4.
    reg = H+A.T.multiply(wt)@A
    error = b.copy()
    # Add one-sided quadratic penalties for new outliers. Preserve signed
    # residuals for these rows instead of pushing everything towards zero.
    for _ in range(3):
        off = abs(error)-bound
        active = (trusted|(old&~conflict[j["frame"]]))&(off>.1)
        x = A[active]
        extra = np.minimum(8.,off[active]**2)*(.015+wt[active])
        extra[conflict[j["frame"][active]]] *= .25
        rhs = error[active]-np.sign(error[active])*bound[active]
        delta = sparse.linalg.spsolve((reg+x.T.multiply(extra)@x).tocsc(),
                                       -y+x.T@(extra*(rhs+b[active]-error[active])))
        error = b-A@delta
    require(np.isfinite(delta).all(),"invalid bounded PTZ update")
    return replace(c,ctrl=c.ctrl+delta.reshape(-1,3)/mag)

def checked_packet(w,k):
    root = w["destination"]
    file = root/"solution"/(k+".npz")
    summary = read(root/"evidence"/k/"verified.json")["summary"]
    data = root/"observations"/(k+".npz")
    require(summary["camera"]==digest(file) and summary["review"]==digest(root/"review"/(k+".npz"))
            and summary["data"]==digest(data),"review binding")
    with np.load(file) as z:
        require(z["data_sha256"]==summary["data"] and z["optics"]==digest(root/"paint.json")
                and z["parent_camera"]==digest(w["frozen"]/"solution"/(k+".npz")),"solution inputs")
    return replay.arrays(data),None,fit.replace_camera(file)


def export(w):
    import json
    root = w["destination"]
    info = read(w["frozen"]/"summary.json")
    pack = replay.arrays(w["frozen"]/"export/camera.npz")
    require(set(pack["shot_ids"])==set(w["shots"]),"incomplete camera scope")
    installations = {}
    totals = dict(frames=0,intervals=0,observations=0,additional=0,gap_intervals=0)
    selected = {}
    for k,job in w["shots"].items():
        a,_,c = checked_packet(w,k)
        require(np.array_equal(pack[k+"_pts"],c.pts) and np.array_equal(c.pts,job["pts"])
                and np.array_equal(a["pts"],c.pts[a["frame"]]),"output clock changed")
        require(np.array_equal(installations.setdefault(job["mount"],c.rig),c.rig),
                "mount differs between shots")
        for key,attr in (("controls","ctrl"),("first","first"),("dt","dt"),("times","time"),("rig","rig")):
            pack[k+"_"+key] = getattr(c,attr)
        selected[k] = digest(root/"solution"/(k+".npz"))
        with np.load(root/"review"/(k+".npz")) as r:
            pack[k+"_sensor_stride"] = 1+r["gaps"]
            totals["gap_intervals"] += int(np.count_nonzero(r["gaps"]))
        totals["frames"] += len(c.pts)
        totals["intervals"] += len(c.pts)-1
        totals["observations"] += int(a["original"])
        totals["additional"] += len(a["frame"])-int(a["original"])
    # Preserve the physical scene and store the measured contour model explicitly.
    pack["sightlines_json"] = json.dumps(read(root/"paint.json"),sort_keys=True)
    file = root/"export"/"camera.npz"
    save_arrays(file,**pack)
    with np.load(file) as other:
        require(all(np.array_equal(other[key],v,equal_nan=True) if other[key].dtype.kind=="f"
                    else np.array_equal(other[key],v) for key,v in pack.items()),"camera round trip")
    for k in w["shots"]:
        ground.original(dict(w,frozen=root),k)
    save_json(root/"summary.json",dict(programme=info["programme"],totals=totals,
        baseline=w["ref_sha"],camera=digest(file),field=w["field"],source=w["source_sha256"],
        held_out=0,shots=len(selected),solution=selected,field_optics=digest(root/"paint.json"),
        reference=w["frozen"].name,trial=root.name,solver=digest(Path(__file__)),
        detector=digest(Path(sight.__file__)),tracks=w["track_dir"]))
    print(totals,flush=True)


def render_part(w,k):
    from ..review import ptz_reconstruction as overlay
    root = w["destination"]
    data = checked_packet(w,k)
    sig = dict(camera=digest(root/"solution"/(k+".npz")),review=digest(root/"review"/(k+".npz")),
               renderer=digest(Path(overlay.__file__)),source=w["source_sha256"],
               optics=digest(root/"paint.json"))
    path = root/"review"/(k+"_overlay.mp4")
    proof = root/"evidence"/k/"movie.json"
    if not (path.exists() and proof.exists() and read(proof)==dict(sig,sha256=digest(path))):
        if w.get("reuse_overlays"):
            parent = unchanged_overlay(w,k,sig)
            if parent is not None:
                save_json(proof,dict(sig,sha256=digest(parent),reused=str(parent)))
                return parent
        overlay.encode_shot(w,k,verified_packet=data)
        save_json(proof,dict(sig,sha256=digest(path)))
    return path


def unchanged_overlay(w,k,sig):
    """Reuse a verified source chunk only when every displayed quantity is unchanged."""
    root,parent = w["destination"],w["frozen"]
    movie = parent/"review"/(k+"_overlay.mp4")
    proof = parent/"evidence"/k/"movie.json"
    name = k+".npz"
    if not movie.is_file() or not proof.is_file():
        return None
    before = read(proof)
    if (before["source"]!=sig["source"] or before["renderer"]!=sig["renderer"]
            or before["camera"]!=digest(parent/"solution"/name)
            or before["review"]!=digest(parent/"review"/name)
            or before["optics"]!=digest(parent/"paint.json")
            or digest(root/"observations"/name)!=digest(parent/"observations"/name)):
        return None
    if dict(read(parent/"paint.json"),reference=w["ref_sha"])!=read(root/"paint.json"):
        return None
    for sub in ("solution","review"):
        with np.load(root/sub/name) as current, np.load(parent/sub/name) as old:
            for key in current.files:
                if key.startswith("old_") or key in ("optics","camera_sha256","parent_camera","data_sha256"):
                    continue
                if key not in old or not np.array_equal(current[key],old[key],equal_nan=True):
                    return None
    return movie if digest(movie)==before["sha256"] else None


def video(w,workers):
    from ..review import ptz_reconstruction as overlay
    root = w["destination"]
    info = read(root/"summary.json")
    require(info["camera"]==digest(root/"export/camera.npz") and info["baseline"]==w["ref_sha"]
            and info["field_optics"]==digest(root/"paint.json") and info["source"]==w["source_sha256"]
            and all(info["solution"][k]==digest(root/"solution"/(k+".npz")) for k in w["shots"]),
            "camera changed after export")
    w = dict(optics(w),solution=root/"solution",review_dir=root/"review")
    with ProcessPoolExecutor(min(workers,3)) as pool:
        tasks = {k:pool.submit(render_part,w,k) for k in sorted(w["shots"],key=lambda k:-len(w["shots"][k]["pts"]))}
        files = [tasks[k].result() for k in w["shots"]]
    overlay.join_video(w,files)
    manifest = root/"review"/"projection.json"
    save_json(manifest,dict(read(manifest),camera=info["camera"],optics=info["field_optics"]))

DEFAULT_RATES = dict(materials=[1.,.36,.18,.36],old=.92,penalty=[2.,11.,.0007],
                     prior=[250.,1050.,1050.,1050.],limit=[1.,3.,3.,3.],
                     coherent=.5,flow=.8,metric=1.6)


def run(args):
    w = sight.setup(args.job.resolve(),args.output,args.sightline_reference,args.trial_id,
                    args.sightline_motif,programme=args.programme,
                    refined=args.stage.startswith(("sightlines-balance","sightlines-contact")))
    root = w["destination"]
    workers = args.workers
    require(workers>0,"invalid worker count")
    if args.stage=="sightlines-scan":
        sight.capture(w,workers)
        (root/"readings").mkdir(exist_ok=True)
        with ProcessPoolExecutor(workers) as pool:
            for result in pool.map(sight.observations,[root]*len(w["shots"]),w["shots"]):
                print(*result,flush=True)
        clock_scan(w,workers)
    elif args.stage=="sightlines-fit":
        prepare(w,workers)
        jobs(w,workers,flow_block)
        solve(w,workers,DEFAULT_RATES)
    elif args.stage=="sightlines-verify":
        verify(w,workers)
        export(w)
        sight.audit(w)
    elif args.stage=="sightlines-balance":
        require(args.ring_houses and args.sightline_panels and args.mount in
                {job["mount"] for job in w["shots"].values()}, "specify houses, panels and mount")
        parent = read(w["frozen"]/"paint.json")
        require(not parent.get("houses_cm"), "balance from the original sightline replay")
        w.update(goal_optics=parent["paint"],lip_optics=parent["lip"],houses=args.ring_houses,
                 panels=args.sightline_panels,readout_mount=args.mount,balance_dir=root/"balance")
        w["balance_dir"].mkdir(exist_ok=True,parents=True)
        jobs(w,workers,sight.balance_scan)
        calibrate_bands(w)
        candidates(w,workers,"joint")
        verify_balance(w,workers,"joint")
        balance_report(w)
    elif args.stage=="sightlines-contact":
        require(args.ground_refit and set(args.ground_refit)<=set(w["shots"]) and args.contact_lines,
                "specify cut entries and bracketing markings")
        w.update(contact_shots=args.ground_refit,stripes=args.contact_lines)
        verify_balance(w,workers,"contact")
        sight.audit(optics(w),refined=True)
    elif args.stage in ("sightlines-video","sightlines-balance-video","sightlines-contact-video"):
        video(dict(w,reuse_overlays=args.stage=="sightlines-contact-video"),workers)
    else:
        raise ValueError(args.stage)
    return 0

def band_input(w,k,c):
    p = w["balance_dir"]/(k+".npz")
    r = replay.arrays(p)
    require(r["camera"]==digest(w["frozen"]/"solution"/p.name) and r["source"]==w["source_sha256"]
            and r["field"]==w["field"] and r["mask"]==w["mask_hash"]
            and np.array_equal(r["pts"],c.pts),"unbound contour profile")
    return r


def centres(f):
    return np.array([v["parameters"][:3] if v["kind"]==1 else [0.,0.,0.] for v in f.paths.values()])


def band_samples(bands):
    """Keep full fits distinct from partial fits corroborated by adjacent measurements."""
    selected = []
    for pid in np.unique(bands[:,1]):
        group = bands[bands[:,1]==pid]
        for row in group:
            if row[2]==0:
                selected.append(np.r_[row,1.])
            elif row[2]==4:
                # An open arc can enforce less than a whole band. Never infer
                # the centre from an isolated, clipped, or low-contrast attempt.
                near = (abs(group[:,0]-row[0])<=4)&(group[:,0]!=row[0])
                near &= np.isin(group[:,2],[0,4])&(abs(group[:,12]-row[12])<7.)
                if near.sum()>=2 and row[3]>=16 and abs(row[14])<.16*row[9]:
                    selected.append(np.r_[row,.35])
    return np.array(selected).reshape(-1,bands.shape[1]+1)


def calibrate_bands(w):
    """Shared 3-D apparent paint centres plus a single readout correction for one rig.

    An optical shift changes neither the supporting ice nor the other ink.
    Opposite pan directions separate row timing from a fixed centre error.
    """
    from ..review.ptz_report import csv_file
    f = fit.field(w)
    names = w["houses"]
    cols = 3*len(names)+1
    X,measured,mass,ledger = [],[],[],[]
    for k,job in w["shots"].items():
        c,path = ground.original(w,k)
        samples = band_samples(band_input(w,k,c)["bands"])
        samples = np.array([r for r in samples if f.paths[f.keys[int(r[1])]]["label"].endswith(":outer")])
        if not len(samples):
            continue
        i,pid = samples[:,:2].astype(int).T
        a = replay.arrays(w["frozen"]/"observations"/(k+".npz"))
        z = replay.arrays(path)
        vis = (abs(z["normal"][:,0])>.65)&(a["family"]==5)
        n = np.bincount(a["frame"][vis],minlength=len(c.pts))
        y = np.bincount(a["frame"][vis],a["uv"][vis,1],minlength=len(c.pts))
        # Use the simultaneous print row or its pooled height in this view.
        ref = np.where(n>4,y/np.maximum(1,n),np.median(a["uv"][a["family"]==5,1]))
        xyz = centres(f)[pid]
        jac = c.project(f.core,i,xyz,jac=True)["jacobian_xyz"]*.01/w["metres"]
        period = w["step"]*w["tb"][0]/w["tb"][1]
        tr = trace(w,k,c)
        tab = image_steps(*fit.consensus(tr),len(c.pts))
        vx = tab[:,0]/np.diff(c.time)
        velocity = np.r_[vx,vx[-1]]
        for j,row in enumerate(samples):
            index = i[j]
            if not np.isfinite(velocity[index]+ref[index]):
                continue
            house = f.paths[f.keys[pid[j]]]["label"].split(":")[0]
            block = 3*names.index(house)
            mat = np.zeros((2,cols))
            mat[:,block:block+3] = jac[j]
            if job["mount"]==w["readout_mount"]:
                mat[0,-1] = velocity[index]*(row[8]-ref[index])/1079.*.001
            X.append(mat)
            measured.append(row[12:14])
            mass.append(row[-1])
            ledger.append(dict(shot=k,mount=job["mount"],pts=c.pts[index],house=house,
                         vx=velocity[index],direct=int(row[2]==0),dx=row[12],dy=row[13]))
    for house in names:
        require(len({r["mount"] for r in ledger if r["house"]==house and r["direct"]})>=2,
                "insufficient independent views")
    X,y = np.vstack(X),np.array(measured).ravel()
    support = np.repeat(mass,2)*np.tile([1.,13.],len(mass))
    limits = np.tile([4.,1.7],len(mass))
    prior = np.diag([1.,1.,4.]*len(names)+[1.])
    trials = {}
    for mode in ("static","joint"):
        A = X.copy()
        if mode=="static":
            A[:,-1] = 0.
        step = np.zeros(cols)
        for _ in range(16):
            weights = support/np.hypot(1.,(A@step-y)/limits)
            step = np.linalg.solve(A.T@(weights[:,None]*A)+prior,A.T@(weights*y))
        residual = (y-A@step).reshape(-1,2)
        for row,d in zip(ledger,residual):
            row[mode+"_dx"],row[mode+"_dy"] = d
        trials[mode] = dict(houses_cm={name:step[3*j:3*j+3].tolist() for j,name in enumerate(names)},
                            readout_delta_ms=float(step[-1]),mad=np.median(abs(residual),axis=0).tolist())
    save_json(w["destination"]/"band_fit.json",trials)
    csv_file(w["destination"]/"band_support.csv",ledger)
    print(trials,flush=True)
    return trials

def band_displacement(f,c,samples):
    """Retain both ellipse dimensions and the original sensor positions for replay."""
    from ..review.ptz_ring_check import conic
    delta = np.zeros((len(samples),4))
    for pid in np.unique(samples[:,1].astype(int)):
        ids = np.flatnonzero(samples[:,1]==pid)
        world = f.exact(f.keys[pid],np.arange(64)/64.)
        q = c.project(f.core,np.repeat(samples[ids,0].astype(int),64),np.tile(world,(len(ids),1)))
        require(not q["status"].any(),"unsupported contour")
        moved = np.vstack([conic(p) for p in q["uv"].reshape(-1,64,2)])
        delta[ids] = (moved[:,:4]-samples[ids,7:11])*[1.,1.,2.,2.]
    return delta


def x_rows(f,c,mag,ii,xyz):
    uv,J = curve.measured_frame(c,f,ii,xyz)
    T = c.time[ii]+c.rig[37]*(uv[:,1]/1079.-.5)
    return design(c,mag,T,J[:,0]),uv


def panel_windows(a,c,rows):
    """A zoom error is observable when two well-separated signs disagree."""
    from scipy.ndimage import maximum_filter1d
    hit = np.zeros(len(c.pts),bool)
    logo = a["origin"]==sight.LOGO
    ids = a["frame"][logo]
    centres,count = replay.medians(ids,a["uv"][logo,0],len(c.pts))
    for row in rows:
        i = int(row[0])
        if count[i]>=32 and abs(centres[i]-row[4])>800 and abs(row[6])>8. and row[7]>30. and row[8]>=15:
            hit[i] = True
    valid = np.convolve(hit.astype(int),np.ones(5),mode="same")>=3
    return maximum_filter1d(valid,size=55)


def protect_materials(H,g,cols,A,b,before,a,active):
    """Limit new displacement of resolved strips, grouped by exposure and material.

    The constraints act on the material median, never on an isolated noisy
    pixel. Linearise the active medians about the current candidate, updating
    their contributing rows when the residual order changes.
    """
    frame,cat = a["frame"],a["origin"]
    selected = ((cat>=0) | (active[frame] & np.isin(a["family"],[0,1,2,3,4,6]))) & ~a["fixed"]
    index = np.flatnonzero(selected)
    code = np.where(cat>=0,-cat-1,a["path"])
    group = frame.astype(np.int64)*(int(a["path"].max())+5)+code
    ordered = index[np.argsort(group[index])]
    groups = np.split(ordered,np.flatnonzero(np.diff(group[ordered]))+1)
    groups = [v for v in groups if len(v)>=6 and np.median(abs(before[v]))<4.]
    sub = H.tocsc()[cols][:,cols]
    def solve(mat,rhs):
        step = np.zeros(len(g))
        step[cols] = sparse.linalg.spsolve(mat,rhs)
        require(np.isfinite(step).all(),"nonfinite shutter fit")
        return step
    step = solve(sub,g[cols])
    if not groups:
        return step
    constrained = set()
    for _ in range(5):
        error = b-A@step
        pick,targets = [],[]
        for j,v in enumerate(groups):
            ordered = v[np.argsort(abs(error[v]))]
            offset = len(v)//2
            part = ordered[offset-1:offset+1] if len(v)%2==0 else ordered[offset:offset+1]
            median = np.median(abs(error[v]))
            if median>3.85 or j in constrained:
                constrained.add(j)
                pick.extend(part)
                targets.extend(b[part]-np.sign(error[part])*(abs(error[part])-median+3.69))
        if not pick:
            break
        # For an even sample the median is the average of two magnitudes.
        # Opposing normals constrain scale, not a common translation.
        idx = np.asarray(pick)
        _,rank,count = np.unique(group[idx],return_inverse=True,return_counts=True)
        mean = sparse.csr_matrix((np.sign(error[idx])/count[rank],(rank,np.arange(len(idx)))),
                                 shape=(len(count),len(idx)))
        J = mean@A[idx][:,cols]
        power = np.asarray(J.multiply(J).sum(axis=1)).ravel()
        weight = np.clip(4./np.maximum(power,.0025),20.,1600.)
        step = solve(sub+J.T.multiply(weight)@J,g[cols]+J.T@(weight*(mean@np.array(targets))))
    return step


def adjust_camera(w,k,f,old,a,prior,r):
    """Re-evaluate the shutter with both endpoints of every velocity observation."""
    is_mount = w["shots"][k]["mount"]==w["readout_mount"]
    panels = r["panels"]
    active = panel_windows(a,old,panels)
    rig = old.rig.copy()
    if is_mount:
        rig[37] += w["readout_delta_ms"]*.001
        require(abs(rig[37]) < min(np.diff(old.time)), "invalid readout duration")
    if rig[37]==old.rig[37] and not active.any():
        return old
    c = replace(old,rig=rig)
    focal = np.exp(curve.tidy_padding(c).ctrl[:,2])
    mag = np.c_[focal,focal,np.full(len(focal),960.)]
    xyz,tangent = shared.stations(f,a["path"],a["station"])
    index = a["frame"]
    uv,J = curve.measured_frame(c,f,index,xyz)
    ids = np.r_[np.arange(len(index)),np.flatnonzero(a["fixed"])]
    n = prior["normal"][ids].copy()
    n[np.flatnonzero(a["fixed"])] = [1.,0.]
    n[len(index):] = [0.,1.]
    ii = index[ids]
    times = c.time[ii]+c.rig[37]*(uv[ids,1]/1079.-.5)
    A = design(c,mag,times,np.einsum("ni,nij->nj",n,J[ids]))
    b = np.sum(n*(a["uv"][ids]-uv[ids]),axis=1)
    before = np.sum(n*prior["duv"][ids],axis=1)
    cat = a["origin"][ids]
    wt = weights(dict(origin=cat,frame=ii,b=before,wt=a["weight"][ids]),[1.,4.,2.,1.5])
    # Hold previously measured materials at the same pixels unless affected
    # by a new optical centre or an independently established scale error.
    ring = np.array([p["label"].partition(":")[0] in w["houses"] for p in f.paths.values()])
    house = ring[a["path"][ids]]
    target = b-np.where(house,0.,np.where(cat>=0,.95,.67))*before
    wt[house] *= .62
    logo = active[ii]&(cat==sight.LOGO)
    wt[logo] *= .14+6.*n[logo,0]**2
    target[logo] = b[logo]
    ice = active[ii]&np.isin(a["family"][ids],[0,1,2,6])
    wt[ice] *= 2.85
    target[ice] = b[ice]
    first,second,anchor = (1.8,9.,.002) if active.any() else (1.,3.,.001)
    reg = smooth(len(focal),first,second,anchor)
    idx,pairs = fit.consensus(trace(w,k,c))
    use = np.ones(len(idx),bool) if is_mount else active[idx]
    P,y = fit.motion_equations(f,c,c,mag,idx[use],pairs[use],
                                np.full(len(c.pts)-1,2.5 if active.any() else 4.))
    H = reg+P+A.T.multiply(wt)@A
    g = A.T@(wt*target)-y
    if active.any():
        H += sparse.diags(np.tile([0.,0.,.13],len(focal)))
    if len(panels):
        i,pid = panels[:,:2].astype(int).T
        anchors,_ = shared.stations(f,pid,panels[:,3])
        T,q = x_rows(f,c,mag,i,anchors)
        offset = panels[:,4]-q[:,0]
        # For a separately corroborated pair, use the measured position.
        # Else anchor the stable edge at its reference position.
        reliable = (panels[:,8]>=9)&(panels[:,7]>=20)
        wt_p = np.where(active[i],2.8,.28)*reliable
        target_p = offset+np.where(active[i],panels[:,6],0.)
        H += T.T.multiply(wt_p)@T
        g += T.T@(wt_p*target_p)
    samples = band_samples(r["bands"])
    if is_mount and len(samples):
        i,pid = samples[:,:2].astype(int).T
        T,_ = x_rows(f,c,mag,i,centres(f)[pid])
        d = samples[:,12]-band_displacement(f,c,samples)[:,0]
        confidence = samples[:,-1]/np.hypot(1.,d/7.)
        wt_r = .12*confidence
        H += T.T.multiply(wt_r)@T
        g += T.T@(wt_r*d)
    # Freeze support outside a contiguous two-reference window for other rigs.
    if not is_mount:
        knots = np.flatnonzero(active)
        times = c.first+c.dt*np.arange(len(focal))
        live = (np.abs(times[:,None]-c.time[knots]).min(1)<.001)
        # Boundary spline support contributes even at the first/last exposure.
        if active[0]:
            live |= times<=c.time[0]
        if active[-1]:
            live |= times>=c.time[-1]
    else:
        live = np.ones(len(focal),bool)
    cols = np.repeat(live,3)
    delta = protect_materials(H,g,cols,A,b,before,a,active)
    return replace(c,ctrl=c.ctrl+delta.reshape(-1,3)/mag)


def solve_balance(w,k):
    cv2.setNumThreads(1)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    old,path = ground.original(w,k)
    a = replay.arrays(w["frozen"]/"observations"/(k+".npz"))
    z = replay.arrays(path)
    r = band_input(w,k,old)
    c = adjust_camera(w,k,f,old,a,z,r)
    out = w["destination"]/w["profile"]
    out.mkdir(exist_ok=True,parents=True)
    result = fit.station_replay(f,a,c,a["station"])
    sel = abs(z["err"])<4.
    v = abs(result["err"])
    prefix = dict(pts=c.pts,time=c.time,ctrl=c.ctrl,rig=c.rig,first=c.first,dt=c.dt)
    save_arrays(out/(k+".npz"),**prefix,**result,panels=r["panels"],
                band_change=band_displacement(f,c,r["bands"]),source=digest(path),profile=w["profile"])
    return (k,round(float(np.max(abs(c.ctrl-old.ctrl))*960),2),
            int((v>=4).sum()-(~sel).sum()),int(((v>=10)&sel).sum()),
            round(float(np.mean(v*v)**.5),3))


def candidates(w,workers,mode):
    model = read(w["destination"]/"band_fit.json")[mode]
    job = dict(w,house_optics=model["houses_cm"],readout_delta_ms=model["readout_delta_ms"],profile=mode)
    jobs(job,workers,solve_balance)



def verify_balance_shot(w,k):
    import shutil
    cv2.setNumThreads(1)
    root,ref = w["destination"],w["frozen"]
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    old,path = ground.original(w,k)
    previous = replay.arrays(path)
    name = path.name
    data = ref/"observations"/name
    require(previous["data_sha256"]==digest(data) and previous["optics"]==digest(ref/"paint.json"),
            "parent evidence changed")
    src = root/"observations"/name
    ptz_storage.link_or_copy(data, src, replace=True)
    a = replay.arrays(src)
    require(a["keep"].all() and a["raw_sha256"]==digest(w["out"]/(k+"_final_data.npz"))
            and not fit.house_centers(f)[a["path"]].any(),"invalid original measurements")
    if w["profile"]=="contact":
        c = old
        if k in w["contact_shots"]:
            sites = sight.contact_entry(w,k,f,old)
            prior = dict(w,frozen=w["measurement_root"],balance_dir=ref/"balance")
            edges = band_input(prior,k,old)["panels"]
            c = contact_fit(w,k,f,old,a,previous,sites,edges)
    else:
        trial = root/w["profile"]/name
        c = fit.replace_camera(trial)
        with np.load(trial) as zz:
            require(zz["source"]==digest(path) and zz["profile"]==w["profile"] and
                    np.array_equal(old.time,c.time) and np.array_equal(old.pts,c.pts) and
                    np.array_equal(np.delete(c.rig,37),np.delete(old.rig,37)) and
                    np.allclose(zz["band_change"],band_displacement(f,c,band_input(w,k,old)["bands"])),
                    "camera reference or profile changed")
    with np.load(ref/"review"/name) as r:
        require(r["camera_sha256"]==digest(path),"wrong interval audit")
        gaps = r["gaps"]
    return store_review(w,k,f,old,path,a,src,trace(w,k,old),c,gaps,previous)


def verify_balance(w,workers,mode):
    root = w["destination"]
    root.mkdir(exist_ok=True,parents=True)
    parent = read(w["frozen"]/"paint.json")
    data = dict(parent,reference=w["ref_sha"])
    if mode!="contact":
        model = read(root/"band_fit.json")[mode]
        data.update(houses_cm=model["houses_cm"],readout_delta_ms=model["readout_delta_ms"],
                    mount=w["readout_mount"],evidence=digest(root/"band_support.csv"),profile=mode)
    save_json(root/"paint.json",data)
    for k in w["shots"]:
        (root/"evidence"/k).mkdir(exist_ok=True,parents=True)
    for sub in ("solution","observations","review","export"):
        (root/sub).mkdir(exist_ok=True)
    jobs(dict(optics(w),profile=mode),workers,verify_balance_shot)
    export(w)



def balance_report(w):
    """Compare at the very same image positions, even when the new fit is poorer."""
    from ..review.ptz_ring_check import BAND_REASONS
    from ..review.ptz_report import csv_file
    root = w["destination"]
    w = optics(w)
    sight.audit(w,refined=True)
    f = fit.field(w)
    panels,bands = [],[]
    for k in w["shots"]:
        c,path = ground.original(w,k)
        s = band_input(w,k,c)
        a,_,moved = checked_packet(w,k)
        reading = s["panels"]
        active = panel_windows(a,c,reading)
        if len(reading):
            i,pid = reading[:,:2].astype(int).T
            xyz,_ = shared.stations(f,pid,reading[:,3])
            q = moved.project(f.core,i,xyz)
            require(not q["status"].any(),"panel projection")
            dx = reading[:,4]+reading[:,6]-q["uv"][:,0]
            for row,new,j,p in zip(reading,dx,i,pid):
                panels.append(dict(shot=k,pts=int(c.pts[j]),feature=f.paths[f.keys[p]]["label"],
                              path=p,side=int(row[2]),valid=int(row[8]),contrast=row[7],
                              scale_window=int(active[j]),before_dx=row[6],dx=new))
        rows = s["bands"]
        delta = band_displacement(f,moved,rows)
        for row,d in zip(rows,delta):
            i,p,reason = row[:3].astype(int)
            bands.append(dict(shot=k,pts=int(c.pts[i]),feature=f.paths[f.keys[p]]["label"],
                         evidence=BAND_REASONS[reason],sectors=int(row[3]),before_dx=row[12],
                         dx=row[12]-d[0],before_arc=row[22],arc=row[22]-d[0],
                         before_dy=row[13],dy=row[13]-d[1],change_x=d[0],change_y=d[1]))
    csv_file(root/"panel_replay.csv",panels)
    csv_file(root/"band_replay.csv",bands)


def bounded_contact_step(H,g,A,b,pid,frame,free,measure,locked,edge_error=None):
    """Protect both individual readings and material medians in the cut window.

    Add individual half-spaces only as they become active. Recheck the exact
    nonlinear residuals, including fixed corners, before accepting a step.
    """
    from scipy.optimize import minimize
    from scipy.sparse.linalg import splu
    groups = frame.astype(np.int64)*(1+int(pid.max()))+pid
    order = np.argsort(groups,kind="stable")
    blocks = np.split(order,np.flatnonzero(np.diff(groups[order]))+1)
    rows,limits = [],[]
    for block in blocks:
        v = block[measure[block]]
        if len(v)<6:
            continue
        v = v[np.argsort(abs(b[v]))]
        median = np.median(abs(b[v]))
        if not 1.5<median<4.:
            continue
        centre = v[(len(v)-1)//2:len(v)//2+1]
        normal = (-np.sign(b[centre])/len(centre))@A[centre]
        rows.append(normal[free])
        limits.append(max(0.,3.93-median))
    if locked is not None:
        for j,row in enumerate(locked[:,free].toarray()):
            rows.extend((row,-row))
            # A marginal upright can set a tighter one-sided limit locally.
            # Otherwise one edge later in the shot can scale down the whole cut.
            err = 0. if edge_error is None else edge_error[j]
            if abs(err)<4.:
                bound = max(3.94,abs(err))
                limits.extend((min(1.10,bound+err),min(1.10,bound-err)))
            else:
                limits.extend((1.10,1.10))
    factor = splu(H.tocsc()[free][:,free])
    step = np.zeros_like(g)
    unconstrained = factor.solve(g[free])
    step[free] = unconstrained
    keep = measure & (abs(b)<4.)
    cap = np.maximum(3.998,abs(b))
    added = np.zeros((2,len(b)),bool)
    while True:
        trial = b-A@step
        for j,sign in enumerate((-1.,1.)):
            active = np.flatnonzero(keep & ~added[j] & (sign*trial>cap))
            if len(active):
                rows.extend((-sign*A[active][:,free]).toarray())
                limits.extend(cap[active]-sign*b[active])
                added[j,active] = True
        if not rows:
            break
        J = np.asarray(rows)
        r = J@unconstrained-np.asarray(limits)
        inverse = factor.solve(J.T.copy())
        Q = J@inverse
        def dual(lam):
            p = Q@lam
            return .5*lam@p-r@lam,p-r
        opt = minimize(dual,np.zeros(len(J)),jac=True,method="L-BFGS-B",
                       bounds=[(0.,None)]*len(J),options=dict(gtol=1.e-8,ftol=1.e-11))
        require(opt.success,"constrained contact fit")
        step[free] = unconstrained-inverse@opt.x
        trial = b-A@step
        if not np.any(keep & np.where(trial>0.,~added[1],~added[0]) & (abs(trial)>cap)):
            break
    return step


def contact_step(f,c,a,z,sites,edges):
    """Solve a bounded entry correction in the existing continuous PTZ chart.

    Only a measured depth bracket can move the solution. The incumbent
    projections of every original material and the nearby printed verticals
    are the reference positions in the regularisation term.
    """
    from ..review.ptz_geometry import on_ice
    from scipy.ndimage import gaussian_filter1d

    frame = a["frame"]
    active = sites[:,0].astype(int)
    require(np.array_equal(active,np.arange(len(active))),"non-contiguous bracket")
    use = np.flatnonzero(c.time[frame] <= c.time[active[-1]]+6*c.dt)
    xyz,_ = shared.stations(f,a["path"][use],a["station"][use])
    uv,jac = curve.measured_frame(c,f,frame[use],xyz)
    ids = np.r_[np.arange(len(use)),np.flatnonzero(a["fixed"][use])]
    n = z["normal"][use[ids]].copy()
    n[np.flatnonzero(a["fixed"][use])] = [1.,0.]
    n[len(use):] = [0.,1.]
    pid = a["path"][use[ids]]
    i = frame[use[ids]]
    residual = np.sum(n*(a["uv"][use[ids]]-uv[ids]),axis=1)
    tick = c.time[i]+c.rig[37]*(uv[ids,1]/1079.-.5)
    mag = np.tile([9600.,9600.,960.],(len(c.ctrl),1))
    A = design(c,mag,tick,np.einsum("ni,nij->nj",n,jac[ids]))
    group = i*len(f.keys)+pid
    wt = 1./np.maximum(12,np.bincount(group)[group])
    wt[a["origin"][use[ids]]==sight.LOGO] *= 3.
    wt[np.isin(a["family"][use[ids]],[3,4])] *= 6.
    # Avoid following changes in which individual reading sets the bound.
    H = smooth(len(mag),40.,475.,.06)+A.T.multiply(wt)@A
    keep = (edges[:,7]>20)&(edges[:,8]>=10)&(edges[:,0]<=active[-1]+4)
    locked = edge_error = None
    if keep.any():
        rows = edges[keep]
        xyz,_ = shared.stations(f,rows[:,1].astype(int),rows[:,3])
        locked,uv_edge = x_rows(f,c,mag,rows[:,0].astype(int),xyz)
        edge_error = rows[:,4]+rows[:,6]-uv_edge[:,0]
        H += 2.*locked.T@locked
    xy,j = on_ice(f.core,c,active,sites[:,1:3])
    require(np.isfinite(xy).all() and np.isfinite(j).all(),"unobservable ice depth")
    # Evaluate on a fixed physical point in the neighbourhood of the boots.
    point = np.c_[xy,np.zeros(len(xy))]
    uv,jac = curve.measured_frame(c,f,active,point)
    time = c.time[active]+c.rig[37]*(uv[:,1]/1079.-.5)
    M = design(c,mag,time,jac[:,1,:])
    target = gaussian_filter1d(sites[:,3],2.,mode="nearest")
    # Fade before leaving the measured bracket, including the support
    # of the last cubic basis. No extrapolation into unsupported intervals.
    taper = np.clip((len(active)-active-2)/8.,0.,1.)
    H += 10.*M.T@M
    g = M.T@(10.*target*taper)
    cols = np.repeat(c.first+c.dt*np.arange(len(mag))<c.time[active[-1]]-2*c.dt,3)
    step = bounded_contact_step(H,g,A,residual,pid,i,cols,~a["fixed"][use[ids]],locked,edge_error)
    require(np.isfinite(step).all(),"invalid contact correction")
    return step.reshape(-1,3)/mag, M@step


def contact_fit(w,k,f,c,a,z,sites,edges):
    """Keep the largest safe change within the observed materials."""
    shift,delta = contact_step(f,c,a,z,sites,edges)
    cap = sites[-1,0]+1
    frame = a["frame"]
    group = frame*len(f.keys)+a["path"]
    use = np.flatnonzero(frame<cap)
    order = use[np.argsort(group[use])]
    groups = np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    protected = [v for v in groups if len(v)>=6 and np.median(abs(z["err"][v]))<4.]
    require(len(protected)>0,"no protective material")
    windows = (edges[:,0]<cap)&(edges[:,7]>20)&(edges[:,8]>=10)
    panels = edges[windows]
    if len(panels):
        xyz,_ = shared.stations(f,panels[:,1].astype(int),panels[:,3])
        def panel_error(camera):
            p = camera.project(f.core,panels[:,0].astype(int),xyz)
            require(not p["status"].any(),"panel projection")
            return abs(panels[:,4]+panels[:,6]-p["uv"][:,0])
        before = panel_error(c)
    traces = []
    for rate in np.arange(20,0,-1)/20.:
        cam = replace(c,ctrl=c.ctrl+rate*shift)
        check = fit.station_replay(f,a,cam,a["station"])
        e = abs(check["err"])
        new4 = sum(np.median(e[v])>=4. for v in protected)
        single = np.count_nonzero((abs(z["err"])<4.)&(e>=4.))
        gross = np.count_nonzero((abs(z["err"])<10.)&(e>=10.))
        panel = 0 if not len(panels) else np.count_nonzero(
            (before<4.)&(panel_error(cam)>np.minimum(3.95,before+1.15)))
        traces.append([rate,new4,gross,panel,single])
        if not (new4 or gross or panel or single):
            require(np.median(abs(sites[:,3]-rate*delta))<np.median(abs(sites[:,3])),
                    "ground bracket did not improve")
            save_arrays(w["destination"]/(k+"_contact.npz"),pts=c.pts,old_ctrl=c.ctrl,
                        ctrl=cam.ctrl,step=rate*delta,scales=np.array(traces),protected=len(protected),
                        source=digest(w["frozen"]/"solution"/(k+".npz")),
                        observations=digest(w["destination"]/(k+"_stripes.npz")))
            return cam
    raise ValueError("no protected contact adjustment")
