"""Supplementary source measurements for grazing rails, goal paint and repeated logos.

The back of an advertising panel is invisible from the stands. Its ice-side
upper lip is not. Keep its visibility test independent of the panel test.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import ptz_ground_motion as ground, ptz_pixels as pixels
from .ptz_inputs import digest, read, require, frames
from .ptz_conflicts import inward
from .ptz_geometry import field
from .ptz_audit import save_json
from .ptz_replay import arrays
from ..session import ptz_motion_recovery as fit
from ..session.ptz_experiment import save_arrays

RADIUS = 62
RAIL, PAINT, LOGO = range(3)


def setup(job, tag, reference, trial, motif, *, programme=None, refined=False):
    for s in (reference, trial):
        require(s and Path(s).name == s and s not in ('.', '..'), "invalid solution ID")
    require(reference.casefold() != trial.casefold() and motif, "distinct original camera and motif required")
    w = fit.ptz_reconstruct.prepare(Path(job), tag, programme)
    root = w["out"] / "motion_recovery"
    prev, folder = root/reference, root/trial
    info = read(prev/"summary.json")
    track_ref, entry = reference, info
    visited = {trial.casefold(),reference.casefold()}
    while refined and "field_optics" in entry:
        parent = entry["reference"]
        require(Path(parent).name==parent and parent not in ("", ".", "..") and
                parent.casefold() not in visited,"invalid parent camera ID")
        visited.add(parent.casefold())
        require(entry["field_optics"]==digest(root/track_ref/"paint.json") and
                entry["tracks"]==info["tracks"] and entry["field"]==w["field"] and
                entry["source"]==w["source_sha256"] and not entry["held_out"] and
                entry["baseline"]==digest(root/parent/"export/camera.npz"),"parent bundle changed")
        w["measurement_root"] = root/track_ref
        track_ref,entry = parent,read(root/parent/"summary.json")
        require(entry["camera"]==digest(root/parent/"export/camera.npz"),"changed camera ancestor")
    tracks = read(w["out"]/"independent"/track_ref/"summary.json")
    require((not refined or info["tracks"]==tracks["tracks"]) and
            tracks["verified"]==entry["camera"] and tracks["field"]==w["field"]
            and tracks["mask_sha256"]==digest(Path(w["mask"])) and not tracks["held_out"],
            "verified background tracks for this camera are required")
    w["track_dir"] = tracks["tracks"]
    require(info["camera"] == digest(prev/"export/camera.npz") and info["field"] == w["field"]
            and info["source"] == w["source_sha256"] == digest(Path(w["source"]))
            and not info["held_out"] and info["shots"] == len(w["shots"]), "scope or export changed")
    w.update(frozen=prev, destination=folder, ref_sha=info["camera"], closed=True,
             solution=prev/"solution", verified=True, calibrate_head=True, source_ice=True,
             marking_depth_mm=0., omit_centre=True, motif=motif, mask_hash=digest(Path(w["mask"])))
    return w


def paths(f, motif):
    names = [p["label"] for p in f.paths.values()]
    exemplars = [key.split("::", 1)[-1] for key, p in f.paths.items() if p["label"] == motif]
    require(exemplars, "missing motif")
    # The largest boundary is the outer coloured silhouette. Include each
    # physical instance of the same print, retaining its own path index.
    def area(key):
        a = np.asarray(f.paths[key]["vertices"])
        return abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
    signature = max((key for key in f.keys if key.split("::", 1)[-1] in exemplars),
                    key=area).split("::", 1)[-1]
    for j, name in enumerate(names):
        if name == "board.top":
            yield j, RAIL
        elif name.startswith("ice.goal_line_"):
            yield j, PAINT
        elif f.keys[j].split("::", 1)[-1] == signature:
            yield j, LOGO


def sight_grid(f, c, pose, pid, kind, metres):
    key = f.keys[pid]
    high = f.period if kind == RAIL else 1.
    step = (0.066, 0.054, 0.023)[kind]
    length = np.linalg.norm(np.diff(f.exact(key, np.linspace(0, high, 513)),axis=0),axis=1).sum()
    n = int(np.ceil(length * metres / step))
    station = (np.arange(n) + .5) * high / n
    xyz, t = f.at(key, station)
    if kind == RAIL:
        face = inward(xyz[:, :2], t[:, :2])
    if kind == LOGO:
        p = f.paths[key]
        s = np.interp(station, p["knots"], np.array(p["vertices"])[:, 0])
        board = next(k for k, q in f.paths.items() if q["kind"] == 7)
        origin, vec = f.at(board, s % f.period)
        face = inward(origin[:, :2], vec[:, :2])
    for start in range(0, len(c.pts), 48):
        sl = slice(start, start+48)
        d = xyz[None] - pose["centre"][sl, None]
        loc = d @ pose["rotation"][sl].transpose(0, 2, 1)
        z = loc[:, :, 2]
        view = ((z > 0) & (np.abs(loc[:, :, 0])*pose["fx"][sl, None] < 1210*z)
                & (np.abs(loc[:, :, 1])*pose["fy"][sl, None] < 825*z))
        if kind != PAINT:
            facing = np.einsum("ij,kij->ki", face, -d[:, :, :2])
            view &= (facing <= 0.) if kind == RAIL else (facing > .001)
        ii, j = np.nonzero(view)
        if not len(j):
            continue
        i = ii+start
        q = c.project(f.core, i, xyz[j], jac=True)
        xy = q["uv"]
        v = np.einsum("nij,nj->ni", q["jacobian_xyz"], t[j])
        speed = np.linalg.norm(v, axis=1)
        normal = v[:, ::-1]*[-1., 1.] / np.maximum(1.e-9, speed[:, None])
        if kind == PAINT:
            normal[normal[:, 1] < 0] *= -1
        elif kind == LOGO:
            # Orient with the actual winding, not with a screen-space bounding box.
            centre = c.project(f.core, i, np.broadcast_to(xyz.mean(0), (len(i), 3)).copy())
            inside = centre["uv"] - xy
            normal[np.sum(normal * inside, 1) < 0] *= -1
        jac = np.einsum("ni,nij->nj", normal, q["jacobian_xyz"])/metres
        ids = np.flatnonzero((q["status"] == 0) & (xy >= 0).all(1) & (xy < [1920,1080]).all(1)
                             & (speed > 1.))
        if not len(ids):
            continue
        # Keep neighbouring samples in order and never merge opposite legs.
        cell = (xy[ids] // (10 if kind != LOGO else 5)).astype(int)
        _, keep = np.unique(i[ids]*1000000 + cell[:, 0]*500 + cell[:, 1], return_index=True)
        k = ids[np.sort(keep)]
        yield np.c_[i[k], np.full(len(k), pid), np.full(len(k), kind), station[j[k]],
                    xy[k], normal[k], z[ii[k], j[k]]*metres, jac[k]]


def strips(planes, x):
    d = np.arange(-RADIUS, RADIUS+1, dtype=np.float32)
    p = x[:, 4:6].astype("f")
    normals = x[:, 6:8].astype("f")
    loc = p[:, None, :] + normals[:, None, :] * d[None, :, None]
    # Accumulate along the tangent, never across video times.
    delta = normals[:, ::-1].copy()
    delta[:, 0] *= -1
    maps = np.vstack([loc + u*delta[:, None] for u in (-3., 0., 3.)])
    y, u, v = planes
    chroma = (maps-.5)*.5
    planes = [cv2.remap(ch, maps if ch is y else chroma, None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT).reshape(3,len(p),-1) for ch in (y,u,v)]
    return np.stack([np.median(ch,axis=0) for ch in planes], axis=-1).astype(np.uint8)


def scan(w, k):
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    c, original = ground.original(w, k)
    sig = dict(source=w["source_sha256"], camera=digest(original), mask=w["mask_hash"],
               field=w["field"], motif=w["motif"], radius=RADIUS)
    output = w["destination"]/"profiles"/(k+".npz")
    if output.is_file():
        with np.load(output) as z:
            require(all(str(z[u]) == str(v) for u,v in sig.items()), "stale profiles")
            return k, len(z["sites"])
    pose = c.pose(f.core,c.time)
    parts = [x for pid, kind in paths(f,w["motif"]) for x in sight_grid(f,c,pose,pid,kind,w["metres"])]
    sites = np.concatenate(parts) if parts else np.empty((0,12))
    sites = sites[np.argsort(sites[:, 0],kind="stable")]
    counts = np.bincount(sites[:,0].astype(int), minlength=len(c.pts))
    offsets = np.r_[0,np.cumsum(counts)]
    boxes, stamp = pixels.people(w, c.pts)
    require(np.array_equal(c.pts,stamp), "mask clocks")
    profiles = np.zeros((len(sites),2*RADIUS+1,3),np.uint8)
    blocked = np.zeros(len(sites),bool)
    hud = w["hud"] + [[0,200,435,275]]
    for lo,hi in fit.ranges(counts>0, 45):
        for offset,planes,gate in frames(w,c.pts[lo:hi+1]):
            t = lo+offset
            if not counts[t]:
                continue
            sl = slice(offsets[t],offsets[t+1])
            x = sites[sl]
            hidden = boxes[t] + hud + ([gate["xy_bounds"]] if gate else [])
            blocked[sl] = pixels.blocked(x[:,4:6], hidden)
            profiles[sl] = strips(planes,x)
    save_arrays(output, pts=c.pts, sites=sites, blocked=blocked, yuv=profiles, **sig)
    return k, [(int(v.sum()), int(len(np.unique(sites[v,0])))) for v in
               (sites[:,2]==i for i in range(3))]


def capture(w, workers):
    (w["destination"]/"profiles").mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(scan,w,k) for k in sorted(w["shots"],key=lambda k:-len(w["shots"][k]["pts"]))]
        for t in as_completed(tasks):
            print(*t.result(),flush=True)

def gather(a, j):
    return a[np.arange(len(a)),j]


def peak(y, lo, hi):
    """Subpixel extremum of the measured scan, including zero-displacement observations."""
    ix = y[:, lo:hi].argmax(1) + lo
    a, b, c = (gather(y, ix+d) for d in (-1,0,1))
    return ix + np.clip(.5*(c-a)/np.maximum(2*b-a-c,1e-6),-.5,.5), b


def edge(yuv, kind):
    from scipy.ndimage import gaussian_filter1d
    # Both normals point into the material, unlike the signed residual normal.
    y, u, v = yuv.astype('f').transpose(2,0,1)
    rail = kind == RAIL
    signal = y + (1.5 if rail else -1.5)*(v-u)
    smooth = gaussian_filter1d(signal,1.7 if rail else 2.6,axis=1)
    step = 3 if rail else 6
    left, right = (np.roll(smooth, j, 1) for j in (step, -step))
    border = (np.roll(y, 8, 1)>80)&(np.roll(y,-8,1)>60)
    if not rail:
        border &= (np.roll(v,-7,1) > 128) & (np.roll(y,8,1)>135)
    gradient = np.where(border, left-right, -1.)
    limit = 49 if rail else 32
    off, contrast = peak(gradient, RADIUS-limit, RADIUS+limit+1)
    j = off.round().astype(int)
    inner = gather(u-v if rail else v-u,j+7)
    outer = gather(u-v if rail else v-u,j-7)
    if rail:
        good = (contrast > 8.) & (inner>1.5) & (inner-outer>1.) & (gather(y,j+6)<165)
    else:
        good = (contrast > 9.) & (inner>1.5) & (inner-outer>1.)
    return off-RADIUS,contrast,good


def paint(x,yuv):
    """Estimate a stripe centre between two distinct flanks after subtracting local lighting."""
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    y, u, v = yuv.astype('f').transpose(2,0,1)
    strip = y - .9*(v-128) + .25*(u-128)
    # Do not pool across an occlusion, a disconnected segment, or the crease.
    response = np.zeros_like(y)
    width = np.zeros_like(y,int)
    for r in (5,9,14):
        a = gaussian_filter1d(strip, max(1.5,.34*r),axis=1)
        left, right = np.roll(a,r,1)-a,np.roll(a,-r,1)-a
        score = (left+right)*.5 - .12*abs(left-right)
        use = score>response
        response[use] = score[use]
        width[use] = r
    # Coherence only selects which local trough to check. Both flanks
    # must still be visible on this exposure.
    pool = uniform_filter1d(np.minimum(response,4.),7,axis=0,mode='nearest')
    j, pooled = peak(pool,RADIUS-21,RADIUS+22)
    j = np.rint(j).astype(int)
    rad = np.maximum(5,gather(width,j))
    sm = gaussian_filter1d(strip,1.5,axis=1)
    left = gather(sm,j-rad)
    right = gather(sm,j+rad)
    centre = gather(sm,j)
    strength = .5*(left+right)-centre
    # Remove the shoulder-to-shoulder gradient separately in each scan.
    axis = np.arange(-20,21)[None]
    delta = j[:,None]+axis
    block = np.take_along_axis(sm,delta,axis=1)
    raw_gradient = np.gradient(block,axis=1)
    block -= ((right-left)/(2*rad))[:,None]*axis
    deriv = np.gradient(block,axis=1)
    edge_band = (abs(axis)<=rad[:,None]+2)
    l = np.argmax(np.where(edge_band & (axis < 0),-deriv, -100),axis=1)
    h = np.argmax(np.where(edge_band & (axis > 0),deriv, -100),axis=1)
    offset = j + (l+h)*.5-20 - RADIUS
    paired = (gather(deriv,l)<-.12)&(gather(deriv,h)>.12)&(h-l>=3)&(h-l<=26)
    # Removing a linear lighting ramp must never create a missing flank
    # in a monotone step (the lower edge of the boards is a common example).
    paired &= (gather(raw_gradient,l)<-.06)&(gather(raw_gradient,h)>.06)
    within = np.arange(len(y))[:,None]
    outside = np.c_[j-rad,j,j+rad]
    valid = ((y[within,outside].min(1)>116) & (abs(u[within,outside]-128).max(1)<7)
             & (v[within,outside].min(1)>123) & (abs(left-right)<12.) & (strength<29.))
    good = (strength>.72)&(pooled>.92)&paired&valid&(abs(offset)<21.)&(abs(offset-j+RADIUS)<4.5)
    return offset, strength, good


def consensus(x, yuv, kind):
    """Require independent line support; never turn a predicted pixel into a source reading."""
    if kind == PAINT:
        d, strength, allowed = paint(x,yuv)
        # Exclude dark troughs far beyond a plausible ice registration error.
        allowed &= abs(d) < 2.+.60*np.linalg.norm(x[:,9:11],axis=1)
    else:
        d, strength, allowed = edge(yuv,kind)
    nmin = (5,7,9)[kind]
    if allowed.sum() < nmin:
        return None
    if kind == LOGO:
        basis = x[:,6:8]
    else:
        # A physical translation produces an affine shift in inverse depth.
        t = 1./x[:,8]
        basis = np.c_[np.ones(len(d)),(t-np.mean(t))/max(1e-7,np.ptp(t))]
    valid = np.flatnonzero(allowed)
    thin = np.unique(np.linspace(0,len(valid)-1,min(len(valid),22)).astype(int))
    p,q = np.triu_indices(len(thin),1)
    ii,jj = valid[thin[p]],valid[thin[q]]
    det = basis[ii,0]*basis[jj,1]-basis[ii,1]*basis[jj,0]
    ok = abs(det)>.24
    if not ok.any():
        return None
    ii,jj,det = ii[ok],jj[ok],det[ok]
    beta = np.array([(d[ii]*basis[jj,1]-d[jj]*basis[ii,1])/det,
                     (d[jj]*basis[ii,0]-d[ii]*basis[jj,0])/det])
    tolerance = (2.4,3.1,4.)[kind]
    err = abs(basis[valid]@beta-d[valid,None])/tolerance
    gain = np.maximum(0.,1.-err**2).sum(0)
    model = beta[:,gain.argmax()]
    for _ in range(3):
        use = (abs(d-basis@model)<tolerance) & allowed
        if use.sum()<nmin:
            return None
        model = np.linalg.lstsq(basis[use],d[use],rcond=None)[0]
    if kind == LOGO:
        if np.linalg.svd(basis[use],compute_uv=False)[-1]<1. or np.linalg.norm(model)>35.:
            return None
    elif max(np.ptp(x[use,4]),np.ptp(x[use,5])) < 75 or use.sum()<.37*allowed.sum():
        return None
    if kind == PAINT and (np.median(strength[use])<1.05 or use.sum()<.28*len(x)
                          or abs(model[1])>16.):
        return None
    return use,d,strength,model


def observations(folder,k):
    z = arrays(folder/"profiles"/(k+".npz"))
    s = z["sites"]
    eligible = ~z["blocked"]
    # At grazing incidence the entire painted stripe becomes subpixel and
    # the two flanks cannot be distinguished reliably from the board shadow.
    eligible &= (s[:,2]!=PAINT) | (np.linalg.norm(s[:,9:11],axis=1)>=12.)
    eligible &= ((s[:,2]!=PAINT) | ((abs(s[:,3]-.5)>.079)&(s[:,3]>.019)&(s[:,3]<.981)))
    selected = np.flatnonzero(eligible)
    groups = np.zeros(len(s),int)
    groups[(s[:,2]==PAINT)&(s[:,3]>.5)] = 1
    records = []
    scores = []
    breaks = ((np.diff(s[selected,0])!=0)|(np.diff(s[selected,1])!=0)|
              (np.diff(groups[selected])!=0))
    for ix in np.split(selected,np.flatnonzero(breaks)+1):
        if len(ix)<5:
            continue
        kind = int(s[ix[0],2])
        # Do not pool separated pieces of a stripe.
        pieces = ([ix] if kind!=PAINT else
                  np.split(ix,np.flatnonzero(np.linalg.norm(np.diff(s[ix,4:6],axis=0),axis=1)>32)+1))
        for ids in pieces:
            if len(ids)<5:
                continue
            signal = consensus(s[ids],z["yuv"][ids],kind)
            if signal is None:
                continue
            use,d,strength,model = signal
            rec = np.c_[ids[use],d[use],strength[use],np.full(use.sum(),len(scores))]
            records.append(rec)
            scores.append([*s[ids[0],:3],groups[ids[0]],np.median(s[ids[use],3]),
                           np.median(d[use]),*model,use.sum(),np.median(strength[use])])
    reads = np.vstack(records) if records else np.empty((0,4))
    score = np.array(scores).reshape(-1,10)
    confirmed = np.zeros(len(score),bool)
    supported = np.ones(len(score),bool)
    for j in np.flatnonzero(score[:,2]==LOGO):
        # A cropped or occluded logo can have a convincing one-sided
        # fit. Such a frame must not corroborate nearby centres either.
        rows = reads[reads[:,3]==j,0].astype(int)
        normals = s[rows,6:8]
        supported[j] = np.min((normals>.5).sum(0))>=2 and np.min((normals<-.5).sum(0))>=2
    for j,r in enumerate(score):
        # Temporal corroboration is a gate, not a source of new UV coordinates.
        near = ((score[:,1]==r[1]) & (score[:,3]==r[3]) & (abs(score[:,0]-r[0])<=3)
                & (score[:,0]!=r[0]) & (abs(score[:,4]-r[4])<.19))
        delta = (np.linalg.norm(score[:,6:8]-r[6:8],axis=1) if r[2]==LOGO else abs(score[:,5]-r[5]))
        votes = np.unique(score[near & supported & (delta < (5.,4.,7.)[int(r[2])]),0])
        confirmed[j] = supported[j] and len(votes)>=(1 if r[2]==RAIL else 2)
    save_arrays(folder/"readings"/(k+".npz"), scores=score,confirmed=confirmed,records=reads,
                profiles=digest(folder/"profiles"/(k+".npz")),pts=z["pts"])
    return k, [(int((confirmed&(score[:,2]==t)).sum()),int((score[:,2]==t).sum())) for t in range(3)]

def audit(w, *, refined=False):
    """Report original and new evidence on separate denominators, at native PTS."""
    from .ptz_report import csv_file
    root = w["destination"]
    f = field(w)
    info = read(root/"summary.json")
    require(info["baseline"]==w["ref_sha"] and info["camera"]==digest(root/"export/camera.npz")
            and info["field_optics"]==digest(root/"paint.json"),"export changed")
    inputs = w["out"]/"independent"/w["frozen"].name
    evidence = w.get("measurement_root",w["frozen"]) if refined else root
    totals,shots,checks,alerts,motion,new_rows = [],[],[],[],[],[]
    def metrics(x):
        a,e,ice0,ice,lk0,lk,mt0,mt,fast,oldbend,bend = x
        out = dict(positions=len(a),new4=int(((a<4)&(e>=4)).sum()),restored4=int(((a>=4)&(e<4)).sum()),
                   new10_from_under4=int(((a<4)&(e>=10)).sum()))
        for key,v in (("old",a),("new",e)):
            out.update({key+"_rms":float(np.sqrt(np.mean(v*v))),key+"_p95":float(np.percentile(v,95)),
                        key+"_4":int((v>=4).sum()),key+"_10":int((v>=10).sum())})
        for key,v in (("ice_mm_before",ice0),("ice_mm_after",ice),("lk_before",lk0),("lk_after",lk),
                      ("two_before",mt0),("two_after",mt),("fast_before",lk0[fast]),("fast_after",lk[fast]),
                      ("bend_before",oldbend),("bend_after",bend)):
            finite = v[np.isfinite(v)]
            out[key+"_supported"] = len(finite)
            if len(finite):
                out[key+"_median"] = float(np.median(finite))
                out[key+"_p95"] = float(np.percentile(finite,95))
                out[key+"_peak"] = float(np.max(finite))
                if "ice" not in key:
                    out[key+"_3"] = int(np.sum(finite>=3.))
        return out
    for k in w["shots"]:
        name = k+".npz"
        a = arrays(root/"observations"/name)
        z = arrays(root/"solution"/name)
        old = arrays(w["frozen"]/"solution"/name)
        if refined:
            before = arrays(w["frozen"]/"review"/name)
            require(digest(w["frozen"]/"observations"/name)==digest(root/"observations"/name)
                    and before["camera_sha256"]==digest(w["frozen"]/"solution"/name),
                    "different source samples")
            before.update(camera=w["ref_sha"],raw=a["raw_sha256"],lk_count=before["flow_n"],
                          template_count=before["template_n"],ice_normal_median_mm=before["ice_mm"],
                          lk=before["flow_median"],p95_abs_px=before["p95"])
        else:
            before = arrays(inputs/name)
        r = arrays(root/"review"/name)
        cal = arrays(evidence/"clocks"/name)
        t = r["pts"]
        require(info["solution"][k]==digest(root/"solution"/name)
                and before["camera"]==w["ref_sha"] and before["raw"]==a["raw_sha256"]
                and np.array_equal(t,before["pts"]) and np.array_equal(r["flow_n"],before["lk_count"])
                and np.array_equal(r["template_n"],before["template_count"]),"comparison set mismatch")
        v = cal["velocity"][:,:4]
        fast = np.r_[np.linalg.norm(v,axis=1)>=1000*w["step"]*w["tb"][0]/w["tb"][1],False]
        prior = abs(old["err"])
        now = abs(z["err"][:len(prior)])
        x = (prior,now,before["ice_normal_median_mm"],r["ice_mm"],before["lk"],r["flow_median"],
             before["template"],r["template"],fast,r["old_bend"],r["bend"])
        totals.append(x)
        shots.append(dict(shot=k,first=int(t[0]),last=int(t[-1]),frames=len(t),intervals=len(t)-1,
                          gaps=int(np.count_nonzero(r["gaps"])),fx_min=min(r["fx"]),fx_max=max(r["fx"]),
                          **metrics(x)))
        for i,pts in enumerate(t):
            row = dict(shot=k,pts=int(pts),second=pts*w["tb"][0]/w["tb"][1],
                       old_p95=before["p95_abs_px"][i],p95=r["p95"][i],old_ice_mm=x[2][i],ice_mm=x[3][i],
                       support=r["ratio"][i],ice=r["layers"][i,0],fx=r["fx"][i],fast=int(fast[i]),
                       old_lk=x[4][i],lk=x[5][i],pairs=r["flow_n"][i],old_two=x[6][i],
                       two=x[7][i],matches=r["template_n"][i])
            if i<len(t)-1:
                row.update(sensor_stride=int(1+r["gaps"][i]),old_bend=x[9][i],bend=x[10][i],
                           pan_rate=r["rates"][i,0],tilt_rate=r["rates"][i,1],log_zoom_rate=r["rates"][i,2],
                           reverse_bound=r["reverse"][i],side_bound=r["side"][i])
            checks.append(row)
            if (row["p95"]>=8 or row["lk"]>=1.5 or row["two"]>=3 or row.get("bend",0.)>=1.2
                    or row["ice_mm"]>=200 or row.get("sensor_stride",1)>1):
                alerts.append(row)
        for i in np.flatnonzero(r["gaps"]):
            motion.append(dict(shot=k,pts=int(t[i]),next_pts=int(t[i+1]),ratio=cal["ratio"][i],
                          pairs=cal["velocity"][i,4],cells=cal["velocity"][i,5],stride=int(r["gaps"][i]+1),
                          before_lk=x[4][i],lk=x[5][i],two=x[7][i]))
        rows = arrays(evidence/"readings"/name)["records"]
        rd = arrays(evidence/"readings"/name)["confirmed"]
        rows = rows[rd[rows[:,3].astype(int)]]
        idx = np.flatnonzero(a["origin"]>=0)
        require(np.array_equal(rows[:,0],a["site"]) and len(idx)==len(rows),"reading identity")
        group = a["frame"][idx]*len(f.keys)+a["path"][idx]
        for item in np.unique(group):
            sel = group==item
            ids = idx[sel]
            i,pid = divmod(int(item),len(f.keys))
            typ = a["origin"][ids[0]]
            displacement = old["err"][ids] if refined else rows[sel,1]
            out = dict(shot=k,pts=int(t[i]),second=t[i]*w["tb"][0]/w["tb"][1],
                       feature=f.paths[f.keys[pid]]["label"],type=("lip","goal","logo")[typ],
                       count=len(ids),before_median_px=np.median(abs(displacement)),
                       median_px=np.median(abs(z["err"][ids])),p95_px=np.percentile(abs(z["err"][ids]),95))
            if typ==LOGO:
                normals = old["normal"][ids] if refined else a["direction"][sel]
                dx,dy = np.linalg.lstsq(normals,displacement,rcond=None)[0]
                rx,ry = np.linalg.lstsq(z["normal"][ids],z["err"][ids],rcond=None)[0]
                out.update(before_dx=dx,before_dy=dy,dx=rx,dy=ry)
            new_rows.append(out)
    report = metrics([np.concatenate(col) for col in zip(*totals)])
    for label in ("lip","goal","logo"):
        rs = [r for r in new_rows if r["type"]==label]
        if rs:
            report[label] = dict(frames=len({r["pts"] for r in rs}),rows=sum(r["count"] for r in rs),
                            new4=sum(int(r["before_median_px"]<4<=r["median_px"]) for r in rs),
                            restored4=sum(int(r["median_px"]<4<=r["before_median_px"]) for r in rs),
                            before=float(np.median([r["before_median_px"] for r in rs])),
                            after=float(np.median([r["median_px"] for r in rs])))
    csv_file(root/"shots.csv",shots)
    csv_file(root/"checks.csv",checks)
    csv_file(root/"peaks.csv",alerts)
    csv_file(root/"cadence.csv",motion)
    csv_file(root/"sightlines.csv",new_rows)
    save_json(root/"comparison.json",dict(camera=info["camera"],baseline=info["baseline"],summary=report))
    print(len(checks),len(alerts),len(new_rows),flush=True)

def upright_sections(f, labels):
    """Vertical sides of straight printed panels and the tallest tile on an ad."""
    for name in labels:
        items = [(j,key,p) for j,(key,p) in enumerate(f.paths.items()) if p["label"]==name]
        require(items,"unknown print")
        found = []
        for j,key,p in items:
            if "vertical" in key and len(p["vertices"])==2:
                found.append((j,1 if "left_vertical" in key else -1,np.linspace(.16,.84,25)))
        if not found:
            j,key,p = max(items,key=lambda v: np.prod(np.ptp(np.asarray(v[2]["vertices"]),axis=0)))
            verts = np.asarray(p["vertices"])
            s = np.linspace(.001,.999,2000)
            xy = np.stack([np.interp(s,p["knots"],a) for a in verts.T],axis=1)
            xy = (xy-verts.min(0))/np.ptp(verts,axis=0)
            for side in (1,-1):
                ix = np.flatnonzero((side*(xy[:,0]-.5)>.48)&(abs(xy[:,1]-.50)<.34))
                require(len(ix)>=20,"expected two straight sides")
                found.append((j,side,s[ix[np.linspace(0,len(ix)-1,25).astype(int)]]))
        yield from found


def upright_grid(f,c,labels):
    from collections import defaultdict
    sides = defaultdict(list)
    for pid,side,s in upright_sections(f,labels):
        key = f.keys[pid]
        xyz = f.exact(key,s)
        # Determine screen orientation from the projected tangent to the rail.
        p = f.paths[key]
        station = np.interp(s,p["knots"],np.array(p["vertices"])[:,0])
        board = next(k for k,q in f.paths.items() if q["kind"]==7)
        _,t = f.at(board,station)
        face = inward(xyz[:,:2],t[:,:2])
        pose = c.pose(f.core,c.time)
        live = np.where((pose["centre"][:,:2]-xyz[12,:2])@face[12]>.001)[0]
        if not len(live):
            continue
        q = c.project(f.core,np.repeat(live,len(s)),np.tile(xyz,(len(live),1)),jac=True)
        uv = q["uv"].reshape(len(live),len(s),2)
        valid = (q["status"].reshape(len(live),-1)==0).all(1)
        valid &= (uv[:,12,0]>6)&(uv[:,12,0]<1914)&(uv[:,12,1]>10)&(uv[:,12,1]<1070)
        for j in np.flatnonzero(valid):
            edges = uv[j]
            if np.ptp(edges[:,1])<12:
                continue
            sides[live[j]].append((pid,side,s,edges))
    return sides


def upright_read(image,boxes,side,xy):
    """Locate a dark print on light board by the half-height of its blurred transition."""
    from scipy.ndimage import gaussian_filter1d
    clear = ~pixels.blocked(xy,boxes)
    clear &= (xy[:,1]>1)&(xy[:,1]<1078)
    clear &= (xy[:,0]>5)&(xy[:,0]<1914)
    if clear.sum()<7:
        return None
    axis = np.arange(-64,65)
    ux,uy = xy[clear].T
    x = ux[:,None]+side*axis
    traces = cv2.remap(image,x.astype("f"),np.broadcast_to(uy[:,None],x.shape).astype("f"),
                       cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    y = gaussian_filter1d(np.median(traces,axis=0).astype(float),1.7)
    delta = y[:-10]-y[10:]
    j = int(np.argmax(delta[8:-8]))+13
    if abs(j-64)>47:
        return None
    half = min(24,j-1,len(y)-j-2)
    lo,hi = np.median(y[j-half:j-half+5]),np.median(y[j+half-4:j+half+1])
    mark = (lo+hi)*.5
    crossings = np.where((y[:-1]>mark)&(y[1:]<=mark))[0]
    if lo-hi<14. or not crossings.size:
        return None
    pos = int(crossings[np.argmin(abs(crossings-j))])
    dx = (pos-64+(mark-y[pos])/(y[pos+1]-y[pos]))*side
    # Confirm contrast independently along the exposed height.
    h = min(half,15)
    valid = traces[:,max(0,pos-h)].astype(float)-traces[:,min(128,pos+h)]>10.
    if valid.sum()<.48*len(ux) or abs(dx)>48 or not 2<np.median(ux)+dx<1917:
        return None
    return dx,lo-hi,int(valid.sum()),int(clear.sum()),y


def balance_scan(w,k):
    """Measure both annuli and neighbouring verticals on unmodified source exposures."""
    from . import ptz_ring_check as ring
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    c,path = ground.original(w,k)
    boxes,stamp = pixels.people(w,c.pts)
    require(np.array_equal(stamp,c.pts),"unmatched mask time")
    areas = ring.contour_grid(f,c,w["houses"])
    sides = upright_grid(f,c,w["panels"])
    use = np.array([i in areas or i in sides for i in range(len(c.pts))])
    traces,printed,bands = [],[],[]
    for lo,hi in fit.ranges(use,45):
        for offset,planes,gate in frames(w,c.pts[lo:hi+1]):
            i = lo+offset
            hidden = boxes[i]+w["hud"]+([gate["xy_bounds"]] if gate else [])
            for pid,side,s,xy in sides.get(i,()):
                row = upright_read(planes[0],hidden,side,xy)
                if row:
                    printed.append([i,pid,side,s[12],*xy[12],*row[:4]])
                    traces.append(row[-1])
            for pid,outer,small,big in areas.get(i,()):
                # measure_band uses only the rim for the inner disk.
                m = ring.measure_band(planes[0],hidden,outer,small,big)
                bands.append([i,pid,*m])
    save_arrays(w["balance_dir"]/(k+".npz"),pts=c.pts,panels=np.array(printed).reshape(-1,10),
                traces=np.array(traces).reshape(-1,129),bands=np.array(bands).reshape(-1,len(ring.BAND_COLUMNS)),
                source=w["source_sha256"],mask=w["mask_hash"],camera=digest(path),field=w["field"])
    return k,len(printed),len(bands)


def stripe_centre(profiles):
    """A blurred stripe on a sloped background. Check both half-contrast crossings."""
    from scipy.optimize import least_squares
    from scipy.special import ndtr

    y = profiles[np.isfinite(profiles).all(1)]
    if len(y)<16:
        return None
    x = np.arange(-20.,21.)
    y = y-(y[:,4:10].mean(1)+y[:,31:37].mean(1))[:,None]*.5
    gradient = y[:,:6].mean(1)-y[:,-6:].mean(1)
    y = y[(abs(gradient-np.median(gradient))<6)&(np.ptp(y,axis=1)<55)]
    if len(y)<16:
        return None
    z = np.median(y,axis=0)

    def loss(params):
        base,slope,amp,centre,half,sigma = params
        stripe = ndtr((x-centre+half)/sigma)-ndtr((x-centre-half)/sigma)
        return base+slope*x-amp*stripe-z

    start = np.argmin(z[12:29])-8
    result = least_squares(loss,[0.,.03,np.clip(-z[start+20],1.,24.),start,2.,1.5],
        bounds=([-15,-.45,.1,-11,.45,.65],[15,.45,30,11,9.,4.8]),
        loss="soft_l1",f_scale=.42,ftol=2.e-5,max_nfev=150)
    b,s,a,m,h,sigma = result.x
    depth = a*(2*ndtr(h/sigma)-1)
    rms = np.sqrt(np.mean(result.fun**2))
    if not result.success or depth<=1.2 or rms>=.23*depth:
        return None
    edges = []
    for sign in (1,-1):
        v = sign*(b+s*x-z-depth*.5)
        hits = np.flatnonzero((v[1:]>=0)&(v[:-1]<0))
        if not len(hits):
            return None
        j = hits[np.argmin(abs(x[hits]-m+sign*h))]
        edges.append(x[j]-v[j]/(v[j+1]-v[j]))
    if edges[1]<=edges[0] or abs(.5*sum(edges)-m)>=1.:
        return None
    return m,depth,rms,*edges,len(y)


def between_stripes(rows, centre, ordinate):
    """Interpolate between two independently observed ice marks on the same column."""
    if len(rows)!=2:
        return None
    ordered = sorted(rows,key=lambda r:r[0]+r[1])
    (a,da),(b,db) = ordered
    if b+db-a-da < 40. or not a+da<ordinate<b+db:
        return None
    fraction = (ordinate-a-da)/(b+db-a-da)
    return centre,ordinate,da*(1.-fraction)+db*fraction,fraction


def contact_entry(w,k,f,c):
    """Find a continuous bracket from the cut. A mask foot is only a sampling site.

    Keep the observed profiles on the original clock. Neither tracked sensor
    points nor the blade pixels used to assess the cut enter these readings.
    """
    keys = []
    for label in w["stripes"]:
        choices = [key for key,p in f.paths.items()
                   if p["label"]==label and p["kind"]==0 and p["layer"]=="ice"]
        require(len(choices)==1,"invalid contact reference")
        keys.append(choices[0])
    require(len(set(keys))==2,"two distinct stripes required")
    boxes,stamp = pixels.people(w,c.pts)
    require(np.array_equal(stamp,c.pts),"mask clock")
    xyz = np.stack([f.exact(key,np.linspace(0.,1.,1025)) for key in keys])
    columns = np.arange(8,1918,4,dtype=np.float32)
    raw,sites,measurements = [],[],[]
    for i,planes,gate in frames(w,c.pts):
        visible = [p for p in boxes[i] if 460<p[3]<1078 and p[0]<1400 and p[2]>530]
        if not visible:
            break
        left,_,right,y = max(visible,key=lambda p:p[3]-p[1])
        x = .5*(left+right)
        blocked = boxes[i]+w["hud"]+([gate["xy_bounds"]] if gate else [])
        q = c.project(f.core,np.full(2*xyz.shape[1],i),xyz.reshape(-1,3))
        pair,profiles = [],[]
        for pid,(uv,status) in enumerate(zip(q["uv"].reshape(2,-1,2),q["status"].reshape(2,-1))):
            pixels_ok = uv[status==0]
            if len(pixels_ok)<2:
                break
            if pixels_ok[0,0]>pixels_ok[-1,0]:
                pixels_ok = pixels_ok[::-1]
            if np.any(np.diff(pixels_ok[:,0])<=0):
                break
            pred = np.interp(columns,*pixels_ok.T,left=np.nan,right=np.nan)
            hidden = ~np.isfinite(pred)|(pred<22)|(pred>1056)
            for x1,y1,x2,y2 in blocked:
                hidden |= (columns>x1-6)&(columns<x2+6)&(pred>y1-25)&(pred<y2+25)
            yy = (np.nan_to_num(pred)[:,None]+np.arange(-20,21)).astype("f")
            xx = np.broadcast_to(columns[:,None],yy.shape).copy()
            stripe = cv2.remap(planes[0].astype("f"),xx,yy,cv2.INTER_LINEAR)
            stripe[hidden] = np.nan
            profiles.append(stripe)
            anchors = []
            for start in range(0,1920,640):
                region = (columns>=start)&(columns<start+640)
                hit = stripe_centre(stripe[region])
                if hit is not None:
                    mid = float(np.median(columns[region&~hidden]))
                    anchors.append((mid,hit[0]))
                    measurements.append([i,pid,mid,*hit])
            if len(anchors)>=2:
                xx0,dy = np.array(anchors).T
                estimate = np.interp(x,columns,pred)
                if np.isfinite(estimate) and np.ptp(dy)<4.:
                    pair.append((estimate,np.interp(x,xx0,dy)))
        if len(profiles)==2:
            raw.append(profiles)
        result = between_stripes(pair,x,y)
        if result is None:
            break
        sites.append([i,*result])
    save_arrays(w["destination"]/(k+"_stripes.npz"),pts=c.pts[:len(raw)],columns=columns,
                profiles=np.asarray(raw),measurements=np.asarray(measurements),sites=np.asarray(sites),
                references=np.asarray(keys),source=w["source_sha256"],mask=w["mask_hash"],
                camera=digest(w["frozen"]/"solution"/(k+".npz")))
    require(len(sites)>=6,"no continuous two-stripe support at entry")
    return np.asarray(sites)
