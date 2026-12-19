"""Adjust continuous PTZ from named, stationary ink on the same frozen venue.

No human annotations enter the solver. Bind every reading to its own rolling
row and take temporal differences only over uninterrupted, identical spans.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import maximum_filter1d

from . import ptz_autofit as auto, ptz_local_fit as fit, ptz_joint_repair as joint
from .ptz_experiment import save_arrays
from ..review import ptz_review_audit as audit, ptz_replay as replay, ptz_pixels
from ..review.ptz_geometry import house_centers
from ..review.ptz_inputs import require, digest, read
from ..review.ptz_audit import save_json


def clock_links(words, lookback):
    """Match ptz_print_groups.alarms, including the first incomplete history."""
    require(lookback >= 1, "empty print history")
    trails = {}
    first = np.full(len(words), -1, dtype=int)
    for i, row in enumerate(words):
        key = row["label"], row["word"], row["part"]
        trail = trails.setdefault(key, [])
        if trail:
            diff = int(row["frame"]) - int(words[trail[-1]]["frame"])
            require(diff > 0, "duplicate or reversed print address")
            if diff != 1:
                trail.clear()
        if trail:
            first[i] = trail[0]
        trail.append(i)
        if len(trail) > lookback:
            trail.pop(0)
    return first


def signals(w, words):
    step, (a, b) = w["step"], w["tb"]
    cfg = w["print_groups"]
    first = clock_links(words, max(1, round(.2 * b / (step*a))))
    values = np.c_[words["dx"], words["dy"]]
    jump = values - values[first]
    jump[first < 0] = np.nan
    return first, np.c_[values, jump], np.repeat([cfg["alarm_px"], cfg["jump_px"]], 2)


def addresses(w, words, pts):
    first, values, limits = signals(w, words)
    out = {}
    for i, r in enumerate(words):
        name = "/".join(r[k] for k in ("label", "word", "part"))
        for j, code in enumerate(("dx", "dy", "change_dx", "change_dy")):
            if np.isfinite(values[i, j]):
                ref = int(pts[words[first[i]]["frame"]]) if j >= 2 else -1
                out[name+"/"+code, int(pts[r["frame"]]), ref] = (float(values[i, j]), float(limits[j]))
    return out


def word_rows(f, c, coarse, mag, words):
    count = len(words)
    frame = words["frame"]
    phys = auto.physical_rows(f, frame, words["path"], words["station"],
                              np.c_[words["x"], words["y"]], np.zeros((count, 2)),
                              np.ones(count), np.zeros(count))
    result = []
    for axis in np.eye(2):
        phys["n"][:] = axis
        matrix, error, _ = fit.matrix(c, coarse, f, mag, phys)
        require(abs(error).max() < .001, "print anchor differs from original projection")
        result.append(matrix)
    return result


def regional_bounds(w, f, a, c, coarse, mag, base, active, keep):
    """Also protect the median strokes of every board zone and their original time baselines."""
    from collections import defaultdict
    n = len(c.pts)
    horizon = max(1,round(.2*w["tb"][1]/w["step"]/w["tb"][0]))
    # Include both ends even when only one falls in the update support.
    guard = maximum_filter1d(active.astype(int),2*horizon+1).astype(bool)
    select = (a["family"]==5) & ~a["fixed"] & guard[a["frame"]]
    ids = np.flatnonzero(select)
    if not len(ids):
        return
    key = np.stack([a["group"][ids], np.clip(a["uv"][ids,0]//480,0,3).astype(int),
                    a["frame"][ids]], axis=1)
    for axis in (0,1):
        valid = np.flatnonzero(abs(a["normal"][ids,axis])>.76)
        if not len(valid):
            continue
        u, index, counts = np.unique(key[valid],axis=0,return_inverse=True,return_counts=True)
        order = np.lexsort((base["duv"][ids[valid],axis],index))
        middle = np.cumsum(counts)-1-(counts-1)//2
        mid = np.stack([middle,middle-(counts%2==0)],axis=1)[counts>=3]
        if not len(mid):
            continue
        central = ids[valid[order[mid.ravel()]]]
        weights = np.ones(len(central))
        direction = np.broadcast_to(np.eye(2)[axis],(len(central),2))
        sel = auto.physical_rows(f,a["frame"][central],a["path"][central],
                                 base["station"][central],a["uv"][central],direction,weights,weights)
        B,err,_ = fit.matrix(c,coarse,f,mag,sel)
        B = .5*(B[0::2]+B[1::2])[:,keep]
        y = -.5*(err[0::2]+err[1::2])
        limit = w["print_groups"]["alarm_px"]
        cap = np.where(abs(y)<=limit,limit-.10,abs(y)+.12)
        yield B,y-cap,y+cap
        origin = []
        history = defaultdict(list)
        for i,(gid,zone,t) in enumerate(u[counts>=3]):
            seq = history[gid,zone]
            if seq and t != seq[-1][0]+1:
                seq.clear()
            if seq:
                origin.append((seq[0][1],i))
            seq.append((t,i))
            if len(seq)>horizon:
                seq.pop(0)
        if origin:
            l,r = np.asarray(origin).T
            jump = y[r]-y[l]
            lim = w["print_groups"]["jump_px"]
            width = np.where(abs(jump)<=lim,lim-.12,abs(jump)+.15)
            yield B[r]-B[l],jump-width,jump+width


def solve(w, k, f, a, c, base, words):
    if not len(words):
        return None
    first, values, limits = signals(w, words)
    alarms = abs(values) > limits
    if not alarms.any():
        return None
    frame = words["frame"]
    live = np.zeros(len(c.pts), bool)
    live[frame[alarms.any(1)]] = True
    live[frame[first[alarms[:, 2:].any(1)]]] = True
    reach = np.pad(fit.recovery.taper(live, 9), 2, mode="edge")
    stride = round(w["step"]*w["tb"][0]/w["tb"][1]/c.dt)
    require(stride in (1,2,4,8,16) and len(c.ctrl)==stride*(len(reach)-1)+1,
            "unsupported PTZ basis")
    coarse = replace(c, ctrl=c.ctrl[::stride], dt=c.dt*stride)
    keep = np.flatnonzero(np.repeat(reach > 0, 3))
    active = maximum_filter1d((reach > 0).astype(int), 9)[2:-2].astype(bool)
    focal = np.exp(coarse.ctrl[:, 2])
    mag = np.c_[focal, focal, np.full(len(focal), 960.)]
    # Sparse quadratic programme on actual pan, tilt and log focal knots.
    D = fit.recovery.nav.difference(len(coarse.ctrl))
    D2 = fit.recovery.nav.difference(len(coarse.ctrl)-1) @ D
    H = 6. * (D.T @ D) + 20. * (D2.T @ D2) + sparse.eye(coarse.ctrl.size) * .15
    H = H.tocsr()[keep][:, keep]
    g = np.zeros(len(keep))
    guards, lo, hi = [], [], []
    def bound(matrix, low, high):
        guards.append(matrix.tocsr())
        lo.append(np.minimum(low, 0.))
        hi.append(np.maximum(high, 0.))
    size = np.repeat(reach, 3)[keep] * 2.
    bound(sparse.eye(len(keep)), -size, size)

    # Include all original eligible measurements in the objective. A previously
    # fitted central spot remains a read-only guard, never a target.
    anchors = auto.anchors(f, a, base)
    rows = active[anchors["frame"]]
    selected = {key: val[rows] for key, val in anchors.items()}
    matrix, error, mass = fit.matrix(c, coarse, f, mag, selected)
    matrix = matrix[:, keep]
    ix = np.r_[np.arange(len(a["frame"])), np.flatnonzero(a["fixed"])][rows]
    old = abs(base["err"][ix])
    fixed = a["fixed"][ix]
    excluded = house_centers(f)[a["path"][ix]]
    weight = np.where(excluded, 0., mass / (1.+(error/2.)**2))
    H += matrix.T.multiply(weight) @ matrix
    g += matrix.T @ (weight * error)
    # Preserve the original branch and station. Protect fixed landmarks
    # using their two-dimensional radius, not two independent 4 px boxes.
    radius = np.where(old < 4., np.minimum(3.99, old+.95), old+.65)
    if w.get("print_profile", "regional") == "conservative":
        room = np.maximum(0., radius-old) / np.sqrt(2.)
        bound(matrix, np.where(fixed, -room, -radius-error), np.where(fixed, room, radius-error))
    else:
        bound(matrix[~fixed], (-radius-error)[~fixed], (radius-error)[~fixed])
        # Keep each pair within a polygon inscribed in the allowed circle.
        # Allow the original coordinates and recheck the exact norm on replay.
        paired = np.flatnonzero(fixed)
        if len(paired):
            x,y = np.split(paired,2)
            require(np.array_equal(ix[x],ix[y]), "unpaired landmark")
            for theta in np.arange(12)*np.pi/12:
                u,v = np.cos(theta),np.sin(theta)
                offset = u*error[x]+v*error[y]
                cap = radius[x]*np.cos(np.pi/24)
                bound(u*matrix[x]+v*matrix[y],-cap-offset,cap-offset)
        for B,lower,upper in regional_bounds(w,f,a,c,coarse,mag,base,active,keep):
            bound(B, lower,upper)
    idx, pairs, cadence = auto.shot_flow(w, k, c)
    for A, low, high, _ in joint.motion_limits(f, coarse, c, mag, idx, pairs, cadence, active):
        bound(A[:, keep], low, high)

    xy = [x[:, keep] for x in word_rows(f, c, coarse, mag, words)]
    matrices = xy + [m-m[first] for m in xy]
    target, demand, ids = [], [], []
    for col, A in enumerate(matrices):
        valid = np.isfinite(values[:, col])
        value = values[valid, col]
        limit = limits[col]
        cap = np.where(abs(value) <= limit, limit-.08, abs(value)+.15)
        if col < 2:
            cap = np.where(abs(value) < 4., np.minimum(cap, 3.96), cap)
        bound(A[valid], value-cap, value+cap)
        bad = np.flatnonzero(alarms[:, col])
        if len(bad):
            target.append(sparse.diags(np.sign(values[bad, col])) @ A[bad])
            # Aim well inside the limit. Being barely on the other side of
            # an alarm threshold is not the optimization objective.
            demand.extend(np.minimum(abs(values[bad, col])-limit+1.1, 2.5))
            ids.extend(frame[bad])
    T = sparse.vstack(target, format="csr")
    amount = np.asarray(demand)
    delta = fit.constraints_qp(H, g, sparse.vstack(guards, format="csr"),
                               np.concatenate(lo), np.concatenate(hi), T, amount, penalty=120.)
    if delta is None:
        return dict(status="infeasible", alarms=len(amount))
    step = np.zeros(coarse.ctrl.size)
    step[keep] = delta
    correction = replace(coarse,ctrl=step.reshape(-1,3)/mag)
    while correction.dt > c.dt:
        correction = fit.curve.bisect(correction)
    require(correction.ctrl.shape==c.ctrl.shape, "change of native control support")
    return dict(status="solved", alarms=len(amount), step=correction.ctrl, active=active,
                live=live, ids=np.asarray(ids), gain=T@delta, requested=amount)


def frozen(w, k, item, ref, root):
    src = w["out"]/"automatic"/item["selected"]
    raw = w["out"]/(k+"_final_data.npz")
    camera = src/(k+".npz")
    ledger = src/(k+".pixels.npz")
    folder = root/"frozen"/w["scope"]["programme_id"]
    folder.mkdir(exist_ok=True, parents=True)
    target = folder/camera.name
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(camera.read_bytes())
    require(digest(camera) == digest(target) == item["final"]["camera"] and
            digest(ledger) == item["final"]["ledger"], "changed automatic output")
    require(ref["field"] == w["field"] and ref["source"] == w["source_sha256"], "changed scene or media")
    cam = audit.replace_camera(target)
    with np.load(ledger) as q:
        require(str(q["camera_sha256"]) == digest(target) and np.array_equal(q["pts"],cam.pts),
                "changed original measurements")
        readings = q["words"]
    base = replay.arrays(target)
    require(digest(raw) == str(base["data_sha256"]), "changed station set")
    obs = replay.arrays(raw)
    scope = w["shots"][k]
    require(np.array_equal(cam.pts, scope["pts"][scope["live"]]) and
            np.array_equal(cam.pts[obs["frame"]],obs["pts"]) and
            str(obs["field_sha256"])==w["field"] and str(obs["source_sha256"])==w["source_sha256"] and
            np.all(np.diff(cam.pts)==w["step"]) and obs["keep"].all(), "source clock or packet changed")
    return obs, base, cam, readings[readings["status"]=="ok"]


def prepare(w, k, f, a, c, base, words, dest):
    replay.reproject(f, a, c, base)
    model = ptz_pixels.model_samples(c, f)
    require(not model["invalid"].any(), "invalid original motion")
    info = dict(frames=len(c.pts), intervals=len(c.pts)-1, observations=len(a["frame"]),
                good=int((abs(base["err"]) < 4.).sum()), readings=len(words))
    candidate = solve(w, k, f, a, c, base, words)
    if candidate is None:
        info.update(status="unchanged", alarms=0)
    else:
        info.update(status=candidate["status"], alarms=candidate["alarms"])
        if "step" in candidate:
            save_arrays(dest/"step.npz", **candidate)
            info.update(changed=int(candidate["active"].sum()),
                        predicted=float(candidate["gain"].max()), step_hash=digest(dest/"step.npz"))
    return info

def shot(w,k,item,ref,root,stage):
    cv2.setNumThreads(1)
    dest = root/w["scope"]["programme_id"]/k
    dest.mkdir(exist_ok=True,parents=True)
    f = audit.field(w)
    f.core.motion_projection_threads = 1
    a, base, c, words = frozen(w,k,item,ref,root)
    signature = dict(camera=item["final"]["camera"], ledger=item["final"]["ledger"],
                     field=w["field"], raw=str(base["data_sha256"]), source=w["source_sha256"],
                     policy=w["print_groups"]["sha256"], mask=digest(w["mask"]))
    solve_file = dest/"solve.json"
    profile = w.get("print_profile", "regional")
    if stage == "solve":
        result = prepare(w,k,f,a,c,base,words,dest)
    else:
        info = read(solve_file)
        require(info["signature"]==signature and info["implementation"]==digest(Path(__file__))
                and info["profile"]==profile,
                "stale solver input")
        if info["status"] != "solved":
            result = dict(status=info["status"])
        else:
            from ..review.ptz_print_validation import validate
            require(digest(dest/"step.npz")==info["step_hash"],"changed camera proposal")
            result = validate(w,k,item,f,a,c,base,words,dest)
    save_json(dest/(stage+".json"),dict(result,signature=signature,profile=profile,
                                       implementation=digest(Path(__file__))))
    return result["status"]


def run(args):
    root = audit.root(args.job,args.output)
    parent = audit.root(args.job,args.parent)
    require(root != parent and args.workers > 0, "separate candidate output required")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for arm in ("existing","fresh"):
            report = read(parent/arm/"results.json")
            require(report["safety"],"unverified parent")
            for _,w in audit.jobs(args.job,arm):
                w["print_profile"] = args.profile
                n = w["scope"]["programme_id"]
                ref = report["programmes"][n]
                current = read(w["out"]/"automatic/summary.json")
                require(current["camera"]["sha256"]==ref["camera"],"changed input camera set")
                for k,item in current["shots"].items():
                    task = pool.submit(shot,w,k,item,ref,root,args.stage)
                    pending[task] = n,k
        for task in as_completed(pending):
            print(*pending[task],task.result(),flush=True)
    return 0
