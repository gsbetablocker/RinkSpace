"""Native verticals, local motion and source checks for the shared field refinement."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import cv2
import numpy as np

from .ptz_inputs import require, digest, frames
from .ptz_geometry import field
from .ptz_observations import occluders
from .ptz_admission import load_camera
from .ptz_reconstruction import seed_camera
from .ptz_report import csv_file
from .ptz_replay import arrays
from ..session.ptz_experiment import save_arrays
from ..session.ptz_resection import shot_flow

SCAN = np.arange(-60, 61, dtype="f")
STATIONS = np.linspace(0.08, 0.92, 35)


def borders(f):
    """Straight vertical template boundaries tall enough to measure tilt."""
    for j, path in enumerate(f.paths.values()):
        if path["kind"] != 8 or len(path["vertices"]) != 2:
            continue
        dx, dz = np.ptp(np.array(path["vertices"]), axis=0)
        if dz > 0.005 and dx < 0.025 * dz:
            yield j


def trace(c, f, frame, path, stations=STATIONS):
    xyz = np.empty((len(frame), len(stations), 3))
    for p in np.unique(path):
        xyz[path == p] = f.exact(f.keys[p], stations)
    v = c.project(f.core, np.repeat(frame, len(stations)), xyz.reshape(-1, 3))
    uv = v["uv"].reshape(len(frame), len(stations), 2)
    uv[v["status"].reshape(len(frame), len(stations)) != 0] = np.nan
    return uv


def velocities(w, k, c):
    ix, pair, cut = shot_flow(w, k, c)
    count = np.bincount(ix, minlength=len(c.pts) - 1)
    speed = np.full(len(c.pts), np.nan)
    for i, end in enumerate(count.cumsum()):
        if count[i] >= 24 and not cut[i]:
            v = pair[end - count[i] : end]
            speed[i] = np.median(v[:, 2] - v[:, 0]) / (c.time[i + 1] - c.time[i])
    return speed


def capture(w, k, dest):
    """Read parallel horizontal profiles in the original luma plane at integer source times."""
    c = load_camera(w, k, seed_camera(w, k), "solution")
    f = field(w)
    f.core.motion_projection_threads = 2
    speed = velocities(w, k, c)
    box, _ = occluders(w, c.pts)
    profiles = capture_profiles(w, c, f, box)
    save_arrays(dest, grid=w["grid_hash"], clock=c.pts, **profiles, speed=speed)
    print(dest.parent.name, k, "native verticals", len(profiles["frame"]), flush=True)


def capture_profiles(w, c, f, box, *, colour=False):
    """Raw horizontal profiles of the same physical uprights, at each native PTS."""
    require(len(box) == len(c.pts), "vertical mask clock")
    i, p = np.meshgrid(np.arange(len(c.pts)), list(borders(f)), indexing="ij")
    frame, path = i.ravel(), p.ravel()
    uv = trace(c, f, frame, path, np.array([0.08, 0.92]))
    span = np.abs(np.diff(uv, axis=1)[:, 0])
    margin = 15 if colour else 61
    mask = (
        np.isfinite(uv).all((1, 2))
        & (span[:, 1] > (27 if colour else 34))
        & (span[:, 0] < 0.25 * span[:, 1])
        & (uv[:, :, 0] > margin).all(1)
        & (uv[:, :, 0] < 1919 - margin).all(1)
        & (uv[:, :, 1] > 1).all(1)
        & (uv[:, :, 1] < 1078).all(1)
    )
    frame, path = frame[mask], path[mask]
    uv = trace(c, f, frame, path)
    require(np.isfinite(uv).all(), "vertical projection")
    scan = SCAN[18:-18] if colour else SCAN
    shape = (len(uv), len(STATIONS), len(scan))
    strips = np.zeros(shape, np.uint8)
    if colour:
        chroma = np.zeros((*shape, 2), np.uint8)
    cuts = np.searchsorted(frame, np.arange(len(c.pts) + 1))
    if len(frame):
        for i, y, _ in frames(w, c.pts):
            ii = slice(cuts[i], cuts[i + 1])
            if ii.stop == ii.start:
                continue
            ref = uv[ii].reshape(-1, 2)
            x = ref[:, 0:1] + scan
            v = np.broadcast_to(ref[:, 1:2], x.shape)
            take = cv2.remap(y[0], x.astype('f'), v.astype('f'), cv2.INTER_LINEAR)
            for x0, y0, x1, y1 in box[i] + w["hud"]:
                take[(x >= x0 - 1) & (x <= x1 + 1) & (v >= y0 - 1) & (v <= y1 + 1)] = 0
            if colour:
                take[(x < 2) | (x > 1917) | (v < 2) | (v > 1077)] = 0
                for j in (0, 1):
                    co = cv2.remap(y[j+1], ((x-.5)*.5).astype('f'), ((v-.5)*.5).astype('f'), cv2.INTER_LINEAR)
                    co[take == 0] = 0
                    chroma[ii, :, :, j] = co.reshape(-1, len(STATIONS), len(scan))
            strips[ii] = take.reshape(-1, len(STATIONS), len(scan))
    packet = dict(frame=frame, path=path, uv=uv, raw=strips)
    if colour:
        packet.update(chroma=chroma, scan=scan, stations=STATIONS)
    return packet


def shoulders(raw):
    """Measure each scan in native code values. Retain both shoulders of a motion-blurred step."""
    from scipy.ndimage import gaussian_filter1d

    y = gaussian_filter1d(raw.astype('f'), 1.35, axis=-1)
    left, right = np.median(y[:, :, :14], axis=-1), np.median(y[:, :, -14:], axis=-1)
    span = right - left
    scale = np.maximum(1.0, abs(span))
    z = (y - left[:, :, None]) * (np.sign(span) / scale)[:, :, None]
    ok = (np.min(raw, axis=-1) > 0) & (abs(span) >= 35.0) & (np.maximum(left, right) >= 146.0)
    ok &= (np.ptp(y[:, :, :14], axis=-1) < 12.0) & (np.ptp(y[:, :, -14:], axis=-1) < 12.0)
    ok &= np.max(np.maximum.accumulate(z, axis=2) - z, axis=2) < 0.135
    values = []
    for q in (0.1, 0.5, 0.9):
        cross = (z[:, :, :-1] <= q) & (z[:, :, 1:] > q)
        i = cross.argmax(2)
        a = np.take_along_axis(z, i[:, :, None], 2)[:, :, 0]
        b = np.take_along_axis(z, (i + 1)[:, :, None], 2)[:, :, 0]
        ok &= cross.sum(2) == 1
        values.append(SCAN[i] + (q - a) / np.maximum(b - a, 1.0e-5))
    low, mid, high = values
    width = high - low
    centre = (low + high) * 0.5
    ok &= (width > 2.0) & (width < 65.0) & (abs(centre) < 30.0)
    return dict(valid=ok, contrast=span, width=width, mid=mid, centre=centre)


def summarise(a):
    """One edge, one exposure. Reject partial clutter, preserve all failed scans separately."""
    n = len(a["frame"])
    pieces = [shoulders(a["raw"][i : i + 500]) for i in range(0, n, 500)]
    if not n:
        return dict(accepted=np.empty(0, bool))
    r = {h: np.concatenate([u[h] for u in pieces]) for h in pieces[0]}
    return stroke_consensus(a, r)


def stroke_consensus(a, r):
    """Fit the stroke using a common vertical extent and slope gate."""
    ok = r["valid"]
    sign = np.sign(np.sum(np.sign(r["contrast"]) * ok, axis=1))
    ok &= sign[:, None] == np.sign(r["contrast"])
    pos = r["centre"]
    y = a["uv"][:, :, 1]

    def mean(v):
        return (v * ok).sum(1) / np.maximum(1, ok.sum(1))

    for _ in range(3):
        offset = mean(pos)
        h = y - mean(y)[:, None]
        slope = mean(h * pos) / np.maximum(mean(h * h), 0.001)
        err = pos - offset[:, None] - slope[:, None] * h
        ok &= abs(err) < 2.5
    scatter = np.sqrt(mean(err**2))
    height = np.ptp(y, axis=1)
    accepted = (ok.sum(1) >= 12) & (mean(h * h) > (0.16 * height) ** 2) & (scatter < 1.2) & (abs(slope) < 0.08)
    r.update(
        accepted=accepted,
        sign=sign,
        slope=slope,
        offset=mean(pos),
        blur=mean(r["width"]),
        half=mean(r["mid"]),
        noise=scatter,
        station=mean(np.broadcast_to(STATIONS, y.shape)),
        height=height,
    )
    return r


def colour_steps(raw,chroma,scan):
    """Locate colour and luma half steps independently on nested source windows.

    A short window can stay on the plain margin of a printed panel when the
    wider reading runs into text. Only use complete windows. The widest
    consistent window determines the address, regardless of the correction
    it suggests. Keep the rejected readings and the inter-channel distance.
    """
    from scipy.ndimage import gaussian_filter1d
    shape=raw.shape[:2]
    require(raw.shape==(*shape,len(scan)) and chroma.shape==(*raw.shape,2)
            and np.array_equal(scan,np.arange(-42,43)),"unexpected colour sampling")
    z=raw.reshape(-1,len(scan))
    uv=chroma.reshape(*z.shape,2)
    N=len(z)
    C=len(scan)//2
    results={k:np.zeros(N,np.float32) for k in ("contrast","centre","width","mid","colour","disagreement")}
    windows=np.zeros(N,np.uint8)
    lower=np.full(N,np.inf)
    upper=-lower
    for r in (14,20,29,42):
        span=slice(C-r,C+r+1)
        m=5 if r<=20 else 8
        take=np.flatnonzero((z[:,span].min(axis=1)>0)&(abs(z[:,C+r].astype(float)-z[:,C-r])>12))
        if not len(take):continue
        x=gaussian_filter1d(z[take,span].astype("f"),.85,axis=1)
        v=gaussian_filter1d(uv[take,span].astype("f"),.85,axis=1)
        a,b=x[:,:m].mean(1),x[:,-m:].mean(1)
        u,w=v[:,:m].mean(1),v[:,-m:].mean(1)
        length=np.linalg.norm(w-u,axis=1)
        k=(abs(b-a)>20)&(length>14)
        k&=(np.maximum(a,b)>123)&(np.maximum(np.ptp(x[:,:m],axis=1),np.ptp(x[:,-m:],axis=1))<7.+.12*abs(b-a))
        if not k.any():continue
        i=take[k]
        y=(x[k]-a[k,None])/(b-a)[k,None]
        colour=np.einsum("nkj,nj->nk",v[k]-u[k,None],(w-u)[k])/length[k,None]**2
        def measure(signal):
            monotone=np.maximum.accumulate(signal,axis=1)
            ok=(np.max(monotone-signal,axis=1)<.22)
            ok&=np.maximum(np.ptp(signal[:,:m],axis=1),np.ptp(signal[:,-m:],axis=1))<.26
            grid=np.arange(len(signal))
            def location(level):
                mask=(signal[:,:-1]<=level)&(signal[:,1:]>level)
                j=mask.argmax(axis=1)
                l,h=signal[grid,j],signal[grid,j+1]
                return j-r+(level-l)/np.maximum(h-l,1.e-5),mask.sum(1)==1
            low,_=location(.10)
            high,_=location(.90)
            centre,unique=location(.50)
            width=high-low
            ok&=unique&(width>1.75)&(width<2*r-m)&(abs(centre)<r-m)
            ok&=(centre>low)&(centre<high)&(abs(centre-(low+high)*.5)<1.2+.13*width)
            ok&=abs(centre)+.55*width+3<r
            return centre,width,ok
        mid,width,ly=measure(y)
        tone,extent,cl=measure(colour)
        gap=tone-mid
        good=ly&cl&(abs(gap)<2.6)&(abs(width-extent)<4.+.35*width)
        j=i[good]
        windows[j]+=1
        centre=(mid+tone)*.5
        lower[j]=np.minimum(lower[j],centre[good])
        upper[j]=np.maximum(upper[j],centre[good])
        for h,val in (("mid",mid),("colour",tone),("centre",centre),("width",width),("disagreement",gap)):
            results[h][j]=val[good]
        results["contrast"][j]=(b-a)[k][good]
    results.update(windows=windows,valid=(windows>0)&(upper-lower<=1.5))
    return {h:v.reshape(shape)for h,v in results.items()}


def colour_summary(a):
    n=len(a["frame"])
    if not n:return dict(accepted=np.empty(0,bool),ends=np.empty(0,bool))
    chunks=[colour_steps(a["raw"][j:j+160],a["chroma"][j:j+160],a["scan"])for j in range(0,n,160)]
    r={h:np.concatenate([z[h]for z in chunks])for h in chunks[0]}
    fit=stroke_consensus(a,r)
    use=fit["valid"]
    count=use.sum(1)
    # At least six rows with two window sizes or a clean majority
    # spanning more than half the height on the single supported window.
    spread=np.where(use,a["uv"][:,:,1],-np.inf).max(1)-np.where(use,a["uv"][:,:,1],np.inf).min(1)
    fit["accepted"]&=(((use&(r["windows"]>=2)).sum(1)>=6)|((count>=19)&(spread>.54*fit["height"])))
    # A short border can be interrupted by lettering. Label support at
    # both ends separately. Require independent fits in consecutive frames
    # without filling any gap or borrowing a position from another image.
    ends=(~fit["accepted"])&(count>=5)&(use[:,:9].sum(1)>=2)&(use[:,-9:].sum(1)>=2)
    ends&=(spread>.70*fit["height"])&(fit["noise"]<.85)&(abs(fit["slope"])<.065)
    run=ends|fit["accepted"]
    order=np.lexsort((a["frame"],a["path"]))
    link=(np.diff(a["path"][order])==0)&(np.diff(a["frame"][order])==1)
    link&=(np.diff(fit["sign"][order])==0)&(abs(np.diff(fit["offset"][order]))<2.5)
    link&=run[order[:-1]]&run[order[1:]]
    good=link[:-1]&link[1:]
    repeated=np.zeros(len(ends),bool)
    for j in range(3):repeated[order[j:j+len(good)][good]]=True
    fit["ends"]=ends&repeated
    return fit


def blur_midpoints(raw,centre,width):
    """Luma transition levels at fixed dual-channel addresses in original pixels.

    Estimate each plateau outside the measured transition. A complementary
    pair cancels an odd-shaped intensity response. For strong blur, also
    estimate the full span centre by fitting the even quadratic part of the
    inverse response. Neither the PTZ prediction nor other frames enter the
    choice of crossing.
    """
    from scipy.ndimage import gaussian_filter1d

    require(raw.shape==(len(centre),85) and width.shape==centre.shape,"invalid blur scans")
    n=len(raw)
    idx=np.arange(n)
    radius=np.clip(np.rint(.60*width+4),5,34).astype(int)
    left=np.rint(centre).astype(int)+42-radius
    right=np.rint(centre).astype(int)+42+radius
    lo,hi=np.clip(left,2,82),np.clip(right,2,82)
    y=raw.astype("f")
    m=np.arange(-2,3)
    dark=y[idx[:,None],lo[:,None]+m]
    bright=y[idx[:,None],hi[:,None]+m]
    low,high=dark.mean(1),bright.mean(1)
    span=high-low
    ok=(abs(span)>18)&(np.minimum(dark.min(1),bright.min(1))>0)&(left==lo)&(right==hi)
    t=(y-low[:,None])/np.where(abs(span)>1,span,1)[:,None]
    t=gaussian_filter1d(t,.7,axis=1)
    scan=np.arange(-42,42)
    levels=[]
    for level in (.05,.1,.25,.5,.75,.9,.95):
        cross=(t[:,:-1]<level)&(t[:,1:]>=level)
        expected=centre+width*(level-.5)/.8
        j=np.argmin(np.where(cross,abs(scan+.5-expected[:,None]),1.e5),axis=1)
        a=t[idx,j]
        p=scan[j]+(level-a)/np.maximum(1.e-6,t[idx,j+1]-a)
        ok&=cross[idx,j]&(j>=lo-2)&(j<=hi+1)
        levels.append(p)
    v=np.asarray(levels).T
    ok&=np.all(np.diff(v,axis=1)>0,axis=1)
    avg=np.column_stack((v[:,3],.5*(v[:,2]+v[:,4]),.5*(v[:,1]+v[:,5]),.5*(v[:,0]+v[:,6])))
    # Equal weight per symmetric pair, extrapolate from |2p-1|<=0.9 to 1.
    design=np.column_stack((np.ones(4),np.square([0.,.5,.8,.9])))
    quadratic=avg@(np.ones(2)@np.linalg.pinv(design))
    ok&=(abs(avg-centre[:,None])<6.).all(1)&(abs(quadratic-centre)<np.maximum(2.,.26*width))
    moderate=np.clip((width-6.)/8.,0.,1.)
    strong=np.clip((width-18.)/12.,0.,1.)
    x=avg[:,2]+strong*(quadratic-avg[:,2])
    def bounded(values):
        return np.where(ok,values,centre)
    return dict(supported=ok,half=bounded(avg[:,0]),symmetric=bounded(avg[:,2]),outer=bounded(avg[:,3]),
                quadratic=bounded(quadratic),adaptive=bounded(centre+moderate*(x-centre)))


def blur_summary(a,z):
    """Keep exactly the same rows for the direct and the blur-aware comparisons."""
    active=z["accepted"]|z["ends"]
    if not active.any():return dict(accepted=active)
    i,k=np.nonzero(z["valid"]&active[:,None])
    parts=[]
    for start in range(0,len(i),32000):
        ix=i[start:start+32000],k[start:start+32000]
        parts.append(blur_midpoints(a["raw"][ix],z["centre"][ix],z["width"][ix]))
    r={}
    for h in parts[0]:
        x=np.zeros_like(z["valid"]) if h=="supported" else z["centre"].copy()
        x[i,k]=np.concatenate([w[h]for w in parts])
        r[h]=x
    return dict(accepted=active,**r)


def edge_error(f, c, a, r):
    """Horizontal error at constant measured image row, with original rolling projection."""
    ii = np.flatnonzero(r["accepted"])
    if not len(ii):
        return np.empty(0)
    p = trace(c, f, a["frame"][ii], a["path"][ii])
    uv = a["uv"][ii]
    dx, dy = np.moveaxis(np.gradient(p, axis=1), 2, 0)
    error = uv[:, :, 0] + r["centre"][ii] - p[:, :, 0] - (uv[:, :, 1] - p[:, :, 1]) * dx / dy
    mask = r["valid"][ii]
    require(np.isfinite(error[mask]).all(), "vertical replay")
    return np.sum(error * mask, axis=1) / mask.sum(1)


def timing_samples(f, c, a):
    """Project the same verticals at ±1 ms, eliminating one common translation per exposure."""
    select = np.flatnonzero(a["accepted"])
    if not len(select):
        return np.empty(0)
    obs = []
    for sign in (-1, 1):
        rig = c.rig.copy()
        rig[37] += sign * 0.001
        p = trace(replace(c, rig=rig), f, a["frame"][select], a["path"][select])
        uv = a["uv"][select]
        dx, dy = np.moveaxis(np.gradient(p, axis=1), 2, 0)
        obs.append(p[:, :, 0] + (uv[:, :, 1] - p[:, :, 1]) * dx / dy)
    weight = a["valid"][select]
    h = uv[:, :, 1]
    h = h - (h * weight).sum(1)[:, None] / weight.sum(1)[:, None]
    return np.sum(weight * h * (obs[1] - obs[0]) * 0.5, axis=1) / np.sum(weight * h * h, axis=1)


def timing_fit(x, y, pid):
    """Robust common slope in ms, absorbing the static tilt of each printed edge."""
    good = np.isfinite(x + y)
    x, y, pid = x[good], y[good], pid[good]
    if not len(x):
        return 0.0, 0.0
    v = np.ones(len(x))
    path = np.unique(pid, return_inverse=True)[1]

    def centre(z):
        return z - (np.bincount(path, z * v) / np.maximum(np.bincount(path, v), 1.0e-10))[path]

    dt = 0.0
    for _ in range(12):
        u, w = centre(x), centre(y)
        info = u @ (v * u)
        dt = (u @ (v * w)) / max(info, 1.0e-9)
        v = 1.0 / (1.0 + ((w - dt * u) / 0.008) ** 2)
    return dt, info


def evaluation(w, k, spec, src, out, folders, readout, side, *, evidence=None):
    """Replay every source exposure and interval. Keep supplemental samples out of the primary count."""
    from .ptz_replay import model_samples, motion
    from .ptz_geometry import residuals
    from . import ptz_joint as ji
    from ..session import ptz_balance as bs, ptz_joint as pj, ptz_parallax as pa

    name = w["scope"]["programme_id"]
    b, _ = pj.restore(w, k, src / name)
    b.f.core.motion_projection_threads = 3
    scene = pa.ring_directions(b, spec["targets"])
    with np.load(src / name / (k + "_packet.npz")) as pack:
        ids = pack["ids"]
        n = len(pack["original"])
    a = arrays((evidence or out) / name / (k + "_border.npz"))
    require(str(a["grid"]) == w["grid_hash"] and np.array_equal(a["clock"], b.c.pts), "border grid")
    data = {}
    extended = False
    for variant, folder in folders.items():
        if not side and variant in ("timing", "pan"):
            continue
        path = out / folder / name / (k + ".npz")
        z = arrays(path)
        if variant != "timing" and side and not extended:
            bs.extend(b, bs.edge_rows(a, 3.0))
            extended = True
        delta = z["delta"].copy()
        if readout is not None:
            require(abs(z["rig"][37] - readout) < 1.0e-12, "shared readout")
            delta[13] += (readout - b.c.rig[37]) / b.units[13]
        c = ji.check_camera(w, k, {"units": b.units}, dict(z, delta=delta))
        require(np.array_equal(c.ctrl, b.camera(z["x"], c.rig).ctrl), "PTZ replay")
        f = scene.shifted(b, delta[pj.NC :])
        require(len(z["station"]) == len(b.a["row"]), "new sample count")
        fixed = dict(b.a, station=z["station"], radius=np.zeros(len(z["station"])))
        substitutions = z.get("material_ids", np.empty(0, int))
        if len(substitutions):
            require(
                len(np.unique(substitutions)) == len(substitutions)
                and ((substitutions >= 0) & (substitutions < b.n_current)).all()
                and not np.isin(substitutions, ids).any()
                and not fixed["fixed"][substitutions].any()
                and np.array_equal(fixed["path"][substitutions], z["material_before"]),
                "material audit support",
            )
            fixed["path"] = fixed["path"].copy()
            fixed["path"][substitutions] = z["material_after"]
        err = residuals(f, fixed, c, init=z["station"])["err"]
        require(np.isfinite(err).all() and np.allclose(err, z["err"], atol=1.0e-6, rtol=0.0), "full replay")
        audit = {}
        if len(substitutions):
            # Compare all versions on the original identities. Keep the new identities in a parallel ledger.
            a0 = {h: b.a[h][substitutions] for h in pj.MATERIAL}
            old = residuals(f, a0, c, init=z["material_initial"])["err"]
            require(np.isfinite(old).all(), "invalid original-label replay")
            audit.update(material_ids=substitutions, material_error=err[substitutions])
            err[substitutions] = old
        m = model_samples(c, f)
        mv = motion(w, k, c, f)
        mid = m["midpoint_px"][:-1]
        require(
            not m["invalid"].any()
            and np.isfinite(mid).all()
            and len(mid) == len(mv["flow_median"]) == len(c.pts) - 1,
            "invalid interval",
        )
        extra = err[n + len(ids) :]
        replay = dict(
            pts=c.pts,
            grid=w["grid_hash"],
            ctrl=c.ctrl,
            rig=c.rig,
            delta=delta,
            err=ji.combined(err[: n + len(ids)], ids, n),
            pair=np.c_[err[ids], err[n : n + len(ids)]],
            extra=extra,
            mid=mid,
            flow=mv["flow_median"],
            support=mv["flow_n"],
            drift=mv["slow_drift"],
            vertical=edge_error(f, c, a, a),
            solution=digest(path),
            **audit,
        )
        target = out / name / (k + "_replay_" + variant + ".npz")
        save_arrays(target, **replay)
        data[target.relative_to(out).as_posix()] = digest(target)
    print(name, k, n, "source rows", len(extra), "new vertical samples", len(mid), "intervals", flush=True)
    return data


def trials(out):
    from .ptz_inputs import read

    main = read(out / "iterations.json")[-1]
    extra = read(out / "protected/iterations.json")[-1]
    require(main["stop"] and extra["stop"], "unfinished physical trials")
    coupled = read(out / "coupled/iterations.json")[-1]
    require(coupled["stop"], "unfinished coupled fit")
    return dict(
        timing="timing",
        pan="pan",
        ring=main["folder"],
        guard="protected/" + extra["folder"],
        mix="selected",
        coupled="coupled/" + coupled["folder"],
        joint="limit",
    )


def replay(tasks, groups, tie, spec, src, out, workers):
    from concurrent.futures import ThreadPoolExecutor
    from .ptz_inputs import read
    from .ptz_audit import save_json

    folders = trials(out)
    readouts = read(out / "readout.json")
    files = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(evaluation, tasks[pg], k, spec, src, out, folders, readouts.get(h[1]), h[1] in tie)
            for (pg, k), h in groups.items()
        ]
        for fut in jobs:
            files.update(fut.result())
    save_json(
        out / "replay.json",
        dict(
            history=digest(out / "iterations.json"),
            protected=digest(out / "protected/iterations.json"),
            selection=digest(out / "selection.json"),
            regions=digest(out / "regions.json"),
            files=files,
        ),
    )


VERSIONS = ("base", "prior", "timing", "pan", "ring", "guard", "mix", "coupled", "joint")


def same_exposures(rows, frame, ice, states):
    """One entry per exposure supported by both a measured fast vertical and ice."""
    by_frame = defaultdict(list)
    for r in rows:
        if abs(r["speed"]) >= 800.0:
            by_frame[int(r["pts"])].append(r)
    if not by_frame:
        return []
    pts = states["base"]["pts"]
    indices = np.flatnonzero(ice)
    indices = indices[np.argsort(frame[indices], kind="stable")]
    cuts = np.r_[0, np.bincount(frame[indices], minlength=len(pts)).cumsum()]
    out = []
    for t, entries in sorted(by_frame.items()):
        i = np.searchsorted(pts, t)
        require(i < len(pts) and pts[i] == t, "coincident exposure time")
        take = indices[cuts[i] : cuts[i + 1]]
        if not len(take):
            continue
        row = dict(pts=t, speed=entries[0]["speed"], edges=len(entries), ice=len(take))
        for key, trial in states.items():
            row["edge_" + key] = float(np.median([abs(r[key]) for r in entries]))
            row["ice_" + key] = float(np.percentile(abs(trial["err"][take]), 95))
        out.append(row)
    return out


def read_trials(tasks, groups, tie, spec, ref, src, out, qs, folders, *, parent=None, inspect=None,
                border_source=None, joint_field=False):
    from . import ptz_parallax as pp, ptz_joint as ji
    from .ptz_inputs import read
    from .ptz_report import summary
    from ..session.ptz_joint import NC

    manifest = read(out / "replay.json")
    if parent is None:
        require(manifest["regions"] == digest(out / "regions.json"), "changed regions after replay")
        require(manifest["selection"] == digest(out / "selection.json"), "selection changed after replay")
        require(
            manifest["history"] == digest(out / "iterations.json")
            and manifest["protected"] == digest(out / "protected/iterations.json"),
            "previous replay",
        )
    else:
        require(manifest["fit"] == digest(out / "fit.json"), "fit changed after replay")
    cameras = {}
    proposals = {v: {} for v in ("prior", *folders)}
    local, previous, edges, coincident, alerts = [], [], [], [], []
    metrics = defaultdict(list)
    prior_locations = defaultdict(list)
    for r in pp.rows((parent or src) / "regressions.csv"):
        prior_locations[r["programme"], r["shot"]].append(r)

    def reader(pg, k):
        w = tasks[pg]
        mt = w["shots"][k]["mount"]
        common = dict(programme=pg, shot=k, mount=mt)
        side = groups[pg, k][1] in tie
        raw = arrays(ref / pg / (k + "_base.npz"))
        n = int(raw["primary"])
        prior = arrays(src / pg / (k + "_replay.npz") if parent is None else parent / pg / (k + "_replay_joint.npz"))
        with np.load(src / pg / (k + "_packet.npz")) as a:
            require(np.array_equal(raw["err"], a["original"]), "base row mismatch")
            raw["err"] = a["corrected"]
            raw["rebound"] = np.isin(np.arange(n), a["ids"])
            packet = {h: a[h][:n] for h in ("normal", "fixed", "uv")}
        states = dict(base=raw, prior=prior)
        for v, folder in folders.items():
            if v in ("pan", "timing") and not side:
                states[v] = prior
                continue
            path = out / pg / (k + "_replay_" + v + ".npz")
            require(digest(path) == manifest["files"][path.relative_to(out).as_posix()], "replay changed")
            z = states[v] = arrays(path)
            require(str(z["solution"]) == digest(out / folder / pg / (k + ".npz")), "different solution")
            if parent is not None and not joint_field:
                require(np.array_equal(z["delta"][NC:],prior["delta"][NC:]),"field changed during camera correction")
                if not side:
                    require(all(np.array_equal(z[h],prior[h],equal_nan=True) for h in ("ctrl","rig","err","flow","mid")),
                            "replay changed outside selected installation")
        q = qs[pg, k]
        for v, z in states.items():
            require(
                str(z["grid"]) == w["grid_hash"]
                and np.array_equal(z["pts"], q["pts"])
                and len(z["err"]) == len(raw["err"])
                and np.isfinite(z["err"]).all()
                and len(z["mid"]) == len(z["flow"]) == len(q["pts"]) - 1
                and np.isfinite(z["mid"]).all()
                and np.array_equal(np.isfinite(z["flow"]), z["support"] > 0),
                "row or time coverage",
            )
            if v != "base":
                proposals[v][pg, k] = z["delta"]
                if v in ("timing", "pan"):
                    require(np.array_equal(z["delta"][NC:], prior["delta"][NC:]), "moved field in timing trial")
                cameras[pg, k, v] = ji.check_camera(w, k, q, z)
        for v, z in states.items():
            flagged = ji.local_changes(packet, raw, z)
            alerts.append(
                dict(**common, variant=v, groups=len(flagged), exposures=len({int(r["pts"]) for r in flagged}))
            )
            if v == "joint":
                local.extend(dict(**common, **r) for r in flagged)
        frame = raw["frame"][:n]
        paths = raw["path"][:n]
        axis = np.argmax(abs(packet["normal"]), axis=1)
        eligible = ~raw["rebound"] & ~packet["fixed"]
        # Re-evaluate the exact rows of prior failures, including those that no longer trigger a warning.
        if prior_locations[pg, k]:
            index = (frame.astype(np.int64) * len(raw["labels"]) + paths) * 2 + axis
            order = np.argsort(index, kind="stable")
            keys = index[order]
            for item in prior_locations[pg, k]:
                i = np.searchsorted(raw["pts"], int(item["pts"]))
                key = (int(i) * len(raw["labels"]) + int(item["path"])) * 2 + "xy".index(item["axis"])
                ii = order[np.searchsorted(keys, key) : np.searchsorted(keys, key, side="right")]
                ii = ii[eligible[ii]]
                require(
                    len(ii) == int(item["n"]) and raw["pts"][i] == int(item["pts"]), "local comparison support"
                )
                values = {v: np.median(abs(z["err"][ii])) for v, z in states.items()}
                require(abs(values["prior"] - float(item["after"])) < 1.0e-6, "local comparison mismatch")
                previous.append(dict(**item, **values))
        first_edge = len(edges)
        data = arrays((border_source or parent or out) / pg / (k + "_border.npz"))
        ok = data["accepted"]
        rows = np.flatnonzero(ok)
        speed = data["speed"]
        if len(rows):
            i = data["frame"][rows]
            stamps = raw["pts"][i]
            delta = dict(base=data["before"], prior=prior["vertical"] if parent is not None else data["after"])
            for v in folders:
                delta[v] = states[v].get("vertical", delta["prior"])
            u = data["uv"][rows]
            valid = data["valid"][rows]
            xy = np.sum(u * valid[:, :, None], 1) / valid.sum(1)[:, None]
            for j, h in enumerate(rows):
                err = {v: e[j] for v, e in delta.items()}
                edges.append(
                    dict(
                        **common,
                        pts=stamps[j],
                        path=data["path"][h],
                        label=raw["labels"][data["path"][h]],
                        speed=speed[i[j]],
                        x=xy[j, 0] + data["offset"][h],
                        y=xy[j, 1],
                        width=data["blur"][h],
                        half_minus_centre=data["half"][h] - data["offset"][h],
                        noise=data["noise"][h],
                        support=valid[j].sum(),
                        **err,
                    )
                )
        layer = raw["layers"][paths]
        if side:
            simultaneous = same_exposures(edges[first_edge:], frame, layer == "ice", states)
            coincident.extend(dict(**common, **r) for r in simultaneous)
        for regime, select in (("fast", abs(speed) >= 800.0), ("slow", abs(speed) <= 200.0)):
            for v, z in states.items():

                def record(h, values):
                    if len(values):
                        metrics[pg, mt, regime, v, h].append(abs(values))

                if len(rows):
                    record("vertical", delta[v][select[i]])
                    record("half", (delta[v] + data["half"][rows] - data["offset"][rows])[select[i]])
                active = select[frame]
                record("ice", z["err"][:n][active & (layer == "ice")])
                record("print_x", z["err"][:n][active & (layer == "advertisement") & eligible & (axis == 0)])
                record("flow", z["flow"][select[:-1]])
        if inspect is not None:
            inspect(pg, k, raw, packet, states)
        return states

    counts, replay = pp.replay_scores(tasks, spec["targets"], qs, proposals, out, reader=reader)
    motion = [
        dict(programme=pg, mount=mt, regime=u, variant=v, part=h, **summary(np.concatenate(a)))
        for (pg, mt, u, v, h), a in metrics.items()
    ]
    csv_file(out / "motion.csv", motion)
    csv_file(out / "verticals.csv", edges)
    csv_file(out / "coincident.csv", coincident)
    csv_file(out / "alerts.csv", alerts)
    csv_file(out / "previous.csv", previous)
    local.sort(key=lambda r: -r["increase"])
    csv_file(out / "regressions.csv", local)
    return counts, replay, proposals, cameras, edges, previous, local, motion, coincident, alerts


def focus_rows(tasks, tie, groups, local, previous, edges):
    """Keep the largest reviewed loss per view, the new stress frames and both signs of rapid pan."""
    chosen = {}

    def put(r, source):
        entry = dict(r, pts=int(r["pts"]), x=float(r["x"]), y=float(r["y"]), reason=source)
        chosen.setdefault((r["programme"], int(r["pts"])), entry)

    for records, title in [(previous, "上轮退步"), (local, "本轮退步")]:
        seen = set()
        for r in sorted(records, key=lambda item: -float(item["increase"])):
            key = r["programme"], r["mount"], r["layer"]
            if key not in seen:
                put(r, title)
                seen.add(key)
    for pg in tasks:
        stable = [r for r in edges if r["programme"] == pg and groups[pg, r["shot"]][1] in tie]
        for sign in (-1, 1):
            segment = [r for r in stable if r["speed"] * sign >= 800.0]
            if segment:
                put(max(segment, key=lambda r: abs(r["joint"])), "横摇竖边残差较大")
    return list(chosen.values())


def panel(shots, focus, motion, previous, local, side_views, coincident, alerts, checks):
    from html import escape
    from .ptz_report import MOUNTS

    sections = []
    matches = []
    for name in sorted({r["programme"] for r in coincident}):
        subset = [r for r in coincident if r["programme"] == name]
        better = [r for r in subset if r["edge_joint"] < r["edge_prior"]]
        both = sum(r["ice_joint"] < r["ice_prior"] for r in better)
        loss = sum(r["ice_joint"] > r["ice_prior"] + 1.0 for r in better)
        matches.append(
            f'<tr><td>{escape(name)}</td><td>{len(subset)}</td><td>{len(better)}</td><td>{both}</td><td>{loss}</td></tr>'
        )
    for pg, mount in sorted({(r["programme"], r["mount"]) for r in motion if r["regime"] == "fast"}):
        if (pg, mount) not in side_views:
            continue
        subset = [r for r in motion if r["programme"] == pg and r["mount"] == mount and r["regime"] == "fast"]
        for key, metric, label in [
            ("vertical", "p50", "竖边中心中位数"),
            ("vertical", "p95", "竖边中心 P95"),
            ("half", "p95", "半高位置 P95"),
            ("print_x", "p95", "原广告横向 P95"),
            ("ice", "p95", "冰面 P95"),
            ("flow", "p95", "背景光流 P95"),
        ]:
            series = {r["variant"]: r for r in subset if r["part"] == key}
            if not series or not series["base"]["n"]:
                continue
            values = "".join(f'<td>{series[v][metric]:.2f}</td>' for v in VERSIONS)
            sections.append(
                f'<tr><td>{escape(pg)}</td><td>{escape(MOUNTS.get(mount,mount))}　{label}</td>'
                f'<td>{series["base"]["n"]:,}</td>{values}</tr>'
            )
    by_time = {(p["programme"], p["pts"]): p for p in shots}
    losses = []
    review = []
    for name in sorted({r["programme"] for r in alerts}):
        targets = [r for r in checks if r["programme"] == name and r["current"]]
        visible = [r for r in targets if r["status"] == "consistent"]
        improved = sum(r["change"] < 0 for r in visible)
        closer = sum(r["vs_registered"] < 0 for r in visible)
        worse = sum(r["vs_registered"] >= 2.0 for r in visible)
        review.append(
            f'<tr><td>{escape(name)}</td><td>{len(targets)}</td><td>{len(visible)}</td>'
            f'<td>{improved}</td><td>{closer}</td><td>{worse}</td><td>{len(targets)-len(visible)}</td></tr>'
        )
        cells = []
        for v in VERSIONS:
            group = [r for r in alerts if r["programme"] == name and r["variant"] == v]
            cells.append(f'<td>{sum(r["groups"] for r in group)} / {sum(r["exposures"] for r in group)}</td>')
        losses.append(f'<tr><td>{escape(name)}</td>{"".join(cells)}</tr>')
    moved = sum(r["joint"] < r["prior"] for r in previous)
    restored = sum(r["joint"] - r["base"] < 2.0 for r in previous)
    links = []
    for r in focus:
        p = by_time[r["programme"], r["pts"]]
        title = escape(p["programme"]) + "　" + escape(r["reason"]) + "　" + escape(r["label"])
        x = int(np.clip(r["x"] - 186, 0, 1920 - 372))
        y = int(np.clip(r["y"] - 84, 0, 1080 - 168))
        pictures = "".join(
            f'<div><small>{title}</small><div style="position:relative;overflow:hidden;width:372px;height:168px">'
            f'<img loading="lazy" alt="{title}" style="position:absolute;width:1920px;max-width:none;left:-{x}px;top:-{y}px;cursor:default" '
            f'src="{p["key"]}_{v}.png"></div></div>'
            for v, title in [("raw", "原片"), ("prior", "上轮联合"), ("joint", "本轮候选")]
        )
        links.append(
            f'<section style="margin:16px 0"><button data-revisit="{p["key"]}">{p["shot"]}　{p["time"]}</button>　{title}'
            f'<div class="scroll" style="display:flex;gap:8px">{pictures}</div></section>'
        )
    return f"""<h2>快速横摇　·　同一批原画像素</h2>
<p>按原片背景匹配的水平速度筛选，绝对值至少 800 像素／秒。竖边中心取亮度过渡 10% 与 90% 位置的中点。
半高位置取 50% 过渡点。两种读法来自同一批剖面。原广告横向按原法向以 x 为主的非固定读数计算。冰面和广告覆盖全部满足速度条件的曝光。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>读法</th><th>数量</th><th>登记</th><th>上轮</th><th>读出</th><th>竖边</th><th>圈形</th><th>保护</th><th>折中</th><th>位置与间距</th><th>本轮候选</th></tr></thead>
<tbody>{''.join(sections)}</tbody></table></div>
<h2>同一曝光中竖边与冰面的变化</h2>
<p>只看快速横摇中同时有竖边复测和冰面读点的副机画面。每个时刻只计一次。竖边取该帧各边绝对偏差中位数，冰面取该帧读点绝对偏差 P95。比较本轮候选和上轮联合。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>共同曝光数</th><th>竖边改善</th><th>两者均改善</th><th>竖边改善且冰面增加超过 1 像素</th></tr></thead>
<tbody>{''.join(matches)}</tbody></table></div>
<h2>局部复核　·　原始分辨率</h2>
<p>复查上轮 {len(previous):,} 组同路径、同方向的原读点，其中 {moved:,} 组误差中位数下降，{restored:,} 组与登记版相比增幅小于 2 像素。
按原规则对全片重新筛查，仍有 {len(local):,} 组待核对，包含新出现的退步。点击时间切换到完整画面。</p>
<p>各版本相对登记的局部退步组数 / 涉及曝光数。连续相邻帧分别计数。一个时刻可能有多组读点。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>登记</th><th>上轮</th><th>读出</th><th>竖边</th><th>圈形</th><th>保护</th><th>折中</th><th>位置与间距</th><th>本轮候选</th></tr></thead>
<tbody>{''.join(losses)}</tbody></table></div>
<h3>广告竖边告警复读</h3>
<p>只复读本轮告警中的直竖边。使用两种较短的亮度窗口，向画面内侧收拢，两个中心相差不超过 1.5 像素才比较。
两种读法共用原片，只用于分析告警。缺少平台或读数不一致时保留待查。全部原告警仍在上表中。</p>
<div class="scroll"><table><thead><tr><th>节目</th><th>竖边告警</th><th>两次一致</th><th>好于上轮</th><th>好于登记</th><th>比登记差至少 2 像素</th><th>待查</th></tr></thead>
<tbody>{''.join(review)}</tbody></table></div>
<details open><summary>上轮和本轮各材料的退步样例、左右横摇的较大残差</summary>{''.join(links)}</details>"""


def report(tasks, groups, tie, spec, ref, src, out, views):
    from shutil import copyfile
    from . import ptz_parallax as pp, ptz_joint as ji
    from .ptz_inputs import read
    from .ptz_audit import save_json
    from ..session import ptz_parallax as pa

    folders = trials(out)
    qs, _, files = pa.system(tasks, spec["targets"], ref)
    require(files == read(ref / "normals.json"), "comparison input")
    shapes = []
    for name in tasks:
        copyfile(src / name / "shape.csv", out / name / "shape.csv")
        shapes.extend(pp.rows(out / name / "shape.csv"))
    parts = read_trials(tasks, groups, tie, spec, ref, src, out, qs, folders)
    counts, replay, proposals, cameras, edges, previous, local, motion, coincident, alerts = parts
    checks = check_alerts(tasks, src, out, previous, local)
    ji.export_candidate(tasks, spec, out, proposals, cameras, history=folders["joint"])
    pp.screen(tasks, spec, qs, proposals, out, cameras=cameras)
    scores = pp.view_scores(out)
    stats = {h: sum(v[h] for v in counts) for h in ("primary", "archive", "exposures", "intervals")}
    stats.update(sampled=len(shapes), accepted=sum(int(r["accepted"]) for r in shapes), held_out=0)
    focus = focus_rows(tasks, tie, groups, local, previous, edges)
    side_views = {(pg, tasks[pg]["shots"][k]["mount"]) for (pg, k), (_, h) in groups.items() if h in tie}
    valid = sum(
        r["n"]
        for r in replay
        if r["variant"] == "joint" and r["part"] == "flow" and r["mount"] == "all" and r["shot"] == "all"
    )
    approved = sum((r["programme"], r["mount"]) in side_views for r in edges)
    summary = dict(
        counts=stats,
        flow=valid,
        verticals=len(edges),
        pan_edges=approved,
        added_scans=approved * 5,
        simultaneous=len(coincident),
        checked_borders=len(checks),
        consistent_borders=sum(r["status"] == "consistent" for r in checks),
        previous=len(previous),
        improved=sum(int(r["joint"] < r["prior"]) for r in previous),
        under_two=sum(int(r["joint"] - r["base"] < 2.0) for r in previous),
        flagged=len(local),
        flagged_exposures=len({(r["programme"], int(r["pts"])) for r in local}),
        readout=read(out / "readout.json"),
        folders=folders,
        parameters="candidate.json",
    )
    shots = pp.gallery(tasks, spec["targets"], qs, proposals, out, views, cameras=cameras, focus=focus)
    section = panel(shots, focus, motion, previous, local, side_views, coincident, alerts, checks)
    pp.html(out, spec, tasks, stats, scores, replay, shots, multi=section, balance=True)
    summary["views"] = len(shots)
    summary["hashes"] = {
        p: digest(out / p)
        for p in (
            "inputs.json",
            "evidence.json",
            "pan.json",
            "selection.json",
            "search.csv",
            "regions.json",
            "iterations.json",
            "protected/iterations.json",
            "coupled/iterations.json",
            "replay.json",
            "candidate.json",
            "views_summary.csv",
            "measurements.csv",
            "pairs.csv",
            "parameters.csv",
            "coverage.csv",
            "fixed.csv",
            "protected.csv",
            "timing.csv",
            "readout.json",
            "replay.csv",
            "motion.csv",
            "verticals.csv",
            "exposures.csv",
            "coincident.csv",
            "alerts.csv",
            "edgecheck.csv",
            "previous.csv",
            "regressions.csv",
            "views.csv",
            "index.html",
        )
    }
    save_json(out / "result.json", summary)


def edge_windows(w, k, indices, paths, out, src, *, prior_suffix="_replay.npz"):
    """Repeat a flagged transition with two shorter windows. Keep rejected raw strips too."""
    pg = w["scope"]["programme_id"]
    f = field(w)
    c = load_camera(w, k, seed_camera(w, k), "solution")
    uv = trace(c, f, indices, paths)
    box, _ = occluders(w, c.pts)
    scale = np.array([0.5, 0.7])
    width = 60.0 * scale
    # Shift inwards at the frame boundary. Never invent pixels beyond the frame.
    left = 2.0 + width[:, None] - np.min(uv[:, :, 0], axis=1)
    right = 1917.0 - width[:, None] - np.max(uv[:, :, 0], axis=1)
    shift = np.clip(np.zeros_like(left), left, right)
    valid = (left <= right) & (abs(shift) <= 0.5 * width[:, None])
    valid &= (np.isfinite(uv).all((1, 2)) & (np.ptp(uv[:, :, 1], axis=1) > 34.0))[None, :]
    strips = np.zeros((len(scale), len(indices), len(STATIONS), len(SCAN)), np.uint8)
    offset = int(indices.min())
    for j, y, _ in frames(w, c.pts[offset : indices.max() + 1]):
        i = j + offset
        active = np.flatnonzero(indices == i)
        for h, s in enumerate(scale):
            use = active[valid[h, active]]
            if not len(use):
                continue
            grid = uv[use]
            x = grid[:, :, 0:1] + shift[h, use, None, None] + s * SCAN
            v = np.broadcast_to(grid[:, :, 1:2], x.shape)
            samples = cv2.remap(
                y[0], x.reshape(-1, len(SCAN)).astype('f'), v.reshape(-1, len(SCAN)).astype('f'), cv2.INTER_LINEAR
            ).reshape(x.shape)
            for x0, y0, x1, y1 in box[i] + w["hud"]:
                samples[(x >= x0 - 1) & (x <= x1 + 1) & (v >= y0 - 1) & (v <= y1 + 1)] = 0
            strips[h, use] = samples
    models = dict(base=c)
    for v, p in [("prior", src / pg / (k + prior_suffix)), ("joint", out / pg / (k + "_replay_joint.npz"))]:
        with np.load(p) as z:
            require(
                np.array_equal(z['pts'], c.pts) and str(z["grid"]) == w["grid_hash"], "edge verification binding"
            )
            models[v] = replace(c, ctrl=z['ctrl'], rig=z['rig'])
    payload = dict(
        grid=w["grid_hash"],
        pts=c.pts[indices],
        frame=indices,
        path=paths,
        uv=uv,
        scale=scale,
        shift=shift,
        raw=strips,
        in_frame=valid,
    )
    readings = []
    for h, s in enumerate(scale):
        a = dict(uv=uv, frame=indices, path=paths, raw=strips[h])
        r = summarise(a)
        r["accepted"] &= valid[h]
        r["centre"] = r["centre"] * s + shift[h, :, None]
        payload["valid_" + str(h)] = r["valid"]
        payload["accepted_" + str(h)] = r["accepted"]
        errors = np.full((len(indices), 3), np.nan)
        for m, cc in enumerate(models.values()):
            errors[r["accepted"], m] = edge_error(f, cc, a, r)
        readings.append((errors, r["valid"].sum(1), r["blur"] * s))
    save_arrays(out / pg / (k + "_edgecheck.npz"), **payload)
    return readings


def compare_windows(scans):
    """Summarise the two correlated estimates without promoting either to a new observation."""
    readings = np.array(scans, dtype=float)
    if not np.isfinite(readings).all():
        return dict(status="insufficient")
    if abs(readings[0, 0] - readings[1, 0]) > 1.5:
        return dict(status="disagree")
    base, prior, joint = readings.mean(0)
    return dict(
        status="consistent",
        base=base,
        prior=prior,
        joint=joint,
        change=abs(joint) - abs(prior),
        vs_registered=abs(joint) - abs(base),
    )


def check_alerts(tasks, src, out, previous, local, *, prior_suffix="_replay.npz"):
    """Diagnose changes in the original horizontal readings at straight print borders."""
    grouped = defaultdict(dict)
    for tag, rows in [("previous", previous), ("current", local)]:
        for r in rows:
            if r["layer"] != "advertisement" or r["axis"] != "x":
                continue
            item = grouped[r["programme"], r["shot"]].setdefault(
                (int(r["pts"]), int(r["path"])), dict(label=r["label"], previous=0, current=0)
            )
            item[tag] = 1
            item[tag + "_original_p50"] = float(r["after"])
    result = []
    for (pg, k), records in grouped.items():
        w = tasks[pg]
        approved = set(borders(field(w)))
        keys = sorted(p for p in records if p[1] in approved)
        if not keys:
            continue
        pts, paths = np.array(keys, dtype=np.int64).T
        shot = w["shots"][k]
        times = shot["pts"][shot["live"]]
        idx = np.searchsorted(times, pts)
        require((idx < len(times)).all() and np.array_equal(times[idx], pts), "alert time")
        short, long = edge_windows(w, k, idx, paths, out, src, prior_suffix=prior_suffix)
        for i, (t, path) in enumerate(keys):
            item = dict(programme=pg, shot=k, pts=t, path=path, **records[t, path])
            for label, scan in [("short", short), ("long", long)]:
                err, support, blur = scan
                item[label + "_n"] = int(support[i])
                if np.isfinite(err[i]).all():
                    item[label + "_blur"] = blur[i]
                    for h, v in zip(("base", "prior", "joint"), err[i]):
                        item[label + "_" + h] = v
            result.append(dict(**item, **compare_windows([short[0][i], long[0][i]])))
    csv_file(out / "edgecheck.csv", result)
    return result

def column_transition(raw,chroma,*,fraction=.2):
    """Recover a smeared vertical boundary next to lettering.

    On each column the darker luma and stronger chroma quantiles favour
    panel ink over white glyphs. Read complementary levels from opposite
    plateaus. Both channels and both disjoint sets of scanlines are kept
    separately so a clipped or occluded side can be rejected.
    """
    from scipy.ndimage import gaussian_filter1d
    n,rows,length=raw.shape
    require(length==85 and chroma.shape==(*raw.shape,2) and rows>=8 and 0.<fraction<.5,"invalid column scan")
    # 0 in the image stream is the reserved mask value. Never treat an
    # occluded letter or a coordinate outside the source as darkness.
    keep=raw>0
    counts=keep.sum(1)
    good=counts>=max(5,int(np.ceil(rows*.44)))
    first=good.argmax(1)
    last=length-1-good[:,::-1].argmax(1)
    span=last-first+1
    possible=(span>=36)&(good.sum(1)==span)&(first<32)&(last>52)
    clip=np.clip(np.arange(length),first[:,None],last[:,None])
    k=np.arange(n)[:,None]
    def tail(values,high):
        # Select the background colour on the printed side. A white
        # character near the boundary occludes red/blue ink in some rows.
        x=np.sort(np.where(keep,values,255 if not high else -1),axis=1)
        ii=np.maximum(counts-1,0)
        index=np.floor(fraction*ii).astype(int)
        if high:index=rows-index-1
        return x[k,index,np.arange(length)][k,clip].astype(float)
    y=tail(raw,False)
    light=y[:,:6].mean(1)<y[:,-6:].mean(1)
    sign=np.where(light,1.,-1.)
    ref=np.where(light[:,None],last[:,None]-np.arange(6),first[:,None]+np.arange(6)).clip(0,84)
    pixels=chroma[k,:,ref].reshape(n,6*rows,2)
    mask=keep[k,:,ref].reshape(n,6*rows)
    den=np.maximum(mask.sum(1),1)
    neutral=(pixels*mask[:,:,None]).sum(1)/den[:,None]
    diff=chroma.astype("f")-neutral[:,None,None,:].astype("f")
    c=tail(np.sqrt(diff[...,0]**2+diff[...,1]**2),True)
    yc=np.stack([y,c],1)
    z=np.where(light[:,None,None],yc,yc[:,:,::-1])
    s=gaussian_filter1d(z,.9,axis=2)
    low=s[:,:,:6].mean(2);hi=s[:,:,-6:].mean(2)
    amplitude=hi-low
    norm=(s-low[:,:,None])/np.where(abs(amplitude)>1,amplitude,1)[:,:,None]
    ok=(amplitude[:,0]>23.) & (amplitude[:,1]<-14.) & (hi[:,0]>120.)
    ok&=(np.maximum(np.ptp(norm[:,:,:6],axis=2),np.ptp(norm[:,:,-6:],axis=2))<.25).all(1)
    total=np.sum(np.maximum(0,np.diff(norm,axis=2)),axis=2)
    ok&=(total<1.34).all(1)
    levels=[]
    for target in (.04,.08,.16,.25,.5,.75,.84,.92,.96):
        hit=(norm[:,:,:-1]<=target)&(norm[:,:,1:]>target)
        ok&=hit.any(2).all(1)
        if .24<target<.76:ok&=(hit.sum(2)==1).all(1)
        j=np.argmin(np.where(hit,abs(np.arange(84)-41.5),1.e5),axis=2)
        ch=np.arange(2)
        v=norm[k,ch,j]
        w=norm[k,ch,j+1]
        levels.append(j-42.+np.clip((target-v)/np.maximum(w-v,1.e-6),0.,1.))
    p=np.stack(levels,2)
    ok&=np.all(np.diff(p,axis=2)>0,axis=(1,2))
    width=p[:,:,-1]-p[:,:,0]
    avg=(p+p[:,:,::-1])[:,:,:5]*.5*sign[:,None,None]
    peak=np.median(avg[:,:,:2].reshape(n,4),axis=1)
    mid=avg[:,:,4].mean(1)
    gap=np.ptp(avg[:,:,:2].reshape(n,4),axis=1)
    ok&=(np.min(width,axis=1)>2.25)&(np.max(width,axis=1)<.88*span)
    ok&=(gap<=3.2)&(np.ptp(width,axis=1)<5.+.19*width.mean(1))
    ok&=(abs(peak-mid)<1.8+.15*width.mean(1))
    return dict(available=possible,valid=ok&possible,full=peak,central=mid,low=low,high=hi,monotonic=total,
            width=width.mean(1),gap=gap,sign=sign,levels=avg)


def column_consensus(a):
    """No position or intensity borrowed from neighbouring video frames."""
    n=len(a["frame"])
    require(a["raw"].shape==(n,35,85) and np.array_equal(a["scan"],np.arange(-42,43)),
            "different horizontal sampling")
    records=[]
    for j in range(0,max(n,1),384):
        ix=slice(j,j+384)
        all_rows,lower,upper=(column_transition(a["raw"][ix,sl],a["chroma"][ix,sl])
                              for sl in (slice(None),slice(0,17),slice(18,35)))
        ok=all_rows["valid"]&lower["valid"]&upper["valid"]
        for other in (lower,upper):
            ok&=(other["sign"]==all_rows["sign"])&(abs(other["width"]-all_rows["width"])<=4.+.19*all_rows["width"])
        midpoint=.5*(lower["full"]+upper["full"])
        slope=lower["full"]-upper["full"]
        ok&=abs(midpoint-all_rows["full"])<=1.35
        ok&=abs(slope)<=1.6+.15*all_rows["width"]
        records.append(dict(**all_rows,accepted=ok,upper=upper["full"],lower=lower["full"],
                      upper_ok=upper["valid"],lower_ok=lower["valid"],half_difference=slope,
                      location=.5*(midpoint+all_rows["full"])))
    return {key:np.concatenate([r[key] for r in records]) for key in records[0]}
