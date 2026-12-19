"""First-order optical leverage on the original same-side circle alerts."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linprog

from rinkspace.session.ptz_experiment import equations
from rinkspace.session.ptz_optics import OpticalShot
from rinkspace.session.ptz_optics_fit import LENS_PX, PUPIL_CM, responses
from .ptz_compare import endpoints
from .ptz_inputs import read, require
from .ptz_mounts import identity
from .ptz_signals import RULES, Series, intervals, ring_signals, source_time


class AnchoredShot(OpticalShot):
    """Keep the original flow and motion reference when differentiating at the re-fit."""

    def resident(self, cam, f, shift, seed, stations, normal, shared):
        return super().resident(cam, f, shift, self.anchor, stations, normal, shared)


def alert_indices(w, src, labels, targets):
    with np.load(src/"pixels.npz") as z:
        model = {k:z[k] for k in ("pts", "fx", "tips")}
    ref = Series(w, model)
    ring_signals(ref, model, labels)
    target = " / ".join(sorted(k+":inner" for k in targets))
    for kind, label, sparse in ref.rows:
        if kind != "span" or label.rsplit(".", 1)[0] != target:
            continue
        signal = np.full(len(model["pts"]), np.nan)
        signal[sparse[:,0].astype(int)] = sparse[:,1]
        for hit in intervals(signal, RULES[kind]):
            if len(hit) >= 10:
                yield label.rsplit(".", 1)[1], hit


def envelope(rig, focal):
    """Outer polytope: fewer ray samples, components bounded separately. Never tighter."""
    logf = np.linspace(*np.log(focal), 65)
    pupil, lens = responses(rig, logf)
    pupil, lens = pupil/PUPIL_CM, lens/LENS_PX
    scale = np.r_[abs(pupil).max(axis=0), np.linalg.norm(lens, axis=1).max(axis=0)]
    unit = np.divide(1., scale, out=np.zeros_like(scale), where=scale > 1e-9)
    # All focal samples for pupil, every fourth for distortion. Four corners and four midpoints.
    sampled = lens.reshape(65, 25, 2, 10)[::4, [0,2,4,10,14,20,22,24]]
    return unit, pupil*unit[:2], sampled.reshape(-1,10)*unit[2:]


def support(gradient, matrix):
    # The feasible set is centrally symmetric, so +/- give identical support.
    a = np.vstack([matrix, -matrix])
    result = linprog(-gradient, A_ub=a, b_ub=np.ones(len(a)), bounds=(-4., 4.), method="highs")
    require(result.success, "could not profile projected separation")
    return float(-result.fun)


def sensitivity(item, spec, profiles):
    w, src, _, evidence, dest = item
    labels = np.array([r[1] for r in read(src/"paths.json")])
    hits = list(alert_indices(w, src, labels, spec["targets"]))
    if not hits:
        return [], []
    rows = {r["variant"]:r for r in profiles if identity(r) == identity(w)}
    shot = AnchoredShot(w, src, spec)
    with np.load(dest/"standard.npz") as z, np.load(evidence/"recovered.npz") as m:
        shot.anchor = replace(shot.c, rig=z["rig"], ctrl=z["seed"])
        cam = replace(shot.anchor, ctrl=m["ctrl"])
    normals = equations(shot, cam)
    unit, a, b = envelope(cam.rig, np.array(rows["recovered"]["focal_px"])[[0,2]])
    ctrl = shot.motion @ (normals["conditional"][:,1:]*unit)
    with np.load(evidence/"recovered_replay.npz") as ref:
        base = ref["span_du"]
    variants = ("pupil", "lens", "both")
    direct, final, predicted = {}, {}, {}
    for name in variants:
        with np.load(dest/(name+"_replay.npz")) as z:
            final[name] = z["span_du"]
        fixed = shot.moved(cam, np.array(rows[name]["delta"]))
        direct[name] = endpoints(shot, fixed, shot.f)[2]-base
    jac = np.empty((*base.shape, len(unit)))
    eps = 1.e-4
    for i, delta in enumerate(np.diag(unit)):
        d = ctrl[:,i].reshape(-1, 3)
        def sample(sign):
            changed = shot.moved(cam, sign*eps*delta)
            return endpoints(shot, replace(changed, ctrl=cam.ctrl+sign*eps*d), shot.f)[2]
        jac[:,:,i] = (sample(1.)-sample(-1.))/(2*eps)
    for name in variants:
        dx = np.divide(rows[name]["delta"], unit, out=np.zeros_like(unit), where=unit>0)
        predicted[name] = jac @ dx
    detail, windows = [], []
    for side, hit in hits:
        axis = ("left", "right", "top", "bottom").index(side)
        common = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], axis=side,
                      start=int(cam.pts[hit[0]]), end=int(cam.pts[hit[-1]]))
        samples = []
        for i in hit:
            g = jac[i,axis]
            p, k = support(g[:2], a), support(g[2:], b)
            error = base[i,axis]
            d = dict(pts=int(cam.pts[i]), time=source_time(cam.pts[i], w["tb"]), signed=error,
                     pupil_bound=p, lens_bound=k, optimistic=max(0.,abs(error)-p-k),
                     double_range=max(0.,abs(error)-2*(p+k)))
            for name in variants:
                diff = final[name][i,axis]-error
                d.update({name+"_fixed":direct[name][i,axis], name+"_profiled":predicted[name][i,axis],
                          name+"_actual":diff, name+"_mismatch":abs(predicted[name][i,axis]-diff)})
            samples.append(d)
            detail.append(dict(**common, **d))
        stats = {k:float(np.median([r[k] for r in samples])) for k in samples[0] if k not in ("pts", "time")}
        windows.append(dict(**common, hits=len(hit), **stats))
    return detail, windows


def active_knots(cam):
    """Half-open support of every row and intervening time of this shot."""
    half=abs(cam.rig[37])*.5
    span=cam.time[[0,-1]]+np.array([-half,half])
    edge=(span-cam.first)/cam.dt
    n=len(cam.ctrl)
    require(1.-1e-10<=edge[0]<=edge[1]<=n-2+1e-10,"active knot range")
    cells=np.floor(edge).astype(int).clip(1,n-3)
    return int(cells[0]-1),int(cells[1]+3)


def tidy_padding(cam):
    """Only replace knots with zero support even at the two extreme row times."""
    lo,hi=active_knots(cam)
    ctrl=cam.ctrl.copy()
    ctrl[:lo]=ctrl[lo]
    ctrl[hi:]=ctrl[hi-1]
    require(np.isfinite(ctrl).all(),"invalid active knots")
    return replace(cam,ctrl=ctrl)


def zoom_interval(cam):
    """All extrema of the cubic log-focal, including the two exposed half-rows."""
    from scipy.interpolate import PPoly

    active_knots(cam)
    t,dt=cam.time,cam.dt
    half=abs(cam.rig[37])*.5
    start=(t[0]-half-cam.first)/dt
    stop=(t[-1]+half-cam.first)/dt
    n=len(cam.ctrl)
    spline=PPoly.from_spline((np.arange(-2,n+2,dtype=float),tidy_padding(cam).ctrl[:,2],3))
    vertices=spline.derivative().roots(extrapolate=False)
    value=spline(np.r_[start,vertices[(vertices>start)&(vertices<stop)],stop])
    require(np.isfinite(value).all(),"invalid zoom range")
    return float(value.min()),float(value.max())


def disk_margin(rig,interval,*,guard=.02,steps=1024):
    """Conservative full-image reach for every log focal in an interval.

    Lower-bound both Brown radial eigenvalues over complete ray disks. Bound
    tangential drift by 3|p|r² and its Jacobian by 6|p|r. The output is spare
    projected radius as a fraction of the farthest original image corner.
    A negative bound only means coverage could not be certified here.
    """
    a,b=interval
    require(len(rig)==43 and np.isfinite(rig).all() and a<=b and 0<guard<1 and steps>0
            and rig[24]>0 and rig[25]>0,"lens range")
    edge=np.linspace(a,b,steps+1)
    lo,hi=edge[:-1],edge[1:]
    z=edge-np.log(rig[24])
    def upper(x):
        return np.maximum(x[:-1],x[1:])
    cx,cy=rig[26]+z*rig[29],rig[27]+z*rig[30]
    width=upper(np.maximum(abs(cx+.5),abs(1919.5-cx)))
    height=upper(np.maximum(abs(cy+.5),abs(1079.5-cy)))
    target=np.hypot(width*np.exp(-lo-rig[28]/2),height*np.exp(-lo+rig[28]/2))
    hinge=np.maximum(0.,rig[38]-edge)**2
    def lower(j):
        intercept,slope=rig[31+2*j:33+2*j]
        v=intercept+slope*z+rig[39+j]*hinge
        value=-upper(-v)
        if rig[39+j]>0:
            x=rig[38]-slope/(2*rig[39+j])
            if x<=rig[38]:
                y=intercept+slope*(x-np.log(rig[24]))+rig[39+j]*(rig[38]-x)**2
                value=np.where((lo<=x)&(hi>=x),np.minimum(y,value),value)
        return value
    k1,k2=lower(0),lower(1)
    tangent=upper(np.hypot(rig[35]+rig[41]*hinge,rig[36]+rig[42]*hinge))
    def minimum(a,b,u):
        vertex=np.divide(-a,2*b,out=np.zeros_like(u),where=b>0).clip(0,u)
        return np.minimum(1+u*(a+b*u),1+vertex*(a+b*vertex))
    left=np.zeros_like(lo)
    right=np.full_like(lo,rig[25])
    for _ in range(32):
        r=(left+right)*.5
        x=r*r
        valid=np.minimum(minimum(k1,k2,x),minimum(3*k1,5*k2,x))-6*tangent*r>guard
        left,right=np.where(valid,r,left),np.where(valid,right,r)
    r=left
    reach=r*(1.+r*r*(k1+k2*r*r)-3*tangent*r)
    margin=reach/target-1.
    require(np.isfinite(margin).all(),"invalid lens reach")
    i=margin.argmin()
    return float(margin[i]),float(lo[i])
