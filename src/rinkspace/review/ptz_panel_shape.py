"""Raw, separate section measurements for two installations of one print on a curved wall."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ptz_house_edges as edges, ptz_transverse as tr
from .ptz_inputs import frames, require
from .ptz_short_side import locate


def path(g, label, suffix):
    keys = [k for k,p in g.paths.items() if p["kind"] == 8 and k.split("::")[0].split("/")[-1] == label
            and (k.endswith("."+suffix) or k.endswith("::"+suffix))]
    require(len(keys) == 1, (label, suffix))
    return np.array(g.paths[keys[0]]["vertices"])


@dataclass
class Plane:
    origin: np.ndarray
    axes: np.ndarray

    @classmethod
    def create(cls, g, label):
        a, b = path(g, label, "top_edge")
        d, e = path(g, label, "right_vertical")
        f, h = path(g, label, "left_vertical")
        require(np.allclose([d, h, e-d], [b, a, f-h]) and b[0] < a[0] and d[1] > e[1],
                "expected a rectangular unrolled panel")
        return cls(a, np.array([b-a, e-d]))

    def local(self, sz):
        return (sz-self.origin)@np.linalg.inv(self.axes)

    def coords(self, xy):
        return self.origin+xy@self.axes

    def size(self, metres):
        return np.linalg.norm(self.axes, axis=1)*metres*1000.


def surface(g, sz):
    return np.asarray(g.core.board_points(g.board, sz[:, 0] % g.period, sz[:, 1]))


def screen(g, c, sz, idx, jac=False):
    xyz = surface(g, sz)
    q = c.project(g.core, np.repeat(idx, len(sz)), np.tile(xyz, (len(idx), 1)), jac=jac)
    return {k:q[k].reshape(len(idx), len(sz), *q[k].shape[1:])
            for k in (("uv", "status", "jacobian_xyz") if jac else ("uv", "status"))}


def visibility(g, c, plane, minimum):
    """Only the published camera and panel extent choose exposures."""
    s = np.array([[x,y] for x in (0.,1.) for y in (.1,.5,.9)])
    q = screen(g, c, plane.coords(s), np.arange(len(c.pts)))
    uv = q["uv"].reshape(-1, 2, 3, 2)
    ok = (q["status"].reshape(-1, 2, 3) == 0).all(2)
    ok &= (uv.min(2) > [35, 6]).all(2) & (uv.max(2) < [1885, 1074]).all(2)
    return ok & (np.ptp(uv[:,:,:,1], axis=2) >= minimum)


def select(visible, stride):
    """Sample the comparison print at regular intervals within each visible run."""
    keep = np.zeros(len(visible), bool)
    for side in visible.T:
        i = np.flatnonzero(side)
        for run in np.split(i, np.flatnonzero(np.diff(i) != 1)+1):
            keep[run[::stride]] = True
    return np.flatnonzero(keep)


def sections(g, plane, label, spec, metres):
    """Candidates in panel coordinates. Internal silhouettes and seams have no registered pose."""
    groups, coordinates, axes, signs, codes = {}, [], [], [], []

    def add(name, sz, dim, sign):
        start = len(coordinates)
        groups[name] = slice(start, start+len(sz))
        coordinates.extend(sz)
        axes.extend([dim]*len(sz))
        signs.extend([sign]*len(sz))
        codes.extend([len(groups)-1]*len(sz))

    t = np.linspace(.1,.9,17)
    for side, sign, x in (("left",-1,0.),("right",1,1.)):
        add(side, plane.coords(np.c_[t*0+x,t]), 0, sign)
    u = np.linspace(.03,.97,31)
    for side, sign, y in (("top",-1,0.),("bottom",1,1.)):
        add(side, plane.coords(np.c_[u,u*0+y]), 1, sign)
    a,b,d,e,_ = path(g, label, spec["frame"])
    add("qr_left", a+t[:,None]*(e-a), 0, 1)
    add("qr_right", b+t[:,None]*(d-b), 0, -1)
    # Compare only large, continuous outlines. Silhouette angles are estimated from
    # differences to the other print, never treated as known verticals or used in a fit.
    y = np.linspace(.34,.76,15)
    for name,(x,slope,sign) in spec["silhouettes"].items():
        add(name, plane.coords(np.c_[x+(y-.5)*slope,y]), 0, sign)
    if label == spec["instance"]:
        p = Plane.create(g, spec["neighbour"])
        add("neighbour", p.coords(np.c_[1.+0*t,t]), 0, 1)
        for name,delta in spec["seams_m"].items():
            station = plane.origin[0]-delta/metres
            if delta < plane.size(metres)[0]*.001:
                xy = plane.local(np.array([station, plane.origin[1]]))
                h = plane.coords(np.array([[xy[0],0.],[xy[0],1.]]))[:,1]
                z = np.r_[h[0]+np.linspace(.022,.048,5)/metres,
                          h[1]-np.linspace(.022,.048,5)/metres]
            else:
                z = np.linspace(.89,.23,17)/metres
            add(name, np.c_[np.full(len(z), station),z], 0, 0)
    return groups, np.array(coordinates), np.array(axes), np.array(signs), np.array(codes)


def geometry(g, c, pattern, idx, metres):
    groups, sz, dim, _, _ = pattern
    q = screen(g, c, sz, idx, True)
    uv = q["uv"]
    delta = np.array([1.e-5,0.])
    right = (surface(g, sz-delta)-surface(g, sz+delta))/2.e-5
    down = np.broadcast_to([0.,0.,-1.],right.shape)
    perpendicular = np.cross(down, right)
    axes = np.stack([right, down, perpendicular], axis=2)
    derivative = q["jacobian_xyz"]@axes/(1000.*metres)
    tangent = np.zeros_like(uv)
    for sl in groups.values():
        tangent[:,sl] = np.gradient(uv[:,sl], axis=1)
    r = np.arange(len(sz))
    run = tangent[:,r,1-dim]
    slope = tangent[:,r,dim]/np.where(abs(run) > .01, run, np.nan)
    scale = derivative[:,r,dim]-slope[:,:,None]*derivative[:,r,1-dim]
    valid = (q["status"] == 0) & (abs(slope) < .45) & (scale[:,r,dim] > .028)
    return uv, slope, scale, valid


def sample(planes, boxes, uv, slope, good, dim, colour_count):
    """Median of five native cross cuts. Chroma is independently read on the 4:2:0 grid."""
    raw = np.zeros((len(uv),65),np.uint8)
    chroma = np.zeros((colour_count,2,65),np.uint8)
    extent = np.where(dim[:,None] == 0, [35.,5.], [5.,35.])
    valid = good & (uv>=extent).all(1) & (uv+extent<[1919.,1079.]).all(1)
    if boxes is None:
        valid[:] = False
    else:
        valid &= ~edges.footprint(uv, extent, boxes)
    ids = np.flatnonzero(valid)
    if len(ids):
        axis = np.eye(2)[dim[ids]]
        direction = axis[:,::-1]+axis*slope[ids,None]
        loc = (uv[ids,None,None]+direction[:,None,None]*np.arange(-2.,3.)[None,:,None,None]
               +axis[:,None,None]*np.arange(-32.,33.)[None,None,:,None])
        grid = loc.reshape(-1,65,2).astype("f")
        raw[ids] = np.median(cv2.remap(planes[0],grid,None,cv2.INTER_LINEAR).reshape(-1,5,65), axis=1)
        subset = ids[ids < colour_count]
        if len(subset):
            grid = (grid[:len(subset)*5]-.5)*.5
            for k in (0,1):
                chroma[subset,k] = np.median(cv2.remap(planes[k+1],grid,None,cv2.INTER_LINEAR).reshape(-1,5,65), axis=1)
    return raw,chroma,valid


def words(g, label, spec):
    for key,prefixes in spec["words"].items():
        loops = []
        for name,p in g.paths.items():
            if name.split("::")[0].split("/")[-1] == label and ".print." in name and \
                    name.split(".print.")[-1].startswith(tuple(prefixes)):
                xy = cv2.approxPolyDP(np.asarray(p["vertices"],"f"), .000018, True)[:,0]
                loops.append(xy.astype(float))
        require(loops, "missing panel print "+key)
        yield key,np.vstack(loops),np.cumsum(list(map(len,loops)))[:-1]


def capture(v, g, c, plan, label, idx):
    m = v.w["metres"]
    plane = Plane.create(g,label)
    pattern = sections(g,plane,label,plan,m)
    groups,sz,dim,sign,codes = pattern
    uv,sl,_,valid = geometry(g,c,pattern,idx,m)
    mask = edges.mask_data(v)
    colour = groups["right"].stop
    n = len(idx)
    raw = np.zeros((n,len(sz),65),np.uint8)
    safe = np.zeros((n,len(sz)),bool)
    chroma = np.zeros((n,colour,2,65),np.uint8)
    chars = list(words(g,label,plan))
    results = np.full((n,len(chars),7),np.nan)
    data = [(screen(g,c,xy,idx),split) for _,xy,split in chars]
    seen = []
    for first,last in edges.intervals(np.isin(np.arange(len(c.pts)),idx)):
        for i,planes,gate in frames(v.w,c.pts[first:last]):
            j = first+i
            r = len(seen)
            if r == n or j != idx[r]:
                continue
            seen.append(j)
            boxes = edges.occlusions(v,c,mask,j,gate)
            raw[r],chroma[r],safe[r] = sample(planes,boxes,uv[r],sl[r],valid[r],dim,colour)
            for k,(p,split) in enumerate(data):
                if boxes is None or p["status"][r].any():
                    continue
                hit = locate(planes[0],p["uv"][r],split,boxes,radius=20,light=True)
                if hit is not None:
                    results[r,k,:6] = hit
                    results[r,k,6] = np.ptp(p["uv"][r,:,1])
    require(np.array_equal(seen,idx), "lost panel exposure")
    return dict(raw=raw,chroma=chroma,safe=safe,words=results,sz=sz,groups=codes)


def peak(raw, valid, sense, radius, minimum, strength, *, valley=False):
    """Independent search at a fixed polarity. A second comparable transition invalidates the cut."""
    a = gaussian_filter1d(raw.astype(float),1.35,axis=1)
    i = np.arange(len(a))
    x = np.arange(65)-32.
    if valley:
        response = .5*(np.roll(a,9,axis=1)+np.roll(a,-9,axis=1))-a
    else:
        response = np.gradient(a,axis=1)*sense[:,None]
    response[abs(x)[None,:] > np.broadcast_to(radius,(len(a),))[:,None]] = -np.inf
    k = np.argmax(response,axis=1)
    mid = response[i,k]
    other = np.where(abs(k[:,None]-32.-x) > 7.,response,-np.inf).max(1)
    reliable = valid & (abs(k-32) < radius-1) & (mid >= minimum) & (other < .88*mid)
    if valley:
        contrast = np.minimum(a[i,k-9],a[i,k+9])-a[i,k]
    else:
        contrast = sense*(a[i,k+5]-a[i,k-5])
    reliable &= contrast >= strength
    offset = k.astype(float)-32.
    u = i[reliable]
    p,r = response[u,k[u]-1],response[u,k[u]+1]
    offset[u] += np.clip(.5*(r-p)/np.maximum(2*mid[u]-p-r,1.e-8),-.5,.5)
    return np.where(reliable,offset,np.nan)


def read_sections(data,pattern,scale,plan):
    groups,_,dim,sign,_ = pattern
    sizes = data["safe"].shape
    delta = np.full(sizes,np.nan)
    colour = np.full(sizes,np.nan)
    for name,sl in groups.items():
        raw = data["raw"][:,sl].reshape(-1,65)
        n = sl.stop-sl.start
        safe = data["safe"][:,sl].ravel()
        sense = np.tile(sign[sl],sizes[0])
        pitch = scale[:,sl,dim[sl.start]].ravel()
        pitch = np.where(safe,pitch,0.)
        if name in ("left","right","neighbour"):
            oriented = raw if sense[0] == 1 else raw[:,::-1]
            x,ok = tr.vertical_step(oriented,safe)
            y = np.where(ok,sense*x,np.nan)
            if name != "neighbour":
                # Blue ink has a positive U excess. Do not centre this search on a luma detection.
                cb = data["chroma"][:,sl,0].reshape(-1,65)
                z = peak(cb,safe,-sense,20.,.55,5.)
                colour[:,sl] = z.reshape(-1,n)
        elif name in plan["seams_m"]:
            y = peak(raw,safe,sense,20.,4.,3.,valley=True)
        elif name in plan["silhouettes"]:
            y = peak(raw,safe,sense,np.clip(65.*pitch+4.,9.,20.),1.,9.)
        elif name.startswith("qr_"):
            y = peak(raw,safe,sense,np.clip(80.*pitch+4.,8.,18.),1.25,10.)
        else:
            y = peak(raw,safe,sense,np.clip(55.*pitch+4.,8.,19.),1.6,14.)
        delta[:,sl] = y.reshape(-1,n)
    return delta,colour


def line_fit(along, offset, physical, span, count):
    """Robust secants across a resolved interval. Report medians before any common correction."""
    good = np.isfinite(offset) & np.isfinite(physical) & np.isfinite(along)
    if good.sum() < count:
        return None
    x,y,z = along[good],offset[good],physical[good]
    if np.ptp(x) < span:
        return None
    v = tr.slope(x,np.column_stack([y,z]),.48*np.ptp(x))
    if v is None:
        return None
    live = abs(y-v[0]*x-np.median(y-v[0]*x)) <= 1.5
    if live.sum() < count or np.ptp(x[live]) < span:
        return None
    k = np.flatnonzero(good)[live]
    return k


def statistics(pixel, local, offset, physical, span, count):
    i = line_fit(pixel,offset,physical,span,count)
    if i is None:
        return None
    px = tr.slope(pixel[i],offset[i],.48*np.ptp(pixel[i]))
    mm = tr.slope(local[i],physical[i],.48*np.ptp(local[i]))
    if px is None or mm is None:
        return None
    return dict(n=len(i),span=np.ptp(pixel[i]),fraction=np.ptp(local[i]),
                px=np.median(offset[i]),mm=np.median(physical[i]),slope=1000.*px,
                full_mm=mm,centre_mm=np.median(physical[i]-mm*(local[i]-.5))),i
