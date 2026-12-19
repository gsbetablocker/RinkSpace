"""Follow long-line alerts to original ice pixels and alternative, finite paint features."""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import ptz_ice_segments as ice
from .ptz_geometry import on_ice, residuals
from .ptz_inputs import frames, require
from .ptz_pixels import people
from .ptz_revision_page import load_file
from .ptz_stripe_tracks import HALO as H, window

# Indices 0..3 are the actual pixel, two displaced controls and its former path.
OFFSETS = np.arange(-18, 19)*10.
CHORD = np.linspace(-.81, .81, len(OFFSETS))
START = 4


def population(w, scope, alerts, shot, e):
    """Keep the entire supported group, including small residuals and prior soft rows."""
    u = load_file(scope/"change.npz")
    with np.load(scope/"replay.npz") as pack:
        row, error, replaced = (pack[k] for k in ("row", "anchor_err", "replace"))
        error[replaced] = pack["new_anchor_err"]
        require(np.array_equal(row, e["row"]) and np.array_equal(pack["pts"], shot.c.pts)
                and np.array_equal(pack["pts"], e["pts"]), "changed row or clock")
    frame, path, kind = e["frame"], e["path"].copy(), e["kind"].copy()
    changed = u["action"] == "replace"
    path[replaced] = u["target"][changed]
    kind[replaced] = np.where(u["reason"][changed] == "stroke", 5, 1)
    keys = {(int(v["pts"]), int(v["pid"])):int(v["rows"]) for v in alerts}
    selected = np.zeros(len(frame), bool)
    for pid in {k[1] for k in keys}:
        times = [t for t,p in keys if p == pid]
        selected |= (path == pid) & np.isin(e["pts"][frame], times)
    ii = np.flatnonzero((kind == 1) & selected)
    pts = e["pts"][frame[ii]]
    require(len(keys) == len(alerts) and Counter(zip(pts,path[ii])) == keys
            and np.isin([int(v["row"]) for v in alerts], row[ii]).all(), "alert population mismatch")
    slot = np.full(len(row), -1, int)
    slot[u["index"]] = np.arange(len(u["index"]))
    k = slot[ii]
    require((k >= 0).any() and not np.isin(ii, replaced).any(), "missing history or already reassigned")
    with np.load(w["packet"]) as pack:
        data = {a:pack[a][row[ii]] for a in ("uv", "material", "station")}
        for name in ("source_packet", "source_row", "origin_row", "admission_reason"):
            fallback = "" if name == "admission_reason" else -1
            data[name] = pack[name][row[ii]] if name in pack else np.full(len(ii), fallback)
        pixels = data["uv"]
        require(np.array_equal(pack["pts"][row[ii]], pts)
                and np.array_equal(pack["path"][row[ii]], np.asarray(shot.f.keys)[path[ii]])
                and np.array_equal(shot.pixel[ii], pixels)
                and np.array_equal(u["original"][k[k>=0]], pixels[k>=0]), "packet lineage mismatch")
    locked = (k < 0) | u["locked"][k] | shot.a["fixed"][ii] | np.isfinite(shot.a["radius"][ii])
    info = dict(index=ii, row=row[ii], frame=frame[ii], pid=path[ii], pts=pts, ids=k, locked=locked,
                error=error[ii][:,[0,4]], prior_reason=np.where(k>=0,u["reason"][k],"absent"),
                prior_action=np.where(k>=0,u["action"][k],"absent"), scale=np.where(k>=0,u["scale"][k],1.))
    return dict(info, **data)


def path_scan(f,c,idx,uv,paths):
    # Nominate using dense, finite paths; use the native projection for subpixel refinement.
    n=len(idx)
    stamps,inv=np.unique(idx,return_inverse=True)
    ds,st=[],[]
    for pid in paths:
        key=f.keys[pid];kind=f.paths[key]["kind"]
        count=193 if kind==1 else 65 if kind==6 else 32
        s=np.linspace(0.,1.,count)
        xyz=f.at(key,s)[0]
        proj=c.project(f.core,np.repeat(stamps,count),np.tile(xyz,(len(stamps),1)))
        z=proj["uv"].reshape(-1,count,2)[inv]
        a,b=z[:,:-1],z[:,1:]
        d=b-a
        den=np.sum(d*d,-1)
        m=(proj["status"].reshape(-1,count)[inv]==0)
        live=m[:,:-1]&m[:,1:]&(den>1.e-9)
        t=np.clip(np.sum((uv[:,None]-a)*d,-1)/np.maximum(den,1.e-9),0,1)
        r=np.sum((uv[:,None]-(a+t[...,None]*d))**2,-1)
        r[~live]=np.inf
        i=np.arange(n);k=r.argmin(1)
        ds.append(np.sqrt(r[i,k]));st.append((k+t[i,k])/(count-1))
    return np.stack(ds,1),np.stack(st,1)


def closest(f, cam, d, path, station):
    n = len(path)
    a = dict(row=d["row"], frame=d["frame"], path=path, uv=d["uv"], station=station,
             fixed=np.zeros(n,bool), radius=np.full(n,np.inf), keep=np.ones(n,bool))
    v = residuals(f, a, cam, init=station)
    return v["s"], np.linalg.norm(v["duv"], axis=1), v["normal"]


def nominate(shot, previous, d, spec, unit):
    f, c = shot.f, shot.c
    paths = np.array([i for i,k in enumerate(f.keys) if f.paths[k]["layer"] == "ice"
                      and f.paths[k]["kind"] in (0,1,6)])
    labels = [f.paths[k]["label"] for k in f.keys]
    require(all(labels[p] in spec["priority"] and f.paths[f.keys[p]]["kind"] == 0
                for p in set(d["pid"])), "not a configured ice line")
    # Rank alternatives on the registration alone. The trial must independently agree.
    ds, st = path_scan(f,c,d["frame"],d["uv"],paths)
    i = np.arange(len(ds))
    before = np.searchsorted(paths,d["pid"])
    ds[i,before] = np.inf
    rival = ds.argmin(1)
    d["rival"] = paths[rival]
    d["runner_up"] = np.partition(ds,1,axis=1)[:,1]
    for prefix, pid, j in (("old",d["pid"],before), ("alt",d["rival"],rival)):
        a, b = [closest(f,cam,d,pid,st[i,j]) for cam in (c,previous)]
        d[prefix+"_station"], d[prefix+"_gap"], d[prefix+"_normal"] = a[0], np.c_[a[1],b[1]], a[2]
    require(np.isfinite(d["old_gap"]).all() and np.isfinite(d["alt_gap"]).all(), "projection failed")
    spots = [np.array(f.paths[f.keys[labels.index(k)]]["parameters"][:2])*unit
             for k in spec["spot_centres"]] + spec["spot_search_xy_m"]
    xy = np.stack([on_ice(f.core,cam,d["frame"],d["uv"])[0] for cam in (c,previous)],1)
    require(len(spots)>0 and np.isfinite(xy).all(), "invalid ice plane or spot list")
    gap = np.linalg.norm(xy[:,:,None]*unit-np.asarray(spots), axis=-1)
    d["spot"] = gap[:,0].argmin(1)
    d["spot_gap"] = gap[i,:,d["spot"]]
    d["spot_xy"] = np.asarray(spots)[d["spot"]]
    d["xy"] = xy[:,0]*unit
    family = []
    for j,p in enumerate(d["rival"]):
        name = labels[p]
        if d["spot_gap"][j].max() <= .70:
            family.append("spot")
        elif d["alt_gap"][j].max() > 9.:
            family.append("unknown")
        elif name in spec["filled"]:
            family.append("area")
        elif name.split(":")[0] in spec["houses"]:
            family.append("house")
        elif name in spec["stripes"]:
            family.append(spec["stripes"][name])
        elif f.paths[f.keys[p]]["kind"] == 0:
            family.append("line")
        elif name in spec["priority"]:
            family.append("circle")
        else:
            family.append("other")
    d["family"] = np.asarray(family)
    return d

def stations(shot, d, unit):
    """Retain physical path stations across exposures. Never extend a finite path."""
    f,c = shot.f,shot.c
    shape = (len(d["row"]), START+len(OFFSETS))
    xyz = np.zeros(shape+(3,))
    tangent = np.zeros_like(xyz)
    live = np.ones(shape,bool)
    parameter = np.zeros(shape)
    xyz[:,:3,:2] = d["xy"][:,None]/unit
    for p in np.unique(d["pid"]):
        ids = np.flatnonzero(d["pid"] == p)
        value, deriv = f.at(f.keys[p],d["old_station"][ids])
        xyz[ids,3],tangent[ids,3] = value,deriv
    for p in np.unique(d["rival"]):
        ids = np.flatnonzero(d["rival"] == p)
        key = f.keys[p]
        s = d["alt_station"][ids]
        value, deriv = f.at(key,s)
        q = c.project(f.core,d["frame"][ids],value,jac=True)
        scale = np.linalg.norm(np.einsum("nij,nj->ni",q["jacobian_xyz"],deriv),axis=1)
        require((scale > 0).all() and not q["status"].any(), "invalid alternative")
        t = s[:,None]+OFFSETS/scale[:,None]
        if f.paths[key]["kind"] == 1:
            live[ids,START:] = abs(t-s[:,None]) <= .42
            t %= 1.
        else:
            live[ids,START:] = (t>=0.) & (t<=1.)
            t = np.clip(t,0.,1.)
        parameter[ids,START:] = t
        points, directions = f.at(key,t.ravel())
        xyz[ids,START:] = points.reshape(len(ids),-1,3)
        tangent[ids,START:] = directions.reshape(len(ids),-1,3)
        tangent[ids,:3] = deriv[:,None]
    # A compact spot has no centreline. Probe the long image axis, including both ends.
    ids = np.flatnonzero(d["family"] == "spot")
    if len(ids):
        pos = np.c_[d["spot_xy"][ids]/unit,np.zeros(len(ids))]
        q = c.project(f.core,d["frame"][ids],pos,jac=True)
        axis = np.linalg.svd(q["jacobian_xyz"][:,:,:2], full_matrices=False)[2][:,0]
        axis *= np.where(axis[:,:1]<0.,-1.,1.)
        v = np.c_[axis,np.zeros(len(ids))]/unit
        xyz[ids,START:] = pos[:,None]+CHORD[None,:,None]*v[:,None]
        tangent[ids,:3] = v[:,None]
        tangent[ids,START:] = v[:,None]
        live[ids,START:] = True
        parameter[ids,START:] = CHORD
    return xyz,tangent,live,parameter


def capture(job, shot, d):
    w, _, qual, _, _, cfg, *_ = job[0][0]
    c = shot.c
    xyz, vec, live, parameter = stations(shot,d,w["metres"])
    times = window(d["frame"], len(c.pts))
    wanted = np.isin(np.arange(len(c.pts)),times)
    seen = np.zeros_like(wanted)
    boxes, _ = people(w,c.pts)
    with np.load(qual/"profiles.npz") as data:
        timer = data["timer_on"]
    data = {}
    count = live.shape[1]
    for lo,hi in ice.intervals(wanted):
        for j,planes,gate in frames(w,c.pts[lo:hi]):
            i = lo+j
            if not wanted[i]:
                continue
            require(not seen[i], "duplicate exposure")
            seen[i] = True
            rows,h = np.nonzero(times == i)
            pts = xyz[rows].reshape(-1,3)
            q = c.project(shot.f.core,np.full(len(pts),i),pts,jac=True)
            along = np.einsum("ijk,ik->ij",q["jacobian_xyz"],vec[rows].reshape(-1,3))
            norm = np.linalg.norm(along,axis=1)
            valid = live[rows].ravel() & (q["status"] == 0) & (norm>1.e-8)
            normal = along[:,::-1]*[-1.,1.]/np.maximum(norm[:,None],1.e-8)
            base = q["uv"].copy()
            base[~valid],normal[~valid] = -1.,0.
            b = base.reshape(len(rows),count,2)
            require(np.allclose(b[h==H,0],d["uv"][rows[h==H]],atol=.0001,rtol=0.), "source round trip")
            b[:,1:3] += normal.reshape(b.shape)[:,1:3]*np.array([-18.,18.])[None,:,None]
            hide = w["hud"]+list(boxes[i])
            if timer[i]:
                hide.append(cfg["timer_xyxy"])
            if gate:
                hide.append(gate["xy_bounds"])
            sample = ice.measure(planes,np.c_[np.zeros_like(base),base,normal],hide)
            sample.update(base=base, normal=normal, projected=valid)
            for key,y in sample.items():
                shape = (count,)+y.shape[1:]
                if key not in data:
                    data[key] = np.zeros(times.shape+shape,y.dtype)
                data[key][rows,h] = y.reshape((len(rows),)+shape)
    require(np.array_equal(wanted,seen) and not data["safe"][times<0].any(),"incomplete read")
    data["centre_uv"] = data.pop("uv")
    return dict(d, **data, times=times, sampled=seen, clock=c.pts, grid=parameter)
