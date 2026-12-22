"""Projected evidence, fixed vs sliding observations, and local ice-plane sensitivity."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from rinkspace.core.native import NativeCore
from rinkspace.domain.parameters import ParameterState, SceneParameterModel
from rinkspace.session.gpu_geometry import compile_geometry

from .ptz_inputs import checked, read, require


def house_centers(f):
    """Index the smallest contour of each four-layer ice house, keeping all original path IDs."""
    paths = list(f.paths.values())
    circles = {p["label"] for p in paths if p.get("kind") == 1 and p.get("layer") == "ice"}
    omitted = {label for label in circles if label.endswith(":center") and
               all(label.removesuffix("center")+layer in circles for layer in ("inner","middle","outer"))}
    return np.array([p.get("kind") == 1 and p.get("layer") == "ice" and p["label"] in omitted
                     for p in paths], dtype=bool)


def optical_basis(xy, x, y, width):
    """Normalised smooth interpolation in rink metres, only for optical markings."""
    from .ptz_grazing_camera import weights
    a = weights(xy[:, 0], x, width)
    b = weights(xy[:, 1], y, width)
    return (a[:, :, None] * b[:, None, :]).reshape(len(xy), len(x)*len(y))


class OpticalProfile:
    """An optional apparent paint height. Physical contact remains at z=0."""
    def __init__(self, scene):
        self.plane = scene["marking_plane"].copy()
        self.metres = float(scene["metres"])
        self.x, self.y = scene["optical_x"], scene["optical_y"]
        self.width = float(scene["optical_width"])
        self.cm = scene["optical_cm"]
        require(self.width>0 and self.metres>0 and self.cm.shape==(len(self.x)*len(self.y),)
                and np.isfinite(self.cm).all() and np.all(np.diff(self.x)>0)
                and np.all(np.diff(self.y)>0), "invalid optical profile")

    def height(self, xy, *, gradient=False):
        w = optical_basis(xy*self.metres, self.x, self.y, self.width)
        value = w @ self.cm
        z = self.plane[0]+self.plane[1]*xy[:, 1]+value*(.01/self.metres)
        if not gradient:
            return z
        centres = np.column_stack((np.repeat(self.x, len(self.y)), np.tile(self.y, len(self.x))))
        grad = ((w*(self.cm-value[:, None])) @ centres)*(.01/self.width**2)
        grad[:, 1] += self.plane[1]
        return z, grad


def optical_model(scene):
    if "optical_cm" in scene:
        return OpticalProfile(scene)
    return scene["marking_plane"].copy()


def marking_surface(xyz, plane):
    """Optical height of painted material. Physical ice contact stays at z=0."""
    if plane is None:
        return xyz
    result = np.array(xyz, dtype=float, copy=True)
    if isinstance(plane, OpticalProfile):
        points = result.reshape(-1, 3)
        for start in range(0, len(points), 16384):
            block = points[start:start+16384]
            block[:, 2] += plane.height(block[:, :2])
    else:
        result[..., 2] += plane[0] + plane[1]*result[..., 1]
    return result


class Field:
    marking_plane = None

    def __init__(self, geom, assets):
        self.core = NativeCore(checked(geom["native_library"]))
        path = checked(geom["structure"])
        scene = read(path)
        mapping = path.with_suffix(".assets.json")
        lookup = read(mapping) if mapping.exists() else {}
        self.replacements = {}
        for asset in scene.get("advertisement_assets", []):
            p = path.parent / lookup.get(asset["path"], asset["path"])
            if not p.is_file() and asset["sha256"] in assets:
                substitute = assets[asset["sha256"]]
                self.replacements[asset["sha256"]] = substitute
                p = checked(substitute)
                asset["sha256"] = substitute["sha256"]
            asset["path"] = str(p.resolve())
            checked(asset)
        m = SceneParameterModel(scene, path, optimize_scene=True)
        with np.load(checked(geom["snapshot"])) as z:
            values = z["scene_values"]
            require(hashlib.sha256(values.tobytes()).hexdigest() == geom["value_sha256"], "scene values")
            require(str(z["layout_revision"]) == geom["layout_revision"], "layout revision")
        state = ParameterState(m.initial_state.layout, values)
        self.parameter_layout = state.layout
        self.print_assets = scene.get("advertisement_assets", [])
        geo, self.paths = compile_geometry(scene, path, self.core, parameter_state=state)
        require(len(self.paths) == geom["path_count"], "path count")
        self.keys = list(self.paths)
        self.ids = {key: n for n, key in enumerate(self.keys)}
        self.board = geo["board"]
        self.period = self.core.board_perimeter(self.board)
        self.tables = {}

    def exact(self, key, s):
        p = self.paths[key]
        if p["kind"] == 8:
            v = np.asarray(p["vertices"])
            return np.asarray(self.core.board_points(self.board, np.interp(s, p["knots"], v[:, 0]),
                                                     np.interp(s, p["knots"], v[:, 1])))
        xyz = np.asarray(self.core.sample_path(self.board, p["kind"], p["parameters"], p["vertices"], s))
        if "crown" in p:
            xyz[:, 2] += np.interp(s, *p["crown"])
        if "lip" in p:
            grid, dx, dy = p["lip"]
            xyz[:, 0] += np.interp(s, grid, dx)
            xyz[:, 1] += np.interp(s, grid, dy)
        return marking_surface(xyz, self.marking_plane) if p["layer"] == "ice" else xyz

    def table(self, key):
        # Keep all print vertices. Subdivide curved surfaces before linear interpolation.
        if key not in self.tables:
            p = self.paths[key]
            kind = p["kind"]
            high = self.period if kind == 7 else 1.
            grid = np.linspace(0, high, {0: 2, 1: 4097, 6: 4097, 7: 32769, 8: 129}[kind])
            if kind == 0 and p["layer"] == "ice" and ("crown" in p or isinstance(self.marking_plane, OpticalProfile)):
                grid = np.linspace(0, high, 1025)
            if kind == 8:
                grid = np.union1d(grid, p["knots"])
            xyz = self.exact(key, grid)
            self.tables[key] = (grid, xyz, np.diff(xyz, axis=0) / np.diff(grid)[:, None])
        return self.tables[key]

    def at(self, key, s):
        grid, xyz, slopes = self.table(key)
        idx = np.clip(np.searchsorted(grid, s, side="right") - 1, 0, len(grid) - 2)
        value = xyz[idx] + slopes[idx] * (s - grid[idx])[:, None]
        derivative = slopes[idx]
        # Some closed glyph paths repeat their last vertex. A zero length edge
        # has no normal. Use the adjacent one-sided tangent at that same point.
        flat = np.max(abs(derivative), axis=1) < 1e-10
        if flat.any():
            live = np.flatnonzero(np.max(abs(slopes), axis=1) >= 1e-10)
            if len(live):
                before = np.maximum(np.searchsorted(live, idx[flat])-1, 0)
                derivative[flat] = slopes[live[before]]
        return value, derivative


@lru_cache(maxsize=3)
def _field(geom, assets, optical_z=0.):
    f = Field(json.loads(geom), json.loads(assets))
    if optical_z:
        f.marking_plane = np.array([optical_z, 0.])
    return f


def field(w):
    depth = w.get("marking_depth_mm", 0.)
    require(np.isfinite(depth) and depth >= 0., "invalid optical depth")
    z = -depth*.001/w["metres"] if depth else 0.
    base = _field(json.dumps(w["geometry"], sort_keys=True), json.dumps(w["assets"], sort_keys=True), z)
    if not any(w.get(name) for name in ("goal_optics","lip_optics","house_optics")):
        return base
    # An apparent contour for the measured paint only. Keep the physical
    # surface, unrelated paths and cached field of all other jobs untouched.
    from copy import copy
    view = copy(base)
    view.paths, view.tables = base.paths.copy(), {}
    for key,p in base.paths.items():
        house,_,part = p["label"].partition(":")
        if house in w.get("house_optics",{}) and part in ("inner","middle","outer"):
            require(p["kind"]==1 and p["layer"]=="ice" and not depth,"invalid house contour")
            delta = np.asarray(w["house_optics"][house],float)
            require(delta.shape==(3,) and np.isfinite(delta).all(),"invalid contour centre")
            params = np.asarray(p["parameters"],float).copy()
            params[:3] += delta*.01/w["metres"]
            view.paths[key] = dict(p,parameters=params.tolist())
    for key, row in w.get("goal_optics", {}).items():
        p = base.paths[key]
        require(p["kind"] == 0 and p["layer"] == "ice" and p["label"].startswith("ice.goal_line_")
                and not depth, "unexpected optical profile")
        s = np.linspace(0., 1., 1025)
        g = 2.*np.clip(s, *row["coverage"])-1.
        cm = np.clip(np.polynomial.polynomial.polyval(g, row["coeff_cm"]), -4., 4.)
        view.paths[key] = dict(p, crown=(s, -cm*.01/w["metres"]))
    for key, row in w.get("lip_optics", {}).items():
        from .ptz_conflicts import inward
        p = base.paths[key]
        require(p["kind"] == 7 and p["label"] == "board.top", "unexpected lip profile")
        s = np.linspace(0., base.period, 32769)
        xy, tangent = base.at(key, s)
        gap = abs(s[:, None]-np.asarray(row["centres"]))
        kernel = np.exp(-.5*(np.minimum(gap, base.period-gap)/row["width"])**2)
        ds = np.clip(kernel@row["coeff_cm"], 0., 4.)*.01/w["metres"]
        d = inward(xy[:, :2], tangent[:, :2])*ds[:, None]
        view.paths[key] = dict(p, lip=(s, d[:, 0], d[:, 1]))
    return view


def raised_path(path, z):
    """Native GPU counterpart to a constant optical offset. Never mutate cached paths."""
    if not z or path["layer"] != "ice":
        return path
    require(path["kind"] in (0, 1, 6), "unsupported optical path")
    params = list(path["parameters"])
    params[2] += z
    if not path["kind"]:
        params[5] += z
    return dict(path, parameters=params)


def rows(packet, w, roles, f, pts):
    with np.load(packet) as z:
        for name, expected in (("source_sha256", w["source_sha256"]), ("geometry_sha256", w["field"])):
            if name in z:
                require(str(z[name]) == expected, (packet, name))
        t = z["pts"]
        require(t.dtype.kind in "iu", "noninteger PTS")
        n = len(t)
        fold = z.get("fold", np.full(n, -1, np.int8))
        keep = z.get("eligible", np.ones(n, bool)).astype(bool)
        if roles is not None and "fold" in z:
            keep &= np.isin(fold, roles)
        ix = np.searchsorted(pts, t)
        require(np.isin(t[keep], pts).all(), f"{packet}: observation clock")
        paths, idx = np.unique(z["path"], return_inverse=True)
        ids = np.array([f.ids.get(x, -1) for x in paths], np.int32)[idx]
        names, mat = np.unique(z["material"], return_inverse=True)
        a = dict(row=np.arange(n, dtype=np.int32), frame=ix.astype(np.int32), keep=keep, fold=fold,
                 uv=z["uv"].astype(float), station=z["station"].astype(float), path=ids,
                 material=names, mat=mat.astype(np.int32), fixed=z.get("station_fixed", np.zeros(n, bool)),
                 radius=z.get("radius", np.full(n, np.inf)), pts=t)
        require(np.isfinite(a["uv"][keep]).all(), packet)
        a["gate_row"] = np.isin(a["row"], w["gate_rows"]) if packet == w["packet"] else np.zeros(n, bool)
        return a


def match_rows(a, b):
    """Multiset join. Prefer identical path at the same pixel, then flag changed bindings."""
    ai, bi = [np.flatnonzero(x["keep"]) for x in (a, b)]
    match = np.full(len(a["row"]), -1, np.int32)
    for bind in (True, False):
        def keys(x, ii):
            names = ["pts", "u", "v"] + (["path"] if bind else [])
            data = [x["pts"][ii], *x["uv"][ii].T] + ([x["path"][ii]] if bind else [])
            k = np.rec.fromarrays(data, names=names)
            order = np.argsort(k, kind="stable")
            s = k[order]
            if not len(s):
                return s, order
            rank = np.arange(len(s))
            rank -= np.maximum.accumulate(np.where(np.r_[True, s[1:] != s[:-1]], rank, 0))
            return np.rec.fromarrays([*([s[n] for n in names]), rank], names=names + ["copy"]), order
        if not len(ai) or not len(bi):
            break
        ka, oa = keys(a, ai)
        kb, ob = keys(b, bi)
        _, x, y = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
        match[ai[oa[x]]] = bi[ob[y]]
        ai = np.delete(ai, oa[x])
        bi = np.delete(bi, ob[y])
    return match, bi


def union(w, f, c):
    a = rows(w["packet"], w, w["roles"], f, c.pts)
    count = int(a["keep"].sum())
    a["old_row"] = np.full(len(a["row"]), -1, np.int32)
    a["current"] = np.ones(len(a["row"]), bool)
    changes = {"current": count, "rejected": len(a["row"]) - count,
               "comparison": "unavailable" if "prior" in w else "none"}
    if not w.get("old_packet"):
        return a, changes
    if w["old_packet_sha256"] == w["packet_sha256"] and w["prior_roles"] == w["roles"]:
        a["old_row"][a["keep"]] = a["row"][a["keep"]]
        changes.update(comparison="identical", added=0, removed=0, rebound=0, common=count)
        return a, changes
    b = rows(w["old_packet"], w, w["prior_roles"], f, c.pts)
    link, removed = match_rows(a, b)
    linked = link >= 0
    rebound = a["path"][linked] != b["path"][link[linked]]
    changed = link[linked][rebound]
    changes.update(comparison="union", added=count - int(linked.sum()), removed=len(removed),
                   rebound=int(rebound.sum()), common=int(linked.sum() - rebound.sum()))
    extra = np.r_[removed, changed]
    a["old_row"] = link
    b["old_row"] = b["row"]
    b["current"] = np.zeros(len(b["row"]), bool)
    b["mat"] += len(a["material"])
    for key in a:
        a[key] = np.concatenate((a[key], b[key] if key == "material" else b[key][extra]))
    return a, changes


def seed(f, key, c, index, uv):
    """Only for missing stations. Never change the identity of an observation."""
    kind = f.paths[key]["kind"]
    if kind == 0 and f.paths[key]["layer"] == "ice":
        a, b = f.at(key, np.array([0., 1.]))[0][:, :2]
        xy = on_ice(f.core, c, index, uv, plane=getattr(f, "marking_plane", None))[0]
        return np.clip(((xy-a) @ (b-a)) / np.dot(b-a, b-a), 0, 1)
    count = {0: 256, 1: 128, 6: 128, 7: 1024, 8: 96}[kind]
    s = np.linspace(0, f.period if kind == 7 else 1, count)
    xyz = f.at(key, s)[0]
    stamps, inv = np.unique(index, return_inverse=True)
    q = c.project(f.core, np.repeat(stamps, count), np.tile(xyz, (len(stamps), 1)))
    v = q["uv"].reshape(-1, count, 2)
    v[q["status"].reshape(-1, count) != 0] = np.nan
    out = np.empty(len(index))
    for i in range(0, len(index), 1024):
        sl = slice(i, i + 1024)
        dist = v[inv[sl]] - uv[sl, None]
        e = np.einsum("ijk,ijk->ij", dist, dist)
        e[~np.isfinite(e)] = np.inf
        out[sl] = np.where(np.min(e, axis=1) < 160**2, s[e.argmin(axis=1)], np.nan)
    return out


def batches(a):
    use = np.flatnonzero(a["keep"] & (a["path"] >= 0))
    ii = use[np.argsort(a["path"][use], kind="stable")]
    return [i for i in np.split(ii, np.flatnonzero(np.diff(a["path"][ii])) + 1) if len(i)]


def residuals(f, a, c, init=None, *, guard_print=False, guard_ring=False):
    n = len(a["row"])
    st = a["station"].copy() if init is None else init.copy()
    out = dict(s=st, reseeded=np.zeros(n, bool), xyz=np.full((n, 3), np.nan), normal=np.full((n, 2), np.nan),
               duv=np.full((n, 2), np.nan), err=np.full(n, np.nan))
    for ii in batches(a):
        key = f.keys[a["path"][ii[0]]]
        kind = f.paths[key]["kind"]
        hi = f.period if kind == 7 else 1.
        placeholder = (init is None) & (st[ii] == .5) & np.isinf(a["radius"][ii])
        missing = (~np.isfinite(st[ii]) | placeholder) & ~a["fixed"][ii]
        if missing.any():
            j = ii[missing]
            out["reseeded"][j] = True
            st[j] = seed(f, key, c, a["frame"][j], a["uv"][j])
        ii = ii[np.isfinite(st[ii])]
        if not len(ii):
            continue
        origin = np.where(np.isfinite(a["station"][ii]), a["station"][ii], st[ii])
        radius = np.where(a["fixed"][ii], 0., a["radius"][ii])
        u = st[ii].copy()
        arc = guard_ring and kind == 1
        guarded = (guard_print and kind == 8) or arc
        if guarded:
            # At a print corner a Newton step may jump to an unrelated stroke.
            # Restart on the measured branch. Compare Euclidean distances before
            # reducing the observation to one normal coordinate.
            # An oblique circle has two branches close to the tangent.
            # Start from the previous signed branch, including at the 0/1
            # seam, and never exchange it with the opposite side.
            best = origin + ((u-origin+.5)%1.-.5) if arc else origin.copy()
            distance = np.full(len(ii), np.inf)
            u = best.copy()
        last = 5 if guarded else 4
        for step in range(last+1):
            if guarded and step == last:
                u = best
            s = u % hi if kind in (1, 7) else np.clip(u, 0, hi)
            xyz, deriv = f.at(key, s)
            q = c.project(f.core, a["frame"][ii], xyz, jac=True)
            tangent = np.einsum("nij,nj->ni", q["jacobian_xyz"], deriv)
            err = a["uv"][ii] - q["uv"]
            den = np.sum(tangent**2, axis=1)
            good = (q["status"] == 0) & (den > 1e-10) & np.isfinite(err).all(axis=1)
            if step == last:
                break
            if guarded:
                d = np.sum(err*err, axis=1)
                if arc:
                    if step == 0:
                        first = tangent/np.sqrt(np.maximum(den,1.e-20))[:,None]
                    aligned = np.sum(tangent*first,axis=1) > .8*np.sqrt(den)
                else:
                    dot = np.sum(tangent*a["normal"][ii], axis=1)
                    aligned = dot*dot < .36*den
                improve = good & (d < distance) & ((step == 0) | aligned)
                distance[improve], best[improve] = d[improve], u[improve]
            advance = np.divide(np.sum(tangent * err, axis=1), den, out=np.zeros(len(ii)), where=good)
            u = np.clip(s + np.clip(advance, -.05, .05) if kind not in (1, 7) else
                        u + np.clip(advance, -.05, .05), origin - radius, origin + radius)
        normal = np.c_[-tangent[good, 1], tangent[good, 0]] / np.sqrt(den[good, None])
        j = ii[good]
        st[j] = s[good]
        out["xyz"][j] = xyz[good]
        out["normal"][j] = normal
        out["duv"][j] = err[good]
        out["err"][j] = np.where(a["fixed"][j], np.linalg.norm(err[good], axis=1),
                                 np.sum(err[good] * normal, axis=1))
    return out


def on_ice(core, c, index, uv, *, plane=None):
    # Undo Brown distortion at the observed row time, then require a native round trip.
    cam = c.pose(core, c.time[index] + c.rig[37] * (uv[:, 1] / 1079. - .5))
    a = (uv[:, 0] - cam["cx"]) / cam["fx"]
    b = (uv[:, 1] - cam["cy"]) / cam["fy"]
    x, y = a.copy(), b.copy()
    k1, k2, p1, p2 = (cam[k] for k in ("k1", "k2", "p1", "p2"))
    with np.errstate(all="ignore"):
        for _ in range(9):
            r = x*x + y*y
            rad, g = 1 + k1*r + k2*r*r, 2*(k1 + 2*k2*r)
            ex = x*rad + 2*p1*x*y + p2*(r + 2*x*x) - a
            ey = y*rad + p1*(r + 2*y*y) + 2*p2*x*y - b
            u = rad + g*x*x + 2*p1*y + 6*p2*x
            v = g*x*y + 2*p1*x + 2*p2*y
            w = rad + g*y*y + 6*p1*y + 2*p2*x
            det = u*w - v*v
            x -= (w*ex - v*ey)/det
            y -= (u*ey - v*ex)/det
        ray = np.einsum("nji,nj->ni", cam["rotation"], np.c_[x, y, np.ones_like(x)])
        centre = cam["centre"]
        if isinstance(plane, OpticalProfile):
            d = -centre[:, 2] / ray[:, 2]
            for _ in range(6):
                xyz = centre + ray*d[:, None]
                z, grad = plane.height(xyz[:, :2], gradient=True)
                d += (z-xyz[:, 2]) / (ray[:, 2]-np.sum(grad*ray[:, :2], axis=1))
        elif plane is None:
            d = -centre[:, 2] / ray[:, 2]
        else:
            d = (plane[0]+plane[1]*centre[:, 1]-centre[:, 2]) / (ray[:, 2]-plane[1]*ray[:, 1])
        world = centre + ray*d[:, None]
        q = c.project(core, index, world, jac=True)
        j = q["jacobian_xyz"][:, :, :2]
        if isinstance(plane, OpticalProfile):
            target, grad = plane.height(world[:, :2], gradient=True)
            j = j + q["jacobian_xyz"][:, :, 2, None] * grad[:, None, :]
        elif plane is not None:
            j = j.copy()
            j[:, :, 1] += plane[1] * q["jacobian_xyz"][:, :, 2]
        cross = j[:, 0, 0]*j[:, 1, 1] - j[:, 0, 1]*j[:, 1, 0]
        inv = j[:, ::-1, ::-1].transpose(0, 2, 1) * [[1, -1], [-1, 1]] / cross[:, None, None]
        valid = ((np.linalg.norm(q["uv"] - uv, axis=1) < .0001) & (d > 0) & (det > 0) &
                 (cam["status"] == 0) & (q["status"] == 0) & np.isfinite(inv).all(axis=(1, 2)))
        if isinstance(plane, OpticalProfile):
            valid &= abs(target-world[:, 2]) < 1.e-10
        inv[~valid], world[~valid] = np.nan, np.nan
    return world[:, :2], inv


def ground(f, c, prev, alt, a, result, w):
    ice = np.array([p["layer"] == "ice" for p in f.paths.values()] + [False])
    ii = np.flatnonzero(a["keep"] & a["current"] & ice[a["path"]])
    unit = w["metres"] * 100.
    g = dict(index=ii, xy=np.full((len(ii), 2), np.nan), cm_per_px=np.full((len(ii), 2, 2), np.nan),
             fixed_cm=np.full(len(ii), np.nan), prior_cm=np.full(len(ii), np.nan),
             old_fixed_cm=np.full(len(ii), np.nan), candidate_cm=np.full(len(ii), np.nan),
             crossing=np.full(len(ii), -1, np.int32))
    # Name line junctions by world location. Never guess a second line from screen proximity.
    fixed_idx = np.flatnonzero(a["fixed"][ii])
    if len(fixed_idx):
        xyz = result["xyz"][ii[fixed_idx]]
        for pid, path in enumerate(f.paths.values()):
            if path["layer"] != "ice" or path["kind"] != 0:
                continue
            x, y = np.array(path["parameters"]).reshape(2, 3)
            t = np.clip(((xyz-x) @ (y-x)) / np.dot(y-x, y-x), 0, 1)
            same = (np.linalg.norm(xyz-x-t[:, None]*(y-x), axis=1)*unit < .5)
            same &= a["path"][ii[fixed_idx]] != pid
            g["crossing"][fixed_idx[same]] = pid
    for start in range(0, len(ii), 30000):
        sl = slice(start, start+30000)
        i = ii[sl]
        args = a["frame"][i], a["uv"][i]
        xy, inv = on_ice(f.core, c, *args)
        g["xy"][sl] = xy
        g["cm_per_px"][sl] = inv*unit
        fixed = a["fixed"][i]
        g["fixed_cm"][sl] = np.where(fixed, unit*np.linalg.norm(xy - result["xyz"][i, :2], axis=1), np.nan)
        for cam, name in [(prev, "prior_cm"), (alt, "candidate_cm")]:
            if cam:
                other = on_ice(f.core, cam, *args)[0]
                g[name][sl] = np.linalg.norm(xy - other, axis=1)*unit
                if cam is prev:
                    offset = np.linalg.norm(other - result["xyz"][i, :2], axis=1)*unit
                    g["old_fixed_cm"][sl] = np.where(fixed, offset, np.nan)
    return g
