"""Physical depth probes on measured cells and fresh profiles of filled areas."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import ptz_contours, ptz_offset_model as base
from .ptz_geometry import field
from .ptz_inputs import camera, require
from .ptz_quality_replay import trial

# Positive XYZ means camera translation. The other four columns move material up.
PARAMS = ("cam_x", "cam_y", "height", "top", "foot", "ink", "ice", "rx", "ry")
CELL = (*base.CELL, "range_m", "slot", *PARAMS)
RAIL = ("frame", "station", "x", "top", "foot", "gap", "delta_mm", "span_px", "range_m")
BLUE = ("frame", "material", "side", "slot", "nx", "ny", "x", "y", "baseline")
POSE = ("x_m", "y_m", "z_m", "pitch_deg", "fx", "log_f")


def orientation(pose, unit):
    require(not pose["status"].any(), "bad camera pose")
    return np.c_[pose["centre"]*unit, np.degrees(np.arcsin(-pose["rotation"][:, 2, 2])),
                 pose["fx"], pose["log_f"]]


def ray_data(f, cam, a, p, unit, scale, prior):
    """Camera and point translations are opposites, including the implicit row time."""
    q = cam.project(f.core, a["frame"], a["xyz"], jac=True)
    require(not q["status"].any(), "invalid depth projection")
    normal = a["normal"]
    measured = np.sum(normal*(a["uv"]-q["uv"]), axis=1)
    require(np.allclose(measured, prior, rtol=0., atol=1.e-6), "stale point or baseline")
    translation = -np.einsum("ij,ijk->ik", normal, q["jacobian_xyz"])*scale[:, None]/(1000.*unit)
    distance = np.linalg.norm(a["xyz"]*unit-p[a["frame"], :3], axis=1)
    # A fixed rotation of the installation about its pivot equals the inverse
    # rotation of the world. Distances in metres give px per milliradian here.
    angular = np.cross((a["xyz"]-cam.rig[15:18])*unit, translation)
    return np.c_[translation, angular[:, :2]], distance


def pairs(a, prior, g, distance, used, scale):
    """Match identical arclength samples, never the nearest visible point across a gap."""
    k = np.flatnonzero(used & (a["kind"] <= 1))
    order = np.lexsort((a["kind"][k], a["station"][k], a["frame"][k]))
    j, l = k[order[:-1]], k[order[1:]]
    match = ((a["kind"][j] == 0) & (a["kind"][l] == 1) & (a["frame"][j] == a["frame"][l])
             & (a["station"][j] == a["station"][l]))
    j, l = j[match], l[match]
    require(np.allclose(a["xyz"][j, :2], a["xyz"][l, :2], atol=1.e-9)
            and (g[j, 2] > 0.).all(), "invalid vertical rail pair")
    top, foot = prior[j]*scale[j], prior[l]*scale[l]
    gap = foot-top
    return np.c_[a["frame"][j], a["station"][j], a["uv"][l, 0], top, foot, gap, gap/g[j, 2],
                 a["uv"][l, 1]-a["uv"][j, 1], distance[l]]


def geometry(f, c, d, wall, old, p, unit):
    rows, rail = [], np.empty((0, len(RAIL)))
    track = np.empty((0, 8))
    for ice, a in ((True, d), (False, wall)):
        if not len(a.get("frame", [])) or (not ice and "wall_previous" not in old):
            continue
        err = old["previous" if ice else "wall_previous"]
        z, groups, scale = base.cells(a, err, np.zeros((len(err), 3)), ice)
        if not groups:
            continue
        g, dist = ray_data(f, c, a, p, unit, scale, err)
        if ice:
            k = np.flatnonzero((old["sensitivity"] <= 4.) & (old["gain"] >= 5.)
                               & (abs(a["normal"][:, 1]) >= .85))
            track = np.c_[a["frame"][k], a["material"][k], a["slot"][k],
                          (err[k]-old["response"][k])*scale[k], g[k, 2], old["jac"][k]*scale[k, None]]
        else:
            rail = pairs(a, err, g, dist, old["wall_used"], scale)
        slots = a["slot"] if ice else np.full(len(g), -1)
        ids = np.concatenate(groups)
        size = z[:, 3].astype(int)
        means = np.add.reduceat(np.c_[dist, slots, g][ids], np.r_[0, size.cumsum()[:-1]], axis=0)/size[:, None]
        family = z[:, 1].astype(int)
        layer = np.where(family >= 4, 3, np.minimum(family, 2))
        surfaces = -means[:, 4, None]*(layer[:, None] == np.arange(4))
        rows.append(np.c_[z, means[:, :5], surfaces, means[:, 5:]])
    out = np.vstack(rows) if rows else np.empty((0, len(CELL)))
    require(np.array_equal(out[:, :8], old["cells"][:, :8]), "changed observed cells")
    out[:, 8:11] = old["cells"][:, 8:11]
    return out, rail, track


def fresh(item, f, c, b, ice):
    """No luma or hue selection of stations. The geometric mask is reused for both channels."""
    job, _, _, spec, _ = item
    want = ice["required"].copy()
    if "frame" in ice:
        want[ice["frame"], ice["material"]] = True
    requests = []
    for m, pid in enumerate(ice["paths"]):
        label = f.paths[f.keys[pid]]["label"]
        if label in spec["filled"]:
            requests.extend((int(i), pid, label) for i in np.flatnonzero(want[:, m]))
    seen = np.zeros_like(want)
    rows, strips, masks = [], [], []
    for start in range(0, len(requests), 160):
        chunk = requests[start:start+160]
        a = ptz_contours.capture(job, SimpleNamespace(f=f, c=c), chunk, spec)
        k = np.flatnonzero(a["target"] & a["safe"][:, 0] & (abs(a["normal"][:, 1]) >= .85))
        m = np.asarray([list(ice["paths"]).index(pid) for pid in a["path"][k]], int)
        for i, pid, _ in chunk:
            seen[i, list(ice["paths"]).index(pid)] = True
        if not len(k):
            continue
        i, n, u = a["frame"][k], a["normal"][k], a["base"][k]
        q = b.project(f.core, i, a["xyz"][k])
        require(not q["status"].any(), "invalid area projection")
        baseline = ((u-q["uv"])*n).sum(1)
        rows.append(np.c_[i, m, np.sign(n[:, 1]), a["slot"][k], n, u, baseline])
        strips.append(a["profiles"][k])
        masks.append(a["safe"][k])
    return dict(checked=seen, blue=np.vstack(rows) if rows else np.empty((0, len(BLUE))),
                profiles=np.vstack(strips) if rows else np.empty((0, 3, 5, 49), np.uint8),
                safe=np.vstack(masks) if rows else np.empty((0, 3), bool))


def measure(item, src, path):
    w = item[0][0][0][0]
    with np.load(w["camera"]) as z:
        c = camera(z, w)
    f, b = field(w), trial(c, path)
    ice, wall, old = (base.read_samples(src/(k+".npz")) for k in ("ice", "wall", "offsets"))
    require(all(np.array_equal(c.pts, d["pts"]) for d in (ice, wall, old))
            and np.array_equal(c.rig, b.rig), "camera binding")
    p = orientation(b.pose(f.core, b.time), w["metres"])
    require(np.array_equal(p[:, 4], old["fx"]), "pose mismatch")
    cells, rail, track = geometry(f, b, ice, wall, old, p, w["metres"])
    return dict(pts=c.pts, pose=p, height_mm=f.board[5]*w["metres"]*1000., cells=cells, rail=rail, track=track,
                required=ice["required"], fit=old["fit"], **fresh(item, f, c, b, ice))
