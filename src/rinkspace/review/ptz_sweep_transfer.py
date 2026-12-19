"""Transfer a fixed-trajectory sensitivity test to every prior row, including bounded and fixed points."""
from __future__ import annotations

import numpy as np

from . import ptz_compare, ptz_depth_model as model, ptz_depth_report as depth, ptz_geometry
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_revision_page import load_file
from ..session import ptz_sweep as ss, ptz_contours, ptz_factors, ptz_direction, ptz_identity
from ..session.ptz_segments import signature

NAME = "fixed_joint"
LAYERS = ("ice", "top", "foot", "ink", "tip")


class Surface:
    def __init__(self, base, changes):
        self.base = base
        self.changes = changes
        self.paths, self.keys, self.period, self.core = base.paths, base.keys, base.period, base.core

    def at(self, key, s):
        pos, tangent = self.base.at(key, s)
        z = self.changes[key]
        return (pos+[0., 0., z] if z else pos), tangent


class Centre:
    """Apply the calibrated per-exposure vertical pivot response exactly as in the cell replay."""
    def __init__(self, camera, dz):
        self.camera = camera
        self.pts, self.dz = camera.pts, dz

    def project(self, core, index, world, jac=False):
        shifted = world.copy()
        shifted[:, 2] -= self.dz[index]
        return self.camera.project(core, index, shifted, jac=jac)


def clocks(core, c, camera, slope, centre):
    """Evaluate each native centre and half interval without interpolation across cuts."""
    t = np.empty(2*len(c.pts)-1)
    t[::2] = c.time
    t[1::2] = (c.time[1:]+c.time[:-1])*.5
    a, b = (q.pose(core, t) for q in (c, camera))
    require(not (a["status"] | b["status"]).any() and np.array_equal(a["log_f"], b["log_f"])
            and np.array_equal(a["pan"], b["pan"]) and np.array_equal(a["tilt"], b["tilt"]), "motion changed")
    dz = slope*(a["log_f"]-centre)/np.log(2.)
    point = b["centre"].copy()
    point[:, 2] += dz
    trace = np.einsum("ijk,ijk->i", a["rotation"], b["rotation"])
    angle = 1000.*np.arccos(np.clip((trace-1.)/2., -1., 1.))
    out = np.c_[t, a["log_f"], a["centre"], point, angle]
    require(np.isfinite(out).all(), "invalid inter-frame pose")
    return out, dz[::2]


def transform(shot, c, solution):
    f, w = shot.f, shot.w
    offsets, centres = solution
    epoch = depth.installation(w)
    anchor = centres[epoch]
    delta = model.physical(offsets, centres, epoch, anchor)
    unit = w["metres"]
    camera, _ = model.transforms(c, np.empty((0, 3)), np.empty(0), delta, np.zeros(3), 1., unit)
    scale = 1./(1000.*unit)
    pose, dz = clocks(f.core, c, camera, offsets.get((epoch, "octave"), 0.)*scale, anchor)
    layer = []
    for path in f.paths.values():
        if path["layer"] == "board":
            layer.append({"board.top":1, "board.bottom":2}[path["label"]])
        else:
            layer.append({"ice":0, "advertisement":3}[path["layer"]])
    shifts = np.array([delta[model.PARAMS.index(k)] for k in LAYERS[:4]])*scale
    g = Surface(f, {k:shifts[v] for k, v in zip(f.keys, layer)})
    return g, Centre(camera, dz), pose, np.array(layer)[shot.pid]


def errors(shot, f, camera):
    a = dict(shot.a, row=np.arange(shot.n), keep=np.ones(shot.n, bool))
    z = ptz_geometry.residuals(f, a, camera, init=a["s"])
    _, tips = ptz_factors.tips_xy(f, camera, shot.tips)
    e = np.r_[z["err"], shot.measured-tips]
    require(len(e) == len(shot.frame) and np.isfinite(e).all(), "invalid full transfer")
    return e


def source(job):
    item, scope, *_ = job[0][0][0][1][0]
    return item, scope


def full(job, solution):
    item, scope = source(job)
    change = load_file(scope/"change.npz")
    shot, _ = ptz_contours.assemble(item, change)
    c = ss.baseline(job)
    require(np.array_equal(shot.c.pts, c.pts), "full clock")
    g, trial, pose, layer = transform(shot, c, solution)
    layer[shot.n:] = 4
    locked = np.zeros(len(layer), bool)
    locked[change["index"]] = change["locked"]
    e0 = errors(shot, shot.f, c)
    e1 = errors(shot, g, trial)
    flow = np.stack([*ptz_compare.motion(shot, c), *ptz_compare.motion(shot, trial)], axis=1)
    return dict(pts=c.pts, pose=pose, flow=flow, row=shot.idx, frame=shot.frame.astype(np.int32),
                path=shot.pid.astype(np.int32), layer=layer.astype(np.int8), uv=shot.pixel,
                weight=shot.weight, locked=locked, fixed=shot.ranks == 2, before=e0, after=e1)


def worker(job, solution, stage):
    from . import ptz_sweep_transfer as this
    item, scope = source(job)
    dest = job[1]
    offsets, centres = solution
    epoch = depth.installation(ss.context(job)[0])
    token = dict(source=digest(dest/"replay.json"), trial=NAME, scope=digest(scope/"change.npz"),
                 centre=float(centres[epoch]), parameters=depth.coefficients(offsets, centres, epoch),
                 code=signature(this, ptz_compare, ptz_direction, ptz_contours, ptz_identity, ptz_factors, ptz_geometry))
    if not valid(dest, "transfer", token):
        require(stage != "report", "stale full replay")
        z = full(job, solution)
        ptz_identity.save(dest, "transfer", token, z, rows=len(z["row"]), all=len(z["frame"]),
                          centres=len(z["pts"]), intervals=len(z["pts"])-1)
    return read(dest/"transfer.json")["rows"]
