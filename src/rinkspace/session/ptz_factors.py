"""Immutable factors for conditional PTZ, common mount and house-geometry experiments."""
from __future__ import annotations

import copy
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy import sparse

from rinkspace.core.gpu import (ResidentResidualProblem, build_spline_delta_priors, concat_priors)
from rinkspace.core.native import NativeCore
from rinkspace.review.ptz_geometry import field
from rinkspace.review.ptz_inputs import cameras, checked, read, require


@lru_cache(maxsize=1)
def backend(path, sha):
    return NativeCore(checked(dict(path=path, sha256=sha)))


def coords(raw, state, targets, metres):
    """Native 155-slot independent-lane layout. Each direction is one centimetre."""
    require(raw["shared_geometry_options"] == 1023 and len(raw["shared_layout"]) == 155,
            "requires the independent-lane free-metric layout")
    matrix = np.zeros((len(state), 3*len(targets)))
    cm = .01/metres
    for j, name in enumerate(targets):
        path = next(p for p in raw["paths"] if p["label"] == name+":inner")
        code = path["generated_code"]
        house, ring = divmod(code-100, 4)
        require(4 <= house < 8 and ring == 1, "expected a rear house inner ring")
        # See IceToleranceGeometry::house and ::radius. Preserve common centres and nested topology.
        dev = 6 + 39
        matrix[dev+4+house, 3*j] = cm/state[9]
        matrix[dev+12+house%4, 3*j+1] = cm/state[9]
        matrix[dev+16+4*house+ring, 3*j+2] = cm/(state[10]*state[12])
    return matrix


def revised_field(base, native, raw, values):
    """Use the native generators for rings AND all dependent lanes and connection lines."""
    f = copy.copy(base)
    f.paths = dict(base.paths)
    f.tables = base.tables.copy()
    for spec in raw["paths"]:
        if "generated_code" not in spec:
            continue
        key = spec["id"]
        kind, parameters = native.shared_geometry(base.board, values[6:161], spec["generated_code"],
                                                 options=raw["shared_geometry_options"])
        require(kind == f.paths[key]["kind"], key)
        f.paths[key] = dict(f.paths[key], parameters=parameters)
        f.tables.pop(key, None)
    return f


def correction_matrix(n, stride):
    """Coarse cubic increments to the existing control net. Each shot has its own net."""
    x = np.arange(n, dtype=float)/stride
    u = x-np.floor(x)
    ids = np.floor(x).astype(int)[:, None] + np.arange(4)
    weights = np.c_[(1-u)**3, 3*u**3-6*u**2+4, -3*u**3+3*u**2+3*u+1, u**3]/6
    basis = sparse.csr_matrix((weights.ravel(), ids.ravel(), np.arange(n+1)*4), shape=(n, ids.max()+1))
    # When the last sample is exactly on a knot the rightmost cubic basis is zero everywhere.
    basis.eliminate_zeros()
    basis = basis[:, np.asarray(basis.sum(axis=0)).ravel() > 0]
    return sparse.kron(basis, sparse.diags([.001, .001, .003]), format="csr")


def tips_xy(f, cam, x):
    """Recompute physical extremum, never move the measured raw image coordinate."""
    st, coord = np.zeros(len(x)), np.zeros(len(x))
    for pid in np.unique(x[:, 1]).astype(int):
        idx = np.flatnonzero(x[:, 1] == pid)
        frames, axis, sign = x[idx, :4][:, [0, 2, 3]].astype(int).T
        key = f.keys[pid]
        def trace(u):
            y = f.at(key, u.ravel() % 1)[0]
            q = cam.project(f.core, np.repeat(frames, u.shape[1]), y)
            require(not q["status"].any(), f"ring extremum outside native support {key}")
            return np.take_along_axis(q["uv"].reshape(len(u), -1, 2), axis[:, None, None], axis=2)[:, :, 0]
        y = trace(np.tile(np.arange(32)/32, (len(idx), 1)))
        seed = np.argmax(sign[:, None]*y, axis=1)/32
        for h in (1/32, 1/320, 1/3200):
            a, b, c = trace(seed[:, None]+[-h, 0, h]).T
            den = a+c-2*b
            seed += .5*h*np.clip((a-c)/np.where(abs(den)>1e-12, den, 1), -2, 2)
        st[idx] = seed % 1
        coord[idx] = trace(st[idx, None])[:, 0]
    return st, coord


def raw_tips(x):
    # Identical to the accepted two-reader test in the read-only audit.
    ok = ((x[:, 12] < 5) & (abs(x[:, 11]) <= 10) & np.isfinite(x[:, 7]) &
          (abs(x[:, 6]-x[:, 7]) <= 18))
    return x[ok]


def bind_mount(c, alt, rig, core):
    if alt is not None:
        require(np.array_equal(alt.rig, rig), "candidate must have one physical rig per installation")
        return alt
    # Transport the old orientation over a near-ice 3D grid. These virtual points
    # only initialize controls and are discarded before the first linearization.
    t = np.unique(np.r_[c.time[::4], c.time[-1]])
    pose = c.pose(core, t)
    rays = np.array([[u, v, 1.] for u in (-480, 0, 480) for v in (-240, 0, 240)])
    r = np.broadcast_to(rays, (len(t), len(rays), 3)).copy()
    r[:, :, 0] /= pose["fx"][:, None]
    r[:, :, 1] /= pose["fy"][:, None]
    r = r @ pose["rotation"]
    z = pose["centre"][:, None, 2]
    distance = -z/np.minimum(r[:, :, 2], -1.e-6)
    distance = np.where((distance > .09) & (distance < .98), distance, .45)
    xyz = (pose["centre"][:, None, :] + r*distance[:, :, None]).reshape(-1, 3)
    times = np.repeat(t, len(rays))
    def project(cam):
        p = cam.project(core, None, xyz, times=times)
        require(not p["status"].any(), "invalid transfer projection")
        return p["uv"].reshape(len(t), -1)
    target = project(c)
    new = replace(c, rig=rig.copy(), ctrl=c.ctrl.copy())
    tc = c.first+np.arange(len(c.ctrl))*c.dt
    for _ in range(5):
        current = project(new)
        jac = np.stack([(project(replace(new, ctrl=new.ctrl+d))-current)/1e-6
                        for d in np.eye(3)*1e-6], axis=2)
        grad = np.einsum("nki,nk->ni", jac, target-current)
        step = np.linalg.solve(jac.transpose(0, 2, 1)@jac+np.eye(3), grad[..., None])[..., 0]
        new.ctrl += np.stack([np.interp(tc, t, s) for s in step.T], axis=1)
    return new


def temporal_priors(cam, core, flow):
    """Anchor changes of controls, with separate within-shot, measured flow bridges."""
    n = len(cam.ctrl)
    batches = []
    for stencil, sigma in [([1], [.003, .003, .008]), ([-1, 1], [.00014, .00014, .00038]),
                            ([1, -2, 1], [.00008, .00008, .00024])]:
        width = len(stencil)
        size = 3*(n+1-width)
        indices = np.full((size, 8), -1, np.int32)
        coeffs = np.zeros((size, 8))
        indices[:, :width] = np.arange(size)[:, None]+3*np.arange(width)
        coeffs[:, :width] = stencil
        target = np.sum(cam.ctrl.ravel()[indices]*coeffs, axis=1)
        batches.append(dict(kinds=np.zeros(size, np.int32), indices=indices, coeffs=coeffs,
                            targets=target, weights=1/np.tile(sigma, size//3), huber_deltas=np.zeros(size)))
    if len(flow):
        ix = flow[:, 0].astype(int)
        xyz = flow[:, 14:17].astype(float)
        def project(cam, idx):
            q = cam.project(core, idx, xyz)
            q["uv"][q["status"] != 0] = np.nan
            return q["uv"]
        end = project(cam, ix+1)
        delta = flow[:, 4:6]-end+project(cam, ix)
        jac = np.stack([(project(replace(cam, ctrl=cam.ctrl+d), ix+1)-end)/1e-6
                        for d in np.eye(3)*1e-6], axis=2)
        normals = flow[:, 12:14].astype(float)
        mask = flow[:, 11] < .5
        proj = normals[mask, :, None]*normals[mask, None, :]
        jac[mask] = proj@jac[mask]
        delta[mask] = (proj@delta[mask, :, None])[:, :, 0]
        w = np.nan_to_num(1/(1+(np.linalg.norm(delta, axis=1)/1.3)**2))
        blocks = np.zeros((len(cam.pts), 3, 4))
        aug = np.concatenate((jac, delta[:, :, None]), axis=2)
        np.add.at(blocks, ix, np.nan_to_num(jac.transpose(0, 2, 1)@aug)*w[:, None, None])
        rows = np.flatnonzero(np.bincount(ix, weights=w, minlength=len(blocks)) >= 4)
        if len(rows):
            poses = cam.pose(core, cam.time)
            ref = np.stack([poses[k] for k in ("pan", "tilt", "log_f")], axis=1)
            mag = poses["fx"][rows]
            reg = np.zeros((len(rows), 3, 3))
            reg[:, range(3), range(3)] = np.c_[mag, mag, np.full(len(rows), 750.)]**2
            steps = np.linalg.solve(blocks[rows, :, :3]+reg, blocks[rows, :, 3:])[..., 0]
            deltas = ref[rows+1]-ref[rows]+steps
            sig = 1.2/np.c_[mag, mag, np.full(len(rows), 750.)]
            batches.append(build_spline_delta_priors(
                times_a=np.repeat(cam.time[rows], 3), times_b=np.repeat(cam.time[rows+1], 3),
                channels=np.tile(np.arange(3), len(rows)), deltas=deltas.ravel(), sigmas=sig.ravel(),
                n_controls=n, first_control_time=cam.first, control_dt=cam.dt, huber_delta=2.5))
    return concat_priors(*batches)


class Shot:
    def __init__(self, w, path, spec):
        self.w = w
        self.path = path
        self.spec = spec
        self.c, _, self.alt = cameras(w)
        self.f = field(w)
        lib = spec["native_library"]
        self.native = backend(lib["path"], lib["sha256"])
        self.raw = read(w["geometry"]["structure"]["path"])
        self.state = np.load(w["geometry"]["snapshot"]["path"])["scene_values"]
        self.cm = w["metres"]*100
        self.scene_matrix = coords(self.raw, self.state, spec["targets"], w["metres"])
        self.ng = self.scene_matrix.shape[1]
        self.motion = correction_matrix(len(self.c.ctrl), spec["correction_stride"])
        with np.load(path/"rows.npz") as z:
            self.idx = np.flatnonzero(z["keep"] & z["current"])
            self.a = {k: z[k][self.idx] for k in ("uv", "frame", "path", "s", "fixed", "normal",
                                                  "station", "radius", "gate_row", "xyz", "duv")}
        with np.load(path/"pixels.npz") as z:
            self.tips = raw_tips(z["tips"])
            self.flow = z["flow"]
            self.proxy = z["proxy"]
            self.mask = z["support"][self.idx]
        self.names = np.array([p["label"] for p in self.f.paths.values()])
        self.layers = np.array([p["layer"] for p in self.f.paths.values()])
        self.kind = np.array([p["kind"] for p in self.f.paths.values()])
        a = self.a
        require((a["path"] >= 0).all() and np.isfinite(a["s"]).all(), "unresolved material rows")
        self.n = len(self.idx)
        self.axis = self.tips[:, 2].astype(int)
        self.measured = self.tips[np.arange(len(self.tips)), 4+self.axis]+self.tips[:, 6]
        self.pid = np.r_[a["path"], self.tips[:, 1].astype(int)]
        self.frame = np.r_[a["frame"], self.tips[:, 0].astype(int)]
        self.pixel = np.vstack([a["uv"], self.tips[:, 4:6]])
        self.pixel[self.n+np.arange(len(self.tips)), self.axis] = self.measured
        self.used, self.code = np.unique(self.pid, return_inverse=True)
        self.records = np.zeros((len(self.used), 12), np.int32)
        lookup = {x["id"]: x["generated_code"] for x in self.raw["paths"] if "generated_code" in x}
        for i, pid in enumerate(self.used):
            key = self.f.keys[pid]
            if key in lookup:
                self.records[i, :2] = 1, lookup[key]
        self.ranks = 1+np.r_[a["fixed"].astype(np.int32), np.zeros(len(self.tips), np.int32)]
        self.offsets = np.r_[0, np.cumsum(2*self.ranks)].astype(np.int32)
        # Equalise repeated contour samples per frame. Never turn mask hints into new exclusions.
        _, by_name = np.unique(self.names, return_inverse=True)
        g = by_name[a["path"]]*len(self.c.pts)+a["frame"]
        weight = 1/np.sqrt(np.maximum(1., np.bincount(g)[g]/12))
        weight[a["fixed"]] = 1.5
        weight[a["gate_row"]] *= .05
        self.weight = np.r_[weight, np.where(self.tips[:, 9] > 0, .7, 1.)]

    def field_at(self, shift):
        return revised_field(self.f, self.native, self.raw, self.state+self.scene_matrix@shift)

    def moved(self, base, delta):
        rig = base.rig.copy()
        rig[15:18] += delta[:3]/self.cm
        rig[37] += delta[3]*.001
        return replace(base, rig=rig)

    def whiten(self, normal):
        weights = np.zeros(self.offsets[-1])
        n = np.vstack([normal, np.eye(2)[self.axis]])
        for rank, width in [(1, 2), (2, 4)]:
            ix = np.flatnonzero(self.ranks == rank)
            unit = n[ix] if rank == 1 else np.array([1., 0., 0., 1.])
            weights[self.offsets[ix, None]+np.arange(width)] = self.weight[ix, None]*unit
        return weights

    def resident(self, cam, f, shift, seed, stations, normal, shared):
        u, _ = tips_xy(f, cam, self.tips)
        values = self.state+self.scene_matrix@shift
        gpu = ResidentResidualProblem(self.native, board=f.board, layout=values[6:161],
                    options=self.raw["shared_geometry_options"], rig=cam.rig, controls=cam.ctrl,
                    first_control_time=cam.first, control_dt=cam.dt, image_height=1080, codes=self.code,
                    stations=np.r_[stations, u], times=cam.time[self.frame], observed=self.pixel)
        try:
            gpu.configure_geometry([f.paths[f.keys[i]] for i in self.used])
            gpu.configure_projection_time_support(half_seconds=.022)
            directions = self.motion
            if shared:
                q = directions.shape[1]
                directions = sparse.hstack([directions, sparse.csr_matrix((directions.shape[0], self.ng+4))],
                                           format="csr")
                scene = np.zeros((len(values), directions.shape[1]))
                scene[:, q:q+self.ng] = self.scene_matrix
                gpu.configure_scene_parameters(values=values, records=self.records, data=[0.], directions=scene)
                rig = np.zeros((31, directions.shape[1]))
                rig[6:9, -4:-1] = np.eye(3)/self.cm
                rig[26, -1] = .001
                gpu.configure_camera_parameters(directions=rig, max_readout=.022)
            gpu.configure_priors(**temporal_priors(seed, self.native, self.flow))
            groups = np.arange(len(self.frame)+1, dtype=np.int32)
            gpu.configure_linearization(directions=directions, local_ids=np.full(len(self.frame), -1, np.int32),
                    local_scales=np.empty(0), group_offsets=groups, members=groups[:-1],
                    ranks=self.ranks, weight_offsets=self.offsets, weights=self.whiten(normal), huber_delta=3.)
            return gpu
        except BaseException:
            gpu.close()
            raise
