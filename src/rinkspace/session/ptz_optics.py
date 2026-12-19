"""Shared optical perturbations on the screened mount, with immutable source clocks."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from rinkspace.core.gpu import ResidentResidualProblem
from rinkspace.review import ptz_mounts
from rinkspace.review.ptz_audit import save_json
from rinkspace.review.ptz_compare import masks
from rinkspace.review.ptz_evidence import parallel, prepare
from rinkspace.review.ptz_inputs import digest, read, require
from rinkspace.storage import AssetStore
from .ptz_experiment import equations, save_arrays
from .ptz_factors import Shot, temporal_priors, tips_xy


COLUMNS = ("pupil1_cm", "pupil2_cm", "k10", "k11", "k20", "k21", "p1", "p2",
           "wide_k1", "wide_k2", "wide_p1", "wide_p2")
CHART = np.r_[13:15, 20:26, 27:31]
PHYSICAL = np.r_[22:24, 31:37, 39:43]
MODES = ("standard", "balanced")
VARIANTS = ("recovered", "pupil", "lens", "both", "weight", "weight_pupil", "weight_lens", "weight_both")


def units(cm):
    return np.r_[1/cm, 1/cm, np.ones(len(COLUMNS)-2)]


def balance(weight, frame, near, far, n):
    """Conserve the pre-Huber sum of squared weights per exposure, including at the cap."""
    require(not (near & far).any() and len(near) == len(far) == len(frame), "side masks")
    out = weight.copy()
    mass = np.stack([np.bincount(frame[m], weights=weight[:len(m)][m]**2, minlength=n)
                     for m in (near, far)], axis=1)
    total = mass.sum(axis=1)
    # Require one effective row on each side. Never promote a few gate hints into a full side.
    both = mass.min(axis=1) >= 1.-1e-10
    target = np.minimum(total/2, 9*mass.min(axis=1))
    updated = np.where(mass < total[:, None]/2, target[:, None], (total-target)[:, None])
    updated[~both] = mass[~both]
    factors = np.sqrt(np.divide(updated, mass, out=np.ones_like(mass), where=mass > 0))
    for j, m in enumerate((near, far)):
        idx = np.flatnonzero(m)
        out[idx] *= factors[frame[idx], j]
    return out, mass, factors


def weighted(shot):
    m = masks(shot)
    return balance(shot.weight, shot.a["frame"], m["board_near"] | m["ad_near"],
                   m["board_far"] | m["ad_far"], len(shot.c.pts))


class OpticalShot(Shot):
    """Reuse the native Schur assembly and local LM with a different shared chart."""

    def moved(self, base, delta):
        rig = base.rig.copy()
        require(rig.shape == (43,) and delta.shape == (len(COLUMNS),), "expected zoom/wide rig")
        rig[PHYSICAL] += delta*units(self.cm)
        return replace(base, rig=rig)

    def resident(self, cam, f, shift, seed, stations, normal, shared):
        require(not np.any(shift), "field must remain fixed")
        if not shared:
            return super().resident(cam, f, shift, seed, stations, normal, False)
        # rs_gpu_configure_camera must run before the linearization is installed.
        u, _ = tips_xy(f, cam, self.tips)
        gpu = ResidentResidualProblem(self.native, board=f.board, layout=self.state[6:161],
            options=self.raw["shared_geometry_options"], rig=cam.rig, controls=cam.ctrl,
            first_control_time=cam.first, control_dt=cam.dt, image_height=1080, codes=self.code,
            stations=np.r_[stations, u], times=cam.time[self.frame], observed=self.pixel)
        try:
            gpu.configure_geometry([f.paths[f.keys[i]] for i in self.used])
            gpu.configure_projection_time_support(half_seconds=.022)
            extra = sparse.csr_matrix((self.motion.shape[0], len(COLUMNS)))
            directions = sparse.hstack([self.motion, extra], format="csr")
            rig = np.zeros((31, directions.shape[1]))
            rig[CHART, self.motion.shape[1]+np.arange(len(CHART))] = units(self.cm)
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


def verified(folder, hashes):
    return all((folder/k).is_file() and digest(folder/k) == h for k, h in hashes.items())


def normals(item, spec):
    w, src, _, evidence, dest = item
    done = dest/"normals.json"
    if done.exists() and verified(dest, read(done)["hashes"]):
        return "cached"
    shot = OpticalShot(w, src, spec)
    name = read(evidence/"recovered.json")["key"]["selection"]
    with np.load(evidence/"seeds.npz") as z, np.load(evidence/"recovered.npz") as old:
        i = z["names"].tolist().index(name)
        seed = replace(shot.c, ctrl=z["ctrl"][i], rig=z["rig"][i])
        require(np.array_equal(seed.rig, old["rig"]) and np.array_equal(seed.pts, z["pts"])
                and np.array_equal(seed.time, old["time"]) and seed.rig.shape == (43,), "seed/clock")
    other, mass, factor = weighted(shot)
    for mode, weight in zip(MODES, (shot.weight, other)):
        shot.weight = weight
        save_arrays(dest/(mode+".npz"), **equations(shot, seed))
    save_arrays(dest/"weights.npz", pts=seed.pts, mass=mass, factor=factor)
    save_json(done, dict(hashes={k+".npz":digest(dest/(k+".npz")) for k in (*MODES, "weights")}))
    return shot.n


def setup(args):
    data = AssetStore(Path.cwd()).data.resolve()
    evidence, out = (data/args.evidence).resolve(), (data/args.out).resolve()
    require((evidence/"evidence.json").is_file() and (evidence/"result.json").is_file(),
            "need completed evidence")
    spec, inputs, _, evidence = prepare(SimpleNamespace(spec=args.spec, experiment=args.experiment,
                                                       out=args.evidence, resume=True))
    require(out != data and out.is_relative_to(data) and all(not out.is_relative_to(p) and
            not p.is_relative_to(out) for p in (evidence, inputs[0][1].parents[1], inputs[0][2].parents[1])),
            "separate diagnostic output required")
    choices = {ptz_mounts.identity(x):x["candidate"] for x in read(evidence/"selection.json")["groups"]}
    key = dict(code=digest(Path(__file__)), evidence=digest(evidence/"evidence.json"),
               selection=digest(evidence/"selection.json"), inputs=[])
    items = []
    for w, src, trial, source in inputs:
        dest = out/w["programme"]/w["shot"]
        require(dest.resolve().is_relative_to(out), "unsafe shot path")
        info = read(source/"recovered.json")
        require(info["key"]["selection"] == choices[ptz_mounts.identity(w)] and
                info["key"]["camera"] == w["camera_sha256"] and info["key"]["code"] == digest(Path(ptz_mounts.__file__))
                and info["key"]["screen"] == digest(source/"screen.json") and verified(source, info["hashes"])
                and verified(source, read(source/"screen.json")["hashes"]), "stale screened camera")
        key["inputs"].append([digest(source/k) for k in
                             ("recovered.json", "multi_view.npz", "material.npz", "edges.npz", "points.npz")])
        items.append((w, src, trial, source, dest))
    marker = out/"optics.json"
    if out.exists():
        require(args.resume and marker.is_file() and read(marker) == key, "use a new optics directory")
    else:
        out.mkdir(parents=True)
        save_json(marker, key)
    for *_, dest in items:
        dest.mkdir(parents=True, exist_ok=True)
    return spec, items, out


def run(args):
    require(args.workers > 0, "worker count")
    spec, items, out = setup(args)
    if args.stage in ("all", "normals"):
        parallel(items, normals, min(2, args.workers), spec)
    if args.stage in ("all", "fit"):
        from .ptz_optics_fit import profiles, fit
        params = profiles(items, out)
        parallel(items, fit, min(2, args.workers), spec, params)
    if args.stage in ("all", "replay"):
        from rinkspace.review.ptz_optics_report import replay
        parallel(items, replay, args.workers, spec)
    if args.stage in ("all", "report"):
        from rinkspace.review.ptz_optics_report import report
        report(items, spec, out)
    return 0
