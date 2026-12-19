"""Constrained common-field update after the cross-view scale analysis."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np

from . import ptz_faceoff as fa, ptz_parallax as pa
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import on_ice
from ..review.ptz_inputs import digest, read, require
from ..storage import AssetStore


def directions(raw, values, labels, metres):
    """Stripe x/y/r and front house x/y/outer/middle, all in centimetres."""
    stripe = pa.faceoff_directions(raw, values, labels[0], metres)
    paths = {p["label"]: p for p in raw["paths"]}
    i, edge = divmod(paths[labels[1]]["generated_code"] - 100, 4)
    require(0 <= i < 4 and edge == 3 and paths[labels[2]]["generated_code"] == 102 + 4 * i, "front house required")
    cm = 0.01 / metres
    w = values[9]
    margin = values[1] - 1.5 * w
    require(w > 0 and margin > 0 and values[10] > 0 and values[13] > 0 and values[15] > 0, "invalid field scale")
    D = np.zeros((len(values), 4))
    base = 6 + 39
    D[base + 4 + i, 0] = cm / w
    # row_y is parameterized by consecutive differences and a common margin.
    row = np.eye(4)[i] * cm
    D[base : base + 3, 1] = np.diff(row) / w
    D[base + 3, 1] = (row[0] + row[-1]) / (2 * margin)
    D[base + 12 + i, 1] = -cm / w
    # Preserve the longitudinal sides at the front anchor when its centre moves.
    D[6 + 147 + i, 1] = -cm / values[15]
    D[base + 16 + 4 * i + 3, 2] = cm / values[10]
    D[base + 16 + 4 * i + 2, 3] = cm / (values[10] * values[13])
    return np.c_[stripe, D]


def qualify(p, c, sample, paths):
    from ..review.ptz_circle_views import competitors

    b = p.b
    mask = sample["used"]
    sample["repeat"] = mask.copy()
    sample["part"] = np.array([paths.index(j) for j in b.a["path"][sample["index"]]], int)
    sample["sight"] = np.zeros(len(mask))
    sample["nearest"] = np.full(len(mask), np.nan)
    sample["covered"] = np.zeros(len(mask), bool)
    if not mask.any():
        return
    ix = np.flatnonzero(mask)
    pg = sample["part"][ix]
    fr = sample["frame"][ix]
    xy = sample["original"][ix] + sample["normal"][ix] * sample["measurements"][:, ix, 0].mean(0)[:, None]
    world, _ = on_ice(b.f.core, c, fr, xy)
    nearest, _ = competitors(b.f, c, np.array(p.scene.circles)[pg], fr, xy)
    sample["nearest"][ix] = nearest
    covered = np.zeros(len(ix), bool)
    for h in b.f.paths.values():
        if h["layer"] == "ice" and h["kind"] == 1 and h["label"].endswith(":outer"):
            x, y, _, r = h["parameters"][:4]
            covered |= (pg == 0) & (np.linalg.norm(world - [x, y], axis=1) < r)
    sample["covered"][ix] = covered
    width = sample["measurements"][:, ix, 2].mean(0)
    ok = np.isfinite(world).all(1) & ~covered & (nearest >= np.where(pg == 0, 4 + 0.5 * width, 7.0))
    for j, path in enumerate(paths):
        sel = (pg == j) & ok
        centre = b.f.paths[b.f.keys[path]]["parameters"][:2]
        angle = world[sel] - centre
        ray = centre - c.rig[15:17]
        sample["sight"][ix[sel]] = (angle @ ray) ** 2 / np.maximum(1.0e-14, (ray @ ray) * np.sum(angle**2, axis=1))
    mask[ix] = ok


def columns(p, paths, xyz, xy):
    D = np.zeros((len(xy), 7))
    for j, label in enumerate(p.scene.circles[:3]):
        idx = p.labels.index(label)
        take = paths == idx
        param = p.b.f.paths[p.b.f.keys[idx]]["parameters"]
        i = 0 if j == 0 else 3
        D[take, i : i + 2] = xy[take]
        D[take, [2, 5, 6][j]] = np.sum(xy[take] * (xyz[take, :2] - param[:2]) / param[3], axis=1)
    return D


def setup(args):
    ctx = fa.setup(Namespace(**{**vars(args), "out": args.circle_from, "stage": "compare", "resume": True}))
    tasks, groups, side, spec, ref, src, borders, old, parent = ctx
    fa.checked_solution(parent, groups)
    require(read(parent / "inputs.json")["parent"] == digest(old / "result.json"), "different starting field")
    scale = parent / "scale"
    check = read(scale / "result.json")
    require(
        all(digest(scale / name) == h for name, h in check["hashes"].items())
        and read(scale / "inputs.json")["fit"] == digest(parent / "fit.json")
        and read(scale / "inputs.json")["contours"] == digest(parent / "circles" / "result.json"),
        "stale scale diagnosis",
    )
    labels = check["labels"]
    require(labels[0] != args.faceoff and len(labels) >= 3, "different stripe and concentric boundaries required")
    data = AssetStore(Path.cwd()).data.resolve()
    out = (data / args.out).resolve()
    require(
        out.is_relative_to(data)
        and all(
            not out.is_relative_to(d) and not d.is_relative_to(out)
            for d in (ref, src, borders, parent, old.parent, *[w["out"] for w in tasks.values()])
        ),
        "separate circle output required",
    )
    key = dict(
        schema="rinkspace.ptz-circle-fit/1",
        parent=digest(parent / "result.json"),
        scale=digest(scale / "result.json"),
        labels=labels,
    )
    if out.exists() and any(out.iterdir()):
        require(args.resume and read(out / "inputs.json") == key, "different circle fit")
    else:
        require(args.stage in ("normals", "all"), "start with normals")
        out.mkdir(exist_ok=True, parents=True)
        for pg in tasks:
            require((out / pg).resolve().parent == out, "programme path")
            (out / pg).mkdir(exist_ok=True)
        save_json(out / "inputs.json", key)
    tasks = {
        pg: dict(
            w,
            circle_labels=labels,
            circle_prior=getattr(args, "circle_prior", None) or "standard",
            guard_root=old.parent,
            material_ledger=old / "materials.csv",
        )
        for pg, w in tasks.items()
    }
    for w in tasks.values():
        pa.context(w, spec["targets"])
    return tasks, groups, side, spec, ref, src, borders, parent, out


def run(args):
    ctx = setup(args)
    if args.stage in ("normals", "all"):
        fa.normals(ctx, args.workers)
    if args.stage == "normals":
        return 0
    return fa.solve(ctx, args)


def options(prior="standard"):
    require(prior in ("standard", "conservative"), "unknown circle prior")
    config = dict(
        fa.options(),
        limits=[3.0, 3.0, 2.0, 3.0, 3.0, 1.25, 1.25],
        mass=72.0,
        aligned=3.0,
        transverse=0.90,
        margin=0.25,
        protect=320.0,
        field=320.0,
        control=85.0,
        mount=370000.0,
        cap=0.045,
        camera_gain=0.12,
        regional=1000.0,
    )
    if prior == "conservative":
        config.update(control=300.0, mount=1800000.0, cap=0.02, field=15000.0, camera_gain=0.035, regional=2200.0)
    return config


def verify(before, after, labels, d, metres):
    prefix = labels[1].rsplit(":", 1)[0] + ":"
    seen = set()
    for key, prior in before.paths.items():
        h = prior["label"]
        if prior["kind"] == 0 and prior["layer"] == "ice":
            continue
        if h == labels[0]:
            target = d[:3]
        elif h.startswith(prefix):
            target = [*d[3:5], d[5] if h == labels[1] else d[6] if h == labels[2] else 0.0]
        else:
            require(
                np.allclose(prior["parameters"], after.paths[key]["parameters"], atol=1.0e-12, rtol=0.0),
                "changed unrelated path",
            )
            continue
        seen.add(h)
        delta = (np.asarray(after.paths[key]["parameters"]) - prior["parameters"]) * metres * 100
        require(np.allclose(delta[[0, 1, 3]], target, atol=1.0e-8), "field unit or centre mismatch")
    require(set(labels) <= seen, "missing measured circle")
