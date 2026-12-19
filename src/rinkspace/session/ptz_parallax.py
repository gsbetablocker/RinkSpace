"""Conditional camera and rink changes on complete, registered reconstruction packets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..review.ptz_admission import load_camera
from ..review.ptz_audit import save_json
from ..review.ptz_reconstruction import seed_camera
from ..storage import AssetStore
from ..review.ptz_inputs import checked, digest, plan, read, require
from ..review.ptz_geometry import field, residuals
from ..review.ptz_replay import arrays
from . import ptz_bundle as ba
from .ptz_experiment import save_arrays
from .ptz_factors import coords, revised_field
from .ptz_reconstruct import prepare


@dataclass
class RingDirections:
    values: np.ndarray
    directions: np.ndarray
    records: np.ndarray
    raw: dict
    faceoff: str | None = None
    circles: tuple = ()
    plane_basis: np.ndarray | None = None

    def plane(self, change):
        return None if self.plane_basis is None else self.plane_basis * change[-2:]

    def shifted(self, shot, change):
        # Historical fits stop at the house/lane block or at its first stripe.
        gap = self.directions.shape[1] - len(change)
        if (self.circles and gap in (7, 10)) or (not self.circles and self.faceoff and gap == 3):
            change = np.r_[change, np.zeros(gap)]
        f = revised_field(shot.f, shot.core, self.raw, self.values + self.directions @ change)
        if self.plane_basis is not None:
            f.marking_plane = self.plane(change)
            f.tables = {h: t for h, t in f.tables.items() if f.paths[h]["layer"] != "ice"}
        return f


def faceoff_directions(raw, values, label, metres):
    """Independent x, y, radius in cm in IceToleranceGeometry::faceoff / hockey_radius."""
    matches = [p for p in raw["paths"] if p["label"] == label]
    require(len(matches) == 1 and matches[0].get("measurement") == "centreline",
            "one measured faceoff centreline required")
    i = matches[0].get("generated_code", -1) - 406
    require(0 <= i < 4 and raw["shared_geometry_options"] == 1023 and len(raw["shared_layout"]) == 155,
            "expected a generated faceoff circle on layout155")
    scale = metres * values[6 + 20]
    require(np.isfinite(scale) and scale > 0, "invalid nominal faceoff radius")
    d = np.zeros((len(values), 3))
    d[6 + 39 + np.array([82, 86, 91]) + i, np.arange(3)] = 0.01 / scale
    return d


def ring_directions(shot, targets, *, lanes=True):
    """XY and three radii per house, then independent rear lane offsets, all in cm."""
    g = shot.w["geometry"]
    raw = read(checked(g["structure"]))
    with np.load(checked(g["snapshot"])) as z:
        values = z["scene_values"]
    metres = shot.w["metres"]
    base = coords(raw, values, targets, metres)
    dirs = np.zeros((len(values), (6 if lanes else 5) * len(targets)))
    by_label = {p["label"]: p for p in raw["paths"]}
    for j, label in enumerate(targets):
        code = by_label[label + ":inner"]["generated_code"]
        h = (code - 100) // 4
        col = j * 5
        dirs[:, col : col + 3] = base[:, 3 * j : 3 * j + 3]
        for i, scale in [(2, values[13]), (3, 1.0)]:
            # IceToleranceGeometry::radius, in cm, through the same native path generator.
            dirs[6 + 39 + 16 + 4 * h + i, col + i + 1] = 0.01 / (metres * values[10] * scale)
        if lanes:
            # Independent centre offsets already exist in layout155. House changes
            # still propagate to all generated lines and intersections.
            dirs[6 + 147 + 4 + h % 4, 5 * len(targets) + j] = 0.01 / (metres * values[15])
    records = np.zeros((len(shot.f.keys), 12), np.int32)
    for p in raw["paths"]:
        if "generated_code" in p:
            records[shot.f.ids[p["id"]], :2] = 1, p["generated_code"]
    label = shot.w.get("faceoff")
    if label:
        dirs = np.c_[dirs, faceoff_directions(raw, values, label, metres)]
    circles = tuple(shot.w.get("circle_labels", ()))
    if circles:
        from .ptz_circle_fit import directions
        dirs = np.c_[dirs, directions(raw, values, circles, metres)]
    return RingDirections(values, dirs, records, raw, label, circles)


def registration(grid):
    g = read(grid)
    summary = checked(g["summary"])
    w = prepare(checked(g["recipe"]), summary.parent.parent.name)
    s = read(summary)
    require(
        w["out"] / "review" / "summary.json" == summary
        and g["held_out"] == s["held_out"] == 0
        and w["field"] == s["geometry_sha256"] == g["geometry_binding"]["value_sha256"]
        and w["scope_sha256"] == g["scope_sha256"] == s["scope_sha256"]
        and digest(checked(g["camera"])) == s["camera"]["sha256"]
        and w["source_sha256"] == g["source"]["sha256"] == s["source_sha256"]
        and list(w["shots"]) == list(s["shots"]) == g["required_shot_ids"],
        "reconstruction binding",
    )
    w.update(verified=True, closed=True, solution="solution", grid=g, summary=s, grid_hash=digest(grid))
    for name in ("flanks.csv", "flank_pairs.csv", "fixed_ice.csv"):
        if name != "fixed_ice.csv" or name in s["evidence"]:
            require(checked(s["evidence"][name]) == w["out"] / "review" / name, "evidence binding")
    require(
        g["programme_id"] == w["scope"]["programme_id"]
        and g["event_id"] == w["scope"]["event_id"]
        and w["tb"] == g["native_time_base"],
        "programme or time base",
    )
    if "registered_observations" in g:
        history = plan(w["job"], programme=g["programme_id"])
        require([r["shot"] for r in history] == list(w["shots"]), "history coverage")
        w["registered"] = {r["shot"]: r for r in history}
    return w


def recover(w, k):
    """Restore both editions of the ice, retaining the actual solved stations."""
    b = ba.BundleShot(w, k)
    path = w["out"] / "solution" / (k + ".npz")
    require(digest(path) == w["summary"]["shots"][k]["camera_sha256"], "unregistered solution")
    z = arrays(path)
    require(
        str(z["data_sha256"]) == digest(b.file) and str(z["seed_sha256"]) == digest(w["out"] / (k + "_seed.npz")),
        "changed shot input",
    )
    b.f.core.motion_projection_threads = 4
    x = z["delta_px"]
    assert_clock = np.array_equal(z["pts"], b.c.pts) and np.array_equal(z["time"], b.c.time)
    require(assert_clock and np.array_equal(z["ctrl"], b.camera(x, z["rig"]).ctrl), "camera control change")
    b.station = z["station"]
    errors = z["err"]
    if "registered" in w:
        item = w["registered"][k]
        require(
            str(z["registered_packet_sha256"]) == item["packet_sha256"]
            and str(z["registered_registration_sha256"]) == item["registration_sha256"],
            "history changed",
        )
        b.add_registered(item, load_camera(w, k, b.c, "refined"))
        require(np.array_equal(b.a["weight"][b.n_current :], z["registered_weight"]), "history weights")
        b.station = np.r_[z["station"], z["registered_station"]]
        errors = np.r_[errors, z["registered_err"]]
    require(
        b.a["keep"].all() and (b.a["weight"] > 0).all() and len(errors) == len(b.a["row"]), "incomplete evidence"
    )
    # Use the fitted rig as the origin of this local chart. The PTZ prior retains
    # its measured navigation origin and the input camera is left untouched.
    b.c = replace(b.c, rig=z["rig"])
    b.units = ba.lateral_scales(w["metres"])
    fixed = dict(b.a, station=b.station, radius=np.zeros(len(errors)))
    r = residuals(b.f, fixed, b.camera(x, z["rig"]), init=b.station)
    require(np.allclose(r["err"], errors, rtol=0.0, atol=1.0e-7), "registration does not replay")
    b.normal = r["normal"]
    return b, x, errors


def equations(w, k, targets, dest):
    b, x, errors = recover(w, k)
    scene = ring_directions(b, targets)
    q, cost = b.linearize(x, b.c.rig, np.zeros(len(b.units)), scene=scene)
    with np.load(w["out"] / "solution" / (k + ".npz")) as result:
        saved = float(result["cost"])
    require(abs(cost - saved) < max(1.0, saved * 0.0005), (k, cost, saved, "linearized cost"))
    save_arrays(
        dest,
        **q,
        units=b.units,
        rows=len(errors),
        primary=b.n_current,
        grid=w["grid_hash"],
        targets=targets,
        pts=b.c.pts,
        rig=b.c.rig,
        cost=cost,
        recorded_cost=saved,
        mag=b.mag,
    )
    print(dest.parent.name, k, len(errors), round(cost, 2), round(saved, 2), flush=True)


def rig_difference(base, rig):
    """Inverse of mount() in physical units, for camera epochs with a common reference."""
    r = np.zeros(len(ba.HEAD_CHART))
    r[0] = ba.Rotation.from_matrix(rig[:9].reshape(3, 3) @ base[:9].reshape(3, 3).T).as_rotvec()[2]
    r[1 : len(ba.PARAMS)] = rig[ba.SLOTS] - base[ba.SLOTS]
    r[17:] = rig[ba.HEAD_SLOTS] - base[ba.HEAD_SLOTS]
    p = rig[9:12]
    require(p @ base[9:12] > 0.9, "incompatible pan axes")
    r[14:16] = (ba.pan_basis(base[9:12]) @ p) / (p @ base[9:12])
    approx = ba.mount(base, r)
    axis = approx[:9].reshape(3, 3) @ p
    r[16] = np.arctan2(axis @ np.cross(approx[12:15], rig[12:15]), approx[12:15] @ rig[12:15])
    require(np.allclose(ba.mount(base, r), rig, atol=1.0e-9, rtol=0.0), "incompatible camera reference")
    return r


def chart_change(base, local, units):
    """d local normalized controls / d common normalized controls at the common reference."""

    def to_local(x):
        return rig_difference(local, ba.mount(base, x * units)) / units

    eye = np.eye(len(units)) * 1.0e-4
    return to_local(eye[0] * 0.0), np.stack([(to_local(e) - to_local(-e)) / 2.0e-4 for e in eye], axis=1)


CAMERA = ba.PARAMS + ba.HEAD_PARAMS
GROUPS = dict(
    fixed=(),
    pivot=("pivot_x", "pivot_y", "height"),
    pupil=("pupil1", "pupil2"),
    lens=(
        "cx",
        "cy",
        "eta",
        "k1",
        "k1_zoom",
        "p1",
        "p2",
        "cx_zoom",
        "cy_zoom",
        "k2",
        "k2_zoom",
        "wide_k1",
        "wide_k2",
        "wide_p1",
        "wide_p2",
    ),
    readout=("readout",),
    fixed_readout=tuple(h for h in CAMERA if h != "readout"),
    full=CAMERA,
)
FIELD = dict(
    fixed=(),
    centres=(0, 1),
    inner=(2,),
    radii=(2, 3, 4),
    rings=(0, 1, 2, 3, 4),
    lanes=(0, 1, 2, 3, 4),
    compact=(0, 1, 2),
)


def solve(
    qs, group, camera, ice, *, tie=(), strength=1.0, camera_limit=2.0, prior=240.0, extra=None, previous=None
):
    """One bounded Schur update. Camera charts are per source unless explicitly tied by installation."""
    from scipy.optimize import lsq_linear

    require(len(qs) and set(qs) == set(group), "shot groups")
    first = next(iter(qs.values()))
    nc = len(CAMERA)
    houses = len(first["targets"])
    nf = first["H"].shape[0] - nc
    require(nf in (5 * houses, 6 * houses), "house chart size")
    units = first["units"]

    def grouping(k):
        programme, epoch = group[k]
        return (None if epoch in tie else programme, epoch)

    keys = list(dict.fromkeys(grouping(k) for k in qs))
    n = len(keys) * nc + nf
    normal, gradient = np.zeros((n, n)), np.zeros(n)
    indices, maps, bases = {}, {}, {}
    raw = {}
    for key in keys:
        rigs = {}
        for k, q in qs.items():
            if grouping(k) != key:
                continue
            old = rigs.setdefault(group[k], q["rig"])
            require(np.array_equal(old, q["rig"]), "inconsistent input installation")
        ref = next(iter(rigs.values()))
        if len(rigs) > 1:
            ref = ba.mount(ref, np.mean([rig_difference(ref, v) for v in rigs.values()], axis=0))
        bases[key] = ref
        for src, rig in rigs.items():
            maps[src] = (np.zeros(nc), np.eye(nc)) if len(rigs) == 1 else chart_change(ref, rig, units)
    for k, q in qs.items():
        require(
            np.array_equal(q["units"], units) and np.array_equal(q["targets"], first["targets"]),
            "incompatible physical units or target layout",
        )
        slot = keys.index(grouping(k)) * nc
        ii = indices[k] = np.r_[slot : slot + nc, n - nf : n]
        origin, basis = maps[group[k]]
        T = np.eye(nc + nf)
        T[:nc, :nc] = basis
        u = np.r_[origin, np.zeros(nf)]
        H, g = q["H"], q["g"]
        if extra is not None and k in extra:
            H = H + extra[k][0]
            g = g + extra[k][1]
        normal[np.ix_(ii, ii)] += T.T @ H @ T
        gradient[ii] += T.T @ (g + H @ u)

    mask = np.r_[
        np.tile(np.isin(CAMERA, GROUPS[camera]), len(keys)),
        np.tile(np.isin(np.arange(5), FIELD[ice]), houses),
        np.full(nf - 5 * houses, ice in ("compact", "lanes")),
    ]
    cap = np.r_[
        np.full(n - nf, camera_limit), np.tile([7.0, 7.0, 4.0, 4.0, 4.0], houses), np.full(nf - 5 * houses, 8.0)
    ]
    sigma = np.r_[np.tile([2.0, 2.0, 1.5, 1.5, 1.5], houses), np.full(nf - 5 * houses, 3.0)]
    precision = np.r_[np.full(n - nf, prior), 240.0 * strength / sigma**2]
    # Constrain the absolute physical displacement from the registration, not
    # each separate iteration. All members of a block must share its state.
    old = np.zeros(n)
    if previous is not None:
        require(not tie and set(previous) == set(qs), "incremental chart must match the source groups")
        for k, ii in indices.items():
            old[ii] = previous[k]
        require(all(np.array_equal(old[ii], previous[k]) for k, ii in indices.items()), "changed shared state")
        require(np.all(np.abs(old) <= cap + 1.0e-9), "invalid cumulative step")
        gradient += precision * old
    z = np.zeros(n)
    if mask.any():
        A = normal + np.diag(precision)
        R = np.linalg.cholesky((A + A.T)[mask][:, mask] * 0.5).T
        result = lsq_linear(
            R, np.linalg.solve(R.T, -gradient[mask]), bounds=((-cap - old)[mask], (cap - old)[mask]), method="bvls"
        )
        require(result.success and np.isfinite(result.x).all(), "conditional solution")
        z[mask] = result.x
    for k, q in qs.items():
        d = z[indices[k]].copy()
        if group[k][1] in tie:
            ref = ba.mount(bases[grouping(k)], d[:nc] * units)
            d[:nc] = rig_difference(q["rig"], ref) / units
        raw[k] = d
    return raw


def backsubstitute(c, q, delta, variant=None):
    require(np.array_equal(q["pts"], c.pts) and np.array_equal(q["rig"], c.rig), "chart origin")
    basis = q.get("chord", q["conditional"]) if variant == "chord" else q["conditional"]
    step = basis @ np.r_[1.0, delta]
    if "origin_rig" in q:
        rig = ba.mount(q["origin_rig"], q["units"] * (q["head"] + delta[: len(CAMERA)]))
    else:
        rig = ba.mount(c.rig, q["units"] * delta[: len(CAMERA)])
    require(abs(rig[37]) < 0.019 and np.isfinite(step).all(), "readout or local motion")
    return replace(c, rig=rig, ctrl=c.ctrl + step.reshape(-1, 3) / q["mag"])


def protected_step(qs, groups, extra, *, camera="full", ice="compact", max_growth=0.2):
    """Limit predicted cost increases per programme and installation, in percent of total cost.

    This only controls the local proposal. Check actual residuals separately on the native replay.
    """
    from collections import defaultdict

    scale = dict.fromkeys(groups.values(), 1.0)
    for _ in range(50):
        weighted = {k: dict(v, H=v["H"] * scale[groups[k]], g=v["g"] * scale[groups[k]]) for k, v in qs.items()}
        change = solve(weighted, groups, camera, ice, camera_limit=0.5, prior=12000.0, extra=extra)
        costs, increments = defaultdict(float), defaultdict(float)
        for k, d in change.items():
            v = qs[k]
            costs[groups[k]] += float(v["cost"])
            increments[groups[k]] += d @ v["g"] + 0.5 * d @ v["H"] @ d
        ratio = {
            name: round(float(100 * value / max(1.0e-8, costs[name])), 3) for name, value in increments.items()
        }
        if max(ratio.values()) <= max_growth * 1.005:
            return change
        for name, value in ratio.items():
            if value > max_growth:
                scale[name] *= min(2.0, (value / max_growth) ** 0.35)
    raise ValueError("incompatible per-installation budgets")


def candidates(qs, groups, info, tie):
    """Vary the rig, physical paint and the two lane offsets on the same reference."""

    def profiles(absolute, relative):
        return {
            k: (absolute * v["H"] + relative * v["Hgap"], absolute * v["g"] + relative * v["ggap"])
            for k, v in info.items()
        }

    variants = {}
    for name in ("fixed", "pivot", "pupil", "lens", "readout", "full"):
        variants["ptz" if name == "fixed" else name] = solve(qs, groups, name, "fixed")
    variants["tied"] = solve(qs, groups, "full", "fixed", tie=tie)
    for name in ("inner", "centres", "rings", "lanes"):
        variants[name] = solve(qs, groups, "fixed", name)
    variants["shape"] = solve(qs, groups, "fixed", "compact", extra=profiles(500.0, 0.0))
    mix = profiles(500.0, 1000.0)
    variants["paired"] = solve(qs, groups, "fixed", "compact", extra=mix)
    variants["camera"] = solve(qs, groups, "full", "fixed", camera_limit=0.5, prior=12000.0, extra=mix)
    variants["joint"] = protected_step(qs, groups, mix)
    # A sensitivity check on the other views. Keep every input, equivalent to
    # halving the assumed standard deviations of the non-flank shape terms.
    cross = {k: (a, b) if groups[k][1] in tie else (4 * a, 4 * b) for k, (a, b) in mix.items()}
    variants["cross"] = protected_step(qs, groups, cross)
    variants["chord"] = variants["cross"]
    variants["tied_joint"] = solve(
        qs, groups, "full", "compact", camera_limit=0.5, prior=12000.0, extra=mix, tie=tie
    )
    return variants


def replay_shot(w, k, targets, q, steps, root, *, restored=None):
    """Evaluate the nonlinear camera, re-search the material stations and evaluate every interval."""
    from ..review.ptz_replay import motion, model_samples

    b, x, errors = restored or recover(w, k)
    c = b.camera(x, b.c.rig)
    scene = ring_directions(b, targets)
    review = w["out"] / "review" / (k + ".npz")
    require(digest(review) == w["summary"]["shots"][k]["replay_sha256"], "changed replay")
    with np.load(review) as z:
        require(
            np.array_equal(z["pts"], c.pts) and np.allclose(z["final"], errors[: b.n_current], atol=1.0e-7),
            "original replay",
        )
        before = dict(flow=z["flow_median"], mid=z["mid"][:-1], support=z["flow_n"], drift=z["slow_drift"])
    meta = dict(
        frame=b.a["frame"],
        path=b.a["path"],
        pts=c.pts,
        primary=b.n_current,
        grid=w["grid_hash"],
        labels=[p["label"] for p in b.f.paths.values()],
        layers=[p["layer"] for p in b.f.paths.values()],
    )
    save_arrays(root / (k + "_base.npz"), err=errors, **before, **meta)
    for name, d in steps.items():
        if name == "chord" and "chord" not in q:
            continue
        cc = backsubstitute(c, q, d, name)
        ff = scene.shifted(b, d[len(CAMERA) :])
        require(ff.keys == b.f.keys, "material path change")
        err = residuals(ff, b.a, cc, init=b.station, guard_print=True)["err"]
        m = model_samples(cc, ff)
        mid = m["midpoint_px"][:-1]
        require(
            len(mid) == len(c.pts) - 1
            and not m["invalid"].any()
            and np.isfinite(mid).all()
            and np.isfinite(err).all(),
            "invalid candidate observation, exposure or interval",
        )
        mv = motion(w, k, cc, ff)
        require(len(mv["flow_median"]) == len(mid), "motion clock")
        save_arrays(
            root / (k + "_" + name + ".npz"),
            pts=c.pts,
            grid=w["grid_hash"],
            ctrl=cc.ctrl,
            rig=cc.rig,
            delta=d,
            err=err,
            mid=mid,
            flow=mv["flow_median"],
            support=mv["flow_n"],
            drift=mv["slow_drift"],
        )
        print(root.name, k, name, len(err), np.percentile(abs(err), [50, 95]).round(3), flush=True)


REPLAY = ("joint", "camera", "cross", "inner", "chord")


def setup(args):
    spec = read(args.spec)
    targets = spec["targets"]
    require(
        spec["schema"] == "rinkspace.ptz-experiment/1"
        and len(targets) == len(set(targets)) == 2
        and set(targets).isdisjoint(spec["controls"]),
        "two different targets and separate controls",
    )
    data = AssetStore(Path.cwd()).data.resolve()
    out = (data / args.out).resolve()
    require(out != data and out.is_relative_to(data), "data directory")
    tasks = {}
    groups = {}
    tie = set()
    identity = {}
    for grid in args.grid:
        w = registration(grid)
        name = w["scope"]["programme_id"]
        require(
            name not in tasks and w["job"].resolve() == (args.spec.resolve().parent / spec["job"]).resolve(),
            "different events or repeated programme",
        )
        require(
            not out.is_relative_to(w["out"])
            and not w["out"].is_relative_to(out)
            and (out / name).resolve().parent == out,
            "isolated output required",
        )
        policy = w["job"].parent / "ptz_identity.json"
        mounts = read(policy)["flank_mounts"]
        identity[name] = dict(grid=w["grid_hash"], mask=digest(w["mask"]), policy=digest(policy))
        tasks[name] = w
        for k, s in w["shots"].items():
            epoch = w["scope"]["rig_bindings"][s["mount"]]["installation_id"]
            groups[name, k] = (name, epoch)
            if s["mount"] in mounts:
                tie.add(epoch)
    require(
        len(tasks) >= 2
        and len({(v["field"], v["metres"], v["geometry"]["structure"]["sha256"]) for v in tasks.values()}) == 1,
        "need registered programmes on one rink",
    )
    require(
        any(len({p for p, e in groups.values() if e == epoch}) > 1 for epoch in tie),
        "no common flank installation",
    )
    marker = out / "parallax.json"
    binding = dict(schema="rinkspace.ptz-parallax/1", spec=digest(args.spec), inputs=identity, order=list(tasks))
    if out.exists() and any(out.iterdir()):
        require(
            args.resume and marker.exists() and read(marker) == binding, "different experiment or missing --resume"
        )
    else:
        require(args.stage in ("normals", "all"), "run normals first")
        out.mkdir(parents=True, exist_ok=True)
        save_json(marker, binding)
    return tasks, groups, tie, spec, out


def context(w, targets):
    f = field(w)
    f.core.motion_projection_threads = 4
    shot = SimpleNamespace(w=w, f=f, core=f.core)
    return shot, ring_directions(shot, targets)


def normals(name, w, spec, out):
    from ..review import ptz_parallax as pp

    root = out / name
    root.mkdir(exist_ok=True)
    pp.measure(w, spec, root)
    targets = spec["targets"]
    shot, scene = context(w, targets)
    for k in w["shots"]:
        dest = root / (k + ".npz")
        equations(w, k, targets, dest)
        obs = pp.selected(root / "shape.csv", k, targets)
        if obs:
            c = load_camera(w, k, seed_camera(w, k), "solution")
            H, g, P, r = pp.profile_normal(obs, scene, shot, c, arrays(dest))
            save_arrays(root / (k + "_shape.npz"), H=H, g=g, Hgap=P, ggap=r)


def system(tasks, targets, out):
    from ..review.ptz_parallax import rows, selected

    qs, info, files = {}, {}, {}

    def bind(path):
        files[path.relative_to(out).as_posix()] = digest(path)
        return path

    for name, w in tasks.items():
        root = out / name
        table = bind(root / "shape.csv")
        require(all(r["prog"] == name for r in rows(table)), "misassigned image measurements")
        for k, s in w["shots"].items():
            q = qs[name, k] = arrays(bind(root / (k + ".npz")))
            require(
                str(q["grid"]) == w["grid_hash"]
                and np.array_equal(q["pts"], s["pts"][s["live"]])
                and np.array_equal(q["targets"], targets),
                "conditional chart binding",
            )
            if selected(table, k, targets):
                info[name, k] = arrays(bind(root / (k + "_shape.npz")))
    require(info and any(v["Hgap"].any() for v in info.values()), "missing simultaneous source evidence")
    return qs, info, files


def run(args):
    from ..review import ptz_parallax as pp

    tasks, groups, tie, spec, out = setup(args)
    targets = spec["targets"]
    index = out / "normals.json"
    building = args.stage in ("all", "normals") and not (args.resume and index.exists())
    if building:
        for name, w in tasks.items():
            normals(name, w, spec, out)
    qs, info, files = system(tasks, targets, out)
    if building:
        save_json(index, files)
    require(read(index) == files, "changed equations or image measurements")
    chords(
        tasks,
        targets,
        qs,
        out,
        build=building or (args.stage in ("all", "normals") and not (out / "chords.json").exists()),
    )
    if args.stage == "normals":
        return 0
    proposals = candidates(qs, groups, info, tie)
    if args.stage in ("all", "fit", "compare"):
        pp.screen(tasks, spec, qs, proposals, out)
        if args.stage == "fit":
            return 0
    if args.stage in ("all", "replay"):
        for (name, k), q in qs.items():
            replay_shot(tasks[name], k, targets, q, {n: proposals[n][name, k] for n in REPLAY}, out / name)
    if args.stage in ("all", "compare"):
        pp.report(tasks, spec, qs, proposals, out, args.view)
    return 0


def chord_rows(w, k):
    from ..review.ptz_ice import line_chords

    f = field(w)
    c = load_camera(w, k, seed_camera(w, k), "refined")
    labels = [p["label"] for p in f.paths.values()]
    root = w["out"]
    with np.load(root / (k + "_final_data.npz")) as a:
        data = {h: a[h] for h in ("frame", "profile_index", "path", "family", "normal", "uv", "ring_ambiguous")}
        require(str(a["profiles_sha256"]) == digest(root / (k + "_source.npz")), "source stripe profiles")
    with np.load(root / (k + "_source.npz")) as z:
        for name, ii, count, width, ratio, _ in line_chords(f, c, data, z["stats"], central_only=True):
            for j, i in enumerate(ii):
                yield dict(
                    programme=w["scope"]["programme_id"],
                    shot=k,
                    pts=c.pts[data["frame"][i]],
                    idx=i,
                    label=labels[data["path"][i]],
                    house=name,
                    x=data["uv"][i, 0],
                    y=data["uv"][i, 1],
                    old=int(data["ring_ambiguous"][i]),
                    inside=count[j],
                    ratio=ratio[j],
                    width=width[j],
                )


def chord_chart(w, k, targets, ids, q, path):
    """Hold the shared field and installation fixed. Reprofile PTZ with less trust in centre chords."""
    from ..review.ptz_ice import coincident_lines

    b, x, errors = restored = recover(w, k)
    mask = np.zeros(len(errors), bool)
    mask[ids] = True
    n = b.n_current
    if n < len(mask):
        with np.load(b.file) as z:
            a = {h: z[h] for h in ("frame", "path", "uv", "family")}
        old = {h: b.a[h][n:] for h in ("frame", "path", "uv", "fixed")}
        same = coincident_lines(dict(a, ring_ambiguous=mask[:n]), old, old["path"])
        mask[n:] = same & ~b.registered_ring
    b.a["weight"][mask] *= 0.05
    require((b.a["weight"] > 0.0).all(), "chord packet")
    alt, _ = b.linearize(x, b.c.rig, np.zeros(len(b.units)), scene=ring_directions(b, targets))
    q["chord"] = alt["conditional"]
    save_arrays(path, conditional=q["chord"], rows=np.flatnonzero(mask), grid=w["grid_hash"])
    print(path.parent.name, k, "centre chords", len(ids), int(mask[n:].sum()), flush=True)
    return restored


def chords(tasks, targets, qs, out, *, build):
    from ..review.ptz_report import csv_file

    table = out / "central.csv"
    index = out / "chords.json"
    if build:
        records = []
        files = {}
        for (name, k), q in qs.items():
            found = list(chord_rows(tasks[name], k))
            records.extend(found)
            ids = sorted({r["idx"] for r in found if not r["old"]})
            if ids:
                dest = out / name / (k + "_centre.npz")
                chord_chart(tasks[name], k, targets, ids, q, dest)
                files[dest.relative_to(out).as_posix()] = digest(dest)
        csv_file(
            table,
            records,
            fields=[
                "programme",
                "shot",
                "pts",
                "idx",
                "label",
                "house",
                "x",
                "y",
                "old",
                "inside",
                "ratio",
                "width",
            ],
        )
        save_json(index, dict(files=files, table=digest(table), normals=digest(out / "normals.json")))
    binding = read(index)
    require(
        binding["table"] == digest(table) and binding["normals"] == digest(out / "normals.json"), "chord evidence"
    )
    for (name, k), q in qs.items():
        path = out / name / (k + "_centre.npz")
        key = path.relative_to(out).as_posix()
        if key in binding["files"]:
            require(binding["files"][key] == digest(path), "changed centre weights")
            with np.load(path) as z:
                require(str(z["grid"]) == tasks[name]["grid_hash"], "chord grid")
                q["chord"] = z["conditional"]
