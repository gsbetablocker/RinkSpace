"""Compare immutable camera and field hypotheses on a single set of measured pixels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from rinkspace.storage import AssetStore
from rinkspace import ptz_storage
from rinkspace.review.ptz_geometry import field
from rinkspace.review.ptz_inputs import cameras, checked, digest, plan, read, require
from rinkspace.review.ptz_audit import save_json, valid_cache
from .ptz_factors import Shot, bind_mount


def eliminate(matrix, gradient, local):
    """Eliminate only this shot's PTZ increments. Coordinates are physical cm and ms."""
    a = matrix[:local, :local].tocsc()
    b = matrix[:local, local:].toarray()
    d = matrix[local:, local:].toarray()
    y = splu(a).solve(np.c_[gradient[:local], b])
    result = d-b.T@y[:, 1:]
    return dict(H=(result+result.T)/2, g=gradient[local:]-b.T@y[:, 0],
                conditional=-y, raw_H=d, raw_g=gradient[local:])


def equations(shot, cam):
    zero = np.zeros(shot.ng)
    a = shot.a
    with shot.resident(cam, shot.f, zero, cam, a["s"], a["normal"], True) as gpu:
        initial = gpu.evaluate("cuda")
        require(not initial["status"].any(), "non-finite projection at linearization")
        dev = np.linalg.norm(initial["values"][:shot.n, -2:]+a["duv"], axis=1)
        result = gpu.linearize()["summary"]
        blocks = gpu.export_sparse_blocks()
        g = blocks["shared_g"]
        upper = sparse.csr_matrix((blocks["shared_values"], blocks["csr_columns"], blocks["csr_offsets"]),
                                  shape=(len(g), len(g)))
        matrix = upper + sparse.triu(upper, k=1).T
        require(np.isfinite(g).all() and not result["failed_rows"], "native linearization failed")
        out = eliminate(matrix, g, shot.motion.shape[1])
        return dict(**out, seed=cam.ctrl, rig=cam.rig, input_cost=result["huber_cost"],
                    rows=shot.n, tips=len(shot.tips), discrepancy=np.percentile(dev, [50, 95, 100]))


def save_arrays(p, **arrays):
    ptz_storage.check_growth(sum(np.asarray(a).nbytes for a in arrays.values()), p)
    with ptz_storage.staging(p) as temp:
        with temp.open("wb") as stream:
            np.savez(stream, **arrays)
        ptz_storage.publish(temp, p)


def setup(spec_path, out_path, resume):
    spec = read(spec_path)
    require(spec["schema"] == "rinkspace.ptz-experiment/1", "experiment schema")
    require(len(spec["targets"]) == len(set(spec["targets"])) == 2 and
            set(spec["targets"]).isdisjoint(spec["controls"]), "two distinct targets and separate controls")
    require(isinstance(spec["correction_stride"], int) and spec["correction_stride"] > 0, "correction stride")
    sigma = [*spec["field_sigma_cm"], *spec["mount_sigma_cm"], spec["readout_sigma_ms"], spec["probe_cm"]]
    require(len(spec["field_sigma_cm"]) == len(spec["mount_sigma_cm"]) == 3 and
            np.isfinite(sigma).all() and min(sigma) > 0, "positive priors and probe")
    checked(spec["native_library"])
    job = spec_path.resolve().parent/spec["job"]
    settings = read(job)
    data = AssetStore(Path.cwd()).data.resolve()
    audit = data/"events"/settings["event_id"]/spec["audit"]
    out = (data/out_path).resolve()
    require(out.is_relative_to(data) and data != out and not out.is_relative_to(audit.resolve()), "output directory")
    require(read(audit/"audit.json")["job"] == digest(job), "wrong audit job")
    tasks = plan(job)
    mounts, seeds, items = set(), {}, []
    starts, scenes = {}, set()
    marker = out/"experiment.json"
    identities = []
    for w in tasks:
        rel = Path(w["programme"])/w["shot"]
        src = audit/rel
        dest = out/rel
        require(dest.resolve().is_relative_to(out), "unsafe output")
        require(valid_cache(w, src, "geometry") and valid_cache(w, src, "pixels"), f"stale {src}")
        identities.append([digest(src/"geometry.json"), digest(src/"pixels.json")])
        if w["field"] not in scenes:
            fields = field(w)
            for name in spec["targets"]:
                v = next(p["parameters"] for p in fields.paths.values() if p["label"] == name+":inner")
                require(np.allclose(starts.setdefault(name, v), v, rtol=0, atol=1e-10),
                        "incompatible initial houses")
            scenes.add(w["field"])
        mount = (w["epoch"], w["mount"])
        mounts.add(mount)
        if "alternative" in w:
            rig = cameras(w)[2].rig
            require(np.array_equal(seeds.setdefault(mount, rig), rig), f"inconsistent seed {mount}")
        items.append((w, src, dest))
    require(mounts == set(seeds), "each installation requires a physical camera seed")
    manifest = dict(job=digest(job), spec=digest(spec_path), inputs=identities,
                    factors=digest(Path(__file__).with_name("ptz_factors.py")),
                    mounts=sorted([list(m) for m in mounts]), source=str(spec_path.resolve()))
    if out.exists():
        require(resume and marker.is_file() and read(marker) == manifest, "use a new candidate directory or --resume")
    else:
        out.mkdir(parents=True)
        ptz_storage.ensure_compressed_dir(out)
        save_json(marker, manifest)
    code = Path(__file__).resolve()
    versions = {p.name:digest(p) for p in
                (code, code.parents[1]/"core"/"gpu.py", code.parents[1]/"core"/"native.py")}
    solver = out/"implementation.json"
    if solver.exists():
        require(read(solver) == versions, "solver implementation changed, use a new candidate directory")
    else:
        save_json(solver, versions)
    return spec, items, seeds, out


def stage_normals(spec, items, seeds):
    for i, (w, src, dest) in enumerate(items, 1):
        dest.mkdir(parents=True, exist_ok=True)
        files = [dest/(name+".npz") for name in ("registered", "pooled")]
        if all(p.is_file() for p in files):
            continue
        shot = Shot(w, src, spec)
        alt = bind_mount(shot.c, shot.alt, seeds[w["epoch"], w["mount"]], shot.native)
        for p, cam in zip(files, [shot.c, alt]):
            if not p.exists():
                save_arrays(p, **equations(shot, cam))
        print("normal", i, w["programme"], w["shot"], shot.n, len(shot.tips), flush=True)


def spectrum(h):
    d = np.sqrt(np.maximum(np.diag(h), 1e-18))
    values = np.linalg.eigvalsh(h/np.outer(d, d))
    return dict(normalized_eigenvalues=values.tolist(), rank=int(sum(values > 1e-6*values[-1])),
                columns=len(h), smallest_value=float(values[0]))


def conditional_fit(h, g, scale, fixed=None):
    """Small common-parameter profile, after the native per-shot linearizations."""
    free = np.ones(len(g), bool)
    x = np.zeros(len(g))
    if fixed:
        for idx, value in fixed.items():
            x[idx] = value
            free[idx] = False
    hh = h+np.diag(1/np.square(scale))
    x[free] = np.linalg.solve(hh[np.ix_(free, free)], -(g+hh@x)[free])
    require(np.isfinite(x).all(), "invalid profile")
    return x


def common(spec, items, out):
    mounts = sorted({(w["epoch"], w["mount"]) for w, _, _ in items})
    ng = 3*len(spec["targets"])
    size = ng+4*len(mounts)
    field_sd = spec["field_sigma_cm"]*len(spec["targets"])
    camera_sd = [*spec["mount_sigma_cm"], spec["readout_sigma_ms"]]*len(mounts)
    h, g = np.zeros((size, size)), np.zeros(size)
    r, b = np.zeros((ng, ng)), np.zeros(ng)
    frozen, frozen_g = r.copy(), b.copy()
    indices = []
    for w, _, dest in items:
        first = ng+4*mounts.index((w["epoch"], w["mount"]))
        idx = np.r_[0:ng, first:first+4]
        indices.append(idx)
        with np.load(dest/"pooled.npz") as z:
            h[np.ix_(idx, idx)] += z["H"]
            g[idx] += z["g"]
        with np.load(dest/"registered.npz") as z:
            r += z["H"][:ng, :ng]
            b += z["g"][:ng]
            frozen += z["raw_H"][:ng, :ng]
            frozen_g += z["raw_g"][:ng]
    joint = conditional_fit(h, g, field_sd+camera_sd)
    mounts_only = conditional_fit(h, g, field_sd+camera_sd, {j: 0 for j in range(ng)})
    geometry = conditional_fit(frozen, frozen_g, field_sd)
    local_geo = conditional_fit(r, b, field_sd)
    variants = dict(ptz=np.zeros(size), shared=mounts_only, rings=np.r_[geometry, np.zeros(size-ng)],
                    local_rings=np.r_[local_geo, np.zeros(size-ng)], joint=joint)
    # Profile the ring coordinate most sensitive to mounting uncertainty.
    c = h[ng:, ng:]
    cross = h[:ng, ng:]
    free_rig = (np.linalg.solve(c, cross.T) if np.linalg.matrix_rank(c) == len(c)
                else np.linalg.pinv(c, hermitian=True)@cross.T)
    profile = h[:ng, :ng]-cross@free_rig
    loss = 1-np.diag(profile)/np.maximum(np.diag(h)[:ng], 1e-18)
    slot = int(np.argmax(loss))
    for key, d in (("minus", -1), ("plus", 1)):
        variants[key] = conditional_fit(h, g, field_sd+camera_sd, {slot: joint[slot]+d*spec["probe_cm"]})
    inv = np.linalg.pinv(h, hermitian=True)
    sig = np.sqrt(np.maximum(0, np.diag(inv)))
    corr = inv/np.maximum(1e-20, np.outer(sig, sig))
    diagnostics = dict(mounts=mounts, targets=spec["targets"], field_parameters=["x_cm", "y_cm", "inner_radius_cm"],
                       rig_parameters=["x_cm", "y_cm", "z_cm", "readout_ms"],
                       eigen=spectrum(h), geometry=spectrum(profile), registered=spectrum(r),
                       information_loss=loss.tolist(), probe_slot=slot, mount_correlations=corr[:ng, ng:].tolist(),
                       variants={key: v.tolist() for key, v in variants.items()})
    save_json(out/"common.json", diagnostics)
    save_arrays(out/"reduced.npz", H=h, g=g, geometry=profile, frozen_H=frozen, frozen_g=frozen_g,
                registered_H=r, registered_g=b)
    for (w, src, dest), idx in zip(items, indices):
        save_arrays(dest/"parameters.npz", **{key: v[idx] for key, v in variants.items()})
    return diagnostics


def local_step(shot, dest, name, delta, normals, fit_key):
    shift, update = delta[:shot.ng], delta[shot.ng:]
    start = replace(shot.c, rig=normals["rig"], ctrl=normals["seed"])
    cam = shot.moved(start, update)
    field = shot.field_at(shift)
    data = dict(shift=shift, rig=cam.rig, pts=cam.pts, time=cam.time, dt=cam.dt, first=cam.first, key=fit_key)
    if name == "rings":
        save_arrays(dest/(name+".npz"), **data, ctrl=cam.ctrl, steps=0, accepted=0,
                    reason="fixed_camera", initial=0., final=0.)
        return
    # Exact conditional back substitution of the native linearized shot block.
    guide = normals["conditional"] @ np.r_[1., delta]
    d = (shot.motion @ guide).reshape(-1, 3)
    require(np.isfinite(d).all(), "nonfinite control increment")
    warm = replace(cam, ctrl=cam.ctrl+d)
    # Re-evaluate the rolling shutter equations nonlinearly at the common hypothesis.
    with shot.resident(warm, field, shift, start, shot.a["s"], shot.a["normal"], False) as gpu:
        gpu.configure_solver(lower=np.empty(0), upper=np.empty(0),
                             device_budget_bytes=int(gpu.creation["free_after_alloc_bytes"]*.75),
                             host_budget_bytes=4*1024**3, damping_metric="jacobi")
        steps = []
        info = gpu.solve(gradient_tolerance=2e-3, step_tolerance=1e-4, relative_cost_tolerance=1e-6,
                         progress=steps.append)
        steps = [record["summary"] for record in steps]
        ctrl = gpu.export_state()["controls"]
        require(np.isfinite(ctrl).all() and np.isfinite(info["final_cost"]), f"invalid state {name}")
        trace = np.array([[s.get(k, np.nan) for k in ("accepted", "old_cost", "trial_cost", "actual_decrease",
                         "predicted_decrease", "gain_ratio", "lambda_next")] for s in steps], dtype=float)
        save_arrays(dest/(name+".npz"), **data, ctrl=ctrl, steps=len(steps), trace=trace,
                    accepted=sum(int(s.get("accepted", False)) for s in steps), reason=info["stop_reason"],
                    initial=steps[0]["old_cost"] if steps else info["final_cost"], final=info["final_cost"])


def fit_shot(w, src, dest, spec):
    signature = hashlib.sha256()
    for p in (dest/"parameters.npz", dest/"pooled.npz", dest/"registered.npz"):
        signature.update(digest(p).encode())
    fit_key = signature.hexdigest()
    with np.load(dest/"parameters.npz") as parameters:
        variants = dict(parameters)
    todo = {}
    for name, delta in variants.items():
        p = dest/(name+".npz")
        if p.is_file():
            with np.load(p) as z:
                if str(z["key"]) == fit_key:
                    continue
        todo[name] = delta
    if not todo:
        return "cached"
    start = time.perf_counter()
    shot = Shot(w, src, spec)
    with np.load(dest/"pooled.npz") as r, np.load(dest/"registered.npz") as s:
        for name, delta in todo.items():
            ref = s if name in ("ptz", "rings", "local_rings") else r
            local_step(shot, dest, name, delta, ref, fit_key)
    return round(time.perf_counter()-start, 2)


def stage_fit(spec, items, out, workers):
    require((out/"common.json").exists(), "run normals first")
    # All processes share the physical GPU. Bound concurrent resident handles by memory.
    with ProcessPoolExecutor(max_workers=min(2, workers), **ptz_storage.pool_budget()) as pool:
        active = {pool.submit(fit_shot, w, src, dest, spec): dest for w, src, dest in items}
        for i, future in enumerate(as_completed(active), 1):
            if future.exception() is not None:
                for pending in active:
                    pending.cancel()
            print("fit", i, active[future].relative_to(out), future.result(), flush=True)


def subset_house_solution(blocks, sigma, radius_ids):
    """Fix omitted radius increments to zero before solving for the coupled translation."""
    from .ptz_house_fit import joint
    if not radius_ids:
        return joint(blocks, sigma)
    require(len(sigma) == 7 and set(radius_ids) <= set(range(4)), "missing radius columns")
    indices = np.r_[0, 1, 2, np.array(sorted(set(radius_ids)))+3]
    parts = [dict(H=b["H"][np.ix_(indices, indices)], g=b["g"][indices]) for b in blocks]
    result = np.zeros(len(sigma))
    result[indices] = joint(parts, np.asarray(sigma)[indices])
    return result


def position_trials(views, ref, workers):
    """Ablate height and then horizontal translation, with identical input factors and guards."""
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from . import ptz_opening_fit as opening, ptz_house_fit as house
    from ..review.ptz_report import csv_file

    parent = ref/"opening_joint"
    out = parent/"separation"
    out.mkdir(exist_ok=True)
    meta, index = read(parent/"summary.json"), read(parent/"inputs.json")
    require(meta["inputs"] == digest(parent/"inputs.json")
            and index["implementation"] == digest(Path(opening.__file__))
            and index["verified"] == digest(ref/"aperture"/"summary.json")
            and all(digest(parent/k) == sha for k, sha in meta["hashes"].items())
            and index["normals"] == {v.name:digest(house.normal_file(v)) for v in views},
            "opening comparison requires the same camera and observation edition")
    bank = opening.inputs(views, ref)
    active = {v.name:(v, opening.packet(bank, i)) for i, v in enumerate(views) if (bank["shot_id"] == i).any()}
    rows = opening.calibrate([r for v, d in active.values() for r in opening.vertical(v, d)])
    vertical = defaultdict(list)
    for row in rows:
        vertical[row["name"]].append(row)
    evidence = {}
    for name, (v, d) in active.items():
        path = parent/(name+"_cuts.npz")
        require(digest(path) == meta["horizontal"][name], "unmatched tip sample")
        tips = opening.arrays(path)
        require(np.array_equal(tips["pts"], [r["pts"] for r in vertical[name]])
                and np.array_equal(tips["pts"], v.camera().pts[tips["frame"]]), "different tip clock")
        evidence[name] = d, vertical[name], tips

    settings = views[0].settings
    def reduce(v, block):
        return house.condense(block, **settings["options"][v.mount])

    params = dict(parent=digest(parent/"summary.json"), code=digest(Path(__file__)))
    history = []
    with ThreadPoolExecutor(workers) as pool:
        original = list(pool.map(house.equations, views))
        initial = list(pool.map(reduce, views, original))
        for name, free in (("plane", 2), ("camera", 0)):
            part = initial
            delta = np.zeros(7)
            for step in range(6):
                def update(i):
                    v = views[i]
                    if v.name not in evidence:
                        return original[i], initial[i]
                    local = part[i]["conditional"]@np.r_[1., delta]
                    block = opening.linearize(v, original[i], evidence[v.name], delta, local, "both")
                    return block, reduce(v, block)
                prior = part
                blocks, part = zip(*pool.map(update, range(len(views))))
                proposal = np.zeros(7)
                if free:
                    slim = [dict(H=p["H"][:free, :free], g=p["g"][:free]) for p in part]
                    proposal[:free] = house.joint(slim, settings["control_sigma"][:free])
                change = max(abs(proposal-delta))
                movement = max(np.max(abs((p["conditional"]-prev["conditional"])@np.r_[1., proposal]))
                               for p, prev in zip(part, prior, strict=True))
                delta = proposal
                history.append(dict(scope=name, iteration=step+1, x=delta[0], y=delta[1],
                                    step_cm=change, local_step=movement))
                if step and change < .002 and movement < 1.e-5:
                    break
            csv_file(out/"position.csv", history)
            print(name, delta, flush=True)
            opening.replay(views, out/name, delta, blocks, pool, dict(**params, scope=name))
    return evidence


def compare_house_pool(args):
    """Solve with all programmes on the same measurements as the transfer trial."""
    from concurrent.futures import ThreadPoolExecutor
    from . import ptz_house_fit as house
    from ..review.ptz_house_review import validate
    from ..review.ptz_report import csv_file

    spec, cfg = read(args.spec), read(args.house_fit)
    root = args.spec.resolve().parent
    data = AssetStore(Path.cwd()).data
    qa = (data/"events"/root.name/"qa").resolve()
    ref = (data/args.out).resolve()
    requested = getattr(args, "house_radius", None) or []
    selected = [k for k in house.RADII if k != "center" and k in requested]
    require(not requested or (cfg.get("fit_radii") and len(selected) == len(requested)), "invalid radius scope")
    folder = "radii_"+"_".join(selected) if selected else "all_programmes"
    out = (ref/folder).resolve()
    require(args.resume and ref.parent == qa and qa.is_relative_to(data) and out.parent == ref
            and cfg.get("edge_control") and cfg["registered"], "need an existing house edge experiment")
    control = cfg["edge_control"]
    source = (qa/control["parent"]).resolve()
    require(source.parent == qa and source != ref and source.name == control["parent"] and
            digest(source/"fit.json") == control["fit_sha256"], "changed edge reference")
    views = [replace(v, out=ref) for mode in (False, True)
             for v in house.views(root, spec, cfg, source, registered=mode)]
    require(read(ref/"inputs.json") == house.input_key(args.spec, args.house_fit, views),
            "different house experiment")
    if args.stage == "aperture":
        from ..review.ptz_house_aperture import run
        return run(views, ref, args.workers)
    if args.stage == "opening-joint":
        from .ptz_opening_fit import run
        from ..review.ptz_experiment_report import opening_support
        result = run(views, ref, args.workers)
        if result == 0:
            opening_support(views, ref, args.workers)
        return result
    if args.stage == "house-separation":
        from ..review.ptz_house_separation import run as separate
        return separate(views, ref, args.workers)
    key = dict(reference=digest(ref/"inputs.json"), pool="all",
               normals={v.name:digest(house.normal_file(v)) for v in views})
    if selected:
        key["free_radii"] = selected
    index = out/"inputs.json"
    if index.exists():
        require(key == read(index), "changed house blocks")
    else:
        require(not out.exists() or not any(out.iterdir()), "occupied comparison folder")
        out.mkdir(exist_ok=True)
        save_json(index, key)

    blocks = [house.condense(house.equations(v), **cfg["options"][v.mount]) for v in views]

    def solve(predicate):
        return subset_house_solution([b for b, v in zip(blocks, views) if predicate(v)],
                                     cfg["control_sigma"], [house.RADII.index(k) for k in selected])

    delta = solve(lambda v: True)
    variations = {"all":delta, "primary":solve(lambda v:v.automatic), "other":solve(lambda v:not v.automatic)}
    for pg in sorted({v.pg for v in views}):
        variations["without_"+pg] = solve(lambda v:v.pg != pg)
    csv_file(out/"sensitivity.csv", [dict(subset=k, x_cm=d[0], y_cm=d[1], z_cm=d[2],
                                         **{name+"_cm":v for name,v in zip(house.RADII, d[3:])})
                                     for k, d in variations.items()])
    print("shared house, cm", delta, flush=True)
    dest = out/"parameters"
    with ThreadPoolExecutor(args.workers) as pool:
        if not (out/"fit.json").exists():
            dest.mkdir(exist_ok=True)
            records = list(pool.map(lambda v:house.write_trial(v, delta, dest), views))
            save_json(out/"fit.json", dict(inputs=digest(index), delta_cm=delta.tolist(),
                                            shots=dict(zip((v.name for v in views), records))))
        validate(views, out, pool, delta)
        if control.get("temporal"):
            from ..review import ptz_ring_check as rings
            records = [row for batch in pool.map(lambda v:rings.mirror_shot(v, out), views) for row in batch]
            if records:
                csv_file(out/"mirror.csv", records)
                report = read(out/"summary.json")
                report["hashes"]["mirror.csv"] = digest(out/"mirror.csv")
                report["mirror"] = dict(attempts=len(records), valid=sum(r["mirror_dx"] is not None for r in records),
                                        code=digest(Path(rings.__file__)))
                save_json(out/"summary.json", report)
    return 0


def run(args):
    require(args.workers > 0, "workers")
    require(not getattr(args, "house_radius", None) or (getattr(args, "house_fit", None)
            and args.stage == "compare"), "partial radius release needs --house-fit --stage compare")
    house_reviews = ("aperture", "opening-joint", "house-separation")
    require(getattr(args, "stage", None) not in house_reviews or getattr(args, "house_fit", None),
            "opening and position checks need --house-fit")
    if getattr(args, "house_fit", None):
        if args.stage in ("compare", *house_reviews):
            return compare_house_pool(args)
        from .ptz_house_fit import run as fit_house
        return fit_house(args)
    cache_stage = getattr(args, "stage", None) in ("cache-check", "cache-trim", "cache-restore")
    if cache_stage:
        require(args.resume and args.line_controls and args.line_from and not args.line_recipe
                and not args.grazing, "cache maintenance needs --resume and an existing line experiment")
    require(bool(getattr(args, "faceoff_from", None)) == bool(getattr(args, "faceoff", None)),
            "supply both --faceoff-from and --faceoff")
    require(not getattr(args, "faceoff_from", None) or args.oblique_from, "--faceoff-from requires --oblique-from")
    require((getattr(args,"stage",None)=="grazing")==bool(getattr(args,"grazing",None)),
            "supply both --stage grazing and --grazing")
    if getattr(args, "stage", None) in ("lines","grazing") or any(getattr(args, key, None) for key in
            ("line_controls","line_from","line_recipe","line_identity")):
        require(getattr(args, "faceoff_from", None) and getattr(args, "line_controls", None)
                and getattr(args, "line_from", None) and not getattr(args, "circle_from", None)
                and (cache_stage or args.stage in ("lines", "all", "normals", "fit", "replay", "compare", "grazing")),
                "line controls require --faceoff-from, --line-controls and --line-from")
        require(cache_stage or args.stage in ("lines","normals","grazing") or getattr(args,"line_recipe",None),
                "joint line refinement requires --line-recipe")
    if getattr(args, "stage", None) == "scale" or getattr(args, "lane_pair", None):
        require(args.stage == "scale" and getattr(args, "faceoff_from", None) and getattr(args, "lane_pair", None),
                "scale requires --faceoff-from and --lane-pair")
    if getattr(args, "circle_prior", None):
        require(getattr(args, "circle_from", None), "--circle-prior requires --circle-from")
    if getattr(args, "circle_from", None):
        require(getattr(args, "faceoff_from", None) and args.stage not in ("scale", "circles", "metric"),
                "--circle-from requires an existing faceoff scale comparison")
    if getattr(args, "stage", None) == "metric":
        require(getattr(args, "faceoff_from", None) and len(getattr(args, "circle_control", None) or []) == 1
                and not getattr(args, "circle_view", None), "metric requires --faceoff-from and one --circle-control")
    elif (getattr(args, "stage", None) == "circles" or getattr(args, "circle_view", None)
            or getattr(args, "circle_control", None)):
        require(getattr(args, "stage", None) == "circles" and getattr(args, "faceoff_from", None)
                and getattr(args, "circle_view", None), "circle views require --faceoff-from and --stage circles")
    if getattr(args, "oblique_from", None):
        from . import ptz_oblique
        require(args.reconcile_from and args.depth_from and args.shift_from and args.balance_from and args.joint_from
                and args.grid and len(args.grid) >= 2, "--oblique-from requires the reconciled input chain")
        if getattr(args, "faceoff_from", None):
            if getattr(args, "line_from", None):
                from ..review import ptz_line_controls
                return ptz_line_controls.run(args)
            if getattr(args, "circle_from", None):
                from . import ptz_circle_fit
                return ptz_circle_fit.run(args)
            from . import ptz_faceoff
            return ptz_faceoff.run(args)
        return ptz_oblique.run(args)
    if getattr(args, "reconcile_from", None):
        from . import ptz_ice_marks
        require(args.depth_from and args.shift_from and args.balance_from and args.joint_from and
                args.grid and len(args.grid) >= 2, "--reconcile-from requires the complete depth inputs")
        return ptz_ice_marks.run(args)
    if getattr(args, "depth_from", None):
        from . import ptz_depth_fit
        require(args.shift_from and args.balance_from and args.joint_from and args.grid and len(args.grid) >= 2,
                "--depth-from requires --shift-from, --balance-from, --joint-from and registered grids")
        return ptz_depth_fit.run(args)
    if getattr(args, "shift_from", None):
        from . import ptz_shift
        require(args.balance_from and args.joint_from and args.grid and len(args.grid) >= 2,
                "--shift-from requires --balance-from, --joint-from and registered grids")
        return ptz_shift.run(args)
    if getattr(args, "balance_from", None):
        from . import ptz_balance
        require(args.joint_from and args.grid and len(args.grid) >= 2, "--balance-from requires --joint-from and registered grids")
        return ptz_balance.run(args)
    if getattr(args, "joint_from", None):
        from . import ptz_joint
        require(args.grid and len(args.grid) >= 2, "--joint-from requires registered grids")
        return ptz_joint.run(args)
    if getattr(args, "grid", None):
        from . import ptz_parallax
        return ptz_parallax.run(args)
    require(not getattr(args,"view",None), "--view requires registered grids")
    spec, items, seeds, out = setup(args.spec, args.out, args.resume)
    if args.stage in ("all", "normals"):
        stage_normals(spec, items, seeds)
        common(spec, items, out)
    if args.stage in ("all", "fit"):
        stage_fit(spec, items, out, args.workers)
    if args.stage in ("all", "compare", "replay"):
        from rinkspace.review.ptz_compare import compare
        compare(spec, items, out, args.workers, ready=args.stage == "replay")
    return 0
