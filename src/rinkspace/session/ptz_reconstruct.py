"""Cold start from a confirmed shot list. Data products stay in AssetStore."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .. import ptz_storage
from ..review.ptz_inputs import checked, digest, frames, read, require
from ..storage import AssetStore
from .ptz_experiment import save_arrays


def navigation_consensus(index, votes, weight, travel):
    """Verify cut endpoints after multiview voting, without assuming a return across a cut."""
    from .ptz_resection import consensus

    times = np.arange(len(travel) + 1)
    chosen = []
    x, ids, y = consensus(times, index, votes, weight, travel, decisions=chosen)
    failed = []
    # Do not extrapolate from a single neighbour or across an unsupported interval.
    if len(ids) >= 4:

        def jump(i, j):
            delta = y[i] - y[j]
            scale = np.exp(min(y[i, 2], y[j, 2]))
            a, b = sorted((ids[i], ids[j]))
            return np.hypot(np.linalg.norm(delta[:2]) * scale, 800.0 * delta[2]), 180.0 + 3.0 * travel[a:b].sum()

        def strength(i):
            # Only count strong votes in the selected cluster, never at a competing position.
            mask = (index == ids[i]) & (weight > 0)
            u = votes[mask]
            scale = np.exp(np.minimum(u[:, 2], y[i, 2]))
            d = np.hypot(np.linalg.norm(u[:, :2] - y[i, :2], axis=1) * scale, 800.0 * (u[:, 2] - y[i, 2]))
            return weight[mask][d < 20.0]

        for end, a, b in ((0, 1, 2), (-1, -2, -3)):
            d, limit = jump(end, a)
            last, cap = jump(a, b)
            if not (d > limit and last <= cap) or int(ids[end]) in chosen:
                continue
            u = votes[(index == ids[end]) & (weight > 0)]
            scale = np.exp(np.minimum(u[:, 2], y[a, 2]))
            possible = np.hypot(np.linalg.norm(u[:, :2] - y[a, :2], axis=1) * scale, 800.0 * (u[:, 2] - y[a, 2]))
            if (possible <= limit).any():
                continue
            strongest = weight[index == ids[end]].max()
            if all((strength(j) > 2.0 * strongest).sum() >= 2 for j in (a, b)):
                failed.append(int(ids[end]))
    if failed:
        # The seed is propagated. Retain all hypotheses and the subsequent original fit rows.
        keep = ~np.isin(ids, failed)
        ids, y = ids[keep], y[keep]
        x = np.stack([np.interp(times, ids, v) for v in y.T], axis=1)
    return x, ids, y, chosen, failed


def check_navigation(w, args):
    """Recover a completely unmatched cut edge from measured motion before reading materials."""
    from . import ptz_resection as nav
    from ..review.ptz_replay import medians
    from ..review.ptz_geometry import field

    for k, shot in w["shots"].items():
        if (args.shot and k != args.shot) or w.get("selected_mount", shot["mount"]) != shot["mount"]:
            continue
        path = w["out"] / (k + "_seed.npz")
        matches = w["out"] / (k + "_matches.npz")
        track = w["out"] / (k + "_track.npz")
        with np.load(path) as z, np.load(matches) as m:
            require(
                str(z["matches_sha256"]) == digest(matches)
                and str(m["track_sha256"]) == digest(track)
                and np.array_equal(z["pts"], shot["pts"]),
                "navigation bindings",
            )
            index = m["rows"][:, 0].astype(int)
            x, ids, y, chosen, failed = navigation_consensus(index, z["votes"], z["weight"], z["background_travel"])
            if not failed:
                require(
                    np.array_equal(z["anchors"], ids) and np.array_equal(z["context_initial"], x),
                    "navigation vote replay",
                )
                continue
            values = {h: z[h] for h in z.files}
        pts, rig = values["pts"], values["rig"]
        f = field(w)
        f.core.motion_projection_threads = args.workers
        with np.load(track) as tr:
            require(np.array_equal(tr["pts"], pts), "propagation clock")
            trace = []
            state = nav.stabilize(f, rig, pts, w["tb"], x, ids, y, tr, nav.intake(w, k), trace=trace)
            c = nav.spline(pts, w["tb"], rig, state)
            idx, pairs = nav.flow_sample(tr, 42)
            e, _, valid = nav.flow_error(f, c, idx, pairs)
        require(np.array_equal(idx, values["flow_idx"]), "changed pair set")

        def residual(err):
            usable = np.isfinite(err).all(axis=1)
            return medians(idx[usable], np.linalg.norm(err[usable], axis=1), len(pts) - 1)

        old, _ = residual(values["flow_uv"])
        now, n = residual(e)
        edges = np.zeros(len(now), bool)
        if min(failed) < ids[0]:
            edges[: ids[0]] = True
        if max(failed) > ids[-1]:
            edges[ids[-1] :] = True
        require(
            valid.all()
            and (n[edges] >= 16).all()
            and np.max(now[edges]) <= 1.5
            and np.max(now[edges]) < np.max(old[edges])
            and np.nanpercentile(now, 95) <= np.nanpercentile(old, 95),
            "unsupported cut-edge propagation " + k,
        )
        rejected = np.setdiff1d(index[values["weight"] > 0], ids)
        values.update(
            anchors=ids,
            anchor_ptz=y,
            context_initial=x,
            context_ptz=state,
            rejected_anchors=rejected,
            propagated_pts=pts[failed],
            uncorrected_anchors=values["anchors"],
            uncorrected_flow_uv=values["flow_uv"],
            uncorrected_flow_valid=values["flow_valid"],
            uncorrected_ptz=values["context_ptz"],
            uncorrected_step_fraction=values.get("step_fraction", np.empty((0, len(pts)))),
            step_fraction=trace,
            flow_uv=e,
            flow_valid=valid,
        )
        save_arrays(path, **values)
        print(
            k,
            "propagated from supported anchors",
            pts[failed].tolist(),
            "peak",
            np.max(old[edges]),
            np.max(now[edges]),
            flush=True,
        )


def batch_inputs(path, batch, programme):
    """Bind only source, clock and shot identities to the common frozen scene."""
    event = path.parent
    require(
        event.name == batch["event_id"] and programme in batch["programmes"] and Path(programme).name == programme,
        "batch programme",
    )
    root = event / "programmes" / programme
    entry = batch["programmes"][programme]
    scope = read(checked(entry["scope"], root))
    geometry = checked(batch["geometry"], event)
    registration = read(geometry)
    require(
        registration["event_id"] == event.name
        and registration["geometry_binding"]["version_id"] == batch["version"],
        "batch geometry",
    )
    scope["geometry_binding"] = dict(
        registration["geometry_binding"],
        scene_parameters_active=False,
        registration=dict(batch["geometry"], path=str(geometry)),
        registration_version_id=registration["version_id"],
    )
    if "assignment_registry" in entry:
        # Older inventories store assignments separately. Compare just the rig
        # IDs and source intervals. Never pass the registry to the solver.
        archive = read(checked(entry["assignment_registry"], root))
        clock = archive["source_clock"]
        source = scope["source_clock"]
        require(
            clock["source_video_sha256"] == scope["source"]["sha256"]
            and clock["frame_step_pts"] == source["native_pts_step"]
            and clock["time_base"] == [source["time_base_num"], source["time_base_den"]],
            "assignment clock",
        )
        for row in scope["shots"]:
            if row["id"] not in scope["required_shot_ids"]:
                continue
            old = archive["shots"][row["id"]]
            interval = row["processing"]
            rig = row["rig_id"]
            require(old["rig_id"] == rig and scope["rig_bindings"]["ids"][rig] ==
                    batch["installations"][rig]["physical_rig_alias"] and
                    old["scope"]["first_pts"] <= interval["first_pts"] <= interval["last_pts"]
                    <= old["scope"]["last_pts"] and
                    row["rig_binding_status"] == "existing_registered_assignment_not_new_visual_confirmation"
                    and "camera_assignment_human_confirmed" not in row, "assignment conflict "+row["id"])
            row["registry_verified"] = True
        scope["rig_bindings"] = batch["installations"]
    for row in scope["shots"]:
        if row["id"] in scope["required_shot_ids"]:
            rig = row["rig_id"]
            require(scope["rig_bindings"][rig]["installation_id"] ==
                    batch["installations"][rig]["installation_id"], "installation "+rig)
    seeds = [s for s in batch["mount_seeds"] if s != programme]
    require(seeds, "no independent mount seed")
    spec = dict(batch["settings"], schema="rinkspace.ptz-reconstruct/1", output=batch["output"],
                scope=entry["scope"]["path"], context_pts=entry.get("context_pts", {}), mount_seed=seeds[0])
    return root, spec, scope


def prepare(path, output=None, programme=None):
    path = Path(path).resolve()
    spec = read(path)
    if spec["schema"] == "rinkspace.ptz-batch/1":
        root, spec, scope = batch_inputs(path, spec, programme)
    else:
        require(not programme, "programme selector needs batch")
        root = path.parent
        scope = read(root / spec["scope"])
    event = root.parents[1]
    require(spec["schema"] == "rinkspace.ptz-reconstruct/1" and
            scope["event_id"] == event.name and scope["programme_id"] == root.name, "scope")
    data = AssetStore(Path.cwd()).data
    tag = output or spec["output"]
    require(isinstance(tag, str) and Path(tag).name == tag and tag not in ("", ".", ".."), "output name")
    out = (data / "events" / event.name / "programmes" / root.name / tag).resolve()
    require(out.parent == data / "events" / event.name / "programmes" / root.name, "run directory")
    g = scope["geometry_binding"]
    require(g["scene_parameters_active"] is False, "frozen geometry required")
    for k in ("native_library", "structure", "snapshot", "registration"):
        checked(g[k])
    clock = scope["source_clock"]
    tb = [clock["time_base_num"], clock["time_base_den"]]
    step = clock["native_pts_step"]
    job = event / spec["references"]
    refs = read(job)
    materials = read(event/spec["materials"])
    require(materials["job"] == spec["references"], "material policy")
    assets = {key: dict(path=str(checked(obj, event)), sha256=obj["sha256"])
              for key, obj in refs.get("assets", {}).items()}
    w = dict(source=str(checked(scope["source"])), source_sha256=scope["source"]["sha256"],
             geometry=g, assets=assets, field=g["value_sha256"], tb=tb, step=step, gates=[],
             hud=spec["hud_xyxy"], mask=str(out / "people.npz"), data=data, out=out, root=root,
             scope=scope, spec=spec, job=job, config_sha256=digest(path), scope_sha256=digest(root/spec["scope"]))
    shots = {}
    for shot in scope["shots"]:
        k = shot["id"]
        if k not in scope["required_shot_ids"]:
            continue
        registered = programme and shot.get("registry_verified") and "camera_assignment_human_confirmed" not in shot
        require(shot.get("camera_assignment_human_confirmed") is True or registered, k + " unconfirmed")
        s = shot["processing"]
        lo, hi = s["first_pts"], s["last_pts"]
        a, b = spec.get("context_pts", {}).get(k, [lo, hi])
        require(clock.get("first_pts", lo) <= a <= lo <= hi <= b <= clock.get("last_pts", hi) and
                (lo-a) % step == (b-hi) % step == 0 and
                (hi-lo) == (s["native_frame_count"]-1)*step, k + " clock")
        if shots:
            require(last + step == a, k + " gap or overlap")
        pts = np.arange(a, b+1, step, dtype=np.int64)
        shots[k] = dict(pts=pts, live=(pts >= lo) & (pts <= hi), mount=shot["rig_id"])
        last = b
    require(list(shots) == scope["required_shot_ids"], "missing shots")
    w["shots"] = shots
    w["materials"] = materials
    w["metres"] = refs["metres_per_unit"]
    from ..review.ptz_short_side import settings
    w["short_side"] = settings(w)
    from ..review.ptz_print_groups import settings as group_settings
    w["print_groups"] = group_settings(w)
    out.mkdir(parents=True, exist_ok=True)
    ptz_storage.ensure_compressed_dir(out)
    ptz_storage.check_free_space(w["data"])
    return w


def masks(w):
    from ..vision_instances import SourcePersonBoxes
    weights = checked(w["spec"]["person_weights"], w["data"])
    model = SourcePersonBoxes(weights, runtime_directory=w["data"]/"runtime_tools"/"ultralytics_cfg")
    pts = np.concatenate([s["pts"] for s in w["shots"].values()])
    boxes, scores, offsets, batch = [], [], [0], []
    for i, (y, u, v), _ in frames(w, pts):
        im = np.concatenate([y.ravel(), u.ravel(), v.ravel()]).reshape(1620, 1920)
        batch.append(cv2.cvtColor(im, cv2.COLOR_YUV2BGR_I420))
        if len(batch) < 16 and i+1 < len(pts):
            continue
        for pred in model.model.predict(batch, device=0, classes=[0], conf=.16, imgsz=640, verbose=False):
            xy = pred.boxes.xyxy.cpu().numpy()
            conf = pred.boxes.conf.cpu().numpy()
            valid = (xy[:, 3]-xy[:, 1] >= 85) | (xy[:, 2]-xy[:, 0] >= 110)
            boxes.extend(xy[valid] + [-12, -12, 12, 12])
            scores.extend(conf[valid])
            offsets.append(len(boxes))
        if (i+1) % 1024 == 0:
            print("masked", i+1, flush=True)
        batch.clear()
    require(len(offsets) == len(pts)+1, "detection count")
    save_arrays(Path(w["mask"]), **dict(pts=pts, boxes=np.array(boxes).reshape(-1, 4),
                                     offsets=np.array(offsets), scores=np.array(scores),
                                     source_sha256=w["source_sha256"], model_sha256=model.weights_sha256))
    print("masks", len(pts), "no detection", np.sum(np.diff(offsets) == 0))


def damped_step(w, k, f, a, c, initial, selected, dest, before, bad):
    """One conservative retry on the existing spline. No new time samples."""
    from dataclasses import replace
    from .ptz_autofit import repair, replay, model_samples, residuals, camera_path
    from ..review.ptz_admission import load_camera
    from ..review.ptz_reconstruction import seed_camera

    old = c
    trial = load_camera(selected, k, seed_camera(w, k), selected["solution"])
    while old.dt > trial.dt * (1.0 + 1.0e-7):
        old = repair.bisect(old)
    require(
        old.dt == trial.dt and old.first == trial.first and old.ctrl.shape == trial.ctrl.shape, "unmatched lattice"
    )
    times = trial.first + trial.dt * np.arange(len(trial.ctrl))
    mix = np.ones(len(times))
    for kind, label, pts in bad:
        i = int(np.searchsorted(c.pts, pts))
        span = int(before["r"]["slow_steps"]) if kind == "drift" else int(kind in ("flow", "reversal"))
        left = max(0, i - int(kind == "reversal"))
        right = min(len(c.pts) - 1, i + span)
        d = np.maximum(c.time[left] - times, times - c.time[right])
        width = 2.0 * trial.dt + 0.5 * abs(c.rig[37])
        fade = np.clip((d - width) / 0.10, 0.0, 1.0)
        mix = np.minimum(mix, 0.5 - 0.5 * np.cos(np.pi * fade))
    cc = replace(trial, ctrl=old.ctrl + mix[:, None] * (trial.ctrl - old.ctrl))
    if model_samples(cc, f)["invalid"].any():
        return dict(decision="invalid_projection")
    z = replay.arrays(camera_path(initial, k))
    rows = residuals(f, a, cc, init=z["station"], guard_print=True, guard_ring=True)
    z.update(
        ctrl=cc.ctrl,
        first=cc.first,
        dt=cc.dt,
        err=rows["err"],
        duv=rows["duv"],
        station=rows["s"],
        normal=rows["normal"],
        taper=mix,
        source_camera=digest(camera_path(selected, k)),
    )
    save_arrays(camera_path(dest, k), **z)
    return dict(decision="candidate", affected=len(bad))


def guarded_choice(trial, prior, removed):
    """No trade of prior recovered addresses for a superficially cleaner count."""
    if trial["decision"] != "accept":
        return trial["decision"]
    if removed or trial["newly_above"] or trial["excess_gain"] < prior["excess_gain"]:
        return "tradeoff"
    if trial["verification"]["counts"]["check"] > prior["verification"]["counts"]["check"]:
        return "more_flagged_exposures"
    return "accept"


def guard_shot(w, k, item):
    import shutil
    import tempfile
    from . import ptz_autofit as auto
    from ..review.ptz_batch import raw_values

    cv2.setNumThreads(1)
    root = w["out"] / "automatic"
    prior = item["selected"]
    source = auto.variant(w, prior)
    initial = auto.variant(w, "initial")
    target = auto.variant(w, "guarded")
    require(
        digest(auto.camera_path(source, k)) == item["final"]["camera"]
        and digest(auto.camera_path(initial, k)) == item["initial"]["camera"],
        "guard changed camera",
    )
    a, seed, c = auto.replay.packet(initial, k)
    f = auto.field(w)
    f.core.motion_projection_threads = 1
    limit = (w.get("print_groups") or {}).get("alarm_px", 4.0)
    old = raw_values(root, k, "initial", item["initial"], limit)
    active = raw_values(root, k, prior, item["final"], limit)
    original = auto.compare_values(old, active)
    bad = original["new"]
    require(bad and len(bad) == item["trials"][prior]["newly_above"], "guard addresses")
    removed = []
    # Recreate the identical initial check in scratch space, never overwrite its signed evidence.
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = dict(w, solution=Path(folder))
        ptz_storage.link_or_copy(auto.camera_path(initial, k), auto.camera_path(tmp, k), replace=True)
        before = auto.inspect(tmp, k, f, a, seed, c)
        require(auto.signals(before) == old, "guard baseline not repeatable")
        from . import ptz_candidate
        ptz_candidate.restore(w, k, f, c, before, item)
        trial = damped_step(w, k, f, a, c, initial, source, target, before, bad)
        if trial["decision"] == "candidate":
            trial, after = auto.check_trial(initial, k, f, a, seed, c, before, target, trial)
            if after:
                revised = auto.compare_values(old, auto.signals(after))
                removed = sorted(set(original["recovered"]) - set(revised["recovered"]))
                trial["new"] = revised["new"]
    trial.update(source=prior, bad=bad, removed_gains=removed, policy_sha256=digest(Path(__file__)))
    trial["decision"] = guarded_choice(trial, item["trials"][prior], removed)
    item["trials"]["guarded"] = trial
    if trial["decision"] == "accept" and ptz_candidate.audit_secondary(w, k, f, before, trial, root, "guarded"):
        item["supplement"]["previous_selected"] = item["supplement"]["selected"]
        item.update(selected="guarded", final=trial["verification"])
        ptz_candidate.publish_guards(before, "guarded", item, root, k, limit)
        ptz_candidate.final_secondary(w, k, f, before, root, item)
    print(k, "guarded", trial["decision"], "initial crossings", len(bad), "lost gains", len(removed), flush=True)
    return item


def final_review(w, info, workers):
    """The final choice must replay both ledgers after the primary control taper."""
    from . import ptz_autofit as auto, ptz_candidate
    from ..review.ptz_audit import save_json

    from . import ptz_joint_repair
    info = primary_review(w, info, workers)
    root = w["out"] / "automatic"
    changes = {}
    for k, item in info["shots"].items():
        if "trim" in item["trials"]:
            require(item["trials"]["trim"]["policy_sha256"] == digest(Path(ptz_candidate.__file__)),
                    "changed secondary taper")
            continue
        bad = ptz_candidate.secondary_targets(root, k, item)
        if bad:
            require(info["binding"] == auto.signatures(w), "changed inputs before secondary review")
            changes[k] = ptz_candidate.trim_secondary(w, k, item, bad)
            print(k, "secondary taper", changes[k]["trials"]["trim"]["decision"], len(bad), flush=True)
    if not changes:
        return ptz_joint_repair.finish(w, info, workers)
    if not (root / "before_trim.json").exists():
        save_json(root / "before_trim.json", info)
    result = auto.summarize(w, dict(info["shots"], **changes), info["binding"])
    for k, item in changes.items():
        save_json(root / (k + ".json"), item)
    return ptz_joint_repair.finish(w, result, workers)


def primary_review(w, info, workers):
    """One bounded pass for small new primary threshold crossings after selection."""
    from concurrent.futures import ProcessPoolExecutor
    from . import ptz_autofit as auto
    from ..review.ptz_audit import save_json

    pending = []
    for k, item in info["shots"].items():
        if "guarded" in item["trials"]:
            require(
                item["trials"]["guarded"]["policy_sha256"] == digest(Path(__file__)),
                "guard policy changed, use a fresh output",
            )
        elif item["selected"] != "initial" and item["trials"][item["selected"]]["newly_above"]:
            pending.append(k)
    if not pending:
        return info
    require(info["binding"] == auto.signatures(w), "changed inputs before final review")
    root = w["out"] / "automatic"
    with ProcessPoolExecutor(min(workers, len(pending))) as pool:
        jobs = {k: pool.submit(guard_shot, w, k, info["shots"][k]) for k in pending}
        updates = {k: f.result() for k, f in jobs.items()}
    if not (root / "before_guard.json").exists():
        save_json(root / "before_guard.json", info)
    chosen = dict(info["shots"], **updates)
    result = auto.summarize(w, chosen, info["binding"])
    for k, item in updates.items():
        save_json(root / (k + ".json"), item)
    return result


def measure_and_fit(w, args, mount, depth, calibrate):
    """The identical zero-holdout path for primary and upstream comparison fits."""
    from concurrent.futures import ProcessPoolExecutor
    from .ptz_bundle import packets, fit
    from ..review.ptz_observations import observe, read_panels
    if args.stage in ("all", "read"):
        observe(w, args)

    def parallel(task):
        with ProcessPoolExecutor(args.workers) as pool:
            tasks = [pool.submit(task, w, k) for k in ([args.shot] if args.shot else w["shots"])
                     if not mount or w["shots"][k]["mount"] == mount]
            for future in tasks:
                future.result()

    if w["short_side"] and args.stage in ("all", "read", "side"):
        from ..review.ptz_short_side import capture
        parallel(capture)
    if args.stage in ("all", "panels"):
        parallel(read_panels)
    if args.stage in ("all", "packets"):
        parallel(packets)
    if args.stage in ("all", "fit"):
        fit(w, args)
    w["verified"] = True
    if args.stage in ("all", "verify", "refine"):
        parallel(packets)
    if args.stage in ("all", "refine"):
        fit(w, args)
    if args.stage in ("all", "confirm", "ink"):
        from ..review.ptz_resolution import ink_votes, confirm
        require(not args.shot, "measure print polarity across all shots")
        if args.stage != "confirm":
            parallel(ink_votes)
        if args.stage != "ink":
            parallel(confirm)
    w.update(closed=True, solution="solution")
    if w["print_groups"] and args.stage in ("all", "groups", "close"):
        from ..review.ptz_print_groups import capture
        w["reuse_groups"] = args.stage == "close"
        parallel(capture)
    if args.stage in ("all", "close"):
        from .ptz_bundle import close_packet
        w["calibrate_head"] = calibrate
        parallel(close_packet)
        # Identical raw measurements for the nominal and optical-depth trials.
        w.update(marking_depth_mm=depth)
        fit(w, args)


def run(args):
    from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1)
    if args.stage in ("reference","freeze"):
        from ..review import ptz_comparison
        require(not any((args.programme,args.shot,args.mount,args.from_navigation,args.use_registered,args.marking_depth_mm))
                and args.workers>0, "full frozen scope")
        return (ptz_comparison.reference(args.job,args.workers) if args.stage=="reference"
                else ptz_comparison.freeze(args))
    if args.stage == "benchmark":
        from ..review.ptz_acceptance import benchmark
        return benchmark(args.job, args.workers)
    if args.stage in ("batch", "batch-report"):
        from ..review.ptz_batch import batch
        return batch(args)
    programme = getattr(args, "programme", None)
    w = prepare(args.job, getattr(args, "output", None), programme)
    automatic = args.stage in ("auto", "loop")
    if automatic or args.stage == "cold":
        require(not args.shot and not args.mount and not args.use_registered and not args.marking_depth_mm
                and args.workers > 0, "automatic mode needs the complete independent programme")
        require(programme or args.output, "use a new output for an independent reconstruction")
        require(not (w["out"]/"review"/"summary.json").exists() and
                not (w["out"]/"registration.json").exists(), "protected existing result")
        if args.stage == "loop" or (automatic and (w["out"]/"automatic"/"binding.json").exists()):
            from .ptz_autofit import loop
            w.update(verified=True, closed=True, solution="solution", source_ice=True, calibrate_head=True,
                     marking_depth_mm=0.)
            final_review(w, loop(w, args.workers), args.workers)
            return 0
        require(not (w["out"]/"solution").exists(), "use loop on a cold joint solution or choose fresh output")
    cold = args.stage in ("cold", "auto")
    if getattr(args, "from_navigation", None):
        from .ptz_navigation import restore_matches
        require(cold and not (w["out"]/"solution").exists(), "navigation reuse needs fresh cold output")
        restore_matches(w, args.from_navigation)
    if cold:
        from argparse import Namespace
        require(not args.use_registered and not args.shot and not args.mount, "cold start requires all shots")
        args = Namespace(**dict(vars(args), stage="all", calibrate_head=True, source_ice=True))
    depth = getattr(args, "marking_depth_mm", 0.)
    calibrate = getattr(args, "calibrate_head", False)
    if depth or calibrate:
        require(args.stage in ("all", "close") and np.isfinite(depth) and depth >= 0.,
                "head calibration and positive marking depth are final solve options")
        require(not getattr(args, "use_registered", False),
                "the archived ground metric uses the original marking plane and trajectory")
    if getattr(args, "source_ice", False):
        from ..review.ptz_visual_check import policy
        require(args.stage in ("all", "close") and policy(w), "source ice needs a grazing policy at close")
        w["source_ice"] = True
    if getattr(args, "use_registered", False):
        from ..review.ptz_inputs import plan
        require(args.stage in ("close", "all"), "registered rows enter only at close")
        history = plan(w["job"], programme=w["scope"]["programme_id"])
        require([r["shot"] for r in history] == list(w["shots"]), "registered shot list")
        w["registered"] = {r["shot"]:r for r in history}
    require(args.workers > 0 and (not args.shot or args.shot in w["shots"]), "workers/shot")
    mount = getattr(args, "mount", None)
    if mount:
        require(not args.shot and args.stage in ("seed", "read", "side", "panels", "groups", "packets", "fit", "verify", "refine",
                "ink", "confirm", "close") and
                any(v["mount"] == mount for v in w["shots"].values()), "mount stage or selection")
        w["selected_mount"] = mount
    if args.stage == "all":
        require(not args.shot, "use all confirmed shots")
        if not Path(w["mask"]).is_file():
            import subprocess
            python = w["data"]/"runtime_tools"/"vision_cuda"/"Scripts"/"python.exe"
            subprocess.run([str(python), "-B", "-m", "rinkspace", "ptz-reconstruct",
                            str(args.job), "--stage", "masks", "--output", w["out"].name,
                            *(["--programme", programme] if programme else [])], check=True)
    if args.stage == "masks":
        masks(w)
        return 0
    if args.stage == "recover":
        from ..review.ptz_observations import recover
        keys = [args.shot] if args.shot else sorted(w["shots"], key=lambda k: -len(w["shots"][k]["pts"]))
        with ProcessPoolExecutor(min(len(keys), args.workers)) as pool:
            list(pool.map(recover, [w] * len(keys), keys))
        return 0
    if args.stage == "preview":
        from ..review.ptz_reconstruction import preview
        preview(w, args)
        return 0
    if args.stage in ("all", "bank", "track", "match", "seed"):
        from .ptz_navigation import navigate
        navigate(w, args)
        if args.stage in ("all", "seed"):
            check_navigation(w,args)
            if cold:
                from .ptz_recovery import recover_navigation, guard_mounts
                recover_navigation(w, args.workers)
                guard_mounts(w, args)
    measure_and_fit(w, args, mount, depth, calibrate)
    if cold:
        from .ptz_local_zoom import protect_mounts
        protect_mounts(w, args)
        if automatic:
            from .ptz_autofit import loop
            final_review(w, loop(w, args.workers), args.workers)
        return 0
    if args.stage in ("all", "stabilize", "replay", "video", "report", "visual", "compare", "register"):
        depths = set()
        for k in w["shots"]:
            with np.load(w["out"]/w["solution"]/(k+".npz")) as z:
                depths.add(float(z.get("marking_depth_mm", 0.)))
        require(len(depths) == 1, "inconsistent marking planes across the programme")
        w["marking_depth_mm"] = depths.pop()
        if args.stage == "register":
            require(not w["marking_depth_mm"], "registration needs a geometry binding for optical depth")
    if args.stage == "stabilize" or (args.stage == "all" and calibrate):
        w["motion_profile"] = getattr(args, "motion_profile", "standard")
        from .ptz_curve_repair import stabilize_shot
        keys = [args.shot] if args.shot else list(w["shots"])
        with ProcessPoolExecutor(min(len(keys), args.workers)) as pool:
            for future in [pool.submit(stabilize_shot, w, k) for k in keys]:
                future.result()
        if args.stage == "stabilize":
            return 0
    if args.stage in ("all", "replay"):
        from ..review.ptz_replay import replay
        replay(w, args)
    if args.stage in ("all", "video"):
        from ..review.ptz_reconstruction import video
        video(w, args)
    if args.stage in ("all", "report"):
        from ..review.ptz_replay import report
        report(w, args)
    if args.stage in ("all", "visual"):
        from ..review.ptz_visual_check import run as visual
        visual(w, args)
    if args.stage == "compare":
        from ..review.ptz_visual_check import compare
        compare(w, args)
    if args.stage == "register":
        register(w, args)
    return 0


def register(w, args):
    """Publish only the verified camera and thin bindings. Leave working data in AssetStore."""
    from ..path_policy import guard_project_write
    from ..review.ptz_geometry import field, rows
    from ..review.ptz_audit import save_json
    from ..review.ptz_inputs import cameras, plan
    from ..review.ptz_replay import packet, record
    require(not args.shot, "register the complete programme")
    review = w["out"]/"review"
    results = read(review/"summary.json")
    require(results["scope_sha256"] == w["scope_sha256"] and results["config_sha256"] == w["config_sha256"]
            and results["geometry_sha256"] == w["field"] and results["source_sha256"] == w["source_sha256"]
            and list(results["shots"]) == list(w["shots"]) and results["held_out"] == 0, "report binding")
    proof = read(checked(results["projection"]))
    require(proof["sha256"] == digest(review/"projection.mp4") and proof["frames"] == results["exposures"]
            and proof["time_base"] == w["tb"], "video proof")
    for ref in results["evidence"].values():
        checked(ref)
    if "print_groups" in results:
        require(results["print_groups"]["policy"] == w["print_groups"], "changed print group policy")
        for k, lineage in results["lineage"].items():
            require(digest(w["out"]/(k+"_groups.npz")) == lineage["files"]["groups"], "changed print groups")
    if "short_side" in results:
        require(w["short_side"] == results["short_side"]["policy"], "changed short-side policy")
        for k, lineage in results["lineage"].items():
            if "side" in lineage["files"]:
                require(digest(w["out"]/(k+"_side.npz")) == lineage["files"]["side"], "changed side readings")
    for k in w["shots"]:
        checked(results["observations_by_shot"][k])
        for name in ("flanks", "grazing", "columns"):
            files = results["lineage"][k]["files"]
            if name in files:
                require(digest(w["out"]/(k+"_"+name+".npz")) == files[name], "changed ice profiles")
        require(digest(w["out"]/w["solution"]/(k+".npz")) == proof["cameras"][k]
                and digest(review/(k+".npz")) == results["shots"][k]["replay_sha256"], "stale evidence")
    root = w["root"]
    tag = w["out"].name
    filename = guard_project_write(root/("camera_"+tag+".npz"))
    manifest = guard_project_write(root/("grid_"+tag+".json"))
    job = guard_project_write(root/("audit_"+tag+".json"))
    for path in (filename, manifest, job):
        guard_project_write(path.with_suffix(path.suffix+".partial"))
    source = checked(results["camera"])
    if filename.exists():
        require(digest(filename) == results["camera"]["sha256"], "different registered camera, use another output")
    else:
        tmp = filename.with_suffix(".npz.partial")
        tmp.write_bytes(source.read_bytes())
        require(digest(tmp) == results["camera"]["sha256"], "camera copy")
        tmp.replace(filename)
    registration = dict(schema="rinkspace.ptz-grid/1", event_id=w["scope"]["event_id"], programme_id=root.name,
        status="automatic_working", source=w["scope"]["source"], geometry_binding=w["geometry"],
        geometry_assets=w["assets"], scope_sha256=w["scope_sha256"], required_shot_ids=list(w["shots"]),
        camera=record(filename), recipe=record(Path(args.job)), summary=record(review/"summary.json"),
        observations_by_shot=results["observations_by_shot"], held_out=0,
        projections=record(review/"projection.mp4"), native_time_base=w["tb"],
        exposures=results["exposures"], intervals=results["intervals"], metrics=results["metrics"])
    if "short_side" in results:
        registration["short_side"] = results["short_side"]
    if "registered_observations" in results:
        for item in results["registered_observations"].values():
            for key in ("registration", "packet", "solution"):
                checked(item[key])
        registration["registered_observations"] = results["registered_observations"]
        registration["status"] = "automatic_with_registered_observations"
    if "print_groups" in results:
        registration["print_groups"] = results["print_groups"]
    audit = dict(schema="rinkspace.ptz-audit/1", event_id=w["scope"]["event_id"], metres_per_unit=w["metres"],
                 hud_xyxy=w["hud"], assets=w["assets"],
                 programmes=[dict(registration=manifest.name, mask=record(Path(w["mask"])))])
    for path, value in ((manifest, registration), (job, audit)):
        if path.exists():
            require(read(path) == value, "existing binding differs, choose a new output")
        else:
            save_json(path, value)
    # Use the downstream reader. All knots, clocks, material identities and
    # source rows must round-trip, including the inferred two-axis constraints.
    jobs = plan(job)
    require([work["shot"] for work in jobs] == list(w["shots"]), "incomplete audit plan")
    for work in jobs:
        k = work["shot"]
        a, _, solved = packet(w, k)
        camera = cameras(work)[0]
        require(all(np.array_equal(getattr(solved, name), getattr(camera, name))
                    for name in ("pts", "time", "first", "dt", "ctrl", "rig")), "camera round trip")
        b = rows(work["packet"], work, work["roles"], field(work), camera.pts)
        require(all(np.array_equal(a[key], b[key]) for key in
                    ("pts", "frame", "path", "station", "fixed", "uv", "radius", "keep")), "packet round trip")
        with np.load(work["packet"]) as z:
            require(all(np.array_equal(a[key], z[key]) for key in
                        ("family", "weight", "profile_index", "depth_bin", "trim_inferred", "side_sha256",
                         "groups_sha256", "grazing_sha256", "flanks_sha256", "ring_ambiguous")
                        if key in a), "measurement provenance round trip")
        print("verified registration", k, len(camera.pts), len(a["frame"]), flush=True)
    print("registered", manifest, flush=True)
