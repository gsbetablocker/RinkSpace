"""Audit, refine and render full-programme continuous PTZ trajectories and physical mounts."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gc
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d

from . import (
    ptz_ground_motion as gm,
    ptz_pixels as pixels,
    ptz_reconstruction as overlay,
    ptz_replay as replay,
    ptz_supplement as supp,
)
from .ptz_audit import save_json
from .ptz_geometry import house_centers, residuals
from .ptz_inputs import checked, digest, frames, read, require
from .ptz_report import csv_file
from .. import ptz_storage
from ..session import (
    ptz_motion_fit as mfit,
    ptz_motion_recovery as fit,
    ptz_trajectory_refine as trf,
)
from ..session.ptz_experiment import save_arrays


def resolve_reference(args, w: dict, info: dict, dest: Path) -> tuple[Path, Path, str, dict]:
    """Resolve either a frozen programme manifest JSON or a motion_recovery summary.json."""
    require(args.ground_reference is not None, "--ground-reference is required")
    ref_file = args.ground_reference.resolve()
    ref = read(ref_file)
    if "origin" in ref or ref.get("schema") == "rinkspace.frozen_ptz_programme.v1":
        frozen_cam = checked(ref["camera"])
        ref_root = Path(ref["origin"]["path"]).parent.parent
        summary = read(ref_root / "summary.json")
        ref_export = ref_root / "export/camera.npz"
        ref_sha = summary["camera"]
        require(
            ref["programme_id"] == info["programme"] == summary["programme"]
            and digest(ref_export) == digest(frozen_cam) == ref_sha
            and summary["field"] == w["field"] == ref["geometry_binding"]["value_sha256"]
            and summary["source"] == w["source_sha256"] == ref["source"]["sha256"]
            and summary["held_out"] == 0,
            "invalid baseline manifest",
        )
        checked(ref["geometry_binding"]["snapshot"])
    else:
        ref_root = ref_file.parent
        cam_entry = ref["camera"]
        if isinstance(cam_entry, str) and Path(cam_entry).suffix == ".npz":
            ref_export = Path(cam_entry)
            ref_sha = ref["sha256"]
            scene_sha = ref["scene"]
        else:
            ref_export = ref_root / "export/camera.npz"
            ref_sha = str(cam_entry)
            scene_sha = ref["field"]
        require(
            ref["programme"] == info["programme"]
            and ref["held_out"] == 0
            and scene_sha == w["field"]
            and ref["source"] == w["source_sha256"]
            and digest(ref_export) == ref_sha,
            "invalid baseline summary",
        )

    require(dest != ref_root and not args.shot, "unsafe destination or partial shot mode")
    pack = replay.arrays(ref_export)
    require(
        list(pack["shot_ids"]) == list(w["shots"])
        and np.array_equal(pack["native_time_base"], w["tb"])
        and str(pack["geometry_sha256"]) == w["field"],
        "reference camera bundle header mismatch",
    )

    ref_cams = {}
    for k in w["shots"]:
        if (ref_root / "solution" / f"{k}.npz").exists():
            sol_path = ref_root / "solution" / f"{k}.npz"
            ev_json = ref_root / "evidence" / k / "verified.json"
            if ev_json.exists():
                require(digest(sol_path) == read(ev_json)["summary"]["camera"], f"{k} verified digest mismatch")
        else:
            chk_json = ref_root / "checked" / f"{k}.json"
            require(chk_json.exists(), f"missing reference camera metadata for {k}")
            row = read(chk_json)["summary"]
            sol_path = Path(row["source"])
            require(digest(sol_path) == row["camera"], f"{k} checked digest mismatch")
        c_ref = fit.replace_camera(sol_path)
        z_ref = replay.arrays(sol_path)
        for attr, field_name in (
            ("rig", "rig"),
            ("ctrl", "controls"),
            ("time", "times"),
            ("first", "first"),
            ("dt", "dt"),
            ("pts", "pts"),
        ):
            require(
                np.array_equal(pack[f"{k}_{field_name}"], getattr(c_ref, attr)),
                f"{k} reference bundle mismatch on {field_name}",
            )
        require(np.all(np.diff(c_ref.pts) == w["step"]), f"{k} non-uniform PTS step")
        ref_cams[k] = (c_ref, z_ref, sol_path)
    return ref_root, ref_export, ref_sha, ref_cams


def _candidate_cache_roots(w: dict, ref_root: Path, dest: Path) -> list[Path]:
    mr_root = w["out"] / "motion_recovery"
    roots = []
    for p in (ref_root, ref_root.parent, *(sorted(mr_root.iterdir()) if mr_root.exists() else ())):
        if p.is_dir() and p != dest and p not in roots:
            roots.append(p)
    return roots


def _collect_unseeded_tracks(w: dict, k: str, pts: np.ndarray, out_path: Path) -> tuple[str, int, int]:
    cv2.setNumThreads(1)
    signature = dict(
        source=w["source_sha256"],
        camera=w["ref_sha"],
        mask=w["mask_hash"],
        procedure="zero-lk-blind-template-v1",
    )
    boxes, stamps = pixels.people(w, pts)
    require(np.array_equal(stamps, pts), f"unmatched person masks on {k}")
    recent, data, idx, tests = [], [], [], []
    for i, planes, gate in frames(w, pts):
        hide = w["hud"] + ([gate["xy_bounds"]] if gate else [])
        view = fit.background(planes[0], boxes[i], hide)
        if i:
            pair = fit.links(recent[-1], view, [0.0, 0.0])
            data.append(pair)
            idx.extend([i - 1] * len(pair))
        if i >= 2:
            tests.extend([i - 2, *p] for p in gm.verify.matching(recent.pop(0), view))
        recent.append(view)
    require(len(data) == len(pts) - 1, f"missing source exposure on {k}")
    pairs = np.concatenate(data) if data else np.empty((0, 7))
    save_arrays(
        out_path,
        **signature,
        pts=pts,
        idx=np.asarray(idx, int),
        pairs=pairs,
        double=np.asarray(tests, float).reshape(-1, 5),
    )
    return k, len(idx), len(tests)


def prepare_tracks_and_sites(args, w: dict, info: dict, dest: Path, ref_root: Path, ref_cams: dict) -> None:
    """Populate verified unseeded tracks and immutable ground-metric query sites."""
    (dest / "tracks").mkdir(parents=True, exist_ok=True)
    cache_roots = _candidate_cache_roots(w, ref_root, dest)

    all_pts = np.concatenate([ref_cams[k][0].pts for k in w["shots"]])
    all_shots = np.concatenate([np.full(len(ref_cams[k][0].pts), k, dtype="U16") for k in w["shots"]])
    sites_path = dest / "sites.npz"
    if not sites_path.exists():
        if args.ground_motion is not None:
            sites = gm.sampling_sites(w, args.ground_motion.resolve())
            save_arrays(sites_path, **sites)
        else:
            copied = False
            for rdir in cache_roots:
                cand = rdir / "sites.npz"
                if cand.exists():
                    with np.load(cand) as s:
                        if np.array_equal(s["pts"], all_pts) and np.array_equal(s["shot"], all_shots):
                            ptz_storage.link_or_copy(cand, sites_path, replace=True)
                            copied = True
                            break
            if not copied:
                save_arrays(
                    sites_path,
                    pts=all_pts,
                    xyz=np.zeros((len(all_pts), 3), dtype=float),
                    usable=np.ones(len(all_pts), dtype=bool),
                    shot=all_shots,
                    motion="none",
                    packet="none",
                    camera=w["ref_sha"],
                )

    missing_tracks = []
    for k in w["shots"]:
        c_ref = ref_cams[k][0]
        dst_tr = dest / "tracks" / f"{k}.npz"
        if dst_tr.exists():
            with np.load(dst_tr) as tr:
                require(
                    str(tr["source"]) == w["source_sha256"]
                    and str(tr["mask"]) == w["mask_hash"]
                    and str(tr["procedure"]) == "zero-lk-blind-template-v1"
                    and np.array_equal(tr["pts"], c_ref.pts),
                    f"stale cached tracks on {k}",
                )
            continue
        found = False
        for rdir in cache_roots:
            cand = rdir / "tracks" / f"{k}.npz"
            if cand.exists():
                with np.load(cand) as tr:
                    if (
                        str(tr["source"]) == w["source_sha256"]
                        and str(tr["mask"]) == w["mask_hash"]
                        and str(tr["procedure"]) == "zero-lk-blind-template-v1"
                        and np.array_equal(tr["pts"], c_ref.pts)
                    ):
                        ptz_storage.link_or_copy(cand, dst_tr, replace=True)
                        found = True
                        break
        if not found:
            missing_tracks.append(k)

    if missing_tracks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(_collect_unseeded_tracks, w, k, ref_cams[k][0].pts, dest / "tracks" / f"{k}.npz")
                for k in sorted(missing_tracks, key=lambda s: -len(ref_cams[s][0].pts))
            ]
            for fut in as_completed(futures):
                print(info["programme"], "tracks", *fut.result(), flush=True)


def _supplement_worker(w: dict, k: str, cam_ref, pkt_path: Path) -> dict:
    cv2.setNumThreads(1)
    f = fit.field(w)
    f.core.motion_projection_threads = 1
    return supp.supplement_shot_packet(w, k, f, cam_ref, pkt_path)


def prepare_supplemented_packets(args, w: dict, info: dict, dest: Path, ref_cams: dict) -> Path:
    """Build or reuse augmented packets with near-side board.top, goal lines, wide stripes and lane edges."""
    pkt_dir = dest / "packets"
    pkt_dir.mkdir(parents=True, exist_ok=True)
    cache_roots = _candidate_cache_roots(w, w["ref_root"], dest)
    missing = []
    for k in sorted(w["shots"], key=lambda s: -len(ref_cams[s][0].pts)):
        dst_pkt = pkt_dir / f"{k}_final_data.npz"
        if not dst_pkt.exists():
            orig_sha = digest(w["out"] / f"{k}_final_data.npz")
            for rdir in cache_roots:
                cand = rdir / "packets" / f"{k}_final_data.npz"
                if cand.exists():
                    with np.load(cand) as zc:
                        if (
                            "base_packet_sha256" in zc
                            and str(zc["base_packet_sha256"]) == orig_sha
                            and str(zc["source_sha256"]) == w["source_sha256"]
                            and str(zc["field_sha256"]) == w["field"]
                            and int(zc["supplement_version"]) == supp.SUPPLEMENT_VERSION
                        ):
                            ptz_storage.link_or_copy(cand, dst_pkt, replace=True)
                            print(info["programme"], "packet", k, f"added={int(zc['supplement_added'])}", "reused=True", flush=True)
                            break
        if not dst_pkt.exists():
            missing.append(k)
        else:
            with np.load(dst_pkt) as zd:
                if not (
                    "base_packet_sha256" in zd
                    and str(zd["base_packet_sha256"]) == digest(w["out"] / f"{k}_final_data.npz")
                    and str(zd["source_sha256"]) == w["source_sha256"]
                    and str(zd["field_sha256"]) == w["field"]
                    and int(zd["supplement_version"]) == supp.SUPPLEMENT_VERSION
                ):
                    missing.append(k)
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(_supplement_worker, w, k, ref_cams[k][0], pkt_dir / f"{k}_final_data.npz")
                for k in missing
            ]
            for fut in as_completed(futures):
                res = fut.result()
                print(info["programme"], "packet", res["shot"], f"added={res['added']}", f"reused={res['reused']}", flush=True)
    return pkt_dir


def _augment_reference_state(f, c_ref, z_ref: dict, a_pkt: dict, n_base: int, pkt_sha: str) -> dict:
    """Extend z_ref residual arrays onto supplemented observations while preserving original baseline rows."""
    n_total = len(a_pkt["frame"])
    if str(z_ref.get("data_sha256", "")) == pkt_sha and len(z_ref["station"]) == n_total:
        return dict(z_ref, data_sha256=pkt_sha)
    st_aug = np.empty(n_total, dtype=float)
    st_aug[:n_base] = z_ref["station"][:n_base]
    if n_total > n_base:
        sub_add = {
            key: a_pkt[key][n_base:]
            for key in a_pkt
            if isinstance(a_pkt[key], np.ndarray) and a_pkt[key].ndim > 0 and len(a_pkt[key]) == n_total
        }
        r_add = residuals(f, sub_add, c_ref, init=sub_add["station"], guard_print=True)
        st_aug[n_base:] = np.where(np.isfinite(r_add["s"]), r_add["s"], sub_add["station"])
    rep_aug = fit.station_replay(f, a_pkt, c_ref, st_aug)
    return dict(z_ref, data_sha256=pkt_sha, **rep_aug)


def projection_summary(before: np.ndarray, after: np.ndarray) -> dict:
    old, new = np.abs(before), np.abs(after)
    ok = old < 4.0
    return dict(
        good=int((new < 4.0).sum()),
        good_before=int(ok.sum()),
        new_crossings=int((ok & (new >= 4.0)).sum()),
        recovered=int(((~ok) & (new < 4.0)).sum()),
        good_sse_before=float(np.sum(before[ok] ** 2)),
        good_sse_after=float(np.sum(after[ok] ** 2)),
        sse_before=float(np.sum(before**2)),
        sse_after=float(np.sum(after**2)),
    )


def _pose_valid_everywhere(f, cam) -> tuple[bool, np.ndarray]:
    pose = pixels.model_samples(cam, f)
    if pose["invalid"].any():
        return False, pose["midpoint_px"]
    times = cam.time[:-1, None] + np.diff(cam.time)[:, None] * np.array([0.25, 0.50, 0.75])
    if cam.pose(f.core, times.ravel())["status"].any():
        return False, pose["midpoint_px"]
    return True, pose["midpoint_px"]


def _evaluate_window_candidate(
    w: dict,
    f,
    cam_cur,
    cam_cand,
    a: dict,
    z_cur: dict,
    tr: dict,
    centre: np.ndarray,
    inv: np.ndarray,
    flags: tuple[np.ndarray, np.ndarray],
    cur_static: dict,
    cur_motion: dict,
    win: np.ndarray,
    clean_mask: np.ndarray,
) -> tuple[str, dict | None, dict]:
    ok_pose, _ = _pose_valid_everywhere(f, cam_cand)
    if not ok_pose:
        return "invalid_pose", None, {}

    obs_in = win[a["frame"]]
    sub_in = {
        key: a[key][obs_in]
        for key in a
        if isinstance(a[key], np.ndarray) and a[key].ndim > 0 and len(a[key]) == len(a["frame"])
    }
    st_init_in = z_cur["station"][obs_in]
    if obs_in.any():
        r_slide = residuals(f, sub_in, cam_cand, init=st_init_in, guard_print=True)
        st_in = np.where(np.isfinite(r_slide["s"]), r_slide["s"], st_init_in)
        is_spot_in = house_centers(f)[sub_in["path"]]
        if is_spot_in.any():
            st_in[is_spot_in] = st_init_in[is_spot_in]
        rep_in = fit.station_replay(f, sub_in, cam_cand, st_in)
    else:
        rep_in = fit.station_replay(f, sub_in, cam_cand, st_init_in)

    # Verify strict boundary invariance right outside the window
    ring_out = maximum_filter1d(win, 7) & (~win)
    obs_ring = ring_out[a["frame"]]
    if obs_ring.any():
        rep_ring = fit.station_replay(
            f,
            {key: a[key][obs_ring] for key in a if isinstance(a[key], np.ndarray) and a[key].ndim > 0 and len(a[key]) == len(a["frame"])},
            cam_cand,
            z_cur["station"][obs_ring],
        )
        if not np.allclose(rep_ring["duv"], z_cur["duv"][obs_ring], atol=1.0e-7, rtol=0.0):
            return "boundary_leak", None, {}

    eval_mask = maximum_filter1d(win, 5)
    base_stub = dict(miss=flags[0], miss2=flags[1])
    sub_tr, sub_flags = gm.local_tracks(tr, base_stub, eval_mask)
    cand_motion, _ = gm.motion_metrics(f, cam_cand, sub_tr, centre, inv, sub_flags)

    idx_sub, uv_sub = fit.consensus(sub_tr)
    _, ang6_cur, _, _, _ = gm.intervals(f, cam_cur, idx_sub, uv_sub, 1, 6, sub_flags[0])
    _, ang6_cand, _, _, _ = gm.intervals(f, cam_cand, idx_sub, uv_sub, 1, 6, sub_flags[0])

    ang_pair = gm.paired(ang6_cur, ang6_cand, eval_mask)
    ranged_mask = eval_mask & (cur_motion["no_range"] == 0)
    flow_ranged = gm.paired(cur_motion["flow_px"], cand_motion["flow_px"], ranged_mask)
    two_pair = gm.paired(cur_motion["two_angular_px"], cand_motion["two_angular_px"], eval_mask)
    loc_pair = gm.paired(cur_motion["local_mm"], cand_motion["local_mm"], eval_mask)

    raw_in = {key: a[key][obs_in] for key in ("uv", "fixed", "keep", "frame", "path")}
    cand_static = gm.static_metrics(w, f, cam_cand, raw_in, rep_in, centre, inv)
    eq_pair = gm.paired(cur_static["equivalent_mm"], cand_static["equivalent_mm"], win)
    near_pair = gm.paired(cur_static["nearby_mm"], cand_static["nearby_mm"], win)

    diag = dict(
        angular=ang_pair,
        flow_ranged=flow_ranged,
        two_angular=two_pair,
        local_mm=loc_pair,
        equivalent_mm=eq_pair,
        nearby_mm=near_pair,
    )
    if not ang_pair["n"]:
        return "no_flow_support", None, diag
    if ang_pair["introduced_15"] or ang_pair["introduced_30"]:
        return "introduced_angular_alarm", None, diag
    if flow_ranged.get("introduced_15", 0) or flow_ranged.get("introduced_30", 0):
        return "introduced_ranged_alarm", None, diag

    two_b, two_a = cur_motion["two_angular_px"], cand_motion["two_angular_px"]
    same_two = eval_mask & np.isfinite(two_b) & np.isfinite(two_a)
    if same_two.any():
        cnt3_b = int((two_b[same_two] >= 3.0).sum())
        cnt3_a = int((two_a[same_two] >= 3.0).sum())
        if cnt3_a > cnt3_b:
            return "introduced_two_step_alarm", None, diag
        if cnt3_b == 0 and np.any((two_b[same_two] < 2.4) & (two_a[same_two] >= 3.0)):
            return "introduced_two_step_alarm", None, diag
        if cnt3_b > 0 and float(np.max(two_a[same_two])) > max(2.95, float(np.max(two_b[same_two])) + 0.05):
            return "introduced_two_step_alarm", None, diag

    clean_in = clean_mask[obs_in]
    med_b = med_a = p85_b = p85_a = hp85_b = hp85_a = vp85_b = vp85_a = gp_p85_b = gp_p85_a = 1.0
    material_improved = False
    if clean_in.any():
        err_b = np.abs(z_cur["err"][obs_in][clean_in])
        err_a = np.abs(rep_in["err"][clean_in])
        med_b, p85_b = map(float, np.percentile(err_b, [50, 85]))
        med_a, p85_a = map(float, np.percentile(err_a, [50, 85]))
        norm_cl = sub_in["normal"][clean_in]
        fix_cl = sub_in["fixed"][clean_in]
        h_mask = (np.abs(norm_cl[:, 0]) >= 0.45) | fix_cl
        v_mask = (np.abs(norm_cl[:, 1]) >= 0.45) | fix_cl
        if int(h_mask.sum()) >= 4:
            hp85_b = float(np.percentile(err_b[h_mask], 85))
            hp85_a = float(np.percentile(err_a[h_mask], 85))
        else:
            hp85_b, hp85_a = p85_b, p85_a
        if int(v_mask.sum()) >= 6:
            vp85_b = float(np.percentile(err_b[v_mask], 85))
            vp85_a = float(np.percentile(err_a[v_mask], 85))
        else:
            vp85_b, vp85_a = p85_b, p85_a
        n_win = int(win.sum())
        win_map = np.cumsum(win) - 1
        sub_win_b = dict(
            frame=win_map[sub_in["frame"]],
            path=sub_in["path"],
            normal=sub_in["normal"],
            fixed=sub_in["fixed"],
        )
        _, gp_arr_b, _, _ = trf._material_discrepancy_stats(
            n_win, sub_win_b, dict(err=z_cur["err"][obs_in]), f, clean_in
        )
        sub_win_a = dict(sub_win_b, normal=rep_in["normal"])
        _, gp_arr_a, _, _ = trf._material_discrepancy_stats(
            n_win, sub_win_a, rep_in, f, clean_in
        )
        has_gp = (gp_arr_b > 0.0) | (gp_arr_a > 0.0)
        gp_p85_b = float(np.percentile(gp_arr_b[has_gp], 85)) if has_gp.any() else p85_b
        gp_p85_a = float(np.percentile(gp_arr_a[has_gp], 85)) if has_gp.any() else p85_a
        diag.update(
            clean_med_before=med_b,
            clean_med_after=med_a,
            clean_p85_before=p85_b,
            clean_p85_after=p85_a,
            horiz_p85_before=hp85_b,
            horiz_p85_after=hp85_a,
            vert_p85_before=vp85_b,
            vert_p85_after=vp85_a,
            group_peak_p85_before=gp_p85_b,
            group_peak_p85_after=gp_p85_a,
        )
        material_improved = (
            (p85_b >= 3.1 and p85_a <= 0.86 * p85_b and p85_b - p85_a >= 0.70)
            or (med_b >= 1.75 and med_a <= 0.86 * med_b and med_b - med_a >= 0.32)
            or (int(h_mask.sum()) >= 4 and hp85_b >= 3.1 and hp85_a <= 0.84 * hp85_b and hp85_b - hp85_a >= 0.75)
            or (int(v_mask.sum()) >= 6 and vp85_b >= 3.3 and vp85_a <= 0.84 * vp85_b and vp85_b - vp85_a >= 0.80)
            or (gp_p85_b >= 4.0 and gp_p85_a <= 0.84 * gp_p85_b and gp_p85_b - gp_p85_a >= 0.85)
            or (
                eq_pair.get("n", 0) >= 12
                and eq_pair["before"] >= 14.0
                and eq_pair["after"] <= 0.86 * eq_pair["before"]
                and eq_pair["before"] - eq_pair["after"] >= 2.2
            )
        )

    ang_tol = 0.055 if material_improved else 0.012
    ang_ceil = max(ang_pair["before"] + ang_tol, 0.62 if material_improved else 0.0)
    max_ang_lim = max(1.38, 0.78 * ang_pair["max_before"]) if ang_pair["max_before"] >= 1.50 else max(1.38, ang_pair["max_before"] + 0.03)
    if ang_pair["after"] > ang_ceil or ang_pair["max_after"] > max_ang_lim:
        return "angular_regression", None, diag
    two_tol = 0.095 if material_improved else 0.04
    if two_pair["n"] and two_pair["after"] > max(two_pair["before"] + two_tol, 1.05 if material_improved else 0.0) and ang_pair["max_before"] < 3.0:
        return "two_step_regression", None, diag

    kinematic_improved = (
        (ang_pair["max_before"] >= 1.42 and ang_pair["max_after"] <= ang_pair["max_before"] - 0.18)
        or (ang_pair["after"] <= 0.92 * ang_pair["before"] and ang_pair["before"] - ang_pair["after"] >= 0.04)
        or (two_pair["n"] and two_pair["after"] <= 0.90 * two_pair["before"] and two_pair["before"] - two_pair["after"] >= 0.08)
        or (loc_pair["n"] and loc_pair["after"] <= 0.88 * loc_pair["before"] and loc_pair["before"] - loc_pair["after"] >= 1.8)
    )
    if not (kinematic_improved or material_improved):
        return "insufficient_gain", None, diag

    loc_px_cur = np.hypot(cur_motion["local_x"], cur_motion["local_y"])
    max_loc_px = float(np.nanmax(loc_px_cur[eval_mask])) if np.isfinite(loc_px_cur[eval_mask]).any() else 0.0
    severe = (
        ang_pair["max_before"] >= 1.50
        or (two_pair["n"] and two_pair["max_before"] >= 2.45)
        or (loc_pair["n"] and loc_pair["max_before"] >= 32.0 and max_loc_px >= 1.45)
    )

    if eq_pair.get("n") and eq_pair["after"] > max(eq_pair["before"] * 1.16, eq_pair["before"] + 3.5):
        return "static_ice_regression", None, diag
    if near_pair.get("n") and near_pair["after"] > max(near_pair["before"] * 1.16, near_pair["before"] + 4.0):
        return "nearby_ice_regression", None, diag
    if not severe and not material_improved:
        if eq_pair.get("n") and eq_pair["after"] > max(eq_pair["before"] * 1.08, eq_pair["before"] + 3.0):
            return "static_ice_guard", None, diag
        if near_pair.get("n") and near_pair["after"] > max(near_pair["before"] * 1.06, near_pair["before"] + 3.0):
            return "nearby_ice_guard", None, diag

    if clean_in.any():
        if severe:
            if med_a > max(2.15, med_b + 0.45) or p85_a > max(6.80, p85_b + 2.50):
                return "material_drift", None, diag
        elif material_improved:
            if med_a > max(2.05, med_b + 0.25) or p85_a > max(5.60, p85_b + 0.40):
                return "material_axis_conflict", None, diag
        else:
            if med_a > med_b + 0.12 or p85_a > p85_b + 0.25:
                return "mild_material_guard", None, diag

    def _rat(rec):
        return rec["after"] / max(rec["before"], 1.0e-6) if rec.get("n") else 1.0

    alarm_pen = 0.25 * (ang_pair["after_15"] / max(1, ang_pair["before_15"])) if ang_pair.get("before_15", 0) else 0.0
    diag["score"] = (
        0.26 * _rat(ang_pair)
        + 0.14 * _rat(two_pair)
        + 0.12 * _rat(loc_pair)
        + 0.14 * _rat(eq_pair)
        + 0.12 * (p85_a / max(1.0, p85_b))
        + 0.10 * (hp85_a / max(1.0, hp85_b))
        + 0.12 * (gp_p85_a / max(1.0, gp_p85_b))
        + alarm_pen
    )
    return "accepted", rep_in, diag


def refine_shot_worker(w: dict, k: str, item: dict, ref_tuple: tuple, mount_init: tuple | None) -> dict:
    """Compute reference baseline, refine trajectory windows on shot k, and verify full-shot packet."""
    cv2.setNumThreads(1)
    dest = w["destination"]
    f = fit.field(w)
    f.core.motion_projection_threads = 1

    c_ref, z_ref_raw, sol_path = ref_tuple
    orig_raw_path = w["out"] / f"{k}_final_data.npz"
    pkt_path = w.get("packet_dir", w["out"]) / f"{k}_final_data.npz"
    pkt_sha = digest(pkt_path)
    a = replay.arrays(pkt_path)
    n_base = int(len(replay.arrays(orig_raw_path)["frame"]))
    tr = replay.arrays(dest / "tracks" / f"{k}.npz")
    orig_raw_sha = digest(orig_raw_path)
    valid_ref_shas = {orig_raw_sha, pkt_sha}
    ref_pkt_path = w["ref_root"] / "packets" / f"{k}_final_data.npz"
    if ref_pkt_path.is_file():
        with np.load(ref_pkt_path) as z_rp:
            if "base_packet_sha256" in z_rp and str(z_rp["base_packet_sha256"]) == orig_raw_sha:
                valid_ref_shas.add(digest(ref_pkt_path))
    require(
        orig_raw_sha == item["data"]
        and str(z_ref_raw["data_sha256"]) in valid_ref_shas
        and len(z_ref_raw["station"]) >= n_base
        and (pkt_path == orig_raw_path or str(a.get("base_packet_sha256", "")) == orig_raw_sha)
        and np.all(a["keep"])
        and str(a["source_sha256"]) == w["source_sha256"] == str(tr["source"])
        and str(a["field_sha256"]) == w["field"]
        and str(tr["mask"]) == w["mask_hash"]
        and np.array_equal(a["pts"], c_ref.pts[a["frame"]])
        and np.array_equal(tr["pts"], c_ref.pts),
        f"provenance check failed on {k}",
    )
    z_ref = _augment_reference_state(f, c_ref, z_ref_raw, a, n_base, pkt_sha)

    # 1. Exact baseline metrics on the input ground-reference camera over the full supplemented packet
    orig_middle = gm.projection_checks(w, f, c_ref, a, z_ref)
    sites = replay.arrays(dest / "sites.npz")
    centre, inv = gm.closest(dict(w, key=k), f, c_ref, sites)
    orig_static = gm.static_metrics(w, f, c_ref, a, z_ref, centre, inv)
    orig_motion, flags = gm.motion_metrics(f, c_ref, tr, centre, inv)
    old_idx, old_pairs, _ = fit.nav.shot_flow(w, k, c_ref)
    med_leg, cnt_leg = fit.flow_summary(f, c_ref, old_idx, old_pairs)
    orig_legacy = np.r_[np.where(cnt_leg >= 8, med_leg, np.nan), np.nan]
    good_orig = np.abs(z_ref["err"]) < 4.0
    base_record = dict(
        pts=c_ref.pts,
        uv=centre,
        inv=inv,
        legacy_px=orig_legacy,
        middle=orig_middle,
        count=np.bincount(a["frame"], minlength=len(c_ref.pts)),
        good=np.bincount(a["frame"][good_orig], minlength=len(c_ref.pts)),
        dx_mm=np.linalg.norm(inv[:, :, 0], axis=1),
        dy_mm=np.linalg.norm(inv[:, :, 1], axis=1),
        **orig_static,
        **orig_motion,
        miss=flags[0],
        miss2=flags[1],
        sites=digest(dest / "sites.npz"),
        tracks=digest(dest / "tracks" / f"{k}.npz"),
        source=w["ref_sha"],
    )
    save_arrays(dest / "baseline" / f"{k}.npz", **base_record)

    n = len(c_ref.pts)
    is_spot = house_centers(f)
    disputed = np.zeros(len(a["frame"]), dtype=bool)
    for kk in ("ring_ambiguous", "patch_ambiguous"):
        if kk in a:
            disputed |= a[kk]
    clean_mask = a["keep"] & (~is_spot[a["path"]]) & (~disputed)

    idx, pairs = fit.consensus(tr)
    shocks = trf.detect_cadence_shocks(n, idx, pairs)

    mount_recalibrated = mount_init is not None
    if mount_recalibrated:
        c_cur, z_cur = mount_init
        cur_static = gm.static_metrics(w, f, c_cur, a, z_cur, centre, inv)
        cur_motion, _ = gm.motion_metrics(f, c_cur, tr, centre, inv, flags)
    else:
        c_cur, z_cur = c_ref, z_ref
        cur_static = orig_static
        cur_motion = orig_motion

    events = []
    active = np.ones(n, dtype=bool) if mount_recalibrated else np.zeros(n, dtype=bool)
    window_modified = False

    if k in w["allowed"]:
        windows = trf.candidate_windows(n, cur_motion, c_cur, a, z_cur, f, idx, pairs, shocks)
        if windows:
            b_base, mag, _ = mfit.chart(c_cur, fine=True)
            accum_delta = np.zeros_like(b_base.ctrl)
            merged_stations = z_cur["station"].copy()
            win_union = np.zeros(n, dtype=bool)
            fl_raw, cnt_raw = fit.flow_summary(f, c_cur, idx, pairs)
            for w_idx, win in enumerate(windows):
                lo, hi = int(np.flatnonzero(win)[0]), int(np.flatnonzero(win)[-1])
                ev = dict(index=w_idx, first=int(c_cur.pts[lo]), last=int(c_cur.pts[hi]), frames=int(win.sum()), trials=[])
                iv_win = win[:-1] | win[1:]
                ang_win = cur_motion["angular_px"][:-1][iv_win]
                fl6_win = np.where(cnt_raw[iv_win] >= 6, fl_raw[iv_win], np.nan)
                max_a = max(
                    float(np.nanmax(ang_win)) if np.isfinite(ang_win).any() else 0.0,
                    float(np.nanmax(fl6_win)) if np.isfinite(fl6_win).any() else 0.0,
                )
                two_win = cur_motion["two_angular_px"][win]
                max_t = float(np.nanmax(two_win)) if np.isfinite(two_win).any() else 0.0
                lpx_win = np.hypot(cur_motion["local_x"][win], cur_motion["local_y"][win])
                lmm_win = cur_motion["local_mm"][win]
                max_lpx = float(np.nanmax(lpx_win)) if np.isfinite(lpx_win).any() else 0.0
                max_lmm = float(np.nanmax(lmm_win)) if np.isfinite(lmm_win).any() else 0.0
                win_severe = max_a >= 1.50 or max_t >= 2.45 or (max_lmm >= 32.0 and max_lpx >= 1.45)
                profiles = (
                    ((28.0, 0.16), (26.0, 0.45), (24.0, 1.05), (20.0, 2.05))
                    if win_severe
                    else ((26.0, 0.45), (24.0, 1.05), (20.0, 2.15), (17.0, 3.10))
                )
                best = None
                for fg, mg in profiles:
                    ctrl_try = trf.solve_window_gn(
                        w, k, f, b_base, mag, a, z_cur, tr, win, shocks,
                        full_shot=False, flow_gain=fg, mat_gain=mg, iterations=8,
                    )
                    cam_try = replace(b_base, ctrl=ctrl_try)
                    verdict, rep_in, diag = _evaluate_window_candidate(
                        w, f, b_base, cam_try, a, z_cur, tr, centre, inv, flags, cur_static, cur_motion, win, clean_mask
                    )
                    ev["trials"].append(dict(flow_gain=fg, mat_gain=mg, verdict=verdict, **diag))
                    if verdict == "accepted" and (best is None or diag["score"] < best[0]):
                        best = (diag["score"], ctrl_try - b_base.ctrl, fg, mg, diag, rep_in["station"])
                if best is not None:
                    require(not np.any(win_union & win), f"overlapping windows on {k}")
                    win_union |= win
                    accum_delta += best[1]
                    merged_stations[win[a["frame"]]] = best[5]
                    ev["disposition"] = "accepted"
                    ev["selected"] = dict(flow_gain=best[2], mat_gain=best[3], score=best[0])
                else:
                    ev["disposition"] = "retained"
                events.append(ev)

            if win_union.any():
                c_next = replace(b_base, ctrl=b_base.ctrl + accum_delta)
                rep_all = fit.station_replay(f, a, c_next, merged_stations)
                if not mount_recalibrated:
                    off = ~win_union[a["frame"]]
                    require(
                        np.allclose(rep_all["duv"][off], z_cur["duv"][off], atol=1.0e-7, rtol=0.0),
                        f"outside-window leak after combining {k}",
                    )
                c_cur = c_next
                z_cur = dict(
                    z_cur,
                    data_sha256=pkt_sha,
                    ctrl=c_cur.ctrl,
                    first=c_cur.first,
                    dt=c_cur.dt,
                    **rep_all,
                )
                active |= win_union
                window_modified = True

    modified = mount_recalibrated or window_modified
    sol_out = dest / "solution" / f"{k}.npz"
    if modified:
        z_save = dict(
            z_cur,
            data_sha256=pkt_sha,
            rig=c_cur.rig,
            ctrl=c_cur.ctrl,
            first=c_cur.first,
            dt=c_cur.dt,
            parent_sha256=digest(sol_path),
            refit_pts=c_ref.pts[active],
        )
        save_arrays(sol_out, **z_save)
        save_arrays(dest / "checked" / f"{k}.npz", **z_save)
        c_final = fit.replace_camera(sol_out)
        z_final = replay.arrays(sol_out)
        touched = int(active.sum())
    elif len(a["frame"]) != len(z_ref_raw["err"]) or str(z_ref_raw["data_sha256"]) != pkt_sha:
        # Preserve exact c_ref camera spline while binding the supplemented packet for replay and overlay rendering
        z_save = dict(
            z_ref,
            data_sha256=pkt_sha,
            parent_sha256=digest(sol_path),
            refit_pts=np.empty(0, dtype=c_ref.pts.dtype),
        )
        save_arrays(sol_out, **z_save)
        save_arrays(dest / "checked" / f"{k}.npz", **z_save)
        c_final = c_ref
        z_final = replay.arrays(sol_out)
        touched = 0
    else:
        mode = ptz_storage.link_or_copy(sol_path, sol_out, replace=True, verify=True)
        if mode != "hardlink":
            require(digest(sol_out) == digest(sol_path), f"unchanged copy digest mismatch on {k}")
        c_final, z_final = c_ref, z_ref
        touched = 0

    final_middle = gm.projection_checks(w, f, c_final, a, z_final)
    final_static = gm.static_metrics(w, f, c_final, a, z_final, centre, inv)
    final_motion, _ = gm.motion_metrics(f, c_final, tr, centre, inv, flags)
    med_leg_f, cnt_leg_f = fit.flow_summary(f, c_final, old_idx, old_pairs)
    final_legacy = np.r_[np.where(cnt_leg_f >= 8, med_leg_f, np.nan), np.nan]
    final_all = dict(final_static, **final_motion, legacy_px=final_legacy, middle=final_middle)

    if not modified:
        for key, arr in final_all.items():
            require(np.array_equal(arr, base_record[key], equal_nan=True), f"unchanged metric drift on {k}:{key}")

    cost = projection_summary(z_ref["err"], z_final["err"])
    changed_rows = np.bincount(a["frame"][np.abs(z_ref["err"] - z_final["err"]) > 1.0e-7], minlength=n)
    restored_rows = np.bincount(
        a["frame"][(np.abs(z_ref["err"]) >= 4.0) & (np.abs(z_final["err"]) < 4.0)], minlength=n
    )
    save_arrays(
        dest / "checked" / f"{k}.metrics.npz",
        **final_all,
        pts=c_ref.pts,
        active=active,
        changed=changed_rows,
        recovered=restored_rows,
    )
    summary = dict(
        shot=k,
        mount=w["shots"][k]["mount"],
        mount_recalibrated=int(mount_recalibrated),
        source=str(sol_out),
        camera=digest(sol_out),
        frames=n,
        intervals=n - 1,
        observations=len(a["frame"]),
        supplement_added=len(a["frame"]) - n_base,
        active=int(active.sum()),
        touched=touched,
        windows_tested=len(events),
        windows_accepted=sum(e.get("disposition") == "accepted" for e in events),
        support_changes=int((changed_rows > 0).sum()),
        shocks=int(shocks.sum()),
        **cost,
    )
    save_json(dest / "checked" / f"{k}.json", dict(summary=summary, events=events))
    return summary


def assemble_and_report(w: dict, dest: Path, ref_export: Path, recalibrated: dict) -> None:
    """Export updated camera.npz and write full paired diagnostic CSVs and summary.json."""
    pack = replay.arrays(ref_export)
    records, changed = [], []
    mount_rigs: dict[str, np.ndarray] = {}
    for k in w["shots"]:
        row = read(dest / "checked" / f"{k}.json")["summary"]
        sol_file = Path(row["source"])
        require(digest(sol_file) == row["camera"], f"solution digest mismatch on {k}")
        records.append(row)
        with np.load(sol_file) as data:
            require(np.array_equal(data["pts"], pack[f"{k}_pts"]), f"PTS changed on {k}")
            mount = w["shots"][k]["mount"]
            require(
                np.array_equal(mount_rigs.setdefault(mount, data["rig"]), data["rig"]),
                f"split physical rig within mount {mount} on {k}",
            )
            if row["active"]:
                require(k in w["allowed"], f"unauthorised modification on {k}")
                changed.append(k)
                for src, name in (("rig", "rig"), ("ctrl", "controls"), ("dt", "dt"), ("first", "first")):
                    pack[f"{k}_{name}"] = data[src]

    (dest / "export").mkdir(exist_ok=True)
    export_file = dest / "export/camera.npz"
    save_arrays(export_file, **pack)
    with np.load(export_file) as actual:
        require(
            all(
                np.array_equal(actual[key], val, equal_nan=True)
                if actual[key].dtype.kind == "f"
                else np.array_equal(actual[key], val)
                for key, val in pack.items()
            ),
            "camera.npz readback verification failed",
        )
    csv_file(dest / "shots.csv", records)

    before, after, rows, metrics = {}, {}, [], []
    sites = replay.arrays(dest / "sites.npz")
    names = list(w["shots"])
    extra = (
        "local_x", "local_y", "static_dx", "static_dy", "east_mm", "north_mm",
        "local_scatter", "scatter", "rank", "leverage", "middle", "ice_sq",
    )
    for k in names:
        orig = before[k] = replay.arrays(dest / "baseline" / f"{k}.npz")
        new = after[k] = replay.arrays(dest / "checked" / f"{k}.metrics.npz")
        active = new["active"]
        metrics.extend(gm.metrics_table(k, np.ones(len(active), dtype=bool), orig, new))
        for j, event in enumerate(read(dest / "checked" / f"{k}.json")["events"]):
            lo, hi = event["first"], event["last"]
            window = maximum_filter1d((orig["pts"] >= lo) & (orig["pts"] <= hi), 5)
            metrics.extend(gm.metrics_table(f"{k}.{j}", window, orig, new))
        for j, stamp in enumerate(orig["pts"]):
            line = dict(
                shot=k,
                pts=int(stamp),
                time_s=round(stamp * w["tb"][0] / w["tb"][1], 8),
                active=int(active[j]),
                changed=int(new["changed"][j]),
                recovered=int(new["recovered"][j]),
            )
            for key in ("count", "good", "ice_n", "nearby_n", "dx_mm", "dy_mm", "flow_n", "two_n", "within400", "no_range"):
                line[key] = orig[key][j]
            for key in gm.METRICS + extra:
                line[f"{key}_before"], line[f"{key}_after"] = orig[key][j], new[key][j]
            rows.append({key: val if isinstance(val, str) or np.isfinite(val) else "" for key, val in line.items()})

    require(np.array_equal(sites["pts"], [r["pts"] for r in rows]), "incomplete programme PTS coverage")
    joined = [{key: np.concatenate([data[k][key] for k in names]) for key in gm.METRICS} for data in (before, after)]
    metrics.extend(gm.metrics_table("all", np.ones(len(rows), dtype=bool), *joined))
    act_mask = np.array([bool(r["active"]) for r in rows], dtype=bool)
    if act_mask.any():
        metrics.extend(gm.metrics_table("windows", act_mask, *joined))

    cuts = list(gm.cut_checks(names, before, after, max(3, round(0.2 * w["tb"][1] / w["tb"][0] / w["step"]))))
    csv_file(dest / "cuts.csv", cuts)
    csv_file(dest / "metrics.csv", metrics)
    csv_file(dest / "exposures.csv", rows)

    mounts_report = {
        m_id: {kk: vv for kk, vv in m_val.items() if kk not in ("rig", "cameras")}
        for m_id, m_val in recalibrated.items()
    }
    save_json(dest / "mounts.json", mounts_report)

    totals = {
        name: sum(row[name] for row in records)
        for name in (
            "observations", "supplement_added", "good", "new_crossings", "recovered",
            "active", "touched", "support_changes", "frames", "intervals",
        )
    }
    summary = dict(
        programme=w["scope"]["programme_id"],
        camera=str(export_file),
        sha256=digest(export_file),
        frozen=w["ref_sha"],
        scene=w["field"],
        source=w["source_sha256"],
        shots=len(records),
        recalibrated_mounts=sorted(recalibrated),
        motion=str(sites["motion"]),
        packet=str(sites["packet"]),
        totals=totals,
        ice_measurements=sum(int(r["ice_n"]) for r in rows),
        allowed=sorted(w["allowed"]),
        changed=changed,
        time_base=w["tb"],
        supported_cuts=sum("after_mm" in r for r in cuts),
        held_out=0,
        solver=digest(Path(trf.__file__)),
        validation=digest(Path(__file__)),
    )
    save_json(dest / "summary.json", summary)
    print(summary["programme"], "changed=", changed, "mounts=", sorted(recalibrated), totals, flush=True)


def _find_verified_overlay_chunk(w: dict, k: str, dest: Path, ref_root: Path, signature: dict) -> Path | None:
    """Reuse an existing encoded shot chunk ONLY when camera, packet, renderer, source and MP4 digests match."""
    candidates = [
        (dest / "review" / f"{k}_overlay.mp4", dest / "checked" / f"{k}_movie.json"),
        (ref_root / "review" / f"{k}_overlay.mp4", ref_root / "review" / f"{k}_movie.json"),
        (ref_root / "review" / f"{k}_overlay.mp4", ref_root / "evidence" / k / "movie.json"),
        (
            w["out"] / "motion_recovery/native02/review" / f"{k}_overlay.mp4",
            w["out"] / "motion_recovery/native02/evidence" / k / "movie.json",
        ),
    ]
    for rdir in _candidate_cache_roots(w, ref_root, dest):
        candidates.append((rdir / "review" / f"{k}_overlay.mp4", rdir / "checked" / f"{k}_movie.json"))
    for mp4_path, proof_path in candidates:
        if mp4_path.exists() and proof_path.exists():
            proof = read(proof_path)
            if all(proof.get(key) == val for key, val in signature.items()) and proof.get("sha256") == digest(mp4_path):
                return mp4_path
    return None


def _render_shot_video_worker(job: dict, k: str, dest: Path, ref_root: Path) -> Path:
    cv2.setNumThreads(1)
    cam_path = dest / "solution" / f"{k}.npz"
    cam_sha = digest(cam_path)
    pkt_path = job.get("packet_dir", job["out"]) / f"{k}_final_data.npz"
    chk_meta = read(dest / "checked" / f"{k}.json")["summary"]
    require(chk_meta["camera"] == cam_sha, f"unverified camera solution for {k}")
    signature = dict(
        camera=cam_sha,
        packet=digest(pkt_path),
        renderer=digest(Path(overlay.__file__)),
        source=job["source_sha256"],
    )
    reused = _find_verified_overlay_chunk(job, k, dest, ref_root, signature)
    if reused is not None:
        print("reused verified chunk", k, reused, flush=True)
        return reused

    a, seed, c = replay.packet(job, k)
    f = fit.field(job)
    f.core.motion_projection_threads = 1
    result, _, _ = replay.check(job, k, probe=(a, seed, c, f))

    tr = replay.arrays(dest / "tracks" / f"{k}.npz")
    require(np.array_equal(c.pts, tr["pts"]), f"video track clock mismatch on {k}")
    idx, pairs = fit.consensus(tr)
    _, ang_med, cnt_med, _, _ = gm.intervals(f, c, idx, pairs, 1, 12)
    ang_iv = ang_med[:-1]
    cnt_iv = cnt_med[:-1]
    use = cnt_iv >= 12
    result["flow_median"][use] = ang_iv[use]
    result["flow_n"][use] = cnt_iv[use]

    keys = ("camera_sha256", "pts", "count", "layers", "p95", "ratio", "fx", "mid", "flow_n", "flow_median")
    save_arrays(dest / "review" / f"{k}.npz", **{key: result[key] for key in keys}, fresh=use)
    mp4_out = overlay.encode_shot(job, k)
    save_json(dest / "checked" / f"{k}_movie.json", dict(signature, sha256=digest(mp4_out)))
    return mp4_out


def run_video(args, w: dict, dest: Path, ref_root: Path) -> int:
    meta = read(dest / "summary.json")
    export_path = dest / "export/camera.npz"
    require(
        meta["sha256"] == digest(export_path)
        and meta["source"] == w["source_sha256"]
        and meta["scene"] == w["field"],
        "unverified trajectory-refine summary before video export",
    )
    pkt_dir = dest / "packets"
    job = dict(
        w,
        packet_dir=pkt_dir if pkt_dir.is_dir() else w["out"],
        solution=dest / "solution",
        review_dir=dest / "review",
        omit_centre=True,
    )
    job["review_dir"].mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as pool:
        tasks = {
            k: pool.submit(_render_shot_video_worker, job, k, dest, ref_root)
            for k in sorted(w["shots"], key=lambda s: -len(w["shots"][s]["pts"]))
        }
        files = [tasks[k].result() for k in w["shots"]]
    overlay.join_video(job, files)
    return 0


def run(args) -> int:
    w, info, dest = fit.prepare(args)
    ref_root, ref_export, ref_sha, ref_cams = resolve_reference(args, w, info, dest)
    w.update(
        destination=dest,
        ref_root=ref_root,
        ref_sha=ref_sha,
        mask_hash=digest(w["mask"]),
        allowed=set(args.ground_refit) if args.ground_refit else set(info["shots"]),
    )
    require(w["allowed"] <= set(info["shots"]), "unknown --ground-refit shot")

    if args.stage == "trajectory-video":
        return run_video(args, w, dest, ref_root)

    require(not (dest / "summary.json").exists(), f"destination trial {dest} already contains summary.json")
    for sub in ("baseline", "checked", "solution", "tracks", "packets"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    prepare_tracks_and_sites(args, w, info, dest, ref_root, ref_cams)
    pkt_dir = prepare_supplemented_packets(args, w, info, dest, ref_cams)
    w["packet_dir"] = pkt_dir

    pending = []
    for k in sorted(w["shots"], key=lambda s: -len(w["shots"][s]["pts"])):
        sol_p = dest / "solution" / f"{k}.npz"
        chk_j = dest / "checked" / f"{k}.json"
        if (
            sol_p.exists()
            and chk_j.exists()
            and (dest / "baseline" / f"{k}.npz").exists()
            and (dest / "checked" / f"{k}.npz").exists()
            and (dest / "checked" / f"{k}.metrics.npz").exists()
            and read(chk_j)["summary"].get("camera") == digest(sol_p)
        ):
            print(info["programme"], k, "reused verified shot solution", flush=True)
        else:
            pending.append(k)

    f = fit.field(w)
    recalibrated = trf.calibrate_mount_sweeps(
        w, f, w["allowed"], {k: (ref_cams[k][0], ref_cams[k][1]) for k in w["shots"]}
    )
    mount_inits = {}
    for m_val in recalibrated.values():
        for k, cam_pair in m_val.pop("cameras", {}).items():
            if k in pending:
                mount_inits[k] = cam_pair
    del f
    gc.collect()

    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(refine_shot_worker, w, k, info["shots"][k], ref_cams[k], mount_inits.get(k))
                for k in pending
            ]
            for fut in as_completed(futures):
                res = fut.result()
                print(
                    info["programme"],
                    res["shot"],
                    f"active={res['active']}/{res['frames']}",
                    f"wins={res['windows_accepted']}/{res['windows_tested']}",
                    f"supp={res['supplement_added']}",
                    f"mount_cal={res['mount_recalibrated']}",
                    flush=True,
                )

    assemble_and_report(w, dest, ref_export, recalibrated)
    return 0
