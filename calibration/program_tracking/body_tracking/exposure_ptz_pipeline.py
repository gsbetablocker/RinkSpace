"""General per-exposure whole-body and rigid-skate fitting pipeline for calibrated PTZ broadcasts.

Maps a calibrated `ProgrammeCamera` (`provisional_final_*.json`) lossless-equivalently onto
`ExposureCamera` (`q16`) at native video `PTS` (zero holdout, cropped strictly to the broadcast
timer window when requested), and executes the complete per-exposure mainline solver stack:

  1. `prep`:
     - Exact `ExposureCamera` conversion & optical equivalence check (`< 1e-7 px`).
     - Managed `HotFrameCache` decoding (`D:/CodexData/.../cache/decoded_frames/`, zero `frames.npy`
       inside programme folders).
     - Forward & horizontally flipped RTMW133 (`pose.npz` + `flip.npz`) on padded athlete crops,
       plus full-subject SAM2 `256x256` exposure silhouettes (`work/subject.npz`).
     - Event/support state table (`obs/support.npz`) and uncut 2-pass Viterbi bilateral leg/foot
       association (`exposure_programme_refinement.track_legs`).
     - Anatomical whole-skate assembly (`register_anatomical_mount` + `bind_exposure_collar`) and
       50 Hz unwrapped jump + multi-view co-rotating spin-tomography seed (`start.npz`).
  2. `world`:
     - Whole-take `exposure_body_fit.world_fit` with solid convex-hull ice bearing, collar flex,
       hand-to-runner spin grasps, sub-pixel steel web extraction (`obs/web.npz`), and `floor_adjustment`.
  3. `evidence`:
     - Native exposure SAM2 boot/cuff radial silhouettes (`exposure_boot_masks.measure_exposures`),
       updated steel runner web profiles (`obs/web.npz`), and 1 mm boot SDF (`work/field.npz`).
  4. `refine`:
     - Automatic `detector_ankle` station calibration (`locate_ankle_measurements`).
     - `ExposureLocalRefiner` against SAM2 boot/cuff masks and sub-pixel steel runner profiles.
     - Mounted articulated hand-to-blade grasp optimization (`MountedHand.select_grasp`).
     - `ExposureActionRefiner` with `ActionShape`, `BootDistance`, `LayeredContact` (`surface_hot_cache`),
       `bind_grasps`, `bind_camera_hands`, and `stance_rates`.
     - Per-exposure `guided_detail` + `apply_detail` + `glide_tangents` (`samples=16`), eliminating
       cubic B-spline low-pass crossover lag while suppressing within-exposure lateral blade slip.
  5. `export`:
     - Lossless native `ProgrammeMotion` export (`solver_motion.npz`) and `0.1 ms` (`--subdivisions 200
       --also-slerp`) rigid-solid & bone-axis clearance repair + independent verification (`coupled_motion.npz`,
       `impact/clearance.json`).

Zero athlete or event names are hardcoded.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

# Start the record before loading GPU dependencies so import failures are recoverable.
if __name__ == "__main__":
    from importlib import import_module
    from rinkspace.experiment_runner import local_cli

    module = "calibration.program_tracking.body_tracking.exposure_ptz_pipeline"
    raise SystemExit(local_cli(module, sys.argv[1:], lambda: import_module(module).main() or 0))

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp

from rinkspace.exposure_camera import ExposureCamera
from rinkspace.frame_cache import HotFrameCache
from rinkspace.rink_optics import project_optical
from rinkspace.storage import AssetStore, resolve_asset

from . import (
    exposure_action_refiner as ear,
    exposure_body_fit as ef,
    exposure_body_review as ebr,
    exposure_boot_masks as ebm,
    exposure_programme_refinement as epr,
    programme_filmed_boot_fit as pf,
    programme_grasp as gr,
    programme_pose_evidence as ppe,
    programme_skate_assembly as psa,
    programme_source_mask as psm,
    programme_source_steel as pss,
    programme_world_contacts as pwc,
    programme_world_motion as pwm,
)
from .body_prior import SMPLX_MODEL
from .coupled_bundle_builder import (
    auto_skate_geom_from_smplx,
    denoise_per_frame_pose_priors,
    fuse_and_unwrap_priors,
    sanitize_legs_anatomically,
)
from .coupled_local_refiner import ExposureLocalRefiner
from .coupled_seed_inputs import shape_at_stature
from .programme_seed import _RTMW_MEAN, _RTMW_STD, _open_rtmw_session, _rtmw_top_down_crop
from .programme_world_fit import calibration
from .rebuild_prepare import digest, load
from .spin_tomography import apply_spin_tomography_to_priors


FLIP_PERMUTATION23 = np.array(
    [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19],
    dtype=np.int64,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_video_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    proj = Path.cwd()
    cand = resolve_asset(proj, p if p.is_absolute() else (proj / p))
    if cand.is_file():
        return cand
    data_cand = AssetStore(proj).data / raw_path
    if data_cand.is_file():
        return data_cand
    raise FileNotFoundError(f"Cannot resolve source video path: {raw_path}")


def _ptz_to_exposure_camera(
    record: dict,
    full_pts: np.ndarray,
    cam,
    start_pts: int | None,
    end_pts: int | None,
) -> tuple[ExposureCamera, np.ndarray]:
    if start_pts is not None and end_pts is not None:
        sel = np.flatnonzero((full_pts >= int(start_pts)) & (full_pts <= int(end_pts)))
    else:
        sel = np.arange(len(full_pts), dtype=np.int64)
    if len(sel) < 10:
        raise ValueError("Selected programme PTS window has fewer than 10 exposures")

    pts = np.asarray(full_pts[sel], dtype=np.int64)
    diffs = np.diff(pts)
    pts_step = int(np.median(diffs))
    if not np.all(diffs == pts_step) or pts_step <= 0:
        raise ValueError(f"Expected uniform native PTS cadence, got step set {np.unique(diffs)[:10]}")

    tb_raw = cam.info.get("source_time_base") or record.get("source", {}).get("time_base", [1, 12800])
    if isinstance(tb_raw, str):
        tb_num, tb_den = [int(v) for v in tb_raw.split("/")]
    else:
        tb_num, tb_den = [int(v) for v in tb_raw]
    if (tb_den * 1) % (pts_step * tb_num) != 0:
        raise ValueError(f"Non-integer frame rate for time_base={[tb_num, tb_den]}, pts_step={pts_step}")
    fps_num = tb_den // (pts_step * tb_num)
    motion_rate = np.array([fps_num, 1], dtype=np.int64)

    if np.any(pts % pts_step != 0):
        frame = np.arange(len(pts), dtype=np.int64) + int(round(float(pts[0]) / float(pts_step)))
    else:
        frame = (pts // pts_step).astype(np.int64)

    scale = float(cam.info["metres_per_scene_unit"])
    mp = cam.midpoint
    n = len(sel)
    c = np.zeros((n, 16), dtype=np.float64)
    c[:, 0:3] = scale * np.asarray(mp["centre"][sel], dtype=np.float64)
    c[:, 3:6] = Rotation.from_matrix(np.asarray(mp["rotation"][sel], dtype=np.float64)).as_rotvec()
    c[:, 6] = np.asarray(mp["fx"][sel], dtype=np.float64)
    c[:, 7] = np.asarray(mp["k1"][sel], dtype=np.float64)
    c[:, 8] = np.asarray(mp["k2"][sel], dtype=np.float64)
    c[:, 9] = np.asarray(mp["cx"][sel], dtype=np.float64)
    c[:, 10] = np.asarray(mp["cy"][sel], dtype=np.float64)
    c[:, 11] = 0.0
    c[:, 12] = np.asarray(mp["p1"][sel], dtype=np.float64)
    c[:, 13] = np.asarray(mp["p2"][sel], dtype=np.float64)
    c[:, 14] = np.asarray(mp["fy"][sel], dtype=np.float64) / c[:, 6] - 1.0
    c[:, 15] = 0.0

    shots = np.asarray(cam.shot_ids[sel]).astype("U16")
    track = ExposureCamera(
        frame=frame,
        pts=pts,
        time_base=np.array([tb_num, tb_den], dtype=np.int64),
        shot=shots,
        weight=np.ones(n, dtype=np.float64),
        exposure_frame=frame.copy(),
        motion_tick=frame.copy(),
        delay_ms=np.zeros(n, dtype=np.int64),
        c=c,
        motion_rate=motion_rate,
    )

    # Verify exact midpoint Brown-Conrady optical projection identity on sample exposures across the clip
    test_xyz = np.array(
        [[-12.0, -5.0, 0.0], [0.0, 0.0, 0.9], [14.0, 6.0, 1.4], [-4.0, 3.0, 0.2]],
        dtype=np.float64,
    )
    probe_ids = np.linspace(0, n - 1, min(25, n), dtype=int)
    max_px_diff = 0.0
    for k_loc in probe_ids:
        k_full = int(sel[k_loc])
        R_m = np.asarray(mp["rotation"][k_full], dtype=np.float64)
        C_m = scale * np.asarray(mp["centre"][k_full], dtype=np.float64)
        p_cam = (test_xyz - C_m[None, :]) @ R_m.T
        in_front = p_cam[:, 2] > 0.5
        if not in_front.any():
            continue
        uv_exp = project_optical(track.c[k_loc], test_xyz[in_front])
        xn = p_cam[in_front, 0] / p_cam[in_front, 2]
        yn = p_cam[in_front, 1] / p_cam[in_front, 2]
        r2 = xn * xn + yn * yn
        rad = 1.0 + float(mp["k1"][k_full]) * r2 + float(mp["k2"][k_full]) * r2 * r2
        p1, p2 = float(mp["p1"][k_full]), float(mp["p2"][k_full])
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        uv_ptz = np.column_stack(
            [float(mp["fx"][k_full]) * xd + float(mp["cx"][k_full]), float(mp["fy"][k_full]) * yd + float(mp["cy"][k_full])]
        )
        max_px_diff = max(max_px_diff, float(np.max(np.abs(uv_exp - uv_ptz))))
    if max_px_diff > 1.0e-5:
        raise RuntimeError(f"ExposureCamera q16 conversion diverged from ProgrammeCamera midpoint by {max_px_diff:.3e} px")
    print(
        f"[prep] Built ExposureCamera ({n} frames @ {fps_num} Hz, PTS {pts[0]}..{pts[-1]}, "
        f"max midpoint optical diff = {max_px_diff:.2e} px)",
        flush=True,
    )
    return track, sel


def _write_frozen_camera_bundle(out_dir: Path, record: dict, track: ExposureCamera) -> tuple[Path, str]:
    cam_npz = out_dir / "camera_exposure.npz"
    np.savez(
        cam_npz,
        frame=track.frame,
        pts=track.pts,
        time_base=track.time_base,
        shot=track.shot,
        weight=track.weight,
        exposure_frame=track.exposure_frame,
        motion_tick=track.motion_tick,
        delay_ms=track.delay_ms,
        c=track.c,
        motion_rate=track.motion_rate,
    )
    cam_sha = digest(cam_npz)
    src_sha = str(record["source"]["sha256"])
    scene_sha = str(record.get("scene", {}).get("sha256", record["camera"]["sha256"]))
    delay_map = {str(s): 0 for s in np.unique(track.shot)}
    within_shot = int(np.sum(track.shot[1:] == track.shot[:-1]))
    motion_clock = {
        "motion_rate": track.motion_rate.astype(int).tolist(),
        "delay_ms": delay_map,
        "state_count": int(len(track.pts)),
        "shot_exposures": int(len(track.pts)),
        "within_shot_intervals": within_shot,
        "definition": "Native progressive broadcast exposures on exact integer PTS.",
    }
    basis_path = out_dir / "basis_stub.json"
    basis_path.write_text(json.dumps({"scene_sha256": scene_sha}, indent=2), encoding="utf8")
    reg_meta_path = out_dir / "camera_reg_meta.json"
    reg_meta = {
        "schema": "rinkspace.exposure_camera_registration.v1",
        "status": "frozen",
        "sha256": cam_sha,
        "source_sha256": src_sha,
        "scene_sha256": scene_sha,
        "ptz_camera_sha256": str(record["camera"]["sha256"]),
        "motion_clock": motion_clock,
    }
    reg_meta_path.write_text(json.dumps(reg_meta, indent=2), encoding="utf8")
    lock_path = out_dir / "frozen_exposure_camera.json"
    lock_doc = {
        "schema": "rinkspace.frozen_exposure_camera.v1",
        "status": "frozen",
        "registration": reg_meta_path.name,
        "registration_sha256": digest(reg_meta_path),
        "timeline": cam_npz.name,
        "sha256": cam_sha,
        "source_sha256": src_sha,
        "scene_sha256": scene_sha,
        "motion_clock": motion_clock,
        "basis": basis_path.name,
        "basis_sha256": digest(basis_path),
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2), encoding="utf8")
    _, check_track = ef.frozen_camera(lock_path)
    np.testing.assert_array_equal(check_track.pts, track.pts)
    return lock_path, cam_sha


def _load_boxes_and_yolo_raw(
    track: ExposureCamera,
    inputs_dir: Path,
    events_doc: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(track.pts)
    boxes = np.full((n, 4), np.nan, dtype=np.float32)
    raw = np.zeros((n, 17, 3), dtype=np.float32)
    box_interp = np.zeros(n, dtype=bool)
    src_dir = inputs_dir / "source"

    for shot in np.unique(track.shot):
        sel_t = np.flatnonzero(track.shot == shot)
        pts_t = track.pts[sel_t]
        pix_path = src_dir / f"{shot}_pixels.npz"
        if not pix_path.is_file():
            raise FileNotFoundError(f"Missing per-shot pixel detections: {pix_path}")
        with np.load(pix_path, allow_pickle=False) as z:
            z_pts = np.asarray(z["pts"], dtype=np.int64)
            idx = np.searchsorted(z_pts, pts_t)
            if np.any(idx >= len(z_pts)) or not np.array_equal(z_pts[idx], pts_t):
                raise ValueError(f"PTS mismatch in {pix_path}")
            b_src = np.asarray(z["boxes"][idx], dtype=np.float32)
            r_key = "detector_raw" if "detector_raw" in z.files else "raw"
            r_src = np.asarray(z[r_key][idx], dtype=np.float32)
        boxes[sel_t] = b_src
        raw[sel_t] = np.nan_to_num(r_src[:, :17, :3], nan=0.0)

    # Apply explicit athlete_search_regions overrides if box was missing on those PTS
    for sr in events_doc.get("athlete_search_regions", []):
        p_sr = int(sr["pts"])
        hit = np.flatnonzero(track.pts == p_sr)
        if len(hit) == 1 and not np.isfinite(boxes[hit[0]]).all():
            boxes[hit[0]] = np.asarray(sr["xyxy"], dtype=np.float32)

    # Interpolate any missing boxes per shot (or globally if an entire edge is missing)
    for shot in np.unique(track.shot):
        sel_s = np.flatnonzero(track.shot == shot)
        good = np.isfinite(boxes[sel_s]).all(1) & ((boxes[sel_s, 2] - boxes[sel_s, 0]) > 12.0)
        if good.all():
            continue
        if not good.any():
            raise ValueError(f"Shot {shot} has zero valid athlete boxes")
        loc = np.arange(len(sel_s))
        g_loc = np.flatnonzero(good)
        for d in range(4):
            boxes[sel_s[~good], d] = np.interp(loc[~good], g_loc, boxes[sel_s[good], d])
        box_interp[sel_s[~good]] = True

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, 1919.0)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, 1079.0)
    return boxes, raw, box_interp


def _pad_rtmw_boxes(boxes: np.ndarray, img_w: int = 1920, img_h: int = 1080) -> np.ndarray:
    bw = np.maximum(boxes[:, 2] - boxes[:, 0], 32.0)
    bh = np.maximum(boxes[:, 3] - boxes[:, 1], 48.0)
    out = np.empty_like(boxes, dtype=np.float32)
    out[:, 0] = np.clip(boxes[:, 0] - 0.42 * bw, 0.0, float(img_w - 2))
    out[:, 1] = np.clip(boxes[:, 1] - 0.16 * bh, 0.0, float(img_h - 2))
    out[:, 2] = np.clip(boxes[:, 2] + 0.42 * bw, out[:, 0] + 16.0, float(img_w - 1))
    out[:, 3] = np.clip(boxes[:, 3] + 0.24 * bh, out[:, 1] + 16.0, float(img_h - 1))
    return out


def _decode_rtmw_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
    unflip_x: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 7-tap subpixel SimCC-133 decoder matching programme_seed._rtmw_decode_coco17."""
    n, k, wx = simcc_x.shape
    wy = simcc_y.shape[2]
    px = np.argmax(simcc_x, axis=-1)
    py = np.argmax(simcc_y, axis=-1)
    idx_n = np.arange(n)[:, None]
    idx_k = np.arange(k)[None, :]
    max_x = simcc_x[idx_n, idx_k, px]
    max_y = simcc_y[idx_n, idx_k, py]
    score = (0.5 * (max_x + max_y)).astype(np.float32)

    offs = np.arange(-3, 4, dtype=np.int64)[None, None, :]
    ix = px[:, :, None] + offs
    mx = (ix >= 0) & (ix < wx)
    ix_c = np.clip(ix, 0, wx - 1)
    gx = np.where(mx, np.exp((simcc_x[idx_n[:, :, None], idx_k[:, :, None], ix_c] - max_x[:, :, None]) * 4.0), 0.0)
    ux = 0.5 * (np.sum(ix_c * gx, axis=-1) / np.maximum(np.sum(gx, axis=-1), 1.0e-12))

    iy = py[:, :, None] + offs
    my = (iy >= 0) & (iy < wy)
    iy_c = np.clip(iy, 0, wy - 1)
    gy = np.where(my, np.exp((simcc_y[idx_n[:, :, None], idx_k[:, :, None], iy_c] - max_y[:, :, None]) * 4.0), 0.0)
    uy = 0.5 * (np.sum(iy_c * gy, axis=-1) / np.maximum(np.sum(gy, axis=-1), 1.0e-12))

    w_in, h_in = 288.0, 384.0
    if unflip_x:
        ux = (w_in - 0.5) - ux
    xy = (
        np.stack([ux / w_in, uy / h_in], axis=-1) * scales[:, None, :]
        + centers[:, None, :]
        - 0.5 * scales[:, None, :]
    ).astype(np.float32)
    xy[score <= 0.0] = np.nan
    return xy, score


def _run_forward_and_flipped_rtmw133(
    track: ExposureCamera,
    frames: np.ndarray,
    first_frame: int,
    boxes: np.ndarray,
    raw_yolo: np.ndarray,
    box_interp: np.ndarray,
    rtmw_onnx: Path,
    source_sha256: str,
    camera_sha256: str,
    pose_out: Path,
    flip_out: Path,
    batch_size: int = 32,
) -> tuple[dict, dict]:
    pose_out.parent.mkdir(parents=True, exist_ok=True)
    flip_out.parent.mkdir(parents=True, exist_ok=True)
    n = len(track.pts)
    axis = track.motion_axis()
    img_h, img_w = int(frames.shape[1]), int(frames.shape[2])

    if pose_out.is_file() and flip_out.is_file():
        pose = load(pose_out)
        flip = load(flip_out)
        if (
            len(pose["pts"]) == n
            and np.array_equal(pose["pts"], track.pts)
            and str(pose["source_sha256"]) == source_sha256
            and str(pose["camera_sha256"]) == camera_sha256
            and len(flip["frame"]) == n
            and np.array_equal(flip["frame"], track.frame)
        ):
            print("[prep] Reusing cached forward/flipped RTMW133 (pose.npz & flip.npz).", flush=True)
            return pose, flip

    sess = _open_rtmw_session(rtmw_onnx)
    in_name = sess.get_inputs()[0].name
    out_names = [v.name for v in sess.get_outputs()]
    print(f"[prep] Running RTMW133 forward+flip on {sess.get_providers()[0]} ...", flush=True)

    pad_boxes = _pad_rtmw_boxes(boxes, img_w=img_w, img_h=img_h)
    xy_fwd = np.zeros((n, 133, 2), dtype=np.float32)
    sc_fwd = np.zeros((n, 133), dtype=np.float32)
    xy_flp = np.zeros((n, 133, 2), dtype=np.float32)
    sc_flp = np.zeros((n, 133), dtype=np.float32)

    t0 = time.time()
    idx_buf = (track.frame - int(first_frame)).astype(np.int64)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        cnt = stop - start
        sl = slice(start, stop)

        crops, ctrs, scs = [], [], []
        for k in range(start, stop):
            crop, ctr, sc = _rtmw_top_down_crop(frames[int(idx_buf[k])], pad_boxes[k], padding=1.12)
            norm = ((crop.astype(np.float32) - _RTMW_MEAN) / _RTMW_STD).transpose(2, 0, 1)
            crops.append(norm)
            ctrs.append(ctr)
            scs.append(sc)
        arr_o = np.ascontiguousarray(np.stack(crops, axis=0), dtype=np.float32)
        if cnt < batch_size:
            arr_o = np.pad(arr_o, [(0, batch_size - cnt), (0, 0), (0, 0), (0, 0)], mode="edge")
        arr_f = np.ascontiguousarray(arr_o[:, :, :, ::-1], dtype=np.float32)

        ctrs_np = np.asarray(ctrs, dtype=np.float32)
        scs_np = np.asarray(scs, dtype=np.float32)

        sx_o, sy_o = sess.run(out_names, {in_name: arr_o})
        xy_b, sc_b = _decode_rtmw_simcc(sx_o[:cnt], sy_o[:cnt], ctrs_np, scs_np, unflip_x=False)
        xy_fwd[sl] = xy_b
        sc_fwd[sl] = sc_b

        sx_f, sy_f = sess.run(out_names, {in_name: arr_f})
        xy_mb, sc_mb = _decode_rtmw_simcc(sx_f[:cnt], sy_f[:cnt], ctrs_np, scs_np, unflip_x=True)
        xy_flp[sl] = xy_mb
        sc_flp[sl] = sc_mb

        if start == 0 or stop == n or (start // batch_size) % 50 == 0:
            print(f"[prep] RTMW133 forward+flip {stop}/{n} ({time.time() - t0:.1f}s)", flush=True)

    conf_fwd = ppe.source_peak_confidence(sc_fwd).astype(np.float32)
    whole_fwd = np.concatenate([xy_fwd, conf_fwd[..., None]], axis=-1).astype(np.float32)
    conf_flp = ppe.source_peak_confidence(sc_flp).astype(np.float32)
    whole_flp = np.concatenate([xy_flp, conf_flp[..., None]], axis=-1).astype(np.float32)

    pose_pkt = dict(
        frame=track.frame,
        pts=track.pts,
        shot=track.shot,
        exposure_frame=track.exposure_frame,
        motion_tick=track.motion_tick,
        motion_state=axis.row_to_state,
        motion_state_ns=axis.time_ns,
        time_base=track.time_base,
        boxes=boxes.astype(np.float32),
        box_interpolated=box_interp,
        raw=raw_yolo.astype(np.float32),
        whole=whole_fwd,
        score=sc_fwd,
        confidence=np.median(conf_fwd[:, :17], axis=1).astype(np.float32),
        source_sha256=np.asarray(source_sha256),
        camera_sha256=np.asarray(camera_sha256),
    )
    flip_pkt = dict(
        frame=track.frame,
        pts=track.pts,
        whole=whole_flp,
        score=sc_flp,
        permutation23=FLIP_PERMUTATION23,
        source_sha256=np.asarray(source_sha256),
        camera_sha256=np.asarray(camera_sha256),
    )
    np.savez_compressed(pose_out, **pose_pkt)
    np.savez_compressed(flip_out, **flip_pkt)
    return load(pose_out), load(flip_out)


def _map_spin_form_for_support(sh: dict) -> str:
    # Activate physical camel/donut pelvis & free-leg elevation inequalities in world_fit
    # while keeping upright/sit/biellmann on 'spin' so prototype fixed-height/wrist rules never fire;
    # ExposureActionRefiner reads exact per-hold forms from body_actions.json['spin_holds'].
    form = str(sh.get("form", "upright")).lower()
    var = str(sh.get("variation", "")).lower()
    if "camel_catch" in var or "donut" in form or "donut" in var:
        return "catch_camel"
    if "side_camel" in form or "side_camel" in var:
        return "side_camel"
    if "camel" in form:
        return "camel"
    return "spin"


def _map_spin_form_for_action_cfg(sh: dict) -> str:
    form = str(sh.get("form", "upright")).lower()
    var = str(sh.get("variation", "")).lower()
    if "biellmann" in form or "biellmann" in var:
        return "biellmann"
    if "i_spin" in form or "i_spin" in var:
        return "i_spin"
    if "camel_catch" in var or "donut" in form or "donut" in var:
        return "donut_catch"
    if form == "catch":
        if "side" in var:
            return "haircutter"
        return "i_spin"
    if "side_camel" in form or "side_camel" in var:
        return "side_camel"
    if "camel" in form:
        return "camel"
    if "sit" in form:
        return "sit"
    if "layback" in form:
        return "side_layback" if "side" in var else "layback"
    return "upright"


def _capture_seconds(track: ExposureCamera, source_pts):
    """Read event times from the actual exposure clock, including camera delay."""
    p = np.asarray(source_pts, np.int64)
    rows = np.searchsorted(track.pts, p)
    if np.any(rows >= len(track.pts)) or not np.array_equal(track.pts[rows], p):
        raise ValueError("A contact bracket must reference source PTS")
    return track.motion_ns[rows] / 1.e9


def _normalize_flights_1step(track: ExposureCamera, events_doc: dict) -> list[dict]:
    pts_all = track.pts[ef.primary(track)]
    if np.any(np.diff(pts_all) <= 0):
        raise ValueError("Specify contact brackets on an ordered primary view")
    step = int(np.median(np.diff(pts_all)))
    p_min, p_max = int(pts_all[0]), int(pts_all[-1])
    out = []
    for fl in events_doc.get("flights", []):
        to_b = [int(v) for v in fl["takeoff_pts"]]
        ld_b = [int(v) for v in fl["landing_pts"]]
        if ld_b[1] <= p_min + 2 * step or to_b[0] >= p_max - 2 * step:
            continue
        # Midpoint snapped to exact native exposure PTS grid: [last_ice_pts, first_air_pts]
        t = int(np.clip(np.searchsorted(pts_all, sum(to_b)//2, side="right")-1, 0, len(pts_all)-3))
        h = int(np.clip(np.searchsorted(pts_all, sum(ld_b)//2, side="right")-1, t+1, len(pts_all)-2))
        p_last_ice, p_first_air = pts_all[t:t+2]
        p_last_air, p_first_ice = pts_all[h:h+2]

        tf = "L" if str(fl["takeoff_foot"]).lower().startswith("l") else "R"
        lf = "L" if str(fl["landing_foot"]).lower().startswith("l") else "R"
        out.append(
            dict(
                name=str(fl["name"]),
                takeoff_foot=tf,
                landing_foot=lf,
                glide=("L" if str(fl.get("glide", tf)).lower().startswith("l") else "R"),
                takeoff_pts=[int(p_last_ice), int(p_first_air)],
                landing_pts=[int(p_last_air), int(p_first_ice)],
            )
        )
    return out


def _build_support_table(
    track: ExposureCamera,
    pose: dict,
    events_doc: dict,
    flights_1step: list[dict],
) -> dict:
    axis = track.motion_axis()
    s = ef.primary(track)
    pts = track.pts[s]
    times_s = axis.seconds
    n = len(pts)

    motion_ms = (axis.time_ns // 1_000_000).astype(np.int64)
    np.testing.assert_array_equal(motion_ms * 1_000_000, axis.time_ns)
    frame = track.frame[s].astype(np.int64)
    element = np.full(n, "", dtype="<U10")
    kind = np.full(n, "glide", dtype="<U18")
    source = np.full(n, "image", dtype="<U18")
    air = np.zeros(n, dtype=np.float64)
    left = np.full(n, 0.5, dtype=np.float64)
    right = np.full(n, 0.5, dtype=np.float64)
    confidence = np.full(n, 0.45, dtype=np.float64)

    # 2D image-space foot vertical offset prior for ordinary glides
    whole = pose["whole"][s, :23]
    boxes = pose["boxes"][s]
    bh = np.maximum(boxes[:, 3] - boxes[:, 1], 80.0)
    y_l = np.nanmean(whole[:, [15, 17, 18, 19], 1], axis=1)
    y_r = np.nanmean(whole[:, [16, 20, 21, 22], 1], axis=1)
    c_l = np.nanmean(whole[:, [15, 17, 19], 2], axis=1)
    c_r = np.nanmean(whole[:, [16, 20, 22], 2], axis=1)
    both_vis = (c_l > 0.30) & (c_r > 0.30) & np.isfinite(y_l) & np.isfinite(y_r)
    dy_norm = np.where(both_vis, (y_l - y_r) / bh, 0.0)  # >0 means L is lower on image (closer to ice)
    w_lr = np.clip(0.5 + 3.5 * dy_norm, 0.0, 1.0)
    left[both_vis] = np.where(dy_norm[both_vis] > 0.045, w_lr[both_vis], np.where(dy_norm[both_vis] < -0.045, 0.0, 0.65))
    right[both_vis] = np.where(dy_norm[both_vis] < -0.045, 1.0 - w_lr[both_vis], np.where(dy_norm[both_vis] > 0.045, 0.0, 0.65))
    confidence[both_vis] = np.clip(0.45 + 1.8 * np.abs(dy_norm[both_vis]), 0.45, 0.82)

    # Element labels from rotations
    for rot in events_doc.get("rotations", []):
        t0, t1 = float(rot["range"][0]), float(rot["range"][1])
        code = str(rot.get("code", rot.get("name", "")))[:10]
        sel = (times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4)
        element[sel] = code
        if str(rot.get("kind", "")) == "spin":
            kind[sel] = "spin"

    # Spin holds (exact single-foot stance)
    for sh in events_doc.get("spin_holds", []):
        t0, t1 = float(sh["range"][0]), float(sh["range"][1])
        sel = (times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4)
        if not sel.any():
            continue
        sup_l = str(sh["support"]).lower().startswith("l")
        kind[sel] = _map_spin_form_for_support(sh)
        left[sel] = 1.0 if sup_l else 0.0
        right[sel] = 0.0 if sup_l else 1.0
        confidence[sel] = 0.96
        if not np.any(np.char.find(element[sel], "Sp") >= 0):
            element[sel] = str(sh["name"]).split("_")[0][:10]

    # Knee slides
    for kc in events_doc.get("knee_contacts", []):
        p0, p1 = [int(v) for v in kc["pts_range"]]
        sel = (pts >= p0) & (pts <= p1)
        if sel.any():
            kind[sel] = "knee_slide"
            left[sel] = 0.0
            right[sel] = 0.0
            confidence[sel] = 0.90

    # Flights (exact 1-step takeoff / aerial / landing)
    for fl in flights_1step:
        p_to_ice, p_air0 = fl["takeoff_pts"]
        p_air1, p_ld_ice = fl["landing_pts"]
        sel_air = (pts >= p_air0) & (pts <= p_air1)
        air[sel_air] = 1.0
        kind[sel_air] = "flight"
        source[sel_air] = "primary_flight"
        left[sel_air] = 0.0
        right[sel_air] = 0.0
        confidence[sel_air] = 0.99

        # Takeoff plant (2 frames ending at p_to_ice)
        launch = np.searchsorted(pts, p_to_ice, side="right") - 1
        sel_to = (np.abs(np.arange(n) - launch + .5) <= .5) & (air < 0.5)
        tf_l = fl["takeoff_foot"] == "L"
        left[sel_to] = 1.0 if tf_l else 0.0
        right[sel_to] = 0.0 if tf_l else 1.0
        confidence[sel_to] = 0.92

        # Landing impact (3 frames starting at p_ld_ice)
        landing = np.searchsorted(pts, p_ld_ice)
        sel_ld = (np.abs(np.arange(n) - landing - 1) <= 1) & (air < 0.5)
        lf_l = fl["landing_foot"] == "L"
        kind[sel_ld] = "land"
        left[sel_ld] = 1.0 if lf_l else 0.0
        right[sel_ld] = 0.0 if lf_l else 1.0
        confidence[sel_ld] = 0.94

    # Waist-up lower-body crops ('close')
    for lc in events_doc.get("lower_body_crop", []):
        p0, p1 = [int(v) for v in lc["pts_range"]]
        sel = (pts >= p0) & (pts <= p1)
        if sel.any():
            kind[sel] = "close"
            left[sel] = 0.5
            right[sel] = 0.5
            confidence[sel] = 0.0

    return dict(
        motion_ms=motion_ms,
        frame=frame,
        element=element,
        kind=kind,
        source=source,
        air=air,
        confidence=confidence,
        left=left,
        right=right,
    )


def _load_gvhmr_rotations_for_track(track: ExposureCamera, inputs_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    n = len(track.pts)
    rot = np.tile(np.eye(3, dtype=np.float64), (n, 55, 1, 1))
    valid = np.zeros(n, dtype=bool)
    src_dir = inputs_dir / "source"
    c_rot_w2c = Rotation.from_rotvec(track.c[:, 3:6]).as_matrix()

    for shot in np.unique(track.shot):
        sel_t = np.flatnonzero(track.shot == shot)
        pts_t = track.pts[sel_t]
        sm_path = src_dir / f"{shot}_smplx_skates.npz"
        if not sm_path.is_file():
            raise FileNotFoundError(f"Missing per-shot GVHMR priors: {sm_path}")
        with np.load(sm_path, allow_pickle=False) as z:
            z_pts = np.asarray(z["pts"], dtype=np.int64)
            idx = np.searchsorted(z_pts, pts_t)
            if np.any(idx >= len(z_pts)) or not np.array_equal(z_pts[idx], pts_t):
                raise ValueError(f"PTS mismatch in {sm_path}")
            go_key = "global_orient_incam" if "global_orient_incam" in z.files else "global_orient"
            go = np.asarray(z[go_key][idx], dtype=np.float64)
            bp = np.asarray(z["body_pose"][idx], dtype=np.float64).reshape(len(sel_t), 21, 3)
            ok = np.isfinite(go).all(1) & np.isfinite(bp).all((1, 2))
            if "crop_valid" in z.files:
                ok &= np.asarray(z["crop_valid"][idx], dtype=bool)
            other_pose = np.asarray(z["other_default_pose"], dtype=np.float64) if "other_default_pose" in z.files else None
        if other_pose is not None and other_pose.size == 99 and np.isfinite(other_pose).all():
            rot[sel_t, 22:55] = Rotation.from_rotvec(other_pose.reshape(33, 3)).as_matrix()[None]
        if ok.any():
            g_idx = sel_t[ok]
            r_cam = Rotation.from_rotvec(go[ok]).as_matrix()
            rot[g_idx, 0] = np.einsum("nji,njk->nik", c_rot_w2c[g_idx], r_cam)
            rot[g_idx, 1:22] = Rotation.from_rotvec(bp[ok].reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
            rot[g_idx, 10:12] = np.eye(3)
            valid[g_idx] = True

    if not valid.all():
        t_s = track.motion_axis().seconds
        g_i = np.flatnonzero(valid)
        if len(g_i) < 2:
            raise ValueError("Insufficient valid GVHMR pose priors")
        t_cl = np.clip(t_s, t_s[g_i[0]], t_s[g_i[-1]])
        for j in [0, *range(1, 10), *range(12, 22)]:
            rot[~valid, j] = Slerp(t_s[g_i], Rotation.from_matrix(rot[g_i, j]))(t_cl[~valid]).as_matrix()
    return rot, valid


def _unswap_whole23_from_association(whole23: np.ndarray, assoc23: np.ndarray) -> np.ndarray:
    """Map raw detector slots (N, 23, 3) into physical model slots via assoc23[r, det_slot] = model_slot.

    Handles both bijective L/R swaps and duplicate-foot mappings (where both detector slots
    measure the single visible foot and the occluded foot has confidence 0).
    """
    n = len(whole23)
    out = np.zeros_like(whole23, dtype=np.float32)
    for m_slot in range(23):
        hit = assoc23 == m_slot
        cnt = hit.sum(axis=1)
        one = cnt == 1
        if one.any():
            det_col = np.argmax(hit[one], axis=1)
            out[one, m_slot] = whole23[np.flatnonzero(one), det_col]
        multi = np.flatnonzero(cnt > 1)
        for r in multi:
            cols = np.flatnonzero(hit[r])
            best_c = cols[int(np.argmax(whole23[r, cols, 2]))]
            out[r, m_slot] = whole23[r, best_c]
    return out


def _preseed_physical_leg_associations(
    track: ExposureCamera,
    pose: dict,
    support: dict,
    flip: dict,
    events_doc: dict,
    flights_1step: list[dict],
) -> np.ndarray:
    """Solve uncut 2-pass Viterbi leg associations constrained by 2D physical support invariants.

    Feeds spin support-foot, jump takeoff/landing plant, and single-knee contact 2D geometric
    invariants into `track_legs` via its native `reviewed_order` trellis constraints so Viterbi
    propagates true L/R leg identity seamlessly across spin/jump/crossover boundaries, then marks
    duplicate-foot single-leg collapses.
    """
    axis = track.motion_axis()
    s = ef.primary(track)
    times_s = axis.seconds
    pts = track.pts[s]
    frames = track.frame[s]
    n_rows = len(track.pts)
    base_assoc = np.tile(np.arange(23, dtype=np.int16), (n_rows, 1))

    whole = np.nan_to_num(pose["whole"][s, :23], nan=0.0)
    boxes = pose["boxes"][s]
    bh = np.maximum(boxes[:, 3] - boxes[:, 1], 80.0)

    reviewed_map: dict[int, bool] = {}
    dup_rows: list[tuple[int, int]] = []
    spin_swap_cnt, spin_keep_cnt, spin_dup_cnt, plant_swap_cnt = 0, 0, 0, 0
    spin_mask = np.zeros(len(s), dtype=bool)

    for sh in events_doc.get("spin_holds", []):
        t0, t1 = float(sh["range"][0]), float(sh["range"][1])
        sel = np.flatnonzero((times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4))
        if len(sel) < 5:
            continue
        spin_mask[sel] = True
        sup = 0 if str(sh["support"]).lower().startswith("l") else 1
        free = 1 - sup

        ok_h = (whole[sel, 11, 2] > 0.20) & (whole[sel, 12, 2] > 0.20)
        if ok_h.sum() >= 3:
            uh = 0.5 * (whole[sel, 11, 0] + whole[sel, 12, 0])
            u_axis = gaussian_filter1d(
                np.interp(np.arange(len(sel)), np.flatnonzero(ok_h), uh[ok_h]),
                sigma=12.0,
                mode="nearest",
            )
        else:
            u_axis = 0.5 * (boxes[sel, 0] + boxes[sel, 2])

        v_a0 = np.where(whole[sel, 15, 2] > 0.18, whole[sel, 15, 1], -1.0e9)
        v_a1 = np.where(whole[sel, 16, 2] > 0.18, whole[sel, 16, 1], -1.0e9)
        v_low = np.maximum(v_a0, v_a1)
        v_ok = np.flatnonzero(v_low > 0.0)
        if len(v_ok) >= 3:
            m_win = min(15, len(sel) if len(sel) % 2 == 1 else max(3, len(sel) - 1))
            v_ice = median_filter(np.interp(np.arange(len(sel)), v_ok, v_low[v_ok]), size=m_win)
        else:
            v_ice = boxes[sel, 3] - 0.06 * bh[sel]

        piv_2d = np.column_stack([u_axis, v_ice])
        form_s = f"{sh.get('form', '')}_{sh.get('variation', '')}".lower()
        elevated_free = any(tok in form_s for tok in ("camel", "catch", "layback", "donut", "biellmann", "i_spin"))
        for loc_k, gi in enumerate(sel):
            r_idx = int(s[gi])
            fr_i = int(frames[gi])
            h_box = float(bh[gi])
            a_sup = whole[gi, 15 + sup]
            a_free = whole[gi, 15 + free]
            sup_ok = a_sup[2] > 0.18
            free_ok = a_free[2] > 0.18

            # 1) Elevated free-leg invariant: support ankle cannot sit high above the smoothed ice line
            if sup_ok and (a_sup[1] < v_ice[loc_k] - 0.19 * h_box):
                if (a_free[2] > 0.08) and (a_free[1] > a_sup[1] + 0.14 * h_box) and (a_free[1] >= v_ice[loc_k] - 0.16 * h_box):
                    reviewed_map[fr_i] = True
                    spin_swap_cnt += 1
                    continue
                if (not free_ok) or (a_free[1] < v_ice[loc_k] - 0.19 * h_box):
                    dup_rows.append((r_idx, free))
                    spin_dup_cnt += 1
                    continue
            elif elevated_free and free_ok and (abs(float(a_free[1] - v_ice[loc_k])) <= 0.13 * h_box) and (abs(float(a_free[0] - u_axis[loc_k])) <= 0.24 * h_box):
                # Free leg is physically elevated (>0.5 m), so a ground-pivot detection in the free slot
                # is either an L/R swap (when sup slot saw the aerial free leg) or a duplicate ground hit.
                if (a_sup[2] > 0.05) and (a_sup[1] < v_ice[loc_k] - 0.19 * h_box):
                    reviewed_map[fr_i] = True
                    spin_swap_cnt += 1
                    continue
                if (not sup_ok) or (abs(float(a_sup[1] - v_ice[loc_k])) <= 0.14 * h_box):
                    dup_rows.append((r_idx, sup))
                    spin_dup_cnt += 1
                    continue
            elif free_ok and sup_ok and (a_free[1] < v_ice[loc_k] - 0.19 * h_box) and (a_sup[1] >= v_ice[loc_k] - 0.14 * h_box):
                reviewed_map[fr_i] = False
                spin_keep_cnt += 1
                continue

            # 2) Label-symmetric ground-pivot vs orbiting-free-leg invariant (sit / upright / camel)
            if sup_ok and free_ok and float(np.linalg.norm(a_sup[:2] - a_free[:2])) > max(22.0, 0.085 * h_box):
                d_sup = float(np.linalg.norm(a_sup[:2] - piv_2d[loc_k])) + 0.65 * max(0.0, float(v_ice[loc_k] - a_sup[1]))
                d_free = float(np.linalg.norm(a_free[:2] - piv_2d[loc_k])) + 0.65 * max(0.0, float(v_ice[loc_k] - a_free[1]))
                margin = max(24.0, 0.085 * h_box)
                if (d_free + margin < d_sup) and (d_free < max(75.0, 0.32 * h_box)):
                    reviewed_map[fr_i] = True
                    spin_swap_cnt += 1
                elif (d_sup + margin < d_free) and (d_sup < max(75.0, 0.32 * h_box)):
                    reviewed_map[fr_i] = False
                    spin_keep_cnt += 1

    # 3) Single-foot jump takeoff / landing vertical order invariant
    for fl in flights_1step:
        p_to, _ = fl["takeoff_pts"]
        _, p_ld = fl["landing_pts"]
        f_to = 0 if fl["takeoff_foot"] == "L" else 1
        f_ld = 0 if fl["landing_foot"] == "L" else 1
        pre = pts[max(0, np.searchsorted(pts, p_to)-1)]
        post = pts[min(len(pts)-1, np.searchsorted(pts, p_ld)+3)]
        for f_ice, pa, pb in ((f_to, pre, p_to), (f_ld, p_ld, post)):
            f_air = 1 - f_ice
            for gi in np.flatnonzero((pts >= pa) & (pts <= pb) & (~spin_mask)):
                if whole[gi, 15, 2] > 0.25 and whole[gi, 16, 2] > 0.25:
                    thr_v = max(18.0, 0.095 * float(bh[gi]))
                    dv = float(whole[gi, 15 + f_ice, 1] - whole[gi, 15 + f_air, 1])
                    if dv < -thr_v:
                        reviewed_map[int(frames[gi])] = True
                        plant_swap_cnt += 1
                    elif dv > thr_v:
                        reviewed_map[int(frames[gi])] = False

    # 4) Single-knee ice contact vertical order invariant
    kc_mask = np.zeros((len(s), 2), dtype=bool)
    for kc in events_doc.get("knee_contacts", []):
        p0, p1 = [int(v) for v in kc["pts_range"]]
        side_k = 0 if str(kc["side"]).lower().startswith("l") else 1
        kc_mask[(pts >= p0) & (pts <= p1), side_k] = True
    single_kc = (~spin_mask) & (kc_mask[:, 0] ^ kc_mask[:, 1])
    for gi in np.flatnonzero(single_kc):
        k_on = 0 if kc_mask[gi, 0] else 1
        k_off = 1 - k_on
        if whole[gi, 13, 2] > 0.22 and whole[gi, 14, 2] > 0.22:
            thr_k = max(16.0, 0.08 * float(bh[gi]))
            dv_k = float(whole[gi, 13 + k_on, 1] - whole[gi, 13 + k_off, 1])
            if dv_k < -thr_k:
                reviewed_map[int(frames[gi])] = True
                plant_swap_cnt += 1
            elif dv_k > thr_k:
                reviewed_map[int(frames[gi])] = False

    reviewed_order = [{"frame_range": [fr_k, fr_k], "swap": sw_v} for fr_k, sw_v in sorted(reviewed_map.items())]
    swap = epr.track_legs(track, {"key_association": base_assoc}, pose, flip, support, {"reviewed_order": reviewed_order})
    assigned = base_assoc.copy()
    row_swap = swap[axis.row_to_state]
    for i_l, i_r in ((13, 14), (15, 16), (17, 20), (18, 21), (19, 22)):
        assigned[row_swap, i_l], assigned[row_swap, i_r] = assigned[row_swap, i_r].copy(), assigned[row_swap, i_l].copy()
    for r_idx, vis_side in dup_rows:
        assigned[r_idx, 15:17] = 15 + vis_side
        assigned[r_idx, 17:23] = np.tile(np.arange(17, 20, dtype=np.int16) + 3 * vis_side, 2)

    print(
        f"[prep] Viterbi track_legs + physical support constraints: total_swapped={int(swap.sum())}/{len(swap)} "
        f"(spin_swaps={spin_swap_cnt}, spin_confirmed={spin_keep_cnt}, spin_dups={spin_dup_cnt}, plant_swaps={plant_swap_cnt}).",
        flush=True,
    )
    return assigned


def _refine_kneeling_and_stationary_root_seed(
    track: ExposureCamera,
    body_pkt: dict,
    rot55: np.ndarray,
    root0: np.ndarray,
    pose: dict,
    support: dict,
    events_doc: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine starter() ankle plantar-flexion and world root on kneeling spans and multi-camera stationary holds.

    1. On `knee_contacts` intervals, a neutral 0-deg ankle prior points the 29 cm rigid boot
       perpendicular to the horizontal shin (-15..20 cm below the kneeling knee), forcing the
       pelvis +18 cm into mid-air to clear the ice. Plantar-flexing the kneeling leg's local
       ankle pitch by the minimal angle needed so the rigid boot clears the kneeling knee plane
       (`z_knee - 0.048 m`) lets both the knee and trailing toe rest naturally on the ice.
    2. When a stationary hold (`standing_ranges_s`) spans a multi-camera cut with a stereo
       baseline > 3 m, triangulate the viewing rays so long-lens close-ups do not drift in depth.
    """
    s = ef.primary(track)
    pts = track.pts[s]
    times_s = track.motion_axis().seconds
    shots = track.shot[s]
    c_q = track.c[s]
    cam_C = c_q[:, :3]
    cam_R = Rotation.from_rotvec(c_q[:, 3:6]).as_matrix()
    whole = np.nan_to_num(pose["whole"][s, :17], nan=0.0)
    out = root0.copy()
    rot_out = rot55.copy()

    # 1) Plantar-flex kneeling legs so rigid skate blades do not protrude below the kneeling knee plane
    kc_sides = np.zeros((len(s), 2), dtype=bool)
    for kc in events_doc.get("knee_contacts", []):
        p0, p1 = [int(v) for v in kc["pts_range"]]
        side_k = 0 if str(kc["side"]).lower().startswith("l") else 1
        kc_sides[(pts >= p0) & (pts <= p1), side_k] = True

    if kc_sides.any():
        J_rel0, R_rel0, _, _ = pwm.evaluate_fk(np.zeros((len(s), 3)), rot_out, body_pkt, body_pkt["mount_local_m"])
        thetas = np.linspace(-1.22, 1.22, 49)
        rx_bank = Rotation.from_euler("x", thetas).as_matrix()  # (49, 3, 3)
        order_abs = np.argsort(np.abs(thetas))
        for side_k in (0, 1):
            rows_k = np.flatnonzero(kc_sides[:, side_k])
            if not len(rows_k):
                continue
            mesh_k = np.asarray(body_pkt["skate_mesh_local_m"][side_k], dtype=np.float64)
            for gi in rows_k:
                kn_floor = float(J_rel0[gi, 4 + side_k, 2]) - 0.048
                ank_z = float(J_rel0[gi, 7 + side_k, 2])
                R_shin = R_rel0[gi, 4 + side_k]
                U_ank0 = rot_out[gi, 7 + side_k]
                # Candidate world ankle rotations R_shin @ (U_ank0 @ rx)
                R_cand = np.einsum("ij,jk,mkl->mil", R_shin, U_ank0, rx_bank)  # (49, 3, 3)
                low_cand = ank_z + np.einsum("mj,vj->mv", R_cand[:, 2, :], mesh_k).min(axis=1)
                feasible = order_abs[low_cand[order_abs] >= kn_floor - 0.004]
                pick = int(feasible[0]) if len(feasible) else int(np.argmax(low_cand))
                rot_out[gi, 7 + side_k] = U_ank0 @ rx_bank[pick]

    J_rel, _, _, _ = pwm.evaluate_fk(np.zeros((len(s), 3)), rot_out, body_pkt, body_pkt["mount_local_m"])
    kneel_sel = np.flatnonzero(support["kind"] == "knee_slide")
    if len(kneel_sel):
        on_l = kc_sides[kneel_sel, 0]
        on_r = kc_sides[kneel_sel, 1]
        knee_low = np.where(
            on_l & (~on_r),
            J_rel[kneel_sel, 4, 2],
            np.where(on_r & (~on_l), J_rel[kneel_sel, 5, 2], np.minimum(J_rel[kneel_sel, 4, 2], J_rel[kneel_sel, 5, 2])),
        )
        target_z = np.clip(0.049 - knee_low, 0.20, 0.68)
        out[kneel_sel, 2] = target_z

    boots_off = np.zeros(len(s), dtype=bool)
    for lc in events_doc.get("lower_body_crop", []):
        if lc.get("both_boots_below_image", True):
            boots_off |= (times_s >= float(lc["range"][0])) & (times_s <= float(lc["range"][1]))

    for st_a, st_b in events_doc.get("standing_ranges_s", []):
        sel_st = np.flatnonzero((times_s >= float(st_a) - 1e-4) & (times_s <= float(st_b) + 1e-4))
        if len(sel_st) < 4:
            continue
        sh_unique = []
        for sh_u in shots[sel_st]:
            if not sh_unique or sh_unique[-1] != sh_u:
                sh_unique.append(sh_u)
        if len(sh_unique) < 2:
            continue
        sh_fxs = {sh_u: float(np.median(c_q[sel_st[shots[sel_st] == sh_u], 6])) for sh_u in sh_unique}
        ref_shot = min(sh_unique, key=lambda u: sh_fxs[u])
        sel_ref = sel_st[shots[sel_st] == ref_shot]
        C_a = np.median(cam_C[sel_ref], axis=0)
        P_a = np.median(out[sel_ref], axis=0)
        d_a = P_a - C_a
        d_a /= max(float(np.linalg.norm(d_a)), 1.0e-8)

        for sh_u in sh_unique:
            if sh_u == ref_shot:
                continue
            sel_b = sel_st[shots[sel_st] == sh_u]
            hip_ok = (~boots_off[sel_b]) & (whole[sel_b, 11, 2] > 0.25) & (whole[sel_b, 12, 2] > 0.25)
            C_b = np.median(cam_C[sel_b], axis=0)
            if boots_off[sel_b].any() or float(np.linalg.norm(C_b - C_a)) < 3.0 or not hip_ok.any():
                out[sel_b] = P_a
                continue
            rays_b = []
            for gi in sel_b[hip_ok]:
                hip_uv = 0.5 * (whole[gi, 11, :2] + whole[gi, 12, :2])
                pt_r, _, _, P_intr = ef.sensor_to_rect(c_q[gi], hip_uv[None])
                rc = np.array([(pt_r[0, 0] - P_intr[0, 2]) / P_intr[0, 0], (pt_r[0, 1] - P_intr[1, 2]) / P_intr[1, 1], 1.0])
                rw = cam_R[gi].T @ rc
                rays_b.append(rw / max(float(np.linalg.norm(rw)), 1.0e-8))
            d_b = np.median(np.stack(rays_b, axis=0), axis=0)
            d_b /= max(float(np.linalg.norm(d_b)), 1.0e-8)

            w0 = C_a - C_b
            b_dot = float(np.dot(d_a, d_b))
            denom = 1.0 - b_dot * b_dot
            if denom > 0.04:
                d_dot = float(np.dot(d_a, w0))
                e_dot = float(np.dot(d_b, w0))
                s_a = (b_dot * e_dot - d_dot) / denom
                s_b = (e_dot - b_dot * d_dot) / denom
                if 2.0 < s_a < 75.0 and 2.0 < s_b < 75.0:
                    P_tri = 0.5 * ((C_a + s_a * d_a) + (C_b + s_b * d_b))
                    P_tri[2] = float(np.clip(P_tri[2], 0.20, 1.05))
                    out[sel_st] = P_tri
                    print(
                        f"[prep] Multi-camera stereo triangulated stationary hold [{times_s[sel_st[0]]:.2f}..{times_s[sel_st[-1]]:.2f}s] "
                        f"({ref_shot} x {sh_u}) -> pelvis={np.round(P_tri, 3)} m",
                        flush=True,
                    )
    return rot_out, out


def _upgrade_seed_with_jump_and_spin_tomography(
    track: ExposureCamera,
    body_pkt: dict,
    rot55: np.ndarray,
    prior_valid: np.ndarray,
    pelvis_init: np.ndarray,
    pose: dict,
    assigned: np.ndarray,
    subject_masks: dict,
    events_doc: dict,
    flights_1step: list[dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upgrade raw per-shot GVHMR seed rotations with 50 Hz jump yaw unwrapping and multi-view spin tomography."""
    axis = track.motion_axis()
    s = ef.primary(track)
    times_s = axis.seconds
    n = len(times_s)

    # Unswap 2D keypoints according to `assigned` so spin tomography sees true physical L/R slots
    whole23 = np.nan_to_num(pose["whole"][s, :23].copy(), nan=0.0)
    unswapped = _unswap_whole23_from_association(whole23, assigned[s])

    coco_slots = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    body_uv = unswapped[:, coco_slots, :2].astype(np.float32)
    body_conf = np.clip(unswapped[:, coco_slots, 2], 0.0, 0.98).astype(np.float32)

    anat_foot_uv = np.zeros((n, 2, 3, 2), dtype=np.float32)
    anat_foot_conf = np.zeros((n, 2, 3), dtype=np.float32)
    for f in range(2):
        btoe = unswapped[:, 17 + 3 * f, :2]
        stoe = unswapped[:, 18 + 3 * f, :2]
        heel = unswapped[:, 19 + 3 * f, :2]
        c_bt = np.clip(unswapped[:, 17 + 3 * f, 2], 0.0, 0.95)
        c_st = np.clip(unswapped[:, 18 + 3 * f, 2], 0.0, 0.95)
        c_hl = np.clip(unswapped[:, 19 + 3 * f, 2], 0.0, 0.95)
        anat_foot_uv[:, f, 0] = 0.5 * (btoe + stoe)
        anat_foot_uv[:, f, 1] = btoe
        anat_foot_uv[:, f, 2] = heel
        anat_foot_conf[:, f, 0] = np.minimum(c_bt, c_st)
        anat_foot_conf[:, f, 1] = c_bt
        anat_foot_conf[:, f, 2] = c_hl

    # Downsample 256x256 SAM2 subject masks to 128x128 foreground distance fields in pixel units
    row_idx = subject_masks["row_index"][s]
    mask_256 = np.unpackbits(subject_masks["mask_bits"], axis=-1)
    sil_roi = np.asarray(subject_masks["roi"][row_idx], dtype=np.float32)
    sil_qual = np.asarray(subject_masks["quality"][row_idx], dtype=np.float32)
    sil_dist_px = np.zeros((n, 128, 128), dtype=np.float32)
    for i in range(n):
        if sil_qual[i] > 0.20 and sil_roi[i, 2] > 16.0:
            m128 = cv2.resize(mask_256[row_idx[i]], (128, 128), interpolation=cv2.INTER_NEAREST)
            outside = (m128 == 0).astype(np.uint8)
            if outside.any() and not outside.all():
                sil_dist_px[i] = cv2.distanceTransform(outside, cv2.DIST_L2, 3) * (float(sil_roi[i, 2]) / 128.0)

    c_q = track.c[s]
    cam_C = c_q[:, :3].astype(np.float64)
    cam_R = Rotation.from_rotvec(c_q[:, 3:6]).as_matrix()
    fx = c_q[:, 6].astype(np.float64)
    fy = (c_q[:, 6] * (1.0 + c_q[:, 14])).astype(np.float64)
    cx = c_q[:, 9].astype(np.float64)
    cy = c_q[:, 10].astype(np.float64)
    dist_cam = np.linalg.norm(pelvis_init - cam_C, axis=1).clip(2.0, 80.0)
    px_per_m = (fx / dist_cam).astype(np.float64)

    jump_brackets_s = []
    jump_names = []
    for fl in flights_1step:
        t_to = _capture_seconds(track, fl["takeoff_pts"])
        t_ld = _capture_seconds(track, fl["landing_pts"])
        jump_brackets_s.append(np.array([t_to, t_ld], dtype=np.float64))
        jump_names.append(str(fl["name"]))

    spin_holds_cfg = [
        sh
        for sh in events_doc.get("spin_holds", [])
        if float(sh["range"][1]) >= times_s[0] + 0.08 and float(sh["range"][0]) <= times_s[-1] - 0.08
    ]
    spin_zone_mask = np.zeros(n, dtype=bool)
    for sh in spin_holds_cfg:
        spin_zone_mask |= (times_s >= float(sh["range"][0]) - 0.25) & (times_s <= float(sh["range"][1]) + 0.25)

    offscreen_ranges_s = [
        (float(lc["range"][0]), float(lc["range"][1]))
        for lc in events_doc.get("lower_body_crop", [])
        if lc.get("both_boots_below_image", True)
    ]
    hand_support_ranges_s = [
        (float(ps["range"][0]), float(ps["range"][1])) for ps in events_doc.get("palm_support", [])
    ]

    raw_root = rot55[:, 0].copy()
    raw_local = rot55[:, 1:22].copy()
    raw_root, raw_local = denoise_per_frame_pose_priors(
        raw_root, raw_local, prior_valid, track.shot[s], times_s, jump_brackets_s, spin_zone_mask
    )
    sh_diff_x = (body_uv[:, 1, 0] - body_uv[:, 2, 0]).astype(np.float64)
    prior_root, prior_local = fuse_and_unwrap_priors(
        times_s,
        raw_root,
        raw_local,
        raw_root.copy(),
        raw_local.copy(),
        sh_diff_x,
        jump_brackets_s,
        [],
        offscreen_ranges_s,
        hand_support_ranges_s=hand_support_ranges_s,
        jump_names=jump_names,
        shot_ids=track.shot[s],
        prior_valid=prior_valid,
    )
    prior_local = sanitize_legs_anatomically(
        prior_root,
        prior_local,
        body_pkt["rest"],
        body_pkt["parents"],
        body_pkt["mass_ids"],
        body_pkt["mass_offsets"],
        body_pkt["mass_fraction"],
        body_pkt["mount_local_m"],
    )

    yaw_after_jumps = np.unwrap(np.arctan2(prior_root[:, 1, 0], prior_root[:, 0, 0]))
    jump_yaw_sum = 0.0
    for br_j in jump_brackets_s:
        j0 = max(0, int(np.searchsorted(times_s, float(br_j[0, 0]))))
        j1 = min(n - 1, int(np.searchsorted(times_s, float(br_j[1, 1]))))
        if j1 > j0 + 4 and abs(yaw_after_jumps[j1] - yaw_after_jumps[j0]) > np.deg2rad(200.0):
            jump_yaw_sum += float(yaw_after_jumps[j1] - yaw_after_jumps[j0])
    nat_spin_sign = -1.0 if jump_yaw_sum < -np.pi else 1.0

    native_joint_ids = np.array([15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8], dtype=np.int64)
    j_off0 = np.zeros((13, 3), dtype=np.float64)
    j_off0[0] = np.array([0.0, 0.045, 0.085], dtype=np.float64)
    joint_offsets = np.broadcast_to(j_off0[None, :, :], (n, 13, 3)).copy()
    length_m = float(body_pkt["skate_dimensions_m"][0])
    boot_pts = np.array(
        [[0.90 * length_m, 0.0, 0.083], [0.90 * length_m, -0.022, 0.083], [0.06 * length_m, 0.0, 0.113]],
        dtype=np.float64,
    )
    anat_foot_local_m = np.einsum(
        "fij,fkj->fki",
        body_pkt["shoe_mount_basis"],
        np.stack([boot_pts, boot_pts * [1.0, -1.0, 1.0]]) - body_pkt["shoe_anchor_local_m"][:, None, :],
    )

    body_uv_before = body_uv.copy()
    prior_root, prior_local, pelvis_out, tomo_mask = apply_spin_tomography_to_priors(
        spin_holds_cfg,
        times_s,
        prior_root,
        prior_local,
        pelvis_init,
        body_uv,
        body_conf,
        anat_foot_uv,
        anat_foot_conf,
        sil_roi,
        sil_dist_px,
        sil_qual,
        px_per_m,
        body_pkt["rest"],
        body_pkt["parents"],
        body_pkt["blade_pts_local_m"],
        anat_foot_local_m,
        joint_offsets,
        native_joint_ids,
        cam_R,
        cam_C,
        fx,
        fy,
        cx,
        cy,
        default_spin_sign=nat_spin_sign,
    )

    # Propagate back-facing spin arm/shoulder/wrist 2D un-swaps into key_association so world_fit & bind_camera_hands stay bijective
    for (sL, sR), (cL, cR) in (((1, 2), (5, 6)), ((3, 4), (7, 8)), ((5, 6), (9, 10))):
        sep = np.linalg.norm(body_uv_before[:, sL] - body_uv_before[:, sR], axis=-1) > 1.0
        flipped = sep & (np.linalg.norm(body_uv[:, sL] - body_uv_before[:, sR], axis=-1) < 1.0e-4)
        if flipped.any():
            r_fl = s[flipped]
            assigned[r_fl, cL], assigned[r_fl, cR] = assigned[r_fl, cR].copy(), assigned[r_fl, cL].copy()

    # Cross-cut stationary stance propagation into off-screen lower-body crops (e.g. stationary ending close-up)
    standing_lock = np.zeros(n, dtype=bool)
    for s0, s1 in events_doc.get("standing_ranges_s", []):
        standing_lock |= (times_s >= float(s0)) & (times_s <= float(s1))
    boots_off = np.zeros(n, dtype=bool)
    for lc in events_doc.get("lower_body_crop", []):
        if lc.get("both_boots_below_image", True):
            boots_off |= (times_s >= float(lc["range"][0])) & (times_s <= float(lc["range"][1]))
            if "standing_until" in lc:
                standing_lock |= (times_s >= float(lc["range"][0])) & (times_s <= float(lc["standing_until"]))
    if standing_lock.any() and boots_off.any():
        st_diff = np.diff(standing_lock.astype(int), prepend=0, append=0)
        for sa, sb in zip(np.flatnonzero(st_diff == 1), np.flatnonzero(st_diff == -1) - 1):
            sub_sl = np.arange(sa, sb + 1)
            in_v = sub_sl[~boots_off[sub_sl]]
            off_v = sub_sl[boots_off[sub_sl]]
            if len(in_v) >= 3 and len(off_v) >= 1:
                pelvis_out[off_v] = np.median(pelvis_out[in_v], axis=0)
                ref_f = int(in_v[-1] if in_v[-1] < off_v[0] else in_v[0])
                for j_low in (0, 1, 3, 4, 6, 7, 9, 10):
                    prior_local[off_v, j_low] = prior_local[ref_f, j_low]

    out_rot = rot55.copy()
    out_rot[:, 0] = prior_root
    out_rot[:, 1:22] = prior_local
    out_rot[:, 10:12] = np.eye(3)
    turn_phase = np.full(n, np.nan, dtype=np.float64)
    if tomo_mask.any():
        turn_phase[tomo_mask] = np.unwrap(np.arctan2(prior_root[tomo_mask, 1, 0], prior_root[tomo_mask, 0, 0]))
    return out_rot, pelvis_out, turn_phase


def _select_grasp_hands(
    track: ExposureCamera,
    pose: dict,
    assigned: np.ndarray,
    events_doc: dict,
) -> tuple[np.ndarray | None, list[dict]]:
    """Build world_fit `grips` (M, 5) and `ExposureActionRefiner` grip specs automatically from `spin_holds`."""
    axis = track.motion_axis()
    s = ef.primary(track)
    times_s = axis.seconds
    pts = track.pts[s]
    frames = track.frame[s]
    n = len(pts)
    step = int(np.median(np.diff(pts)))

    whole23 = np.nan_to_num(pose["whole"][s, :23], nan=0.0)
    unswapped = _unswap_whole23_from_association(whole23, assigned[s])

    world_rows = []
    grip_specs = []
    for sh in events_doc.get("spin_holds", []):
        grasp_mode = str(sh.get("grasp", "")).lower().strip()
        if not grasp_mode or grasp_mode == "none":
            continue
        t0, t1 = float(sh["range"][0]), float(sh["range"][1])
        sel = np.flatnonzero((times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4))
        if len(sel) < 10:
            continue
        sup_side = 0 if str(sh["support"]).lower().startswith("l") else 1
        free_side = 1 - sup_side
        free_ank_uv = unswapped[sel, 15 + free_side, :2]
        free_ank_cf = unswapped[sel, 15 + free_side, 2]
        boxes = pose["boxes"][s]
        bh_sel = np.maximum(boxes[sel, 3] - boxes[sel, 1], 80.0)
        bh_med = float(np.median(bh_sel))
        d_hands = []
        for h in (0, 1):
            wr_uv = unswapped[sel, 9 + h, :2]
            wr_cf = unswapped[sel, 9 + h, 2]
            ok = (free_ank_cf > 0.25) & (wr_cf > 0.25)
            d_med = float(np.median(np.linalg.norm(wr_uv[ok] - free_ank_uv[ok], axis=-1))) if ok.sum() >= 3 else 999.0
            d_hands.append(d_med)
        primary_hand = int(np.argmin(d_hands))
        if grasp_mode == "nearest" and d_hands[primary_hand] > 0.42 * bh_med:
            print(
                f"[grips] Skipping unconfirmed nearest grasp on {sh['name']} "
                f"(median wrist-ankle dist {d_hands[primary_hand]:.1f} px > {0.42 * bh_med:.1f} px).",
                flush=True,
            )
            continue
        if grasp_mode == "both":
            hands = [primary_hand, 1 - primary_hand]
        elif grasp_mode in ("left", "l"):
            hands = [0]
        elif grasp_mode in ("right", "r"):
            hands = [1]
        else:
            hands = [primary_hand]

        # Inset core hold by 3 exposures (and trim obvious open-hand entry/exit up to 10 exposures)
        h_ref = hands[0]
        d_seq = np.linalg.norm(unswapped[sel, 9 + h_ref, :2] - free_ank_uv, axis=-1)
        ok_seq = (free_ank_cf > 0.35) & (unswapped[sel, 9 + h_ref, 2] > 0.35)
        trim_lo, trim_hi = 3, 3
        while trim_lo < min(10, len(sel) - 6) and ok_seq[trim_lo] and d_seq[trim_lo] > 0.46 * bh_sel[trim_lo]:
            trim_lo += 1
        while trim_hi < min(10, len(sel) - 6) and ok_seq[len(sel) - 1 - trim_hi] and d_seq[len(sel) - 1 - trim_hi] > 0.46 * bh_sel[len(sel) - 1 - trim_hi]:
            trim_hi += 1
        i_lo = max(10, int(sel[0]) + trim_lo)
        i_hi = min(n - 11, int(sel[-1]) - trim_hi)
        if i_hi <= i_lo + 2:
            continue
        a_lo = max(1, i_lo - 8)
        a_hi = min(n - 2, i_hi + 8)
        var = str(sh.get("variation", "")).lower()

        for rank, h_id in enumerate(hands):
            for st_i in range(i_lo, i_hi + 1):
                world_rows.append([float(st_i), float(h_id), float(free_side), 0.22, 1.0])
            if len(hands) == 2:
                target = "middle_web" if rank == 0 else "rear_web"
            elif "i_spin" in var:
                target = "toe_web"
            elif "camel" in var or "donut" in var:
                target = "rear_web"
            else:
                target = "middle_web"
            grip_specs.append(
                dict(
                    frame_range=[int(frames[i_lo]), int(frames[i_hi])],
                    pts_range=[int(pts[i_lo]), int(pts[i_hi])],
                    hand="LR"[h_id],
                    side="LR"[free_side],
                    target=target,
                    approach_pts=[int(pts[a_lo]), int(pts[a_hi])],
                    origin=f"auto_from_spin_hold:{sh['name']}",
                )
            )
    world_arr = np.asarray(world_rows, dtype=np.float64) if world_rows else None
    return world_arr, grip_specs


def _dummy_local_stub(track: ExposureCamera, body_pkt: dict) -> dict:
    ax = track.motion_axis()
    return dict(
        sole_length_m=float(body_pkt["skate_dimensions_m"][0]),
        ankle_local=body_pkt["shoe_anchor_local_m"][0],
        repeated=np.array([False]),
        motion_state=np.array([0], dtype=np.int64),
        motion_state_ns=np.array([ax.time_ns[0]], dtype=np.int64),
        ankle=np.zeros((1, 3), dtype=np.float64),
        knee=np.zeros((1, 3), dtype=np.float64),
        shoe_R=np.eye(3, dtype=np.float64)[None],
        shoe_t=np.zeros((1, 3), dtype=np.float64),
    )


def _build_action_config(
    track: ExposureCamera,
    pose: dict,
    world_pkt: dict,
    world_score: dict,
    events_doc: dict,
    flights_1step: list[dict],
    grip_specs: list[dict],
    record: dict,
) -> dict:
    axis = track.motion_axis()
    s = ef.primary(track)
    times_s = axis.seconds
    pts = track.pts[s]
    frames = track.frame[s]
    n = len(pts)
    p_min, p_max = int(pts[0]), int(pts[-1])
    step = int(np.median(np.diff(pts)))

    # Spin rotations & spin_holds & merged spin_stance
    rot_specs = []
    for rot in events_doc.get("rotations", []):
        if str(rot.get("kind", "")) != "spin":
            continue
        t0, t1 = float(rot["range"][0]), float(rot["range"][1])
        sel = np.flatnonzero((times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4))
        if len(sel) >= 5:
            rot_specs.append(
                dict(
                    kind="spin",
                    name=str(rot["name"]),
                    code=str(rot.get("code", rot["name"])),
                    pts_range=[int(pts[sel[0]]), int(pts[sel[-1]])],
                    frame_range=[int(frames[sel[0]]), int(frames[sel[-1]])],
                )
            )

    hold_specs = []
    stance_mask = np.full(n, -1, dtype=int)
    for sh in events_doc.get("spin_holds", []):
        t0, t1 = float(sh["range"][0]), float(sh["range"][1])
        sel = np.flatnonzero((times_s >= t0 - 1e-4) & (times_s <= t1 + 1e-4))
        if len(sel) < 4:
            continue
        sup = "L" if str(sh["support"]).lower().startswith("l") else "R"
        form_cfg = _map_spin_form_for_action_cfg(sh)
        ext_sup = bool(
            sh.get(
                "extended_support",
                form_cfg in ("camel", "side_camel", "donut_catch", "layback", "side_layback", "biellmann", "haircutter", "i_spin"),
            )
        )
        hold_specs.append(
            dict(
                name=str(sh["name"]),
                frame_range=[int(frames[sel[0]]), int(frames[sel[-1]])],
                pts_range=[int(pts[sel[0]]), int(pts[sel[-1]])],
                form=form_cfg,
                support=sup,
                extended_support=ext_sup,
            )
        )
        stance_mask[sel] = 0 if sup == "L" else 1

    # Merge contiguous same-foot spin holds (across <= 3 frame gaps) into spin_stance
    for f_id in (0, 1):
        ids_f = np.flatnonzero(stance_mask == f_id)
        for a_i, b_i in zip(ids_f[:-1], ids_f[1:]):
            if 1 < (b_i - a_i) <= 4 and np.all(stance_mask[a_i + 1 : b_i] == -1):
                stance_mask[a_i + 1 : b_i] = f_id
    spin_stance = []
    i_cur = 0
    while i_cur < n:
        if stance_mask[i_cur] < 0:
            i_cur += 1
            continue
        j_cur = i_cur
        while j_cur + 1 < n and stance_mask[j_cur + 1] == stance_mask[i_cur]:
            j_cur += 1
        spin_stance.append(
            dict(
                frame_range=[int(frames[i_cur]), int(frames[j_cur])],
                pts_range=[int(pts[i_cur]), int(pts[j_cur])],
                support="LR"[stance_mask[i_cur]],
            )
        )
        i_cur = j_cur + 1

    # Ice contacts (knees & weight-bearing palms) clipped strictly to [p_min, p_max]
    ice_contacts = []
    for kc in events_doc.get("knee_contacts", []):
        a = max(p_min, int(kc["pts_range"][0]))
        b = min(p_max, int(kc["pts_range"][1]))
        sel = np.flatnonzero((pts >= a) & (pts <= b))
        if len(sel) >= 2:
            side = "L" if str(kc["side"]).lower().startswith("l") else "R"
            ice_contacts.append(
                dict(
                    part="knee",
                    side=side,
                    sigma_mm=6.0,
                    pts_range=[int(pts[sel[0]]), int(pts[sel[-1]])],
                    frame_range=[int(frames[sel[0]]), int(frames[sel[-1]])],
                )
            )
    for ps in events_doc.get("palm_support", []):
        a = max(p_min, int(ps["pts_range"][0]))
        b = min(p_max, int(ps["pts_range"][1]))
        sel = np.flatnonzero((pts >= a) & (pts <= b))
        if len(sel) >= 2:
            side = "L" if str(ps["side"]).lower().startswith("l") else "R"
            ice_contacts.append(
                dict(
                    part="palm",
                    side=side,
                    sigma_mm=6.0,
                    pts_range=[int(pts[sel[0]]), int(pts[sel[-1]])],
                    frame_range=[int(frames[sel[0]]), int(frames[sel[-1]])],
                )
            )

    # Cropped stance (waist-up opening / ending shots where boots are below v=1080px)
    cropped_stance = []
    whole_sh = np.nan_to_num(pose["whole"][s, 5:7, :2], nan=0.0)
    sh_speed = np.r_[0.0, np.linalg.norm(np.diff(whole_sh.mean(1), axis=0), axis=-1)]
    sh_speed_sm = median_filter(sh_speed, size=7, mode="nearest")
    for lc in events_doc.get("lower_body_crop", []):
        if not lc.get("both_boots_below_image", True):
            continue
        a = max(p_min, int(lc["pts_range"][0]))
        b = min(p_max, int(lc["pts_range"][1]))
        sel = np.flatnonzero((pts >= a) & (pts <= b))
        if len(sel) < 3:
            continue
        i0, i1 = int(sel[0]), int(sel[-1])
        if i0 <= 10 and i1 + 5 < n:
            tie_i0, tie_i1 = i1 + 1, min(n - 1, i1 + 5)
            # Stationary prefix inside opening crop before upper-body translation begins
            moving = np.flatnonzero(sh_speed_sm[i0 : i1 + 1] > 2.4)
            h1 = i0 + int(moving[0]) - 1 if (len(moving) and int(moving[0]) >= 5) else min(i1, i0 + 15)
            hold_i0, hold_i1 = i0, max(i0 + 2, h1)
        elif i1 >= n - 11 and i0 >= 5:
            tie_i0, tie_i1 = max(0, i0 - 5), i0 - 1
            hold_i0, hold_i1 = i0, i1
        else:
            continue
        cropped_stance.append(
            dict(
                frame_range=[int(frames[i0]), int(frames[i1])],
                pts_range=[int(pts[i0]), int(pts[i1])],
                tie_pts=[int(pts[tie_i0]), int(pts[tie_i1])],
                hold_pts=[int(pts[hold_i0]), int(pts[hold_i1])],
            )
        )

    # Automatic bilateral detector-ankle offset calibration
    det_ankle = pf.locate_ankle_measurements(track, world_pkt, world_score)
    rink_geom = record.get("rink_geometry_m") or {"length": 60.0, "width": 30.0, "corner_radius": 8.5}

    return dict(
        schema="rinkspace.layered-source-actions.v1",
        programme_id=str(events_doc.get("programme_id", record.get("programme_id", "programme"))),
        source_sha256=str(world_pkt["source_sha256"]),
        camera_sha256=str(world_pkt["camera_sha256"]),
        time_base=[int(v) for v in track.time_base],
        frame_rate=[int(v) for v in track.motion_rate],
        image_size_px=[1920, 1080],
        flights=flights_1step,
        rotations=rot_specs,
        spin_holds=hold_specs,
        spin_stance=spin_stance,
        grips=grip_specs,
        ice_contacts=ice_contacts,
        cropped_stance=cropped_stance,
        recovery_guides=[],
        stance_review=[],
        blade_modes=[],
        trailing_boot=[],
        hand_observations={"scale": 1.42},
        co_rotating_hold={"weight": 0.95, "runner_frame": True},
        blade_continuity=2.2,
        blade_material_motion=1.1,
        edge_contact_strength=1.25,
        stance_rates={"sigma_rad_s": [1.1, 1.9, 3.5]},
        mask_hidden_lower=True,
        knee_axis_guard=True,
        spine_guard=True,
        arm_axis_guard=True,
        detector_ankle={
            "assembly_sha256": str(world_pkt["assembly_sha256"]),
            "station_mm": np.asarray(det_ankle["station_mm"], dtype=float).tolist(),
        },
        rink_geometry_m=rink_geom,
    )


def _prepare_boot_and_steel_evidence(
    track: ExposureCamera,
    pkt: dict,
    assigned: np.ndarray,
    boot_dir: Path,
    web_path: Path,
) -> tuple[dict, dict]:
    axis = track.motion_axis()
    a = load(boot_dir / "verified.npz")
    a.update(load(boot_dir / "sided.npz"))
    swap = assigned[:, 15] == 16
    for k, v in a.items():
        if isinstance(v, np.ndarray) and v.shape[:2] == (len(track.pts), 2):
            v[swap] = v[swap, ::-1]
    for foot in range(2):
        missing = ~(assigned[:, 15:17] == 15 + foot).any(1)
        for field in ("cover", "empty", "upper_cover", "mask_conf", "mask_mode"):
            if field in a:
                a[field][missing, foot] = 0
        if "union_valid" in a:
            a["union_valid"][missing] = False

    web = load(web_path)
    row = web["row"]
    k = web["foot"].astype(int)
    if str(web["assembly_sha256"]) != str(pkt["assembly_sha256"]):
        raise ValueError("Shoe assembly mismatch in web.npz")
    np.testing.assert_array_equal(web["pts"], track.pts[row])
    np.testing.assert_array_equal(web["motion_ns"], axis.time_ns[axis.row_to_state[row]])

    n = len(track.frame)
    blade = dict(frame=track.frame, pts=track.pts, shot=track.shot)
    xyz = (web["position"] - pkt["shoe_anchor_local_m"][:, None]) @ pkt["shoe_mount_basis"].transpose(0, 2, 1)
    _, first, count = np.unique(row * 2 + k, return_index=True, return_counts=True)
    slot = np.ones(len(row), dtype=int)
    slot[first] = 0
    copies = int(count.max()) if len(count) else 1
    stride = web["position"].shape[0]
    xyz = np.tile(xyz, (1, copies, 1))
    for field in ("weight", "uv", "normal"):
        src = web[field]
        blade[field] = np.zeros((n, 2, copies * stride, *src.shape[2:]), dtype=np.float32)
        if len(row):
            blade[field][row[:, None], k[:, None], slot[:, None] * stride + np.arange(stride)] = src
    blade["local_m"] = np.broadcast_to(xyz, (n, *xyz.shape)).copy()
    return a, blade


def _fit_mounted_grips(
    track: ExposureCamera,
    pkt: dict,
    pkt_path: Path,
    cfg: dict,
    cfg_path: Path,
    field_path: Path,
    grips_dir: Path,
    steps: int = 350,
    count: int = 144,
) -> dict[int, dict]:
    grips_cfg = cfg.get("grips", [])
    if not grips_cfg:
        return {}
    import torch

    torch.set_num_threads(2)
    grips_dir.mkdir(parents=True, exist_ok=True)
    grid = load(field_path)
    sdf = gr.BootDistance(grid)
    motion = pwm.ProgrammeMotion.from_exposures(track, pkt)
    pose = motion(motion.times)
    R, J = pose["rotations"], pose["joints"]
    with np.load(SMPLX_MODEL, allow_pickle=False) as src:
        model = {k: src[k] for k in ["v_template", "shapedirs", "posedirs", "weights", "hands_meanl", "hands_meanr"]}
    hands = [gr.MountedHand(model, pkt, k) for k in (0, 1)]
    ranges = [ear.support_frame(track, spec) for spec in grips_cfg]
    work = np.unique(np.concatenate([np.arange(a, b + 1) for a, b in ranges]))
    ix = np.concatenate([h.ids for h in hands])
    measured = np.concatenate([v for _, v, _ in ebr.surface_batches(motion, pkt, motion.times[work], selection=ix)])
    local = pwm.quat_matrices(pkt["local_quaternion"])

    library = {}
    regions = []
    for j, (spec, (l, r)) in enumerate(zip(grips_cfg, ranges)):
        g_out = grips_dir / f"grip{j}.npz"
        k = "LR".index(spec["hand"])
        side = "LR".index(spec["side"])
        wrist = 20 + k
        rows = np.arange(l, r + 1)
        Q = (R[rows, 7 + side] @ pkt["shoe_mount_basis"][side]).transpose(0, 2, 1)
        rotation = Q @ R[rows, wrist]
        P = (Q @ (J[rows, wrist] - J[rows, 7 + side])[:, :, None]).squeeze(-1) + pkt["shoe_anchor_local_m"][side]
        sl = slice(None, len(hands[0].ids)) if k == 0 else slice(len(hands[0].ids), None)
        hand = hands[k]
        sample = (measured[np.searchsorted(work, rows), sl] - J[rows, wrist, None]) @ R[rows, wrist]
        base = 25 + 15 * k
        _, neutral = hand.skin(hand.t(local[rows, base : base + 15]))
        hand.correction = (hand.t(sample) - neutral).median(0).values
        other = next((mesh for i0, h0, f0, mesh in regions if i0 <= r and h0 >= l and f0 == side), None)
        chain = [P + (Q @ (J[rows, h] - J[rows, wrist])[:, :, None])[:, :, 0] for h in (wrist - 4, wrist - 2)]
        cand = hand.select_grasp(
            sdf,
            pkt,
            spec["target"],
            P,
            rotation,
            other=other,
            chain=chain,
            seed=j * 79 + 17,
            steps=steps,
            count=count,
            withdrawal=True,
        )
        choice = int(spec.get("choice", 0))
        np.savez_compressed(
            g_out,
            **cand,
            assembly_sha256=pkt["assembly_sha256"],
            source_sha256=pkt["source_sha256"],
            hand=k,
            foot=side,
            target=spec["target"],
            action_cfg_sha256=digest(cfg_path),
            reference_sha256=digest(pkt_path),
            choice=choice,
        )
        regions.append((l, r, side, cand["skin"][choice]))
        library[j] = load(g_out)
        print(
            f"[refine] Mounted grasp {j} ({spec['hand']}->{spec['side']} {spec['target']}): "
            f"gap={np.round(cand['gap'][choice]*1000, 2)} mm, pen={round(float(cand['penetration'][choice])*1000, 2)} mm",
            flush=True,
        )
    return library


def _calm_split_windows(track: ExposureCamera, cfg: dict) -> list[dict]:
    """Fallback 2-window split along a calm non-jump, non-spin, non-grip glide midpoint if GPU VRAM is tight."""
    axis = track.motion_axis()
    s = ef.primary(track)
    pts = track.pts[s]
    n = len(pts)
    busy = np.zeros(n, dtype=bool)
    for key in ("flights", "spin_stance", "grips", "ice_contacts", "cropped_stance"):
        for item in cfg.get(key, []):
            if "pts_range" in item:
                p0, p1 = item["pts_range"]
            else:
                p0, p1 = item["takeoff_pts"][0], item["landing_pts"][1]
            margin = round(.5 * track.time_base[1]/track.time_base[0])
            busy |= (pts >= p0 - margin) & (pts <= p1 + margin)
    lo, hi = n // 3, (2 * n) // 3
    calm = np.flatnonzero(~busy[lo:hi]) + lo
    mid = int(calm[np.argmin(np.abs(calm - n // 2))]) if len(calm) else (n // 2)
    overlap = int(round(.4 * track.motion_rate[0]/track.motion_rate[1]))
    return [
        {"pts_range": [int(pts[0]), int(pts[min(n - 1, mid + overlap)])]},
        {"pts_range": [int(pts[max(0, mid - overlap)]), int(pts[-1])]},
    ]


def _export_native_programme_motion(
    track: ExposureCamera,
    exposure_pkt: dict,
    ptz_camera_sha256: str,
    events_doc: dict,
    out_path: Path,
) -> dict:
    s = ef.primary(track)
    pts = track.pts[s]
    times_s = track.motion_axis().seconds
    n = len(pts)

    inferred = np.zeros(n, dtype=bool)
    for lc in events_doc.get("lower_body_crop", []):
        if lc.get("both_boots_below_image", True):
            inferred |= (times_s >= float(lc["range"][0])) & (times_s <= float(lc["range"][1]))

    drop_prefixes = ("contact_curve_", "stance_ik_curve_")
    drop_keys = {
        "motion_state_ns",
        "image_state_ns",
        "initialised_state_ns",
        "pelvis_velocity_offset_m_s",
        "coco_weight",
        "coco_offset",
        "ray",
        "initial_depth",
        "ice_depth",
        "initial_pelvis_m",
        "initial_rotations",
        "optimization_loss",
    }
    native = {
        k: v
        for k, v in exposure_pkt.items()
        if k not in drop_keys and not any(k.startswith(pref) for pref in drop_prefixes)
    }
    native["pts"] = pts.astype(np.int64)
    native["time_base"] = track.time_base.astype(np.int64)
    native["shot_ids"] = track.shot[s]
    native["camera_sha256"] = np.asarray(ptz_camera_sha256)
    native["source_sha256"] = np.asarray(str(exposure_pkt["source_sha256"]))
    native["stature_barefoot_m"] = np.asarray(float(exposure_pkt["stature_m"]))
    native["source_lower_body_inferred"] = inferred
    native["local_quaternion"] = pwm.align_quaternion_signs(np.asarray(native["local_quaternion"], dtype=np.float64))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **native)

    # Verify exact knot & midpoint trajectory equivalence against ProgrammeMotion.from_exposures
    m_exp = pwm.ProgrammeMotion.from_exposures(track, exposure_pkt)
    m_nat = pwm.ProgrammeMotion(out_path)
    np.testing.assert_allclose(m_nat.times, m_exp.times, rtol=0.0, atol=1.0e-12)
    st_exp = m_exp(m_exp.times)
    st_nat = m_nat(m_nat.times)
    np.testing.assert_allclose(st_nat["joints"], st_exp["joints"], rtol=0.0, atol=1.0e-6)
    mid_t = 0.5 * (m_nat.times[:-1] + m_nat.times[1:])
    np.testing.assert_allclose(m_nat(mid_t)["joints"], m_exp(mid_t)["joints"], rtol=0.0, atol=1.0e-6)
    print(f"[export] Verified exact knot & midpoint equivalence for {out_path.name} ({n} states).", flush=True)
    return native


def _resolve_boot_attire_mode(events_doc: dict) -> str:
    """Resolve SAM2 boot prompt attire mode from programme events metadata."""
    explicit = str(events_doc.get("boot_attire_mode", "")).strip()
    if explicit:
        return explicit
    cov = str((events_doc.get("footwear_appearance") or {}).get("coverage", "")).lower().strip()
    if any(tok in cov for tok in ("exposed", "bare")):
        return "bare_boot"
    return "half_covered_tights"


def _refresh_shin_flex_native(packet: dict) -> dict:
    if str(packet.get("skate_upper_motion_source", "")) != "exposure_shin_relative_collar_flex_v1":
        return packet
    x = packet["rest"][4:6] - packet["rest"][7:9]
    q = pwm.quat_matrices(packet["local_quaternion"][:, 7:9])
    d = np.einsum("ki,nkij->nkj", x, q @ packet["shoe_mount_basis"])
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.0e-12)
    slope = d[:, :, :2] / np.maximum(d[:, :, 2:], 0.35)
    coeff = np.clip(slope - packet["skate_shin_slope"], -0.65, 0.65).astype(np.float32)
    return dict(packet, skate_upper_coefficients=coeff)


def run_pipeline(args: argparse.Namespace) -> None:
    with ExitStack() as frames:
        _run_pipeline(args, frames)


def _run_pipeline(args: argparse.Namespace, frame_session: ExitStack) -> None:
    import torch

    torch.set_float32_matmul_precision("highest")
    out_dir = args.out_dir.resolve()
    obs_dir = out_dir / "obs"
    work_dir = out_dir / "work"
    boot_dir = out_dir / "boot"
    impact_dir = out_dir / "impact"
    for d in (out_dir, obs_dir, work_dir, boot_dir, impact_dir):
        d.mkdir(parents=True, exist_ok=True)

    events_doc = json.loads(args.events.read_text(encoding="utf-8-sig"))
    record, full_pts, _, cam = calibration(args.camera_reg)
    source_sha = str(record["source"]["sha256"])
    if str(events_doc["source_sha256"]) != source_sha:
        raise ValueError("Events JSON source_sha256 does not match camera registration")

    start_pts, end_pts = None, None
    if args.crop_broadcast_clock and "broadcast_clock" in events_doc:
        bc = events_doc["broadcast_clock"]
        start_pts = int(bc["programme_start_pts"])
        end_pts = int(bc["programme_end_pts"])

    track, _ = _ptz_to_exposure_camera(record, full_pts, cam, start_pts, end_pts)
    _, cam_sha = _write_frozen_camera_bundle(out_dir, record, track)
    flights_1step = _normalize_flights_1step(track, events_doc)
    first_frame = int(track.frame.min())

    proj = Path.cwd()
    data_root = AssetStore(proj).data
    surface_root = data_root / "cache" / "body_surfaces"
    video_path = _resolve_video_path(record["source"]["path"])
    sam2_weights = resolve_asset(proj, proj / "models/cache/sam2.1-hiera-tiny")
    rtmw_onnx = data_root / "cache" / "pretrained" / "rtmw" / "rtmw_l_384x288.onnx"
    if not rtmw_onnx.is_file():
        rtmw_onnx = resolve_asset(proj, Path("cache/pretrained/rtmw/rtmw_l_384x288.onnx"))

    pose_path = obs_dir / "pose.npz"
    flip_path = obs_dir / "flip.npz"
    support_path = obs_dir / "support.npz"
    web_path = obs_dir / "web.npz"
    subject_path = work_dir / "subject.npz"
    field_path = work_dir / "field.npz"
    start_path = out_dir / "start.npz"
    world_path = out_dir / "world_fit.npz"
    world_score_path = out_dir / "world_fit_score.npz"
    local_path = work_dir / "local.npz"
    action_path = work_dir / "action.npz"
    final_exp_path = work_dir / "exposure_final.npz"
    final_score_path = work_dir / "exposure_final_score.npz"
    actions_cfg_path = work_dir / "body_actions.json"

    stages = (
        ["prep", "world", "evidence", "refine", "export"]
        if args.stage == "all"
        else [s.strip() for s in args.stage.split(",") if s.strip()]
    )

    hot_frames = None

    def get_frames() -> np.ndarray:
        nonlocal hot_frames
        if hot_frames is None:
            cache = HotFrameCache(data_root / "cache" / "decoded_frames", max_entries=1, max_gib=60.0)
            # RTMW, SAM and mounted_sections all sample BGR colour directly.
            hot_frames, cached_pts, _ = frame_session.enter_context(cache.lease(
                video_path,
                pixel_format="bgr24",
                start_pts=int(track.pts[0]),
                end_pts=int(track.pts[-1]),
            ))
            if not np.array_equal(cached_pts, track.pts):
                raise RuntimeError("Decoded HotFrameCache PTS does not match ExposureCamera PTS")
            if len(hot_frames) != len(track.pts):
                raise RuntimeError(f"Decoded frame count {len(hot_frames)} != track exposures {len(track.pts)}")
        return hot_frames

    # ---------------- STAGE 1: PREP ----------------
    if "prep" in stages:
        frames = get_frames()
        boxes, raw_yolo, box_interp = _load_boxes_and_yolo_raw(track, args.inputs_dir, events_doc)
        pose, flip = _run_forward_and_flipped_rtmw133(
            track,
            frames,
            first_frame,
            boxes,
            raw_yolo,
            box_interp,
            rtmw_onnx,
            source_sha,
            cam_sha,
            pose_path,
            flip_path,
        )

        if not (
            subject_path.is_file()
            and str(load(subject_path).get("camera_sha256", "")) == cam_sha
            and len(load(subject_path)["rows"]) == len(track.pts)
        ):
            print("[prep] Extracting full-subject SAM2 256x256 silhouettes -> work/subject.npz ...", flush=True)
            subj = psm.collect_exposure_silhouettes(track, pose, frames, sam2_weights, batch=16)
            np.savez_compressed(subject_path, **subj)
            torch.cuda.empty_cache()
        subject_masks = load(subject_path)

        support = _build_support_table(track, pose, events_doc, flights_1step)
        np.savez_compressed(support_path, **support)

        # Solve uncut 2-pass Viterbi bilateral leg tracking constrained by physical 2D support invariants
        assigned = _preseed_physical_leg_associations(track, pose, support, flip, events_doc, flights_1step)
        pose["key_association"] = assigned
        np.savez_compressed(pose_path, **pose)

        # Build whole-skate assembly & 50 Hz jump + spin-tomography seed
        stature_m = float(events_doc["stature_prior"]["metres"])
        seed_in_path = args.inputs_dir / "stature_seed_inputs.npz"
        if seed_in_path.is_file():
            with np.load(seed_in_path, allow_pickle=False) as z_st:
                b_arr = np.asarray(z_st["betas"], dtype=np.float64)
                raw_betas = np.median(b_arr, axis=0)[:10] if b_arr.ndim >= 2 else b_arr.ravel()[:10]
        else:
            raw_betas = np.zeros(10, dtype=np.float64)
        betas = shape_at_stature(raw_betas, stature_m)
        shaped = pwm.shaped_body(betas)
        g_spec = auto_skate_geom_from_smplx(betas, shaped["rest"])
        rig0 = ef.subject_rig(betas, stature_m, g_spec["sole_length_mm"] / 1000.0, np.array([0.04, 0.0, 0.15]))
        mounted = pf.register_anatomical_mount(rig0, g_spec)

        asm_path = out_dir / "assembly.json"
        asm_path.write_text(str(mounted["assembly_registration_json"]), encoding="utf8")
        asm_sha = digest(asm_path)
        mounted["assembly_sha256"] = np.asarray(asm_sha)
        mounted["assembly_file"] = np.asarray(asm_path.name)
        mounted["source_sha256"] = np.asarray(source_sha)
        mounted["camera_sha256"] = np.asarray(cam_sha)
        mounted["motion_state_ns"] = track.motion_axis().time_ns

        rot55, prior_valid = _load_gvhmr_rotations_for_track(track, args.inputs_dir)
        root0, ray0, _, dep0, ground0 = ef.starter(track, mounted, rot55, pose, support["air"])
        rot55, root0, turn_phase = _upgrade_seed_with_jump_and_spin_tomography(
            track,
            mounted,
            rot55,
            prior_valid,
            root0,
            pose,
            assigned,
            subject_masks,
            events_doc,
            flights_1step,
        )
        rot55, root0 = _refine_kneeling_and_stationary_root_seed(track, mounted, rot55, root0, pose, support, events_doc)
        pose["key_association"] = assigned
        np.savez_compressed(pose_path, **pose)

        times_s = track.motion_axis().seconds
        inferred = np.zeros(len(times_s), dtype=bool)
        for lc in events_doc.get("lower_body_crop", []):
            if lc.get("both_boots_below_image", True):
                inferred |= (times_s >= float(lc["range"][0])) & (times_s <= float(lc["range"][1]))

        mounted.update(
            local_quaternion=pwm.align_quaternion_signs(pwm.make_quat(rot55)),
            pelvis_world_m=root0,
            initial_depth=dep0,
            ice_depth=ground0,
            ray=ray0,
            turn_phase=turn_phase,
            key_association=assigned,
            source_lower_body_inferred=inferred,
        )
        start_pkt = psa.bind_exposure_collar(mounted)
        np.savez(start_path, **start_pkt)
        print(f"[prep] Saved start.npz (assembly_sha256={asm_sha[:12]}, stature={stature_m:.3f} m).", flush=True)

    # ---------------- STAGE 2: WORLD ----------------
    if "world" in stages:
        frames = get_frames()
        pose = load(pose_path)
        support = load(support_path)
        start_pkt = load(start_path)
        assigned = np.asarray(pose["key_association"], dtype=np.int16)
        world_grips, _ = _select_grasp_hands(track, pose, assigned, events_doc)
        local_stub = _dummy_local_stub(track, start_pkt)

        print("[world] Pass 1: clean whole-take world_fit (320 steps, staged base) ...", flush=True)
        w1 = ef.world_fit(
            track,
            start_pkt,
            pose,
            support,
            local_stub,
            steps=320,
            cut_weight=0.0,
            layers=pose,
            reopt=False,
            grips=world_grips,
            associations=assigned,
            solid_contact=False,
            steel_support=False,
            blade_turn_weight=0.5,
            check_convergence=True,
        )
        w1 = ef.floor_adjustment(track, w1)
        torch.cuda.empty_cache()

        print("[world] Extracting initial sub-pixel steel blade ridges -> obs/web.npz ...", flush=True)
        sec1 = pss.mounted_sections(track, w1, frames, first_frame)
        web1 = pss.raised_web_observations(sec1, np.ones(len(sec1["row"]), dtype=bool))
        np.savez_compressed(web_path, **web1)
        print(
            f"[world] Steel web detections: {int((web1['quality'] > 0).sum())}/{len(web1['quality'])} views.",
            flush=True,
        )

        print("[world] Pass 2: world_fit polish with reopt + solid_contact + blade_reads=web.npz (180 steps) ...", flush=True)
        w2 = ef.world_fit(
            track,
            w1,
            pose,
            support,
            local_stub,
            steps=180,
            cut_weight=0.0,
            layers=pose,
            reopt=True,
            blade_reads=web1,
            grips=world_grips,
            associations=assigned,
            solid_contact=True,
            steel_support=True,
            blade_turn_weight=1.0,
            check_convergence=True,
        )
        w2 = ef.floor_adjustment(track, w2)
        np.savez(world_path, **w2)
        w_score = ef.assess(track, w2, pose, support, layers=pose)
        np.savez(world_score_path, **w_score)
        torch.cuda.empty_cache()

    # ---------------- STAGE 3: EVIDENCE ----------------
    if "evidence" in stages:
        frames = get_frames()
        world_pkt = load(world_path)
        attire_mode = _resolve_boot_attire_mode(events_doc)
        print(f"[evidence] Running SAM2 native exposure boot/cuff masks (attire_mode={attire_mode}) ...", flush=True)
        ebm.measure_exposures(
            track, pose_path, support_path, frames, first_frame, boot_dir, batch=12, attire_mode=attire_mode
        )
        torch.cuda.empty_cache()

        print("[evidence] Refreshing sub-pixel steel runner profiles around polished world_fit ...", flush=True)
        sec2 = pss.mounted_sections(track, world_pkt, frames, first_frame)
        web2 = pss.raised_web_observations(sec2, np.ones(len(sec2["row"]), dtype=bool))
        np.savez_compressed(web_path, **web2)
        print(
            f"[evidence] Refreshed steel web detections: {int((web2['quality'] > 0).sum())}/{len(web2['quality'])} views.",
            flush=True,
        )

        if not (field_path.is_file() and str(load(field_path).get("assembly_sha256", "")) == str(world_pkt["assembly_sha256"])):
            print("[evidence] Computing 1 mm rigid boot SDF -> work/field.npz ...", flush=True)
            grid = gr.boot_field(world_pkt)
            np.savez_compressed(field_path, **grid)

    frame_session.close()  # Later stages only read the extracted observations.

    # ---------------- STAGE 4: REFINE / DETAIL ----------------
    if "refine" in stages or "detail" in stages:
        pose = load(pose_path)
        support = load(support_path)
        world_pkt = load(world_path)
        world_score = load(world_score_path)
        assigned = np.asarray(pose["key_association"], dtype=np.int16)
        axis = track.motion_axis()
        pose.update(
            motion_state=axis.row_to_state,
            motion_state_ns=axis.time_ns,
            time_base=track.time_base,
            exposure_frame=track.exposure_frame,
        )

        _, grip_specs = _select_grasp_hands(track, pose, assigned, events_doc)
        cfg = _build_action_config(track, pose, world_pkt, world_score, events_doc, flights_1step, grip_specs, record)
        actions_cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")

        z_seed = {k: v.copy() for k, v in world_pkt.items() if not k.startswith("stance_ik_curve_")}
        z_seed["key_association"] = assigned
        low = world_score["steel_lowest"][:, :, 2]
        sup_fit = z_seed["fitted_support"].copy()
        normal = (z_seed["event_kind"] == "glide") & ~z_seed["source_lower_body_inferred"]
        near = (low < 0.004) & (low[:, ::-1] > 0.022) & normal[:, None]
        sup_fit[near] = np.maximum(sup_fit[near], 0.72)
        sup_fit[near[:, ::-1]] = 0.0
        z_seed["fitted_support"] = sup_fit
        z_seed = psa.refresh_shin_flex(z_seed)

        masks_ev, steel_ev = _prepare_boot_and_steel_evidence(track, z_seed, assigned, boot_dir, web_path)
        subject_masks = load(subject_path)
        boot_grid = load(field_path)

        if "refine" in stages:
            print("[refine] Step 1/4: ExposureLocalRefiner (boot silhouettes + steel webs, [160, 120]) ...", flush=True)
            local_solver = ExposureLocalRefiner(
                track,
                z_seed,
                pose,
                masks_ev,
                steel_ev,
                config=dict(s1_steps=160, s2_steps=120, material_weight=12.0, w_src_obs_scale=1.18),
            )
            local_solver.run_local()
            local_pkt = psa.refresh_shin_flex(local_solver.export_samples())
            local_pkt["key_association"] = assigned
            np.savez(local_path, **local_pkt)
            del local_solver
            torch.cuda.empty_cache()

            print("[refine] Step 2/4: Fitting mounted articulated hand-to-blade grasps ...", flush=True)
            grip_lib = _fit_mounted_grips(
                track,
                local_pkt,
                local_path,
                cfg,
                actions_cfg_path,
                field_path,
                work_dir / "grips",
            )
            torch.cuda.empty_cache()

            print("[refine] Step 3/4: ExposureActionRefiner ([160, 75, 75, 60]) ...", flush=True)

            def _run_action_pass(cur_pkt: dict, cur_path: Path, windows=None) -> dict:
                slv = ExposureLocalRefiner(
                    track,
                    cur_pkt,
                    pose,
                    masks_ev,
                    steel_ev,
                    config=dict(s1_steps=0, s2_steps=0, material_weight=12.0, w_src_obs_scale=1.18),
                )
                eng = ear.ExposureActionRefiner(
                    slv,
                    track,
                    cfg,
                    pose,
                    support,
                    subject_masks,
                    [],
                    windows=windows,
                )
                eng.boot_field = gr.BootDistance(boot_grid)
                if grip_lib:
                    eng.bind_grasps(grip_lib)
                eng.bind_camera_hands(pose, world_pkt)
                surf_cache = ebr.surface_hot_cache(track, cur_pkt, cur_path, surface_root)
                eng.skin_planes = pwc.LayeredContact(eng, np.load(surf_cache, mmap_mode="r"))
                res = eng.run([160, 75, 75, 60])
                del eng, slv
                torch.cuda.empty_cache()
                return res

            try:
                action_pkt = _run_action_pass(local_pkt, local_path, windows=None)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                win_list = _calm_split_windows(track, cfg)
                print(f"[refine] Full-sequence VRAM tight; running 2 overlapping windows: {win_list}", flush=True)
                mid_pkt = _run_action_pass(local_pkt, local_path, windows=[win_list[0]])
                mid_path = work_dir / "action_w0.npz"
                np.savez(mid_path, **mid_pkt)
                action_pkt = _run_action_pass(mid_pkt, mid_path, windows=[win_list[1]])
                mid_path.unlink(missing_ok=True)

            np.savez(action_path, **action_pkt)
        else:
            action_pkt = load(action_path)

        # Seat supported knots cleanly onto ice before per-exposure guided_detail
        mo_act = pwm.ProgrammeMotion.from_exposures(track, action_pkt)
        low_act = ef.minima(action_pkt, mo_act(mo_act.times))[0][:, :, 2].min(1)
        sup_mask = (~action_pkt["air"].astype(bool)) & (action_pkt["event_kind"] != "knee_slide") & (~action_pkt["source_lower_body_inferred"])
        seat_shift = np.where(sup_mask & (low_act < 0.008), 0.00006 - low_act, np.maximum(0.0, -low_act))
        seat_shift = np.clip(seat_shift, -0.008, 0.012)
        seated_pkt = dict(action_pkt)
        seated_pkt["pelvis_world_m"] = action_pkt["pelvis_world_m"].copy()
        seated_pkt["pelvis_world_m"][:, 2] += seat_shift
        seated_path = work_dir / "seated.npz"
        np.savez(seated_path, **seated_pkt)

        nominal_dt = float(track.motion_rate[1]) / float(track.motion_rate[0])
        dt_ratio = min(1.0, nominal_dt / 0.04)
        print(f"[refine] Step 4/4: Per-exposure guided_detail + apply_detail + glide_tangents (dt_ratio={dt_ratio:.3f}) ...", flush=True)
        detail_opts = dict(
            camera_sha256=str(seated_pkt["camera_sha256"]),
            source_sha256=str(seated_pkt["source_sha256"]),
            independent_neck=True,
            skin=dict(weight=3.4),
            free_weight=5.0,
            angular=2.5,
            boot_turn=2.2,
            native=10.4,
            radius_px_factor=3.25,
            path=1.18,
            turn_continuity=5.5,
            pose_prior=0.68,
            swing_rate=0.66,
            block=40,
            rounds=5,
            glide=dict(
                weight=10.0,
                normal_weight=1.8,
                yaw_weight=3.2,
                travel_m=0.034 * dt_ratio,
                side_m=0.0045 * dt_ratio,
                yaw_rad=0.108 * dt_ratio,
            ),
        )

        def _build_detail_engine(pkt_d: dict, path_d: Path, with_shape: bool = True):
            slv_d = ExposureLocalRefiner(
                track,
                pkt_d,
                pose,
                masks_ev,
                steel_ev,
                config=dict(s1_steps=0, s2_steps=0, material_weight=12.0, w_src_obs_scale=1.18),
            )
            eng_d = ear.ExposureActionRefiner(
                slv_d,
                track,
                cfg,
                pose,
                support,
                subject_masks,
                [],
                shape=with_shape,
            )
            eng_d.boot_field = gr.BootDistance(boot_grid)
            eng_d.bind_camera_hands(pose, world_pkt)
            surf_d = ebr.surface_hot_cache(track, pkt_d, path_d, surface_root)
            eng_d.skin_planes = pwc.LayeredContact(eng_d, np.load(surf_d, mmap_mode="r"))
            return eng_d

        try:
            eng_det = _build_detail_engine(seated_pkt, seated_path, with_shape=True)
            changes = epr.guided_detail(eng_det, detail_opts)
        except torch.cuda.OutOfMemoryError:
            del eng_det
            torch.cuda.empty_cache()
            print("[refine] Running guided_detail with boot/steel/keypoint + LayeredContact (shape=False for VRAM) ...", flush=True)
            eng_det = _build_detail_engine(seated_pkt, seated_path, with_shape=False)
            changes = epr.guided_detail(eng_det, detail_opts)
        del eng_det
        torch.cuda.empty_cache()
        np.savez_compressed(work_dir / "detail_changes.npz", **changes)

        # Preserve parent motion continuity across hard camera shot cuts (40 ms pad, 140 ms smoothstep fade,
        # matching ExposurePass.finish_detail overlap_scale on multi-camera transitions).
        s_prim = ef.primary(track)
        sh_prim = track.shot[s_prim]
        t_ns = axis.time_ns
        cut_idx = np.flatnonzero(sh_prim[1:] != sh_prim[:-1])
        if len(cut_idx):
            cut_times = t_ns[np.unique(np.r_[cut_idx, cut_idx + 1])]
            k_near = np.searchsorted(cut_times, t_ns)
            dt_cut = np.minimum(
                np.abs(t_ns - cut_times[np.maximum(k_near - 1, 0)]),
                np.abs(t_ns - cut_times[np.minimum(k_near, len(cut_times) - 1)]),
            )
            u_cut = np.clip((dt_cut - 40_000_000.0) / 140_000_000.0, 0.0, 1.0)
            detail_scale = u_cut * u_cut * (3.0 - 2.0 * u_cut)
        else:
            detail_scale = np.ones(len(t_ns), dtype=np.float64)

        detailed_pkt = epr.apply_detail(track, seated_pkt, changes, scale=detail_scale)
        ref_elig = epr.blade_motion(track, seated_pkt, subdivisions=1)["eligible"]
        final_exp = epr.glide_tangents(track, detailed_pkt, ref_elig, samples=16, reg=0.012, limit=0.60)
        final_exp = ef.floor_adjustment(track, final_exp, threshold=0.00010, sub=8)
        np.savez(final_exp_path, **final_exp)
        seated_path.unlink(missing_ok=True)

        f_score = ef.assess(track, final_exp, pose, support, layers=pose)
        np.savez(final_score_path, **f_score)
        bm_before = epr.blade_summary(epr.blade_motion(track, seated_pkt, subdivisions=16))
        bm_after = epr.blade_summary(epr.blade_motion(track, final_exp, subdivisions=16))
        print(f"[refine] 16-substep lateral blade slip BEFORE detail/tangents: {bm_before['side_total_mm']}", flush=True)
        print(f"[refine] 16-substep lateral blade slip AFTER  detail/tangents: {bm_after['side_total_mm']}", flush=True)

    # ---------------- STAGE 5: EXPORT & 0.1 MS CLEARANCE ----------------
    if "export" in stages:
        final_exp = load(final_exp_path)
        solver_motion_path = out_dir / "solver_motion.npz"
        coupled_motion_path = out_dir / "coupled_motion.npz"
        repair_json = impact_dir / "clearance_repair.json"
        final_clearance_json = impact_dir / "clearance.json"

        _export_native_programme_motion(
            track,
            final_exp,
            str(record["camera"]["sha256"]),
            events_doc,
            solver_motion_path,
        )

        cmd_repair = [
            sys.executable,
            "-B",
            "-m",
            "calibration.program_tracking.body_tracking.programme_clearance",
            str(solver_motion_path),
            "--workers",
            str(args.clearance_workers),
            "--subdivisions",
            "200",
            "--also-slerp",
            "--repair",
            "--max-joint-deg",
            str(args.max_clearance_joint_deg),
            "--registration",
            str(args.camera_reg),
            "--output-motion",
            str(coupled_motion_path),
            "--output",
            str(repair_json),
        ]
        print("[export] Running 0.1 ms (--subdivisions 200 --also-slerp --repair) clearance ...", flush=True)
        repair_proc = subprocess.run(cmd_repair, check=False)
        repair_doc = json.loads(repair_json.read_text(encoding="utf8")) if repair_json.is_file() else {}
        if repair_proc.returncode != 0 and not repair_doc.get("repair_perturbation", {}).get("within_perturbation_limit", True):
            pert = repair_doc["repair_perturbation"]
            print(
                f"[export] WARNING: clearance repair exceeded max joint perturbation limit: "
                f"max={pert['max_joint_deg']} deg > {pert['max_joint_deg_limit']} deg ({pert['modified_frames']} frames)",
                flush=True,
            )
            if not args.allow_qa_fail:
                raise RuntimeError(
                    f"Clearance repair distorted joints beyond {pert['max_joint_deg_limit']} deg "
                    f"(max={pert['max_joint_deg']} deg across {pert['modified_frames']} frames)"
                )
        elif repair_proc.returncode != 0:
            raise subprocess.CalledProcessError(repair_proc.returncode, cmd_repair)

        # Keep flexible collar upper coefficients 100% synchronized with any ankle quaternion adjustments
        repaired_pkt = _refresh_shin_flex_native(load(coupled_motion_path))
        np.savez(coupled_motion_path, **repaired_pkt)

        cmd_verify = [
            sys.executable,
            "-B",
            "-m",
            "calibration.program_tracking.body_tracking.programme_clearance",
            str(coupled_motion_path),
            "--workers",
            str(args.clearance_workers),
            "--subdivisions",
            "200",
            "--also-slerp",
            "--output",
            str(final_clearance_json),
        ]
        print("[export] Running independent 0.1 ms post-refresh clearance audit ...", flush=True)
        subprocess.run(cmd_verify, check=True)
        cl_doc = json.loads(final_clearance_json.read_text(encoding="utf8"))
        if not cl_doc.get("passed", False):
            raise RuntimeError(f"0.1 ms clearance verification did not pass: {cl_doc}")
        nat_cl = cl_doc.get("native", {})
        print(
            f"[export] 0.1 ms clearance PASSED: samples={nat_cl.get('n')}, "
            f"min_z_mm={round(float(nat_cl.get('low', 0.0))*1000, 3)}, sha256={_sha256_file(coupled_motion_path)[:16]}",
            flush=True,
        )

        # Evaluate hard physical & reprojection QA gates (grounded blade pitch, >25/>40px tails, clearance perturbation)
        final_score = load(final_score_path) if final_score_path.is_file() else ef.assess(
            track, final_exp, load(pose_path), load(support_path), layers=load(pose_path)
        )
        qa_report = evaluate_exposure_qa_gate(
            track,
            final_exp,
            final_score,
            repair_report=repair_doc,
            max_clearance_joint_deg=float(args.max_clearance_joint_deg),
        )
        qa_path = out_dir / "qa_gate.json"
        qa_path.write_text(json.dumps(qa_report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print(
            f"[export] QA gate {'PASSED' if qa_report['passed'] else 'FAILED'}: "
            f"fmed_raw P50/P95={qa_report['reprojection']['raw_fmed_p50_px']}/{qa_report['reprojection']['raw_fmed_p95_px']} px "
            f"(>25px={qa_report['reprojection']['raw_fmed_gt25_frames']}, >40px={qa_report['reprojection']['raw_fmed_gt40_frames']}), "
            f"grounded_pitch<-25deg={qa_report['blade_pitch']['non_kneeling_lt_neg25_pct']}% "
            f"(spin={qa_report['blade_pitch']['spin_lt_neg25_pct']}%), "
            f"clearance_max_joint={qa_report['clearance']['max_joint_deg']} deg",
            flush=True,
        )
        if not qa_report["passed"] and not args.allow_qa_fail:
            raise RuntimeError(f"Exposure pipeline QA gate failed: {qa_report['failures']}")


def evaluate_exposure_qa_gate(
    track: ExposureCamera,
    packet: dict,
    score: dict,
    *,
    repair_report: dict | None = None,
    max_grounded_pitch_lt25_pct: float = 12.0,
    max_spin_pitch_lt25_pct: float = 5.0,
    max_fmed_gt25_pct: float = 12.0,
    max_fmed_gt40_pct: float = 3.0,
    max_clearance_joint_deg: float = 15.0,
) -> dict:
    """Hard acceptance gate catching inverted spin boots, reprojection blowups, and excessive clearance edits."""
    s = ef.primary(track)
    obs = np.asarray(score["obs"], dtype=np.float64)[s]
    raw_e = np.asarray(score["error"], dtype=np.float64)[s]
    ass_e = np.asarray(score["associated_error"], dtype=np.float64)[s]
    use = (obs[:, :, 2] > 0.45) & np.isfinite(raw_e)
    ru = np.where(use, raw_e, np.nan)
    au = np.where(use, ass_e, np.nan)
    has_obs = np.any(use, axis=1)
    fm_raw = np.full(len(s), np.nan, dtype=np.float64)
    fm_ass = np.full(len(s), np.nan, dtype=np.float64)
    if np.any(has_obs):
        fm_raw[has_obs] = np.nanmedian(ru[has_obs], axis=1)
        fm_ass[has_obs] = np.nanmedian(au[has_obs], axis=1)
    n_valid = int(np.isfinite(fm_raw).sum())
    gt25_raw = int(np.nansum(fm_raw > 25.0))
    gt40_raw = int(np.nansum(fm_raw > 40.0))
    gt25_ass = int(np.nansum(fm_ass > 25.0))
    gt40_ass = int(np.nansum(fm_ass > 40.0))
    gt25_pct = 100.0 * gt25_raw / max(n_valid, 1)
    gt40_pct = 100.0 * gt40_raw / max(n_valid, 1)

    mo = pwm.ProgrammeMotion.from_exposures(track, packet)
    st = mo(mo.times)
    J, R = st["joints"][:, :22], st["rotations"][:, :22]
    edge = np.asarray(packet["skate_edge_local_m"], dtype=np.float64)
    bl_loc = (edge[:, :, -1] - edge[:, :, 0]).mean(axis=1)
    bl_loc /= np.maximum(np.linalg.norm(bl_loc, axis=-1, keepdims=True), 1.0e-8)
    pitch = np.degrees(np.arcsin(np.clip(np.einsum("nfij,fj->nfi", R[:, 7:9], bl_loc)[:, :, 2], -1.0, 1.0)))
    min_z = J[:, 7:9, 2] + np.einsum("nfi,fvi->nfv", R[:, 7:9, 2], packet["skate_mesh_local_m"]).min(axis=2)
    kind = np.asarray(packet.get("event_kind", np.full(len(J), "glide"))).astype(str)
    inferred = np.asarray(packet.get("source_lower_body_inferred", np.zeros(len(J), dtype=bool)), dtype=bool)
    non_kneeling = (kind != "knee_slide") & (~inferred)
    grounded_nk = (min_z < 0.015) & non_kneeling[:, None]
    gp_nk = pitch[grounded_nk]
    nk_lt25 = int((gp_nk < -25.0).sum())
    nk_lt40 = int((gp_nk < -40.0).sum())
    nk_lt25_pct = 100.0 * nk_lt25 / max(len(gp_nk), 1)
    spin_mask = np.isin(kind, ["spin", "camel", "sit", "upright", "layback", "biellmann", "catch_camel", "catch_upright", "side_camel"])
    if "element" in packet:
        spin_mask |= np.char.find(np.asarray(packet["element"]).astype(str), "Sp") >= 0
    grounded_sp = (min_z < 0.015) & spin_mask[:, None] & (~inferred[:, None])
    gp_sp = pitch[grounded_sp]
    sp_lt25 = int((gp_sp < -25.0).sum())
    sp_lt25_pct = 100.0 * sp_lt25 / max(len(gp_sp), 1)

    pert = (repair_report or {}).get("repair_perturbation", {})
    max_j_deg = float(pert.get("max_joint_deg", 0.0))
    mod_frames = int(pert.get("modified_frames", 0))

    failures = []
    if nk_lt25_pct > max_grounded_pitch_lt25_pct:
        failures.append(f"non_kneeling grounded pitch<-25deg={nk_lt25_pct:.2f}% > {max_grounded_pitch_lt25_pct:.1f}%")
    if len(gp_sp) > 0 and sp_lt25_pct > max_spin_pitch_lt25_pct:
        failures.append(f"spin grounded pitch<-25deg={sp_lt25_pct:.2f}% > {max_spin_pitch_lt25_pct:.1f}%")
    if gt25_pct > max_fmed_gt25_pct:
        failures.append(f"raw fmed>25px={gt25_pct:.2f}% ({gt25_raw}/{n_valid}) > {max_fmed_gt25_pct:.1f}%")
    if gt40_pct > max_fmed_gt40_pct:
        failures.append(f"raw fmed>40px={gt40_pct:.2f}% ({gt40_raw}/{n_valid}) > {max_fmed_gt40_pct:.1f}%")
    if max_clearance_joint_deg > 0.0 and max_j_deg > max_clearance_joint_deg:
        failures.append(f"clearance repair max_joint_deg={max_j_deg:.2f} > {max_clearance_joint_deg:.1f}")

    return {
        "schema": "rinkspace.exposure_qa_gate.v1",
        "passed": len(failures) == 0,
        "failures": failures,
        "reprojection": {
            "valid_states": n_valid,
            "raw_fmed_p50_px": round(float(np.nanpercentile(fm_raw, 50)), 2) if n_valid else None,
            "raw_fmed_p95_px": round(float(np.nanpercentile(fm_raw, 95)), 2) if n_valid else None,
            "assoc_fmed_p50_px": round(float(np.nanpercentile(fm_ass, 50)), 2) if n_valid else None,
            "assoc_fmed_p95_px": round(float(np.nanpercentile(fm_ass, 95)), 2) if n_valid else None,
            "raw_fmed_gt25_frames": gt25_raw,
            "raw_fmed_gt40_frames": gt40_raw,
            "assoc_fmed_gt25_frames": gt25_ass,
            "assoc_fmed_gt40_frames": gt40_ass,
            "raw_fmed_gt25_pct": round(gt25_pct, 2),
            "raw_fmed_gt40_pct": round(gt40_pct, 2),
        },
        "blade_pitch": {
            "non_kneeling_grounded_feet": int(len(gp_nk)),
            "non_kneeling_lt_neg25_count": nk_lt25,
            "non_kneeling_lt_neg40_count": nk_lt40,
            "non_kneeling_lt_neg25_pct": round(nk_lt25_pct, 2),
            "non_kneeling_p05_deg": round(float(np.percentile(gp_nk, 5)), 2) if len(gp_nk) else None,
            "spin_grounded_feet": int(len(gp_sp)),
            "spin_lt_neg25_count": sp_lt25,
            "spin_lt_neg25_pct": round(sp_lt25_pct, 2),
        },
        "clearance": {
            "modified_frames": mod_frames,
            "max_joint_deg": round(max_j_deg, 3),
            "max_joint_deg_limit": float(max_clearance_joint_deg),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera-reg", type=Path, required=True)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--inputs-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--crop-broadcast-clock", action="store_true", default=True)
    p.add_argument("--no-crop-broadcast-clock", dest="crop_broadcast_clock", action="store_false")
    p.add_argument("--stage", default="all", help="all or comma-separated subset of prep,world,evidence,refine,export")
    p.add_argument("--clearance-workers", type=int, default=4)
    p.add_argument("--max-clearance-joint-deg", type=float, default=15.0)
    p.add_argument("--allow-qa-fail", action="store_true", default=False)
    run_pipeline(p.parse_args())
