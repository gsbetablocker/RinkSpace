"""Extract 2D whole-unit `exposed_lower` skate masks on native broadcast frames.

For half-covered boots (over-the-boot tights), `exposed_lower` is the visible rigid lower
skate silhouette (`[exposed forefoot/vamp + heel/outsole + blade holder + steel runner]`),
cleanly bounded at the smooth tights hem (`covered_cuff`) without carving artificial notches
into shaded heels or flooding into bright ice. For bare boots, `exposed_lower` is the complete
visible `[boot + holder + steel runner]` silhouette.

No event or athlete names are hardcoded.
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import os
import subprocess
import time
from pathlib import Path

import av
import cv2
import numpy as np
from scipy import ndimage

SCHEMA = "rinkspace.exposed-lower-mask.v1"
KP_CACHE_VERSION = 2
CROP_SIZE = 256
CONTOUR_SAMPLES = 96

# BGR colors: Left = Orange, Right = Cyan
COLOR_LEFT_BGR = (0, 165, 255)
COLOR_RIGHT_BGR = (255, 215, 0)


def dist_to_seg(xx: np.ndarray, yy: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = max(float(ab @ ab), 1e-6)
    t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / denom, 0.0, 1.0)
    return np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1]))


def resample_closed_contour(contour_xy: np.ndarray, n_pts: int = CONTOUR_SAMPLES) -> np.ndarray:
    pts = np.asarray(contour_xy, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        return np.full((n_pts, 2), np.nan, dtype=np.float32)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-4:
        return np.repeat(pts[:1], n_pts, axis=0).astype(np.float32)
    targets = np.linspace(0.0, total, n_pts, endpoint=False)
    out = np.column_stack([np.interp(targets, cum, closed[:, k]) for k in (0, 1)]).astype(np.float32)
    return ndimage.gaussian_filter1d(out, sigma=0.55, axis=0, mode="wrap").astype(np.float32)


def decode_shot_frames(
    video_path: Path,
    first_pts: int,
    last_pts: int,
    expected_tb: tuple[int, int] = (1, 12800),
) -> tuple[np.ndarray, list[np.ndarray]]:
    pts_list: list[int] = []
    bgr_list: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = (int(stream.time_base.numerator), int(stream.time_base.denominator))
        if tb != expected_tb:
            raise ValueError(f"Expected time_base {expected_tb}, got {tb}")
        container.seek(max(0, int(first_pts) - 25600), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            p = int(frame.pts)
            if first_pts <= p <= last_pts:
                pts_list.append(p)
                bgr_list.append(frame.to_ndarray(format="bgr24"))
            elif p > last_pts:
                break
    if not pts_list or pts_list[0] != first_pts or pts_list[-1] != last_pts:
        raise ValueError(f"PTS mismatch: expected {first_pts}..{last_pts}, got {pts_list[:1]}..{pts_list[-1:]}")
    return np.asarray(pts_list, dtype=np.int64), bgr_list


def regularize_foot_keypoints(kps: np.ndarray, img_h: int = 1080) -> tuple[np.ndarray, int]:
    out = kps.copy()
    n_fixed = 0
    if len(out) < 3:
        return out, 0
    for ka, kk, f_indices in [(15, 13, [17, 18, 19]), (16, 14, [20, 21, 22])]:
        ank = out[:, ka, :2]
        shin_len = np.linalg.norm(out[:, kk, :2] - ank, axis=1)
        med_shin = float(np.median(shin_len))
        for kp_i in f_indices:
            is_heel = kp_i in (19, 22)
            rel = out[:, kp_i, :2] - ank
            dist = np.linalg.norm(rel, axis=1)
            base_s = np.maximum(shin_len, med_shin)
            max_reach = (0.38 * base_s + 15.0) if is_heel else (0.56 * base_s + 20.0)
            rel_med = ndimage.median_filter(rel, size=(5, 1), mode="nearest")
            jump_err = np.linalg.norm(rel - rel_med, axis=1)
            bad = ((dist > max_reach) | (jump_err > 20.0)) & (out[:, ka, 2] >= 0.25)
            if np.any(bad) and not np.all(bad):
                good_t = np.flatnonzero(~bad)
                n_fixed += int(np.count_nonzero(bad))
                for dim in (0, 1):
                    rel[bad, dim] = np.interp(np.flatnonzero(bad), good_t, rel[good_t, dim])
                out[:, kp_i, :2] = ank + rel

    # Repair SimCC double-foot collapse: when both L and R [toe, heel] snap onto the exact same foreground boot
    sole_L = 0.25 * (out[:, 17, :2] + out[:, 18, :2]) + 0.50 * out[:, 19, :2]
    sole_R = 0.25 * (out[:, 20, :2] + out[:, 21, :2]) + 0.50 * out[:, 22, :2]
    ank_dist = np.linalg.norm(out[:, 15, :2] - out[:, 16, :2], axis=1)
    sole_dist = np.linalg.norm(sole_L - sole_R, axis=1)
    collapsed = (sole_dist < 13.0) & (ank_dist > 14.0)
    if np.any(collapsed) and not np.all(collapsed):
        good_t = np.flatnonzero(~collapsed)
        for t in np.flatnonzero(collapsed):
            # Whichever foot's toe-to-ankle offset jumped more vs local median is the occluded foot that snapped onto the front boot
            dL = float(np.linalg.norm(sole_L[t] - out[t, 15, :2]))
            dR = float(np.linalg.norm(sole_R[t] - out[t, 16, :2]))
            cL = float(np.mean(out[t, [17, 18, 19], 2]))
            cR = float(np.mean(out[t, [20, 21, 22], 2]))
            fix_right = (cR < cL - 0.05) or (abs(cR - cL) <= 0.05 and dR > dL)
            ka, f_ids = (16, [20, 21, 22]) if fix_right else (15, [17, 18, 19])
            for kp_i in f_ids:
                rel_all = out[:, kp_i, :2] - out[:, ka, :2]
                for dim in (0, 1):
                    val = float(np.interp(t, good_t, rel_all[good_t, dim]))
                    out[t, kp_i, dim] = out[t, ka, dim] + val
            n_fixed += 1

    return out, n_fixed


def detect_and_associate_legs(
    bgr_frames: list[np.ndarray],
    pretrained_dir: Path,
    shot_cache_dir: Path,
    subject_boxes: np.ndarray | None = None,
) -> np.ndarray:
    subject_digest = ""
    if subject_boxes is not None:
        subject_boxes = np.ascontiguousarray(subject_boxes, dtype=np.float32)
        if (subject_boxes.shape != (len(bgr_frames), 4) or not np.isfinite(subject_boxes).all()
                or np.any(subject_boxes[:, 2:] <= subject_boxes[:, :2])):
            raise ValueError("Invalid subject boxes for lower-body association")
        subject_digest = sha256(subject_boxes.tobytes()).hexdigest()
    cache_path = shot_cache_dir / "rtmw133_associated.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            if (int(z["n_frames"]) == len(bgr_frames) and int(z.get("cache_version", 0)) == KP_CACHE_VERSION
                    and str(z.get("subject_box_sha256", "")) == subject_digest):
                kps_cached, _ = regularize_foot_keypoints(z["kps"].astype(np.float32), img_h=bgr_frames[0].shape[0])
                return kps_cached

    shot_cache_dir.mkdir(parents=True, exist_ok=True)
    ultra_cfg = pretrained_dir.parent / "ultralytics_cfg"
    ultra_cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ultra_cfg)

    import torch
    try:
        from .programme_seed import _open_rtmw_session
        _cuda_rtmw_sess = _open_rtmw_session(pretrained_dir / "rtmw" / "rtmw_l_384x288.onnx")
    except Exception:
        _cuda_rtmw_sess = None
    from ultralytics import YOLO
    from rtmlib import RTMPose

    n = len(bgr_frames)
    H, W = bgr_frames[0].shape[:2]
    boxes = np.zeros((n, 4), dtype=np.float32)
    raw_kps = np.zeros((n, 133, 3), dtype=np.float32)

    if subject_boxes is not None:
        # The pose pipeline has already resolved competing people in the same exposure.
        raw_dets = subject_boxes[:, None, :]
    else:
        yolo = YOLO(str(pretrained_dir / "yolo11n-pose.pt"))
        raw_dets = []
        for b0 in range(0, n, 32):
            preds = yolo.predict(bgr_frames[b0 : b0 + 32], verbose=False, conf=0.20)
            for res in preds:
                raw_dets.append(res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4), dtype=np.float32))
        del yolo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    prev_ctr = np.array([W * 0.5, H * 0.56], dtype=np.float32)
    for i, b in enumerate(raw_dets):
        if len(b) > 0:
            ice_cand = [row for row in b if row[3] > H * 0.36 and (row[3] - row[1]) > 105.0]
            cand = np.asarray(ice_cand, dtype=np.float32) if len(ice_cand) > 0 else b
            ctrs = 0.5 * (cand[:, :2] + cand[:, 2:])
            scores = (cand[:, 3] - cand[:, 1]) - 0.85 * np.linalg.norm(ctrs - prev_ctr[None, :], axis=1)
            chosen = cand[int(np.argmax(scores))]
            prev_ctr = 0.5 * (chosen[:2] + chosen[2:])
        else:
            chosen = np.array([prev_ctr[0] - 180, prev_ctr[1] - 260, prev_ctr[0] + 180, prev_ctr[1] + 260], dtype=np.float32)
        bw, bh = chosen[2] - chosen[0], chosen[3] - chosen[1]
        boxes[i] = [
            max(0.0, chosen[0] - 0.42 * bw),
            max(0.0, chosen[1] - 0.15 * bh),
            min(float(W), chosen[2] + 0.42 * bw),
            min(float(H), chosen[3] + 0.24 * bh),
        ]

    rtmw = RTMPose(str(pretrained_dir / "rtmw" / "rtmw_l_384x288.onnx"), model_input_size=(288, 384), device="cpu")
    if _cuda_rtmw_sess is not None:
        rtmw.session = _cuda_rtmw_sess
    in_name = rtmw.session.get_inputs()[0].name
    out_names = [o.name for o in rtmw.session.get_outputs()]
    for b0 in range(0, n, 32):
        b1 = min(n, b0 + 32)
        chw_list, cs_list = [], []
        for i in range(b0, b1):
            img_p, ctr_i, sc_i = rtmw.preprocess(bgr_frames[i], boxes[i].tolist())
            chw_list.append(np.ascontiguousarray(img_p.transpose(2, 0, 1), dtype=np.float32))
            cs_list.append((ctr_i, sc_i))
        sx_b, sy_b = rtmw.session.run(out_names, {in_name: np.stack(chw_list, axis=0)})
        for k, (ctr_i, sc_i) in enumerate(cs_list):
            kp_i, conf_i = rtmw.postprocess([sx_b[k : k + 1], sy_b[k : k + 1]], ctr_i, sc_i)
            raw_kps[b0 + k, :, :2] = kp_i[0]
            raw_kps[b0 + k, :, 2] = conf_i[0]
    del rtmw
    gc.collect()

    if n >= 2:
        pred_next_ank = np.zeros((n - 1, 2, 2), dtype=np.float32)
        pred_next_knee = np.zeros((n - 1, 2, 2), dtype=np.float32)
        offs_9 = np.array([[dx, dy] for dx in (-6, 0, 6) for dy in (-6, 0, 6)], dtype=np.float32)
        prev_g = cv2.cvtColor(bgr_frames[0], cv2.COLOR_BGR2GRAY)
        for i in range(n - 1):
            cur_g = cv2.cvtColor(bgr_frames[i + 1], cv2.COLOR_BGR2GRAY)
            j_pts = np.stack([raw_kps[i, 15, :2], raw_kps[i, 13, :2], raw_kps[i, 16, :2], raw_kps[i, 14, :2]], axis=0)
            p0 = (j_pts[:, None, :] + offs_9[None, :, :]).reshape(-1, 1, 2)
            p0[:, 0, 0] = np.clip(p0[:, 0, 0], 2.0, W - 3.0)
            p0[:, 0, 1] = np.clip(p0[:, 0, 1], 2.0, H - 3.0)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, p0, None, winSize=(21, 21), maxLevel=3)
            disp = (p1 - p0).reshape(4, len(offs_9), 2)
            st_m = st1.reshape(4, len(offs_9)) == 1
            for s_idx in (0, 1):
                ia, ik = 2 * s_idx, 2 * s_idx + 1
                da = np.median(disp[ia, st_m[ia]], axis=0) if np.any(st_m[ia]) else np.zeros(2, dtype=np.float32)
                dk = np.median(disp[ik, st_m[ik]], axis=0) if np.any(st_m[ik]) else np.zeros(2, dtype=np.float32)
                pred_next_ank[i, s_idx] = j_pts[ia] + da
                pred_next_knee[i, s_idx] = j_pts[ik] + dk
            prev_g = cur_g

        dp = np.zeros((n, 2), dtype=np.float64)
        back = np.zeros((n, 2), dtype=np.int32)
        dp[0, 1] = 12.0
        for i in range(n - 1):
            vis_both = bool(raw_kps[i + 1, 15, 2] > 0.30 and raw_kps[i + 1, 16, 2] > 0.30)
            for p_nxt in (0, 1):
                idx_a_nxt = [15, 16] if p_nxt == 0 else [16, 15]
                idx_k_nxt = [13, 14] if p_nxt == 0 else [14, 13]
                ank_nxt = raw_kps[i + 1, idx_a_nxt, :2]
                knee_nxt = raw_kps[i + 1, idx_k_nxt, :2]
                unary = 4.5 if p_nxt == 1 else 0.0
                best_c, best_prev = 1e18, 0
                for p_cur in (0, 1):
                    src_order = [0, 1] if p_cur == 0 else [1, 0]
                    if vis_both:
                        err_a = np.linalg.norm(ank_nxt - pred_next_ank[i, src_order], axis=1).sum()
                        err_k = 0.65 * np.linalg.norm(knee_nxt - pred_next_knee[i, src_order], axis=1).sum()
                    else:
                        err_a = 0.0
                        err_k = 18.0 if p_cur != p_nxt else 0.0
                    c = dp[i, p_cur] + unary + err_a + err_k
                    if c < best_c:
                        best_c, best_prev = c, p_cur
                dp[i + 1, p_nxt] = best_c
                back[i + 1, p_nxt] = best_prev

        perm = np.zeros(n, dtype=np.int32)
        perm[-1] = int(np.argmin(dp[-1]))
        for i in range(n - 2, -1, -1):
            perm[i] = back[i + 1, perm[i + 1]]
    else:
        perm = np.zeros(n, dtype=np.int32)

    kps = raw_kps.copy()
    swap_pairs = [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]
    for i in np.flatnonzero(perm == 1):
        for a, b in swap_pairs:
            kps[i, [a, b]] = kps[i, [b, a]]

    kps, n_kp_fixed = regularize_foot_keypoints(kps)
    np.savez_compressed(
        cache_path,
        cache_version=KP_CACHE_VERSION,
        subject_box_sha256=subject_digest,
        n_frames=n,
        kps=kps,
        boxes=boxes,
        swapped_frames=np.flatnonzero(perm == 1),
        n_kp_fixed=n_kp_fixed,
    )
    return kps


def estimate_ice_lab(crop_lab: np.ndarray) -> tuple[float, float, float, float]:
    h, w = crop_lab.shape[:2]
    bmask = np.zeros((h, w), dtype=bool)
    bmask[:18, :] = True
    bmask[-18:, :] = True
    bmask[:, :18] = True
    bmask[:, -18:] = True
    vals = crop_lab[bmask]
    chroma = np.linalg.norm(vals[:, 1:] - 128.0, axis=1)
    good = vals[(chroma < 8.5) & (vals[:, 0] > np.percentile(vals[:, 0], 25))]
    if len(good) < 30:
        good = vals
    L_med = float(np.median(good[:, 0]))
    a_med = float(np.median(good[:, 1]))
    b_med = float(np.median(good[:, 2]))
    L_iqr = max(float(np.percentile(good[:, 0], 80) - np.percentile(good[:, 0], 20)), 3.5)
    return L_med, a_med, b_med, L_iqr


def build_foot_prompt_and_barrier(
    crop_bgr: np.ndarray,
    loc_k: dict,
    oth_k: dict | None,
    attire_mode: str = "half_covered_tights",
) -> dict:
    h, w = crop_bgr.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)

    p_ank = loc_k["ankle"]
    p_knee = loc_k["knee"]
    p_toe = loc_k["toe_mid"]
    p_heel = loc_k["heel"]
    conf_foot = float(loc_k.get("conf", 1.0))

    if (
        conf_foot < 0.28
        or p_toe[0] < 4 or p_toe[0] > w - 5 or p_toe[1] < 4 or p_toe[1] > h - 5
        or p_heel[0] < 4 or p_heel[0] > w - 5 or p_heel[1] < 4 or p_heel[1] > h - 5
    ):
        return {"offscreen": True, "inter_foot_dist": 999.0}

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_ice, a_ice, b_ice, L_iqr = estimate_ice_lab(lab)
    L = lab[:, :, 0]
    da = lab[:, :, 1] - a_ice
    db = lab[:, :, 2] - b_ice
    warm_chroma = np.hypot(np.maximum(da, 0.0), np.maximum(db, 0.0))

    shin_vec = p_knee - p_ank
    shin_len = float(np.linalg.norm(shin_vec))
    shin_up = shin_vec / shin_len if shin_len > 6.0 else np.array([0.0, -1.0], dtype=np.float32)
    shin_perp = np.array([-shin_up[1], shin_up[0]], dtype=np.float32)

    heel_to_toe = p_toe - p_heel
    span = float(np.linalg.norm(heel_to_toe))
    ref_scale = max(shin_len, span * 2.2, 55.0)
    shin_half_w = float(np.clip(0.24 * ref_scale, 16.0, 42.0))
    cuff_cap_dist = float(np.clip(0.18 * ref_scale, 13.0, 34.0))

    yellow_kickplate = (db > 14.0) & (da < 6.0) & (L > L_ice - 35.0)

    if attire_mode == "half_covered_tights":
        d_shin_core = dist_to_seg(xx, yy, p_ank + 0.10 * ref_scale * shin_up, p_ank + 0.60 * ref_scale * shin_up)
        shin_sample = (d_shin_core < 0.55 * shin_half_w) & ((L_ice - L) > 10.0) & (warm_chroma > 3.6)
        if shin_sample.sum() >= 12:
            t_L = float(np.median(L[shin_sample]))
            t_da = float(np.median(da[shin_sample]))
            t_db = float(np.median(db[shin_sample]))
            t_wc = float(np.hypot(max(t_da, 0.0), max(t_db, 0.0)))
            wc_thr = max(4.0, min(5.8, 0.60 * t_wc))
            db_thr = max(3.0, min(5.0, 0.52 * max(t_db, 0.0)))
            raw_warm = (warm_chroma >= wc_thr) & (db >= db_thr) & ((L_ice - L) >= 11.5) & (np.abs(L - t_L) < 35.0)
        else:
            raw_warm = (warm_chroma >= 5.5) & (db >= 4.0) & ((L_ice - L) >= 14.0)
        shin_start_off = -2.0
    else:
        raw_warm = (warm_chroma >= 6.5) & (db >= 4.8) & ((L_ice - L) >= 14.0)
        shin_start_off = 14.0

    disk5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    smooth_warm = cv2.morphologyEx(raw_warm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    smooth_warm = cv2.morphologyEx(smooth_warm, cv2.MORPH_OPEN, disk5) > 0

    d_self_shin = dist_to_seg(xx, yy, p_ank + shin_start_off * shin_up, p_ank + 1.1 * ref_scale * shin_up)
    d_opp_shin = np.full((h, w), 999.0, dtype=np.float32)
    if oth_k is not None:
        ov = oth_k["knee"] - oth_k["ankle"]
        ou = ov / max(float(np.linalg.norm(ov)), 1e-5)
        d_opp_shin = dist_to_seg(xx, yy, oth_k["ankle"] + shin_start_off * ou, oth_k["ankle"] + 1.1 * ref_scale * ou)

    nc, lbl = cv2.connectedComponents(smooth_warm.astype(np.uint8))
    self_tights = np.zeros((h, w), dtype=bool)
    opp_tights = np.zeros((h, w), dtype=bool)
    for cid in range(1, nc):
        comp = lbl == cid
        if comp.sum() < 18:
            continue
        if d_self_shin[comp].min() < shin_half_w:
            self_tights |= comp
        if d_opp_shin[comp].min() < shin_half_w:
            opp_tights |= comp

    s_up = (xx - p_ank[0]) * shin_up[0] + (yy - p_ank[1]) * shin_up[1]
    if attire_mode == "half_covered_tights":
        self_tights |= (s_up > cuff_cap_dist) & (d_self_shin < shin_half_w)
        # Trim 1px anti-aliased tights fringe strictly above the ankle (`s_up > 2px`), never touching the heel/vamp below!
        upper_fringe = cv2.dilate((self_tights | opp_tights).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
        tights_barrier = self_tights | opp_tights | (upper_fringe & (s_up > 2.0)) | yellow_kickplate
    else:
        tights_barrier = self_tights | opp_tights | yellow_kickplate

    lat_span = abs(float(heel_to_toe @ shin_perp))
    if lat_span >= 14.0 and span >= 16.5:
        u_fwd = heel_to_toe / span
        n1 = np.array([-u_fwd[1], u_fwd[0]], dtype=np.float32)
        u_down = n1 if float(n1 @ (-shin_up)) >= 0.0 else -n1
    else:
        ank_to_dist = 0.65 * p_toe + 0.35 * p_heel - p_ank
        if float(np.linalg.norm(ank_to_dist)) > 7.0 and float(ank_to_dist @ (-shin_up)) > 0.0:
            du = ank_to_dist / float(np.linalg.norm(ank_to_dist))
            u_down = 0.55 * (-shin_up) + 0.45 * du
            u_down /= float(np.linalg.norm(u_down))
        else:
            u_down = -shin_up
        u_fwd = np.array([-u_down[1], u_down[0]], dtype=np.float32)
        if abs(float(heel_to_toe @ u_fwd)) > 2.0 and float(heel_to_toe @ u_fwd) < 0.0:
            u_fwd = -u_fwd

    sole_mid = 0.5 * (p_toe + p_heel)

    opp_guard = np.zeros((h, w), dtype=bool)
    inter_foot_dist = 999.0
    if oth_k is not None:
        inter_foot_dist = float(np.hypot(
            sole_mid[0] - 0.5 * (oth_k["toe_mid"][0] + oth_k["heel"][0]),
            sole_mid[1] - 0.5 * (oth_k["toe_mid"][1] + oth_k["heel"][1]),
        ))
        d_opp_f = dist_to_seg(xx, yy, oth_k["heel"], oth_k["toe_mid"])
        d_self_f = dist_to_seg(xx, yy, p_heel, p_toe)
        opp_guard = (d_opp_f < 12.0) & (d_opp_f + 3.5 < d_self_f)

    pad_f = float(np.clip(max(0.62 * span, 0.25 * shin_len, 18.0), 17.0, 62.0))
    pad_d = float(np.clip(max(0.54 * span, 0.24 * shin_len, 18.0), 17.0, 52.0))
    cand_pts = np.stack([
        p_toe + pad_f * u_fwd + pad_d * u_down,
        p_toe + pad_f * u_fwd - 0.72 * pad_d * u_down,
        p_heel - pad_f * u_fwd + (pad_d + 2.0) * u_down,
        p_heel - pad_f * u_fwd - 0.45 * pad_d * u_down,
        p_ank + pad_d * u_down,
        sole_mid + (pad_d + 3.0) * u_down,
    ], axis=0)
    bx0 = float(np.clip(cand_pts[:, 0].min(), 3.0, w - 24.0))
    by0 = float(np.clip(cand_pts[:, 1].min(), 3.0, h - 24.0))
    bx1 = float(np.clip(cand_pts[:, 0].max(), bx0 + 20.0, w - 4.0))
    by1 = float(np.clip(cand_pts[:, 1].max(), by0 + 20.0, h - 4.0))
    in_box = (xx >= bx0 - 2.0) & (xx <= bx1 + 2.0) & (yy >= by0 - 2.0) & (yy <= by1 + 2.0)

    ring = (
        (xx >= max(2.0, bx0 - 20.0)) & (xx <= min(w - 3.0, bx1 + 20.0))
        & (yy >= max(2.0, by0 - 20.0)) & (yy <= min(h - 3.0, by1 + 20.0))
        & (~in_box) & (~tights_barrier) & (~opp_guard) & (warm_chroma < 5.5)
    )
    if ring.sum() >= 20:
        L_loc_ice = float(np.median(L[ring]))
        L_loc_iqr = max(float(np.percentile(L[ring], 80) - np.percentile(L[ring], 20)), 3.8)
    else:
        L_loc_ice, L_loc_iqr = L_ice, L_iqr

    ref_t = self_tights if self_tights.any() else tights_barrier
    d_tights = ndimage.distance_transform_edt(~ref_t) if ref_t.any() else np.full((h, w), 14.0, dtype=np.float32)
    vamp_rad = max(24.0, 0.85 * pad_f)
    vamp_core = (
        in_box & (~tights_barrier) & (~opp_guard)
        & (warm_chroma < 5.8) & (L > L_loc_ice - 26.0)
        & (np.hypot(xx - p_toe[0], yy - p_toe[1]) < vamp_rad)
        & (d_tights < 1.35 * vamp_rad)
    )
    pos_pts = []
    if vamp_core.sum() >= 5:
        dt_v = ndimage.distance_transform_edt(vamp_core)
        v1_sc = dt_v - 0.12 * np.hypot(xx - (0.72 * p_toe[0] + 0.28 * p_ank[0]), yy - (0.72 * p_toe[1] + 0.28 * p_ank[1]))
        vy, vx = np.unravel_index(np.argmax(np.where(vamp_core, v1_sc, -1e9)), dt_v.shape)
        pos_pts.append([float(vx), float(vy)])
    else:
        fb = 0.72 * p_toe + 0.28 * p_heel
        pos_pts.append([float(np.clip(fb[0], bx0 + 3, bx1 - 3)), float(np.clip(fb[1], by0 + 3, by1 - 3))])

    s_down = (xx - p_ank[0]) * u_down[0] + (yy - p_ank[1]) * u_down[1]
    blade_core = (
        in_box & (~tights_barrier) & (~opp_guard)
        & (warm_chroma < 5.8) & (s_down >= 6.0)
        & (dist_to_seg(xx, yy, p_heel + 5.0 * u_down, p_toe + 5.0 * u_down) <= max(15.0, 0.55 * pad_d))
        & ((L_loc_ice - L) > max(12.0, 1.8 * L_loc_iqr))
    )
    if blade_core.sum() >= 4:
        b_str = L_loc_ice - L
        by_i, bx_i = np.unravel_index(np.argmax(np.where(blade_core, b_str, -1e9)), b_str.shape)
        pos_pts.append([float(bx_i), float(by_i)])
        far_b = blade_core & (((xx - bx_i) ** 2 + (yy - by_i) ** 2) > 64.0)
        if far_b.sum() >= 3:
            ry_i, rx_i = np.unravel_index(np.argmax(np.where(far_b, b_str, -1e9)), b_str.shape)
            pos_pts.append([float(rx_i), float(ry_i)])

    if self_tights.sum() < 15 and blade_core.sum() < 4:
        return {"offscreen": True, "inter_foot_dist": inter_foot_dist}

    neg_pts = []
    calf_pt = p_ank + 0.85 * cuff_cap_dist * shin_up
    if self_tights.sum() >= 12:
        dt_t = ndimage.distance_transform_edt(self_tights)
        t_sc = dt_t - 0.16 * np.hypot(xx - calf_pt[0], yy - calf_pt[1])
        ty1, tx1 = np.unravel_index(np.argmax(np.where(self_tights, t_sc, -1e9)), dt_t.shape)
        neg_pts.append([float(tx1), float(ty1)])
    else:
        neg_pts.append([float(np.clip(calf_pt[0], 3, w - 4)), float(np.clip(calf_pt[1], 3, h - 4))])

    pure_ice = (np.abs(L - L_loc_ice) < max(8.5, 2.2 * L_loc_iqr)) & (warm_chroma < 5.0) & (~tights_barrier)
    pure_ice_safe = cv2.erode(pure_ice.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for base_pt, dir_v in [
        (p_toe, u_fwd),
        (p_heel, -u_fwd),
        (sole_mid, u_down),
        (0.5 * (p_toe + p_ank), u_fwd - 0.5 * u_down),
    ]:
        for dist_step in (pad_f + 3.0, pad_f + 9.0, pad_f + 15.0):
            cand = base_pt + dist_step * (dir_v / max(float(np.linalg.norm(dir_v)), 1e-5))
            ix, iy = int(np.clip(round(cand[0]), 4, w - 5)), int(np.clip(round(cand[1]), 4, h - 5))
            if pure_ice_safe[iy, ix] and min(np.hypot(ix - px, iy - py) for px, py in pos_pts) > 13.0:
                neg_pts.append([float(ix), float(iy)])
                break

    return {
        "offscreen": False,
        "inter_foot_dist": inter_foot_dist,
        "L": L, "L_loc_ice": L_loc_ice, "L_loc_iqr": L_loc_iqr, "warm_chroma": warm_chroma,
        "tights_barrier": tights_barrier, "self_tights": self_tights, "opp_guard": opp_guard,
        "in_box": in_box, "ps_w_box": [bx0, by0, bx1, by1],
        "pos_pts": pos_pts, "neg_pts": neg_pts, "u_down": u_down, "s_down": s_down, "p_toe": p_toe, "p_ank": p_ank,
    }


def refine_exposed_mask(sam_prob: np.ndarray, info: dict) -> np.ndarray:
    h, w = sam_prob.shape
    if info.get("offscreen", False):
        return np.zeros((h, w), dtype=bool)
    L, L_ice, iqr = info["L"], info["L_loc_ice"], info["L_loc_iqr"]
    tights = info["tights_barrier"]
    opp = info["opp_guard"]
    in_box = info["in_box"]
    s_down = info["s_down"]

    mask = (sam_prob >= 0.50) & in_box & (~tights) & (~opp)
    # Prune 2-3px thin background ice-line spurs on the upper/toe side while preserving thin steel blades on the sole side
    opened_5 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    opened_3 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    if opened_3.sum() >= 0.65 * max(int(mask.sum()), 1):
        core_d = cv2.dilate(opened_5.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        sole_zone = s_down >= 5.0
        mask = np.where(sole_zone, opened_3 | (mask & ((sam_prob >= 0.66) | ((L_ice - L) >= 12.0))), opened_5 | (mask & core_d & (sam_prob >= 0.72)))

    nc, clbl = cv2.connectedComponents(mask.astype(np.uint8))
    keep = np.zeros((h, w), dtype=bool)
    for px, py in info["pos_pts"]:
        ix, iy = int(np.clip(round(px), 0, w - 1)), int(np.clip(round(py), 0, h - 1))
        for cid in set(np.unique(clbl[max(0, iy - 3):min(h, iy + 4), max(0, ix - 3):min(w, ix + 4)])) - {0}:
            if (clbl == cid).sum() >= 10:
                keep |= (clbl == cid)

    if not keep.any() and nc > 1:
        yy, xx = np.indices((h, w), dtype=np.float32)
        best_cid, best_d = 0, 1e9
        for cid in range(1, nc):
            comp = clbl == cid
            if comp.sum() < 12:
                continue
            d = float(np.hypot(xx[comp].mean() - info["p_toe"][0], yy[comp].mean() - info["p_toe"][1]))
            if d < best_d:
                best_d, best_cid = d, cid
        if best_cid > 0:
            keep = clbl == best_cid

    if keep.any():
        u_down = info["u_down"]
        corridor = np.zeros((h, w), dtype=bool)
        for step_px in range(1, 11):
            M = np.float32([[1, 0, u_down[0] * step_px], [0, 1, u_down[1] * step_px]])
            corridor |= cv2.warpAffine(keep.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
        corridor &= in_box & (~tights) & (~opp)
        dark_steel = corridor & ((L_ice - L) >= max(13.5, 1.9 * iqr)) & (info["warm_chroma"] < 5.6)
        if dark_steel.any():
            bridged = keep | dark_steel
            closed = cv2.morphologyEx(bridged.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
            closed &= (~tights) & (~opp)
            nm, lm = cv2.connectedComponents(cv2.dilate(closed.astype(np.uint8), np.ones((3, 3), np.uint8)))
            valid_b = np.zeros((h, w), dtype=bool)
            for cid in range(1, nm):
                comp = lm == cid
                if (comp & keep).any():
                    valid_b |= (closed & comp)
            keep = valid_b

        inv = ~keep
        ni, li = cv2.connectedComponents(inv.astype(np.uint8))
        b_ids = set(np.unique(np.concatenate([li[0, :], li[-1, :], li[:, 0], li[:, -1]])))
        for cid in range(1, ni):
            if cid not in b_ids and (li == cid).sum() <= 90:
                keep |= (li == cid)

    return keep


def open_ffmpeg_writer(out_path: Path, width: int, height: int, fps: int = 50) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - 60 * m
    return f"{m:02d}:{s:06.3f}"


def run_programme_shots(
    scope_json: Path,
    pretrained_dir: Path,
    out_dir: Path,
    shot_ids: list[str],
    attire_mode: str = "half_covered_tights",
    skip_videos: bool = False,
    sam_batch_size: int = 24,
    subject_dir: Path | None = None,
) -> dict:
    if sam_batch_size < 1:
        raise ValueError("SAM batch size must be positive")
    t_start = time.perf_counter()
    scope = json.loads(scope_json.read_text(encoding="utf-8"))
    video_path = Path(scope["source"]["registered_path"])
    tb_num = int(scope["source_clock"]["time_base_num"])
    tb_den = int(scope["source_clock"]["time_base_den"])

    shot_map = {str(s["id"]): s for s in scope["shots"]}
    selected_shots = [shot_map[sid] for sid in shot_ids]

    import torch
    from transformers import Sam2Model, Sam2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sam_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sam_dir = pretrained_dir / "sam2.1-hiera-tiny"
    sam_model = Sam2Model.from_pretrained(str(sam_dir), local_files_only=True).to(device=device, dtype=sam_dtype).eval()
    sam_proc = Sam2Processor.from_pretrained(str(sam_dir), local_files_only=True)

    tag = f"{shot_ids[0]}_{shot_ids[-1]}" if len(shot_ids) > 1 else shot_ids[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    full_mp4 = out_dir / f"{tag}_exposed_lower_1080p50.mp4"
    zoom_mp4 = out_dir / f"{tag}_exposed_lower_foot_zoom_50fps.mp4"

    full_writer = None if skip_videos else open_ffmpeg_writer(full_mp4, 1920, 1080, fps=50)
    zoom_writer = None if skip_videos else open_ffmpeg_writer(zoom_mp4, 1120, 300, fps=50)

    total_frames = 0
    shot_summaries = []

    try:
        for sh in selected_shots:
            sid = str(sh["id"])
            t_sh = time.perf_counter()
            first_pts = int(sh["processing"]["first_pts"])
            last_pts = int(sh["processing"]["last_pts"])
            shot_dir = out_dir / "shots" / sid
            saved_shot_npz = shot_dir / f"{sid}_exposed_lower.npz"
            if skip_videos and saved_shot_npz.is_file():
                with np.load(saved_shot_npz, allow_pickle=False) as z_ex:
                    if (
                        int(z_ex["pts"][0]) == first_pts
                        and int(z_ex["pts"][-1]) == last_pts
                        and np.array_equal(z_ex["time_base"], [tb_num, tb_den])
                    ):
                        vm_ex = z_ex["valid"]
                        n_f = int(len(z_ex["pts"]))
                        total_frames += n_f
                        sh_info = {
                            "shot_id": sid,
                            "frames": n_f,
                            "first_pts": first_pts,
                            "last_pts": last_pts,
                            "left_valid": int(vm_ex[:, 0].sum()),
                            "right_valid": int(vm_ex[:, 1].sum()),
                            "elapsed_s": 0.0,
                        }
                        shot_summaries.append(sh_info)
                        print(f"[{sid}] {n_f} frames (cached) | L={sh_info['left_valid']} R={sh_info['right_valid']}", flush=True)
                        continue
            pts_arr, bgr_frames = decode_shot_frames(video_path, first_pts, last_pts, expected_tb=(tb_num, tb_den))
            n_f = len(bgr_frames)
            H_img, W_img = bgr_frames[0].shape[:2]

            shot_dir.mkdir(parents=True, exist_ok=True)
            subject = None
            if subject_dir is not None:
                with np.load(subject_dir / f"{sid}_pixels.npz", allow_pickle=False) as packet:
                    np.testing.assert_array_equal(packet["pts"], pts_arr)
                    np.testing.assert_array_equal(packet["source_time_base"], [tb_num, tb_den])
                    if str(packet["source_sha256"]) != scope["source"]["sha256"]:
                        raise ValueError("Wrong subject video")
                    subject = packet["boxes"]
            kps = detect_and_associate_legs(bgr_frames, pretrained_dir, shot_dir, subject)

            crop_boxes = np.zeros((n_f, 2, 4), dtype=np.int32)
            all_crops_bgr: list[list[np.ndarray]] = [[], []]
            for f_idx, f_name in enumerate(["left", "right"]):
                if f_name == "left":
                    ank_c, toe_c, heel_c = kps[:, 15, :2], 0.5 * (kps[:, 17, :2] + kps[:, 18, :2]), kps[:, 19, :2]
                else:
                    ank_c, toe_c, heel_c = kps[:, 16, :2], 0.5 * (kps[:, 20, :2] + kps[:, 21, :2]), kps[:, 22, :2]
                raw_ctrs = 0.45 * toe_c + 0.35 * heel_c + 0.20 * ank_c
                for t in range(n_f):
                    cx = int(np.clip(round(raw_ctrs[t, 0]), CROP_SIZE // 2, W_img - CROP_SIZE // 2))
                    cy = int(np.clip(round(raw_ctrs[t, 1]), CROP_SIZE // 2, H_img - CROP_SIZE // 2))
                    x0, y0 = cx - CROP_SIZE // 2, cy - CROP_SIZE // 2
                    crop_boxes[t, f_idx] = [x0, y0, x0 + CROP_SIZE, y0 + CROP_SIZE]
                    all_crops_bgr[f_idx].append(np.ascontiguousarray(bgr_frames[t][y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE]))
            if skip_videos:
                bgr_frames.clear()
                gc.collect()

            probs_foot = np.zeros((2, n_f, CROP_SIZE, CROP_SIZE), dtype=np.float32)
            masks_foot = np.zeros((2, n_f, CROP_SIZE, CROP_SIZE), dtype=bool)
            contours_uv = np.full((n_f, 2, CONTOUR_SAMPLES, 2), np.nan, dtype=np.float32)
            valid_mask = np.zeros((n_f, 2), dtype=bool)

            for f_idx, f_name in enumerate(["left", "right"]):
                sh_mid = 0.5 * (kps[:, 5, :2] + kps[:, 6, :2])
                hip_mid = 0.5 * (kps[:, 11, :2] + kps[:, 12, :2])
                torso_len = np.linalg.norm(hip_mid - sh_mid, axis=1)
                if f_name == "left":
                    ank_s, knee_s, hip_s = kps[:, 15, :2], kps[:, 13, :2], kps[:, 11, :2]
                    toe_s = 0.5 * (kps[:, 17, :2] + kps[:, 18, :2])
                    heel_s = kps[:, 19, :2]
                    f_conf = np.mean(kps[:, [15, 17, 18, 19], 2], axis=1)
                    leg_conf = np.minimum(kps[:, 13, 2], kps[:, 15, 2])
                    o_ank, o_knee = kps[:, 16, :2], kps[:, 14, :2]
                    o_toe = 0.5 * (kps[:, 20, :2] + kps[:, 21, :2])
                    o_heel = kps[:, 22, :2]
                else:
                    ank_s, knee_s, hip_s = kps[:, 16, :2], kps[:, 14, :2], kps[:, 12, :2]
                    toe_s = 0.5 * (kps[:, 20, :2] + kps[:, 21, :2])
                    heel_s = kps[:, 22, :2]
                    f_conf = np.mean(kps[:, [16, 20, 21, 22], 2], axis=1)
                    leg_conf = np.minimum(kps[:, 14, 2], kps[:, 16, 2])
                    o_ank, o_knee = kps[:, 15, :2], kps[:, 13, :2]
                    o_toe = 0.5 * (kps[:, 17, :2] + kps[:, 18, :2])
                    o_heel = kps[:, 19, :2]

                # Reject waist-up / knees-cropped frames where feet are below the 1080p bottom edge (e.g. S01 opening zoom)
                leg_span = np.linalg.norm(ank_s - hip_s, axis=1)
                shin_span = np.linalg.norm(ank_s - knee_s, axis=1)
                foot_max_y = np.maximum(ank_s[:, 1], np.maximum(toe_s[:, 1], heel_s[:, 1]))
                foot_min_y = np.minimum(ank_s[:, 1], np.minimum(toe_s[:, 1], heel_s[:, 1]))
                foot_max_x = np.maximum(ank_s[:, 0], np.maximum(toe_s[:, 0], heel_s[:, 0]))
                foot_min_x = np.minimum(ank_s[:, 0], np.minimum(toe_s[:, 0], heel_s[:, 0]))
                in_frame_ok = (
                    (leg_conf >= 0.42)
                    & (f_conf >= 0.35)
                    & (foot_max_y <= H_img - 10.0)
                    & (foot_min_y >= 8.0)
                    & (foot_min_x >= 8.0)
                    & (foot_max_x <= W_img - 10.0)
                    & ((leg_span >= 0.65 * torso_len) | (shin_span >= 38.0))
                )
                f_conf = np.where(in_frame_ok, f_conf, 0.0)

                crops_bgr = all_crops_bgr[f_idx]
                all_crops_bgr[f_idx] = []
                crops_rgb: list[np.ndarray] = []
                infos: list[dict] = []

                for t in range(n_f):
                    x0, y0 = int(crop_boxes[t, f_idx, 0]), int(crop_boxes[t, f_idx, 1])
                    cbgr = crops_bgr[t]
                    crops_rgb.append(cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB))
                    off = np.array([x0, y0], dtype=np.float32)
                    loc_k = {"ankle": ank_s[t] - off, "knee": knee_s[t] - off, "toe_mid": toe_s[t] - off, "heel": heel_s[t] - off, "conf": float(f_conf[t])}
                    oth_k = {"ankle": o_ank[t] - off, "knee": o_knee[t] - off, "toe_mid": o_toe[t] - off, "heel": o_heel[t] - off}
                    infos.append(build_foot_prompt_and_barrier(cbgr, loc_k, oth_k, attire_mode=attire_mode))

                probs_raw = np.zeros((n_f, CROP_SIZE, CROP_SIZE), dtype=np.float32)
                groups: dict[int, list[int]] = {}
                for t in range(n_f):
                    if not infos[t].get("offscreen", False):
                        np_len = len(infos[t]["pos_pts"]) + len(infos[t]["neg_pts"])
                        groups.setdefault(np_len, []).append(t)

                with torch.inference_mode():
                    for _, t_list in groups.items():
                        for b0 in range(0, len(t_list), sam_batch_size):
                            sub_t = t_list[b0 : b0 + sam_batch_size]
                            inp = sam_proc(
                                images=[crops_rgb[t] for t in sub_t],
                                input_boxes=[[infos[t]["ps_w_box"]] for t in sub_t],
                                input_points=[[infos[t]["pos_pts"] + infos[t]["neg_pts"]] for t in sub_t],
                                input_labels=[[[1] * len(infos[t]["pos_pts"]) + [0] * len(infos[t]["neg_pts"])] for t in sub_t],
                                return_tensors="pt",
                            ).to(device)
                            inp["pixel_values"] = inp["pixel_values"].to(sam_dtype)
                            out = sam_model(**inp, multimask_output=False)
                            logits_up = torch.nn.functional.interpolate(
                                out.pred_masks[:, 0].float(), size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False
                            )[:, 0]
                            probs_b = torch.sigmoid(torch.clamp(logits_up, -12.0, 12.0)).cpu().numpy()
                            for k_sub, t in enumerate(sub_t):
                                probs_raw[t] = probs_b[k_sub]
                            del inp, out, logits_up
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                # Bidirectional optical-flow temporal stabilization when feet are separated
                gray_crops = [cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY) for cb in crops_bgr]
                flow_fwd = np.zeros((max(n_f - 1, 1), 2), dtype=np.float32)
                flow_ok = np.zeros(max(n_f - 1, 1), dtype=bool)
                gy, gx = np.mgrid[36 : CROP_SIZE - 36 : 8, 36 : CROP_SIZE - 36 : 8]
                p_grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)[:, None, :]
                for t in range(n_f - 1):
                    if infos[t].get("offscreen") or infos[t + 1].get("offscreen"):
                        continue
                    c_shift = (crop_boxes[t, f_idx, :2] - crop_boxes[t + 1, f_idx, :2]).astype(np.float32)
                    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_crops[t], gray_crops[t + 1], p_grid, None, winSize=(15, 15), maxLevel=2)
                    p0_b, st2, _ = cv2.calcOpticalFlowPyrLK(gray_crops[t + 1], gray_crops[t], p1, None, winSize=(15, 15), maxLevel=2)
                    fb = np.linalg.norm((p_grid - p0_b).reshape(-1, 2), axis=1)
                    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.2) & (probs_raw[t, gy.ravel(), gx.ravel()] > 0.25)
                    if np.count_nonzero(ok) >= 4:
                        d_med = np.median((p1 - p_grid).reshape(-1, 2)[ok], axis=0)
                        if np.linalg.norm(d_med - c_shift) < 28.0:
                            flow_fwd[t] = d_med
                            flow_ok[t] = True

                for t in range(n_f):
                    if infos[t].get("offscreen"):
                        continue
                    acc = probs_raw[t].copy()
                    w_s = 1.0
                    if t > 0 and flow_ok[t - 1] and infos[t]["inter_foot_dist"] >= 28.0:
                        M_f = np.float32([[1.0, 0.0, float(flow_fwd[t - 1, 0])], [0.0, 1.0, float(flow_fwd[t - 1, 1])]])
                        acc += 0.35 * cv2.warpAffine(probs_raw[t - 1], M_f, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                        w_s += 0.35
                    if t + 1 < n_f and flow_ok[t] and infos[t]["inter_foot_dist"] >= 28.0:
                        M_b = np.float32([[1.0, 0.0, float(-flow_fwd[t, 0])], [0.0, 1.0, float(-flow_fwd[t, 1])]])
                        acc += 0.35 * cv2.warpAffine(probs_raw[t + 1], M_b, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                        w_s += 0.35
                    probs_foot[f_idx, t] = acc / w_s
                    masks_foot[f_idx, t] = refine_exposed_mask(probs_foot[f_idx, t], infos[t])
                del crops_bgr, crops_rgb, infos, gray_crops, probs_raw
                gc.collect()

            # Resolve overlap between Left and Right masks without EVER jigsaw-splitting a single boot 50/50!
            for t in range(n_f):
                x0L, y0L, x1L, y1L = crop_boxes[t, 0]
                x0R, y0R, x1R, y1R = crop_boxes[t, 1]
                ox0, oy0 = max(x0L, x0R), max(y0L, y0R)
                ox1, oy1 = min(x1L, x1R), min(y1L, y1R)
                if ox1 > ox0 and oy1 > oy0:
                    subL = masks_foot[0, t, oy0 - y0L : oy1 - y0L, ox0 - x0L : ox1 - x0L]
                    subR = masks_foot[1, t, oy0 - y0R : oy1 - y0R, ox0 - x0R : ox1 - x0R]
                    both = subL & subR
                    n_both = int(both.sum())
                    if n_both > 0:
                        areaL = max(int(masks_foot[0, t].sum()), 1)
                        areaR = max(int(masks_foot[1, t].sum()), 1)
                        overlap_ratio = n_both / float(min(areaL, areaR))
                        pL = probs_foot[0, t, oy0 - y0L : oy1 - y0L, ox0 - x0L : ox1 - x0L]
                        pR = probs_foot[1, t, oy0 - y0R : oy1 - y0R, ox0 - x0R : ox1 - x0R]
                        if overlap_ratio >= 0.45:
                            # Both prompts landed on the SAME foreground skate; give the whole skate to the front foot!
                            mean_pL = float(pL[both].mean()) + 0.15 * float(kps[t, 15, 2])
                            mean_pR = float(pR[both].mean()) + 0.15 * float(kps[t, 16, 2])
                            if mean_pL >= mean_pR:
                                subR[subL] = False
                            else:
                                subL[subR] = False
                        else:
                            subL[both & (pR > pL)] = False
                            subR[both & (pL >= pR)] = False

                for f_idx in (0, 1):
                    m = masks_foot[f_idx, t]
                    if m.sum() >= 14:
                        valid_mask[t, f_idx] = True
                        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if cnts:
                            c_main = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
                            c_main += crop_boxes[t, f_idx, :2].astype(np.float32)
                            contours_uv[t, f_idx] = resample_closed_contour(c_main, CONTOUR_SAMPLES)

            # Save compressed per-shot mask + contour evidence
            np.savez_compressed(
                shot_dir / f"{sid}_exposed_lower.npz",
                schema=SCHEMA,
                shot_id=sid,
                pts=pts_arr,
                time_base=np.array([tb_num, tb_den], dtype=np.int32),
                crop_boxes=crop_boxes,
                masks=np.packbits(masks_foot.transpose(1, 0, 2, 3), axis=-1),
                mask_shape=np.array([n_f, 2, CROP_SIZE, CROP_SIZE], dtype=np.int32),
                contours_uv=contours_uv,
                valid=valid_mask,
            )

            # Render native 1080p50 frames + 2x zoomed foot strip frames (unless --skip-videos)
            if not skip_videos and full_writer is not None and zoom_writer is not None:
                for t in range(n_f):
                    raw_bgr = bgr_frames[t]
                    vis_bgr = raw_bgr.copy()
                    pts_val = int(pts_arr[t])
                    sec_val = pts_val * tb_num / tb_den

                    for f_idx, color in [(0, COLOR_LEFT_BGR), (1, COLOR_RIGHT_BGR)]:
                        m = masks_foot[f_idx, t]
                        if not m.any():
                            continue
                        x0, y0, x1, y1 = crop_boxes[t, f_idx]
                        roi = vis_bgr[y0:y1, x0:x1]
                        col_f = np.array(color, dtype=np.float32)
                        roi[m] = np.clip(0.66 * roi[m].astype(np.float32) + 0.34 * col_f, 0, 255).astype(np.uint8)
                        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        cv2.drawContours(roi, cnts, -1, color, 1, cv2.LINE_AA)

                    cv2.rectangle(vis_bgr, (16, 1024), (560, 1068), (15, 15, 15), -1)
                    cv2.putText(vis_bgr, f"{sid.upper()}  {format_mmss(sec_val)}  PTS {pts_val}   L:Orange  R:Cyan", (26, 1054), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (245, 245, 245), 2, cv2.LINE_AA)
                    full_writer.stdin.write(vis_bgr.tobytes())

                    panels = []
                    for f_idx, f_lbl in [(0, "LEFT (Orange)"), (1, "RIGHT (Cyan)")]:
                        x0, y0, x1, y1 = crop_boxes[t, f_idx]
                        sub_r = cv2.resize(raw_bgr[y0 + 58 : y0 + 198, x0 + 58 : x0 + 198], (280, 280), interpolation=cv2.INTER_NEAREST)
                        sub_v = cv2.resize(vis_bgr[y0 + 58 : y0 + 198, x0 + 58 : x0 + 198], (280, 280), interpolation=cv2.INTER_NEAREST)
                        p_pair = np.hstack([sub_r, sub_v])
                        status_str = "OK" if valid_mask[t, f_idx] else "OUT/OCC"
                        cv2.putText(p_pair, f"{f_lbl} [{status_str}]", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(p_pair, f"{f_lbl} [{status_str}]", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
                        panels.append(p_pair)
                    bar = np.full((20, 1120, 3), 24, dtype=np.uint8)
                    cv2.putText(bar, f"{sid.upper()}  time={format_mmss(sec_val)}  PTS={pts_val}", (12, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
                    zoom_frame = np.vstack([bar, np.hstack(panels)])
                    zoom_writer.stdin.write(zoom_frame.tobytes())

            total_frames += n_f
            sh_sec = round(time.perf_counter() - t_sh, 2)
            sh_info = {
                "shot_id": sid,
                "frames": n_f,
                "first_pts": first_pts,
                "last_pts": last_pts,
                "left_valid": int(valid_mask[:, 0].sum()),
                "right_valid": int(valid_mask[:, 1].sum()),
                "elapsed_s": sh_sec,
            }
            shot_summaries.append(sh_info)
            print(f"[{sid}] {n_f} frames | L={sh_info['left_valid']} R={sh_info['right_valid']} | {sh_sec:.1f}s", flush=True)
            del bgr_frames
            gc.collect()
    finally:
        if full_writer is not None:
            if full_writer.stdin:
                full_writer.stdin.close()
            full_writer.wait()
        if zoom_writer is not None:
            if zoom_writer.stdin:
                zoom_writer.stdin.close()
            zoom_writer.wait()

    summary = {
        "schema": SCHEMA,
        "shots": shot_ids,
        "subject_dir": str(subject_dir) if subject_dir is not None else None,
        "total_frames": total_frames,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "full_1080p50_mp4": None if skip_videos else str(full_mp4),
        "foot_zoom_50fps_mp4": None if skip_videos else str(zoom_mp4),
        "per_shot": shot_summaries,
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope-json", type=Path, required=True)
    ap.add_argument("--pretrained-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shots", nargs="+", required=True)
    ap.add_argument("--attire-mode", default="half_covered_tights", choices=["half_covered_tights", "bare_boot"])
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--sam-batch-size", type=int, default=24)
    ap.add_argument("--subject-dir", type=Path, help="Reuse verified native subject boxes from the pose pass")
    args = ap.parse_args()
    res = run_programme_shots(
        args.scope_json, args.pretrained_dir, args.out_dir, args.shots,
        attire_mode=args.attire_mode, skip_videos=args.skip_videos, sam_batch_size=args.sam_batch_size,
        subject_dir=args.subject_dir,
    )
    print("DONE:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
