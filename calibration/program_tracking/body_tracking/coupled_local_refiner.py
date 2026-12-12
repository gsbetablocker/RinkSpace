"""Local C2-clamped cubic Lie-group B-spline coupled body+skate window refiner.

Warm-starts from an existing coupled whole-programme motion packet (`coupled_motion.npz`),
unfreezes only B-spline control points whose support lies strictly inside target refinement
windows (preserving bit-exact trajectories outside the windows and exact C2 continuity across
window boundaries), sanitizes truncated close-up border detections, loads zero-holdout native
PTS observations across programme schemas, and enforces window-local physical contact,
hand-on-ice support, upturned heel-glide mechanics, and sub-millimeter ankle-skate closure.

No event or athlete names are hardcoded.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

_SRC_DIR = str(Path(__file__).resolve().parents[3] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp
import torch

from .body_prior import SMPLX_MODEL
from .continuous_skate_mount import move_ankle_endpoints
from .coupled_body_skate_fit import (
    DT_S,
    GRAVITY_M_S2,
    CoupledBodySkateSolver,
    _idx,
    _t,
    charbonnier,
    edge_chart_from_quat_controls,
    eval_lie_spline,
    mean_weighted,
    mv,
    qconj,
    qexp,
    qlog,
    qmul,
    rot_to_quat_np,
    spline_basis_tensors,
)
from .programme_joint_limits import authored_bases
from .programme_motion_overlay import optical
from .programme_seed import write_packet
from .programme_world_motion import align_quaternion_signs, evaluate_fk, make_quat, quat_matrices

# Standard SMPL-X facial vertex IDs (matches smplx.vertex_ids['smplx'])
SMPLX_HEAD_VIDS = {
    "nose": 9120,
    "left_eye": 9448,
    "right_eye": 9929,
    "left_ear": 6,
    "right_ear": 616,
}

JOINT_NAME_MAP = {
    "l_shoulder": 16,
    "left_shoulder": 16,
    "r_shoulder": 17,
    "right_shoulder": 17,
    "l_elbow": 18,
    "left_elbow": 18,
    "r_elbow": 19,
    "right_elbow": 19,
    "l_wrist": 20,
    "left_wrist": 20,
    "r_wrist": 21,
    "right_wrist": 21,
    "l_knee": 4,
    "left_knee": 4,
    "r_knee": 5,
    "right_knee": 5,
    "l_ankle": 7,
    "left_ankle": 7,
    "r_ankle": 8,
    "right_ankle": 8,
    "l_hip": 1,
    "left_hip": 1,
    "r_hip": 2,
    "right_hip": 2,
    "head": 15,
    "pelvis": 0,
}


def compute_smplx_head_and_hand_offsets(
    betas: np.ndarray,
    rest: np.ndarray,
    parents: np.ndarray,
    tail_local_quat: np.ndarray,
) -> dict:
    """Compute exact head-local 3D offsets (nose, eyes, ears, crown) and per-frame wrist-local
    palm-heel & posed distal-fingertip offsets directly from the shaped SMPL-X mesh.
    """
    with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
        v_tmpl = sm["v_template"].astype(np.float64)
        shaped = v_tmpl + np.einsum("vck,k->vc", sm["shapedirs"][:, :, :10], betas)
        nj = sm["J_regressor"] @ shaped
        weights = sm["weights"].astype(np.float64)

    pred, act = nj[1:22] - nj[0], rest[1:22] - rest[0]
    sc = float(np.sum(pred * act) / np.sum(pred * pred))

    head_offsets = {}
    for name, vid in SMPLX_HEAD_VIDS.items():
        head_offsets[name] = ((shaped[vid] - nj[15]) * sc).astype(np.float32)
    top_vid = int(np.argmax(shaped[:, 1]))
    # Include ~10 mm hair thickness above bare skull vertex for filmed crown readings
    crown_off = (shaped[top_vid] - nj[15]) * sc + np.array([0.0, 0.010, 0.0])
    head_offsets["crown"] = crown_off.astype(np.float32)
    ear_mid = 0.5 * (head_offsets["left_ear"] + head_offsets["right_ear"])
    head_offsets["cranium"] = (0.75 * ear_mid + 0.25 * head_offsets["crown"]).astype(np.float32)

    # Palm-heel (rigid wrt wrist) & posed distal fingertips (accounting for finger curls in tail_local_quat)
    palm_heel_local = np.zeros((2, 3), dtype=np.float32)
    n_frames = len(tail_local_quat)
    tail_R = quat_matrices(tail_local_quat)  # (N, 33, 3, 3) for joints 22..54
    fingertip_local = np.zeros((n_frames, 2, 3), dtype=np.float32)
    finger5_tips_local = np.zeros((n_frames, 2, 5, 3), dtype=np.float32)

    for h in (0, 1):
        wrist_j = 20 + h
        first_f = 25 + 15 * h
        finger_w = weights[:, first_f : first_f + 15]
        h_off = (shaped - nj[wrist_j]) * sc
        rad = np.linalg.norm(h_off, axis=1)

        metacarpals = first_f + np.arange(0, 12, 3)
        direction = rest[metacarpals].mean(0) - rest[wrist_j]
        direction /= max(np.linalg.norm(direction), 1e-8)
        along = h_off @ direction

        ph_mask = (weights[:, wrist_j] + finger_w.sum(1) > 0.92) & (along >= 0.014) & (along <= 0.035) & (rad < 0.052)
        palm_heel_local[h] = h_off[ph_mask].mean(axis=0).astype(np.float32)

        ft_mask = (weights[:, wrist_j] + finger_w.sum(1) > 0.92) & (rad > 0.045) & (finger_w[:, 2::3].sum(1) > 0.55)
        ft_v = h_off[ft_mask]  # in rest wrist-centered coords
        ft_w_wrist = weights[ft_mask, wrist_j]
        ft_w_fingers = finger_w[ft_mask]  # (V_ft, 15)

        # Evaluate 15 finger joints in wrist-local frame (wrist at origin, R_wrist = I)
        j_pos_loc = np.zeros((n_frames, 15, 3), dtype=np.float64)
        j_rot_loc = np.zeros((n_frames, 15, 3, 3), dtype=np.float64)
        for loc_f in range(15):
            gj = first_f + loc_f
            par = int(parents[gj])
            bone = rest[gj] - rest[par]
            r_loc = tail_R[:, gj - 22]
            if par == wrist_j:
                j_pos_loc[:, loc_f] = bone[None, :]
                j_rot_loc[:, loc_f] = r_loc
            else:
                p_loc = par - first_f
                j_pos_loc[:, loc_f] = j_pos_loc[:, p_loc] + np.einsum("nij,j->ni", j_rot_loc[:, p_loc], bone)
                j_rot_loc[:, loc_f] = j_rot_loc[:, p_loc] @ r_loc

        rest_f_rel = rest[first_f : first_f + 15] - rest[wrist_j]  # (15, 3)
        # LBS in wrist-local frame: v' = w_wrist * v + sum_k w_k * (j_pos_k + R_k @ (v - rest_k))
        posed_acc = np.broadcast_to(
            ft_w_wrist[None, :, None] * ft_v[None, :, :], (n_frames, len(ft_v), 3)
        ).copy()
        for loc_f in range(15):
            wk = ft_w_fingers[:, loc_f]
            if wk.max() < 1e-4:
                continue
            v_rel = ft_v - rest_f_rel[loc_f][None, :]
            v_fk = j_pos_loc[:, loc_f, None, :] + np.einsum("nij,vj->nvi", j_rot_loc[:, loc_f], v_rel)
            posed_acc += wk[None, :, None] * v_fk
        rad_ft = rad[ft_mask]
        for fg in range(5):
            w_fg = ft_w_fingers[:, 3 * fg + 2]
            sel_fg = w_fg > 0.35
            vi = int(np.argmax(rad_ft * sel_fg)) if np.any(sel_fg) else int(np.argmax(w_fg))
            finger5_tips_local[:, h, fg] = posed_acc[:, vi].astype(np.float32)
        fingertip_local[:, h] = (0.5 * (finger5_tips_local[:, h, 0] + finger5_tips_local[:, h, 1])).astype(np.float32)

    return dict(
        head_offsets=head_offsets,
        palm_heel_local=palm_heel_local,
        fingertip_local=fingertip_local,
        finger5_tips_local=finger5_tips_local,
    )


def parse_programme_observation_files(
    prog_dir: Path,
    file_entries: list[dict | str],
    inline_obs: dict,
    pts: np.ndarray,
    expected_source_sha: str,
    active_pts_set: set[int],
    head_offsets: dict[str, np.ndarray],
    palm_heel_local: np.ndarray,
    fingertip_local: np.ndarray,
    anat_foot_local: np.ndarray,
    mount_local: np.ndarray,
    blade_pts_local: np.ndarray,
    rest: np.ndarray | None = None,
) -> dict:
    """Load zero-holdout native PTS observations (both 'fit' and 'check'/'reread' roles)
    restricted to active refinement frames.
    """
    pts_map = {int(p): i for i, p in enumerate(pts) if int(p) in active_pts_set}

    # Precompute canonical skate-local 3D landmarks (2, 3)
    vamp_local = (0.65 * anat_foot_local[:, 0] + 0.35 * anat_foot_local[:, 2]).astype(np.float32)
    collar_local = mount_local[:, 0].astype(np.float32)
    toe_local = mount_local[:, 1].astype(np.float32)
    heel_local = mount_local[:, 2].astype(np.float32)
    bmid_local = blade_pts_local[:, 1].astype(np.float32)
    bpick_local = blade_pts_local[:, 3].astype(np.float32)
    btail_full_local = np.zeros((2, 3), dtype=np.float32)
    for f in (0, 1):
        u_ch = blade_pts_local[f, 2] - blade_pts_local[f, 0]
        u_ch = u_ch / max(np.linalg.norm(u_ch), 1e-6)
        btail_full_local[f] = (blade_pts_local[f, 0] - 0.018 * u_ch).astype(np.float32)

    body_pts_rows = []       # (fi, joint_id, ox, oy, oz, u, v, sigma_px)
    crown_v_rows = []        # (fi, radius_m, v_top, sigma_px) -> 1D vertical top-of-head tangent
    unordered_wrists = []    # (fi, u, v, sigma_px) -> matches nearest of J_20, J_21 (or pair)
    unordered_pairs = []     # (fi, u0, v0, u1, v1, sigma_px)
    skate_pts_rows = []      # (fi, foot, lx, ly, lz, u, v, sigma_px)
    unordered_boots = []     # (fi, u, v, sigma_px) -> matches nearest of left/right boot vamp
    unordered_boot_pairs = []   # (fi, u0, v0, u1, v1, sigma_px)
    unordered_collars = []      # (fi, u, v, sigma_px) -> matches nearest of left/right boot collar
    unordered_collar_pairs = [] # (fi, u0, v0, u1, v1, sigma_px)
    unordered_knees = []        # (fi, u, v, sigma_px)
    unordered_knee_pairs = []   # (fi, u0, v0, u1, v1, sigma_px)
    knee_box_rows = []       # (fi, u_lo, u_hi, v_mid, u_sig, v_sig) -> bounds both knees J_4, J_5
    runner_seg_rows = []     # (fi, foot, u0, v0, u1, v1, sigma_px)
    unordered_runner_segs = []  # (fi, u0, v0, u1, v1, sigma_px)
    runner_band_rows = []    # (fi, foot, u_lo, u_hi, v_bot, sigma_px)
    runner_xspan_rows = []   # (fi, foot, u_lo, u_hi, end_on_flag, sigma_px)
    runner_toe_sign_rows = []  # (fi, foot, sign_x, min_du_px, sigma_px)
    limb_seg_rows = []       # (fi, j_a, j_b, u0, v0, u1, v1, sigma_px)
    unordered_forearm_segs = []  # (fi, u0, v0, u1, v1, sigma_px)
    dual_skate_lrb_rows = [] # (fi, u_lo, u_hi, v_bot, sigma_px)
    low_tip_rows = []        # (fi, u, v, sigma_px)
    hand_ice_rows = []       # (fi, hand, ox, oy, oz, u, v, sigma_px)
    hand_lower_y_rows = []   # (fi, hand, lower_y, sigma_px)
    leg_chain_rows = []      # (fi, foot, u, v, sigma_px) -> 2-segment Hip->Knee->Ankle polyline
    human_face_rows = []     # (fi, part_name, u, v) for shot-level RTMW133 face calibration

    shin_mid_off = (
        np.stack([0.5 * (rest[7] - rest[4]), 0.5 * (rest[8] - rest[5])], axis=0).astype(np.float32)
        if rest is not None
        else np.array([[0.0, -0.185, 0.0], [0.0, -0.185, 0.0]], dtype=np.float32)
    )

    crown_radius_m = float(np.linalg.norm(head_offsets["crown"]))

    excluded_file_pts: set[tuple[str, int]] = {
        (str(ex["file"]), int(ex["pts"]))
        for ex in inline_obs.get("exclude_file_pts", [])
        if isinstance(ex, dict) and "file" in ex and "pts" in ex
    }
    runner_yband_rows = []   # (fi, foot, v_lo, v_hi, sigma_px)

    # Pre-scan reread blocks, revised free-boot sides, revised toe signs, and steel profile replacements
    superseded_by_file: dict[str, set[tuple[int, str]]] = {}
    revised_free_boots: dict[tuple[str, int], str] = {}
    revised_toe_signs: dict[tuple[str, int], int] = {}
    replaced_steel_keys: set[tuple[int, str]] = set()
    loaded_docs = []
    for entry in file_entries:
        rel_name = entry if isinstance(entry, str) else entry["file"]
        fpath = prog_dir / rel_name
        doc = json.loads(fpath.read_text("utf8"))
        loaded_docs.append((entry, fpath, doc))
        if "reread" in doc and isinstance(doc["reread"], dict):
            orig_file = doc["reread"].get("original")
            if orig_file:
                s_set = superseded_by_file.setdefault(str(orig_file), set())
                for r_row in doc["reread"].get("rows", []):
                    if "pts" in r_row and "material" in r_row:
                        s_set.add((int(r_row["pts"]), str(r_row["material"]).lower()))
        for rev_fb in doc.get("revised_free_boot_sides", []):
            if isinstance(rev_fb, dict) and "source" in rev_fb and "pts" in rev_fb and "current" in rev_fb:
                revised_free_boots[(str(rev_fb["source"]), int(rev_fb["pts"]))] = str(rev_fb["current"])
        for rr_turn in doc.get("rereads", []):
            if isinstance(rr_turn, dict) and "original" in rr_turn and "pts" in rr_turn and "revised_toe_screen_sign" in rr_turn:
                revised_toe_signs[(str(rr_turn["original"]), int(rr_turn["pts"]))] = int(rr_turn["revised_toe_screen_sign"])
        for r_row in doc.get("rows", []):
            if isinstance(r_row, dict) and "pts" in r_row and "replace" in r_row:
                for rep_k in r_row["replace"]:
                    replaced_steel_keys.add((int(r_row["pts"]), str(rep_k).lower()))

    def _side_to_foot(val) -> int:
        return 0 if val in (0, "0") or str(val).lower().startswith("l") else 1

    def add_body_pt(fi: int, jid: int, off: np.ndarray, uv, sigma: float = 7.0):
        body_pts_rows.append([float(fi), float(jid), float(off[0]), float(off[1]), float(off[2]), float(uv[0]), float(uv[1]), float(sigma)])

    def add_skate_pt(fi: int, foot: int, loc: np.ndarray, uv, sigma: float = 6.5):
        skate_pts_rows.append([float(fi), float(foot), float(loc[0]), float(loc[1]), float(loc[2]), float(uv[0]), float(uv[1]), float(sigma)])

    def ingest_material_row(fi: int, mat: str, uv, sigma: float = 6.5, cur_fname: str = ""):
        m_low = mat.lower()
        if cur_fname and (int(pts[fi]), m_low) in superseded_by_file.get(cur_fname, set()):
            return
        if isinstance(uv, (list, tuple)) and len(uv) == 1 and isinstance(uv[0], (list, tuple)):
            uv = uv[0]
        if m_low == "crown":
            crown_v_rows.append([float(fi), crown_radius_m, float(uv[1]), 8.5])
        elif m_low in head_offsets:
            add_body_pt(fi, 15, head_offsets[m_low], uv, 5.0)
            if m_low in ("nose", "left_eye", "right_eye"):
                human_face_rows.append((fi, m_low, float(uv[0]), float(uv[1])))
        elif m_low in JOINT_NAME_MAP:
            jid = JOINT_NAME_MAP[m_low]
            sig_j = 14.0 if jid == 0 else (11.0 if jid in (4, 5) else 7.5)
            add_body_pt(fi, jid, np.zeros(3), uv, sig_j)
        elif m_low in ("left_palm", "right_palm", "l_palm", "r_palm"):
            h_id = 0 if m_low.startswith("l") else 1
            add_body_pt(fi, 20 + h_id, palm_heel_local[h_id], uv, max(sigma, 6.5))
        elif m_low in ("left_fingertip", "right_fingertip", "l_fingertip", "r_fingertip", "left_fingertips", "right_fingertips"):
            h_id = 0 if m_low.startswith("l") else 1
            add_body_pt(fi, 20 + h_id, fingertip_local[fi, h_id], uv, max(sigma, 6.5))
        elif m_low in ("left_steel", "right_steel"):
            f_id = 0 if m_low.startswith("left") else 1
            if isinstance(uv[0], (list, tuple)):
                (u0, v0), (u1, v1) = uv[0], uv[-1]
            else:
                u0, v0, u1, v1 = uv[0], uv[1], uv[0], uv[1]
            runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), min(sigma, 5.0)])
        elif m_low in ("left_forearm", "right_forearm", "l_forearm", "r_forearm"):
            ja, jb = (18, 20) if m_low.startswith("l") else (19, 21)
            if len(uv) == 4 and not isinstance(uv[0], (list, tuple)):
                u0, v0, u1, v1 = uv
            else:
                (u0, v0), (u1, v1) = uv[0], uv[-1]
            limb_seg_rows.append([float(fi), float(ja), float(jb), float(u0), float(v0), float(u1), float(v1), max(sigma, 6.0)])
        elif m_low in ("left_shin", "right_shin"):
            f_id = 0 if m_low.startswith("left") else 1
            if len(uv) == 4 and not isinstance(uv[0], (list, tuple)):
                um, vm = 0.5 * (float(uv[0]) + float(uv[2])), 0.5 * (float(uv[1]) + float(uv[3]))
            else:
                um, vm = 0.5 * (float(uv[0][0]) + float(uv[-1][0])), 0.5 * (float(uv[0][1]) + float(uv[-1][1]))
            add_body_pt(fi, 4 + f_id, shin_mid_off[f_id], [um, vm], max(sigma, 7.5))
        elif m_low in ("left_boot", "right_boot"):
            f_id = 0 if m_low.startswith("left") else 1
            add_skate_pt(fi, f_id, vamp_local[f_id], uv, sigma)
        elif m_low in ("left_collar", "right_collar", "l_cuff", "r_cuff"):
            f_id = 0 if m_low.startswith("l") else 1
            add_skate_pt(fi, f_id, collar_local[f_id], uv, sigma)
        elif m_low in ("left_toe", "right_toe"):
            f_id = 0 if m_low.startswith("left") else 1
            add_skate_pt(fi, f_id, toe_local[f_id], uv, sigma)
        elif m_low in ("left_heel", "right_heel"):
            f_id = 0 if m_low.startswith("left") else 1
            add_skate_pt(fi, f_id, heel_local[f_id], uv, sigma)
        elif m_low in ("left_rail", "right_rail"):
            f_id = 0 if m_low.startswith("left") else 1
            if len(uv) == 4 and not isinstance(uv[0], (list, tuple)):
                u0, v0, u1, v1 = uv
            else:
                (u0, v0), (u1, v1) = uv[0], uv[-1]
            runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), min(sigma, 5.0)])

    all_file_row_lists = (
        body_pts_rows, crown_v_rows, unordered_wrists, unordered_pairs, skate_pts_rows,
        unordered_boots, unordered_boot_pairs, unordered_collars, unordered_collar_pairs,
        unordered_knees, unordered_knee_pairs, knee_box_rows, runner_seg_rows,
        unordered_runner_segs, runner_band_rows, runner_xspan_rows, runner_toe_sign_rows,
        limb_seg_rows, unordered_forearm_segs, dual_skate_lrb_rows, low_tip_rows,
        hand_ice_rows, hand_lower_y_rows, leg_chain_rows, runner_yband_rows,
    )

    def _collect_effective_windows(cur_doc: dict, cur_dir: Path, seen_files: set[str]) -> list[dict]:
        own_wins = [w for w in cur_doc.get("windows", []) if isinstance(w, dict)]
        inh = cur_doc.get("inherits")
        if not isinstance(inh, dict) or not inh.get("file"):
            return own_wins
        inh_name = str(inh["file"])
        if inh_name in seen_files:
            return own_wins
        inh_path = cur_dir / inh_name
        if not inh_path.is_file():
            return own_wins
        parent_doc = json.loads(inh_path.read_text("utf8"))
        parent_wins = _collect_effective_windows(parent_doc, cur_dir, seen_files | {inh_name})
        rep_specs = [rw for rw in cur_doc.get("replace_windows", []) if isinstance(rw, dict) and "range" in rw]
        kept_parent = []
        for pw in parent_wins:
            p_side = _side_to_foot(pw.get("side", "right")) if "side" in pw else -1
            pr = pw.get("range")
            drop = False
            if isinstance(pr, (list, tuple)) and len(pr) >= 2:
                pa, pb = float(pr[0]), float(pr[1])
                for rw in rep_specs:
                    r_side = _side_to_foot(rw.get("side", "right")) if "side" in rw else p_side
                    rr = rw["range"]
                    if r_side == p_side and min(pb, float(rr[1])) - max(pa, float(rr[0])) >= -1e-3:
                        drop = True
                        break
                if not drop:
                    for ow in own_wins:
                        o_side = _side_to_foot(ow.get("side", "right")) if "side" in ow else -2
                        orng = ow.get("range")
                        if o_side == p_side and isinstance(orng, (list, tuple)) and len(orng) >= 2:
                            if min(pb, float(orng[1])) - max(pa, float(orng[0])) > 0.02:
                                drop = True
                                break
            if not drop:
                kept_parent.append(pw)
        return kept_parent + own_wins

    for entry, fpath, doc in loaded_docs:
        fn_key = fpath.name
        cur_excl_fis = {pts_map[p_ex] for (f_ex, p_ex) in excluded_file_pts if f_ex == fn_key and p_ex in pts_map}
        snap_lens = [len(lst) for lst in all_file_row_lists] if cur_excl_fis else None
        swap_lr = bool(entry.get("swap_lr", False)) if isinstance(entry, dict) else False

        def _prune_excluded_tail():
            if cur_excl_fis and snap_lens is not None:
                for lst, n0 in zip(all_file_row_lists, snap_lens):
                    if len(lst) > n0:
                        lst[n0:] = [r for r in lst[n0:] if int(r[0]) not in cur_excl_fis]

        def _map_foot(f_raw: int) -> int:
            return (1 - int(f_raw)) if swap_lr else int(f_raw)

        if "source_sha256" in doc and doc["source_sha256"] != expected_source_sha:
            raise ValueError(f"Source SHA mismatch in {fpath.name}")
        tb = doc.get("time_base", doc.get("source_time_base"))
        if tb is not None and tb != "1/12800" and (not isinstance(tb, (list, tuple)) or list(tb) != [1, 12800]):
            raise ValueError(f"Unexpected time_base {tb} in {fpath.name}")

        schema = doc.get("schema", "")
        # 1) Hand-on-ice schema (palm_heel / fingertips)
        if "hand" in doc and ("contact_feature" in doc or "hand_on_ice_s" in doc or schema == "rinkspace.source-hand-ice.v1"):
            h_id = 0 if str(doc["hand"]).lower().startswith("l") else 1
            doc_feat = doc.get("contact_feature")
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                if doc_feat == "palm_heel" or (doc_feat is None and row.get("palm_heel_uv") is not None):
                    uv = row.get("palm_heel_uv", row.get("uv"))
                    off = palm_heel_local[h_id]
                elif doc_feat is not None or row.get("under_fingers_uv") is not None:
                    uv = row.get("under_fingers_uv", row.get("uv"))
                    off = fingertip_local[fi, h_id]
                else:
                    uv = row.get("uv")
                    off = palm_heel_local[h_id]
                if uv is None:
                    continue
                hand_ice_rows.append([float(fi), float(h_id), float(off[0]), float(off[1]), float(off[2]), float(uv[0]), float(uv[1]), 5.5])
            _prune_excluded_tail()
            continue

        if schema == "rinkspace.source-boot-centres.v1":
            for row in doc.get("rows", []):
                p_val = int(row.get("pts", -1))
                if p_val in pts_map and "side" in row and row.get("uv") is not None:
                    f_id = _map_foot(_side_to_foot(row["side"]))
                    sig = max(float(row.get("radius_px", 8.0)) * 0.75, 5.5)
                    add_skate_pt(pts_map[p_val], f_id, vamp_local[f_id], row["uv"], sig)
            _prune_excluded_tail()
            continue

        if schema == "rinkspace.filmed-boot-outline.v1":
            f_id = _map_foot(_side_to_foot(doc.get("material", doc.get("side", "right"))))
            for row in doc.get("rows", []):
                p_val = int(row.get("pts", -1))
                secs = row.get("sections") or []
                if p_val in pts_map and secs:
                    arr_s = np.asarray(secs, dtype=np.float64)
                    if arr_s.ndim == 2 and arr_s.shape[1] == 3:
                        u_m = float(np.mean(0.5 * (arr_s[:, 1] + arr_s[:, 2])))
                        v_m = float(np.mean(arr_s[:, 0]))
                        add_skate_pt(pts_map[p_val], f_id, vamp_local[f_id], [u_m, v_m], 7.5)
            _prune_excluded_tail()
            continue

        # 2) Finishing slide upturned blade (upper_uv = B_pick, lower_uv = B_tail_full)
        if schema == "rinkspace.source-finishing-slide.v1":
            f_id = 0 if doc.get("front_foot", "left") == "left" else 1
            sig = float(doc.get("uncertainty_px", 5.5))
            for row in doc.get("rail_samples", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                if "upper_uv" in row:
                    add_skate_pt(fi, f_id, bpick_local[f_id], row["upper_uv"], sig)
                if "lower_uv" in row:
                    add_skate_pt(fi, f_id, btail_full_local[f_id], row["lower_uv"], sig)
            continue

        # 3) Held straight-leg / overhead catch spin schema
        if schema == "rinkspace.held-straight-leg.v1":
            f_id = 0 if doc["foot"] == "left" else 1
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                rad = max(float(row.get("radius_px", 10.0)) * 0.6, 5.5)
                if "boot" in row:
                    add_skate_pt(fi, f_id, vamp_local[f_id], row["boot"], rad)
                if "collar" in row:
                    add_skate_pt(fi, f_id, collar_local[f_id], row["collar"], rad)
                if "rail" in row:
                    (u0, v0), (u1, v1) = row["rail"]
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.5])
                if "wrists_unordered" in row and len(row["wrists_unordered"]) == 2:
                    (u0, v0), (u1, v1) = row["wrists_unordered"]
                    unordered_pairs.append([float(fi), float(u0), float(v0), float(u1), float(v1), 7.5])
            continue

        # 4) Filmed runner horizontal + bottom band schema & spin-Specific schemas
        if schema == "rinkspace.filmed-runner-extent.v1":
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                f_id = _side_to_foot(row["side"])
                u_lo, u_hi, v_bot = row["visible_band"]
                sig = max(float(row.get("uncertainty_px", 5.0)), 4.0)
                runner_band_rows.append([float(fi), float(f_id), float(u_lo), float(u_hi), float(v_bot), sig])
            continue

        if schema == "rinkspace.visible-glove.v1":
            h_id = _side_to_foot(doc.get("side", "left"))
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                if "near" in row and row["near"] is not None:
                    add_body_pt(fi, 20 + h_id, np.zeros(3), row["near"], 7.5)
                if "far" in row and row["far"] is not None:
                    add_body_pt(fi, 20 + h_id, fingertip_local[fi, h_id], row["far"], 8.5)
            continue

        if schema == "rinkspace.visible-shin-segment.v1":
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map or "visible_centreline" not in row:
                    continue
                fi = pts_map[p_val]
                f_id = _side_to_foot(row.get("foot", doc.get("foot", "left")))
                (u0, v0), (u1, v1) = row["visible_centreline"][0], row["visible_centreline"][-1]
                limb_seg_rows.append([float(fi), float(4 + f_id), float(7 + f_id), float(u0), float(v0), float(u1), float(v1), 6.5])
            continue

        if schema == "rinkspace.filmed-overhead-boot-hold.v1":
            f_id = _side_to_foot(doc.get("foot", "right"))
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                rad = max(float(row.get("reading_radius_px", 8.0)) * 0.75, 5.5)
                if "boot" in row and row["boot"] is not None:
                    add_skate_pt(fi, f_id, vamp_local[f_id], row["boot"], rad)
                if "toe" in row and row["toe"] is not None:
                    add_skate_pt(fi, f_id, toe_local[f_id], row["toe"], rad)
                if "rail" in row and row["rail"] and len(row["rail"]) >= 2:
                    (u0, v0), (u1, v1) = row["rail"][0], row["rail"][-1]
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.5])
                for frag in (row.get("forearm_fragments") or []):
                    if len(frag) >= 2:
                        (u0, v0), (u1, v1) = frag[0], frag[-1]
                        unordered_forearm_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), max(rad, 6.5)])
            continue

        if schema == "rinkspace.sit-skate-reads.v1":
            for row in doc.get("rows", []):
                p_val = int(row["pts"])
                if p_val not in pts_map:
                    continue
                fi = pts_map[p_val]
                if row.get("left_collar") is not None:
                    add_skate_pt(fi, 0, collar_local[0], row["left_collar"], 6.0)
                if row.get("left_steel_point") is not None:
                    u_s, v_s = row["left_steel_point"]
                    runner_seg_rows.append([float(fi), 0.0, float(u_s), float(v_s), float(u_s), float(v_s), 5.0])
                if row.get("right_collar") is not None:
                    add_skate_pt(fi, 1, collar_local[1], row["right_collar"], 6.0)
                if row.get("right_leather") is not None:
                    add_skate_pt(fi, 1, vamp_local[1], row["right_leather"], 6.5)
                if row.get("right_steel_point") is not None:
                    u_s, v_s = row["right_steel_point"]
                    runner_seg_rows.append([float(fi), 1.0, float(u_s), float(v_s), float(u_s), float(v_s), 5.5])
                if row.get("right_toe_steel") is not None:
                    add_skate_pt(fi, 1, bpick_local[1], row["right_toe_steel"], 6.0)
                if row.get("right_heel_steel") is not None:
                    add_skate_pt(fi, 1, btail_full_local[1], row["right_heel_steel"], 6.0)
            continue

        if schema in ("rinkspace.filmed-spin-support.v1", "rinkspace.filmed-support-turns.v1"):
            for row in doc.get("rows", []):
                p_val = int(row.get("pts", -1))
                if p_val not in pts_map or "side" not in row:
                    continue
                fi = pts_map[p_val]
                f_id = _side_to_foot(row["side"])
                sig = max(float(row.get("reading_radius_px", 7.0)) * 0.75, 5.0)
                if row.get("collar") is not None:
                    add_skate_pt(fi, f_id, collar_local[f_id], row["collar"], sig)
                vr = row.get("visible_rail")
                if vr is not None and len(vr) >= 2:
                    (u0, v0), (u1, v1) = vr[0], vr[-1]
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), min(sig, 5.5)])
                tsgn = revised_toe_signs.get((fn_key, p_val), int(row.get("toe_screen_sign", 0)))
                if tsgn != 0:
                    du_min = 12.0 if (vr is not None and abs(float(vr[-1][0]) - float(vr[0][0])) > 26.0) else 5.0
                    runner_toe_sign_rows.append([float(fi), float(f_id), float(np.sign(tsgn)), du_min, sig])
            continue

        if schema == "rinkspace.source-boot-silhouette.v1":
            for row in doc.get("outlines", []):
                p_val = int(row.get("pts", -1))
                if p_val in pts_map and row.get("visible_polygon_uv") and "side" in row:
                    poly = np.asarray(row["visible_polygon_uv"], dtype=np.float64)
                    add_skate_pt(pts_map[p_val], _side_to_foot(row["side"]), vamp_local[_side_to_foot(row["side"])], poly.mean(axis=0), 8.5)
            continue

        # 5) Generic regions / rows / samples / checks / portrait / nose_recheck schemas
        for reg in doc.get("regions", []):
            for row in reg.get("rows", []):
                p_val = int(row["pts"])
                if p_val in pts_map and "material" in row and "uv" in row:
                    ingest_material_row(pts_map[p_val], row["material"], row["uv"], 6.0, fn_key)

        for grp in doc.get("groups", []):
            for row in grp.get("rows", []):
                if not isinstance(row, dict) or "pts" not in row:
                    continue
                p_val = int(row["pts"])
                if p_val in pts_map and "visible_band" in row and "side" in row:
                    u_lo, u_hi, v_bot = row["visible_band"]
                    sig = max(float(row.get("uncertainty_px", 5.0)), 4.0)
                    runner_band_rows.append([float(pts_map[p_val]), float(_side_to_foot(row["side"])), float(u_lo), float(u_hi), float(v_bot), sig])

        for row in doc.get("reads", []):
            if not isinstance(row, dict) or "pts" not in row:
                continue
            p_val = int(row["pts"])
            if p_val in pts_map and "boot_centre_uv" in row:
                u_b, v_b = row["boot_centre_uv"]
                unordered_boots.append([float(pts_map[p_val]), float(u_b), float(v_b), 6.5])

        if "portrait" in doc and isinstance(doc["portrait"], dict):
            for row in doc["portrait"].get("rows", []):
                p_val = int(row["pts"])
                if p_val in pts_map and "material" in row and "uv" in row:
                    ingest_material_row(pts_map[p_val], row["material"], row["uv"], 4.5, fn_key)

        if "reread" in doc and isinstance(doc["reread"], dict):
            for row in doc["reread"].get("rows", []):
                p_val = int(row["pts"])
                if p_val in pts_map and "material" in row and "uv" in row:
                    ingest_material_row(pts_map[p_val], row["material"], row["uv"], 4.0, "")

        if "nose_recheck" in doc and isinstance(doc["nose_recheck"], dict):
            anc = doc["nose_recheck"].get("anchor")
            if isinstance(anc, dict) and int(anc.get("pts", -1)) in pts_map:
                ingest_material_row(pts_map[int(anc["pts"])], "nose", anc["uv"], 4.0, fn_key)
            for row in doc["nose_recheck"].get("rows", []):
                p_val = int(row["pts"])
                if p_val in pts_map and "uv" in row:
                    ingest_material_row(pts_map[p_val], "nose", row["uv"], float(row.get("reading_radius_px", 4.5)), fn_key)

        extra_sample_lists = [doc.get(k, []) for k in ("checks", "samples", "full_fit", "observations", "dense_free")]
        for fl_blk in doc.get("flights", []):
            if isinstance(fl_blk, dict) and isinstance(fl_blk.get("rows"), list):
                extra_sample_lists.append(fl_blk["rows"])
        rev_src = doc.get("reviewed_source")
        if isinstance(rev_src, dict) and isinstance(rev_src.get("additional"), list):
            extra_sample_lists.append(rev_src["additional"])
        for row_list in extra_sample_lists:
            for row in row_list:
                if not isinstance(row, dict) or "pts" not in row:
                    continue
                p_val = int(row["pts"])
                if p_val not in pts_map or (fn_key, p_val) in excluded_file_pts:
                    continue
                fi = pts_map[p_val]
                seg_s = row.get("segment") or row.get("ends_uv") or row.get("segment_uv")
                ft_s = row.get("foot", row.get("side", doc.get("foot", doc.get("side"))))
                if seg_s and ft_s in (0, 1, "0", "1", "left", "right", "L", "R"):
                    f_id = _map_foot(_side_to_foot(ft_s))
                    sig_seg = max(float(row.get("radius_px", row.get("pixel_uncertainty_radius_px", 4.5))), 4.0)
                    if len(seg_s) >= 2:
                        (u0, v0), (u1, v1) = seg_s[0], seg_s[-1]
                        runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), min(sig_seg, 5.5)])
                        if ("ends_uv" in row and str(row.get("kind", "")).lower() == "ends") or bool(row.get("heel_first", False)):
                            add_skate_pt(fi, f_id, btail_full_local[f_id], [u0, v0], 5.6)
                            add_skate_pt(fi, f_id, bpick_local[f_id], [u1, v1], 5.6)
                    else:
                        add_skate_pt(fi, f_id, bmid_local[f_id], seg_s[0], 5.5)
                elif seg_s and len(seg_s) >= 2:
                    (u0, v0), (u1, v1) = seg_s[0], seg_s[-1]
                    sig_seg = max(float(row.get("radius_px", row.get("pixel_uncertainty_radius_px", 5.0))), 4.5)
                    unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), min(sig_seg, 5.5)])
                elif "centre" in row and row["centre"] is not None and (
                    "foot" in row or "raised_foot" in doc or "grip_in_s" in doc or "grasp" in row
                ):
                    f_raw_c = row.get("foot", doc.get("raised_foot", "left"))
                    f_id = _map_foot(_side_to_foot(f_raw_c))
                    loc_c = (0.5 * (collar_local[f_id] + toe_local[f_id])).astype(np.float32) if ("grasp" in row or "grip_in_s" in doc or "dense_free" in doc) else vamp_local[f_id]
                    add_skate_pt(fi, f_id, loc_c, row["centre"], 6.5)
                    if row.get("grasp") is not None:
                        h_gr = _side_to_foot(row.get("grasp_hand", doc.get("grasp_hand", "right")))
                        off_gr = (0.5 * (palm_heel_local[h_gr] + fingertip_local[fi, h_gr])).astype(np.float32)
                        add_body_pt(fi, 20 + h_gr, off_gr, row["grasp"], 6.5)
                        add_skate_pt(fi, f_id, (0.5 * (btail_full_local[f_id] + bmid_local[f_id])).astype(np.float32), row["grasp"], 6.5)
                    if "steel" in row and len(row["steel"]) >= 2:
                        (u0, v0), (u1, v1) = row["steel"][0], row["steel"][-1]
                        runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 4.5])
                elif "boot_centre_uv" in row and row["boot_centre_uv"] is not None:
                    if ft_s in (0, 1, "0", "1", "left", "right", "L", "R"):
                        f_id = _map_foot(_side_to_foot(ft_s))
                        sig_bc = max(float(row.get("sigma_px", row.get("radius_px", 6.5))), 5.0)
                        add_skate_pt(fi, f_id, vamp_local[f_id], row["boot_centre_uv"], sig_bc)
                    else:
                        u_bc, v_bc = row["boot_centre_uv"]
                        unordered_boots.append([float(fi), float(u_bc), float(v_bc), 7.0])
                elif "toe_lower_uv" in row and row["toe_lower_uv"] is not None and ft_s in (0, 1, "0", "1", "left", "right", "L", "R"):
                    f_id = _map_foot(_side_to_foot(ft_s))
                    add_skate_pt(fi, f_id, bpick_local[f_id], row["toe_lower_uv"], max(float(row.get("sigma_px", 6.0)), 5.0))
                    ht_rail = row.get("heel_to_toe_rail_uv")
                    if isinstance(ht_rail, list) and len(ht_rail) >= 2:
                        (u0_h, v0_h), (u1_h, v1_h) = ht_rail[0], ht_rail[-1]
                        runner_seg_rows.append([float(fi), float(f_id), float(u0_h), float(v0_h), float(u1_h), float(v1_h), 5.0])
                        add_skate_pt(fi, f_id, btail_full_local[f_id], [u0_h, v0_h], 6.0)
                        add_skate_pt(fi, f_id, bpick_local[f_id], [u1_h, v1_h], 6.0)
                elif any(k in row for k in ("left_boot_uv", "right_boot_uv", "head_centre_uv")):
                    if row.get("left_boot_uv") is not None:
                        add_skate_pt(fi, _map_foot(0), vamp_local[_map_foot(0)], row["left_boot_uv"], 7.0)
                    if row.get("right_boot_uv") is not None:
                        add_skate_pt(fi, _map_foot(1), vamp_local[_map_foot(1)], row["right_boot_uv"], 7.0)
                    if row.get("head_centre_uv") is not None:
                        add_body_pt(fi, 15, np.zeros(3), row["head_centre_uv"], 7.5)
                elif "knee_ice_uv" in row:
                    kn_ice = row.get("knee_ice_uv") or []
                    kn_sd = str(row.get("knee_side", "image_order")).lower()
                    # Lower knee boundary on ice sits ~11 px below knee joint center J_4 / J_5
                    kn_pts = [[float(xy[0]), float(xy[1]) - 11.0] for xy in kn_ice]
                    if len(kn_pts) == 1 and kn_sd in ("left", "right"):
                        add_body_pt(fi, 4 + _map_foot(_side_to_foot(kn_sd)), np.zeros(3), kn_pts[0], 6.5)
                    elif len(kn_pts) == 2:
                        unordered_knee_pairs.append([float(fi), kn_pts[0][0], kn_pts[0][1], kn_pts[1][0], kn_pts[1][1], 6.5])
                    elif len(kn_pts) == 1:
                        unordered_knees.append([float(fi), kn_pts[0][0], kn_pts[0][1], 6.5])
                    v_rail = row.get("visible_rail_uv") or []
                    if len(v_rail) >= 2:
                        (u0, v0), (u1, v1) = v_rail[0], v_rail[-1]
                        st_sd = str(row.get("steel_side", "unresolved")).lower()
                        if st_sd in ("left", "right"):
                            runner_seg_rows.append([float(fi), float(_map_foot(_side_to_foot(st_sd))), float(u0), float(v0), float(u1), float(v1), 5.0])
                        else:
                            unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), 5.5])
                elif "action" in row and "kind" in row and "uv" in row and ft_s in (0, 1, "0", "1", "left", "right", "L", "R"):
                    f_id = _map_foot(_side_to_foot(ft_s))
                    uv_ak = row["uv"]
                    if isinstance(uv_ak, list) and len(uv_ak) >= 2 and isinstance(uv_ak[0], (list, tuple)):
                        (u0, v0), (u1, v1) = uv_ak[0], uv_ak[-1]
                        runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.0])
                    elif isinstance(uv_ak, list) and len(uv_ak) == 1 and isinstance(uv_ak[0], (list, tuple)):
                        add_skate_pt(fi, f_id, bmid_local[f_id], uv_ak[0], 5.5)
                elif ("part" in row or "material" in row) and "uv" in row:
                    part = row.get("part", row.get("material"))
                    rad = max(float(row.get("reading_radius_px", 7.0)) * 0.55, 5.0)
                    if part == "wrists":
                        uvs = row["uv"]
                        if len(uvs) == 1:
                            unordered_wrists.append([float(fi), float(uvs[0][0]), float(uvs[0][1]), rad])
                        elif len(uvs) == 2:
                            unordered_pairs.append([float(fi), float(uvs[0][0]), float(uvs[0][1]), float(uvs[1][0]), float(uvs[1][1]), rad])
                    elif part == "boots":
                        uvs_b = row["uv"]
                        if len(uvs_b) == 2:
                            unordered_boot_pairs.append([float(fi), float(uvs_b[0][0]), float(uvs_b[0][1]), float(uvs_b[1][0]), float(uvs_b[1][1]), rad])
                        else:
                            for b_uv in uvs_b:
                                unordered_boots.append([float(fi), float(b_uv[0]), float(b_uv[1]), rad])
                    elif part in ("left_fragment", "right_fragment"):
                        f_id = _map_foot(0 if str(part).lower().startswith("l") else 1)
                        (u0, v0), (u1, v1) = row["uv"][0], row["uv"][-1]
                        runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.0])
                    elif part in ("left_extent", "right_extent"):
                        f_id = _map_foot(0 if str(part).lower().startswith("l") else 1)
                        uv_ext = 0.5 * (np.asarray(row["uv"][0], dtype=np.float64) + np.asarray(row["uv"][-1], dtype=np.float64))
                        add_skate_pt(fi, f_id, vamp_local[f_id], uv_ext, 7.5)
                    elif part == "grasp_material":
                        uv_gm = row["uv"][0] if (isinstance(row["uv"], list) and len(row["uv"]) == 1 and isinstance(row["uv"][0], (list, tuple))) else row["uv"]
                        f_id = _map_foot(_side_to_foot(doc.get("raised_foot", "left")))
                        h_gr = _side_to_foot(doc.get("grasp_hand", "right"))
                        off_gr = (0.5 * (palm_heel_local[h_gr] + fingertip_local[fi, h_gr])).astype(np.float32)
                        add_body_pt(fi, 20 + h_gr, off_gr, uv_gm, 6.5)
                        add_skate_pt(fi, f_id, (0.5 * (btail_full_local[f_id] + bmid_local[f_id])).astype(np.float32), uv_gm, 6.5)
                    else:
                        ingest_material_row(fi, part, row["uv"], rad, fn_key)
                        if str(part).lower() in ("left_steel", "right_steel") and ("spin_axis_s" in doc or "right_support" in doc) and isinstance(row["uv"], list) and len(row["uv"]) >= 2 and isinstance(row["uv"][0], (list, tuple)):
                            f_id_d = _map_foot(0 if str(part).lower().startswith("l") else 1)
                            add_skate_pt(fi, f_id_d, btail_full_local[f_id_d], row["uv"][0], 7.0)
                            add_skate_pt(fi, f_id_d, bpick_local[f_id_d], row["uv"][-1], 7.0)
                elif "uv" in row and isinstance(row["uv"], list) and ("膝" in str(doc.get("landmark", "")) or "knee" in str(doc.get("landmark", "")).lower()):
                    kn_u = row["uv"]
                    sig_kn = max(float(row.get("radius_px", 15.0)) * 0.65, 8.5)
                    if len(kn_u) == 2 and isinstance(kn_u[0], (list, tuple)):
                        unordered_knee_pairs.append([float(fi), float(kn_u[0][0]), float(kn_u[0][1]), float(kn_u[1][0]), float(kn_u[1][1]), sig_kn])
                    elif len(kn_u) == 1 and isinstance(kn_u[0], (list, tuple)):
                        unordered_knees.append([float(fi), float(kn_u[0][0]), float(kn_u[0][1]), sig_kn])
                elif any(k in row for k in ("knees", "boots", "wrists", "boot_centres")):
                    if "knees" in row and row["knees"]:
                        kn_l = row["knees"]
                        if len(kn_l) == 2:
                            unordered_knee_pairs.append([float(fi), float(kn_l[0][0]), float(kn_l[0][1]), float(kn_l[1][0]), float(kn_l[1][1]), 9.5])
                        elif len(kn_l) == 1:
                            unordered_knees.append([float(fi), float(kn_l[0][0]), float(kn_l[0][1]), 9.5])
                    for bk_nm in ("boots", "boot_centres"):
                        if bk_nm in row and row[bk_nm]:
                            bt_l = row[bk_nm]
                            ft_names = row.get("feet") or row.get("names")
                            if isinstance(ft_names, list) and len(ft_names) == len(bt_l) and all(isinstance(x, str) for x in ft_names):
                                for fn_s, b_uv in zip(ft_names, bt_l):
                                    f_b = _map_foot(_side_to_foot(fn_s))
                                    add_skate_pt(fi, f_b, vamp_local[f_b], b_uv, 7.0)
                            elif len(bt_l) == 2:
                                unordered_boot_pairs.append([float(fi), float(bt_l[0][0]), float(bt_l[0][1]), float(bt_l[1][0]), float(bt_l[1][1]), 7.5])
                            elif len(bt_l) == 1:
                                unordered_boots.append([float(fi), float(bt_l[0][0]), float(bt_l[0][1]), 7.5])
                    if "uv" in row and isinstance(row["uv"], list) and len(row["uv"]) == 2 and isinstance(row["uv"][0], (list, tuple)) and "knee_sha256" in doc:
                        kn_l2 = row["uv"]
                        ft_names_k = row.get("names") or row.get("feet")
                        if isinstance(ft_names_k, list) and len(ft_names_k) == 2 and all(isinstance(x, str) for x in ft_names_k):
                            for fn_s, k_uv in zip(ft_names_k, kn_l2):
                                add_body_pt(fi, 4 + _map_foot(_side_to_foot(fn_s)), np.zeros(3), k_uv, 9.0)
                        else:
                            unordered_knee_pairs.append([float(fi), float(kn_l2[0][0]), float(kn_l2[0][1]), float(kn_l2[1][0]), float(kn_l2[1][1]), 9.5])
                    if "wrists" in row and row["wrists"]:
                        wr_l = row["wrists"]
                        if len(wr_l) == 2:
                            unordered_pairs.append([float(fi), float(wr_l[0][0]), float(wr_l[0][1]), float(wr_l[1][0]), float(wr_l[1][1]), 7.0])
                        elif len(wr_l) == 1:
                            unordered_wrists.append([float(fi), float(wr_l[0][0]), float(wr_l[0][1]), 7.0])

        for hd_row in doc.get("head", []):
            if isinstance(hd_row, dict) and int(hd_row.get("pts", -1)) in pts_map and "material" in hd_row and "uv" in hd_row:
                uv_hd = hd_row["uv"][0] if (isinstance(hd_row["uv"], list) and len(hd_row["uv"]) == 1 and isinstance(hd_row["uv"][0], (list, tuple))) else hd_row["uv"]
                ingest_material_row(pts_map[int(hd_row["pts"])], str(hd_row["material"]), uv_hd, 6.0, fn_key)

        for ff_row in doc.get("finish_feet", []):
            if isinstance(ff_row, dict) and int(ff_row.get("pts", -1)) in pts_map:
                fi_ff = pts_map[int(ff_row["pts"])]
                for k_lr, f_lr in (("left", 0), ("right", 1)):
                    seg_ff = ff_row.get(k_lr)
                    if isinstance(seg_ff, list) and len(seg_ff) >= 2:
                        (u0, v0), (u1, v1) = seg_ff[0], seg_ff[-1]
                        fm_ff = _map_foot(f_lr)
                        runner_seg_rows.append([float(fi_ff), float(fm_ff), float(u0), float(v0), float(u1), float(v1), 4.5])
                        add_skate_pt(fi_ff, fm_ff, btail_full_local[fm_ff], [u0, v0], 5.5)
                        add_skate_pt(fi_ff, fm_ff, bpick_local[fm_ff], [u1, v1], 5.5)

        for ft_row in doc.get("feet", []):
            if isinstance(ft_row, dict) and int(ft_row.get("pts", -1)) in pts_map and isinstance(ft_row.get("uv"), list) and len(ft_row["uv"]) >= 2:
                fi_ft = pts_map[int(ft_row["pts"])]
                mat_ft = str(ft_row.get("material", "")).lower()
                (u0, v0), (u1, v1) = ft_row["uv"][0], ft_row["uv"][-1]
                if "right" in mat_ft:
                    runner_seg_rows.append([float(fi_ft), float(_map_foot(1)), float(u0), float(v0), float(u1), float(v1), 4.8])
                elif "left" in mat_ft or "outer" in mat_ft:
                    runner_seg_rows.append([float(fi_ft), float(_map_foot(0)), float(u0), float(v0), float(u1), float(v1), 4.8])
                else:
                    unordered_runner_segs.append([float(fi_ft), float(u0), float(v0), float(u1), float(v1), 5.0])

        def _add_unord_collars(fi_c: int, c_list, sig_c: float = 6.5):
            if not c_list:
                return
            if len(c_list) == 2:
                unordered_collar_pairs.append([float(fi_c), float(c_list[0][0]), float(c_list[0][1]), float(c_list[1][0]), float(c_list[1][1]), sig_c])
            else:
                for c_uv in c_list:
                    unordered_collars.append([float(fi_c), float(c_uv[0]), float(c_uv[1]), sig_c])

        # Extra top-level lists in combo / jump / lutz observation documents
        for ap_row in doc.get("approach_exit", []):
            if isinstance(ap_row, dict) and int(ap_row.get("pts", -1)) in pts_map and "mid" in ap_row and "side" in ap_row:
                f_ap = _side_to_foot(ap_row["side"])
                add_skate_pt(pts_map[int(ap_row["pts"])], f_ap, bmid_local[f_ap], ap_row["mid"], 5.5)

        for fr_row in doc.get("free_runner", []):
            if isinstance(fr_row, dict) and int(fr_row.get("pts", -1)) in pts_map and "uv" in fr_row:
                f_fr = 0 if (isinstance(entry, dict) and str(entry.get("free_foot", "left")).lower().startswith("l")) or not isinstance(entry, dict) else 1
                add_skate_pt(pts_map[int(fr_row["pts"])], f_fr, bmid_local[f_fr], fr_row["uv"], 6.0)

        for tl_row in doc.get("toe_landing_detail", []):
            if isinstance(tl_row, dict) and int(tl_row.get("pts", -1)) in pts_map and "outer_lrb" in tl_row:
                u_lo, u_hi, v_bot = tl_row["outer_lrb"]
                sig_lrb = max(float(tl_row.get("blur_band_px", 7.5)), 5.0)
                dual_skate_lrb_rows.append([float(pts_map[int(tl_row["pts"])]), float(u_lo), float(u_hi), float(v_bot), sig_lrb])

        if "combo_exit_runners" in doc and doc["combo_exit_runners"]:
            sup_str = entry.get("landing_foot", doc.get("landing_foot", "right")) if isinstance(entry, dict) else doc.get("landing_foot", "right")
            f_sup_ce = 0 if str(sup_str).lower().startswith("l") else 1
            f_flt_ce = 1 - f_sup_ce
            for ce_row in doc["combo_exit_runners"]:
                if not isinstance(ce_row, dict) or int(ce_row.get("pts", -1)) not in pts_map:
                    continue
                fi_ce = pts_map[int(ce_row["pts"])]
                if ce_row.get("support_cuff") is not None:
                    add_skate_pt(fi_ce, f_sup_ce, collar_local[f_sup_ce], ce_row["support_cuff"], 6.5)
                if ce_row.get("support_rocker") is not None:
                    add_skate_pt(fi_ce, f_sup_ce, bmid_local[f_sup_ce], ce_row["support_rocker"], 5.5)
                if ce_row.get("floating_cuff") is not None:
                    add_skate_pt(fi_ce, f_flt_ce, collar_local[f_flt_ce], ce_row["floating_cuff"], 7.0)
                if ce_row.get("floating_rocker") is not None:
                    add_skate_pt(fi_ce, f_flt_ce, bmid_local[f_flt_ce], ce_row["floating_rocker"], 6.5)
                if ce_row.get("floating_ends") is not None and len(ce_row["floating_ends"]) >= 2:
                    (u0, v0), (u1, v1) = ce_row["floating_ends"][0], ce_row["floating_ends"][-1]
                    runner_seg_rows.append([float(fi_ce), float(f_flt_ce), float(u0), float(v0), float(u1), float(v1), 5.5])

        for lz_row in doc.get("lutz", []):
            if not isinstance(lz_row, dict) or int(lz_row.get("pts", -1)) not in pts_map:
                continue
            fi_lz = pts_map[int(lz_row["pts"])]
            if "cuffs" in lz_row and lz_row["cuffs"]:
                _add_unord_collars(fi_lz, lz_row["cuffs"], 7.0)
            if lz_row.get("low_tip") is not None:
                ut, vt = lz_row["low_tip"]
                low_tip_rows.append([float(fi_lz), float(ut), float(vt), 5.5])

        for wm_row in doc.get("windmill", []):
            if isinstance(wm_row, dict) and int(wm_row.get("pts", -1)) in pts_map and wm_row.get("uv") is not None:
                add_skate_pt(pts_map[int(wm_row["pts"])], 0, bmid_local[0], wm_row["uv"], 5.5)

        for as_row in doc.get("additional_source", []):
            if isinstance(as_row, dict) and int(as_row.get("pts", -1)) in pts_map and as_row.get("boot") is not None and "side" in as_row:
                f_as = _side_to_foot(as_row["side"])
                add_skate_pt(pts_map[int(as_row["pts"])], f_as, vamp_local[f_as], as_row["boot"], 6.5)

        fb_blk = doc.get("free_boot_pixels")
        fb_list = fb_blk.get("rows", []) if isinstance(fb_blk, dict) else (fb_blk if isinstance(fb_blk, list) else [])
        for fb_row in fb_list:
            if not isinstance(fb_row, dict) or int(fb_row.get("pts", -1)) not in pts_map or fb_row.get("boot_centre_uv") is None:
                continue
            p_fb = int(fb_row["pts"])
            f_str_fb = revised_free_boots.get((fn_key, p_fb), fb_row.get("foot", fb_row.get("side")))
            if f_str_fb is not None:
                f_fb = _side_to_foot(f_str_fb)
                rad_fb = float(fb_row.get("radius_px", fb_row.get("reading_radius_px", 10.0)))
                add_skate_pt(pts_map[p_fb], f_fb, vamp_local[f_fb], fb_row["boot_centre_uv"], max(rad_fb * 0.6, 6.0))
            else:
                u_b, v_b = fb_row["boot_centre_uv"]
                unordered_boots.append([float(pts_map[p_fb]), float(u_b), float(v_b), 7.0])

        eff_windows = _collect_effective_windows(doc, prog_dir, {fn_key}) if ("windows" in doc or "inherits" in doc) else []
        for win_blk in eff_windows:
            if not isinstance(win_blk, dict):
                continue
            for obs_row in win_blk.get("observations", []):
                if not isinstance(obs_row, dict) or int(obs_row.get("pts", -1)) not in pts_map:
                    continue
                if "joint" in obs_row and obs_row.get("uv") is not None:
                    jid_w = int(obs_row["joint"])
                    if 0 <= jid_w < 22:
                        sig_w = max(float(obs_row.get("sigma_px", obs_row.get("radius_px", 7.5))), 5.0)
                        add_body_pt(pts_map[int(obs_row["pts"])], jid_w, np.zeros(3), obs_row["uv"], sig_w)
            for rd_row in win_blk.get("reads", []):
                if not isinstance(rd_row, dict):
                    continue
                if "pts" in rd_row:
                    p_rd = int(rd_row["pts"])
                elif "t" in rd_row:
                    p_rd = int(round(float(rd_row["t"]) * 12800.0))
                    if p_rd not in pts_map:
                        if (p_rd - 1) in pts_map:
                            p_rd -= 1
                        elif (p_rd + 1) in pts_map:
                            p_rd += 1
                else:
                    continue
                if p_rd not in pts_map or (fn_key, p_rd) in excluded_file_pts:
                    continue
                fi_rd = pts_map[p_rd]
                f_rd = _map_foot(_side_to_foot(rd_row.get("side", rd_row.get("foot", win_blk.get("side", "right")))))
                sig_rd = max(float(rd_row.get("sigma_px", 4.5)), 3.8)
                ends_rd = rd_row.get("ends_uv") or rd_row.get("segment") or rd_row.get("segment_uv")
                if isinstance(ends_rd, list) and len(ends_rd) >= 2:
                    (u0_r, v0_r), (u1_r, v1_r) = ends_rd[0], ends_rd[-1]
                    runner_seg_rows.append([float(fi_rd), float(f_rd), float(u0_r), float(v0_r), float(u1_r), float(v1_r), min(sig_rd, 5.5)])
                    if bool(rd_row.get("heel_first", False)):
                        add_skate_pt(fi_rd, f_rd, btail_full_local[f_rd], [u0_r, v0_r], max(sig_rd + 0.6, 4.8))
                        add_skate_pt(fi_rd, f_rd, bpick_local[f_rd], [u1_r, v1_r], max(sig_rd + 0.6, 4.8))
                elif isinstance(rd_row.get("runner_y_band"), (list, tuple)) and len(rd_row["runner_y_band"]) >= 2:
                    vy0, vy1 = float(rd_row["runner_y_band"][0]), float(rd_row["runner_y_band"][1])
                    runner_yband_rows.append([float(fi_rd), float(f_rd), min(vy0, vy1), max(vy0, vy1), max(sig_rd, 4.0)])

        def _iter_action_rows(act_items):
            for it_a in act_items:
                if isinstance(it_a, dict):
                    if "pts" in it_a:
                        yield it_a
                    for sub_k in ("rows", "frames", "samples"):
                        if isinstance(it_a.get(sub_k), list):
                            yield from _iter_action_rows(it_a[sub_k])

        for act_row in _iter_action_rows(doc.get("actions", [])):
            p_act = int(act_row.get("pts", -1))
            if p_act not in pts_map:
                continue
            fi_act = pts_map[p_act]
            if isinstance(act_row.get("uv"), dict):
                for m_nm, m_uv in act_row["uv"].items():
                    if m_uv is not None:
                        ingest_material_row(fi_act, m_nm, m_uv, 6.5, fn_key)
            for st_k, f_st in (("left_steel_ends", 0), ("right_steel_ends", 1)):
                if act_row.get(st_k) and len(act_row[st_k]) >= 1:
                    (u0, v0), (u1, v1) = act_row[st_k][0], act_row[st_k][-1]
                    runner_seg_rows.append([float(fi_act), float(_map_foot(f_st)), float(u0), float(v0), float(u1), float(v1), 5.0])
            for tk_nm in ("left_toe", "right_toe"):
                if act_row.get(tk_nm) is not None:
                    ingest_material_row(fi_act, tk_nm, act_row[tk_nm], 6.0, fn_key)
            for cs_k, f_cs in (("left_colour_seam", 0), ("right_colour_seam", 1)):
                if act_row.get(cs_k) is not None:
                    f_m = _map_foot(f_cs)
                    add_skate_pt(fi_act, f_m, collar_local[f_m], act_row[cs_k], 6.0)

        for st_top in doc.get("steel", []):
            if not isinstance(st_top, dict) or int(st_top.get("pts", -1)) not in pts_map:
                continue
            fi_st = pts_map[int(st_top["pts"])]
            for k_lr, f_lr in (("left", 0), ("right", 1)):
                seg_lr = st_top.get(k_lr)
                if isinstance(seg_lr, list) and len(seg_lr) >= 1 and isinstance(seg_lr[0], (list, tuple)):
                    (u0, v0), (u1, v1) = seg_lr[0], seg_lr[-1]
                    runner_seg_rows.append([float(fi_st), float(_map_foot(f_lr)), float(u0), float(v0), float(u1), float(v1), 5.0])
            if "side" in st_top and isinstance(st_top.get("uv"), (list, tuple)) and len(st_top["uv"]) == 2 and not isinstance(st_top["uv"][0], (list, tuple)):
                if str(st_top["side"]).lower() != "both":
                    f_st_m = _map_foot(_side_to_foot(st_top["side"]))
                    add_skate_pt(fi_st, f_st_m, bmid_local[f_st_m], st_top["uv"], 5.5)

        for bd_top in doc.get("body", []):
            if not isinstance(bd_top, dict) or int(bd_top.get("pts", -1)) not in pts_map:
                continue
            fi_bd = pts_map[int(bd_top["pts"])]
            for k_bm in ("left_boot", "right_boot", "left_knee", "right_knee", "left_wrist", "right_wrist", "head", "pelvis"):
                if bd_top.get(k_bm) is not None:
                    ingest_material_row(fi_bd, k_bm, bd_top[k_bm], 6.5, fn_key)

        for hold_blk in doc.get("holds", []):
            if not isinstance(hold_blk, dict):
                continue
            f_sup_h = _map_foot(_side_to_foot(hold_blk.get("side", hold_blk.get("support", "left"))))
            f_fr_h = 1 - f_sup_h
            for h_row in hold_blk.get("rows", []):
                if not isinstance(h_row, dict) or int(h_row.get("pts", -1)) not in pts_map:
                    continue
                fi_h = pts_map[int(h_row["pts"])]
                for sec_h in (h_row.get("sections") or []):
                    if isinstance(sec_h, (list, tuple)) and len(sec_h) == 3:
                        vy_h, u0_h, u1_h = float(sec_h[0]), float(sec_h[1]), float(sec_h[2])
                        leg_chain_rows.append([float(fi_h), float(f_sup_h), 0.5 * (u0_h + u1_h), vy_h, max(0.25 * abs(u1_h - u0_h), 6.5)])
                for k_hm in ("pelvis", "head", "left_knee", "right_knee", "left_wrist", "right_wrist", "left_boot", "right_boot"):
                    if h_row.get(k_hm) is not None:
                        ingest_material_row(fi_h, k_hm, h_row[k_hm], 7.0, fn_key)
                if h_row.get("free_boot") is not None:
                    add_skate_pt(fi_h, f_fr_h, vamp_local[f_fr_h], h_row["free_boot"], 6.5)
                if h_row.get("free_knee") is not None:
                    add_body_pt(fi_h, 4 + f_fr_h, np.zeros(3), h_row["free_knee"], 7.5)

        for row in doc.get("rows", []):
            if not isinstance(row, dict) or "pts" not in row:
                continue
            p_val = int(row["pts"])
            if p_val not in pts_map:
                continue
            fi = pts_map[p_val]
            if "material" in row and "uv" in row:
                ingest_material_row(fi, row["material"], row["uv"], 5.5, fn_key)
            elif isinstance(row.get("uv"), dict):
                for m_name, uv_val in row["uv"].items():
                    if uv_val is not None:
                        ingest_material_row(fi, m_name, uv_val, 5.5, fn_key)
            elif "marks" in row and isinstance(row["marks"], dict):
                band = max(float(row.get("band_px", 12.0)) * 0.65, 6.5)
                for m_name, uv in row["marks"].items():
                    ingest_material_row(fi, m_name, uv, band, fn_key)
            elif "joints" in row and isinstance(row["joints"], dict):
                for j_str, uv in row["joints"].items():
                    jid = int(j_str)
                    if 0 <= jid < 22:
                        add_body_pt(fi, jid, np.zeros(3), uv, 7.0)
                if "left_collar" in row:
                    add_skate_pt(fi, 0, collar_local[0], row["left_collar"], 6.5)
                if "right_collar" in row:
                    add_skate_pt(fi, 1, collar_local[1], row["right_collar"], 6.5)
            elif any(k in row for k in ("ls", "rs", "le", "re")):
                for k_nm, jid, sig_j in (("ls", 16, 6.0), ("rs", 17, 6.0), ("le", 18, 7.5), ("re", 19, 7.5)):
                    if k_nm in row and row[k_nm] is not None:
                        add_body_pt(fi, jid, np.zeros(3), row[k_nm], sig_j)
            elif "fragment" in row and ("foot" in row or (isinstance(entry, dict) and "foot" in entry)):
                f_str_fr = row.get("foot", entry.get("foot") if isinstance(entry, dict) else "left")
                f_id = 0 if str(f_str_fr).lower().startswith("l") else 1
                (u0, v0), (u1, v1) = row["fragment"][0], row["fragment"][-1]
                sig_fr = 6.5 if "blurred" in str(row.get("material", "")).lower() else 4.5
                runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig_fr])
            elif any(k in row for k in ("lt", "lh", "lr", "rt", "rh", "rr")):
                if "lt" in row and row["lt"] is not None and (p_val, "lt") not in replaced_steel_keys:
                    add_skate_pt(fi, 0, bpick_local[0], row["lt"], 5.5)
                if "lh" in row and row["lh"] is not None and (p_val, "lh") not in replaced_steel_keys:
                    add_skate_pt(fi, 0, btail_full_local[0], row["lh"], 6.0)
                if "lr" in row and row["lr"] is not None and len(row["lr"]) >= 2:
                    (u0, v0), (u1, v1) = row["lr"][0], row["lr"][-1]
                    runner_seg_rows.append([float(fi), 0.0, float(u0), float(v0), float(u1), float(v1), 4.5])
                if "rt" in row and row["rt"] is not None and (p_val, "rt") not in replaced_steel_keys:
                    add_skate_pt(fi, 1, bpick_local[1], row["rt"], 5.5)
                if "rh" in row and row["rh"] is not None and (p_val, "rh") not in replaced_steel_keys:
                    add_skate_pt(fi, 1, btail_full_local[1], row["rh"], 6.0)
                if "rr" in row and row["rr"] is not None and len(row["rr"]) >= 2:
                    (u0, v0), (u1, v1) = row["rr"][0], row["rr"][-1]
                    runner_seg_rows.append([float(fi), 1.0, float(u0), float(v0), float(u1), float(v1), 4.5])
            elif "centre_x_limits" in row and "height" in row:
                u_lo, u_hi = row["centre_x_limits"]
                v_mid = float(row["height"])
                u_sig = max(float(row.get("x_band", 7.0)), 5.0)
                v_sig = max(float(row.get("y_band", 15.0)), 8.0)
                knee_box_rows.append([float(fi), float(u_lo), float(u_hi), v_mid, u_sig, v_sig])
            elif "knee" in row and "collar" in row and "rail" in row:
                f_str = entry.get("foot", doc.get("foot", "right")) if isinstance(entry, dict) else doc.get("foot", "right")
                f_id = 0 if str(f_str).lower().startswith("l") else 1
                add_body_pt(fi, 4 + f_id, np.zeros(3), row["knee"], 9.5)
                add_skate_pt(fi, f_id, collar_local[f_id], row["collar"], 6.5)
                r_uv = row["rail"]
                if len(r_uv) == 4 and not isinstance(r_uv[0], (list, tuple)):
                    u0, v0, u1, v1 = r_uv
                else:
                    (u0, v0), (u1, v1) = r_uv[0], r_uv[-1]
                runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 4.5])
            elif "visible_uv" in row and "side" in row and row["side"] is not None:
                f_id = _side_to_foot(row["side"])
                if len(row["visible_uv"]) >= 2:
                    (u0, v0), (u1, v1) = row["visible_uv"][0], row["visible_uv"][-1]
                    sig = max(float(row.get("radius_px", 4.5)), 4.0)
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig])
            elif ("steel_uv" in row or "boot" in row) and "side" in row and row["side"] is not None:
                f_id = _side_to_foot(row["side"])
                s_uv = row.get("steel_uv")
                if s_uv is not None and len(s_uv) >= 2:
                    (u0, v0), (u1, v1) = s_uv[0], s_uv[-1]
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 4.5])
                if "boot" in row and row["boot"] is not None:
                    add_skate_pt(fi, f_id, vamp_local[f_id], row["boot"], float(row.get("reader_radius_px", 6.0)))
            elif "visible_band" in row and ("side" in row or "side" in doc):
                f_id = _side_to_foot(row.get("side", doc.get("side", 0)))
                u_lo, u_hi, v_bot = row["visible_band"]
                sig = max(float(row.get("uncertainty_px", 5.0)), 4.0)
                runner_band_rows.append([float(fi), float(f_id), float(u_lo), float(u_hi), float(v_bot), sig])
                tsgn_vb = int(row.get("toe_x_sign", row.get("toe_direction", 0)) or 0)
                if tsgn_vb != 0:
                    du_m = 12.0 if (float(u_hi) - float(u_lo)) > 26.0 else 5.0
                    runner_toe_sign_rows.append([float(fi), float(f_id), float(np.sign(tsgn_vb)), du_m, sig])
            elif "range_x" in row and ("side" in row or "side" in doc):
                f_id = _side_to_foot(row.get("side", doc.get("side", 0)))
                u_lo, u_hi = row["range_x"]
                is_end = 1.0 if bool(row.get("end_on", False)) else 0.0
                sig = max(float(row.get("band_px", 5.0)), 4.0)
                runner_xspan_rows.append([float(fi), float(f_id), float(u_lo), float(u_hi), is_end, sig])
                td_rx = int(row.get("toe_direction", row.get("toe_x_sign", 0)) or 0)
                if td_rx != 0 and is_end < 0.5:
                    du_m = 12.0 if (float(u_hi) - float(u_lo)) > 26.0 else 5.0
                    runner_toe_sign_rows.append([float(fi), float(f_id), float(np.sign(td_rx)), du_m, sig])
            elif "mid_x" in row and "lower_y" in row and ("side" in row or "side" in doc):
                f_id = _side_to_foot(row.get("side", doc.get("side", 1)))
                sig = max(float(row.get("band_px", 3.0)) * 1.35, 4.0)
                add_skate_pt(fi, f_id, bmid_local[f_id], [row["mid_x"], row["lower_y"]], sig)
            elif "rail_uv" in row and row["rail_uv"] and len(row["rail_uv"]) >= 2:
                f_raw_ru = row.get("side", doc.get("side", entry.get("side", 1) if isinstance(entry, dict) else 1))
                f_id = _side_to_foot(f_raw_ru)
                (u0, v0), (u1, v1) = row["rail_uv"][0], row["rail_uv"][-1]
                sig = max(float(row.get("tolerance_y_px", 3.5)) * 1.3, 4.5)
                runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig])
            elif any(k in row for k in ("left_elbow", "right_elbow", "left_palm", "right_palm")):
                for k_arm in ("left_elbow", "right_elbow", "left_palm", "right_palm"):
                    if row.get(k_arm) is not None:
                        ingest_material_row(fi, k_arm, row[k_arm], 7.0, fn_key)
            elif "contact" in row or "opposite_palm" in row or ("elbow" in row and "collar" not in row):
                c_raw = doc.get("side", entry.get("catch_side", "right") if isinstance(entry, dict) else "right")
                f_cat = _side_to_foot(c_raw)
                h_opp = 1 - f_cat
                if row.get("boot") is not None:
                    add_skate_pt(fi, f_cat, vamp_local[f_cat], row["boot"], 6.5)
                if row.get("contact") is not None:
                    add_body_pt(fi, 20 + f_cat, palm_heel_local[f_cat], row["contact"], 6.5)
                    add_skate_pt(fi, f_cat, 0.5 * (btail_full_local[f_cat] + bmid_local[f_cat]), row["contact"], 6.5)
                if row.get("opposite_palm") is not None:
                    add_body_pt(fi, 20 + h_opp, palm_heel_local[h_opp], row["opposite_palm"], 7.0)
                if row.get("elbow") is not None:
                    add_body_pt(fi, 18 + h_opp, np.zeros(3), row["elbow"], 7.5)
            elif "part" in row and "uv" in row:
                p_nm = str(row["part"]).lower()
                br_s = float(row.get("bracket_s", 0.02 if int(row.get("sources", 1)) >= 2 else 0.08))
                sig_fl = 7.0 if br_s <= 0.035 else 10.5
                c_raw = doc.get("side", entry.get("catch_side", "right") if isinstance(entry, dict) else "right")
                f_cat = _side_to_foot(c_raw)
                h_opp = 1 - f_cat
                if p_nm == "boot":
                    add_skate_pt(fi, f_cat, vamp_local[f_cat], row["uv"], sig_fl)
                elif p_nm == "contact":
                    add_body_pt(fi, 20 + f_cat, palm_heel_local[f_cat], row["uv"], sig_fl)
                    add_skate_pt(fi, f_cat, 0.5 * (btail_full_local[f_cat] + bmid_local[f_cat]), row["uv"], sig_fl)
                elif p_nm == "opposite_palm":
                    add_body_pt(fi, 20 + h_opp, palm_heel_local[h_opp], row["uv"], sig_fl)
                elif p_nm == "elbow":
                    add_body_pt(fi, 18 + h_opp, np.zeros(3), row["uv"], sig_fl)
                else:
                    ingest_material_row(fi, p_nm, row["uv"], sig_fl, fn_key)
            elif "inner_uv" in row and "lower_fragment_uv" in row:
                f_id = (0 if entry.get("foot", "left") == "left" else 1) if isinstance(entry, dict) else 0
                u0, v0 = row["inner_uv"]
                u1, v1 = row["lower_fragment_uv"]
                runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.0])
            elif "pixel" in row and "side" in row:
                f_id = _side_to_foot(row["side"])
                add_skate_pt(fi, f_id, bmid_local[f_id], row["pixel"], 4.5)
            elif "side" in row and row["side"] is not None and any(k in row for k in ("toe", "heel", "collar", "tail", "pick")):
                f_id = _side_to_foot(row["side"])
                if "collar" in row:
                    add_skate_pt(fi, f_id, collar_local[f_id], row["collar"], 6.0)
                if "heel" in row:
                    add_skate_pt(fi, f_id, heel_local[f_id], row["heel"], 6.0)
                if "toe" in row:
                    add_skate_pt(fi, f_id, toe_local[f_id], row["toe"], 6.0)
                if "tail" in row:
                    add_skate_pt(fi, f_id, btail_full_local[f_id], row["tail"], 5.5)
                if "pick" in row:
                    add_skate_pt(fi, f_id, bpick_local[f_id], row["pick"], 5.5)
            elif "r_cuff" in row or "r_rail" in row or "l_rail" in row:
                if "r_cuff" in row:
                    add_skate_pt(fi, 1, collar_local[1], row["r_cuff"], 6.0)
                if "l_cuff" in row:
                    add_skate_pt(fi, 0, collar_local[0], row["l_cuff"], 6.0)
                if "r_rail" in row:
                    (u0, v0), (u1, v1) = row["r_rail"]
                    runner_seg_rows.append([float(fi), 1.0, float(u0), float(v0), float(u1), float(v1), 4.5])
                if "l_rail" in row:
                    (u0, v0), (u1, v1) = row["l_rail"]
                    runner_seg_rows.append([float(fi), 0.0, float(u0), float(v0), float(u1), float(v1), 5.5])
            elif "outer_lrb" in row and row["outer_lrb"] is not None:
                u_lo, u_hi, v_bot = row["outer_lrb"]
                sig_lrb = max(float(row.get("blur_band_px", 7.0)), 5.0)
                dual_skate_lrb_rows.append([float(fi), float(u_lo), float(u_hi), float(v_bot), sig_lrb])
            elif "anchors" in row and isinstance(row["anchors"], dict):
                for m_nm, m_uv in row["anchors"].items():
                    if m_uv is not None:
                        ingest_material_row(fi, m_nm, m_uv, 9.5, fn_key)
            elif "uv" in row and isinstance(row["uv"], dict):
                rad_map = row.get("radius_px", {}) if isinstance(row.get("radius_px"), dict) else {}
                for m_nm, m_uv in row["uv"].items():
                    if m_uv is not None:
                        base_k = m_nm.split("_")[-1]
                        sig_m = max(float(rad_map.get(base_k, 8.5)) * 0.75, 6.0)
                        ingest_material_row(fi, m_nm, m_uv, sig_m, fn_key)
            elif "mid" in row and "side" in row and row["side"] is not None:
                f_id = _side_to_foot(row["side"])
                add_skate_pt(fi, f_id, bmid_local[f_id], row["mid"], 5.5)
            elif "right_runner" in row and row["right_runner"] is not None:
                add_skate_pt(fi, 1, bmid_local[1], row["right_runner"], 5.0)
            elif "left_runner" in row and row["left_runner"] is not None:
                add_skate_pt(fi, 0, bmid_local[0], row["left_runner"], 5.0)
            elif "pair_uv" in row and row["pair_uv"] is not None:
                u_p, v_p = row["pair_uv"]
                sig_p = max(float(row.get("pair_radius_px", 14.0)) * 0.65, 8.0)
                unordered_boots.append([float(fi), float(u_p), float(v_p), sig_p])
            elif "left_uv" in row or "right_uv" in row:
                if row.get("left_uv") is not None:
                    f_l = _map_foot(0)
                    add_skate_pt(fi, f_l, vamp_local[f_l], row["left_uv"], 6.8)
                if row.get("right_uv") is not None:
                    f_r = _map_foot(1)
                    add_skate_pt(fi, f_r, vamp_local[f_r], row["right_uv"], 6.8)
            elif "uv" in row and "side" in row and row["side"] is not None and isinstance(row["uv"], list) and len(row["uv"]) >= 2 and isinstance(row["uv"][0], (list, tuple)):
                sd_raw = row["uv_side"] if "uv_side" in row else row["side"]
                (u0, v0), (u1, v1) = row["uv"][0], row["uv"][-1]
                sig_rs = max(float(row.get("reading_radius_px", 6.0)) * 0.75, 4.5)
                if sd_raw in (-1, "-1") or str(sd_raw).lower() in ("both", "unresolved", "unordered"):
                    unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), sig_rs])
                else:
                    f_id = _map_foot(_side_to_foot(sd_raw))
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig_rs])
            elif "uv" in row and "side" in row and row["side"] is not None and isinstance(row["uv"], list) and len(row["uv"]) == 1 and isinstance(row["uv"][0], (list, tuple)):
                sd_raw = row["uv_side"] if "uv_side" in row else row["side"]
                pt_uv = row["uv"][0]
                ph_str = str(row.get("phase", ""))
                if sd_raw in (-1, "-1") or str(sd_raw).lower() in ("both", "unresolved", "unordered"):
                    if ph_str.endswith("L"):
                        f_ph = _map_foot(0)
                        add_skate_pt(fi, f_ph, bpick_local[f_ph], pt_uv, 5.5)
                    elif ph_str.endswith("R"):
                        f_ph = _map_foot(1)
                        add_skate_pt(fi, f_ph, bpick_local[f_ph], pt_uv, 5.5)
                    else:
                        unordered_runner_segs.append([float(fi), float(pt_uv[0]), float(pt_uv[1]), float(pt_uv[0]), float(pt_uv[1]), 5.5])
                else:
                    f_pv = _map_foot(_side_to_foot(sd_raw))
                    loc_pv = bpick_local[f_pv] if str(row.get("kind", "")).lower() == "visible_tip" else bmid_local[f_pv]
                    add_skate_pt(fi, f_pv, loc_pv, pt_uv, 5.0)
            elif "uv" in row and "side" in row and row["side"] is not None and isinstance(row["uv"], (list, tuple)) and len(row["uv"]) == 2 and not isinstance(row["uv"][0], (list, tuple)):
                if row["side"] not in (-1, "-1") and str(row["side"]).lower() not in ("both", "unresolved", "unordered"):
                    f_pv = _map_foot(_side_to_foot(row["side"]))
                    add_skate_pt(fi, f_pv, bmid_local[f_pv], row["uv"], 6.0)
            elif "collar_pixels" in row and row["collar_pixels"]:
                _add_unord_collars(fi, row["collar_pixels"], 6.5)
            elif schema != "rinkspace.filmed-jump-sleeves.v1" and ("cuffs" in row or "shins" in row or "rails" in row):
                if "cuffs" in row and row["cuffs"]:
                    _add_unord_collars(fi, row["cuffs"], 6.5)
                if "rails" in row and row["rails"]:
                    for r_seg in row["rails"]:
                        if len(r_seg) >= 2:
                            (u0, v0), (u1, v1) = r_seg[0], r_seg[-1]
                            unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), 5.0])
            elif "boots" in row and isinstance(row["boots"], list) and row["boots"] and isinstance(row["boots"][0], dict):
                c_col = [b_it["collar"] for b_it in row["boots"] if b_it.get("collar") is not None]
                _add_unord_collars(fi, c_col, 6.5)
                for b_it in row["boots"]:
                    st_seg = b_it.get("whole_steel") or b_it.get("steel")
                    if st_seg is not None and len(st_seg) >= 2:
                        (u0, v0), (u1, v1) = st_seg[0], st_seg[-1]
                        sig_st = max(float(b_it.get("end_band_px", 5.5)) * 0.8, 4.5)
                        unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), sig_st])
            elif "visible_rails" in row:
                f_vr = row.get("side")
                f_vr_i = _side_to_foot(f_vr) if f_vr is not None else None
                for r_seg in (row["visible_rails"] or []):
                    if len(r_seg) >= 2:
                        (u0, v0), (u1, v1) = r_seg[0], r_seg[-1]
                        if f_vr_i is not None:
                            runner_seg_rows.append([float(fi), float(f_vr_i), float(u0), float(v0), float(u1), float(v1), 4.5])
                        else:
                            unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), 5.0])
                if row.get("cuff") is not None:
                    if f_vr_i is not None:
                        add_skate_pt(fi, f_vr_i, collar_local[f_vr_i], row["cuff"], 6.5)
                    else:
                        _add_unord_collars(fi, [row["cuff"]], 6.5)
            elif "ankle" in row and "forefoot" in row and (isinstance(entry, dict) and "foot" in entry):
                f_id = 0 if str(entry["foot"]).lower().startswith("l") else 1
                if row["ankle"] is not None:
                    add_skate_pt(fi, f_id, collar_local[f_id], row["ankle"], 7.0)
                if row["forefoot"] is not None:
                    add_skate_pt(fi, f_id, toe_local[f_id], row["forefoot"], 7.5)
            elif "boot_center" in row and row["boot_center"] is not None and (isinstance(entry, dict) and "foot" in entry):
                f_id = 0 if str(entry["foot"]).lower().startswith("l") else 1
                add_skate_pt(fi, f_id, vamp_local[f_id], row["boot_center"], 7.5)
            elif "xy" in row and isinstance(entry, dict) and "joint" in entry:
                sig_xy = max(float(row.get("uncertainty_px", 11.0)) * 0.8, 6.5)
                ingest_material_row(fi, str(entry["joint"]), row["xy"], sig_xy, fn_key)
            elif "knee" in row and isinstance(entry, dict) and "support_foot" in entry:
                f_sup_k = 0 if str(entry["support_foot"]).lower().startswith("l") else 1
                sig_kn = max(float(row.get("band_px", 11.0)) * 0.85, 7.5)
                add_body_pt(fi, 4 + f_sup_k, np.zeros(3), row["knee"], sig_kn)
                if row.get("free_knee_region_center") is not None:
                    add_body_pt(fi, 4 + (1 - f_sup_k), np.zeros(3), row["free_knee_region_center"], 15.0)
            elif "sections" in row and isinstance(row["sections"], list) and row["sections"] and len(row["sections"][0]) == 5:
                for sec_it in row["sections"]:
                    if len(sec_it) == 5:
                        v_sec, ua0, ua1, ub0, ub1 = [float(x) for x in sec_it]
                        leg_chain_rows.append([float(fi), float(_map_foot(0)), 0.5 * (ua0 + ua1), v_sec, max(0.22 * abs(ua1 - ua0), 6.5)])
                        leg_chain_rows.append([float(fi), float(_map_foot(1)), 0.5 * (ub0 + ub1), v_sec, max(0.22 * abs(ub1 - ub0), 6.5)])
                for k_lr, f_lr in (("left", 0), ("right", 1)):
                    seg_lr = row.get(k_lr)
                    if isinstance(seg_lr, list) and len(seg_lr) >= 1 and isinstance(seg_lr[0], (list, tuple)):
                        (u0, v0), (u1, v1) = seg_lr[0], seg_lr[-1]
                        runner_seg_rows.append([float(fi), float(_map_foot(f_lr)), float(u0), float(v0), float(u1), float(v1), 4.5])
            elif ("left" in row or "right" in row) and any(
                isinstance(row.get(k_lr), list) and len(row[k_lr]) >= 1 and isinstance(row[k_lr][0], (list, tuple))
                for k_lr in ("left", "right")
            ):
                for k_lr, f_lr in (("left", 0), ("right", 1)):
                    seg_lr = row.get(k_lr)
                    if isinstance(seg_lr, list) and len(seg_lr) >= 1 and isinstance(seg_lr[0], (list, tuple)):
                        (u0, v0), (u1, v1) = seg_lr[0], seg_lr[-1]
                        runner_seg_rows.append([float(fi), float(_map_foot(f_lr)), float(u0), float(v0), float(u1), float(v1), 4.5])
            elif "feet" in row or ("knees" in row and not isinstance(entry, dict)):
                feet_l = row.get("feet") or []
                fids_l = row.get("foot_ids")
                if isinstance(fids_l, list) and len(fids_l) == len(feet_l) and all(x is not None for x in fids_l):
                    for uv_f, fid_f in zip(feet_l, fids_l):
                        f_mf = _map_foot(_side_to_foot(fid_f))
                        add_skate_pt(fi, f_mf, vamp_local[f_mf], uv_f, 6.5)
                elif len(feet_l) == 2:
                    unordered_boot_pairs.append([float(fi), float(feet_l[0][0]), float(feet_l[0][1]), float(feet_l[1][0]), float(feet_l[1][1]), 7.0])
                elif len(feet_l) == 1:
                    unordered_boots.append([float(fi), float(feet_l[0][0]), float(feet_l[0][1]), 7.0])

                knees_l = row.get("knees") or []
                kids_l = row.get("knee_ids")
                if isinstance(kids_l, list) and len(kids_l) == len(knees_l) and all(x is not None for x in kids_l):
                    for uv_k, kid_k in zip(knees_l, kids_l):
                        f_mk = _map_foot(_side_to_foot(kid_k))
                        add_body_pt(fi, 4 + f_mk, np.zeros(3), uv_k, 7.5)
                elif len(knees_l) == 2:
                    unordered_knee_pairs.append([float(fi), float(knees_l[0][0]), float(knees_l[0][1]), float(knees_l[1][0]), float(knees_l[1][1]), 8.0])
                elif len(knees_l) == 1:
                    unordered_knees.append([float(fi), float(knees_l[0][0]), float(knees_l[0][1]), 8.0])

                vs_air = row.get("visible_steel") or []
                if isinstance(fids_l, list) and len(fids_l) == len(vs_air) and all(x is not None for x in fids_l):
                    for seg_s, fid_s in zip(vs_air, fids_l):
                        if isinstance(seg_s, list) and len(seg_s) >= 1 and isinstance(seg_s[0], (list, tuple)):
                            (u0, v0), (u1, v1) = seg_s[0], seg_s[-1]
                            runner_seg_rows.append([float(fi), float(_map_foot(_side_to_foot(fid_s))), float(u0), float(v0), float(u1), float(v1), 4.5])
                elif (
                    isinstance(fids_l, list)
                    and len(fids_l) == 2
                    and len(feet_l) == 2
                    and len(vs_air) == 1
                    and isinstance(vs_air[0], list)
                    and len(vs_air[0]) >= 1
                    and all(x is not None for x in fids_l)
                ):
                    mid_vs = np.mean(np.asarray(vs_air[0], dtype=np.float64), axis=0)
                    d0_vs = float(np.linalg.norm(mid_vs - np.asarray(feet_l[0], dtype=np.float64)))
                    d1_vs = float(np.linalg.norm(mid_vs - np.asarray(feet_l[1], dtype=np.float64)))
                    if abs(d0_vs - d1_vs) > 25.0:
                        k_vs_best = 0 if d0_vs < d1_vs else 1
                        (u0, v0), (u1, v1) = vs_air[0][0], vs_air[0][-1]
                        runner_seg_rows.append([float(fi), float(_map_foot(_side_to_foot(fids_l[k_vs_best]))), float(u0), float(v0), float(u1), float(v1), 4.5])
                    else:
                        for pt_s in vs_air[0]:
                            unordered_runner_segs.append([float(fi), float(pt_s[0]), float(pt_s[1]), float(pt_s[0]), float(pt_s[1]), 4.5])
                else:
                    for seg_s in vs_air:
                        if not isinstance(seg_s, list) or not seg_s:
                            continue
                        if len(seg_s) == 2:
                            (u0, v0), (u1, v1) = seg_s[0], seg_s[1]
                            unordered_runner_segs.append([float(fi), float(u0), float(v0), float(u1), float(v1), 4.5])
                        else:
                            for pt_s in seg_s:
                                unordered_runner_segs.append([float(fi), float(pt_s[0]), float(pt_s[1]), float(pt_s[0]), float(pt_s[1]), 4.5])
            elif any(k_vs in row for k_vs in ("visible_segment", "visible_steel", "source_uv")) and (
                "side" in row or "side" in doc or "free_side" in doc
            ):
                f_id = _map_foot(_side_to_foot(row.get("side", doc.get("side", doc.get("free_side", 0)))))
                seg_v = row.get("visible_segment") or row.get("visible_steel") or row.get("source_uv")
                if isinstance(seg_v, list) and len(seg_v) >= 1 and isinstance(seg_v[0], (list, tuple)):
                    (u0, v0), (u1, v1) = seg_v[0], seg_v[-1]
                    sig_v = max(float(row.get("sigma_px", 4.5)), 3.5)
                    runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig_v])
                if row.get("free_boot") is not None:
                    add_skate_pt(fi, f_id, vamp_local[f_id], row["free_boot"], 6.5)
                if row.get("free_knee") is not None:
                    add_body_pt(fi, 4 + f_id, np.zeros(3), row["free_knee"], 7.5)
            elif "shaft" in row or "hair_centroid" in row:
                f_sup_sh = _map_foot(_side_to_foot(row.get("support_side", doc.get("support_side", "right"))))
                for sec_sh in (row.get("shaft") or []):
                    if isinstance(sec_sh, (list, tuple)) and len(sec_sh) == 3:
                        vy_sh, u0_sh, u1_sh = float(sec_sh[0]), float(sec_sh[1]), float(sec_sh[2])
                        leg_chain_rows.append([float(fi), float(f_sup_sh), 0.5 * (u0_sh + u1_sh), vy_sh, max(0.25 * abs(u1_sh - u0_sh), 6.5)])
                if row.get("hair_centroid") is not None:
                    uh_c, vh_c = row["hair_centroid"]
                    add_body_pt(fi, 15, np.zeros(3), [float(uh_c), float(vh_c) + 11.0], 10.0)
            elif "lower_y" in row and "mid_x" not in row and ("side" in row or "side" in doc):
                h_id = _side_to_foot(row.get("side", doc.get("side", 1)))
                hand_lower_y_rows.append([float(fi), float(h_id), float(row["lower_y"]), max(float(row.get("sigma_px", 4.0)), 3.0)])
            elif any(k_lm in row for k_lm in ("left_boot", "right_boot", "free_boot", "free_knee", "left_knee", "right_knee", "left_wrist", "right_wrist", "head", "pelvis", "left_steel", "right_steel")):
                sig_lm = max(float(row.get("sigma_px", 6.5)), 4.5)
                for k_lm in ("left_boot", "right_boot", "left_knee", "right_knee", "left_wrist", "right_wrist", "head", "pelvis", "left_steel", "right_steel"):
                    if row.get(k_lm) is not None:
                        ingest_material_row(fi, k_lm, row[k_lm], sig_lm, fn_key)
                if row.get("free_boot") is not None or row.get("free_knee") is not None:
                    free_raw = row.get("free_side", doc.get("free_side"))
                    if free_raw is None:
                        sup_raw = row.get("support_side", doc.get("support_side", doc.get("landing_foot")))
                        if sup_raw is not None:
                            f_fb_m = _map_foot(1 - _side_to_foot(sup_raw))
                        elif "left_knee" in row and "right_knee" not in row:
                            f_fb_m = _map_foot(1)
                        else:
                            f_fb_m = _map_foot(0)
                    else:
                        f_fb_m = _map_foot(_side_to_foot(free_raw))
                    if row.get("free_boot") is not None:
                        add_skate_pt(fi, f_fb_m, vamp_local[f_fb_m], row["free_boot"], sig_lm)
                    if row.get("free_knee") is not None:
                        add_body_pt(fi, 4 + f_fb_m, np.zeros(3), row["free_knee"], max(sig_lm, 7.0))
            elif "boot_centre_uv" in row and row["boot_centre_uv"] is not None:
                f_raw_bc = revised_free_boots.get((fn_key, p_val), row.get("foot", row.get("side", doc.get("foot", doc.get("side")))))
                if f_raw_bc is not None:
                    f_bc = _map_foot(_side_to_foot(f_raw_bc))
                    rad_bc = float(row.get("radius_px", row.get("reading_radius_px", 10.0)))
                    add_skate_pt(fi, f_bc, vamp_local[f_bc], row["boot_centre_uv"], max(rad_bc * 0.6, 6.0))
                else:
                    u_bc, v_bc = row["boot_centre_uv"]
                    unordered_boots.append([float(fi), float(u_bc), float(v_bc), 7.0])
            elif "endpoints_or_box" in row and row["endpoints_or_box"] and ("side" in row or "side" in doc):
                f_eb = _map_foot(_side_to_foot(row.get("side", doc.get("side", 0))))
                eb_pts = row["endpoints_or_box"]
                sig_eb = max(float(row.get("sigma_px", 6.5)), 4.5)
                if str(row.get("mode", "")).lower() == "visible_segment" and len(eb_pts) >= 2:
                    (u0, v0), (u1, v1) = eb_pts[0], eb_pts[-1]
                    runner_seg_rows.append([float(fi), float(f_eb), float(u0), float(v0), float(u1), float(v1), sig_eb])
                else:
                    uv_eb_mid = 0.5 * (np.asarray(eb_pts[0], dtype=np.float64) + np.asarray(eb_pts[-1], dtype=np.float64))
                    loc_eb_mid = 0.5 * (vamp_local[f_eb] + bmid_local[f_eb])
                    add_skate_pt(fi, f_eb, loc_eb_mid, uv_eb_mid, max(sig_eb, 7.5))
            elif any(k_sc in row for k_sc in ("left_collar", "right_collar", "left_steel_mid", "right_steel_mid")):
                if row.get("left_collar") is not None:
                    add_skate_pt(fi, _map_foot(0), collar_local[_map_foot(0)], row["left_collar"], 6.5)
                if row.get("right_collar") is not None:
                    add_skate_pt(fi, _map_foot(1), collar_local[_map_foot(1)], row["right_collar"], 7.5)
                if row.get("left_steel_mid") is not None:
                    add_skate_pt(fi, _map_foot(0), bmid_local[_map_foot(0)], row["left_steel_mid"], 5.0)
                if row.get("right_steel_mid") is not None:
                    add_skate_pt(fi, _map_foot(1), bmid_local[_map_foot(1)], row["right_steel_mid"], 5.0)
            elif "cuffs_by_foot" in row and isinstance(row["cuffs_by_foot"], list):
                for f_cb in (0, 1):
                    if f_cb < len(row["cuffs_by_foot"]) and row["cuffs_by_foot"][f_cb] is not None:
                        f_m = _map_foot(f_cb)
                        add_skate_pt(fi, f_m, collar_local[f_m], row["cuffs_by_foot"][f_cb], 6.5)
            elif "visible" in row and ("side" in row or "side" in doc) and isinstance(row["visible"], list) and len(row["visible"]) >= 2:
                f_id = _map_foot(_side_to_foot(row.get("side", doc.get("side", 0))))
                (u0, v0), (u1, v1) = row["visible"][0], row["visible"][-1]
                runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), 5.0])
            elif any(k_tm in row for k_tm in ("sole_front", "cuff_centre", "runner_back")) and ("side" in row or "side" in doc):
                f_id = _map_foot(_side_to_foot(row.get("side", doc.get("side", 1))))
                if row.get("sole_front") is not None:
                    sig_sf = max(float(row.get("sole_front_band_px", 5.5)) * 1.1, 5.5)
                    add_skate_pt(fi, f_id, toe_local[f_id], row["sole_front"], sig_sf)
                if row.get("cuff_centre") is not None:
                    sig_cc = max(float(row.get("cuff_centre_band_px", 6.0)) * 1.1, 6.0)
                    add_skate_pt(fi, f_id, collar_local[f_id], row["cuff_centre"], sig_cc)
                if row.get("runner_back") is not None:
                    add_skate_pt(fi, f_id, btail_full_local[f_id], row["runner_back"], 6.0)
            elif "sections" in row and "source_window" not in row and ("side" in row or "side" in doc) and isinstance(row["sections"], list) and row["sections"]:
                arr_sec = np.asarray(row["sections"], dtype=np.float64)
                if arr_sec.ndim == 2 and arr_sec.shape[1] == 3:
                    f_id = _map_foot(_side_to_foot(row.get("side", doc.get("side", 0))))
                    u_m = float(np.mean(0.5 * (arr_sec[:, 1] + arr_sec[:, 2])))
                    v_m = float(np.mean(arr_sec[:, 0]))
                    sig_sec = max(float(row.get("band_px", 5.0)) * 1.35, 7.0)
                    add_skate_pt(fi, f_id, vamp_local[f_id], [u_m, v_m], sig_sec)
        _prune_excluded_tail()

    # Ingest inline verified native PTS readings from the local refinement spec
    for row in inline_obs.get("skate_points", []):
        p_val = int(row["pts"])
        if p_val not in pts_map:
            continue
        fi = pts_map[p_val]
        f_id = 0 if row["foot"] in (0, "left", "L") else 1
        sig = float(row.get("sigma_px", 6.0))
        if "toe_uv" in row:
            add_skate_pt(fi, f_id, toe_local[f_id], row["toe_uv"], sig)
        if "heel_uv" in row:
            add_skate_pt(fi, f_id, heel_local[f_id], row["heel_uv"], sig)
        if "boot_uv" in row:
            add_skate_pt(fi, f_id, vamp_local[f_id], row["boot_uv"], sig)
        if "collar_uv" in row:
            add_skate_pt(fi, f_id, collar_local[f_id], row["collar_uv"], sig)
        if "mid_uv" in row:
            add_skate_pt(fi, f_id, bmid_local[f_id], row["mid_uv"], sig)
        if "pick_uv" in row:
            add_skate_pt(fi, f_id, bpick_local[f_id], row["pick_uv"], sig)
        if "tail_uv" in row:
            add_skate_pt(fi, f_id, btail_full_local[f_id], row["tail_uv"], sig)

    for row in inline_obs.get("body_points", []):
        p_val = int(row["pts"])
        if p_val in pts_map:
            ingest_material_row(pts_map[p_val], row["material"], row["uv"], float(row.get("sigma_px", 6.0)))

    for row in inline_obs.get("runner_segments", []):
        p_val = int(row["pts"])
        if p_val not in pts_map:
            continue
        fi = pts_map[p_val]
        f_id = 0 if str(row["foot"]).lower().startswith("l") or row["foot"] == 0 else 1
        seg = row["segment"]
        (u0, v0), (u1, v1) = seg[0], seg[-1]
        sig_inl_rs = float(row.get("sigma_px", 4.5))
        runner_seg_rows.append([float(fi), float(f_id), float(u0), float(v0), float(u1), float(v1), sig_inl_rs])
        if bool(row.get("heel_first", False)):
            add_skate_pt(fi, f_id, btail_full_local[f_id], [u0, v0], max(sig_inl_rs + 0.6, 4.8))
            add_skate_pt(fi, f_id, bpick_local[f_id], [u1, v1], max(sig_inl_rs + 0.6, 4.8))

    for row in inline_obs.get("hand_ice_points", []):
        p_val = int(row["pts"])
        if p_val not in pts_map:
            continue
        fi = pts_map[p_val]
        h_id = 0 if str(row["hand"]).lower().startswith("l") or row["hand"] == 0 else 1
        feat = str(row.get("feature", "palm_heel")).lower()
        if feat == "fingertips":
            off_h = fingertip_local[fi, h_id]
        elif feat == "mid_hand":
            off_h = 0.45 * palm_heel_local[h_id] + 0.55 * fingertip_local[fi, h_id]
        else:
            off_h = palm_heel_local[h_id]
        uv_h = row["uv"]
        hand_ice_rows.append([float(fi), float(h_id), float(off_h[0]), float(off_h[1]), float(off_h[2]), float(uv_h[0]), float(uv_h[1]), float(row.get("sigma_px", 5.0))])

    def _arr(rows, cols):
        return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, cols), dtype=np.float32)

    return dict(
        body_pts=_arr(body_pts_rows, 8),
        crown_v=_arr(crown_v_rows, 4),
        unordered_wrists=_arr(unordered_wrists, 4),
        unordered_pairs=_arr(unordered_pairs, 6),
        skate_pts=_arr(skate_pts_rows, 8),
        unordered_boots=_arr(unordered_boots, 4),
        unordered_boot_pairs=_arr(unordered_boot_pairs, 6),
        unordered_collars=_arr(unordered_collars, 4),
        unordered_collar_pairs=_arr(unordered_collar_pairs, 6),
        unordered_knees=_arr(unordered_knees, 4),
        unordered_knee_pairs=_arr(unordered_knee_pairs, 6),
        knee_boxes=_arr(knee_box_rows, 6),
        runner_segs=_arr(runner_seg_rows, 7),
        unordered_runner_segs=_arr(unordered_runner_segs, 6),
        runner_bands=_arr(runner_band_rows, 6),
        runner_ybands=_arr(runner_yband_rows, 5),
        runner_xspans=_arr(runner_xspan_rows, 6),
        runner_toe_signs=_arr(runner_toe_sign_rows, 5),
        limb_segs=_arr(limb_seg_rows, 8),
        unordered_forearm_segs=_arr(unordered_forearm_segs, 6),
        dual_skate_lrb=_arr(dual_skate_lrb_rows, 5),
        low_tips=_arr(low_tip_rows, 4),
        hand_ice=_arr(hand_ice_rows, 8),
        hand_lower_y=_arr(hand_lower_y_rows, 4),
        leg_chain_pts=_arr(leg_chain_rows, 5),
        human_face_rows=human_face_rows,
    )


class CoupledLocalRefiner(CoupledBodySkateSolver):
    """Local window refiner preserving bit-exact outside-window B-splines and C2 boundaries."""

    def __init__(
        self,
        reg_path: Path,
        bundle_path: Path,
        base_motion_path: Path,
        spec: dict,
        batch_cfg: dict,
        prog_dir: Path,
        masks_dir: Path | None = None,
        device: str = "cuda",
    ):
        self.base_motion_path = Path(base_motion_path)
        with np.load(self.base_motion_path, allow_pickle=False) as mz:
            self.base_pkt = {k: mz[k] for k in mz.files}

        super().__init__(reg_path, bundle_path, device=device)

        self.spec = spec
        self.batch_cfg = batch_cfg
        self.prog_dir = prog_dir
        if masks_dir is None:
            for cand in [Path(prog_dir) / "exposed_lower_masks"] + [
                p / "exposed_lower_masks" for p in Path(bundle_path).resolve().parents[:5]
            ]:
                if (cand / "shots").is_dir():
                    masks_dir = cand
                    break
        self.masks_dir = masks_dir
        self._setup_local_windows_and_observations()

    def _initialize_controls(self):
        """Override global Stage-0 initialization: warm-start directly from base_motion controls!"""
        bp = self.base_pkt
        np.testing.assert_allclose(self.knots_p, bp["body_curve_knots_s"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(self.knots, bp["curve_knots_s"], rtol=0, atol=1e-7)

        p_ctrl = bp["body_position_controls_m"].astype(np.float64)
        q_body_ctrl = align_quaternion_signs(rot_to_quat_np(bp["body_rotation_controls"].astype(np.float64)))
        p_sk_ctrl = bp["skate_position_controls_m"].astype(np.float64)
        q_sk_ctrl = align_quaternion_signs(rot_to_quat_np(bp["skate_rotation_controls"].astype(np.float64)))

        self.p_body_base = _t(p_ctrl, device=self.device)
        self.q_body_base = _t(q_body_ctrl, device=self.device)
        self.chart_body = _t(bp["body_edge_reference_quaternion"].astype(np.float64), device=self.device)
        self.p_skate_base = _t(p_sk_ctrl, device=self.device)
        self.q_skate_base = _t(q_sk_ctrl, device=self.device)
        self.chart_skate = _t(bp["skate_edge_reference_quaternion"].astype(np.float64), device=self.device)

        self._reset_parameters()
        n_proj = self.shoe_proj_local.shape[1]
        self.body_rs_corr = torch.zeros((self.n, 13, 2), device=self.device)
        self.shoe_rs_corr = torch.zeros((self.n, 2, n_proj, 2), device=self.device)
        self.contact_prob = _t(bp["contact_state_probabilities"].astype(np.float32), device=self.device)
        self.heel_lift_gate = _t(bp["heel_lift_gate"].astype(np.float32), device=self.device)
        self.toe_lift_gate = _t(bp["toe_lift_gate"].astype(np.float32), device=self.device)
        self.glide_sign_t = torch.zeros((self.n, 2), device=self.device)
        self.pivot_relax_t = torch.ones((self.n, 2), device=self.device)
        self.bits_t = _t([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=self.device)
        self.refresh_rolling_shutter()

    def refresh_rolling_shutter(self):
        nodes = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        base_t = getattr(self, "eval_times", self.times)
        ts_raw = base_t[:, None] + self.readout_s[:, None] * nodes[None, :]
        ts_p = np.clip(ts_raw, self.knots_p[3], self.knots_p[-4]).ravel()
        ts_s = np.clip(ts_raw, self.knots[3], self.knots[-4]).ravel()
        idx_p3, b_p3, _ = spline_basis_tensors(self.knots_p, self.mp, ts_p, device=self.device)
        idx_3, b_3, beta_3 = spline_basis_tensors(self.knots, self.m, ts_s, device=self.device)
        n_proj = self.shoe_proj_local.shape[1]
        with torch.no_grad():
            st3 = self.evaluate_at(idx_p3, b_p3, idx_3, b_3, beta_3)
            offsets3 = self.body_offsets_t[:, None].expand(self.n, 3, 13, 3).reshape(-1, 13, 3)
            markers3 = st3["J"][:, self.obs_joint_ids_t] + mv(st3["R"][:, self.obs_joint_ids_t], offsets3)
            shoes3 = st3["O_sk"][:, :, None] + torch.einsum("nfij,fvj->nfvi", st3["R_sk"], self.shoe_proj_local_t)
            all_xyz3 = torch.cat([markers3, shoes3.flatten(1, 2)], dim=1).reshape(self.n, 3, -1, 3).cpu().numpy()

            samples = [optical(all_xyz3[:, k], pose, self.prog_indices, self.scale) for k, pose in enumerate(self.cam_nodes)]
            a_uv, m_uv, b_uv = samples
            exact_uv = m_uv.copy()
            for _ in range(4):
                row = (2.0 * exact_uv[:, :, 1:2] / 1079.0 - 1.0).clip(-1.0, 1.0)
                exact_uv = m_uv + 0.5 * row * (b_uv - a_uv) + 0.5 * (row ** 2) * (b_uv + a_uv - 2.0 * m_uv)

            st_mid = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
            markers_mid = st_mid["J"][:, self.obs_joint_ids_t] + mv(st_mid["R"][:, self.obs_joint_ids_t], self.body_offsets_t)
            shoes_mid = st_mid["O_sk"][:, :, None] + torch.einsum("nfij,fvj->nfvi", st_mid["R_sk"], self.shoe_proj_local_t)
            uv_body_mid = self._proj_midpoint(markers_mid)
            uv_shoe_mid = self._proj_midpoint(shoes_mid.flatten(1, 2)).reshape(self.n, 2, n_proj, 2)

            self.body_rs_corr = _t(exact_uv[:, :13], device=self.device) - uv_body_mid
            self.shoe_rs_corr = _t(exact_uv[:, 13:].reshape(self.n, 2, n_proj, 2), device=self.device) - uv_shoe_mid

    def _setup_local_windows_and_observations(self):
        cfg = self.batch_cfg
        windows = cfg["windows"]
        t_start, t_end = float(self.times[0]), float(self.times[-1])

        unfreeze_p = np.zeros(self.mp, dtype=bool)
        unfreeze_s = np.zeros(self.m, dtype=bool)
        active_exp = np.zeros(self.n, dtype=bool)

        for w in windows:
            t0, t1 = float(w["core_range_s"][0]), float(w["core_range_s"][1])
            pad = float(w.get("pad_s", 0.28))
            a, b_hi = t0 - pad, t1 + pad
            at_start = a <= t_start + 1e-3
            at_end = b_hi >= t_end - 1e-3

            lo_ok_p = np.ones(self.mp, dtype=bool) if at_start else (self.knots_p[: self.mp] >= a - 1e-6)
            hi_ok_p = np.ones(self.mp, dtype=bool) if at_end else (self.knots_p[4 : self.mp + 4] <= b_hi + 1e-6)
            unfreeze_p |= lo_ok_p & hi_ok_p

            lo_ok_s = np.ones(self.m, dtype=bool) if at_start else (self.knots[: self.m] >= a - 1e-6)
            hi_ok_s = np.ones(self.m, dtype=bool) if at_end else (self.knots[4 : self.m + 4] <= b_hi + 1e-6)
            unfreeze_s |= lo_ok_s & hi_ok_s

        only_bj = cfg.get("only_body_joints")
        if only_bj is not None:
            self.only_body_joints_np = np.array(sorted(set(int(j) for j in only_bj)), dtype=np.int64)
            has_leg_or_root = any(int(j) in (0, 1, 2, 4, 5, 7, 8) for j in self.only_body_joints_np)
            self.freeze_pelvis_only = bool(cfg.get("freeze_pelvis", not has_leg_or_root))
            self.freeze_skates_only = bool(cfg.get("freeze_skates", not has_leg_or_root))
            if self.freeze_pelvis_only:
                unfreeze_p[:] = False
        else:
            self.only_body_joints_np = None
            self.freeze_pelvis_only = False
            self.freeze_skates_only = False
        self.com_dyn_frozen_root_scale = (
            float(cfg.get("frozen_pelvis_com_scale", 0.0))
            if (self.freeze_pelvis_only and self.freeze_skates_only)
            else 1.0
        )

        # Determine exact frames whose cubic spline support touches any unfrozen control point
        idx_p_np = self.idx_p_exp.cpu().numpy()
        idx_s_np = self.idx_exp.cpu().numpy()
        touches_unfrozen = unfreeze_p[idx_p_np].any(axis=1) | unfreeze_s[idx_s_np].any(axis=1)
        active_exp |= touches_unfrozen
        # Include 3-frame finite-difference halo in loss evaluation so boundary velocity/acceleration/jerk stay exact!
        halo_exp = active_exp.copy()
        for shift in (-3, -2, -1, 1, 2, 3):
            shifted = np.zeros_like(active_exp)
            if shift < 0:
                shifted[:shift] = active_exp[-shift:]
            else:
                shifted[shift:] = active_exp[:-shift]
            halo_exp |= shifted

        self.unfreeze_p_np = unfreeze_p
        self.unfreeze_s_np = unfreeze_s
        self.ctrl_mask_p_t = _t(unfreeze_p[:, None].astype(np.float32), device=self.device)
        if self.only_body_joints_np is not None:
            j_mask_b = np.zeros((1, 22, 1), dtype=np.float32)
            j_mask_b[0, self.only_body_joints_np, 0] = 1.0
            self.ctrl_mask_b_t = _t(unfreeze_s[:, None, None].astype(np.float32) * j_mask_b, device=self.device)
        else:
            self.ctrl_mask_b_t = _t(unfreeze_s[:, None, None].astype(np.float32), device=self.device)
        self.ctrl_mask_s_t = (
            torch.zeros((self.m, 1, 1), dtype=torch.float32, device=self.device)
            if self.freeze_skates_only
            else _t(unfreeze_s[:, None, None].astype(np.float32), device=self.device)
        )
        self.active_exp_np = active_exp
        self.active_exp_t = _t(active_exp.astype(np.float32), device=self.device)
        self.active_mid_t = torch.minimum(self.active_exp_t[:-1], self.active_exp_t[1:])
        self.halo_exp_np = halo_exp
        self.halo_exp_t = _t(halo_exp.astype(np.float32), device=self.device)
        self.halo_mid_t = torch.maximum(self.halo_exp_t[:-1], self.halo_exp_t[1:])
        self.halo_d1_t = torch.maximum(self.halo_exp_t[:-1], self.halo_exp_t[1:])
        self.halo_d2_t = torch.maximum(torch.maximum(self.halo_exp_t[:-2], self.halo_exp_t[1:-1]), self.halo_exp_t[2:])
        self.halo_d3_t = torch.maximum(self.halo_d2_t[:-1], self.halo_d2_t[1:])
        self.halo_s3_t = torch.maximum(self.halo_exp_t[:-6], self.halo_exp_t[6:])
        print(
            f"Local window setup: unfrozen controls P={int(unfreeze_p.sum())}/{self.mp}, "
            f"R/Skate={int(unfreeze_s.sum())}/{self.m}, active frames={int(active_exp.sum())}/{self.n}"
        )

        # True physical step durations across 1-frame broadcast stream drops (or strict PTS abscissa when pts_clock_at_stream_drops=True)
        pts_clock_drops = bool(cfg.get("pts_clock_at_stream_drops", False))
        dt1_np = (np.full(self.n - 1, DT_S, dtype=np.float32) if pts_clock_drops else np.where(self.stream_drops[1:], 2.0 * DT_S, DT_S).astype(np.float32))
        dt_mid_np = (0.5 * (dt1_np[:-1] + dt1_np[1:])).astype(np.float32)
        dt_span2_np = (dt1_np[:-1] + dt1_np[1:]).astype(np.float32)
        self.dt_phys_1f_t = _t(dt1_np, device=self.device)
        self.dt_phys_mid_t = _t(dt_mid_np, device=self.device)
        self.dt_phys_span2_t = _t(dt_span2_np, device=self.device)

        bad_step1_init = self.pts_gaps
        bad_d2_init = bad_step1_init[1:-1] | bad_step1_init[2:]
        drop_d2_init = self.stream_drops[1:-1] | self.stream_drops[2:]
        d2_sc_init = np.where(bad_d2_init | (drop_d2_init if pts_clock_drops else False), 0.0, np.where(drop_d2_init, 0.85, 1.0))
        self.valid_d2_t = _t(d2_sc_init.astype(np.float32), device=self.device)
        self.grounded_acc_w_t = _t(
            np.where((~self.flight_lock[1:-1]) & (~self.impulse_window[1:-1]), d2_sc_init, 0.0).astype(np.float32),
            device=self.device,
        )
        self.horiz_acc_w_t = _t(
            np.where(self.flight_lock[1:-1], 0.0, d2_sc_init * np.where(self.impulse_window[1:-1], 0.08, 1.0)).astype(np.float32),
            device=self.device,
        )
        self.impulse_d2_w_t = _t((self.impulse_window[1:-1].astype(np.float64) * d2_sc_init).astype(np.float32), device=self.device)
        self.rot_d2_valid_np = d2_sc_init.astype(np.float32)

        bad_d3_init = bad_step1_init[1:-2] | bad_step1_init[2:-1] | bad_step1_init[3:]
        drop_d3_init = self.stream_drops[1:-2] | self.stream_drops[2:-1] | self.stream_drops[3:]
        self.rot_d3_valid_t = _t(np.where(bad_d3_init | drop_d3_init, 0.0, 1.0).astype(np.float32), device=self.device)

        bad_s3_init = (
            bad_step1_init[1:-5] | bad_step1_init[2:-4] | bad_step1_init[3:-3]
            | bad_step1_init[4:-2] | bad_step1_init[5:-1] | bad_step1_init[6:]
        )
        drop_s3_init = (
            self.stream_drops[1:-5] | self.stream_drops[2:-4] | self.stream_drops[3:-3]
            | self.stream_drops[4:-2] | self.stream_drops[5:-1] | self.stream_drops[6:]
        )
        s3_sc_init = np.where(bad_s3_init | drop_s3_init, 0.0, 1.0)
        imp3_init = self.impulse_window[:-6] | self.impulse_window[2:-4] | self.impulse_window[4:-2] | self.impulse_window[6:]
        self.stride3_jerk_w_t = _t((s3_sc_init * np.where(imp3_init, 0.004, 1.0)).astype(np.float32), device=self.device)
        self.stride3_horiz_jerk_w_t = _t((s3_sc_init * np.where(imp3_init, 0.006, 1.0)).astype(np.float32), device=self.device)

        # Compact local B-spline abscissa de-ringing across active interior stream drops (eliminates C2 spline Gibbs step ringing)
        self.eval_times = self.times.copy()
        interior_safe = unfreeze_p[idx_p_np].all(axis=1) & unfreeze_s[idx_s_np].all(axis=1)
        act_drops = [] if pts_clock_drops else [i for i in np.flatnonzero(self.stream_drops & interior_safe) if i > 0 and not self.shot_cuts[i]]
        if act_drops:
            outside_t = self.times[~interior_safe]
            if len(outside_t) > 0:
                dist_out = np.min(np.abs(self.times[:, None] - outside_t[None, :]), axis=1)
                u_env = np.clip((dist_out - 0.02) / 0.08, 0.0, 1.0)
                env = np.where(interior_safe, u_env * u_env * (3.0 - 2.0 * u_env), 0.0)
            else:
                env = interior_safe.astype(np.float64)
            r_drop_s = 0.13
            for idrop in act_drops:
                tm_d = 0.5 * float(self.times[idrop - 1] + self.times[idrop])
                same_sh = self.shots == self.shots[idrop]
                u_d = np.abs(self.times - tm_d) / r_drop_s
                w_d = np.where(same_sh & (u_d < 1.0), (1.0 - u_d * u_d) ** 2, 0.0)
                self.eval_times += np.sign(self.times - tm_d) * (0.36 * DT_S) * w_d * env
            assert np.all(np.diff(self.eval_times) > 0.4 * DT_S), "Non-monotonic eval_times around stream drop"
            assert np.array_equal(self.eval_times[~active_exp], self.times[~active_exp])
            self.idx_p_exp, self.b_p_exp, _ = spline_basis_tensors(self.knots_p, self.mp, self.eval_times, device=self.device)
            self.idx_exp, self.b_exp, self.beta_exp = spline_basis_tensors(self.knots, self.m, self.eval_times, device=self.device)
            eval_mid = 0.5 * (self.eval_times[:-1] + self.eval_times[1:])
            self.idx_p_mid, self.b_p_mid, _ = spline_basis_tensors(self.knots_p, self.mp, eval_mid, device=self.device)
            self.idx_mid, self.b_mid, self.beta_mid = spline_basis_tensors(self.knots, self.m, eval_mid, device=self.device)
            assert not unfreeze_p[self.idx_p_exp.cpu().numpy()[~active_exp]].any()
            assert not unfreeze_s[self.idx_exp.cpu().numpy()[~active_exp]].any()
            self.refresh_rolling_shutter()
            print(f"  Applied local 40ms stream-drop spline de-ringing at: {[round(float(self.times[i]), 3) for i in act_drops]}")

        # 0) Optional jump takeoff/landing bracket refinements (updates flight_lock, impulse_window, and acc/jerk masks)
        if cfg.get("jump_bracket_overrides"):
            brackets_list = list(np.asarray(self.bundle["filmed_jump_brackets_s"], dtype=np.float64).copy())
            pre_list = [0.06] * len(brackets_list)
            post_list = [0.06] * len(brackets_list)
            for jov in cfg["jump_bracket_overrides"]:
                br_new = np.stack([
                    np.asarray(jov["takeoff_s"], dtype=np.float64),
                    np.asarray(jov["landing_s"], dtype=np.float64),
                ], axis=0)
                if bool(jov.get("add", False)):
                    brackets_list.append(br_new)
                    pre_list.append(float(jov.get("pre_impulse_s", 0.12)))
                    post_list.append(float(jov.get("post_impulse_s", 0.10)))
                else:
                    near_s = float(jov["match_takeoff_near_s"])
                    t0_arr = np.asarray([b_it[0, 0] for b_it in brackets_list], dtype=np.float64)
                    k_br = int(np.argmin(np.abs(t0_arr - near_s)))
                    if abs(float(t0_arr[k_br]) - near_s) > 0.60:
                        raise ValueError(f"No jump bracket near {near_s}s in filmed_jump_brackets_s")
                    brackets_list[k_br] = br_new
                    pre_list[k_br] = float(jov.get("pre_impulse_s", 0.14))
                    post_list[k_br] = float(jov.get("post_impulse_s", 0.10))
            brackets = np.stack(brackets_list, axis=0)
            pre_pads = np.asarray(pre_list, dtype=np.float64)
            post_pads = np.asarray(post_list, dtype=np.float64)

            self.flight_lock = np.zeros(self.n, dtype=bool)
            self.transition_unsure = np.zeros(self.n, dtype=bool)
            self.impulse_window = np.zeros(self.n, dtype=bool)
            self.jump_spin_zone = np.zeros(self.n, dtype=bool)
            for k_br, br in enumerate(brackets):
                t_take0, t_take1 = float(br[0, 0]), float(br[0, 1])
                t_land0, t_land1 = float(br[1, 0]), float(br[1, 1])
                if t_land1 < self.times[0] or t_take0 > self.times[-1]:
                    continue
                self.flight_lock |= (self.times > t_take1) & (self.times < t_land0)
                self.transition_unsure |= ((self.times >= t_take0 - 0.02) & (self.times <= t_take1 + 0.01))
                self.transition_unsure |= ((self.times >= t_land0 - 0.01) & (self.times <= t_land1 + 0.02))
                self.impulse_window |= ((self.times >= t_take0 - pre_pads[k_br]) & (self.times <= t_take1 + 0.04))
                self.impulse_window |= ((self.times >= t_land0 - 0.04) & (self.times <= t_land1 + post_pads[k_br]))
                self.jump_spin_zone |= (self.times >= t_take0 - 0.16) & (self.times <= t_land1 + 0.24)

            self.flight_lock_t = _t(self.flight_lock, device=self.device, dtype=torch.bool)
            d2_sc = self.valid_d2_t.cpu().numpy()
            grounded_acc = np.where((~self.flight_lock[1:-1]) & (~self.impulse_window[1:-1]), d2_sc, 0.0)
            self.grounded_acc_w_t = _t(grounded_acc.astype(np.float32), device=self.device)
            horiz_w = np.where(self.flight_lock[1:-1], 0.0, d2_sc * np.where(self.impulse_window[1:-1], 0.08, 1.0))
            self.horiz_acc_w_t = _t(horiz_w.astype(np.float32), device=self.device)
            self.impulse_d2_w_t = _t((self.impulse_window[1:-1].astype(np.float64) * d2_sc).astype(np.float32), device=self.device)

            bad_step1 = self.pts_gaps
            bad_s3 = bad_step1[1:-5] | bad_step1[2:-4] | bad_step1[3:-3] | bad_step1[4:-2] | bad_step1[5:-1] | bad_step1[6:]
            drop_s3 = (
                self.stream_drops[1:-5] | self.stream_drops[2:-4] | self.stream_drops[3:-3]
                | self.stream_drops[4:-2] | self.stream_drops[5:-1] | self.stream_drops[6:]
            )
            s3_sc = np.where(bad_s3 | drop_s3, 0.0, 1.0)
            imp3 = self.impulse_window[:-6] | self.impulse_window[2:-4] | self.impulse_window[4:-2] | self.impulse_window[6:]
            self.stride3_jerk_w_t = _t((s3_sc * np.where(imp3, 0.004, 1.0)).astype(np.float32), device=self.device)
            self.stride3_horiz_jerk_w_t = _t((s3_sc * np.where(imp3, 0.006, 1.0)).astype(np.float32), device=self.device)

        # 1) General top-border & bottom-border clamp sanitation + fast jump keypoint restoration:
        with torch.no_grad():
            bw_np = self.body_w_t.cpu().numpy()
            fw_np = self.anat_foot_w_base_t.cpu().numpy()
            mw_np = self.mask_conf_t.cpu().numpy()

            # Restore fast lower-body jump detections (slots 7..12: hips, knees, ankles) inside active jump_spin_zone
            # that were over-damped by 62px non-spin median filter, while keeping clean pre-filtered upper-body arm/wrist weights intact.
            jz_act = self.halo_exp_np & self.jump_spin_zone
            if jz_act.any():
                joint_imp_lb = np.array([1.55, 1.55, 1.75, 1.75, 0.85, 0.85], dtype=np.float32)
                raw_uv_lb = self.bundle["body_uv"][:, 7:13].astype(np.float64)
                raw_ok_lb = np.isfinite(raw_uv_lb).all(-1) & (self.bundle["body_conf"][:, 7:13] > 0.32)
                raw_conf_lb = np.where(raw_ok_lb, self.bundle["body_conf"][:, 7:13], 0.0).copy()
                for s_id in np.unique(self.shots[jz_act]):
                    s_idx = np.flatnonzero(self.shots == s_id)
                    if len(s_idx) < 7:
                        continue
                    for k_lb in range(6):
                        ok_s = np.flatnonzero(raw_ok_lb[s_idx, k_lb])
                        if len(ok_s) >= 5:
                            med_uv = np.column_stack([
                                median_filter(np.interp(np.arange(len(s_idx)), ok_s, raw_uv_lb[s_idx[ok_s], k_lb, c]), size=7)
                                for c in range(2)
                            ])
                            dev_j = np.linalg.norm(np.nan_to_num(raw_uv_lb[s_idx, k_lb]) - med_uv, axis=-1)
                            bad_j = jz_act[s_idx] & (dev_j > 135.0)
                            if bad_j.any():
                                raw_conf_lb[s_idx[bad_j], k_lb] = 0.0
                bw_np[jz_act, 7:13] = (raw_conf_lb[jz_act] * joint_imp_lb[None, :]).astype(np.float32)

                raw_fuv_jz = self.bundle["foot_kp_uv"].astype(np.float64)
                raw_fcf_jz = self.bundle["foot_kp_conf"].astype(np.float32).copy()
                raw_fok_jz = np.isfinite(raw_fuv_jz).all(-1) & (raw_fcf_jz > 0.34)
                raw_fcf_jz = np.where(raw_fok_jz, raw_fcf_jz, 0.0)
                for s_id in np.unique(self.shots[jz_act]):
                    s_idx = np.flatnonzero(self.shots == s_id)
                    if len(s_idx) < 7:
                        continue
                    for f_i in (0, 1):
                        f_ok_s = np.flatnonzero(raw_fok_jz[s_idx, f_i, 0] & raw_fok_jz[s_idx, f_i, 2])
                        if len(f_ok_s) >= 5:
                            fmid_raw = 0.5 * (raw_fuv_jz[s_idx, f_i, 0] + raw_fuv_jz[s_idx, f_i, 2])
                            med_f_jz = np.column_stack([
                                median_filter(np.interp(np.arange(len(s_idx)), f_ok_s, fmid_raw[f_ok_s, c]), size=7)
                                for c in range(2)
                            ])
                            dev_f_jz = np.linalg.norm(np.nan_to_num(fmid_raw) - med_f_jz, axis=-1)
                            bad_f_jz = jz_act[s_idx] & (dev_f_jz > 145.0)
                            if bad_f_jz.any():
                                raw_fcf_jz[s_idx[bad_f_jz], f_i] = 0.0
                fw_np[jz_act] = np.maximum(fw_np[jz_act], raw_fcf_jz[jz_act])

            # Top-border keypoint clamp sanitation (e.g. jump apex near top edge v=0)
            v_top_thresh = np.array([56.0] + [24.0] * 6 + [16.0] * 6, dtype=np.float64)[None, :]
            top_clamped = self.halo_exp_np[:, None] & (self.body_uv_np[:, :, 1] <= v_top_thresh) & (bw_np > 0.0)
            if top_clamped.any():
                bw_np[top_clamped] = 0.0
                print(f"  Suppressed {int(top_clamped.sum())} top-border clamped 2D keypoints.")

            closeup_frames = self.halo_exp_np & (self.boots_offscreen | (self.px_per_m > 750.0))
            # Lower-body slots (7..12: hips, knees, ankles) are offscreen below half-body close-ups (clamp artifact v >= 930);
            # Upper-body slots (0..6: head, shoulders, elbows, wrists) only clamp right at the bottom image border (v >= 1069).
            v_thresh = np.array([1069.0] * 7 + [930.0] * 6, dtype=np.float64)[None, :]
            border_clamped = closeup_frames[:, None] & (self.body_uv_np[:, :, 1] >= v_thresh)
            if border_clamped.any():
                bw_np[border_clamped] = 0.0
                print(f"  Suppressed {int(border_clamped.sum())} bottom-border clamped close-up 2D keypoints.")

            # Unswap L/R swapped automatic anatomical foot keypoint detections before temporal median filtering
            if cfg.get("swap_auto_foot_obs_ranges_s"):
                for sw_f in cfg["swap_auto_foot_obs_ranges_s"]:
                    r0_sf, r1_sf = float(sw_f[0]), float(sw_f[1])
                    sel_sf = (self.times >= r0_sf - 1e-4) & (self.times <= r1_sf + 1e-4)
                    if sel_sf.any():
                        self.anat_foot_uv_np[sel_sf] = self.anat_foot_uv_np[sel_sf][:, [1, 0]][:, :, [1, 0, 2]]
                        fw_np[sel_sf] = fw_np[sel_sf][:, [1, 0]][:, :, [1, 0, 2]]
                        mw_np[sel_sf] = 0.0
                self.anat_foot_uv_t = _t(self.anat_foot_uv_np.astype(np.float32), device=self.device)

            # Shot-local temporal median outlier rejection on 2D anatomical foot keypoints inside active windows
            # (eliminates 1-frame >165px L/R foot swaps onto the opposite skate during spins & transitions)
            foot_out_cnt = 0
            for s_id in np.unique(self.shots[self.halo_exp_np]):
                s_idx = np.flatnonzero(self.shots == s_id)
                if len(s_idx) < 9:
                    continue
                for f_i in (0, 1):
                    f_val = np.flatnonzero(fw_np[s_idx, f_i].mean(axis=1) > 0.20)
                    if len(f_val) >= 5:
                        fmid_s = 0.5 * (self.anat_foot_uv_np[s_idx, f_i, 0] + self.anat_foot_uv_np[s_idx, f_i, 2])
                        med_f = np.column_stack([
                            median_filter(np.interp(np.arange(len(s_idx)), f_val, fmid_s[f_val, c]), size=7)
                            for c in range(2)
                        ])
                        dev_f = np.linalg.norm(fmid_s - med_f, axis=-1)
                        bad_f = self.halo_exp_np[s_idx] & (dev_f > 165.0) & (fw_np[s_idx, f_i].sum(axis=1) > 0.0)
                        if bad_f.any():
                            fw_np[s_idx[bad_f], f_i] = 0.0
                            foot_out_cnt += int(bad_f.sum())
            if foot_out_cnt:
                print(f"  Suppressed {foot_out_cnt} single-frame >165px outlier 2D foot detections.")

            # Downweight collapsed L/R 2D knee or ankle detections (<28px apart) inside active spin zones
            # where monocular pose collapses both limbs onto the foreground leg and induces 3D shin pass-through
            for s_lo, s_hi in ((9, 10), (11, 12)):
                both_vis = self.halo_exp_np & self.spin_zone & (bw_np[:, s_lo] > 0.0) & (bw_np[:, s_hi] > 0.0)
                d_sym = np.linalg.norm(self.body_uv_np[:, s_lo] - self.body_uv_np[:, s_hi], axis=-1)
                coll_m = both_vis & (d_sym < 28.0)
                if coll_m.any():
                    bw_np[coll_m, s_lo] *= 0.08
                    bw_np[coll_m, s_hi] *= 0.08

            # Restore unswapped per-shot RTMW133 associated lower-body keypoints (COCO17 11..16 -> slots 7..12)
            if cfg.get("restore_rtmw_lower_body_ranges") and self.masks_dir is not None:
                buv_mod = self.body_uv_np.copy()
                boff_mod = self.body_offsets_t.cpu().numpy().copy()
                slot_imp_lb = np.array([1.50, 1.50, 1.85, 1.85, 1.25, 1.25], dtype=np.float32)
                slot_imp_ub = np.array([1.25, 1.25, 1.45, 1.45, 1.55, 1.55], dtype=np.float32)
                for rtm_c in cfg["restore_rtmw_lower_body_ranges"]:
                    s_nm = str(rtm_c["shot"])
                    r0_r, r1_r = float(rtm_c["range_s"][0]), float(rtm_c["range_s"][1])
                    min_sc_r = float(rtm_c.get("min_score", 2.2))
                    max_v_r = float(rtm_c.get("max_v", 1068.0))
                    inc_ub = bool(rtm_c.get("include_upper_body", False))
                    rz_p = self.masks_dir / f"shots/{s_nm}/rtmw133_associated.npz"
                    if not rz_p.is_file():
                        continue
                    sel_shot = np.flatnonzero(self.shots == s_nm)
                    with np.load(rz_p, allow_pickle=False) as rz:
                        kps_lb = rz["kps"].astype(np.float64)
                    if len(kps_lb) != len(sel_shot):
                        continue
                    restored_cnt = 0
                    keep_slots = {int(s) for s in rtm_c["slots"]} if "slots" in rtm_c else None
                    pairs_rtm = list(zip((11, 12, 13, 14, 15, 16), range(7, 13), slot_imp_lb))
                    if inc_ub:
                        pairs_rtm = list(zip((5, 6, 7, 8, 9, 10), range(1, 7), slot_imp_ub)) + pairs_rtm
                    if keep_slots is not None:
                        pairs_rtm = [pr for pr in pairs_rtm if pr[1] in keep_slots]
                    for li, gi in enumerate(sel_shot):
                        if not (r0_r - 1e-4 <= float(self.times[gi]) <= r1_r + 1e-4):
                            continue
                        for coco_i, sl_i, imp_w in pairs_rtm:
                            u_k, v_k, sc_k = kps_lb[li, coco_i]
                            if sc_k >= min_sc_r and 8.0 < u_k < 1912.0 and 8.0 < v_k <= max_v_r:
                                buv_mod[gi, sl_i] = [u_k, v_k]
                                boff_mod[gi, sl_i] = 0.0
                                bw_np[gi, sl_i] = float(np.clip(sc_k / 5.2, 0.48, 1.0)) * float(imp_w)
                                restored_cnt += 1
                            else:
                                bw_np[gi, sl_i] = 0.0
                    print(f"  Restored {restored_cnt} unswapped RTMW133 lower-body keypoints on shot {s_nm} [{r0_r:.2f}, {r1_r:.2f}]s.")
                self.body_uv_np = buv_mod
                self.body_uv_t = _t(buv_mod.astype(np.float32), device=self.device)
                self.body_offsets_t = _t(boff_mod.astype(np.float32), device=self.device)

            # Apply explicit observation sanitation rules from batch_cfg
            for rule in cfg.get("suppress_auto_obs", []):
                r0, r1 = float(rule["range_s"][0]), float(rule["range_s"][1])
                sel_r = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
                tgt = rule["target"]
                if tgt == "foot_L":
                    fw_np[sel_r, 0] = 0.0
                    mw_np[sel_r, 0] = 0.0
                elif tgt == "foot_R":
                    fw_np[sel_r, 1] = 0.0
                    mw_np[sel_r, 1] = 0.0
                elif tgt == "foot_both":
                    fw_np[sel_r] = 0.0
                    mw_np[sel_r] = 0.0
                elif tgt == "foot_kp_L":
                    fw_np[sel_r, 0] = 0.0
                elif tgt == "foot_kp_R":
                    fw_np[sel_r, 1] = 0.0
                elif tgt == "foot_kp_both":
                    fw_np[sel_r] = 0.0
                elif tgt == "foot_toes_L":
                    fw_np[sel_r, 0, :2] = 0.0
                elif tgt == "foot_toes_R":
                    fw_np[sel_r, 1, :2] = 0.0
                elif tgt == "foot_mask_L":
                    mw_np[sel_r, 0] = 0.0
                elif tgt == "foot_mask_R":
                    mw_np[sel_r, 1] = 0.0
                elif tgt == "foot_mask_both":
                    mw_np[sel_r] = 0.0
                elif tgt == "foot_toes_both":
                    fw_np[sel_r, :, :2] = 0.0
                elif tgt == "body_slots":
                    for sl_i in rule["slots"]:
                        bw_np[sel_r, int(sl_i)] = 0.0

            for gf_c in cfg.get("gate_elevated_free_foot_ranges", []):
                r0_g, r1_g = float(gf_c["range_s"][0]), float(gf_c["range_s"][1])
                f_sup_g = 0 if str(gf_c["support_foot"]).lower().startswith("l") else 1
                f_fr_g = 1 - f_sup_g
                min_lift_g = float(gf_c.get("min_lift_px", 90.0))
                max_sup_dev_g = float(gf_c.get("max_support_dev_px", 65.0))
                sel_g = np.flatnonzero((self.times >= r0_g - 1e-4) & (self.times <= r1_g + 1e-4))
                if len(sel_g) < 5:
                    continue
                ak_sup_uv = self.body_uv_np[sel_g, 11 + f_sup_g]
                val_ak = np.flatnonzero(np.isfinite(ak_sup_uv[:, 0]) & np.isfinite(ak_sup_uv[:, 1]) & (bw_np[sel_g, 11 + f_sup_g] > 0.05))
                if len(val_ak) < 3:
                    continue
                u_sup_ref = median_filter(np.interp(np.arange(len(sel_g)), val_ak, ak_sup_uv[val_ak, 0]), size=11)
                v_sup_ak_ref = median_filter(np.interp(np.arange(len(sel_g)), val_ak, ak_sup_uv[val_ak, 1]), size=11)
                v_sup_ft_ref = v_sup_ak_ref + 44.0

                ft_sup_mid = 0.5 * (self.anat_foot_uv_np[sel_g, f_sup_g, 0] + self.anat_foot_uv_np[sel_g, f_sup_g, 2])
                bad_sup_ft = (
                    (~np.isfinite(ft_sup_mid[:, 0]))
                    | (np.abs(ft_sup_mid[:, 0] - u_sup_ref) > max_sup_dev_g * 2.2)
                    | (np.abs(ft_sup_mid[:, 1] - v_sup_ft_ref) > max_sup_dev_g)
                )
                fw_np[sel_g[bad_sup_ft], f_sup_g] = 0.0
                mw_np[sel_g[bad_sup_ft], f_sup_g] = 0.0

                ft_fr_mid = 0.5 * (self.anat_foot_uv_np[sel_g, f_fr_g, 0] + self.anat_foot_uv_np[sel_g, f_fr_g, 2])
                bad_fr_ft = (
                    (~np.isfinite(ft_fr_mid[:, 0]))
                    | (np.abs(ft_fr_mid[:, 0] - u_sup_ref) > 540.0)
                    | ((v_sup_ft_ref - ft_fr_mid[:, 1]) < min_lift_g)
                )
                fw_np[sel_g[bad_fr_ft], f_fr_g] = 0.0
                mw_np[sel_g[bad_fr_ft], f_fr_g] = 0.0

                ak_fr_uv = self.body_uv_np[sel_g, 11 + f_fr_g]
                min_ak_lift_g = float(gf_c.get("min_ankle_lift_px", max(min_lift_g - 15.0, 60.0)))
                bad_fr_ak = (
                    (~np.isfinite(ak_fr_uv[:, 0]))
                    | (np.abs(ak_fr_uv[:, 0] - u_sup_ref) > 540.0)
                    | ((v_sup_ak_ref - ak_fr_uv[:, 1]) < min_ak_lift_g)
                )
                bw_np[sel_g[bad_fr_ak], 11 + f_fr_g] = 0.0
                if bool(gf_c.get("restore_free_ankle", True)):
                    raw_ak_c = self.bundle["body_conf"][sel_g, 11 + f_fr_g].astype(np.float32)
                    good_fr_ak = (~bad_fr_ak) & (raw_ak_c > 0.35)
                    if good_fr_ak.any():
                        ak_sc = float(gf_c.get("free_ankle_weight_scale", 1.45))
                        bw_np[sel_g[good_fr_ak], 11 + f_fr_g] = np.maximum(
                            bw_np[sel_g[good_fr_ak], 11 + f_fr_g],
                            raw_ak_c[good_fr_ak] * ak_sc,
                        )

            # Smooth cross-cut 2D taper & 3rd-order 3D jerk continuity when two independently calibrated shots meet
            # (Note: boost 3rd-order jerk rather than 2nd-order horizontal acceleration so curved glides preserve v^2/R!)
            cut_half_s = float(cfg.get("cut_smooth_half_s", 0.0))
            self.w_cut_2d_np = np.ones(self.n, dtype=np.float32)
            self.cut_d3_w_t = torch.zeros(max(self.n - 3, 0), device=self.device)
            act_cuts = [i for i in np.flatnonzero(self.shot_cuts & self.active_exp_np) if i > 0]
            if cut_half_s > 1e-4 and act_cuts:
                cut_mids = [0.5 * float(self.times[i - 1] + self.times[i]) for i in act_cuts]
                d_cut = np.min(np.abs(self.times[:, None] - np.asarray(cut_mids)[None, :]), axis=1)
                u_c = np.clip(d_cut / cut_half_s, 0.0, 1.0)
                s_c = u_c * u_c * (3.0 - 2.0 * u_c)
                w_c = (0.32 + 0.68 * s_c).astype(np.float32)
                self.w_cut_2d_np = w_c
                bw_np *= w_c[:, None]
                fw_np *= w_c[:, None, None]
                mw_np *= w_c[:, None]

                boost_d2_z = (1.0 + 1.0 * (1.0 - s_c[1:-1])).astype(np.float32)
                s_c_s3 = np.minimum.reduce([s_c[:-6], s_c[2:-4], s_c[3:-3], s_c[4:-2], s_c[6:]])
                boost_s3 = (1.0 + 5.5 * (1.0 - s_c_s3)).astype(np.float32)
                self.grounded_acc_w_t = self.grounded_acc_w_t * _t(boost_d2_z, device=self.device)
                self.stride3_jerk_w_t = self.stride3_jerk_w_t * _t(boost_s3, device=self.device)
                self.stride3_horiz_jerk_w_t = self.stride3_horiz_jerk_w_t * _t(boost_s3, device=self.device)
                if self.n >= 4:
                    s_c_d3 = np.minimum.reduce([s_c[:-3], s_c[1:-2], s_c[2:-1], s_c[3:]])
                    bad_d3 = (
                        self.pts_gaps[1:-2] | self.pts_gaps[2:-1] | self.pts_gaps[3:]
                        | self.stream_drops[1:-2] | self.stream_drops[2:-1] | self.stream_drops[3:]
                    )
                    w_d3 = np.where(bad_d3, 0.0, (1.0 - s_c_d3) * 4.5).astype(np.float32)
                    self.cut_d3_w_t = _t(w_d3, device=self.device)
                print(f"  Applied cross-cut 2D taper & 3D jerk continuity (+/-{cut_half_s:.2f}s) around cuts: {[round(cm, 3) for cm in cut_mids]}")

            self.body_w_t = _t(bw_np, device=self.device)
            self.anat_foot_w_base_t = _t(fw_np, device=self.device)
            self.anat_foot_w_t = self.anat_foot_w_base_t.clone()
            self.mask_conf_t = _t(mw_np, device=self.device)

        # 2) Acrobatic / inverted hand-support & crisp one-foot turn cusp dynamics relaxation
        acro_mask = self.hand_support.copy()
        for r0, r1 in cfg.get("acrobatic_ranges_s", []):
            acro_mask |= (self.times >= float(r0)) & (self.times <= float(r1))
        turn_mask = np.zeros(self.n, dtype=bool)
        for r0, r1 in cfg.get("turn_cusp_ranges_s", []):
            turn_mask |= (self.times >= float(r0) - 1e-4) & (self.times <= float(r1) + 1e-4)
        if turn_mask.any():
            pr_np = self.pivot_relax_t.cpu().numpy().copy()
            pr_np[turn_mask] = np.minimum(pr_np[turn_mask], 0.02)
            self.pivot_relax_t = _t(pr_np, device=self.device)
        self.acro_mask_np = acro_mask
        a_d2 = acro_mask[1:-1]
        a_d3 = acro_mask[1:-2] | acro_mask[2:-1]
        t_d2 = turn_mask[1:-1]
        t_d3 = turn_mask[1:-2] | turn_mask[2:-1]

        pelv_sc = np.where(self.jump_spin_zone[1:-1] | a_d2 | t_d2, 240.0, np.where(self.spin_zone[1:-1], 38.0, 22.0))
        body_sc = np.broadcast_to(np.full(22, 22.0, dtype=np.float64), (self.n - 2, 22)).copy()
        body_sc[:, 0] = pelv_sc
        body_sc[:, [3, 6, 9, 12, 13, 14, 15]] = np.where(a_d2[:, None], 45.0, np.where(self.spin_zone[1:-1, None], 22.0, 16.0))
        for j_leg in (1, 2, 4, 5):
            body_sc[:, j_leg] = np.where(t_d2, 145.0, np.where(self.jump_spin_zone[1:-1] | a_d2, 68.0, np.where(self.spin_zone[1:-1], 18.0, 20.0)))
        for j_arm in (16, 17, 18, 19, 20, 21):
            body_sc[:, j_arm] = np.where(self.jump_spin_zone[1:-1] | a_d2, 68.0, np.where(self.spin_zone[1:-1], 32.0, 22.0))
        body_sc[:, [7, 8]] = np.where(t_d2[:, None], 160.0, np.where((self.jump_spin_zone[1:-1] | self.spin_zone[1:-1] | a_d2)[:, None], 68.0, 62.0))
        self.body_alpha_inv_sc2_t = _t((self.rot_d2_valid_np[:, None] / (body_sc ** 2)).astype(np.float32), device=self.device)

        sk_sc_pitch = np.where(self.jump_spin_zone[1:-1] | a_d2 | t_d2, 120.0, np.where(self.spin_zone[1:-1], 85.0, 62.0))
        sk_sc_yaw = np.where(t_d2, 240.0, np.where(self.jump_spin_zone[1:-1] | a_d2, 95.0, np.where(self.spin_zone[1:-1], 85.0, 12.5)))
        sk_sc_roll = np.where(t_d2, 240.0, np.where(self.jump_spin_zone[1:-1] | a_d2, 95.0, np.where(self.spin_zone[1:-1], 85.0, 14.0)))
        sk_sc_vec = np.stack([sk_sc_pitch, sk_sc_yaw, sk_sc_roll], axis=-1)[:, None, :]
        self.skate_alpha_w_t = _t((self.rot_d2_valid_np[:, None, None] / (sk_sc_vec ** 2)).astype(np.float32), device=self.device)

        d3_np = self.rot_d3_valid_t.cpu().numpy()
        sk_jrk_pitch = np.where(self.jump_spin_zone[1:-2] | a_d3 | t_d3, 600.0, np.where(self.spin_zone[1:-2], 380.0, 320.0))
        sk_jrk_yaw = np.where(t_d3, 1400.0, np.where(self.jump_spin_zone[1:-2] | a_d3, 450.0, np.where(self.spin_zone[1:-2], 380.0, 90.0)))
        sk_jrk_roll = np.where(t_d3, 1400.0, np.where(self.jump_spin_zone[1:-2] | a_d3, 450.0, np.where(self.spin_zone[1:-2], 380.0, 100.0)))
        sk_jrk_vec = np.stack([sk_jrk_pitch, sk_jrk_yaw, sk_jrk_roll], axis=-1)[:, None, :]
        self.skate_jerk_w_t = _t((d3_np[:, None, None] / (sk_jrk_vec ** 2)).astype(np.float32), device=self.device)

        if (acro_mask & self.halo_exp_np).any():
            # Relax GVHMR limb/root prior weights during acrobatic cartwheel so 2D boot/hand measurements govern
            w_pose_np = self.prior_inv_var_t.cpu().numpy()
            w_pose_np[acro_mask, :] *= 0.25
            self.prior_inv_var_t = _t(w_pose_np, device=self.device)
            rw_np = self.prior_root_w_t.cpu().numpy()
            rw_np[acro_mask] *= 0.25
            self.prior_root_w_t = _t(rw_np, device=self.device)

        self.non_acro_d2_t = _t((~(self.jump_spin_zone[1:-1] | self.spin_zone[1:-1] | acro_mask[1:-1])).astype(np.float32), device=self.device)
        self.base_prior_inv_var_np = self.prior_inv_var_t.cpu().numpy().copy()
        self.base_prior_vel_w21_np = self.prior_vel_w21_t.cpu().numpy().copy()
        self.base_prior_root_w_np = self.prior_root_w_t.cpu().numpy().copy()

        # 2a) Explicit limb/root prior relaxation ranges (e.g. occluded arabesque leg behind torso)
        for rp in cfg.get("relax_prior_ranges", []):
            r0, r1 = float(rp["range_s"][0]), float(rp["range_s"][1])
            sc_p = float(rp.get("scale", 0.03))
            sel_p = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            sel_d1 = sel_p[:-1] | sel_p[1:]
            cols = [int(j) - 1 for j in rp.get("joints", []) if 1 <= int(j) <= 21]
            if cols:
                w_pose_np = self.prior_inv_var_t.cpu().numpy()
                w_pose_np[np.ix_(sel_p, cols)] *= sc_p
                self.prior_inv_var_t = _t(w_pose_np, device=self.device)
                w_vel_np = self.prior_vel_w21_t.cpu().numpy()
                w_vel_np[np.ix_(sel_d1, cols)] *= sc_p
                self.prior_vel_w21_t = _t(w_vel_np, device=self.device)
            if "root_scale" in rp:
                rw_np = self.prior_root_w_t.cpu().numpy()
                rw_np[sel_p] *= float(rp["root_scale"])
                self.prior_root_w_t = _t(rw_np, device=self.device)

        # 2a-slerp) Geodesic SLERP sanitation of occluded limb priors & warm-start controls
        for sp_cfg in cfg.get("slerp_prior_ranges", []):
            r0_sp, r1_sp = float(sp_cfg["range_s"][0]), float(sp_cfg["range_s"][1])
            jids_sp = [int(j) for j in sp_cfg.get("joints", []) if 1 <= int(j) <= 21]
            p_sc_sp = float(sp_cfg.get("prior_scale", 3.0))
            i0_sp = int(np.argmin(np.abs(self.times - r0_sp)))
            i1_sp = int(np.argmin(np.abs(self.times - r1_sp)))
            if jids_sp and i1_sp > i0_sp + 1:
                with torch.no_grad():
                    pq_np = self.prior_q21_t.cpu().numpy().copy()
                    t_a, t_b = float(self.times[i0_sp]), float(self.times[i1_sp])
                    cols_sp = [jid - 1 for jid in jids_sp]
                    for col in cols_sp:
                        sl_p = Slerp([t_a, t_b], Rotation.from_quat(pq_np[[i0_sp, i1_sp], col]))
                        pq_np[i0_sp : i1_sp + 1, col] = sl_p(np.clip(self.times[i0_sp : i1_sp + 1], t_a, t_b)).as_quat()
                    pq_np = align_quaternion_signs(pq_np)
                    self.prior_q21_t = _t(pq_np.astype(np.float32), device=self.device)
                    self.prior_omega21_t = qlog(qmul(qconj(self.prior_q21_t[:-1]), self.prior_q21_t[1:])) / self.dt_phys_1f_t[:, None, None]

                    sel_sp = np.zeros(self.n, dtype=bool)
                    sel_sp[i0_sp : i1_sp + 1] = True
                    sel_sp_d1 = sel_sp[:-1] | sel_sp[1:]
                    w_pose_sp = self.prior_inv_var_t.cpu().numpy()
                    w_pose_sp[np.ix_(sel_sp, cols_sp)] = self.base_prior_inv_var_np[np.ix_(sel_sp, cols_sp)] * p_sc_sp
                    self.prior_inv_var_t = _t(w_pose_sp, device=self.device)
                    w_vel_sp = self.prior_vel_w21_t.cpu().numpy()
                    w_vel_sp[np.ix_(sel_sp_d1, cols_sp)] = self.base_prior_vel_w21_np[np.ix_(sel_sp_d1, cols_sp)] * p_sc_sp
                    self.prior_vel_w21_t = _t(w_vel_sp, device=self.device)

                    ctrl_sp = self.unfreeze_s_np & (self.greville >= r0_sp) & (self.greville <= r1_sp)
                    if ctrl_sp.any():
                        qb_np = self.q_body_base.cpu().numpy().copy()
                        g0_i = int(np.argmin(np.abs(self.greville - r0_sp)))
                        g1_i = int(np.argmin(np.abs(self.greville - r1_sp)))
                        if g1_i > g0_i:
                            tg0, tg1 = float(self.greville[g0_i]), float(self.greville[g1_i])
                            ck_sp = np.flatnonzero(ctrl_sp)
                            for jid in jids_sp:
                                sl_c = Slerp([tg0, tg1], Rotation.from_quat(qb_np[[g0_i, g1_i], jid]))
                                qb_np[ck_sp, jid] = sl_c(np.clip(self.greville[ck_sp], tg0, tg1)).as_quat()
                            qb_np = align_quaternion_signs(qb_np)
                            self.q_body_base = _t(qb_np, device=self.device)
                            self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)
                            self._reset_parameters()

                rs_foot_raw = sp_cfg.get("reseed_skate_foot")
                if rs_foot_raw in ("left", "right", 0, 1) and ctrl_sp.any():
                    f_rs = 0 if str(rs_foot_raw).lower().startswith("l") or rs_foot_raw == 0 else 1
                    ck_sp_t = _idx(np.flatnonzero(ctrl_sp), device=self.device)
                    sk_mask_sp = torch.zeros((self.m, 2, 1), device=self.device)
                    sk_mask_sp[ck_sp_t, f_rs, 0] = 1.0
                    idx_f_sp = _idx(np.arange(i0_sp, i1_sp + 1), device=self.device)
                    with torch.no_grad():
                        P_sp = (self.p_body_base[self.idx_p_exp[idx_f_sp]] * self.b_p_exp[idx_f_sp, :, None]).sum(dim=1)
                        _, _, lR_sp = eval_lie_spline(
                            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                            torch.zeros((self.m, 3), device=self.device), torch.zeros((self.m, 22, 3), device=self.device),
                            self.idx_exp[idx_f_sp], self.b_exp[idx_f_sp], self.beta_exp[idx_f_sp],
                        )
                        J_sp, R_sp = self._fk_body(P_sp, lR_sp)
                        ak_tgt_sp = J_sp[:, 7 + f_rs].detach()
                        Rak_tgt_sp = R_sp[:, 7 + f_rs].detach()
                    dp_s_sp = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    dw_s_sp = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    opt_sp = torch.optim.Adam([
                        {"params": [dp_s_sp], "lr": 0.04},
                        {"params": [dw_s_sp], "lr": 0.06},
                    ])
                    for _ in range(75):
                        opt_sp.zero_grad()
                        O_sp, _, Rsk_sp = eval_lie_spline(
                            self.p_skate_base, self.q_skate_base, self.chart_skate,
                            dp_s_sp * sk_mask_sp, dw_s_sp * sk_mask_sp,
                            self.idx_exp[idx_f_sp], self.b_exp[idx_f_sp], self.beta_exp[idx_f_sp],
                        )
                        rel_sp = torch.matmul(Rak_tgt_sp.transpose(-1, -2), Rsk_sp[:, f_rs])
                        l_sp = (
                            ((O_sp[:, f_rs] - ak_tgt_sp) * 100.0).square().sum(-1).mean() * 5.0
                            + (3.0 - rel_sp.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 30.0
                            + (dp_s_sp[1:] - dp_s_sp[:-1]).square().mean() * 6.0
                            + (dw_s_sp[1:] - dw_s_sp[:-1]).square().mean() * 6.0
                        )
                        l_sp.backward()
                        opt_sp.step()
                    with torch.no_grad():
                        self.p_skate_base = self.p_skate_base + (dp_s_sp * sk_mask_sp).detach()
                        qs_sp = align_quaternion_signs(qmul(self.q_skate_base, qexp(dw_s_sp * sk_mask_sp)).cpu().numpy())
                        qs_sp /= np.linalg.norm(qs_sp, axis=-1, keepdims=True)
                        self.q_skate_base = _t(qs_sp, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_sp), device=self.device)
                        self._reset_parameters()
                    print(f"  Applied SLERP limb+skate FK reseed (foot={f_rs}) across [{r0_sp:.2f}, {r1_sp:.2f}]s ({len(ck_sp_t)} controls).")

        # 2a-bis) Warm-start unswap of crossed L/R skate & leg controls (e.g. offscreen/closeup L/R label swap)
        for sw_item in cfg.get("unswap_legs_ranges_s", []):
            r0_sw, r1_sw = float(sw_item[0]), float(sw_item[1])
            tap_sw = 0.14
            ctrl_sw = self.unfreeze_s_np & (self.greville >= r0_sw - 1e-4) & (self.greville <= r1_sw + 1e-4)
            if ctrl_sw.any():
                with torch.no_grad():
                    ck_sw = np.flatnonzero(ctrl_sw)
                    u_sw = np.clip(np.minimum(self.greville[ck_sw] - r0_sw, r1_sw - self.greville[ck_sw]) / tap_sw, 0.0, 1.0)
                    w_sw = (u_sw * u_sw * (3.0 - 2.0 * u_sw))[:, None]
                    ps_np = self.p_skate_base.cpu().numpy().copy()
                    p0_old = ps_np[ck_sw, 0].copy()
                    p1_old = ps_np[ck_sw, 1].copy()
                    ps_np[ck_sw, 0] = (1.0 - w_sw) * p0_old + w_sw * p1_old
                    ps_np[ck_sw, 1] = (1.0 - w_sw) * p1_old + w_sw * p0_old
                    self.p_skate_base = _t(ps_np, device=self.device)

                    qs_np = self.q_skate_base.cpu().numpy().copy()
                    q0_old = qs_np[ck_sw, 0].copy()
                    q1_old = qs_np[ck_sw, 1].copy()
                    r_0to1 = (Rotation.from_quat(q0_old).inv() * Rotation.from_quat(q1_old)).as_rotvec()
                    r_1to0 = (Rotation.from_quat(q1_old).inv() * Rotation.from_quat(q0_old)).as_rotvec()
                    qs_np[ck_sw, 0] = (Rotation.from_quat(q0_old) * Rotation.from_rotvec(w_sw * r_0to1)).as_quat()
                    qs_np[ck_sw, 1] = (Rotation.from_quat(q1_old) * Rotation.from_rotvec(w_sw * r_1to0)).as_quat()
                    qs_np = align_quaternion_signs(qs_np)
                    self.q_skate_base = _t(qs_np, device=self.device)
                    self.chart_skate = _t(edge_chart_from_quat_controls(qs_np), device=self.device)

                leg_jids_sw = [1, 2, 4, 5, 7, 8]
                leg_mask_sw = torch.zeros((self.m, 22, 1), device=self.device)
                leg_mask_sw[_idx(np.flatnonzero(ctrl_sw), device=self.device)[:, None], _idx(leg_jids_sw, device=self.device)[None, :]] = 1.0
                dw_sw = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                opt_sw = torch.optim.Adam([dw_sw], lr=0.05)
                idx_f_sw = _idx(np.flatnonzero((self.times >= r0_sw - 0.04) & (self.times <= r1_sw + 0.04)), device=self.device)
                orig_fl_sw = self.flight_lock_t
                self.flight_lock_t = orig_fl_sw[idx_f_sw]
                with torch.no_grad():
                    P_sw = (self.p_body_base[self.idx_p_exp[idx_f_sw]] * self.b_p_exp[idx_f_sw, :, None]).sum(dim=1)
                    O_sw, _, Rsk_sw = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        torch.zeros((self.m, 2, 3), device=self.device), torch.zeros((self.m, 2, 3), device=self.device),
                        self.idx_exp[idx_f_sw], self.b_exp[idx_f_sw], self.beta_exp[idx_f_sw],
                    )
                for _ in range(110):
                    opt_sw.zero_grad()
                    _, qb_sw, lR_sw = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_sw * leg_mask_sw,
                        self.idx_exp[idx_f_sw], self.b_exp[idx_f_sw], self.beta_exp[idx_f_sw],
                    )
                    J_sw, R_sw = self._fk_body(P_sw, lR_sw)
                    rel_r_sw = torch.matmul(R_sw[:, [7, 8]].transpose(-1, -2), Rsk_sw)
                    l_sw = (
                        ((J_sw[:, [7, 8]] - O_sw) * 100.0).square().sum(-1).mean() * 4.5
                        + (3.0 - rel_r_sw.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 30.0
                        + self._anatomical_structure_loss(qb_sw) * 8.0
                        + (dw_sw[1:] - dw_sw[:-1]).square().mean() * 6.0
                    )
                    l_sw.backward()
                    opt_sw.step()
                self.flight_lock_t = orig_fl_sw
                with torch.no_grad():
                    qb_new_sw = qmul(self.q_body_base, qexp(dw_sw * leg_mask_sw)).cpu().numpy()
                    qb_new_sw /= np.linalg.norm(qb_new_sw, axis=-1, keepdims=True)
                    qb_new_sw = align_quaternion_signs(qb_new_sw)
                    self.q_body_base = _t(qb_new_sw, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_new_sw), device=self.device)
                    self._reset_parameters()
                print(f"  Applied L/R leg+skate unswap IK warm-start across [{r0_sw:.2f}, {r1_sw:.2f}]s ({len(ck_sw)} controls).")

        # 2a-ter) Geodesic SO(3) Slerp bridge + 2D lower-body sagittal basin warm-start (escapes optical-axis foreshortening traps)
        for sb_cfg in cfg.get("slerp_bridge_ranges", []):
            r0_sb, r1_sb = float(sb_cfg["range_s"][0]), float(sb_cfg["range_s"][1])
            j_list_sb = [int(x) for x in sb_cfg.get("joints", [0])]
            ctrl_sb = np.flatnonzero(self.unfreeze_s_np & (self.greville > r0_sb + 1e-4) & (self.greville < r1_sb - 1e-4))
            if len(ctrl_sb) > 0:
                k_lo = max(int(ctrl_sb[0]) - 1, 0)
                k_hi = min(int(ctrl_sb[-1]) + 1, self.m - 1)
                t_lo, t_hi = float(self.greville[k_lo]), float(self.greville[k_hi])
                with torch.no_grad():
                    qb_sb = self.q_body_base.cpu().numpy().copy()
                    g_mid = np.clip(self.greville[ctrl_sb], min(t_lo, t_hi), max(t_lo, t_hi))
                    for j_sb in j_list_sb:
                        slerp_j = Slerp([t_lo, t_hi], Rotation.from_quat([qb_sb[k_lo, j_sb], qb_sb[k_hi, j_sb]]))
                        qb_sb[ctrl_sb, j_sb] = slerp_j(g_mid).as_quat()
                    qb_sb = align_quaternion_signs(qb_sb)
                    self.q_body_base = _t(qb_sb, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_sb), device=self.device)

                    if bool(sb_cfg.get("sync_skates_to_fk", False)):
                        st_sb_fk = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
                        J_sb_np = st_sb_fk["J"].cpu().numpy().astype(np.float64)
                        R_sb_np = st_sb_fk["R"].cpu().numpy().astype(np.float64)
                        O_goal_sb = J_sb_np[:, [7, 8]].copy()
                        min_z_sb = float(sb_cfg.get("min_skate_z_m", -1.0))
                        if min_z_sb > -0.5:
                            O_goal_sb[:, :, 2] = np.maximum(O_goal_sb[:, :, 2], min_z_sb)
                        ps_sb = self.p_skate_base.cpu().numpy().copy()
                        for f_sb in (0, 1):
                            ps_sb[ctrl_sb, f_sb] = np.column_stack([
                                np.interp(g_mid, self.times, O_goal_sb[:, f_sb, d_i]) for d_i in range(3)
                            ])
                        self.p_skate_base = _t(ps_sb.astype(np.float32), device=self.device)
                        qs_sb = self.q_skate_base.cpu().numpy().copy()
                        for f_sb, ank_j_sb in ((0, 7), (1, 8)):
                            qs_sb[ctrl_sb, f_sb] = Slerp(self.times, Rotation.from_matrix(R_sb_np[:, ank_j_sb]))(g_mid).as_quat()
                        qs_sb = align_quaternion_signs(qs_sb)
                        self.q_skate_base = _t(qs_sb, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_sb), device=self.device)
                        self._reset_parameters()

                    if bool(sb_cfg.get("update_prior", True)) and 0 in j_list_sb:
                        sel_pr = np.flatnonzero((self.times > r0_sb) & (self.times < r1_sb))
                        if len(sel_pr) > 0:
                            i_lo = max(int(sel_pr[0]) - 1, 0)
                            i_hi = min(int(sel_pr[-1]) + 1, self.n - 1)
                            pr_np = self.prior_root_q_t.cpu().numpy().copy()
                            slerp_pr = Slerp([float(self.times[i_lo]), float(self.times[i_hi])], Rotation.from_quat([pr_np[i_lo], pr_np[i_hi]]))
                            pr_np[sel_pr] = slerp_pr(self.times[sel_pr]).as_quat()
                            pr_np = align_quaternion_signs(pr_np[:, None, :])[:, 0, :]
                            self.prior_root_q_t = _t(pr_np, device=self.device)

                if bool(sb_cfg.get("reseed_lower_body_2d", False)):
                    reseed_sk = bool(sb_cfg.get("reseed_skates", True))
                    ctrl_p_sb = np.flatnonzero(self.unfreeze_p_np & (self.greville_p > r0_sb + 0.04) & (self.greville_p < r1_sb - 0.04))
                    p_mask_sb = torch.zeros((self.mp, 1), device=self.device)
                    if len(ctrl_p_sb):
                        p_mask_sb[_idx(ctrl_p_sb, device=self.device)] = 1.0
                    lb_jids = [0, 1, 2, 4, 5, 7, 8]
                    b_mask_sb = torch.zeros((self.m, 22, 1), device=self.device)
                    b_mask_sb[_idx(ctrl_sb, device=self.device)[:, None], _idx(lb_jids, device=self.device)[None, :]] = 1.0
                    sk_mask_sb = torch.zeros((self.m, 2, 1), device=self.device)
                    if reseed_sk:
                        sk_mask_sb[_idx(ctrl_sb, device=self.device)] = 1.0

                    dp_b_sb = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
                    dw_b_sb = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                    dp_s_sb = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    dw_s_sb = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    opt_sb = torch.optim.Adam([
                        {"params": [dp_b_sb, dp_s_sb], "lr": 0.025},
                        {"params": [dw_b_sb, dw_s_sb], "lr": 0.045},
                    ])
                    idx_f_sb = _idx(np.flatnonzero((self.times >= r0_sb) & (self.times <= r1_sb)), device=self.device)
                    orig_fl_sb = self.flight_lock_t
                    self.flight_lock_t = orig_fl_sb[idx_f_sb]
                    for _ in range(135):
                        opt_sb.zero_grad()
                        P_sb = ((self.p_body_base + dp_b_sb * p_mask_sb)[self.idx_p_exp[idx_f_sb]] * self.b_p_exp[idx_f_sb, :, None]).sum(dim=1)
                        _, qb_cur, lR_sb = eval_lie_spline(
                            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                            torch.zeros((self.m, 3), device=self.device), dw_b_sb * b_mask_sb,
                            self.idx_exp[idx_f_sb], self.b_exp[idx_f_sb], self.beta_exp[idx_f_sb],
                        )
                        J_sb, R_sb = self._fk_body(P_sb, lR_sb)
                        O_sb, _, Rsk_sb = eval_lie_spline(
                            self.p_skate_base, self.q_skate_base, self.chart_skate,
                            dp_s_sb * sk_mask_sb, dw_s_sb * sk_mask_sb,
                            self.idx_exp[idx_f_sb], self.b_exp[idx_f_sb], self.beta_exp[idx_f_sb],
                        )
                        uv_lb = self._proj_midpoint(J_sb[:, [16, 17, 1, 2, 4, 5, 7, 8]], sl=idx_f_sb)
                        gt_lb = self.body_uv_t[idx_f_sb][:, [1, 2, 7, 8, 9, 10, 11, 12]]
                        w_lb = self.body_w_t[idx_f_sb][:, [1, 2, 7, 8, 9, 10, 11, 12]]
                        l_2d_sb = (charbonnier((uv_lb - gt_lb) / 5.0, 3.0).sum(-1) * w_lb).mean()

                        bl_sb = O_sb[:, :, None] + torch.einsum("nfij,fkj->nfki", Rsk_sb, self.blade_pts_local_t)
                        z_gl_sb = ((bl_sb[:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0).clamp_max(0.0)
                        rel_r_sb = torch.matmul(R_sb[:, [7, 8]].transpose(-1, -2), Rsk_sb)
                        l_tot_sb = (
                            l_2d_sb * 3.5
                            + ((J_sb[:, [7, 8]] - O_sb) * 100.0).square().sum(-1).mean() * 4.5
                            + (3.0 - rel_r_sb.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 30.0
                            + (z_gl_sb / 0.25).square().mean() * 5.0
                            + self._anatomical_structure_loss(qb_cur) * 8.0
                            + (dw_b_sb[1:] - dw_b_sb[:-1]).square().mean() * 6.0
                            + (dp_s_sb[1:] - dp_s_sb[:-1]).square().mean() * 12.0
                        )
                        l_tot_sb.backward()
                        opt_sb.step()
                    self.flight_lock_t = orig_fl_sb
                    with torch.no_grad():
                        self.p_body_base = self.p_body_base + (dp_b_sb * p_mask_sb).detach()
                        self.p_skate_base = self.p_skate_base + (dp_s_sb * sk_mask_sb).detach()
                        qb_n_sb = align_quaternion_signs(qmul(self.q_body_base, qexp(dw_b_sb * b_mask_sb)).cpu().numpy())
                        qb_n_sb /= np.linalg.norm(qb_n_sb, axis=-1, keepdims=True)
                        self.q_body_base = _t(qb_n_sb, device=self.device)
                        self.chart_body = _t(edge_chart_from_quat_controls(qb_n_sb), device=self.device)
                        qs_n_sb = align_quaternion_signs(qmul(self.q_skate_base, qexp(dw_s_sb * sk_mask_sb)).cpu().numpy())
                        qs_n_sb /= np.linalg.norm(qs_n_sb, axis=-1, keepdims=True)
                        self.q_skate_base = _t(qs_n_sb, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_n_sb), device=self.device)
                        self._reset_parameters()
                print(f"  Applied SO(3) Slerp bridge (+2D lower-body reseed={bool(sb_cfg.get('reseed_lower_body_2d', False))}) across [{r0_sb:.2f}, {r1_sb:.2f}]s.")

        # 2b) Held-slide continuity across full-body -> close-up cuts (e.g. kneel-glide continuing into close-up shot):
        #     Suppresses hallucinated per-shot GVHMR lower-body/root twist in the blind close-up shot and damps held-pose drift.
        held_slide_mask = np.zeros(self.n, dtype=bool)
        for r0, r1 in cfg.get("held_slide_ranges_s", []):
            held_slide_mask |= (self.times >= float(r0) - 1e-4) & (self.times <= float(r1) + 1e-4)
        self.held_slide_d1_t = _t((held_slide_mask[:-1] & held_slide_mask[1:]).astype(np.float32), device=self.device)
        blind_held = held_slide_mask & (self.boots_offscreen | (self.px_per_m > 900.0))
        if blind_held.any():
            w_pose_np = self.prior_inv_var_t.cpu().numpy()
            w_pose_np[blind_held, :12] *= 0.02
            self.prior_inv_var_t = _t(w_pose_np, device=self.device)
            w_vel_np = self.prior_vel_w21_t.cpu().numpy()
            blind_d1 = blind_held[:-1] | blind_held[1:]
            w_vel_np[blind_d1, :12] *= 0.02
            self.prior_vel_w21_t = _t(w_vel_np, device=self.device)
            rw_np = self.prior_root_w_t.cpu().numpy()
            rw_np[blind_held] *= 0.02
            self.prior_root_w_t = _t(rw_np, device=self.device)

        # 2c) Anterior arm / hand-on-chest constraints:
        #     Suppresses wrong posterior (behind-back) monocular prior branch, warm-starts unfrozen arm controls
        #     into the anterior chest-front basin, and enforces 3D sternum/ribcage surface clearance.
        self.anterior_arm_cfgs = []
        for ac in cfg.get("anterior_arm_constraints", []):
            r0, r1 = float(ac["range_s"][0]), float(ac["range_s"][1])
            side = str(ac["side"]).lower()
            is_right = side in ("right", "r", "1")
            arm_jids = [14, 17, 19] if is_right else [13, 16, 18]
            pri_cols = [j - 1 for j in arm_jids]
            wri_j = 21 if is_right else 20
            elb_j = 19 if is_right else 18
            uv_elb_slot = 4 if is_right else 3
            uv_wri_slot = 6 if is_right else 5

            sel_exp = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            sel_d1 = sel_exp[:-1] | sel_exp[1:]
            pri_sc = float(ac.get("prior_scale", 0.01))
            if pri_sc < 0.999:
                w_pose_np = self.prior_inv_var_t.cpu().numpy()
                w_pose_np[np.ix_(sel_exp, pri_cols)] *= pri_sc
                self.prior_inv_var_t = _t(w_pose_np, device=self.device)
                w_vel_np = self.prior_vel_w21_t.cpu().numpy()
                w_vel_np[np.ix_(sel_d1, pri_cols)] *= pri_sc
                self.prior_vel_w21_t = _t(w_vel_np, device=self.device)

            mid_times = 0.5 * (self.times[:-1] + self.times[1:])
            sel_mid = (mid_times >= r0 - 1e-4) & (mid_times <= r1 + 1e-4)
            rest_r = ac.get("chest_rest_range_s")
            if rest_r is not None:
                sel_rest_exp = (self.times >= float(rest_r[0]) - 1e-4) & (self.times <= float(rest_r[1]) + 1e-4)
                idx_rest_exp = _idx(np.flatnonzero(sel_rest_exp), device=self.device)
            else:
                idx_rest_exp = None

            c_min_v = float(ac.get("min_skin_clear_m", 0.018))
            c_max_v = float(ac.get("max_skin_clear_m", 0.052))
            e_min_v = float(ac.get("min_elbow_fwd_m", 0.015))

            # Dedicated 2D+3D anterior-branch IK warm-start on unfrozen arm controls (torso frozen!)
            sr0, sr1 = ac.get("seed_apply_range_s", [r0, r1])
            ctrl_sel = self.unfreeze_s_np & (self.greville >= float(sr0) - 0.04) & (self.greville <= float(sr1) + 0.04)
            if bool(ac.get("seed_ik", True)) and ctrl_sel.any():
                if "seed_from_s" in ac:
                    k_seed = int(np.argmin(np.abs(self.greville - float(ac["seed_from_s"]))))
                    q_mod = self.q_body_base.cpu().numpy().copy()
                    q_mod[np.ix_(ctrl_sel, arm_jids)] = q_mod[k_seed, arm_jids][None, :, :]
                    q_mod = align_quaternion_signs(q_mod)
                    self.q_body_base = _t(q_mod, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(q_mod), device=self.device)

                arm_ctrl_mask = torch.zeros((self.m, 22, 1), device=self.device)
                arm_ctrl_mask[_idx(np.flatnonzero(ctrl_sel), device=self.device)[:, None], _idx(arm_jids, device=self.device)[None, :]] = 1.0
                dw_arm = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                opt_arm = torch.optim.Adam([dw_arm], lr=0.045)
                idx_seed_f = _idx(np.flatnonzero((self.times >= float(sr0) - 1e-4) & (self.times <= float(sr1) + 1e-4)), device=self.device)
                for _ in range(90):
                    opt_arm.zero_grad()
                    P_s = (self.p_body_base[self.idx_p_exp[idx_seed_f]] * self.b_p_exp[idx_seed_f, :, None]).sum(dim=1)
                    _, _, lR_s = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_arm * arm_ctrl_mask,
                        self.idx_exp[idx_seed_f], self.b_exp[idx_seed_f], self.beta_exp[idx_seed_f],
                    )
                    J_s, R_s = self._fk_body(P_s, lR_s)
                    uv_ew = self._proj_midpoint(torch.stack([J_s[:, elb_j], J_s[:, wri_j]], dim=1), sl=idx_seed_f)
                    gt_ew = torch.stack([self.body_uv_t[idx_seed_f, uv_elb_slot], self.body_uv_t[idx_seed_f, uv_wri_slot]], dim=1)
                    w_ew = torch.stack([self.body_w_t[idx_seed_f, uv_elb_slot], self.body_w_t[idx_seed_f, uv_wri_slot]], dim=1)
                    l_2d = (((uv_ew - gt_ew) / 6.0).square().sum(-1) * (w_ew > 0.05).float()).mean()

                    loc_w_s = torch.einsum("nji,nj->ni", R_s[:, 9], J_s[:, wri_j] - J_s[:, 9])
                    loc_e_s = torch.einsum("nji,nj->ni", R_s[:, 9], J_s[:, elb_j] - J_s[:, 9])
                    lat_f = (1.0 - (loc_w_s[:, 0] / 0.148).square()).clamp_min(1e-6).sqrt()
                    z_sk = (0.026 + 0.062 * torch.sigmoid((0.085 - loc_w_s[:, 1]) / 0.028)) * lat_f
                    seed_e_min = e_min_v if e_min_v < 0.014 else max(e_min_v, 0.08)
                    l_3d = (
                        ((z_sk + c_min_v + 0.005 - loc_w_s[:, 2]).clamp_min(0.0) * 50.0).square().mean()
                        + ((loc_w_s[:, 2] - (z_sk + c_max_v - 0.005)).clamp_min(0.0) * 40.0).square().mean()
                        + ((seed_e_min - loc_e_s[:, 2]).clamp_min(0.0) * 40.0).square().mean()
                        + (dw_arm[1:] - dw_arm[:-1]).square().mean() * 4.0
                    )
                    (l_2d + l_3d).backward()
                    opt_arm.step()
                with torch.no_grad():
                    q_new_a = qmul(self.q_body_base, qexp(dw_arm * arm_ctrl_mask)).cpu().numpy()
                    q_new_a /= np.linalg.norm(q_new_a, axis=-1, keepdims=True)
                    q_new_a = align_quaternion_signs(q_new_a)
                    self.q_body_base = _t(q_new_a, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(q_new_a), device=self.device)

            self.anterior_arm_cfgs.append(dict(
                h_id=1 if is_right else 0,
                wri_j=wri_j,
                elb_j=elb_j,
                min_skin_clear_m=c_min_v,
                max_skin_clear_m=c_max_v,
                min_elbow_fwd_m=e_min_v,
                idx_exp=_idx(np.flatnonzero(sel_exp), device=self.device),
                idx_mid=_idx(np.flatnonzero(sel_mid), device=self.device),
                idx_rest_exp=idx_rest_exp,
            ))

        # 2d) Inertial front-back split / kneel slide heading & collinear track constraints
        self.split_slide_cfgs = []
        for sc_cfg in cfg.get("split_slide_constraints", []):
            r0, r1 = float(sc_cfg["apply_range_s"][0]), float(sc_cfg["apply_range_s"][1])
            ref0, ref1 = float(sc_cfg["ref_range_s"][0]), float(sc_cfg["ref_range_s"][1])
            f_front = 0 if str(sc_cfg.get("front_foot", "left")).lower() in ("left", "l", "0") else 1
            f_rear = 1 - f_front
            sel_apply = np.flatnonzero((self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4))
            sel_ref = np.flatnonzero((self.times >= ref0 - 1e-4) & (self.times <= ref1 + 1e-4))
            self.split_slide_cfgs.append(dict(
                f_front=f_front,
                f_rear=f_rear,
                k_rear=4 + f_rear,
                idx_apply=_idx(sel_apply, device=self.device),
                idx_ref=_idx(sel_ref, device=self.device),
            ))

        # 2e) Two-foot Spread-Eagle / Ina Bauer concentric edge carving & wide-turnout mechanics
        self.spread_eagle_cfgs = []
        se_mask_np = np.zeros(self.n, dtype=bool)
        for r0_tr, r1_tr in cfg.get("turnout_relax_ranges_s", []):
            se_mask_np |= (self.times >= float(r0_tr) - 1e-4) & (self.times <= float(r1_tr) + 1e-4)
        for se_cfg in cfg.get("spread_eagle_constraints", []):
            r0, r1 = float(se_cfg["range_s"][0]), float(se_cfg["range_s"][1])
            f_lead = 0 if str(se_cfg.get("lead_foot", "left")).lower() in ("left", "l", "0") else 1
            f_trail = 1 - f_lead
            sel_se = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            se_mask_np |= sel_se

            # Relax barefoot walking lower-limb priors during 180-deg turnout Spread-Eagle / Ina Bauer
            sel_d1 = sel_se[:-1] | sel_se[1:]
            leg_cols = [0, 1, 3, 4, 6, 7]
            w_pose_np = self.prior_inv_var_t.cpu().numpy()
            w_pose_np[np.ix_(sel_se, leg_cols)] *= 0.03
            self.prior_inv_var_t = _t(w_pose_np, device=self.device)
            w_vel_np = self.prior_vel_w21_t.cpu().numpy()
            w_vel_np[np.ix_(sel_d1, leg_cols)] *= 0.03
            self.prior_vel_w21_t = _t(w_vel_np, device=self.device)

            sel_ia = np.flatnonzero(sel_se)
            sel_ia = sel_ia[(sel_ia >= 2) & (sel_ia <= self.n - 3)]

            # Warm-start trailing leg & skate controls into smooth backward-tangent concentric turnout basin (torso frozen!)
            ctrl_se = self.unfreeze_s_np & (self.greville >= r0 - 0.04) & (self.greville <= r1 + 0.04)
            if ctrl_se.any() and len(sel_ia) >= 6:
                trail_jids = [1, 4, 7] if f_trail == 0 else [2, 5, 8]
                hip_j_tr = 1 if f_trail == 0 else 2
                ank_j_tr = 7 if f_trail == 0 else 8
                leg_mask = torch.zeros((self.m, 22, 1), device=self.device)
                leg_mask[_idx(np.flatnonzero(ctrl_se), device=self.device)[:, None], _idx(trail_jids, device=self.device)[None, :]] = 1.0
                sk_mask = torch.zeros((self.m, 2, 1), device=self.device)
                sk_mask[_idx(np.flatnonzero(ctrl_se), device=self.device), f_trail] = 1.0

                with torch.no_grad():
                    P_all = (self.p_body_base[self.idx_p_exp] * self.b_p_exp[:, :, None]).sum(dim=1).cpu().numpy()
                    P_sm = gaussian_filter1d(P_all[:, :2], sigma=4.5, axis=0)
                    v_psm = np.gradient(P_sm, DT_S, axis=0)
                    u_trv = v_psm / np.maximum(np.linalg.norm(v_psm, axis=-1, keepdims=True), 0.25)
                    h_tgt_t = _t((-u_trv[sel_ia]).astype(np.float32), device=self.device)

                    O_all = (self.p_skate_base[self.idx_exp] * self.b_exp[:, :, None, None]).sum(dim=1).cpu().numpy()
                    O_tr_sm = gaussian_filter1d(O_all[:, f_trail, :2], sigma=4.5, axis=0)
                    o_tgt_t = _t(O_tr_sm[sel_ia].astype(np.float32), device=self.device)

                dw_leg = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                dp_sk_w = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                dw_sk_w = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                opt_se = torch.optim.Adam([
                    {"params": [dp_sk_w], "lr": 0.025},
                    {"params": [dw_leg, dw_sk_w], "lr": 0.045},
                ])
                ia_t = _idx(sel_ia, device=self.device)
                for _ in range(90):
                    opt_se.zero_grad()
                    P_sub = (self.p_body_base[self.idx_p_exp[ia_t]] * self.b_p_exp[ia_t, :, None]).sum(dim=1)
                    _, q_b_sub, lR_sub = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_leg * leg_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    J_sub, R_sub = self._fk_body(P_sub, lR_sub)
                    O_sub, _, Rsk_sub = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        dp_sk_w * sk_mask, dw_sk_w * sk_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    bl_sub = O_sub[:, f_trail, None] + torch.einsum("nij,kj->nki", Rsk_sub[:, f_trail], self.blade_pts_local_t[f_trail])
                    ch_xy = bl_sub[:, 2, :2] - bl_sub[:, 0, :2]
                    h_cur = ch_xy / torch.linalg.vector_norm(ch_xy, dim=-1, keepdim=True).clamp_min(0.05)
                    z_gl = (bl_sub[:, :3, 2] - self.rocker_clear_t[f_trail][None]) * 100.0
                    rel_r = torch.matmul(R_sub[:, ank_j_tr].transpose(-1, -2), Rsk_sub[:, f_trail])
                    hip_d = torch.linalg.vector_norm(O_sub[:, f_trail] - J_sub[:, hip_j_tr], dim=-1)
                    l_se = (
                        (1.0 - (h_cur * h_tgt_t).sum(-1)).mean() * 45.0
                        + ((O_sub[:, f_trail, :2] - o_tgt_t) / 0.04).square().sum(-1).mean() * 2.0
                        + (z_gl / 0.25).square().mean() * 4.0
                        + ((J_sub[:, ank_j_tr] - O_sub[:, f_trail]) * 100.0).square().sum(-1).mean() * 3.0
                        + (3.0 - rel_r.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 25.0
                        + ((hip_d - self.max_leg_reach_t[f_trail]).clamp_min(0.0) * 100.0).square().mean() * 40.0
                        + (dw_leg[1:] - dw_leg[:-1]).square().mean() * 5.0
                        + (dw_sk_w[1:] - dw_sk_w[:-1]).square().mean() * 5.0
                    )
                    l_se.backward()
                    opt_se.step()
                with torch.no_grad():
                    qb_n = qmul(self.q_body_base, qexp(dw_leg * leg_mask)).cpu().numpy()
                    qb_n /= np.linalg.norm(qb_n, axis=-1, keepdims=True)
                    qb_n = align_quaternion_signs(qb_n)
                    self.q_body_base = _t(qb_n, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_n), device=self.device)

                    qs_n = qmul(self.q_skate_base, qexp(dw_sk_w * sk_mask)).cpu().numpy()
                    qs_n /= np.linalg.norm(qs_n, axis=-1, keepdims=True)
                    qs_n = align_quaternion_signs(qs_n)
                    self.q_skate_base = _t(qs_n, device=self.device)
                    self.chart_skate = _t(edge_chart_from_quat_controls(qs_n), device=self.device)
                    self.p_skate_base = self.p_skate_base + (dp_sk_w * sk_mask).detach()

            self.spread_eagle_cfgs.append(dict(
                f_lead=f_lead,
                f_trail=f_trail,
                idx_ia=_idx(sel_ia, device=self.device),
            ))
        self.spread_eagle_mask_t = _t(se_mask_np, device=self.device, dtype=torch.bool) if se_mask_np.any() else None

        # Precompute exact 3D solid-boot + blade medial-sphere cover & 12-sphere tapered leg-volume cover
        sk_v_all = self.bundle["skate_mesh_local_m"].astype(np.float64)
        sk_f_all = self.bundle["skate_mesh_faces"].astype(np.int32)
        sk_p_all = self.bundle["skate_mesh_parts"]
        st_vids_c = np.unique(sk_f_all[np.isin(sk_p_all, ("steel_runner", "toe_pick_head"))])
        bt_body_vids_c = np.unique(sk_f_all[np.isin(sk_p_all, ("upper", "outsole", "heel_block"))])
        bt_mask_c = np.ones(sk_v_all.shape[1], dtype=bool)
        bt_mask_c[st_vids_c] = False
        sph_lr = []
        boot_body_sph_lr = []
        for f_c in (0, 1):
            v_c = sk_v_all[f_c]
            vb_c, vs_c = v_c[bt_mask_c], v_c[st_vids_c]
            vbb_c = v_c[bt_body_vids_c] if len(bt_body_vids_c) > 0 else vb_c
            sph_f = []
            bb_sph_f = []
            ys_c = np.linspace(vb_c[:, 1].min(), vb_c[:, 1].max(), 6)
            zs_c = np.linspace(vb_c[:, 2].min(), vb_c[:, 2].max(), 9)
            for iy in range(5):
                for iz in range(8):
                    mc = (vb_c[:, 1] >= ys_c[iy] - 1e-5) & (vb_c[:, 1] <= ys_c[iy + 1] + 1e-5) & (vb_c[:, 2] >= zs_c[iz] - 1e-5) & (vb_c[:, 2] <= zs_c[iz + 1] + 1e-5)
                    if mc.any():
                        sub_c = vb_c[mc]
                        ctr_c = 0.5 * (sub_c.min(axis=0) + sub_c.max(axis=0))
                        rad_c = float(np.linalg.norm(sub_c - ctr_c, axis=-1).max()) + 0.0020
                        sph_f.append([ctr_c[0], ctr_c[1], ctr_c[2], rad_c])
            ys_bb = np.linspace(vbb_c[:, 1].min(), vbb_c[:, 1].max(), 5)
            zs_bb = np.linspace(vbb_c[:, 2].min(), vbb_c[:, 2].max(), 8)
            for iy in range(4):
                for iz in range(7):
                    mc = (vbb_c[:, 1] >= ys_bb[iy] - 1e-5) & (vbb_c[:, 1] <= ys_bb[iy + 1] + 1e-5) & (vbb_c[:, 2] >= zs_bb[iz] - 1e-5) & (vbb_c[:, 2] <= zs_bb[iz + 1] + 1e-5)
                    if mc.any():
                        sub_b = vbb_c[mc]
                        ctr_b = 0.5 * (sub_b.min(axis=0) + sub_b.max(axis=0))
                        rad_b = float(np.linalg.norm(sub_b - ctr_b, axis=-1).max()) + 0.0015
                        bb_sph_f.append([ctr_b[0], ctr_b[1], ctr_b[2], rad_b])
            zs_sc = np.linspace(vs_c[:, 2].min(), vs_c[:, 2].max(), 11)
            for iz in range(10):
                mc = (vs_c[:, 2] >= zs_sc[iz] - 1e-5) & (vs_c[:, 2] <= zs_sc[iz + 1] + 1e-5)
                if mc.any():
                    sub_c = vs_c[mc]
                    ctr_c = 0.5 * (sub_c.min(axis=0) + sub_c.max(axis=0))
                    rad_c = float(np.linalg.norm(sub_c - ctr_c, axis=-1).max()) + 0.0020
                    sph_f.append([ctr_c[0], ctr_c[1], ctr_c[2], rad_c])
            sph_lr.append(np.asarray(sph_f, dtype=np.float32))
            boot_body_sph_lr.append(np.asarray(bb_sph_f, dtype=np.float32))
        self.skate_sph_L_t = _t(sph_lr[0][:, :3], device=self.device)
        self.skate_sph_R_t = _t(sph_lr[1][:, :3], device=self.device)
        sk_pair_pad = float(self.batch_cfg.get("skate_pair_pad_m", 0.0))
        self.skate_pair_rad_t = _t(sph_lr[0][:, 3:4] + sph_lr[1][None, :, 3] + sk_pair_pad, device=self.device)

        leg_th_s = np.array([0.20, 0.36, 0.50, 0.64, 0.78, 0.90], dtype=np.float32)
        leg_sh_s = np.array([0.00, 0.14, 0.28, 0.42, 0.56, 0.70, 0.80, 0.90], dtype=np.float32)
        leg_rad = np.array([0.040, 0.036, 0.038, 0.039, 0.038, 0.036, 0.036, 0.036, 0.035, 0.034, 0.033, 0.032, 0.031, 0.030], dtype=np.float32)
        self.leg_th_s_t = _t(leg_th_s[None, :, None], device=self.device)
        self.leg_sh_s_t = _t(leg_sh_s[None, :, None], device=self.device)
        leg_pair_sc = float(self.batch_cfg.get("leg_pair_rad_scale", 0.74))
        self.leg_pair_rad_t = _t((leg_rad[:, None] + leg_rad[None, :]) * leg_pair_sc, device=self.device)
        r_sk_leg14 = np.array([0.058, 0.055, 0.053, 0.050, 0.047, 0.044, 0.044, 0.046, 0.045, 0.043, 0.040, 0.037, 0.034, 0.031], dtype=np.float32)
        self.skL_leg_rad_t = _t(sph_lr[0][:, 3:4] + r_sk_leg14[None, :], device=self.device)
        self.skR_leg_rad_t = _t(sph_lr[1][:, 3:4] + r_sk_leg14[None, :], device=self.device)

        # Whole-body 3D solid self-collision radii (Ellipsoidal Torso/Hip/Head vs Legs, Upper+Forearm+Hand vs Torso/Hip/Head & Proximal/Mid Thighs, ArmL vs ArmR)
        # leg indices in legL/legR (14 spheres): [3..13] = thigh(0.64,0.78,0.90) + shin(0.00..0.80) for Torso-Leg;
        # [0..4] = thigh(0.20, 0.36, 0.50, 0.64) for Arm-Leg (leaves knee, shin, ankle & boot completely free for hand-on-knee stand-up & catch-foot grasps!)
        r_tor4 = np.array([0.072, 0.078, 0.080, 0.056], dtype=np.float32)  # [J_3, J_6, J_9, head]
        r_tleg10 = leg_rad[3:13]
        r_tleg20 = np.concatenate([r_tleg10, r_tleg10])
        tor_leg_sc = float(self.batch_cfg.get("tor_leg_rad_scale", 0.82))
        self.tor_leg_rad_t = _t((r_tor4[:, None] + r_tleg20[None, :]) * tor_leg_sc, device=self.device)  # (4, 20)

        arm_ua_s = np.array([0.48, 0.76], dtype=np.float32)
        arm_fa_s = np.array([0.00, 0.35, 0.68, 1.00, 1.24], dtype=np.float32)
        self.arm_ua_s_t = _t(arm_ua_s[None, :, None], device=self.device)
        self.arm_fa_s_t = _t(arm_fa_s[None, :, None], device=self.device)
        r_arm7 = np.array([0.032, 0.031, 0.030, 0.028, 0.025, 0.023, 0.022], dtype=np.float32)
        r_arm14 = np.concatenate([r_arm7, r_arm7])
        # 13 ellipsoidal torso+hip+head spheres: [pelvis_mid, J_1, J_2, J_3, J_3+lat, J_3-lat, J_6, J_6+sho, J_6-sho, J_9, J_9+sho, J_9-sho, head]
        r_tor13 = np.array([0.072, 0.068, 0.068, 0.076, 0.066, 0.066, 0.080, 0.070, 0.070, 0.082, 0.068, 0.068, 0.046], dtype=np.float32)
        arm_tor_sc = float(self.batch_cfg.get("arm_tor_rad_scale", 0.94))
        self.arm_tor_rad_t = _t((r_arm14[:, None] + r_tor13[None, :]) * arm_tor_sc, device=self.device)  # (14, 13)
        r_thigh4 = np.array([0.064, 0.060, 0.056, 0.052], dtype=np.float32)
        r_aleg8 = np.concatenate([r_thigh4, r_thigh4])
        arm_leg_sc = float(self.batch_cfg.get("arm_leg_rad_scale", 0.94))
        self.arm_leg_rad_t = _t((r_arm14[:, None] + r_aleg8[None, :]) * arm_leg_sc, device=self.device)  # (14, 8)
        self.arm_pair_rad_t = _t((r_arm7[:, None] + r_arm7[None, :]) * 0.82, device=self.device)  # (7, 7)

        r_fa6 = np.array([0.030, 0.028, 0.026, 0.025, 0.024, 0.024], dtype=np.float32)
        r_fa12 = np.concatenate([r_fa6, r_fa6])
        arm_dleg_sc = float(self.batch_cfg.get("arm_distal_leg_rad_scale", 0.0))
        if arm_dleg_sc > 0.0:
            r_dleg15 = np.concatenate([leg_rad[4:11], leg_rad[4:12]])
            self.arm_dleg_rad_t = _t((r_fa12[:, None] + r_dleg15[None, :]) * arm_dleg_sc, device=self.device)
        else:
            self.arm_dleg_rad_t = None

        arm_boot_sc = float(self.batch_cfg.get("arm_boot_rad_scale", 0.0))
        if arm_boot_sc > 0.0:
            self.boot_body_sph_L_t = _t(boot_body_sph_lr[0][:, :3], device=self.device)
            self.boot_body_sph_R_t = _t(boot_body_sph_lr[1][:, :3], device=self.device)
            self.arm_bootL_rad_t = _t((r_fa12[:, None] + boot_body_sph_lr[0][None, :, 3]) * arm_boot_sc, device=self.device)
            self.arm_bootR_rad_t = _t((r_fa12[:, None] + boot_body_sph_lr[1][None, :, 3]) * arm_boot_sc, device=self.device)
        else:
            self.boot_body_sph_L_t = None
            self.boot_body_sph_R_t = None
            self.arm_bootL_rad_t = None
            self.arm_bootR_rad_t = None

        halo_e_idx = np.flatnonzero(self.halo_exp_np)
        halo_m_idx = np.flatnonzero((self.halo_exp_np[:-1] | self.halo_exp_np[1:]))
        self.idx_halo_exp_t = _idx(halo_e_idx, device=self.device)
        self.idx_halo_mid_t = _idx(halo_m_idx, device=self.device)
        ac_rng = self.batch_cfg.get("arm_clearance_range_s")
        if ac_rng is not None:
            ac_full = (self.times >= float(ac_rng[0]) - 1e-4) & (self.times <= float(ac_rng[1]) + 1e-4) & self.active_exp_np
        else:
            ac_full = self.active_exp_np.copy()
        self.arm_clr_full_t = _t(ac_full.astype(np.float32), device=self.device)
        self.arm_clr_exp_t = _t(ac_full[halo_e_idx].astype(np.float32), device=self.device)
        self.arm_clr_mid_t = _t((ac_full[:-1] & ac_full[1:])[halo_m_idx].astype(np.float32), device=self.device)

        # 2f) Single-foot directed non-holonomic edge glide constraints (forbids end-on 2D false broadside skids!)
        self.directed_glide_cfgs = []
        for dg_cfg in cfg.get("directed_glide_constraints", []):
            r0, r1 = float(dg_cfg["range_s"][0]), float(dg_cfg["range_s"][1])
            f_id = 0 if str(dg_cfg.get("foot", "left")).lower().startswith("l") else 1
            sgn = -1.0 if str(dg_cfg.get("direction", "backward")).lower().startswith("b") else 1.0
            max_slip_rad = float(np.deg2rad(float(dg_cfg.get("max_slip_deg", 10.0))))
            cos_min = float(np.cos(max_slip_rad))
            sel_dg = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            sel_ia = np.flatnonzero(sel_dg)
            sel_ia = sel_ia[(sel_ia >= 2) & (sel_ia <= self.n - 3)]

            # Relax ankle/knee/hip prior slightly on the gliding leg so blade tangent aligns cleanly with velocity
            leg_c = [0, 3, 6] if f_id == 0 else [1, 4, 7]
            w_pose_np = self.prior_inv_var_t.cpu().numpy()
            w_pose_np[np.ix_(sel_dg, leg_c)] *= 0.18
            self.prior_inv_var_t = _t(w_pose_np, device=self.device)

            ctrl_dg = self.unfreeze_s_np & (self.greville >= r0 - 0.04) & (self.greville <= r1 + 0.04)
            if bool(dg_cfg.get("seed_align", True)) and ctrl_dg.any() and len(sel_ia) >= 4:
                leg_jids = [1, 4, 7] if f_id == 0 else [2, 5, 8]
                hip_j_g, ank_j_g = (1, 7) if f_id == 0 else (2, 8)
                leg_mask = torch.zeros((self.m, 22, 1), device=self.device)
                leg_mask[_idx(np.flatnonzero(ctrl_dg), device=self.device)[:, None], _idx(leg_jids, device=self.device)[None, :]] = 1.0
                sk_mask = torch.zeros((self.m, 2, 1), device=self.device)
                sk_mask[_idx(np.flatnonzero(ctrl_dg), device=self.device), f_id] = 1.0

                with torch.no_grad():
                    O_all = (self.p_skate_base[self.idx_exp] * self.b_exp[:, :, None, None]).sum(dim=1).cpu().numpy()
                    O_sm = gaussian_filter1d(O_all[:, f_id, :2], sigma=3.0, axis=0)
                    v_osm = np.gradient(O_sm, DT_S, axis=0)
                    u_ov = v_osm / np.maximum(np.linalg.norm(v_osm, axis=-1, keepdims=True), 0.20)
                    h_tgt_t = _t((sgn * u_ov[sel_ia]).astype(np.float32), device=self.device)

                dw_leg = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                dw_sk_w = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                opt_dg = torch.optim.Adam([dw_leg, dw_sk_w], lr=0.045)
                ia_t = _idx(sel_ia, device=self.device)
                for _ in range(95):
                    opt_dg.zero_grad()
                    P_sub = (self.p_body_base[self.idx_p_exp[ia_t]] * self.b_p_exp[ia_t, :, None]).sum(dim=1)
                    _, _, lR_sub = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_leg * leg_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    J_sub, R_sub = self._fk_body(P_sub, lR_sub)
                    O_sub, _, Rsk_sub = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        torch.zeros((self.m, 2, 3), device=self.device), dw_sk_w * sk_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    bl_sub = O_sub[:, f_id, None] + torch.einsum("nij,kj->nki", Rsk_sub[:, f_id], self.blade_pts_local_t[f_id])
                    ch_xy = bl_sub[:, 2, :2] - bl_sub[:, 0, :2]
                    h_cur = ch_xy / torch.linalg.vector_norm(ch_xy, dim=-1, keepdim=True).clamp_min(0.05)
                    z_gl = (bl_sub[:, :3, 2] - self.rocker_clear_t[f_id][None]) * 100.0
                    rel_r = torch.matmul(R_sub[:, ank_j_g].transpose(-1, -2), Rsk_sub[:, f_id])
                    hip_d = torch.linalg.vector_norm(O_sub[:, f_id] - J_sub[:, hip_j_g], dim=-1)
                    l_dg = (
                        (1.0 - (h_cur * h_tgt_t).sum(-1)).mean() * 45.0
                        + (z_gl / 0.25).square().mean() * 3.5
                        + ((J_sub[:, ank_j_g] - O_sub[:, f_id]) * 100.0).square().sum(-1).mean() * 4.0
                        + (3.0 - rel_r.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 28.0
                        + ((hip_d - self.max_leg_reach_t[f_id]).clamp_min(0.0) * 100.0).square().mean() * 40.0
                        + (dw_leg[1:] - dw_leg[:-1]).square().mean() * 5.0
                        + (dw_sk_w[1:] - dw_sk_w[:-1]).square().mean() * 5.0
                    )
                    l_dg.backward()
                    opt_dg.step()
                with torch.no_grad():
                    qb_n = qmul(self.q_body_base, qexp(dw_leg * leg_mask)).cpu().numpy()
                    qb_n /= np.linalg.norm(qb_n, axis=-1, keepdims=True)
                    qb_n = align_quaternion_signs(qb_n)
                    self.q_body_base = _t(qb_n, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_n), device=self.device)

                    qs_n = qmul(self.q_skate_base, qexp(dw_sk_w * sk_mask)).cpu().numpy()
                    qs_n /= np.linalg.norm(qs_n, axis=-1, keepdims=True)
                    qs_n = align_quaternion_signs(qs_n)
                    self.q_skate_base = _t(qs_n, device=self.device)
                    self.chart_skate = _t(edge_chart_from_quat_controls(qs_n), device=self.device)

            self.directed_glide_cfgs.append(dict(
                f_id=f_id,
                sgn=sgn,
                cos_min=cos_min,
                idx_ia=_idx(sel_ia, device=self.device),
            ))

        # 2g) Landing free-leg uncrossing homotopy unknotting (wraps free leg anteriorly around support leg without pass-through!)
        self.free_leg_uncross_cfgs = []
        for uc_cfg in cfg.get("free_leg_uncross_constraints", []):
            r0, r1 = float(uc_cfg["range_s"][0]), float(uc_cfg["range_s"][1])
            f_sup = 0 if str(uc_cfg.get("support_foot", "right")).lower().startswith("l") else 1
            f_free = 1 - f_sup
            min_ant_m = float(uc_cfg.get("min_ant_clear_m", 0.16))
            clear_med_m = float(uc_cfg.get("clear_medial_m", 0.23))

            sel_uc_exp = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            t_mid_arr = 0.5 * (self.times[:-1] + self.times[1:])
            sel_uc_mid = (t_mid_arr >= r0 - 1e-4) & (t_mid_arr <= r1 + 1e-4)

            # Relax knotted GVHMR prior on free leg over uncross window so anterior homotopy branch is not pulled backward
            sel_prior_uc = (self.times >= r0 - 0.04) & (self.times <= r1 + 0.08)
            sel_d1_uc = sel_prior_uc[:-1] | sel_prior_uc[1:]
            free_cols = [0, 3, 6] if f_free == 0 else [1, 4, 7]
            w_pose_np = self.prior_inv_var_t.cpu().numpy()
            w_pose_np[np.ix_(sel_prior_uc, free_cols)] *= 0.04
            self.prior_inv_var_t = _t(w_pose_np, device=self.device)
            w_vel_np = self.prior_vel_w21_t.cpu().numpy()
            w_vel_np[np.ix_(sel_d1_uc, free_cols)] *= 0.04
            self.prior_vel_w21_t = _t(w_vel_np, device=self.device)

            ctrl_uc = self.unfreeze_s_np & (self.greville >= r0 - 0.02) & (self.greville <= r1 + 0.05)
            sel_seed_uc = np.flatnonzero((self.times >= r0 - 0.02) & (self.times <= r1 + 0.04))
            if bool(uc_cfg.get("seed_ik", True)) and ctrl_uc.any() and len(sel_seed_uc) >= 3:
                free_jids = [1, 4, 7] if f_free == 0 else [2, 5, 8]
                hip_f, kn_f, ak_f = (1, 4, 7) if f_free == 0 else (2, 5, 8)
                kn_s, ak_s = (5, 8) if f_free == 0 else (4, 7)
                med_sgn = 1.0 if f_free == 0 else -1.0

                leg_mask = torch.zeros((self.m, 22, 1), device=self.device)
                leg_mask[_idx(np.flatnonzero(ctrl_uc), device=self.device)[:, None], _idx(free_jids, device=self.device)[None, :]] = 1.0
                sk_mask = torch.zeros((self.m, 2, 1), device=self.device)
                sk_mask[_idx(np.flatnonzero(ctrl_uc), device=self.device), f_free] = 1.0
                ia_t = _idx(sel_seed_uc, device=self.device)

                with torch.no_grad():
                    P_orig = (self.p_body_base[self.idx_p_exp[ia_t]] * self.b_p_exp[ia_t, :, None]).sum(dim=1)
                    _, _, lR_orig = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), torch.zeros((self.m, 22, 3), device=self.device),
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    J_orig, R_orig = self._fk_body(P_orig, lR_orig)
                    cam_c_sub = self.camera_t[ia_t, 13:16] * self.scale
                    vec_orig = J_orig[:, ak_f] - cam_c_sub
                    ray_u = vec_orig / torch.linalg.vector_norm(vec_orig, dim=-1, keepdim=True).clamp_min(0.5)
                    p_ant_o = torch.stack([R_orig[:, 0, 0, 2], R_orig[:, 0, 1, 2], torch.zeros_like(R_orig[:, 0, 0, 2])], dim=-1)
                    p_ant_o = p_ant_o / torch.linalg.vector_norm(p_ant_o, dim=-1, keepdim=True).clamp_min(1e-5)
                    p_med_o = med_sgn * torch.stack([-p_ant_o[:, 1], p_ant_o[:, 0], torch.zeros_like(p_ant_o[:, 0])], dim=-1)
                    d_ak_o = J_orig[:, ak_f] - J_orig[:, ak_s]
                    c_gate_o = torch.sigmoid((clear_med_m - (d_ak_o * p_med_o).sum(-1)) / 0.045)
                    need_ant = ((min_ant_m + 0.03) - (d_ak_o * p_ant_o).sum(-1)).clamp_min(0.0) * c_gate_o
                    cos_ra = (ray_u * p_ant_o).sum(-1, keepdim=True)
                    u_shift = cos_ra * ray_u + 0.35 * (p_ant_o - cos_ra * ray_u)
                    denom_s = (u_shift * p_ant_o).sum(-1, keepdim=True).clamp_min(0.30)
                    ak_tgt_3d = (J_orig[:, ak_f] + (need_ant[:, None] / denom_s) * u_shift).detach()

                orig_fl_uc = self.flight_lock_t
                self.flight_lock_t = orig_fl_uc[ia_t]
                dw_leg = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                dp_sk_w = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                dw_sk_w = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                opt_uc = torch.optim.Adam([
                    {"params": [dp_sk_w], "lr": 0.028},
                    {"params": [dw_leg, dw_sk_w], "lr": 0.042},
                ])
                for _ in range(150):
                    opt_uc.zero_grad()
                    P_sub = (self.p_body_base[self.idx_p_exp[ia_t]] * self.b_p_exp[ia_t, :, None]).sum(dim=1)
                    _, q_b_sub, lR_sub = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_leg * leg_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    J_sub, R_sub = self._fk_body(P_sub, lR_sub)
                    O_sub, _, Rsk_sub = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        dp_sk_w * sk_mask, dw_sk_w * sk_mask,
                        self.idx_exp[ia_t], self.b_exp[ia_t], self.beta_exp[ia_t],
                    )
                    p_ant = torch.stack([R_sub[:, 0, 0, 2], R_sub[:, 0, 1, 2], torch.zeros_like(R_sub[:, 0, 0, 2])], dim=-1)
                    p_ant = p_ant / torch.linalg.vector_norm(p_ant, dim=-1, keepdim=True).clamp_min(1e-5)
                    p_med = med_sgn * torch.stack([-p_ant[:, 1], p_ant[:, 0], torch.zeros_like(p_ant[:, 0])], dim=-1)

                    d_ak = J_sub[:, ak_f] - J_sub[:, ak_s]
                    d_sh = 0.5 * (J_sub[:, kn_f] + J_sub[:, ak_f]) - 0.5 * (J_sub[:, kn_s] + J_sub[:, ak_s])
                    d_kn = J_sub[:, kn_f] - J_sub[:, kn_s]
                    lat_med = (d_ak * p_med).sum(dim=-1)
                    c_gate = torch.sigmoid((clear_med_m - lat_med) / 0.045)

                    ant_ak = (d_ak * p_ant).sum(dim=-1)
                    ant_sh = (d_sh * p_ant).sum(dim=-1)
                    ant_kn = (d_kn * p_ant).sum(dim=-1)

                    rel_r = torch.matmul(R_sub[:, ak_f].transpose(-1, -2), Rsk_sub[:, f_free])
                    hip_d = torch.linalg.vector_norm(O_sub[:, f_free] - J_sub[:, hip_f], dim=-1)
                    z_free_sk = (O_sub[:, f_free, 2:3] + torch.einsum("nj,sj->ns", Rsk_sub[:, f_free, 2, :], self.steel_hull_t[f_free])).amin(dim=-1)
                    anat_sub = self._anatomical_structure_loss(q_b_sub)

                    l_uc = (
                        ((J_sub[:, ak_f] - ak_tgt_3d) * 100.0).square().sum(-1).mean() * 2.8
                        + (c_gate * ((min_ant_m + 0.015 - ant_ak).clamp_min(0.0) * 40.0).square()).mean()
                        + (c_gate * ((0.85 * min_ant_m + 0.01 - ant_sh).clamp_min(0.0) * 40.0).square()).mean()
                        + (c_gate * ((0.55 * min_ant_m - ant_kn).clamp_min(0.0) * 35.0).square()).mean()
                        + ((J_sub[:, ak_f, 2] + 0.13 - J_sub[:, kn_f, 2]).clamp_min(0.0) * 80.0).square().mean()
                        + anat_sub * 18.0
                        + self._solid_leg_and_skate_pen(J_sub, O_sub, Rsk_sub) * 1.5
                        + ((0.015 - z_free_sk).clamp_min(0.0) * 80.0).square().mean()
                        + ((J_sub[:, ak_f] - O_sub[:, f_free]) * 100.0).square().sum(-1).mean() * 5.0
                        + (3.0 - rel_r.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 28.0
                        + ((hip_d - self.max_leg_reach_t[f_free]).clamp_min(0.0) * 100.0).square().mean() * 50.0
                        + (dw_leg[1:] - dw_leg[:-1]).square().mean() * 8.0
                        + (dw_sk_w[1:] - dw_sk_w[:-1]).square().mean() * 8.0
                    )
                    l_uc.backward()
                    opt_uc.step()
                self.flight_lock_t = orig_fl_uc
                with torch.no_grad():
                    qb_n = qmul(self.q_body_base, qexp(dw_leg * leg_mask)).cpu().numpy()
                    qb_n /= np.linalg.norm(qb_n, axis=-1, keepdims=True)
                    qb_n = align_quaternion_signs(qb_n)
                    self.q_body_base = _t(qb_n, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_n), device=self.device)

                    qs_n = qmul(self.q_skate_base, qexp(dw_sk_w * sk_mask)).cpu().numpy()
                    qs_n /= np.linalg.norm(qs_n, axis=-1, keepdims=True)
                    qs_n = align_quaternion_signs(qs_n)
                    self.q_skate_base = _t(qs_n, device=self.device)
                    self.chart_skate = _t(edge_chart_from_quat_controls(qs_n), device=self.device)
                    self.p_skate_base = self.p_skate_base + (dp_sk_w * sk_mask).detach()

            self.free_leg_uncross_cfgs.append(dict(
                f_free=f_free,
                f_sup=f_sup,
                kn_f=4 if f_free == 0 else 5,
                ak_f=7 if f_free == 0 else 8,
                kn_s=5 if f_free == 0 else 4,
                ak_s=8 if f_free == 0 else 7,
                med_sgn=1.0 if f_free == 0 else -1.0,
                min_ant_m=min_ant_m,
                clear_med_m=clear_med_m,
                idx_exp=_idx(np.flatnonzero(sel_uc_exp), device=self.device),
                idx_mid=_idx(np.flatnonzero(sel_uc_mid), device=self.device),
            ))

        # 2g_bis) Grounded blind-shot stance & minimum-jerk step tracks (`grounded_stance_tracks`):
        #         Eliminates monocular optical-axis scissor-walking hallucinations when feet are offscreen
        #         during stationary / in-place-pivot / single-step close-up choreography.
        self.grounded_stance_cfgs = []
        if cfg.get("grounded_stance_tracks"):
            bp_loc_np = self.blade_pts_local_t.cpu().numpy().astype(np.float64)
            u_lat_lr = []
            for f_gs in (0, 1):
                uf_g = bp_loc_np[f_gs, 2] - bp_loc_np[f_gs, 0]
                uf_g /= max(float(np.linalg.norm(uf_g)), 1e-6)
                uu_g = -bp_loc_np[f_gs, 1].copy()
                uu_g -= np.dot(uu_g, uf_g) * uf_g
                uu_g /= max(float(np.linalg.norm(uu_g)), 1e-6)
                ul_g = np.cross(uu_g, uf_g)
                ul_g /= max(float(np.linalg.norm(ul_g)), 1e-6)
                u_lat_lr.append(ul_g)
            self.skate_lat_local_t = _t(np.asarray(u_lat_lr, dtype=np.float32), device=self.device)  # (2, 3)

            v_lr_r = self.rest[1].astype(np.float64) - self.rest[2].astype(np.float64)
            v_lr_r /= max(float(np.linalg.norm(v_lr_r)), 1e-6)
            v_up_r = self.rest[3].astype(np.float64) - self.rest[0].astype(np.float64)
            v_up_r -= np.dot(v_up_r, v_lr_r) * v_lr_r
            v_up_r /= max(float(np.linalg.norm(v_up_r)), 1e-6)
            v_fw_r = np.cross(v_lr_r, v_up_r)
            v_fw_r /= max(float(np.linalg.norm(v_fw_r)), 1e-6)
            R_rest_pelvis = np.column_stack([v_lr_r, v_up_r, v_fw_r])

            def _eval_minjerk_track(ts_q: np.ndarray, kfs: list[dict], val_keys: tuple[str, ...], deg_keys: set[str]):
                raw_vals = []
                spans = []
                for kf in kfs:
                    rs_k = kf["range_s"]
                    spans.append((float(rs_k[0]), float(rs_k[1])))
                    raw_vals.append([float(kf[vk]) if not isinstance(kf[vk], (list, tuple)) else [float(y) for y in kf[vk]] for vk in val_keys])
                out_dict = {}
                hold_m = np.zeros(len(ts_q), dtype=np.float64)
                for ki_s, (ta_k, tb_k) in enumerate(spans):
                    if tb_k > ta_k + 0.03:
                        hold_m[(ts_q >= ta_k - 1e-4) & (ts_q <= tb_k + 1e-4)] = 1.0
                for vi, vk in enumerate(val_keys):
                    arr_k = np.asarray([rv[vi] for rv in raw_vals], dtype=np.float64)
                    if vk in deg_keys:
                        arr_k = np.unwrap(np.deg2rad(arr_k), axis=0)
                    shp = (len(ts_q),) + arr_k.shape[1:]
                    res = np.empty(shp, dtype=np.float64)
                    res[ts_q <= spans[0][1]] = arr_k[0]
                    res[ts_q >= spans[-1][0]] = arr_k[-1]
                    for ki in range(len(spans) - 1):
                        ta0, tb0 = spans[ki]
                        ta1, tb1 = spans[ki + 1]
                        m_h1 = (ts_q >= ta1 - 1e-4) & (ts_q <= tb1 + 1e-4)
                        res[m_h1] = arr_k[ki + 1]
                        m_tr = (ts_q > tb0) & (ts_q < ta1)
                        if m_tr.any():
                            tau = np.clip((ts_q[m_tr] - tb0) / max(ta1 - tb0, 1e-4), 0.0, 1.0)
                            s_mj = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
                            if arr_k.ndim == 2:
                                s_mj = s_mj[:, None]
                            res[m_tr] = (1.0 - s_mj) * arr_k[ki] + s_mj * arr_k[ki + 1]
                    out_dict[vk] = res
                return out_dict, hold_m

            for gs_cfg in cfg.get("grounded_stance_tracks", []):
                r0_gs, r1_gs = float(gs_cfg["range_s"][0]), float(gs_cfg["range_s"][1])
                sel_gs = (self.times >= r0_gs - 1e-4) & (self.times <= r1_gs + 1e-4) & self.halo_exp_np
                idx_gs_np = np.flatnonzero(sel_gs)
                if len(idx_gs_np) < 4:
                    continue
                ts_gs = self.times[idx_gs_np]

                if "suppress_ankles_until_s" in gs_cfg:
                    t_sup_a = float(gs_cfg["suppress_ankles_until_s"])
                    m_sa = (self.times >= r0_gs - 1e-4) & (self.times <= t_sup_a + 1e-4)
                    bw_gs = self.body_w_t.cpu().numpy()
                    bw_gs[m_sa, 11:13] = 0.0
                    self.body_w_t = _t(bw_gs, device=self.device)
                    fw_gs = self.anat_foot_w_base_t.cpu().numpy()
                    fw_gs[m_sa] = 0.0
                    self.anat_foot_w_base_t = _t(fw_gs, device=self.device)

                if "suppress_hips_range_s" in gs_cfg:
                    sh0, sh1 = float(gs_cfg["suppress_hips_range_s"][0]), float(gs_cfg["suppress_hips_range_s"][1])
                    m_sh = (self.times >= sh0 - 1e-4) & (self.times <= sh1 + 1e-4)
                    bw_gs = self.body_w_t.cpu().numpy()
                    bw_gs[m_sh, 7:9] = 0.0
                    self.body_w_t = _t(bw_gs, device=self.device)

                tr_L, hold_L = _eval_minjerk_track(ts_gs, gs_cfg["left_keyframes"], ("xy_m", "heading_deg"), {"heading_deg"})
                tr_R, hold_R = _eval_minjerk_track(ts_gs, gs_cfg["right_keyframes"], ("xy_m", "heading_deg"), {"heading_deg"})
                tr_P, _ = _eval_minjerk_track(ts_gs, gs_cfg["pelvis_keyframes"], ("x_m", "heading_deg"), {"heading_deg"})

                xy_tgt_np = np.stack([tr_L["xy_m"], tr_R["xy_m"]], axis=1)  # (N_gs, 2, 2)
                hd_rad_np = np.stack([tr_L["heading_deg"], tr_R["heading_deg"]], axis=1)  # (N_gs, 2)
                h_vec_np = np.stack([np.cos(hd_rad_np), np.sin(hd_rad_np)], axis=-1)  # (N_gs, 2, 2)
                hold_lr_np = np.stack([hold_L, hold_R], axis=1)  # (N_gs, 2)
                px_tgt_np = tr_P["x_m"]  # (N_gs,)
                phd_rad_np = tr_P["heading_deg"]  # (N_gs,)

                # Clean upstream monocular root yaw & lower-body scissor-walk priors over [r0_gs, r1_gs]
                leg_cols_gs = [0, 1, 3, 4, 6, 7]
                sel_d1_gs = sel_gs[:-1] | sel_gs[1:]
                wp_gs = self.prior_inv_var_t.cpu().numpy()
                wp_gs[np.ix_(sel_gs, leg_cols_gs)] *= 0.03
                self.prior_inv_var_t = _t(wp_gs, device=self.device)
                wv_gs = self.prior_vel_w21_t.cpu().numpy()
                wv_gs[np.ix_(sel_d1_gs, leg_cols_gs)] *= 0.03
                self.prior_vel_w21_t = _t(wv_gs, device=self.device)

                fw_p = np.column_stack([np.cos(phd_rad_np), np.sin(phd_rad_np), np.zeros(len(ts_gs))])
                up_p = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(ts_gs), 1))
                lf_p = np.column_stack([-np.sin(phd_rad_np), np.cos(phd_rad_np), np.zeros(len(ts_gs))])
                R_p_tgt = np.einsum("nij,kj->nik", np.stack([lf_p, up_p, fw_p], axis=-1), R_rest_pelvis)
                q_p_tgt = Rotation.from_matrix(R_p_tgt).as_quat()
                pr_np = self.prior_root_q_t.cpu().numpy().copy()
                pr_np[idx_gs_np] = q_p_tgt
                pr_np = align_quaternion_signs(pr_np[:, None, :])[:, 0, :]
                self.prior_root_q_t = _t(pr_np, device=self.device)

                xy_tgt_t = _t(xy_tgt_np.astype(np.float32), device=self.device)
                h_vec_t = _t(h_vec_np.astype(np.float32), device=self.device)
                hold_lr_t = _t(hold_lr_np.astype(np.float32), device=self.device)
                px_tgt_t = _t(px_tgt_np.astype(np.float32), device=self.device)
                qp_tgt_t = _t(pr_np[idx_gs_np].astype(np.float32), device=self.device)
                idx_gs_t = _idx(idx_gs_np, device=self.device)

                sig_move_xy = float(gs_cfg.get("move_xy_sigma_m", 0.022))
                sig_hold_xy = float(gs_cfg.get("hold_xy_sigma_m", 0.006))
                sig_px = float(gs_cfg.get("pelvis_x_sigma_m", 0.045))
                hd_sig_rad = float(np.deg2rad(float(gs_cfg.get("heading_sigma_deg", 5.5))))
                cos_denom = max(1.0 - float(np.cos(hd_sig_rad)), 1e-4)

                # Reseed unfrozen lower-body + skate spline controls directly into clean grounded human stance basin
                ctrl_s_gs = np.flatnonzero(self.unfreeze_s_np & (self.greville >= r0_gs - 0.04) & (self.greville <= r1_gs - 0.02))
                ctrl_p_gs = np.flatnonzero(self.unfreeze_p_np & (self.greville_p >= r0_gs - 0.04) & (self.greville_p <= r1_gs - 0.02))
                if bool(gs_cfg.get("seed_ik", True)) and len(ctrl_s_gs) > 0:
                    p_mask_gs = torch.zeros((self.mp, 1), device=self.device)
                    if len(ctrl_p_gs) > 0:
                        p_mask_gs[_idx(ctrl_p_gs, device=self.device)] = 1.0
                    b_mask_gs = torch.zeros((self.m, 22, 1), device=self.device)
                    b_mask_gs[_idx(ctrl_s_gs, device=self.device)[:, None], _idx([0, 1, 2, 4, 5, 7, 8], device=self.device)[None, :]] = 1.0
                    s_mask_gs = torch.zeros((self.m, 2, 1), device=self.device)
                    s_mask_gs[_idx(ctrl_s_gs, device=self.device)] = 1.0

                    dp_b_gs = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
                    dw_b_gs = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                    dp_s_gs = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    dw_s_gs = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    opt_gs = torch.optim.Adam([
                        {"params": [dp_b_gs, dp_s_gs], "lr": 0.035},
                        {"params": [dw_b_gs, dw_s_gs], "lr": 0.055},
                    ])
                    orig_fl_gs = self.flight_lock_t
                    self.flight_lock_t = orig_fl_gs[idx_gs_t]
                    py_tgt_t = 0.5 * (xy_tgt_t[:, 0, 1] + xy_tgt_t[:, 1, 1])
                    for _ in range(180):
                        opt_gs.zero_grad()
                        P_gs = ((self.p_body_base + dp_b_gs * p_mask_gs)[self.idx_p_exp[idx_gs_t]] * self.b_p_exp[idx_gs_t, :, None]).sum(dim=1)
                        _, qb_gs, lR_gs = eval_lie_spline(
                            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                            torch.zeros((self.m, 3), device=self.device), dw_b_gs * b_mask_gs,
                            self.idx_exp[idx_gs_t], self.b_exp[idx_gs_t], self.beta_exp[idx_gs_t],
                        )
                        J_gs, R_gs = self._fk_body(P_gs, lR_gs)
                        O_gs, _, Rsk_gs = eval_lie_spline(
                            self.p_skate_base, self.q_skate_base, self.chart_skate,
                            dp_s_gs * s_mask_gs, dw_s_gs * s_mask_gs,
                            self.idx_exp[idx_gs_t], self.b_exp[idx_gs_t], self.beta_exp[idx_gs_t],
                        )
                        bl_gs = O_gs[:, :, None] + torch.einsum("nfij,fkj->nfki", Rsk_gs, self.blade_pts_local_t)
                        bmid_gs = 0.5 * (bl_gs[:, :, 0, :2] + bl_gs[:, :, 3, :2])
                        ch_gs = bl_gs[:, :, 2, :2] - bl_gs[:, :, 0, :2]
                        h_gs = ch_gs / torch.linalg.vector_norm(ch_gs, dim=-1, keepdim=True).clamp_min(0.04)
                        lat_z_gs = torch.einsum("nfj,fj->nf", Rsk_gs[:, :, 2, :], self.skate_lat_local_t)
                        z_gl_gs = (bl_gs[:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0

                        uv_gs = self._proj_midpoint(J_gs[:, [16, 17, 4, 5]], sl=idx_gs_t)
                        gt_gs = self.body_uv_t[idx_gs_t][:, [1, 2, 9, 10]]
                        w_gs = self.body_w_t[idx_gs_t][:, [1, 2, 9, 10]]
                        l_2d_gs = (charbonnier((uv_gs - gt_gs) / 6.0, 3.0).sum(-1) * w_gs).mean()

                        dq_rt = qlog(qmul(qconj(qp_tgt_t), qb_gs[:, 0]))
                        rel_r_gs = torch.matmul(R_gs[:, [7, 8]].transpose(-1, -2), Rsk_gs)
                        l_tot_gs = (
                            ((bmid_gs - xy_tgt_t) / 0.015).square().sum((-1, -2)).mean() * 4.0
                            + (1.0 - (h_gs * h_vec_t).sum(-1)).mean() * 55.0
                            + (lat_z_gs / 0.06).square().mean() * 15.0
                            + (z_gl_gs / 0.30).square().mean() * 4.5
                            + ((P_gs[:, 0] - px_tgt_t) / 0.035).square().mean() * 4.0
                            + ((P_gs[:, 1] - py_tgt_t) / 0.14).square().mean() * 1.2
                            + dq_rt.square().sum(-1).mean() * 12.0
                            + l_2d_gs * 3.0
                            + ((J_gs[:, [7, 8]] - O_gs) * 100.0).square().sum(-1).mean() * 5.0
                            + (3.0 - rel_r_gs.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 28.0
                            + self._anatomical_structure_loss(qb_gs) * 10.0
                            + (dw_b_gs[1:] - dw_b_gs[:-1]).square().mean() * 8.0
                            + (dp_s_gs[1:] - dp_s_gs[:-1]).square().mean() * 14.0
                            + (dw_s_gs[1:] - dw_s_gs[:-1]).square().mean() * 10.0
                        )
                        l_tot_gs.backward()
                        opt_gs.step()
                    self.flight_lock_t = orig_fl_gs
                    with torch.no_grad():
                        self.p_body_base = self.p_body_base + (dp_b_gs * p_mask_gs).detach()
                        self.p_skate_base = self.p_skate_base + (dp_s_gs * s_mask_gs).detach()
                        qb_n_gs = align_quaternion_signs(qmul(self.q_body_base, qexp(dw_b_gs * b_mask_gs)).cpu().numpy())
                        qb_n_gs /= np.linalg.norm(qb_n_gs, axis=-1, keepdims=True)
                        self.q_body_base = _t(qb_n_gs, device=self.device)
                        self.chart_body = _t(edge_chart_from_quat_controls(qb_n_gs), device=self.device)
                        qs_n_gs = align_quaternion_signs(qmul(self.q_skate_base, qexp(dw_s_gs * s_mask_gs)).cpu().numpy())
                        qs_n_gs /= np.linalg.norm(qs_n_gs, axis=-1, keepdims=True)
                        self.q_skate_base = _t(qs_n_gs, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_n_gs), device=self.device)
                        self._reset_parameters()
                    print(f"  Applied grounded stance track warm-start across [{r0_gs:.2f}, {r1_gs:.2f}]s ({len(ctrl_s_gs)} controls).")

                sig_xy_gs_t = hold_lr_t * sig_hold_xy + (1.0 - hold_lr_t) * sig_move_xy
                self.grounded_stance_cfgs.append(dict(
                    idx_exp=idx_gs_t,
                    xy_tgt_t=xy_tgt_t,
                    h_vec_t=h_vec_t,
                    hold_lr_t=hold_lr_t,
                    hold_d1_t=hold_lr_t[:-1] * hold_lr_t[1:],
                    sig_xy_t=sig_xy_gs_t[..., None],
                    px_tgt_t=px_tgt_t,
                    sig_px=sig_px,
                    cos_denom=cos_denom,
                ))

        # 2g_ter) Stationary ice contact & frozen pose mean-anchored locks (`stationary_holds`)
        self.stationary_hold_cfgs = []
        for sh_c in cfg.get("stationary_holds", []):
            r0_sh, r1_sh = float(sh_c["range_s"][0]), float(sh_c["range_s"][1])
            sel_sh_m = (self.times >= r0_sh - 1e-4) & (self.times <= r1_sh + 1e-4) & self.halo_exp_np
            idx_sh_np = np.flatnonzero(sel_sh_m)
            if len(idx_sh_np) < 3:
                continue
            kn_jids = [4 if str(s).lower().startswith("l") else 5 for s in sh_c.get("knees", [])]
            sk_fids = [0 if str(s).lower().startswith("l") else 1 for s in sh_c.get("skates", [])]
            leg_cols_sh = []
            if 4 in kn_jids or 0 in sk_fids:
                leg_cols_sh.extend([0, 3, 6])
            if 5 in kn_jids or 1 in sk_fids:
                leg_cols_sh.extend([1, 4, 7])
            if leg_cols_sh:
                # Relax upstream monocular walking/kneeling drift priors on held lower limb(s)
                wp_sh = self.prior_inv_var_t.cpu().numpy()
                wp_sh[np.ix_(sel_sh_m, leg_cols_sh)] *= 0.05
                self.prior_inv_var_t = _t(wp_sh, device=self.device)
                wv_sh = self.prior_vel_w21_t.cpu().numpy()
                wv_sh[np.ix_(sel_sh_m[:-1] | sel_sh_m[1:], leg_cols_sh)] *= 0.05
                self.prior_vel_w21_t = _t(wv_sh, device=self.device)
                if len(kn_jids) >= 2:
                    rw_sh = self.prior_root_w_t.cpu().numpy()
                    rw_sh[sel_sh_m] *= 0.15
                    self.prior_root_w_t = _t(rw_sh, device=self.device)
            if "seed_skate_from_s" in sh_c and sk_fids:
                k_ref_sh = int(np.argmin(np.abs(self.greville - float(sh_c["seed_skate_from_s"]))))
                lo_pad_sh = 0.05 if r0_sh <= float(self.times[0]) + 0.05 else -0.02
                ctrl_sh = self.unfreeze_s_np & (self.greville >= r0_sh - lo_pad_sh) & (self.greville <= r1_sh - 0.02)
                if ctrl_sh.any():
                    with torch.no_grad():
                        ps_mod = self.p_skate_base.cpu().numpy().copy()
                        qs_mod = self.q_skate_base.cpu().numpy().copy()
                        for f_sh in sk_fids:
                            ps_mod[ctrl_sh, f_sh] = ps_mod[k_ref_sh, f_sh]
                            qs_mod[ctrl_sh, f_sh] = qs_mod[k_ref_sh, f_sh]
                        qs_mod = align_quaternion_signs(qs_mod)
                        self.p_skate_base = _t(ps_mod.astype(np.float32), device=self.device)
                        self.q_skate_base = _t(qs_mod, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_mod), device=self.device)
                        self._reset_parameters()
            sel_sh_d1 = np.flatnonzero(sel_sh_m[:-1] & sel_sh_m[1:])
            self.stationary_hold_cfgs.append(dict(
                idx_exp=_idx(idx_sh_np, device=self.device),
                idx_d1=_idx(sel_sh_d1, device=self.device),
                kn_jids=kn_jids,
                sk_fids=sk_fids,
                freeze_skate_pose=bool(sh_c.get("freeze_skate_pose", True)),
                freeze_pelvis=bool(sh_c.get("freeze_pelvis", False)),
                freeze_body_pose=bool(sh_c.get("freeze_body_pose", False)),
                sig_m=float(sh_c.get("sigma_mm", 3.0)) * 0.001,
                sig_rot_rad=float(np.deg2rad(float(sh_c.get("sigma_deg", 0.65)))),
            ))

        # 2h) Elite spin & deep-edge low-glide flexibility ranges (I-spin 180-deg split, deep layback arch, Hydroblade fold)
        sp_flex_np = np.zeros(self.n, dtype=bool)
        for r0, r1 in cfg.get("spin_flexibility_ranges_s", []):
            sp_flex_np |= (self.times >= float(r0) - 1e-4) & (self.times <= float(r1) + 1e-4)
        sit_fold_np = np.zeros(self.n, dtype=bool)
        for r0, r1 in cfg.get("sit_spin_fold_ranges_s", []):
            sit_fold_np |= (self.times >= float(r0) - 1e-4) & (self.times <= float(r1) + 1e-4)
        for de_r in cfg.get("deep_edge_glide_constraints", []):
            r0_d, r1_d = float(de_r["range_s"][0]), float(de_r["range_s"][1])
            sp_flex_np |= (self.times >= r0_d - 0.04) & (self.times <= r1_d + 0.04)
            sit_fold_np |= (self.times >= r0_d - 0.04) & (self.times <= r1_d + 0.04)
        self.spin_flex_mask_t = _t(sp_flex_np, device=self.device, dtype=torch.bool) if sp_flex_np.any() else None
        self.sit_fold_mask_t = _t(sit_fold_np, device=self.device, dtype=torch.bool) if sit_fold_np.any() else None

        lb_flex_np = np.zeros(self.n, dtype=bool)
        for r0, r1 in cfg.get("layback_flex_ranges_s", []):
            lb_flex_np |= (self.times >= float(r0) - 1e-4) & (self.times <= float(r1) + 1e-4)
        self.layback_flex_mask_t = _t(lb_flex_np, device=self.device, dtype=torch.bool) if lb_flex_np.any() else None

        def _smooth_window_1d(ts_arr: np.ndarray, a_s: float, b_s: float, tap_s: float) -> np.ndarray:
            u_w = np.clip(np.minimum(ts_arr - a_s, b_s - ts_arr) / max(tap_s, 0.02), 0.0, 1.0)
            return u_w * u_w * (3.0 - 2.0 * u_w)

        def _blend_rot_controls_so3(
            q_ctrl_np: np.ndarray,
            ctrl_unfrozen: np.ndarray,
            a_s: float,
            b_s: float,
            tap_s: float,
            R_series: np.ndarray,
            slot_ids: list[int],
            w_override_ctrl: np.ndarray | None = None,
        ) -> np.ndarray:
            ck = np.flatnonzero(ctrl_unfrozen & (self.greville > a_s + 1e-4) & (self.greville < b_s - 1e-4))
            if len(ck) == 0:
                return q_ctrl_np
            w_ck = _smooth_window_1d(self.greville[ck], a_s, b_s, tap_s)
            if w_override_ctrl is not None:
                w_ck = w_ck * w_override_ctrl[ck]
            g_clip = np.clip(self.greville[ck], self.times[0], self.times[-1])
            for s_id in slot_ids:
                r_tgt_c = Slerp(self.times, Rotation.from_matrix(R_series[:, s_id]))(g_clip)
                r_org_c = Rotation.from_quat(q_ctrl_np[ck, s_id])
                rv_d = (r_org_c.inv() * r_tgt_c).as_rotvec()
                n_ck = len(rv_d)
                mid_split = n_ck // 2
                # Unwrap left half forward from left boundary principal sheet, right half backward from right boundary principal sheet
                for ii in range(1, mid_split):
                    mag_i = float(np.linalg.norm(rv_d[ii]))
                    if mag_i > 1e-7:
                        ax_i = rv_d[ii] / mag_i
                        cands = rv_d[ii][None, :] + (2.0 * np.pi * np.arange(-2, 3)[:, None]) * ax_i[None, :]
                        rv_d[ii] = cands[int(np.argmin(np.linalg.norm(cands - rv_d[ii - 1][None, :], axis=-1)))]
                for ii in range(n_ck - 2, mid_split - 1, -1):
                    mag_i = float(np.linalg.norm(rv_d[ii]))
                    if mag_i > 1e-7:
                        ax_i = rv_d[ii] / mag_i
                        cands = rv_d[ii][None, :] + (2.0 * np.pi * np.arange(-2, 3)[:, None]) * ax_i[None, :]
                        rv_d[ii] = cands[int(np.argmin(np.linalg.norm(cands - rv_d[ii + 1][None, :], axis=-1)))]
                q_bl = (r_org_c * Rotation.from_rotvec(w_ck[:, None] * rv_d)).as_quat()
                core_m = w_ck > 0.999
                if core_m.any():
                    q_bl[core_m] = r_tgt_c[core_m].as_quat()
                q_ctrl_np[ck, s_id] = q_bl
            return align_quaternion_signs(q_ctrl_np)

        def _apply_frame_prior_blend(
            w_fr: np.ndarray,
            R22_tgt: np.ndarray,
            guided_jids: list[int],
            pose_w_scale: float,
            root_w_scale: float | None = None,
        ) -> None:
            sel_f = np.flatnonzero((w_fr > 1e-4) & self.halo_exp_np)
            if len(sel_f) == 0:
                return
            wf = w_fr[sel_f]
            pq21_np = self.prior_q21_t.cpu().numpy().copy()
            proot_np = self.prior_root_q_t.cpu().numpy().copy()
            winv_np = self.prior_inv_var_t.cpu().numpy().copy()
            wvel_np = self.prior_vel_w21_t.cpu().numpy().copy()
            wroot_np = self.prior_root_w_t.cpu().numpy().copy()

            canon_base_inv_var = float(1.0 / (np.deg2rad(15.0) ** 2))
            if 0 in guided_jids:
                r_p0 = Rotation.from_quat(proot_np[sel_f])
                r_t0 = Rotation.from_matrix(R22_tgt[sel_f, 0])
                rv_0 = (r_p0.inv() * r_t0).as_rotvec()
                proot_np[sel_f] = (r_p0 * Rotation.from_rotvec(wf[:, None] * rv_0)).as_quat()
                proot_np = align_quaternion_signs(proot_np[:, None, :])[:, 0, :]
                if root_w_scale is not None:
                    wroot_np[sel_f] = (1.0 - wf) * wroot_np[sel_f] + wf * float(root_w_scale)

            for j_id in guided_jids:
                if 1 <= j_id <= 21:
                    col = j_id - 1
                    r_pj = Rotation.from_quat(pq21_np[sel_f, col])
                    r_tj = Rotation.from_matrix(R22_tgt[sel_f, j_id])
                    rv_j = (r_pj.inv() * r_tj).as_rotvec()
                    pq21_np[sel_f, col] = (r_pj * Rotation.from_rotvec(wf[:, None] * rv_j)).as_quat()
                    winv_np[sel_f, col] = (1.0 - wf) * winv_np[sel_f, col] + wf * (canon_base_inv_var * float(pose_w_scale))

            pq21_np = align_quaternion_signs(pq21_np)
            self.prior_q21_t = _t(pq21_np, device=self.device)
            self.prior_root_q_t = _t(proot_np, device=self.device)
            self.prior_inv_var_t = _t(winv_np, device=self.device)
            self.prior_root_w_t = _t(wroot_np, device=self.device)

            dq_p = qmul(qconj(self.prior_q21_t[:-1]), self.prior_q21_t[1:])
            dq_p = torch.where(dq_p[..., 3:4] < 0.0, -dq_p, dq_p)
            self.prior_omega21_t = (qlog(dq_p) / DT_S).detach()

            wf_d1 = np.minimum(w_fr[:-1], w_fr[1:])
            sel_d1 = np.flatnonzero((wf_d1 > 1e-4) & (self.halo_exp_np[:-1] & self.halo_exp_np[1:]))
            if len(sel_d1) > 0:
                wd1 = wf_d1[sel_d1]
                for j_id in guided_jids:
                    if 1 <= j_id <= 21:
                        col = j_id - 1
                        wvel_np[sel_d1, col] = (1.0 - wd1) * wvel_np[sel_d1, col] + wd1 * min(float(pose_w_scale) * 0.25, 2.5)
                self.prior_vel_w21_t = _t(wvel_np, device=self.device)

        # 2h-bis) Reference motion packet pose/homotopy priors (`reference_pose_priors`)
        for ref_cfg in cfg.get("reference_pose_priors", []):
            ref_path = self.prog_dir / str(ref_cfg["packet"])
            r0, r1 = float(ref_cfg["range_s"][0]), float(ref_cfg["range_s"][1])
            tap_s = float(ref_cfg.get("taper_s", 0.32))
            pose_sc = float(ref_cfg.get("pose_prior_scale", 1.8))
            root_sc = float(ref_cfg.get("root_prior_scale", 2.0))
            j_list_ref = [int(x) for x in ref_cfg.get("joints", list(range(22)))]

            with np.load(ref_path, allow_pickle=False) as rpkt:
                if not np.array_equal(rpkt["pts"], self.pts):
                    raise ValueError(f"PTS mismatch in reference_pose_priors packet {ref_path.name}")
                ref_P = rpkt["pelvis_world_m"].astype(np.float64)
                ref_lR55 = quat_matrices(rpkt["local_quaternion"])

            body_d_ref = dict(
                rest=self.rest, parents=self.parents,
                mass_ids=self.mass_ids, mass_offsets=self.bundle["mass_offsets"], mass_fraction=self.bundle["mass_fraction"],
            )
            J_ref, R_ref, _, _ = evaluate_fk(ref_P, ref_lR55, body_d_ref, self.mount_local)
            anch_sup_raw = ref_cfg.get("anchor_to_base_support_foot")
            if anch_sup_raw in ("left", "right", 0, 1):
                f_anch = 0 if str(anch_sup_raw).lower().startswith("l") or anch_sup_raw == 0 else 1
                with torch.no_grad():
                    O_base_cur, _, _ = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        torch.zeros((self.m, 2, 3), device=self.device),
                        torch.zeros((self.m, 2, 3), device=self.device),
                        self.idx_exp, self.b_exp, self.beta_exp,
                    )
                d_anch_ref = O_base_cur.cpu().numpy().astype(np.float64)[:, f_anch] - J_ref[:, 7 + f_anch]
                ref_P = ref_P + d_anch_ref
                J_ref = J_ref + d_anch_ref[:, None, :]
            R22_ref = ref_lR55[:, :22].copy()
            w_ref_fr = _smooth_window_1d(self.times, r0, r1, tap_s)
            _apply_frame_prior_blend(w_ref_fr, R22_ref, j_list_ref, pose_sc, root_sc)

            if bool(ref_cfg.get("seed_controls", True)):
                with torch.no_grad():
                    qb_np = _blend_rot_controls_so3(
                        self.q_body_base.cpu().numpy().copy(), self.unfreeze_s_np, r0, r1, tap_s, R22_ref, j_list_ref
                    )
                    self.q_body_base = _t(qb_np, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)

                    if bool(ref_cfg.get("seed_pelvis_pos", True)):
                        ck_p = np.flatnonzero(self.unfreeze_p_np & (self.greville_p > r0 + 1e-4) & (self.greville_p < r1 - 1e-4))
                        if len(ck_p) > 0:
                            wp_c = _smooth_window_1d(self.greville_p[ck_p], r0, r1, tap_s)[:, None]
                            p_interp = np.column_stack([np.interp(self.greville_p[ck_p], self.times, ref_P[:, d_i]) for d_i in range(3)])
                            pb_np = self.p_body_base.cpu().numpy().copy()
                            pb_np[ck_p] = (1.0 - wp_c) * pb_np[ck_p] + wp_c * p_interp
                            self.p_body_base = _t(pb_np.astype(np.float32), device=self.device)

                    raw_sk_feet = ref_cfg.get("seed_skate_feet")
                    if raw_sk_feet is not None:
                        sk_feet = [int(f) for f in raw_sk_feet]
                    elif bool(ref_cfg.get("seed_skates", True)):
                        sk_feet = [0, 1]
                    else:
                        sk_feet = []
                    if sk_feet:
                        O_ref_sk = J_ref[:, [7, 8]].copy()
                        min_sk_z = float(ref_cfg.get("min_seed_skate_z_m", -1.0))
                        if min_sk_z > -0.5:
                            for f_i in sk_feet:
                                O_ref_sk[:, f_i, 2] = np.maximum(O_ref_sk[:, f_i, 2], min_sk_z)
                        R_ref_sk = R_ref[:, [7, 8]]
                        ck_s = np.flatnonzero(self.unfreeze_s_np & (self.greville > r0 + 1e-4) & (self.greville < r1 - 1e-4))
                        if len(ck_s) > 0 and bool(ref_cfg.get("seed_skate_pos", True)):
                            ws_c = _smooth_window_1d(self.greville[ck_s], r0, r1, tap_s)[:, None]
                            ps_np = self.p_skate_base.cpu().numpy().copy()
                            for f_i in sk_feet:
                                o_interp_f = np.column_stack([np.interp(self.greville[ck_s], self.times, O_ref_sk[:, f_i, d_i]) for d_i in range(3)])
                                ps_np[ck_s, f_i] = (1.0 - ws_c) * ps_np[ck_s, f_i] + ws_c * o_interp_f
                            self.p_skate_base = _t(ps_np.astype(np.float32), device=self.device)

                        qs_np = _blend_rot_controls_so3(
                            self.q_skate_base.cpu().numpy().copy(), self.unfreeze_s_np, r0, r1, tap_s, R_ref_sk, sk_feet
                        )
                        self.q_skate_base = _t(qs_np, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_np), device=self.device)
                    self._reset_parameters()

        # 2h-ter) Canonical co-rotating spin posture guides (`canonical_spin_pose_guides`)
        #         De-wrings monocular arm/spine/free-leg local minima in the skater's co-rotating spin frame R_z(psi(t))
        #         while preserving exact continuous spin yaw psi(t) and ice-grounded supporting skate position.
        def _eval_spin_phase_rad(
            phase_cfg: dict,
            J_arr: np.ndarray,
            default_sigma: float,
            blade_pts_arr: np.ndarray | None = None,
            f_sup_idx: int = 0,
            zero_ank_blade_yaw: np.ndarray | None = None,
        ) -> np.ndarray:
            d_rl_p = J_arr[:, 2, :2] - J_arr[:, 1, :2]
            sig_p = float(phase_cfg.get("phase_smooth_sigma", default_sigma))
            psi_def = gaussian_filter1d(
                np.unwrap(np.arctan2(d_rl_p[:, 1], d_rl_p[:, 0])),
                sigma=sig_p,
                mode="nearest",
            )
            off_rad = float(np.deg2rad(float(phase_cfg.get("phase_offset_deg", 0.0))))
            if bool(phase_cfg.get("phase_from_support_skate", False)) and blade_pts_arr is not None:
                ch_sup = blade_pts_arr[:, f_sup_idx, 2, :2] - blade_pts_arr[:, f_sup_idx, 0, :2]
                yaw_sup = gaussian_filter1d(
                    np.unwrap(np.arctan2(ch_sup[:, 1], ch_sup[:, 0])),
                    sigma=sig_p,
                    mode="nearest",
                )
                bl0 = zero_ank_blade_yaw if zero_ank_blade_yaw is not None else np.full(self.n, 0.5 * np.pi, dtype=np.float64)
                psi_sk = yaw_sup - bl0 + off_rad
                t_ref = float(phase_cfg["range_s"][0]) if "range_s" in phase_cfg else float(self.times[self.n // 2])
                k_sh = np.round((np.interp(t_ref, self.times, psi_def) - np.interp(t_ref, self.times, psi_sk)) / (2.0 * np.pi))
                return psi_sk + k_sh * (2.0 * np.pi)
            pkfs = phase_cfg.get("phase_keyframes_deg")
            if not pkfs:
                return psi_def + off_rad
            pk_arr = np.asarray(sorted(pkfs, key=lambda x: float(x[0])), dtype=np.float64)
            t_pk = pk_arr[:, 0]
            deg_pk = pk_arr[:, 1]
            d_deg = np.diff(deg_pk)
            if len(d_deg) == 0 or np.all(d_deg >= 0.0) or np.all(d_deg <= 0.0) or np.ptp(deg_pk) > 360.0:
                rad_pk = np.deg2rad(deg_pk) + off_rad
            else:
                rad_pk = np.unwrap(np.deg2rad(deg_pk)) + off_rad
            k_sh = np.round((np.interp(t_pk[0], self.times, psi_def) - rad_pk[0]) / (2.0 * np.pi))
            rad_pk = rad_pk + k_sh * (2.0 * np.pi)
            psi_kf = PchipInterpolator(t_pk, rad_pk, extrapolate=False)(np.clip(self.times, t_pk[0], t_pk[-1]))
            w_pk = _smooth_window_1d(self.times, float(t_pk[0]) - 0.20, float(t_pk[-1]) + 0.20, 0.20)
            return (1.0 - w_pk) * psi_def + w_pk * psi_kf

        R0_COROT_UP = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        for cg_cfg in cfg.get("canonical_spin_pose_guides", []):
            r0, r1 = float(cg_cfg["range_s"][0]), float(cg_cfg["range_s"][1])
            tap_s = float(cg_cfg.get("taper_s", 0.26))
            f_sup = 0 if str(cg_cfg.get("support_foot", "left")).lower().startswith("l") else 1
            f_free = 1 - f_sup
            ank_sup = 7 + f_sup
            ank_free = 7 + f_free
            pose_sc = float(cg_cfg.get("pose_prior_scale", 1.6))
            root_sc = float(cg_cfg.get("root_prior_scale", 1.8))

            with torch.no_grad():
                st_cg = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
                J_cur = st_cg["J"].cpu().numpy().astype(np.float64)
                lR_cur = st_cg["local_R"].cpu().numpy().astype(np.float64)
                O_sk_cur = st_cg["O_sk"].cpu().numpy().astype(np.float64)
                R_sk_cur = st_cg["R_sk"].cpu().numpy().astype(np.float64)
                blade_pts_cur = st_cg["blade_pts"].cpu().numpy().astype(np.float64)

            kfs = sorted(cg_cfg["keyframes"], key=lambda x: float(x["t_s"]))
            kf_ts = np.array([float(k["t_s"]) for k in kfs], dtype=np.float64)
            all_jids_cg = sorted({int(jk) for k in kfs for jk in k.get("joints_deg", {}).keys()})

            def _interp_kf_vec(vals_kf: np.ndarray, ts_eval: np.ndarray) -> np.ndarray:
                if len(kf_ts) == 1:
                    return np.broadcast_to(vals_kf[0], (len(ts_eval), vals_kf.shape[1])).copy()
                out_v = np.zeros((len(ts_eval), vals_kf.shape[1]), dtype=np.float64)
                out_v[ts_eval <= kf_ts[0]] = vals_kf[0]
                out_v[ts_eval >= kf_ts[-1]] = vals_kf[-1]
                for ki in range(len(kf_ts) - 1):
                    m_seg = (ts_eval >= kf_ts[ki]) & (ts_eval < kf_ts[ki + 1])
                    if m_seg.any():
                        u_s = (ts_eval[m_seg] - kf_ts[ki]) / max(kf_ts[ki + 1] - kf_ts[ki], 1e-4)
                        e_s = (u_s * u_s * (3.0 - 2.0 * u_s))[:, None]
                        out_v[m_seg] = (1.0 - e_s) * vals_kf[ki] + e_s * vals_kf[ki + 1]
                return out_v

            pel_rxz_kf = np.array([[float(k.get("pelvis_rx_deg", 0.0)), float(k.get("pelvis_rz_deg", 0.0))] for k in kfs], dtype=np.float64)
            pel_rxz_t = _interp_kf_vec(pel_rxz_kf, self.times)
            pel_w_kf = np.array([[float(k.get("pelvis_weight", 1.0))] for k in kfs], dtype=np.float64)
            pel_w_t = _interp_kf_vec(pel_w_kf, self.times)[:, 0]
            sync_f_kf = np.array([[float(k.get("sync_free_skate", 0.0))] for k in kfs], dtype=np.float64)
            sync_f_t = _interp_kf_vec(sync_f_kf, self.times)[:, 0]

            R22_cg = lR_cur.copy()
            w_cg_fr = _smooth_window_1d(self.times, r0, r1, tap_s)
            per_j_w_fr: dict[int, np.ndarray] = {}
            for j_id in all_jids_cg:
                j_rvs_kf = []
                j_ws_kf = []
                for k in kfs:
                    jd = k.get("joints_deg", {})
                    if str(j_id) in jd:
                        j_rvs_kf.append([float(v) for v in jd[str(j_id)]])
                        j_ws_kf.append([1.0])
                    else:
                        j_rvs_kf.append([0.0, 0.0, 0.0])
                        j_ws_kf.append([0.0])
                # Fill missing keyframe values from nearest specified keyframe so fade-out keeps target angle smoothly
                j_rvs_arr = np.asarray(j_rvs_kf, dtype=np.float64)
                j_ws_arr = np.asarray(j_ws_kf, dtype=np.float64)
                spec_idx = np.flatnonzero(j_ws_arr[:, 0] > 0.5)
                if len(spec_idx) > 0:
                    for ki in range(len(kfs)):
                        if j_ws_arr[ki, 0] <= 0.5:
                            near_k = spec_idx[int(np.argmin(np.abs(kf_ts[spec_idx] - kf_ts[ki])))]
                            j_rvs_arr[ki] = j_rvs_arr[near_k]
                rv_j_t = _interp_kf_vec(j_rvs_arr, self.times)
                wj_t = _interp_kf_vec(j_ws_arr, self.times)[:, 0]
                per_j_w_fr[j_id] = w_cg_fr * wj_t
                R_j_goal = Rotation.from_rotvec(np.deg2rad(rv_j_t)).as_matrix()
                rj_cur = Rotation.from_matrix(lR_cur[:, j_id])
                rv_jd = (rj_cur.inv() * Rotation.from_matrix(R_j_goal)).as_rotvec()
                R22_cg[:, j_id] = (rj_cur * Rotation.from_rotvec((wj_t[:, None]) * rv_jd)).as_matrix()

            body_d_cg = dict(
                rest=self.rest, parents=self.parents,
                mass_ids=self.mass_ids, mass_offsets=self.bundle["mass_offsets"], mass_fraction=self.bundle["mass_fraction"],
            )
            R_pel_tilt = Rotation.from_euler("xz", pel_rxz_t, degrees=True).as_matrix()
            theta_bl0_cg = None
            if bool(cg_cfg.get("phase_from_support_skate", False)):
                lR0_cg = np.tile(np.eye(3), (self.n, 55, 1, 1))
                lR0_cg[:, :22] = R22_cg
                lR0_cg[:, 0] = R0_COROT_UP[None] @ R_pel_tilt
                _, R_fk0_cg, _, _ = evaluate_fk(np.zeros((self.n, 3)), lR0_cg, body_d_cg, self.mount_local)
                ch_bl_loc = self.blade_pts_local[f_sup, 2] - self.blade_pts_local[f_sup, 0]
                ch_bl0_w = np.einsum("nij,j->ni", R_fk0_cg[:, ank_sup], ch_bl_loc)
                sig_bl0 = float(cg_cfg.get("phase_smooth_sigma", 3.0))
                theta_bl0_cg = gaussian_filter1d(
                    np.unwrap(np.arctan2(ch_bl0_w[:, 1], ch_bl0_w[:, 0])),
                    sigma=sig_bl0,
                    mode="nearest",
                )

            psi_cg = _eval_spin_phase_rad(
                cg_cfg, J_cur, 3.0, blade_pts_arr=blade_pts_cur, f_sup_idx=f_sup, zero_ank_blade_yaw=theta_bl0_cg
            )
            R_spin_z = Rotation.from_rotvec(np.column_stack([np.zeros(self.n), np.zeros(self.n), psi_cg])).as_matrix()
            if bool(cg_cfg.get("stabilize_corot_pelvis", True)):
                R0_goal = R_spin_z @ R0_COROT_UP[None] @ R_pel_tilt
                r0_cur = Rotation.from_matrix(lR_cur[:, 0])
                rv_0d = (r0_cur.inv() * Rotation.from_matrix(R0_goal)).as_rotvec()
                R22_cg[:, 0] = (r0_cur * Rotation.from_rotvec((pel_w_t[:, None]) * rv_0d)).as_matrix()

            # Update frame pose priors per guided joint with its active time profile
            if bool(cg_cfg.get("stabilize_corot_pelvis", True)):
                _apply_frame_prior_blend(w_cg_fr * pel_w_t, R22_cg, [0], pose_sc, root_sc)
            for j_id in all_jids_cg:
                _apply_frame_prior_blend(per_j_w_fr[j_id], R22_cg, [j_id], pose_sc, None)

            if bool(cg_cfg.get("seed_controls", True)):
                lR55_cg = np.tile(np.eye(3), (self.n, 55, 1, 1))
                lR55_cg[:, :22] = R22_cg
                J_rel_cg, R_fk_cg, _, _ = evaluate_fk(np.zeros((self.n, 3)), lR55_cg, body_d_cg, self.mount_local)
                P_centered = O_sk_cur[:, f_sup] - J_rel_cg[:, ank_sup]
                O_free_goal = P_centered + J_rel_cg[:, ank_free]
                R_free_goal = R_fk_cg[:, ank_free]

                with torch.no_grad():
                    qb_np = self.q_body_base.cpu().numpy().copy()
                    if bool(cg_cfg.get("stabilize_corot_pelvis", True)):
                        w_p0_ctrl = np.interp(self.greville, self.times, pel_w_t)
                        qb_np = _blend_rot_controls_so3(qb_np, self.unfreeze_s_np, r0, r1, tap_s, R22_cg, [0], w_override_ctrl=w_p0_ctrl)
                    for j_id in all_jids_cg:
                        wj_ctrl = np.interp(self.greville, self.times, per_j_w_fr[j_id] / np.maximum(w_cg_fr, 1e-6))
                        qb_np = _blend_rot_controls_so3(qb_np, self.unfreeze_s_np, r0, r1, tap_s, R22_cg, [j_id], w_override_ctrl=wj_ctrl)
                    self.q_body_base = _t(qb_np, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)

                    if bool(cg_cfg.get("center_pelvis_over_support", True)):
                        ck_p = np.flatnonzero(self.unfreeze_p_np & (self.greville_p > r0 + 1e-4) & (self.greville_p < r1 - 1e-4))
                        if len(ck_p) > 0:
                            wp_c = (_smooth_window_1d(self.greville_p[ck_p], r0, r1, tap_s) * np.interp(self.greville_p[ck_p], self.times, pel_w_t))[:, None]
                            p_int = np.column_stack([np.interp(self.greville_p[ck_p], self.times, P_centered[:, d_i]) for d_i in range(3)])
                            pb_np = self.p_body_base.cpu().numpy().copy()
                            pb_np[ck_p] = (1.0 - wp_c) * pb_np[ck_p] + wp_c * p_int
                            self.p_body_base = _t(pb_np.astype(np.float32), device=self.device)

                    if np.any(sync_f_t > 1e-3):
                        ck_s = np.flatnonzero(self.unfreeze_s_np & (self.greville > r0 + 1e-4) & (self.greville < r1 - 1e-4))
                        w_sf_ctrl = np.interp(self.greville, self.times, sync_f_t)
                        if len(ck_s) > 0:
                            ws_c = (_smooth_window_1d(self.greville[ck_s], r0, r1, tap_s) * w_sf_ctrl[ck_s])[:, None]
                            o_int = np.column_stack([np.interp(self.greville[ck_s], self.times, O_free_goal[:, d_i]) for d_i in range(3)])
                            ps_np = self.p_skate_base.cpu().numpy().copy()
                            ps_np[ck_s, f_free] = (1.0 - ws_c) * ps_np[ck_s, f_free] + ws_c * o_int
                            self.p_skate_base = _t(ps_np.astype(np.float32), device=self.device)

                        R_sk_goal_both = R_sk_cur.copy()
                        R_sk_goal_both[:, f_free] = R_free_goal
                        qs_np = _blend_rot_controls_so3(
                            self.q_skate_base.cpu().numpy().copy(), self.unfreeze_s_np, r0, r1, tap_s, R_sk_goal_both, [f_free], w_override_ctrl=w_sf_ctrl
                        )
                        self.q_skate_base = _t(qs_np, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_np), device=self.device)
                    self._reset_parameters()

            # Optional end-on occlusion & motion-blur collapse gating on automatic 2D limb keypoints
            bw_cg = self.body_w_t.cpu().numpy().copy()
            sel_gate = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np
            min_ak_sep = float(cg_cfg.get("min_free_ank_sep_px", 0.0))
            min_ak_lift = float(cg_cfg.get("min_free_ank_lift_px", 0.0))
            if min_ak_sep > 0.0 or min_ak_lift > 0.0:
                slot_ak_f = 11 + f_free
                slot_ak_s = 11 + f_sup
                du_ak = np.abs(self.body_uv_np[:, slot_ak_f, 0] - self.body_uv_np[:, slot_ak_s, 0])
                dv_lift = self.body_uv_np[:, slot_ak_s, 1] - self.body_uv_np[:, slot_ak_f, 1]
                bad_ak = sel_gate & (
                    (~np.isfinite(du_ak))
                    | ((min_ak_sep > 0.0) & (du_ak < min_ak_sep))
                    | ((min_ak_lift > 0.0) & (~np.isfinite(dv_lift) | (dv_lift < min_ak_lift)))
                )
                bw_cg[bad_ak, slot_ak_f] = 0.0
            min_kn_sep = float(cg_cfg.get("min_free_knee_sep_px", 0.0))
            if min_kn_sep > 0.0:
                slot_kn_f = 9 + f_free
                slot_kn_s = 9 + f_sup
                d_kn = np.linalg.norm(self.body_uv_np[:, slot_kn_f] - self.body_uv_np[:, slot_kn_s], axis=-1)
                bad_kn = sel_gate & (~np.isfinite(d_kn) | (d_kn < min_kn_sep))
                bw_cg[bad_kn, slot_kn_f] = 0.0
            min_wr_sep = float(cg_cfg.get("min_wrist_sep_px", 0.0))
            if min_wr_sep > 0.0:
                d_wr = np.linalg.norm(self.body_uv_np[:, 5] - self.body_uv_np[:, 6], axis=-1)
                bad_wr = sel_gate & (np.isfinite(d_wr) & (d_wr < min_wr_sep))
                bw_cg[bad_wr, 5] = 0.0
                bw_cg[bad_wr, 6] = 0.0
            if bool(cg_cfg.get("gate_arms_above_pelvis", False)):
                v_hip_top = np.nanmin(self.body_uv_np[:, 7:9, 1], axis=1)
                for s_arm in (3, 4, 5, 6):
                    bad_arm = sel_gate & np.isfinite(v_hip_top) & np.isfinite(self.body_uv_np[:, s_arm, 1]) & (self.body_uv_np[:, s_arm, 1] > v_hip_top - 8.0)
                    bw_cg[bad_arm, s_arm] = 0.0
            self.body_w_t = _t(bw_cg, device=self.device)

        # 2i) Soft telephoto ground-plane vertical tolerance / smooth plane-height profile (`soft_ground_z_ranges`),
        #     quasi-static spin-hold multi-view tomography (`spin_hold_ranges_s`), upright split-spin (`upright_spin_ranges_s`),
        #     and reclined layback (`layback_head_ranges_s`)
        w_sg_np = np.zeros(self.n, dtype=np.float32)
        tol_sg_np = np.full(self.n, 0.65, dtype=np.float32)
        tgt_sg_cm_np = np.zeros(self.n, dtype=np.float32)
        has_tgt_sg_np = np.zeros(self.n, dtype=np.float32)
        for sg_item in cfg.get("soft_ground_z_ranges", []):
            r0, r1 = float(sg_item["range_s"][0]), float(sg_item["range_s"][1])
            tap_s = max(float(sg_item.get("taper_s", 0.50)), 0.04)
            u_lo = np.clip((self.times - (r0 - tap_s)) / tap_s, 0.0, 1.0)
            u_hi = np.clip(((r1 + tap_s) - self.times) / tap_s, 0.0, 1.0)
            u_m = np.minimum(u_lo, u_hi)
            w_cur = (0.5 * (1.0 - np.cos(np.pi * u_m))).astype(np.float32) * self.halo_exp_np.astype(np.float32)
            upd = w_cur > w_sg_np
            if "target_z_keyframes_cm" in sg_item and sg_item["target_z_keyframes_cm"]:
                kfs_z = sorted(sg_item["target_z_keyframes_cm"], key=lambda x: float(x[0]))
                kt_z = np.array([float(x[0]) for x in kfs_z], dtype=np.float64)
                kv_z = np.array([float(x[1]) for x in kfs_z], dtype=np.float64)
                z_prof = np.zeros(self.n, dtype=np.float64)
                z_prof[self.times <= kt_z[0]] = kv_z[0]
                z_prof[self.times >= kt_z[-1]] = kv_z[-1]
                for ki in range(len(kt_z) - 1):
                    m_z = (self.times > kt_z[ki]) & (self.times < kt_z[ki + 1])
                    if m_z.any():
                        uz = (self.times[m_z] - kt_z[ki]) / max(kt_z[ki + 1] - kt_z[ki], 1e-4)
                        ez = uz * uz * (3.0 - 2.0 * uz)
                        z_prof[m_z] = (1.0 - ez) * kv_z[ki] + ez * kv_z[ki + 1]
                band_v = float(sg_item.get("band_tol_cm", 0.55))
                tol_sg_np[upd] = band_v
                tgt_sg_cm_np = np.where(upd, (z_prof * w_cur).astype(np.float32), tgt_sg_cm_np)
                has_tgt_sg_np = np.where(upd, w_cur, has_tgt_sg_np)
            else:
                z_tol_v = float(sg_item.get("z_tol_cm", 9.5))
                tol_sg_np[upd] = z_tol_v
            w_sg_np = np.maximum(w_sg_np, w_cur)
        self.soft_ground_w_t = _t(w_sg_np, device=self.device)
        self.soft_ground_tol_cm_t = _t(tol_sg_np, device=self.device)
        self.soft_ground_target_cm_t = _t(tgt_sg_cm_np, device=self.device)
        self.soft_ground_target_mid_cm_t = _t(0.5 * (tgt_sg_cm_np[:-1] + tgt_sg_cm_np[1:]), device=self.device)
        self.soft_ground_has_tgt_t = _t(has_tgt_sg_np, device=self.device)
        tgt_vz_np = np.gradient(tgt_sg_cm_np.astype(np.float64) * 0.01, DT_S)[1:-1].astype(np.float32)
        self.soft_ground_target_vz_t = _t(tgt_vz_np, device=self.device)

        self.spin_hold_cfgs = []
        unord_hip_mask_np = np.zeros(self.n, dtype=bool)
        unord_sho_mask_np = np.zeros(self.n, dtype=bool)
        hold_j_list = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        for sh_item in cfg.get("spin_hold_ranges_s", []):
            if isinstance(sh_item, dict):
                r0, r1 = float(sh_item["range_s"][0]), float(sh_item["range_s"][1])
                loc_sc = float(sh_item.get("local_omega_scale", 0.58))
                tilt_sc = float(sh_item.get("world_tilt_scale", 0.65))
                sq_tor = bool(sh_item.get("square_torso", False))
                zero_ax = bool(sh_item.get("zero_axial_twist", sq_tor))
                unord_hp = bool(sh_item.get("unordered_hips", False))
                unord_sh = bool(sh_item.get("unordered_shoulders", False))
                do_seed = bool(sh_item.get("de_wring_seed", True))
            else:
                r0, r1 = float(sh_item[0]), float(sh_item[1])
                loc_sc, tilt_sc, sq_tor, zero_ax, unord_hp, unord_sh, do_seed = 0.58, 0.65, False, False, False, False, True

            sel_sh = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np
            sel_sh_d1 = sel_sh[:-1] & sel_sh[1:]
            if not sel_sh_d1.any():
                continue
            if unord_hp:
                unord_hip_mask_np |= sel_sh
            if unord_sh:
                unord_sho_mask_np |= sel_sh

            ctrl_sh = np.flatnonzero(self.unfreeze_s_np & (self.greville >= r0 + 0.03) & (self.greville <= r1 - 0.03))
            if do_seed and len(ctrl_sh) >= 6:
                with torch.no_grad():
                    qb_np = self.q_body_base.cpu().numpy().copy()
                    n_c = len(ctrl_sh)
                    # Smooth cosine taper at both ends of ctrl_sh so C2 window/transition boundaries stay seamless
                    tap_w = np.ones(n_c, dtype=np.float64)
                    k_tap = min(6, n_c // 3)
                    if k_tap >= 1:
                        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, k_tap + 1) / (k_tap + 1)))
                        tap_w[:k_tap] = ramp
                        tap_w[-k_tap:] = ramp[::-1]
                    tap_w *= 0.88

                    for j_h in hold_j_list:
                        q_seq_orig = align_quaternion_signs(qb_np[ctrl_sh, j_h].copy())
                        q_seq = q_seq_orig.copy()
                        # First clamp dislocated shoulders (>145 deg) / elbows (>128 deg) before temporal smoothing
                        if j_h in (16, 17, 18, 19):
                            rvs_c = Rotation.from_quat(q_seq).as_rotvec()
                            nrms = np.linalg.norm(rvs_c, axis=-1, keepdims=True)
                            max_r = float(np.deg2rad(145.0 if j_h in (16, 17) else 128.0))
                            over = nrms[:, 0] > max_r
                            if over.any():
                                rvs_c[over] *= (max_r / nrms[over])
                                q_seq = align_quaternion_signs(Rotation.from_rotvec(rvs_c).as_quat())
                        if (sq_tor or zero_ax) and j_h in (3, 6, 9):
                            rvs_s = Rotation.from_quat(q_seq).as_rotvec()
                            rvs_s[:, 1] = np.clip(rvs_s[:, 1], -np.deg2rad(2.0), np.deg2rad(2.0))
                            if sq_tor:
                                rvs_s[:, 2] = np.clip(rvs_s[:, 2], -np.deg2rad(3.5), np.deg2rad(3.5))
                            q_seq = align_quaternion_signs(Rotation.from_rotvec(rvs_s).as_quat())

                        q_mean = q_seq.mean(axis=0)
                        q_mean /= max(float(np.linalg.norm(q_mean)), 1e-8)
                        r_mean = Rotation.from_quat(q_mean)
                        rv_orig_rel = (r_mean.inv() * Rotation.from_quat(q_seq_orig)).as_rotvec()
                        rv_clean_rel = (r_mean.inv() * Rotation.from_quat(q_seq)).as_rotvec()
                        rv_sm = gaussian_filter1d(rv_clean_rel, sigma=5.5, axis=0, mode="nearest")
                        rv_blend = (1.0 - tap_w[:, None]) * rv_orig_rel + tap_w[:, None] * rv_sm
                        qb_np[ctrl_sh, j_h] = (r_mean * Rotation.from_rotvec(rv_blend)).as_quat()

                    qb_np = align_quaternion_signs(qb_np)
                    self.q_body_base = _t(qb_np, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)

            self.spin_hold_cfgs.append(dict(
                idx_exp=_idx(np.flatnonzero(sel_sh), device=self.device),
                idx_d1=_idx(np.flatnonzero(sel_sh_d1), device=self.device),
                hold_j_cols=_idx(hold_j_list, device=self.device),
                loc_sc=loc_sc,
                tilt_sc=tilt_sc,
                square_torso=sq_tor,
                zero_axial_twist=zero_ax,
            ))

        self.unord_hip_fi_t = None
        if unord_hip_mask_np.any():
            bw_uh = self.body_w_t.cpu().numpy()
            valid_uh = unord_hip_mask_np & (bw_uh[:, 7] > 0.05) & (bw_uh[:, 8] > 0.05)
            if valid_uh.any():
                fi_uh = np.flatnonzero(valid_uh)
                w_pair_uh = 0.5 * (bw_uh[fi_uh, 7] + bw_uh[fi_uh, 8])
                self.unord_hip_fi_t = _idx(fi_uh, device=self.device)
                self.unord_hip_uv0_t = _t(self.body_uv_np[fi_uh, 7].astype(np.float32), device=self.device)
                self.unord_hip_uv1_t = _t(self.body_uv_np[fi_uh, 8].astype(np.float32), device=self.device)
                self.unord_hip_w_t = _t(w_pair_uh.astype(np.float32), device=self.device)
                bw_uh[fi_uh, 7] = 0.0
                bw_uh[fi_uh, 8] = 0.0
                self.body_w_t = _t(bw_uh, device=self.device)

        up_spin_np = np.zeros(self.n, dtype=bool)
        up_sup_foot = 1
        up_split_180 = True
        self.upright_rocker_cfgs = []
        for item_u in cfg.get("upright_spin_ranges_s", []):
            center_rk = False
            if isinstance(item_u, dict):
                r0, r1 = float(item_u["range_s"][0]), float(item_u["range_s"][1])
                up_sup_foot = 0 if str(item_u.get("support_foot", "right")).lower().startswith("l") else 1
                up_split_180 = bool(item_u.get("split_180", True))
                center_rk = bool(item_u.get("center_spin_rocker", False))
            else:
                r0, r1 = float(item_u[0]), float(item_u[1])
            sel_u = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np
            up_spin_np |= sel_u
            if center_rk:
                sel_d2_rk = np.flatnonzero(sel_u[1:-1]) + 1
                if len(sel_d2_rk) > 0:
                    hw_np = self.horiz_acc_w_t.cpu().numpy().copy()
                    hw_np[sel_d2_rk - 1] *= 0.28
                    self.horiz_acc_w_t = _t(hw_np, device=self.device)
                    self.upright_rocker_cfgs.append(dict(
                        f_sup=up_sup_foot,
                        idx_d2=_idx(sel_d2_rk, device=self.device),
                        vel_tol=float(item_u.get("pivot_vel_tol_m_s", 0.24)),
                        acc_tol=float(item_u.get("pivot_acc_tol_m_s2", 2.6)),
                    ))
            ctrl_u = self.unfreeze_s_np & (self.greville >= r0 + 0.02) & (self.greville <= r1 - 0.02)
            if ctrl_u.any():
                with torch.no_grad():
                    qb_np = self.q_body_base.cpu().numpy().copy()
                    for k_c in np.flatnonzero(ctrl_u):
                        for j_sp in (3, 6, 9):
                            rv_j = Rotation.from_quat(qb_np[k_c, j_sp]).as_rotvec()
                            if rv_j[0] > np.deg2rad(1.5):
                                rv_j[0] = float(np.deg2rad(1.5))
                                qb_np[k_c, j_sp] = Rotation.from_rotvec(rv_j).as_quat()
                        rv_cL = Rotation.from_quat(qb_np[k_c, 13]).as_rotvec()
                        if rv_cL[2] < np.deg2rad(28.0):
                            rv_cL[2] = float(np.deg2rad(28.0))
                            qb_np[k_c, 13] = Rotation.from_rotvec(rv_cL).as_quat()
                        rv_cR = Rotation.from_quat(qb_np[k_c, 14]).as_rotvec()
                        if rv_cR[2] > np.deg2rad(-28.0):
                            rv_cR[2] = float(np.deg2rad(-28.0))
                            qb_np[k_c, 14] = Rotation.from_rotvec(rv_cR).as_quat()
                    qb_np = align_quaternion_signs(qb_np)
                    self.q_body_base = _t(qb_np, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)
        if up_spin_np.any():
            bw_up = self.body_w_t.cpu().numpy()
            free_ak_slot = 11 + (1 - up_sup_foot)
            bw_up[np.ix_(up_spin_np, [1, 2, 3, 4, 7, 8, free_ak_slot])] *= 1.80
            self.body_w_t = _t(bw_up, device=self.device)
            up_cols = [0, 1, 2, 3, 4, 5, 8, 11, 12, 13, 14, 15, 16, 17, 18]
            wp_up = self.prior_inv_var_t.cpu().numpy()
            wp_up[np.ix_(up_spin_np, up_cols)] *= 0.04
            self.prior_inv_var_t = _t(wp_up, device=self.device)
            wv_up = self.prior_vel_w21_t.cpu().numpy()
            wv_up[np.ix_(up_spin_np[:-1] | up_spin_np[1:], up_cols)] *= 0.06
            self.prior_vel_w21_t = _t(wv_up, device=self.device)
        self.idx_upright_spin_t = _idx(np.flatnonzero(up_spin_np), device=self.device) if up_spin_np.any() else None
        self.upright_sup_knee_j = 4 + up_sup_foot
        self.upright_free_knee_j = 4 + (1 - up_sup_foot)
        self.upright_sup_hip_j = 1 + up_sup_foot
        self.upright_free_hip_j = 1 + (1 - up_sup_foot)
        self.upright_split_180 = up_split_180

        lb_head_np = np.zeros(self.n, dtype=bool)
        lb_sup_foot = 0
        lb_min_tilt_deg = 48.0
        for item_l in cfg.get("layback_head_ranges_s", cfg.get("layback_arch_ranges_s", [])):
            if isinstance(item_l, dict):
                r0, r1 = float(item_l["range_s"][0]), float(item_l["range_s"][1])
                lb_sup_foot = 0 if str(item_l.get("support_foot", "left")).lower().startswith("l") else 1
                lb_min_tilt_deg = float(item_l.get("min_thorax_tilt_deg", 48.0))
                do_lb_seed = bool(item_l.get("seed_pure_back_arch", True))
                relax_lb_pri = bool(item_l.get("relax_spine_prior", do_lb_seed))
            else:
                r0, r1 = float(item_l[0]), float(item_l[1])
                do_lb_seed, relax_lb_pri = True, True
            sel_l = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np
            lb_head_np |= sel_l
            ctrl_l_arr = np.flatnonzero(self.unfreeze_s_np & (self.greville >= r0 + 0.04) & (self.greville <= r1 - 0.04))
            if do_lb_seed and len(ctrl_l_arr) >= 6:
                with torch.no_grad():
                    qb_np = self.q_body_base.cpu().numpy().copy()
                    n_cl = len(ctrl_l_arr)
                    tap_l = np.ones(n_cl, dtype=np.float64)
                    k_tl = min(6, n_cl // 3)
                    if k_tl >= 1:
                        ramp_l = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, k_tl + 1) / (k_tl + 1)))
                        tap_l[:k_tl] = ramp_l
                        tap_l[-k_tl:] = ramp_l[::-1]
                    for idx_local, k_c in enumerate(ctrl_l_arr):
                        w_b = float(tap_l[idx_local])
                        # Ensure reclined layback spine controls (eliminating false upright pop-ups on face-occluded spans)
                        for j_sp, tgt_x in ((3, -18.0), (6, -21.0), (9, -21.0)):
                            rv_j = Rotation.from_quat(qb_np[k_c, j_sp]).as_rotvec()
                            rv_new = rv_j.copy()
                            if rv_new[0] > np.deg2rad(tgt_x):
                                rv_new[0] = float(np.deg2rad(tgt_x))
                            rv_new[1] = float(np.clip(rv_new[1], -np.deg2rad(2.0), np.deg2rad(2.0)))
                            qb_np[k_c, j_sp] = Rotation.from_rotvec((1.0 - w_b) * rv_j + w_b * rv_new).as_quat()
                        for j_nh, max_d in ((12, -10.0), (15, -6.0)):
                            rv_j = Rotation.from_quat(qb_np[k_c, j_nh]).as_rotvec()
                            if rv_j[0] > np.deg2rad(max_d):
                                rv_new = rv_j.copy()
                                rv_new[0] = float(np.deg2rad(max_d))
                                qb_np[k_c, j_nh] = Rotation.from_rotvec((1.0 - w_b) * rv_j + w_b * rv_new).as_quat()
                    qb_np = align_quaternion_signs(qb_np)
                    self.q_body_base = _t(qb_np, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_np), device=self.device)
            if sel_l.any() and relax_lb_pri:
                lb_cols = [2, 5, 8, 11, 14]
                wp_lb = self.prior_inv_var_t.cpu().numpy()
                wp_lb[np.ix_(sel_l, lb_cols)] *= 0.03
                self.prior_inv_var_t = _t(wp_lb, device=self.device)
        if lb_head_np.any():
            bw_lb = self.body_w_t.cpu().numpy()
            bw_lb[lb_head_np, 0] *= 2.8
            bw_lb[lb_head_np, 1:3] *= 1.45
            self.body_w_t = _t(bw_lb, device=self.device)
            # Relax non-spin straight-glide horizontal COM acceleration (9 m/s^2 cap) & 3-frame jerk penalties
            # during high-omega reclined layback spins where physical centripetal omega^2 * r_com reaches 18-28 m/s^2!
            sel_lb_d2 = np.flatnonzero(lb_head_np[1:-1])
            if len(sel_lb_d2) > 0:
                hw_lb = self.horiz_acc_w_t.cpu().numpy().copy()
                hw_lb[sel_lb_d2] *= 0.12
                self.horiz_acc_w_t = _t(hw_lb, device=self.device)
            sel_lb_s3 = np.flatnonzero(lb_head_np[:-6] | lb_head_np[3:-3] | lb_head_np[6:])
            if len(sel_lb_s3) > 0:
                jh_lb = self.stride3_horiz_jerk_w_t.cpu().numpy().copy()
                jh_lb[sel_lb_s3] *= 0.08
                self.stride3_horiz_jerk_w_t = _t(jh_lb, device=self.device)
        self.idx_layback_head_t = _idx(np.flatnonzero(lb_head_np), device=self.device) if lb_head_np.any() else None
        self.layback_cos_max = float(np.cos(np.deg2rad(lb_min_tilt_deg)))
        self.layback_free_hip_j = 1 + (1 - lb_sup_foot)
        self.layback_free_knee_j = 4 + (1 - lb_sup_foot)
        self.layback_free_ank_j = 7 + (1 - lb_sup_foot)

        self.unord_sho_fi_t = None
        if unord_sho_mask_np.any():
            bw_us = self.body_w_t.cpu().numpy()
            valid_us = unord_sho_mask_np & (bw_us[:, 1] > 0.05) & (bw_us[:, 2] > 0.05)
            if valid_us.any():
                fi_us = np.flatnonzero(valid_us)
                w_pair_us = 0.5 * (bw_us[fi_us, 1] + bw_us[fi_us, 2])
                self.unord_sho_fi_t = _idx(fi_us, device=self.device)
                self.unord_sho_uv0_t = _t(self.body_uv_np[fi_us, 1].astype(np.float32), device=self.device)
                self.unord_sho_uv1_t = _t(self.body_uv_np[fi_us, 2].astype(np.float32), device=self.device)
                self.unord_sho_w_t = _t(w_pair_us.astype(np.float32), device=self.device)
                bw_us[fi_us, 1] = 0.0
                bw_us[fi_us, 2] = 0.0
                self.body_w_t = _t(bw_us, device=self.device)

        # Co-rotating spin-frame multi-stride position & orientation tomography (`corotating_spin_holds`)
        self.corotating_spin_cfgs = []
        if cfg.get("corotating_spin_holds"):
            with torch.no_grad():
                st_cs = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
                J_cs = st_cs["J"].cpu().numpy().astype(np.float64)
                blade_cs = st_cs["blade_pts"].cpu().numpy().astype(np.float64)
            d_rl_cs = J_cs[:, 2, :2] - J_cs[:, 1, :2]
            psi_all_cs = gaussian_filter1d(np.unwrap(np.arctan2(d_rl_cs[:, 1], d_rl_cs[:, 0])), sigma=3.5, mode="nearest")
            pos_nodes_default = [4, 5, 7, 8, 9, 12, 15, 16, 17, 18, 19, 20, 21]
            rot_nodes_default = [0, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 18, 19, 20, 21]
            for cs_item in cfg.get("corotating_spin_holds", []):
                r0, r1 = float(cs_item["range_s"][0]), float(cs_item["range_s"][1])
                sel_cs = np.flatnonzero((self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np)
                if len(sel_cs) < 10:
                    continue
                f_sup_cs = 0 if str(cs_item.get("support_foot", "left")).lower().startswith("l") else 1
                f_free_cs = 1 - f_sup_cs
                use_custom_psi = (
                    "phase_keyframes_deg" in cs_item
                    or "phase_offset_deg" in cs_item
                    or bool(cs_item.get("phase_from_support_skate", False))
                )
                psi_item_cs = (
                    _eval_spin_phase_rad(cs_item, J_cs, 3.5, blade_pts_arr=blade_cs, f_sup_idx=f_sup_cs)
                    if use_custom_psi
                    else psi_all_cs
                )
                psi_sub = psi_item_cs[sel_cs]
                R_rel_sub = Rotation.from_rotvec(np.column_stack([np.zeros(len(sel_cs)), np.zeros(len(sel_cs)), -psi_sub])).as_matrix()
                self.corotating_spin_cfgs.append(dict(
                    idx_exp=_idx(sel_cs, device=self.device),
                    R_rel_t=_t(R_rel_sub.astype(np.float32), device=self.device),
                    pos_nodes=_idx(cs_item.get("pos_nodes", pos_nodes_default), device=self.device),
                    rot_nodes=_idx(cs_item.get("rot_nodes", rot_nodes_default), device=self.device),
                    f_free=f_free_cs,
                    pos_weight=float(cs_item.get("pos_weight", 1.0)),
                    rot_weight=float(cs_item.get("rot_weight", 1.0)),
                ))

        if self.spin_hold_cfgs or up_spin_np.any() or lb_head_np.any() or self.corotating_spin_cfgs:
            self._reset_parameters()

        # 3) Contact, 2D-informed projective-safe rocker/elevation release, heel-lift / toe-lift, knee-down, and palm-support overrides
        cp_np = self.contact_prob.cpu().numpy().copy()
        hl_np = self.heel_lift_gate.cpu().numpy().copy()
        tl_np = self.toe_lift_gate.cpu().numpy().copy()
        kd_np = self.knee_down_np.copy()
        ps_np = self.palm_support_np.copy()
        side_boot_np = np.zeros((self.n, 2), dtype=np.float32)
        standing_np = self.standing_lock.copy()
        ground_keep_2d_np = np.ones((self.n, 2), dtype=np.float32)

        cam_c_rk = self.camera_t[:, 13:16].cpu().numpy() * float(self.scale)
        p_ref_rk = self.base_pkt["pelvis_world_m"]
        v_ice_rk = np.column_stack([p_ref_rk[:, 0] - cam_c_rk[:, 0], p_ref_rk[:, 1] - cam_c_rk[:, 1], -cam_c_rk[:, 2]])
        sin_el_rk = np.abs(v_ice_rk[:, 2]) / np.maximum(np.linalg.norm(v_ice_rk, axis=-1), 1.0)
        cos_el_rk = np.sqrt(np.maximum(1.0 - sin_el_rk ** 2, 0.0))
        ppm_rk = np.maximum(self.px_per_m, 160.0)
        fw_rk_np = self.anat_foot_w_base_t.cpu().numpy()
        f_ok_lr = []
        toe_uv_lr, heel_uv_lr = [], []
        for f_rk in (0, 1):
            f_ok = (
                self.halo_exp_np
                & (~self.spin_zone)
                & (~self.boots_offscreen)
                & (~self.flight_lock)
                & (~self.standing_lock)
                & (fw_rk_np[:, f_rk, 0] > 0.36)
                & (fw_rk_np[:, f_rk, 2] > 0.36)
            )
            w_sm_rk = np.where(fw_rk_np[:, f_rk, 1] > 0.30, 0.35, 0.0)[:, None]
            t_uv_rk = (1.0 - w_sm_rk) * self.anat_foot_uv_np[:, f_rk, 0] + w_sm_rk * self.anat_foot_uv_np[:, f_rk, 1]
            h_uv_rk = self.anat_foot_uv_np[:, f_rk, 2]
            du_rk = np.abs(t_uv_rk[:, 0] - h_uv_rk[:, 0])
            dv_rk = t_uv_rk[:, 1] - h_uv_rk[:, 1]
            L_th_m = float(np.linalg.norm(self.anat_foot_local[f_rk, 0] - self.anat_foot_local[f_rk, 2]))
            dz_hl_m = max(float(self.anat_foot_local[f_rk, 2, 1] - self.anat_foot_local[f_rk, 0, 1]), 0.015)
            depth_rk_px = np.sqrt(np.maximum((L_th_m * ppm_rk) ** 2 - du_rk ** 2, 0.0))
            dv_pos_bnd = sin_el_rk * depth_rk_px + (dz_hl_m + 0.010) * cos_el_rk * ppm_rk
            dv_neg_bnd = -sin_el_rk * depth_rk_px + (dz_hl_m - 0.012) * cos_el_rk * ppm_rk
            hl_2d_f = np.where(f_ok, np.clip((dv_rk - dv_pos_bnd) / (0.026 * ppm_rk), 0.0, 0.96), 0.0)
            tl_2d_f = np.where(f_ok, np.clip((dv_neg_bnd - dv_rk) / (0.026 * ppm_rk), 0.0, 0.92), 0.0)
            hl_np[:, f_rk] = np.maximum(hl_np[:, f_rk], hl_2d_f.astype(np.float32))
            tl_np[:, f_rk] = np.maximum(tl_np[:, f_rk], (tl_2d_f * (1.0 - hl_np[:, f_rk])).astype(np.float32))
            f_ok_lr.append(f_ok)
            toe_uv_lr.append(t_uv_rk)
            heel_uv_lr.append(h_uv_rk)
        both_rk_ok = f_ok_lr[0] & f_ok_lr[1]
        if both_rk_ok.any():
            umid_L = 0.5 * (toe_uv_lr[0][:, 0] + heel_uv_lr[0][:, 0])
            umid_R = 0.5 * (toe_uv_lr[1][:, 0] + heel_uv_lr[1][:, 0])
            vbot_L = np.maximum(toe_uv_lr[0][:, 1], heel_uv_lr[0][:, 1])
            vbot_R = np.maximum(toe_uv_lr[1][:, 1], heel_uv_lr[1][:, 1])
            close_lr = both_rk_ok & (np.abs(umid_L - umid_R) < 0.44 * ppm_rk)
            v_tol_lr = (0.34 * sin_el_rk + 0.026) * ppm_rk
            lift_L = np.where(close_lr, np.clip(((vbot_R - vbot_L) - v_tol_lr) / (0.032 * ppm_rk), 0.0, 0.94), 0.0)
            lift_R = np.where(close_lr, np.clip(((vbot_L - vbot_R) - v_tol_lr) / (0.032 * ppm_rk), 0.0, 0.94), 0.0)
            ground_keep_2d_np[:, 0] = (1.0 - lift_L).astype(np.float32)
            ground_keep_2d_np[:, 1] = (1.0 - lift_R).astype(np.float32)

        tp_np = self.toe_pick_w_t.cpu().numpy().copy()
        for ov in cfg.get("contact_overrides", []):
            r0, r1 = float(ov["range_s"][0]), float(ov["range_s"][1])
            sel_o = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            if "cp" in ov:
                cp_ov_arr = np.asarray(ov["cp"], dtype=np.float32)
                cp_np[sel_o] = cp_ov_arr
                if cp_ov_arr[1] + cp_ov_arr[3] > 0.5:
                    ground_keep_2d_np[sel_o, 0] = 1.0
                if cp_ov_arr[2] + cp_ov_arr[3] > 0.5:
                    ground_keep_2d_np[sel_o, 1] = 1.0
            if "heel_lift" in ov:
                hl_np[sel_o] = np.asarray(ov["heel_lift"], dtype=np.float32)
            if "toe_lift" in ov:
                tl_np[sel_o] = np.asarray(ov["toe_lift"], dtype=np.float32)
            if "toe_pick" in ov:
                tp_np[sel_o] = np.asarray(ov["toe_pick"], dtype=np.float32)
            if "knee_down" in ov:
                kd_np[sel_o] = np.asarray(ov["knee_down"], dtype=np.float32)
            if "side_lying_boot" in ov:
                side_boot_np[sel_o] = np.asarray(ov["side_lying_boot"], dtype=np.float32)
            if "standing_lock" in ov:
                standing_np[sel_o] = bool(ov["standing_lock"])
                if bool(ov["standing_lock"]):
                    ground_keep_2d_np[sel_o] = 1.0
        self.toe_pick_w_t = _t(tp_np, device=self.device)
        self.ground_keep_2d_t = _t(ground_keep_2d_np, device=self.device)

        flat_hand_np = np.zeros((self.n, 2), dtype=np.float32)
        if "palm_support_overrides" in cfg:
            # Clear existing palm_support inside active windows and apply exact per-hand ranges
            ps_np[self.halo_exp_np] = 0.0
            for pov in cfg["palm_support_overrides"]:
                r0, r1 = float(pov["range_s"][0]), float(pov["range_s"][1])
                h_id = 0 if pov["side"] == "left" else 1
                sel_ps = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
                ps_np[sel_ps, h_id] = 1.0
                if bool(pov.get("flat_hand", False)):
                    flat_hand_np[sel_ps, h_id] = 1.0
                    sel_wri_r = (self.times >= r0 - 0.08) & (self.times <= r1 + 0.08)
                    wri_col = 19 + h_id
                    wp_fh = self.prior_inv_var_t.cpu().numpy()
                    wp_fh[sel_wri_r, wri_col] *= 0.04
                    self.prior_inv_var_t = _t(wp_fh, device=self.device)
                    wv_fh = self.prior_vel_w21_t.cpu().numpy()
                    wv_fh[sel_wri_r[:-1] | sel_wri_r[1:], wri_col] *= 0.06
                    self.prior_vel_w21_t = _t(wv_fh, device=self.device)

        self.contact_prob = _t(cp_np, device=self.device)
        self.heel_lift_gate = _t(hl_np, device=self.device)
        self.toe_lift_gate = _t(tl_np, device=self.device)
        self.knee_down_np = kd_np
        self.knee_down_t = _t(kd_np, device=self.device)
        self.side_boot_t = _t(side_boot_np, device=self.device)
        self.standing_lock = standing_np
        self.standing_lock_t = _t(standing_np.astype(np.float32), device=self.device)
        self.standing_d2_w_t = _t(standing_np[1:-1].astype(np.float32), device=self.device)
        self.palm_support_np = ps_np
        self.palm_support_t = _t(ps_np, device=self.device) if np.any(ps_np > 0) else None
        self.flat_hand_support_t = _t(flat_hand_np, device=self.device) if np.any(flat_hand_np > 0) else None

        # Relax hip/ankle twist slightly when upturned front-extended kneel slide is active
        self.upturned_slide_np = (tl_np.max(axis=1) > 0.5) & (kd_np.max(axis=1) > 0.5)

        # 4) Pre-stabilize finger quaternions (if configured) BEFORE computing fingertip/palm 3D offsets so hand-ice grounding matches final fingers!
        tail33_init = self.base_pkt["local_quaternion"][:, 22:].copy()
        hand_mod_init = np.zeros(self.n, dtype=bool)
        if cfg.get("hand_pose_stabilize_ranges"):
            q_al_h = align_quaternion_signs(tail33_init)
            for h_cfg in cfg["hand_pose_stabilize_ranges"]:
                r0_h, r1_h = float(h_cfg["range_s"][0]), float(h_cfg["range_s"][1])
                tap_h = float(h_cfg.get("taper_s", 0.16))
                sig_fr = max(float(h_cfg.get("smooth_sigma_s", 0.36)) / DT_S, 1.0)
                amp_sc = float(h_cfg.get("curl_scale", 0.25))
                hands_h = [str(s).lower() for s in h_cfg.get("hands", ["left", "right"])]
                j_cols = []
                if any(s.startswith("l") for s in hands_h):
                    j_cols.extend(range(3, 18))
                if any(s.startswith("r") for s in hands_h):
                    j_cols.extend(range(18, 33))
                tap_safe = max(tap_h, 1e-4)
                u_lo = np.clip((self.times - (r0_h - tap_h)) / tap_safe, 0.0, 1.0)
                u_hi = np.clip(((r1_h + tap_h) - self.times) / tap_safe, 0.0, 1.0)
                w_h = 0.25 * (1.0 - np.cos(np.pi * u_lo)) * (1.0 - np.cos(np.pi * u_hi))
                sel_h = w_h > 1e-6
                if np.any(sel_h) and j_cols:
                    hand_mod_init |= sel_h
                    for jc in j_cols:
                        rv_orig = Rotation.from_quat(q_al_h[:, jc]).as_rotvec()
                        rv_sm = gaussian_filter1d(rv_orig, sigma=sig_fr, axis=0) * amp_sc
                        rv_bl = (1.0 - w_h[:, None]) * rv_orig + w_h[:, None] * rv_sm
                        tail33_init[sel_h, jc] = Rotation.from_rotvec(rv_bl[sel_h]).as_quat()
                    q_al_h = align_quaternion_signs(tail33_init)
        self.tail33_quat_stabilized = tail33_init
        self.hand_mod_mask_stabilized = hand_mod_init

        # Compute exact SMPL-X head & hand material offsets and ingest programme observations
        mat_offs = compute_smplx_head_and_hand_offsets(
            self.bundle["betas"], self.rest, self.parents, self.tail33_quat_stabilized
        )
        self.head_offsets = mat_offs["head_offsets"]
        self.palm_heel_local = mat_offs["palm_heel_local"]
        self.fingertip_local = mat_offs["fingertip_local"]
        self.finger5_tips_local = mat_offs["finger5_tips_local"]

        idx_s_obs = self.idx_exp.cpu().numpy()
        b_s_obs = self.b_exp.cpu().numpy()
        unfrozen_w_obs = (self.unfreeze_s_np[idx_s_obs] * b_s_obs).sum(axis=1)
        active_pts_set = {int(p) for p in self.pts[unfrozen_w_obs >= 0.65]}
        parsed = parse_programme_observation_files(
            self.prog_dir,
            cfg.get("observation_files", []),
            cfg.get("inline_observations", {}),
            self.pts,
            str(self.bundle["source_sha256"]),
            active_pts_set,
            self.head_offsets,
            self.palm_heel_local,
            self.fingertip_local,
            self.anat_foot_local,
            self.mount_local,
            self.blade_pts_local,
            rest=self.rest,
        )

        # Optionally augment close-up shots with calibrated RTMW133 associated face keypoints (nose, leye, reye)
        assoc_face_rows = []
        face_shots = cfg.get("enable_associated_face_shots", [])
        if face_shots and self.masks_dir is not None:
            human_by_shot_part: dict[tuple[str, str], list[tuple[int, float, float]]] = {}
            for fi_h, p_nm, u_h, v_h in parsed["human_face_rows"]:
                human_by_shot_part.setdefault((str(self.shots[fi_h]), p_nm), []).append((fi_h, u_h, v_h))

            for s_name in face_shots:
                rz_path = self.masks_dir / f"shots/{s_name}/rtmw133_associated.npz"
                if not rz_path.is_file():
                    continue
                sel_s = np.flatnonzero(self.shots == s_name)
                with np.load(rz_path, allow_pickle=False) as rz:
                    kps_s = rz["kps"].astype(np.float64)
                if len(kps_s) != len(sel_s):
                    continue
                loc_map = {int(g_i): l_i for l_i, g_i in enumerate(sel_s)}
                for rtm_idx, p_nm in [(0, "nose"), (1, "left_eye"), (2, "right_eye")]:
                    shift = np.zeros(2, dtype=np.float64)
                    h_list = human_by_shot_part.get((s_name, p_nm), [])
                    diffs = []
                    for fi_h, u_h, v_h in h_list:
                        if fi_h in loc_map:
                            li = loc_map[fi_h]
                            if kps_s[li, rtm_idx, 2] > 3.0 and kps_s[li, rtm_idx, 1] < 1042.0:
                                diffs.append([u_h - kps_s[li, rtm_idx, 0], v_h - kps_s[li, rtm_idx, 1]])
                    if diffs:
                        shift = np.median(np.asarray(diffs), axis=0)
                    off_h = self.head_offsets[p_nm]
                    for li, gi in enumerate(sel_s):
                        if not self.active_exp_np[gi]:
                            continue
                        u_r, v_r, sc_r = kps_s[li, rtm_idx]
                        if sc_r > 3.4 and 15.0 < u_r < 1905.0 and 15.0 < v_r < 1042.0:
                            assoc_face_rows.append([
                                float(gi), 15.0, float(off_h[0]), float(off_h[1]), float(off_h[2]),
                                float(u_r + shift[0]), float(v_r + shift[1]), 9.0,
                            ])

        all_body_pts = (
            np.vstack([parsed["body_pts"], np.asarray(assoc_face_rows, dtype=np.float32)])
            if assoc_face_rows and len(parsed["body_pts"])
            else (np.asarray(assoc_face_rows, dtype=np.float32) if assoc_face_rows else parsed["body_pts"])
        )

        print(
            f"  Loaded local source reads: body/face={len(all_body_pts)} (human={len(parsed['body_pts'])}, "
            f"rtm_face={len(assoc_face_rows)}), skate_pts={len(parsed['skate_pts'])}, "
            f"runner_segs={len(parsed['runner_segs'])} (+{len(parsed['unordered_runner_segs'])} unord), "
            f"runner_bands={len(parsed['runner_bands'])}, runner_xspans={len(parsed['runner_xspans'])}, "
            f"toe_signs={len(parsed['runner_toe_signs'])}, limb_segs={len(parsed['limb_segs'])} (+{len(parsed['unordered_forearm_segs'])} unord_fa), "
            f"dual_lrb={len(parsed['dual_skate_lrb'])}, "
            f"low_tips={len(parsed['low_tips'])}, unord_collars={len(parsed['unordered_collars']) + len(parsed['unordered_collar_pairs'])}, "
            f"knee_boxes={len(parsed['knee_boxes'])} (+{len(parsed['unordered_knees']) + len(parsed['unordered_knee_pairs'])} unord_kn), "
            f"unord_boots={len(parsed['unordered_boots']) + len(parsed['unordered_boot_pairs'])}, "
            f"hand_ice={len(parsed['hand_ice'])} (+{len(parsed['hand_lower_y'])} lower_y), "
            f"leg_chain={len(parsed['leg_chain_pts'])}, "
            f"unord_wrists={len(parsed['unordered_wrists']) + len(parsed['unordered_pairs'])}"
        )

        def _cut_sig(arr_fi: np.ndarray, arr_sig: np.ndarray) -> torch.Tensor:
            sc = np.sqrt(np.maximum(self.w_cut_2d_np[arr_fi.astype(np.int64)], 0.05))[:, None]
            return _t(arr_sig / sc, device=self.device)

        self.loc_b_fi = _idx(all_body_pts[:, 0].astype(np.int64), device=self.device) if len(all_body_pts) else None
        self.loc_b_jid = _idx(all_body_pts[:, 1].astype(np.int64), device=self.device) if len(all_body_pts) else None
        self.loc_b_off = _t(all_body_pts[:, 2:5], device=self.device) if len(all_body_pts) else None
        self.loc_b_uv = _t(all_body_pts[:, 5:7], device=self.device) if len(all_body_pts) else None
        self.loc_b_sig = _cut_sig(all_body_pts[:, 0], all_body_pts[:, 7:8]) if len(all_body_pts) else None

        cv_p = parsed["crown_v"]
        self.loc_cv_fi = _idx(cv_p[:, 0].astype(np.int64), device=self.device) if len(cv_p) else None
        self.loc_cv_rad = _t(cv_p[:, 1:2], device=self.device) if len(cv_p) else None
        self.loc_cv_v = _t(cv_p[:, 2:3], device=self.device) if len(cv_p) else None
        self.loc_cv_sig = _cut_sig(cv_p[:, 0], cv_p[:, 3:4]) if len(cv_p) else None

        sk_p = parsed["skate_pts"]
        self.loc_sk_fi = _idx(sk_p[:, 0].astype(np.int64), device=self.device) if len(sk_p) else None
        self.loc_sk_f = _idx(sk_p[:, 1].astype(np.int64), device=self.device) if len(sk_p) else None
        self.loc_sk_off = _t(sk_p[:, 2:5], device=self.device) if len(sk_p) else None
        self.loc_sk_uv = _t(sk_p[:, 5:7], device=self.device) if len(sk_p) else None
        self.loc_sk_sig = _cut_sig(sk_p[:, 0], sk_p[:, 7:8]) if len(sk_p) else None

        rs_p = parsed["runner_segs"]
        self.loc_rs_fi = _idx(rs_p[:, 0].astype(np.int64), device=self.device) if len(rs_p) else None
        self.loc_rs_f = _idx(rs_p[:, 1].astype(np.int64), device=self.device) if len(rs_p) else None
        self.loc_rs_p0 = _t(rs_p[:, 2:4], device=self.device) if len(rs_p) else None
        self.loc_rs_p1 = _t(rs_p[:, 4:6], device=self.device) if len(rs_p) else None
        self.loc_rs_sig = _cut_sig(rs_p[:, 0], rs_p[:, 6:7]) if len(rs_p) else None

        rb_p = parsed["runner_bands"]
        self.loc_rb_fi = _idx(rb_p[:, 0].astype(np.int64), device=self.device) if len(rb_p) else None
        self.loc_rb_f = _idx(rb_p[:, 1].astype(np.int64), device=self.device) if len(rb_p) else None
        self.loc_rb_band = _t(rb_p[:, 2:5], device=self.device) if len(rb_p) else None
        self.loc_rb_sig = _cut_sig(rb_p[:, 0], rb_p[:, 5:6]) if len(rb_p) else None

        ryb_p = parsed["runner_ybands"]
        self.loc_ryb_fi = _idx(ryb_p[:, 0].astype(np.int64), device=self.device) if len(ryb_p) else None
        self.loc_ryb_f = _idx(ryb_p[:, 1].astype(np.int64), device=self.device) if len(ryb_p) else None
        self.loc_ryb_band = _t(ryb_p[:, 2:4], device=self.device) if len(ryb_p) else None
        self.loc_ryb_sig = _cut_sig(ryb_p[:, 0], ryb_p[:, 4:5]) if len(ryb_p) else None

        hi_p = parsed["hand_ice"]
        self.loc_hi_fi = _idx(hi_p[:, 0].astype(np.int64), device=self.device) if len(hi_p) else None
        self.loc_hi_h = _idx(hi_p[:, 1].astype(np.int64), device=self.device) if len(hi_p) else None
        self.loc_hi_off = _t(hi_p[:, 2:5], device=self.device) if len(hi_p) else None
        self.loc_hi_uv = _t(hi_p[:, 5:7], device=self.device) if len(hi_p) else None
        self.loc_hi_sig = _t(hi_p[:, 7:8], device=self.device) if len(hi_p) else None

        uw_p = parsed["unordered_wrists"]
        self.loc_uw_fi = _idx(uw_p[:, 0].astype(np.int64), device=self.device) if len(uw_p) else None
        self.loc_uw_uv = _t(uw_p[:, 1:3], device=self.device) if len(uw_p) else None
        self.loc_uw_sig = _t(uw_p[:, 3:4], device=self.device) if len(uw_p) else None

        up_p = parsed["unordered_pairs"]
        self.loc_up_fi = _idx(up_p[:, 0].astype(np.int64), device=self.device) if len(up_p) else None
        self.loc_up_uv0 = _t(up_p[:, 1:3], device=self.device) if len(up_p) else None
        self.loc_up_uv1 = _t(up_p[:, 3:5], device=self.device) if len(up_p) else None
        self.loc_up_sig = _t(up_p[:, 5:6], device=self.device) if len(up_p) else None

        ub_p = parsed["unordered_boots"]
        self.loc_ub_fi = _idx(ub_p[:, 0].astype(np.int64), device=self.device) if len(ub_p) else None
        self.loc_ub_uv = _t(ub_p[:, 1:3], device=self.device) if len(ub_p) else None
        self.loc_ub_sig = _cut_sig(ub_p[:, 0], ub_p[:, 3:4]) if len(ub_p) else None
        self.vamp_local_t = _t((0.65 * self.anat_foot_local[:, 0] + 0.35 * self.anat_foot_local[:, 2]).astype(np.float32), device=self.device)
        self.boot_centre_local_t = _t(self.bundle["boot_shell_local_m"].mean(axis=1).astype(np.float32), device=self.device)
        self.collar_local_t = _t(self.mount_local[:, 0].astype(np.float32), device=self.device)

        btail_ext = np.zeros((2, 1, 3), dtype=np.float32)
        for f_e in (0, 1):
            u_ce = self.blade_pts_local[f_e, 2] - self.blade_pts_local[f_e, 0]
            u_ce = u_ce / max(float(np.linalg.norm(u_ce)), 1e-6)
            btail_ext[f_e, 0] = (self.blade_pts_local[f_e, 0] - 0.018 * u_ce).astype(np.float32)
        self.btail_full_local_t = _t(btail_ext[:, 0], device=self.device)
        self.bpick_local_t = _t(self.blade_pts_local[:, 3].astype(np.float32), device=self.device)
        ext_pts_np = np.concatenate([
            self.bundle["boot_shell_local_m"].astype(np.float32),
            self.mount_local.astype(np.float32),
            self.blade_pts_local.astype(np.float32),
            btail_ext,
        ], axis=1)
        self.skate_ext_local_t = _t(ext_pts_np, device=self.device)

        ubp_p = parsed["unordered_boot_pairs"]
        self.loc_ubp_fi = _idx(ubp_p[:, 0].astype(np.int64), device=self.device) if len(ubp_p) else None
        self.loc_ubp_uv0 = _t(ubp_p[:, 1:3], device=self.device) if len(ubp_p) else None
        self.loc_ubp_uv1 = _t(ubp_p[:, 3:5], device=self.device) if len(ubp_p) else None
        self.loc_ubp_sig = _cut_sig(ubp_p[:, 0], ubp_p[:, 5:6]) if len(ubp_p) else None

        uc_p = parsed["unordered_collars"]
        self.loc_uc_fi = _idx(uc_p[:, 0].astype(np.int64), device=self.device) if len(uc_p) else None
        self.loc_uc_uv = _t(uc_p[:, 1:3], device=self.device) if len(uc_p) else None
        self.loc_uc_sig = _cut_sig(uc_p[:, 0], uc_p[:, 3:4]) if len(uc_p) else None

        ucp_p = parsed["unordered_collar_pairs"]
        self.loc_ucp_fi = _idx(ucp_p[:, 0].astype(np.int64), device=self.device) if len(ucp_p) else None
        self.loc_ucp_uv0 = _t(ucp_p[:, 1:3], device=self.device) if len(ucp_p) else None
        self.loc_ucp_uv1 = _t(ucp_p[:, 3:5], device=self.device) if len(ucp_p) else None
        self.loc_ucp_sig = _cut_sig(ucp_p[:, 0], ucp_p[:, 5:6]) if len(ucp_p) else None

        uk_p = parsed["unordered_knees"]
        self.loc_uk_fi = _idx(uk_p[:, 0].astype(np.int64), device=self.device) if len(uk_p) else None
        self.loc_uk_uv = _t(uk_p[:, 1:3], device=self.device) if len(uk_p) else None
        self.loc_uk_sig = _cut_sig(uk_p[:, 0], uk_p[:, 3:4]) if len(uk_p) else None

        ukp_p = parsed["unordered_knee_pairs"]
        self.loc_ukp_fi = _idx(ukp_p[:, 0].astype(np.int64), device=self.device) if len(ukp_p) else None
        self.loc_ukp_uv0 = _t(ukp_p[:, 1:3], device=self.device) if len(ukp_p) else None
        self.loc_ukp_uv1 = _t(ukp_p[:, 3:5], device=self.device) if len(ukp_p) else None
        self.loc_ukp_sig = _cut_sig(ukp_p[:, 0], ukp_p[:, 5:6]) if len(ukp_p) else None

        urs_p = parsed["unordered_runner_segs"]
        self.loc_urs_fi = _idx(urs_p[:, 0].astype(np.int64), device=self.device) if len(urs_p) else None
        self.loc_urs_p0 = _t(urs_p[:, 1:3], device=self.device) if len(urs_p) else None
        self.loc_urs_p1 = _t(urs_p[:, 3:5], device=self.device) if len(urs_p) else None
        self.loc_urs_sig = _cut_sig(urs_p[:, 0], urs_p[:, 5:6]) if len(urs_p) else None

        lrb_p = parsed["dual_skate_lrb"]
        self.loc_lrb_fi = _idx(lrb_p[:, 0].astype(np.int64), device=self.device) if len(lrb_p) else None
        self.loc_lrb_box = _t(lrb_p[:, 1:4], device=self.device) if len(lrb_p) else None
        self.loc_lrb_sig = _cut_sig(lrb_p[:, 0], lrb_p[:, 4:5]) if len(lrb_p) else None

        ltp_p = parsed["low_tips"]
        self.loc_ltp_fi = _idx(ltp_p[:, 0].astype(np.int64), device=self.device) if len(ltp_p) else None
        self.loc_ltp_uv = _t(ltp_p[:, 1:3], device=self.device) if len(ltp_p) else None
        self.loc_ltp_sig = _cut_sig(ltp_p[:, 0], ltp_p[:, 3:4]) if len(ltp_p) else None

        kb_p = parsed["knee_boxes"]
        self.loc_kb_fi = _idx(kb_p[:, 0].astype(np.int64), device=self.device) if len(kb_p) else None
        self.loc_kb_box = _t(kb_p[:, 1:4], device=self.device) if len(kb_p) else None
        self.loc_kb_sig = _t(kb_p[:, 4:6], device=self.device) if len(kb_p) else None

        rx_p = parsed["runner_xspans"]
        self.loc_rx_fi = _idx(rx_p[:, 0].astype(np.int64), device=self.device) if len(rx_p) else None
        self.loc_rx_f = _idx(rx_p[:, 1].astype(np.int64), device=self.device) if len(rx_p) else None
        self.loc_rx_span = _t(rx_p[:, 2:4], device=self.device) if len(rx_p) else None
        self.loc_rx_endon = _t(rx_p[:, 4:5], device=self.device) if len(rx_p) else None
        self.loc_rx_sig = _cut_sig(rx_p[:, 0], rx_p[:, 5:6]) if len(rx_p) else None

        ts_p = parsed["runner_toe_signs"]
        self.loc_ts_fi = _idx(ts_p[:, 0].astype(np.int64), device=self.device) if len(ts_p) else None
        self.loc_ts_f = _idx(ts_p[:, 1].astype(np.int64), device=self.device) if len(ts_p) else None
        self.loc_ts_sgn = _t(ts_p[:, 2:3], device=self.device) if len(ts_p) else None
        self.loc_ts_du = _t(ts_p[:, 3:4], device=self.device) if len(ts_p) else None
        self.loc_ts_sig = _cut_sig(ts_p[:, 0], ts_p[:, 4:5]) if len(ts_p) else None

        ls_p = parsed["limb_segs"]
        self.loc_ls_fi = _idx(ls_p[:, 0].astype(np.int64), device=self.device) if len(ls_p) else None
        self.loc_ls_ja = _idx(ls_p[:, 1].astype(np.int64), device=self.device) if len(ls_p) else None
        self.loc_ls_jb = _idx(ls_p[:, 2].astype(np.int64), device=self.device) if len(ls_p) else None
        self.loc_ls_p0 = _t(ls_p[:, 3:5], device=self.device) if len(ls_p) else None
        self.loc_ls_p1 = _t(ls_p[:, 5:7], device=self.device) if len(ls_p) else None
        self.loc_ls_sig = _cut_sig(ls_p[:, 0], ls_p[:, 7:8]) if len(ls_p) else None

        ufa_p = parsed["unordered_forearm_segs"]
        self.loc_ufa_fi = _idx(ufa_p[:, 0].astype(np.int64), device=self.device) if len(ufa_p) else None
        self.loc_ufa_p0 = _t(ufa_p[:, 1:3], device=self.device) if len(ufa_p) else None
        self.loc_ufa_p1 = _t(ufa_p[:, 3:5], device=self.device) if len(ufa_p) else None
        self.loc_ufa_sig = _cut_sig(ufa_p[:, 0], ufa_p[:, 5:6]) if len(ufa_p) else None

        lc_p = parsed["leg_chain_pts"]
        self.loc_lc_fi = _idx(lc_p[:, 0].astype(np.int64), device=self.device) if len(lc_p) else None
        self.loc_lc_f = _idx(lc_p[:, 1].astype(np.int64), device=self.device) if len(lc_p) else None
        self.loc_lc_uv = _t(lc_p[:, 2:4], device=self.device) if len(lc_p) else None
        self.loc_lc_sig = _cut_sig(lc_p[:, 0], lc_p[:, 4:5]) if len(lc_p) else None

        hly_p = parsed["hand_lower_y"]
        self.loc_hly_fi = _idx(hly_p[:, 0].astype(np.int64), device=self.device) if len(hly_p) else None
        self.loc_hly_h = _idx(hly_p[:, 1].astype(np.int64), device=self.device) if len(hly_p) else None
        self.loc_hly_y = _t(hly_p[:, 2:3], device=self.device) if len(hly_p) else None
        self.loc_hly_sig = _t(hly_p[:, 3:4], device=self.device) if len(hly_p) else None

        self.palm_heel_local_t = _t(self.palm_heel_local.astype(np.float32), device=self.device)
        self.fingertip_local_t = _t(self.fingertip_local.astype(np.float32), device=self.device)
        self.fingertip_mid_local_t = 0.5 * (self.fingertip_local_t[:-1] + self.fingertip_local_t[1:])
        self.finger5_local_t = _t(self.finger5_tips_local.astype(np.float32), device=self.device)
        self.finger5_mid_local_t = 0.5 * (self.finger5_local_t[:-1] + self.finger5_local_t[1:])

        # Precompute camera optical centers & non-spin transverse-vs-ray clearance gradient weights + source-obs corridor gates
        self.cam_center_exp_t = self.camera_t[:, 13:16] * float(self.scale)
        self.cam_center_mid_t = 0.5 * (self.cam_center_exp_t[:-1] + self.cam_center_exp_t[1:])
        sp_f_np = np.clip(0.025 + 0.975 * self.spin_zone.astype(np.float32) + 0.18 * self.flight_lock.astype(np.float32), 0.025, 1.0)
        self.trans_clr_alpha_exp_t = _t(sp_f_np, device=self.device)
        self.trans_clr_alpha_mid_t = _t(np.maximum(sp_f_np[:-1], sp_f_np[1:]), device=self.device)

        # 4a) Camera optical-ray depth-order constraints (`camera_depth_order_constraints`):
        #     Maintains true foreground/background leg & skate occlusion order along horizontal viewing ray r_xy_hat
        #     during crossovers and rear-tucked glides without vertical Z-ice disturbance or 2D screen splay.
        self.camera_depth_order_cfgs = []
        mid_times_dc = 0.5 * (self.times[:-1] + self.times[1:])
        for dc_c in cfg.get("camera_depth_order_constraints", []):
            r0_d, r1_d = float(dc_c["range_s"][0]), float(dc_c["range_s"][1])
            f_fr = 0 if str(dc_c["front_foot"]).lower().startswith("l") else 1
            f_bk = 1 - f_fr
            min_sep_d = float(dc_c.get("min_ray_sep_m", 0.16))
            clear_tr_d = float(dc_c.get("clear_trans_m", 0.28))

            sel_de = (self.times >= r0_d - 1e-4) & (self.times <= r1_d + 1e-4) & self.halo_exp_np
            sel_dm = (mid_times_dc >= r0_d - 1e-4) & (mid_times_dc <= r1_d + 1e-4) & (self.halo_exp_np[:-1] | self.halo_exp_np[1:])
            if not sel_de.any():
                continue

            leg_sc_d = float(dc_c.get("leg_prior_scale", 0.18))
            if leg_sc_d < 0.999:
                leg_cols_d = [0, 1, 3, 4, 6, 7]
                wp_d = self.prior_inv_var_t.cpu().numpy()
                wp_d[np.ix_(sel_de, leg_cols_d)] *= leg_sc_d
                self.prior_inv_var_t = _t(wp_d, device=self.device)
                wv_d = self.prior_vel_w21_t.cpu().numpy()
                wv_d[np.ix_(sel_de[:-1] | sel_de[1:], leg_cols_d)] *= leg_sc_d
                self.prior_vel_w21_t = _t(wv_d, device=self.device)

            idx_de_t = _idx(np.flatnonzero(sel_de), device=self.device)
            ctrl_s_d = np.flatnonzero(self.unfreeze_s_np & (self.greville >= r0_d - 0.06) & (self.greville <= r1_d + 0.06))
            ctrl_p_d = np.flatnonzero(self.unfreeze_p_np & (self.greville_p >= r0_d - 0.06) & (self.greville_p <= r1_d + 0.06))
            if bool(dc_c.get("seed_ik", True)) and len(ctrl_s_d) > 0 and len(idx_de_t) >= 3:
                with torch.no_grad():
                    P_d0 = (self.p_body_base[self.idx_p_exp[idx_de_t]] * self.b_p_exp[idx_de_t, :, None]).sum(dim=1)
                    O_d0, _, _ = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        torch.zeros((self.m, 2, 3), device=self.device), torch.zeros((self.m, 2, 3), device=self.device),
                        self.idx_exp[idx_de_t], self.b_exp[idx_de_t], self.beta_exp[idx_de_t],
                    )
                    vc_0 = 0.5 * (O_d0[:, 0] + O_d0[:, 1]) - self.cam_center_exp_t[idx_de_t]
                    r3_0 = vc_0 / torch.linalg.vector_norm(vc_0, dim=-1, keepdim=True).clamp_min(0.25)
                    rxy_0 = vc_0[:, :2] / torch.linalg.vector_norm(vc_0[:, :2], dim=-1, keepdim=True).clamp_min(0.25)
                    nxy_0 = torch.stack([-rxy_0[:, 1], rxy_0[:, 0]], dim=-1)
                    dsk_0 = O_d0[:, f_bk] - O_d0[:, f_fr]
                    dprp_0 = torch.linalg.vector_norm(dsk_0 - (dsk_0 * r3_0).sum(-1, keepdim=True) * r3_0, dim=-1)
                    sray_0 = (dsk_0[:, :2] * rxy_0).sum(-1)
                    needs_seed = bool(((dprp_0 < clear_tr_d) & (sray_0 < min_sep_d)).any().item())

                if needs_seed:
                    p_mask_d = torch.zeros((self.mp, 1), device=self.device)
                    if len(ctrl_p_d) > 0:
                        p_mask_d[_idx(ctrl_p_d, device=self.device)] = 1.0
                    b_mask_d = torch.zeros((self.m, 22, 1), device=self.device)
                    b_mask_d[_idx(ctrl_s_d, device=self.device)[:, None], _idx([1, 2, 4, 5, 7, 8], device=self.device)[None, :]] = 1.0
                    s_mask_d = torch.zeros((self.m, 2, 1), device=self.device)
                    s_mask_d[_idx(ctrl_s_d, device=self.device)] = 1.0

                    dp_b_d = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
                    dw_b_d = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                    dp_s_d = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    dw_s_d = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    opt_d = torch.optim.Adam([
                        {"params": [dp_b_d, dp_s_d], "lr": 0.028},
                        {"params": [dw_b_d, dw_s_d], "lr": 0.045},
                    ])
                    orig_fl_d = self.flight_lock_t
                    self.flight_lock_t = orig_fl_d[idx_de_t]
                    tg_0 = torch.sigmoid((clear_tr_d - dprp_0) / 0.045)
                    for _ in range(95):
                        opt_d.zero_grad()
                        P_ds = ((self.p_body_base + dp_b_d * p_mask_d)[self.idx_p_exp[idx_de_t]] * self.b_p_exp[idx_de_t, :, None]).sum(dim=1)
                        _, qb_ds, lR_ds = eval_lie_spline(
                            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                            torch.zeros((self.m, 3), device=self.device), dw_b_d * b_mask_d,
                            self.idx_exp[idx_de_t], self.b_exp[idx_de_t], self.beta_exp[idx_de_t],
                        )
                        J_ds, R_ds = self._fk_body(P_ds, lR_ds)
                        O_ds, _, Rsk_ds = eval_lie_spline(
                            self.p_skate_base, self.q_skate_base, self.chart_skate,
                            dp_s_d * s_mask_d, dw_s_d * s_mask_d,
                            self.idx_exp[idx_de_t], self.b_exp[idx_de_t], self.beta_exp[idx_de_t],
                        )
                        s_sk = ((O_ds[:, f_bk, :2] - O_ds[:, f_fr, :2]) * rxy_0).sum(-1)
                        s_ak = ((J_ds[:, 7 + f_bk, :2] - J_ds[:, 7 + f_fr, :2]) * rxy_0).sum(-1)
                        s_kn = ((J_ds[:, 4 + f_bk, :2] - J_ds[:, 4 + f_fr, :2]) * rxy_0).sum(-1)
                        dkn_0 = J_ds[:, 4 + f_bk].detach() - J_ds[:, 4 + f_fr].detach()
                        dprp_kn0 = torch.linalg.vector_norm(dkn_0 - (dkn_0 * r3_0).sum(-1, keepdim=True) * r3_0, dim=-1)
                        tg_kn0 = torch.sigmoid((clear_tr_d - dprp_kn0) / 0.045)
                        dO_lat = ((O_ds[:, :, :2] - O_d0[:, :, :2]) * nxy_0[:, None, :]).sum(-1)
                        dO_fr_ray = ((O_ds[:, f_fr, :2] - O_d0[:, f_fr, :2]) * rxy_0).sum(-1)
                        dP_lat = ((P_ds[:, :2] - P_d0[:, :2]) * nxy_0).sum(-1)
                        rel_r_d = torch.matmul(R_ds[:, [7, 8]].transpose(-1, -2), Rsk_ds)
                        hip_d_lr = torch.linalg.vector_norm(O_ds - J_ds[:, [1, 2]], dim=-1)
                        l_dc = (
                            (tg_0 * ((min_sep_d + 0.015 - s_sk).clamp_min(0.0) * 50.0).square()).mean()
                            + (tg_0 * ((min_sep_d + 0.015 - s_ak).clamp_min(0.0) * 50.0).square()).mean()
                            + (tg_kn0 * ((0.65 * min_sep_d + 0.010 - s_kn).clamp_min(0.0) * 45.0).square()).mean()
                            + (dO_lat / 0.016).square().mean() * 4.0
                            + ((O_ds[:, :, 2] - O_d0[:, :, 2]) / 0.012).square().mean() * 6.0
                            + (dO_fr_ray / 0.035).square().mean() * 2.5
                            + (dP_lat / 0.025).square().mean() * 3.0
                            + ((P_ds[:, 2] - P_d0[:, 2]) / 0.020).square().mean() * 4.0
                            + ((J_ds[:, [7, 8]] - O_ds) * 100.0).square().sum(-1).mean() * 5.0
                            + (3.0 - rel_r_d.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 28.0
                            + ((hip_d_lr - self.max_leg_reach_t[None]).clamp_min(0.0) * 100.0).square().mean() * 50.0
                            + self._anatomical_structure_loss(qb_ds) * 12.0
                            + self._solid_leg_and_skate_pen(J_ds, O_ds, Rsk_ds) * 1.5
                            + (dw_b_d[1:] - dw_b_d[:-1]).square().mean() * 8.0
                            + (dp_s_d[1:] - dp_s_d[:-1]).square().mean() * 12.0
                            + (dw_s_d[1:] - dw_s_d[:-1]).square().mean() * 8.0
                        )
                        l_dc.backward()
                        opt_d.step()
                    self.flight_lock_t = orig_fl_d
                    with torch.no_grad():
                        self.p_body_base = self.p_body_base + (dp_b_d * p_mask_d).detach()
                        self.p_skate_base = self.p_skate_base + (dp_s_d * s_mask_d).detach()
                        qb_nd = align_quaternion_signs(qmul(self.q_body_base, qexp(dw_b_d * b_mask_d)).cpu().numpy())
                        qb_nd /= np.linalg.norm(qb_nd, axis=-1, keepdims=True)
                        self.q_body_base = _t(qb_nd, device=self.device)
                        self.chart_body = _t(edge_chart_from_quat_controls(qb_nd), device=self.device)
                        qs_nd = align_quaternion_signs(qmul(self.q_skate_base, qexp(dw_s_d * s_mask_d)).cpu().numpy())
                        qs_nd /= np.linalg.norm(qs_nd, axis=-1, keepdims=True)
                        self.q_skate_base = _t(qs_nd, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_nd), device=self.device)
                        self._reset_parameters()
                    print(f"  Applied camera depth-order warm-start (front={dc_c['front_foot']}) across [{r0_d:.2f}, {r1_d:.2f}]s.")

            self.camera_depth_order_cfgs.append(dict(
                f_fr=f_fr,
                f_bk=f_bk,
                ak_fr=7 + f_fr,
                ak_bk=7 + f_bk,
                min_sep=min_sep_d,
                clear_tr=clear_tr_d,
                idx_exp=idx_de_t,
                idx_mid=_idx(np.flatnonzero(sel_dm), device=self.device),
            ))

        has_src_sk = np.zeros((self.n, 2), dtype=bool)
        for arr_sf in (sk_p, rs_p, rb_p, ryb_p, rx_p, ts_p):
            if len(arr_sf):
                for fi_raw, f_raw in zip(arr_sf[:, 0].astype(np.int64), arr_sf[:, 1].astype(np.int64)):
                    has_src_sk[max(0, fi_raw - 1) : min(self.n, fi_raw + 2), int(f_raw)] = True
        for arr_uf in (ub_p, ubp_p, uc_p, ucp_p, urs_p, lrb_p, ltp_p):
            if len(arr_uf):
                for fi_raw in arr_uf[:, 0].astype(np.int64):
                    has_src_sk[max(0, fi_raw - 1) : min(self.n, fi_raw + 2), :] = True
        self.no_src_skate_t = _t((~has_src_sk).astype(np.float32), device=self.device)

        has_src_bd = np.zeros(self.n, dtype=bool)
        for arr_bf in (parsed["body_pts"], ls_p, lc_p, kb_p, uk_p, ukp_p, ufa_p, uw_p, up_p):
            if len(arr_bf):
                for fi_raw in arr_bf[:, 0].astype(np.int64):
                    has_src_bd[max(0, fi_raw - 1) : min(self.n, fi_raw + 2)] = True
        self.no_src_body_t = _t((~has_src_bd).astype(np.float32), device=self.device)

        # 4b) 3D Hand-to-Skate / Hand-to-Blade Grasp Closure Constraints (sit-grasp, I-spin, haircutter, Biellmann)
        grip_off_np = (0.55 * self.palm_heel_local + 0.45 * self.fingertip_local.mean(axis=0)).astype(np.float32)
        self.hand_grip_off_t = _t(grip_off_np, device=self.device)  # (2, 3)
        self.spin_grasp_cfgs = []
        mid_times_gr = 0.5 * (self.times[:-1] + self.times[1:])
        vamp_np = (0.65 * self.anat_foot_local[:, 0] + 0.35 * self.anat_foot_local[:, 2]).astype(np.float32)
        for gr_c in cfg.get("spin_grasp_constraints", []):
            r0, r1 = float(gr_c["range_s"][0]), float(gr_c["range_s"][1])
            f_g = 0 if str(gr_c["foot"]).lower().startswith("l") else 1
            h_mode = str(gr_c.get("hands", "both")).lower()
            t_mode = str(gr_c.get("target", "rear_blade")).lower()
            tol_m = float(gr_c.get("tol_m", 0.032))
            split_ends = bool(gr_c.get("split_ends", False))

            sel_ge = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4) & self.halo_exp_np
            sel_gm = (mid_times_gr >= r0 - 1e-4) & (mid_times_gr <= r1 + 1e-4) & (self.halo_exp_np[:-1] | self.halo_exp_np[1:])
            if not sel_ge.any():
                continue

            arm_sc = float(gr_c.get("arm_prior_scale", 0.12))
            if arm_sc < 0.999:
                if h_mode == "left":
                    a_cols = [12, 15, 17, 19]
                elif h_mode == "right":
                    a_cols = [13, 16, 18, 20]
                else:
                    a_cols = [12, 13, 15, 16, 17, 18, 19, 20]
                w_pose_np = self.prior_inv_var_t.cpu().numpy()
                w_pose_np[np.ix_(sel_ge, a_cols)] *= arm_sc
                self.prior_inv_var_t = _t(w_pose_np, device=self.device)

            col_l = self.mount_local[f_g, 0].astype(np.float32)
            toe_l = self.mount_local[f_g, 1].astype(np.float32)
            hel_l = self.mount_local[f_g, 2].astype(np.float32)
            vmp_l = vamp_np[f_g]
            bt_l = btail_ext[f_g, 0]
            bm_l = self.blade_pts_local[f_g, 1].astype(np.float32)
            bp_l = self.blade_pts_local[f_g, 3].astype(np.float32)

            if t_mode == "rear_blade":
                segs_np = np.stack([[bt_l, bm_l]], axis=0)
            elif t_mode == "full_blade":
                segs_np = np.stack([[bt_l, bm_l], [bm_l, bp_l]], axis=0)
            elif t_mode == "collar_heel":
                segs_np = np.stack([[col_l, hel_l], [hel_l, bt_l], [bt_l, bm_l]], axis=0)
            else:  # boot_blade
                segs_np = np.stack([[col_l, vmp_l], [vmp_l, toe_l], [bt_l, bp_l]], axis=0)

            segs_loc_t = _t(segs_np, device=self.device)
            idx_ge_t = _idx(np.flatnonzero(sel_ge), device=self.device)
            ctrl_gr = self.unfreeze_s_np & (self.greville >= r0 - 0.02) & (self.greville <= r1 + 0.02)
            if bool(gr_c.get("seed_ik", False)) and ctrl_gr.any() and len(idx_ge_t) >= 4:
                if h_mode == "left":
                    arm_jids = [13, 16, 18, 20]
                elif h_mode == "right":
                    arm_jids = [14, 17, 19, 21]
                else:
                    arm_jids = [13, 14, 16, 17, 18, 19, 20, 21]
                arm_mask = torch.zeros((self.m, 22, 1), device=self.device)
                arm_mask[_idx(np.flatnonzero(ctrl_gr), device=self.device)[:, None], _idx(arm_jids, device=self.device)[None, :]] = 1.0
                orig_fl_gr = self.flight_lock_t
                self.flight_lock_t = orig_fl_gr[idx_ge_t]
                self.spin_flexibility_t = self.spin_flex_mask_t[idx_ge_t] if self.spin_flex_mask_t is not None else None
                self.sit_spin_fold_t = self.sit_fold_mask_t[idx_ge_t] if self.sit_fold_mask_t is not None else None
                self.layback_flex_t = self.layback_flex_mask_t[idx_ge_t] if self.layback_flex_mask_t is not None else None
                dw_arm = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                opt_gr = torch.optim.Adam([dw_arm], lr=0.045)
                with torch.no_grad():
                    P_gr = (self.p_body_base[self.idx_p_exp[idx_ge_t]] * self.b_p_exp[idx_ge_t, :, None]).sum(dim=1)
                    O_gr, _, Rsk_gr = eval_lie_spline(
                        self.p_skate_base, self.q_skate_base, self.chart_skate,
                        torch.zeros((self.m, 2, 3), device=self.device), torch.zeros((self.m, 2, 3), device=self.device),
                        self.idx_exp[idx_ge_t], self.b_exp[idx_ge_t], self.beta_exp[idx_ge_t],
                    )
                    segs_gr_w = O_gr[:, f_g][:, None, None, :] + torch.einsum("nij,kej->nkei", Rsk_gr[:, f_g], segs_loc_t)
                    ab_s = segs_gr_w[:, :, 1] - segs_gr_w[:, :, 0]
                    ab_s2 = ab_s.square().sum(-1, keepdim=True).clamp_min(1e-6)
                ik_tol = min(tol_m, 0.010)
                for _ in range(135):
                    opt_gr.zero_grad()
                    _, qb_s, lR_s = eval_lie_spline(
                        torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                        torch.zeros((self.m, 3), device=self.device), dw_arm * arm_mask,
                        self.idx_exp[idx_ge_t], self.b_exp[idx_ge_t], self.beta_exp[idx_ge_t],
                    )
                    J_s, R_s = self._fk_body(P_gr, lR_s)
                    pL_s = J_s[:, 20] + mv(R_s[:, 20], self.hand_grip_off_t[0][None])
                    pR_s = J_s[:, 21] + mv(R_s[:, 21], self.hand_grip_off_t[1][None])
                    tL_s = (((pL_s[:, None, :] - segs_gr_w[:, :, 0]) * ab_s).sum(-1, keepdim=True) / ab_s2).clamp(0.0, 1.0)
                    tR_s = (((pR_s[:, None, :] - segs_gr_w[:, :, 0]) * ab_s).sum(-1, keepdim=True) / ab_s2).clamp(0.0, 1.0)
                    dL_s = torch.linalg.vector_norm(pL_s[:, None, :] - (segs_gr_w[:, :, 0] + tL_s * ab_s), dim=-1).amin(-1)
                    dR_s = torch.linalg.vector_norm(pR_s[:, None, :] - (segs_gr_w[:, :, 0] + tR_s * ab_s), dim=-1).amin(-1)
                    if h_mode == "left":
                        e_s = ((dL_s - ik_tol).clamp_min(0.0) * 100.0).square().mean()
                    elif h_mode == "right":
                        e_s = ((dR_s - ik_tol).clamp_min(0.0) * 100.0).square().mean()
                    else:
                        e_s = (((dL_s - ik_tol).clamp_min(0.0) * 100.0).square() + ((dR_s - ik_tol).clamp_min(0.0) * 100.0).square()).mean()
                    l_gr = (
                        e_s * 4.5
                        + self._anatomical_structure_loss(qb_s) * 15.0
                        + self._solid_leg_and_skate_pen(J_s, O_gr, Rsk_gr, R_state=R_s, arm_mask=self.arm_clr_full_t[idx_ge_t]) * 2.5
                        + (dw_arm[1:] - dw_arm[:-1]).square().mean() * 12.0
                    )
                    l_gr.backward()
                    opt_gr.step()
                self.flight_lock_t = orig_fl_gr
                self.spin_flexibility_t = None
                self.sit_spin_fold_t = None
                self.layback_flex_t = None
                with torch.no_grad():
                    qb_n = qmul(self.q_body_base, qexp(dw_arm * arm_mask)).cpu().numpy()
                    qb_n /= np.linalg.norm(qb_n, axis=-1, keepdims=True)
                    qb_n = align_quaternion_signs(qb_n)
                    self.q_body_base = _t(qb_n, device=self.device)
                    self.chart_body = _t(edge_chart_from_quat_controls(qb_n), device=self.device)
                    self._reset_parameters()

            self.spin_grasp_cfgs.append(dict(
                f_id=f_g,
                h_mode=h_mode,
                tol_m=tol_m,
                split_ends=split_ends and (len(segs_np) >= 2) and (h_mode == "both"),
                segs_loc_t=segs_loc_t,  # (K, 2, 3)
                idx_exp=idx_ge_t,
                idx_mid=_idx(np.flatnonzero(sel_gm), device=self.device),
            ))

        # 4c) Deep-edge low glide biomechanics & local IK warm-start (`deep_edge_glide_constraints`: Hydroblade / Cantilever)
        self.deep_edge_glide_cfgs = []
        deep_edge_w_full = np.zeros(self.n, dtype=np.float32)
        if cfg.get("deep_edge_glide_constraints"):
            bp_de_np = self.blade_pts_local_t.cpu().numpy().astype(np.float64)
            u_med_lr, u_up_lr = [], []
            for f_de in (0, 1):
                uf_d = bp_de_np[f_de, 2] - bp_de_np[f_de, 0]
                uf_d /= max(float(np.linalg.norm(uf_d)), 1e-6)
                uu_d = -bp_de_np[f_de, 1].copy()
                uu_d -= np.dot(uu_d, uf_d) * uf_d
                uu_d /= max(float(np.linalg.norm(uu_d)), 1e-6)
                um_d = (self.anat_foot_local[f_de, 0] - self.anat_foot_local[f_de, 1]).astype(np.float64)
                um_d -= np.dot(um_d, uf_d) * uf_d + np.dot(um_d, uu_d) * uu_d
                if float(np.linalg.norm(um_d)) < 1e-5:
                    um_d = np.cross(uu_d, uf_d) * (1.0 if f_de == 1 else -1.0)
                um_d /= max(float(np.linalg.norm(um_d)), 1e-6)
                u_med_lr.append(um_d)
                u_up_lr.append(uu_d)
            self.skate_med_local_t = _t(np.asarray(u_med_lr, dtype=np.float32), device=self.device)
            self.skate_up_local_t = _t(np.asarray(u_up_lr, dtype=np.float32), device=self.device)

            mid_times_de = 0.5 * (self.times[:-1] + self.times[1:])
            for de_c in cfg["deep_edge_glide_constraints"]:
                r0_de, r1_de = float(de_c["range_s"][0]), float(de_c["range_s"][1])
                tap_de = float(de_c.get("taper_s", 0.24))
                f_sup_de = 0 if str(de_c.get("support_foot", "right")).lower().startswith("l") else 1
                f_fr_de = 1 - f_sup_de
                med_sgn_de = -1.0 if str(de_c.get("edge", "inside")).lower().startswith("in") else 1.0
                lean_rad_de = float(np.deg2rad(float(de_c.get("target_lean_deg", 43.0))))
                tol_rad_de = float(np.deg2rad(float(de_c.get("lean_tol_deg", 6.5))))
                sin_tol_de = float(np.sin(tol_rad_de))
                max_pz_de = float(de_c.get("max_pelvis_z_m", 0.34))
                max_thz_de = float(de_c["max_thorax_z_m"]) if "max_thorax_z_m" in de_c else None

                sel_de_e = (self.times >= r0_de - 1e-4) & (self.times <= r1_de + 1e-4) & self.halo_exp_np
                sel_de_m = (mid_times_de >= r0_de - 1e-4) & (mid_times_de <= r1_de + 1e-4) & (self.halo_exp_np[:-1] | self.halo_exp_np[1:])
                idx_de_np = np.flatnonzero(sel_de_e)
                if len(idx_de_np) < 4:
                    continue
                idx_dm_np = np.flatnonzero(sel_de_m)

                w_de_e = _smooth_window_1d(self.times[idx_de_np], r0_de, r1_de, tap_de)
                w_de_m = _smooth_window_1d(mid_times_de[idx_dm_np], r0_de, r1_de, tap_de) if len(idx_dm_np) else np.zeros(0)
                deep_edge_w_full[idx_de_np] = np.maximum(deep_edge_w_full[idx_de_np], w_de_e.astype(np.float32))

                # Relax barefoot GVHMR lower-limb/root priors & straight-glide COM acceleration cap over deep-edge window
                sel_pri_de = (self.times >= r0_de - 0.06) & (self.times <= r1_de + 0.06)
                leg_cols_de = [0, 1, 3, 4, 6, 7]
                wp_de = self.prior_inv_var_t.cpu().numpy()
                wp_de[np.ix_(sel_pri_de, leg_cols_de)] *= 0.05
                self.prior_inv_var_t = _t(wp_de, device=self.device)
                wv_de = self.prior_vel_w21_t.cpu().numpy()
                wv_de[np.ix_(sel_pri_de[:-1] | sel_pri_de[1:], leg_cols_de)] *= 0.06
                self.prior_vel_w21_t = _t(wv_de, device=self.device)
                rw_de = self.prior_root_w_t.cpu().numpy()
                rw_de[sel_pri_de] *= 0.14
                self.prior_root_w_t = _t(rw_de, device=self.device)
                hw_de = self.horiz_acc_w_t.cpu().numpy().copy()
                hw_de[sel_pri_de[1:-1]] *= 0.35
                self.horiz_acc_w_t = _t(hw_de, device=self.device)

                med_tgt_e_t = _t((med_sgn_de * np.sin(w_de_e * lean_rad_de)).astype(np.float32), device=self.device)
                up_tgt_e_t = _t(np.cos(w_de_e * lean_rad_de).astype(np.float32), device=self.device)
                med_tgt_m_t = _t((med_sgn_de * np.sin(w_de_m * lean_rad_de)).astype(np.float32), device=self.device)
                up_tgt_m_t = _t(np.cos(w_de_m * lean_rad_de).astype(np.float32), device=self.device)
                w_de_e_t = _t(w_de_e.astype(np.float32), device=self.device)
                w_de_m_t = _t(w_de_m.astype(np.float32), device=self.device)

                low_rng = de_c.get("low_pelvis_range_s", [r0_de + tap_de, r1_de - tap_de])
                sel_low_e = np.flatnonzero((self.times >= float(low_rng[0]) - 1e-4) & (self.times <= float(low_rng[1]) + 1e-4) & self.halo_exp_np)

                ext_rng = de_c.get("free_leg_extended_range_s")
                if ext_rng is not None:
                    sel_ext_e = np.flatnonzero((self.times >= float(ext_rng[0]) - 1e-4) & (self.times <= float(ext_rng[1]) + 1e-4) & self.halo_exp_np)
                    sel_ext_m = np.flatnonzero((mid_times_de >= float(ext_rng[0]) - 1e-4) & (mid_times_de <= float(ext_rng[1]) + 1e-4) & (self.halo_exp_np[:-1] | self.halo_exp_np[1:]))
                else:
                    sel_ext_e = np.zeros(0, dtype=np.int64)
                    sel_ext_m = np.zeros(0, dtype=np.int64)
                cos_kn_min = float(np.cos(np.deg2rad(float(de_c.get("max_free_knee_flex_deg", 16.0)))))
                z_band_de = de_c.get("free_skate_z_band_m")
                z_lo_de = float(z_band_de[0]) if z_band_de is not None else None
                z_hi_de = float(z_band_de[1]) if z_band_de is not None else None

                idx_de_t = _idx(idx_de_np, device=self.device)
                ctrl_s_de = np.flatnonzero(self.unfreeze_s_np & (self.greville >= r0_de - 0.04) & (self.greville <= r1_de + 0.04))
                ctrl_p_de = np.flatnonzero(self.unfreeze_p_np & (self.greville_p >= r0_de - 0.04) & (self.greville_p <= r1_de + 0.04))
                if bool(de_c.get("seed_ik", True)) and len(ctrl_s_de) > 0:
                    loc_map_de = np.full(self.n, -1, dtype=np.int64)
                    loc_map_de[idx_de_np] = np.arange(len(idx_de_np), dtype=np.int64)
                    low_li_t = _idx(loc_map_de[sel_low_e[loc_map_de[sel_low_e] >= 0]], device=self.device) if len(sel_low_e) else None
                    ext_li_t = _idx(loc_map_de[sel_ext_e[loc_map_de[sel_ext_e] >= 0]], device=self.device) if len(sel_ext_e) else None

                    sub_b_li = sub_b_gi = sub_b_jid = sub_b_off = sub_b_uv = sub_b_sig = None
                    if self.loc_b_fi is not None:
                        bfi_np = self.loc_b_fi.cpu().numpy()
                        mb_de = loc_map_de[bfi_np] >= 0
                        if mb_de.any():
                            mb_t = _idx(np.flatnonzero(mb_de), device=self.device)
                            sub_b_li = _idx(loc_map_de[bfi_np[mb_de]], device=self.device)
                            sub_b_gi = self.loc_b_fi[mb_t]
                            sub_b_jid = self.loc_b_jid[mb_t]
                            sub_b_off = self.loc_b_off[mb_t]
                            sub_b_uv = self.loc_b_uv[mb_t]
                            sub_b_sig = self.loc_b_sig[mb_t]

                    sub_sk_li = sub_sk_gi = sub_sk_f = sub_sk_off = sub_sk_uv = sub_sk_sig = None
                    if self.loc_sk_fi is not None:
                        sfi_np = self.loc_sk_fi.cpu().numpy()
                        ms_de = loc_map_de[sfi_np] >= 0
                        if ms_de.any():
                            ms_t = _idx(np.flatnonzero(ms_de), device=self.device)
                            sub_sk_li = _idx(loc_map_de[sfi_np[ms_de]], device=self.device)
                            sub_sk_gi = self.loc_sk_fi[ms_t]
                            sub_sk_f = self.loc_sk_f[ms_t]
                            sub_sk_off = self.loc_sk_off[ms_t]
                            sub_sk_uv = self.loc_sk_uv[ms_t]
                            sub_sk_sig = self.loc_sk_sig[ms_t]

                    p_mask_de = torch.zeros((self.mp, 1), device=self.device)
                    if len(ctrl_p_de) > 0:
                        p_mask_de[_idx(ctrl_p_de, device=self.device)] = 1.0
                    b_mask_de = torch.zeros((self.m, 22, 1), device=self.device)
                    b_mask_de[_idx(ctrl_s_de, device=self.device)[:, None], _idx([0, 1, 2, 3, 6, 4, 5, 7, 8], device=self.device)[None, :]] = 1.0
                    s_mask_de = torch.zeros((self.m, 2, 1), device=self.device)
                    s_mask_de[_idx(ctrl_s_de, device=self.device)] = 1.0

                    dp_b_de = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
                    dw_b_de = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
                    dp_s_de = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    dw_s_de = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
                    opt_de = torch.optim.Adam([
                        {"params": [dp_b_de, dp_s_de], "lr": 0.028},
                        {"params": [dw_b_de, dw_s_de], "lr": 0.048},
                    ])
                    orig_fl_de = self.flight_lock_t
                    self.flight_lock_t = orig_fl_de[idx_de_t]
                    self.spin_flexibility_t = self.spin_flex_mask_t[idx_de_t] if self.spin_flex_mask_t is not None else None
                    self.sit_spin_fold_t = self.sit_fold_mask_t[idx_de_t] if self.sit_fold_mask_t is not None else None
                    anat_loc_t = _t(self.anat_foot_local.astype(np.float32), device=self.device)

                    for _ in range(165):
                        opt_de.zero_grad()
                        P_de = ((self.p_body_base + dp_b_de * p_mask_de)[self.idx_p_exp[idx_de_t]] * self.b_p_exp[idx_de_t, :, None]).sum(dim=1)
                        _, qb_de, lR_de = eval_lie_spline(
                            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                            torch.zeros((self.m, 3), device=self.device), dw_b_de * b_mask_de,
                            self.idx_exp[idx_de_t], self.b_exp[idx_de_t], self.beta_exp[idx_de_t],
                        )
                        J_de, R_de = self._fk_body(P_de, lR_de)
                        O_de, _, Rsk_de = eval_lie_spline(
                            self.p_skate_base, self.q_skate_base, self.chart_skate,
                            dp_s_de * s_mask_de, dw_s_de * s_mask_de,
                            self.idx_exp[idx_de_t], self.b_exp[idx_de_t], self.beta_exp[idx_de_t],
                        )
                        med_z_s = torch.einsum("nj,j->n", Rsk_de[:, f_sup_de, 2, :], self.skate_med_local_t[f_sup_de])
                        up_z_s = torch.einsum("nj,j->n", Rsk_de[:, f_sup_de, 2, :], self.skate_up_local_t[f_sup_de])
                        z_low_lr = (O_de[:, :, 2:3] + torch.einsum("nfj,fsj->nfs", Rsk_de[:, :, 2, :], self.steel_hull_t)).amin(dim=-1)
                        z_bt_lr = (O_de[:, :, 2:3] + torch.einsum("nfj,fvj->nfv", Rsk_de[:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
                        bl_de = O_de[:, f_sup_de, None] + torch.einsum("nij,kj->nki", Rsk_de[:, f_sup_de], self.blade_pts_local_t[f_sup_de])

                        mk_de = J_de[:, self.obs_joint_ids_t] + mv(R_de[:, self.obs_joint_ids_t], self.body_offsets_t[idx_de_t])
                        uv_b_de = self._proj_midpoint(mk_de, sl=idx_de_t)
                        ft3_de = O_de[:, :, None] + torch.einsum("nfij,fkj->nfki", Rsk_de, anat_loc_t)
                        uv_f_de = self._proj_midpoint(ft3_de.flatten(1, 2), sl=idx_de_t).reshape(len(idx_de_t), 2, 3, 2)
                        l_2d_de = (
                            mean_weighted(charbonnier((uv_b_de - self.body_uv_t[idx_de_t]) / 4.2, 3.5).sum(-1), self.body_w_t[idx_de_t]) * 3.2
                            + mean_weighted(charbonnier((uv_f_de - self.anat_foot_uv_t[idx_de_t]) / 3.2, 3.5).sum(-1), self.anat_foot_w_t[idx_de_t]) * 4.5
                        )
                        if sub_b_li is not None:
                            p3_sb = J_de[sub_b_li, sub_b_jid] + mv(R_de[sub_b_li, sub_b_jid], sub_b_off)
                            uv_sb = self._proj_midpoint(p3_sb[:, None], sl=sub_b_gi)[:, 0]
                            l_2d_de = l_2d_de + charbonnier((uv_sb - sub_b_uv) / sub_b_sig, 2.8).sum(-1).mean() * 5.0
                        if sub_sk_li is not None:
                            p3_ss = O_de[sub_sk_li, sub_sk_f] + mv(Rsk_de[sub_sk_li, sub_sk_f], sub_sk_off)
                            uv_ss = self._proj_midpoint(p3_ss[:, None], sl=sub_sk_gi)[:, 0]
                            l_2d_de = l_2d_de + charbonnier((uv_ss - sub_sk_uv) / sub_sk_sig, 2.8).sum(-1).mean() * 6.5

                        l_bio_de = (
                            (w_de_e_t * ((med_z_s - med_tgt_e_t) / 0.08).square()).mean() * 8.0
                            + (w_de_e_t * ((up_z_s - up_tgt_e_t) / 0.08).square()).mean() * 6.0
                            + ((z_low_lr[:, f_sup_de] - 0.001) * 100.0 / 0.25).square().mean() * 3.5
                            + (((bl_de[:, 2, 2] - bl_de[:, 0, 2]).abs() - 0.012).clamp_min(0.0) * 100.0 / 0.45).square().mean() * 2.5
                            + ((-z_low_lr * 100.0).clamp_min(0.0).square() + (-z_bt_lr * 100.0).clamp_min(0.0).square()).mean() * 14.0
                        )
                        if low_li_t is not None and len(low_li_t) > 0:
                            l_bio_de = l_bio_de + (((P_de[low_li_t, 2] - max_pz_de).clamp_min(0.0)) * 100.0 / 1.2).square().mean() * 4.5
                            if max_thz_de is not None:
                                l_bio_de = l_bio_de + (((J_de[low_li_t, 9, 2] - max_thz_de).clamp_min(0.0)) * 100.0 / 1.5).square().mean() * 4.0
                        if ext_li_t is not None and len(ext_li_t) > 0:
                            uth_e = J_de[ext_li_t, 4 + f_fr_de] - J_de[ext_li_t, 1 + f_fr_de]
                            uth_e = uth_e / torch.linalg.vector_norm(uth_e, dim=-1, keepdim=True).clamp_min(1e-4)
                            ush_e = J_de[ext_li_t, 7 + f_fr_de] - J_de[ext_li_t, 4 + f_fr_de]
                            ush_e = ush_e / torch.linalg.vector_norm(ush_e, dim=-1, keepdim=True).clamp_min(1e-4)
                            cos_k_e = (uth_e * ush_e).sum(dim=-1)
                            l_bio_de = l_bio_de + ((cos_kn_min - cos_k_e).clamp_min(0.0) / 0.012).square().mean() * 8.0
                            if z_lo_de is not None and z_hi_de is not None:
                                zf_e = z_low_lr[ext_li_t, f_fr_de]
                                l_bio_de = l_bio_de + (((z_lo_de - zf_e).clamp_min(0.0) + (zf_e - z_hi_de).clamp_min(0.0)) * 100.0 / 0.55).square().mean() * 4.5

                        rel_r_de = torch.matmul(R_de[:, [7, 8]].transpose(-1, -2), Rsk_de)
                        hip_d_de = torch.linalg.vector_norm(O_de - J_de[:, [1, 2]], dim=-1)
                        l_tot_de = (
                            l_2d_de
                            + l_bio_de
                            + ((J_de[:, [7, 8]] - O_de) * 100.0).square().sum(-1).mean() * 6.0
                            + (3.0 - rel_r_de.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() * 32.0
                            + ((hip_d_de - self.max_leg_reach_t[None]).clamp_min(0.0) * 100.0).square().mean() * 60.0
                            + self._anatomical_structure_loss(qb_de) * 8.0
                            + self._solid_leg_and_skate_pen(J_de, O_de, Rsk_de) * 1.8
                            + (dp_b_de[1:] - dp_b_de[:-1]).square().mean() * 14.0
                            + (dw_b_de[1:] - dw_b_de[:-1]).square().mean() * 9.0
                            + (dp_s_de[1:] - dp_s_de[:-1]).square().mean() * 14.0
                            + (dw_s_de[1:] - dw_s_de[:-1]).square().mean() * 9.0
                        )
                        l_tot_de.backward()
                        opt_de.step()

                    self.flight_lock_t = orig_fl_de
                    self.spin_flexibility_t = None
                    self.sit_spin_fold_t = None
                    with torch.no_grad():
                        self.p_body_base = self.p_body_base + (dp_b_de * p_mask_de).detach()
                        self.p_skate_base = self.p_skate_base + (dp_s_de * s_mask_de).detach()
                        qb_nde = align_quaternion_signs(qmul(self.q_body_base, qexp(dw_b_de * b_mask_de)).cpu().numpy())
                        qb_nde /= np.linalg.norm(qb_nde, axis=-1, keepdims=True)
                        self.q_body_base = _t(qb_nde, device=self.device)
                        self.chart_body = _t(edge_chart_from_quat_controls(qb_nde), device=self.device)
                        qs_nde = align_quaternion_signs(qmul(self.q_skate_base, qexp(dw_s_de * s_mask_de)).cpu().numpy())
                        qs_nde /= np.linalg.norm(qs_nde, axis=-1, keepdims=True)
                        self.q_skate_base = _t(qs_nde, device=self.device)
                        self.chart_skate = _t(edge_chart_from_quat_controls(qs_nde), device=self.device)
                        self._reset_parameters()
                    print(
                        f"  Applied deep-edge glide warm-start (sup={'L' if f_sup_de == 0 else 'R'}, "
                        f"edge={de_c.get('edge', 'inside')}, lean={de_c.get('target_lean_deg', 43.0)} deg) "
                        f"across [{r0_de:.2f}, {r1_de:.2f}]s."
                    )

                self.deep_edge_glide_cfgs.append(dict(
                    f_sup=f_sup_de,
                    f_free=f_fr_de,
                    sin_tol=sin_tol_de,
                    max_pz=max_pz_de,
                    max_thz=max_thz_de,
                    cos_kn_min=cos_kn_min,
                    z_lo=z_lo_de,
                    z_hi=z_hi_de,
                    idx_exp=idx_de_t,
                    idx_mid=_idx(idx_dm_np, device=self.device),
                    w_exp=w_de_e_t,
                    w_mid=w_de_m_t,
                    med_tgt_exp=med_tgt_e_t,
                    up_tgt_exp=up_tgt_e_t,
                    med_tgt_mid=med_tgt_m_t,
                    up_tgt_mid=up_tgt_m_t,
                    idx_low=_idx(sel_low_e, device=self.device),
                    idx_ext_exp=_idx(sel_ext_e, device=self.device),
                    idx_ext_mid=_idx(sel_ext_m, device=self.device),
                ))
        self.deep_edge_mid_w_t = _t(deep_edge_w_full[1:-1], device=self.device)

        # Precompute per-frame left/right palm contact 3D offsets in wrist frame for z-grounding
        palm_off_full = np.broadcast_to(self.palm_heel_local[None, :, :], (self.n, 2, 3)).copy()
        if len(hi_p):
            # In cartwheel right hand uses distal fingertips
            for row_hi in hi_p:
                fi_i, h_i = int(row_hi[0]), int(row_hi[1])
                palm_off_full[fi_i, h_i] = row_hi[2:5]
        for pov in cfg.get("palm_support_overrides", []):
            r0, r1 = float(pov["range_s"][0]), float(pov["range_s"][1])
            h_i = 0 if pov["side"] == "left" else 1
            sel_f = (self.times >= r0 - 1e-4) & (self.times <= r1 + 1e-4)
            if pov.get("contact_feature") == "fingertips":
                palm_off_full[sel_f, h_i] = self.fingertip_local[sel_f, h_i]
            elif pov.get("contact_feature") == "palm_heel":
                palm_off_full[sel_f, h_i] = self.palm_heel_local[h_i]
        self.palm_contact_off_t = _t(palm_off_full, device=self.device)
        self.refresh_rolling_shutter()

    def refresh_rolling_shutter(self):
        super().refresh_rolling_shutter()
        if (
            getattr(self, "loc_b_fi", None) is None
            and getattr(self, "loc_sk_fi", None) is None
            and getattr(self, "loc_hi_fi", None) is None
            and getattr(self, "loc_rs_fi", None) is None
        ):
            return
        nodes = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        with torch.no_grad():
            st_mid = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)

            def _rs_for_points(fi_t, calc_xyz_fn):
                if fi_t is None:
                    return None
                fi_np = fi_t.cpu().numpy()
                prog_sub = self.prog_indices[fi_np]
                ts_raw = self.times[fi_np, None] + self.readout_s[fi_np, None] * nodes[None, :]
                ts_p = np.clip(ts_raw, self.knots_p[3], self.knots_p[-4]).ravel()
                ts_s = np.clip(ts_raw, self.knots[3], self.knots[-4]).ravel()
                from .coupled_body_skate_fit import spline_basis_tensors
                ip3, bp3, _ = spline_basis_tensors(self.knots_p, self.mp, ts_p, device=self.device)
                is3, bs3, bts3 = spline_basis_tensors(self.knots, self.m, ts_s, device=self.device)
                st3 = self.evaluate_at(ip3, bp3, is3, bs3, bts3)
                xyz3 = calc_xyz_fn(st3, repeat3=True).reshape(len(fi_np), 3, 1, 3).cpu().numpy()
                samples = [optical(xyz3[:, k], pose, prog_sub, self.scale)[:, 0] for k, pose in enumerate(self.cam_nodes)]
                a_uv, m_uv, b_uv = samples
                ex_uv = m_uv.copy()
                for _ in range(4):
                    row = (2.0 * ex_uv[:, 1:2] / 1079.0 - 1.0).clip(-1.0, 1.0)
                    ex_uv = m_uv + 0.5 * row * (b_uv - a_uv) + 0.5 * (row ** 2) * (b_uv + a_uv - 2.0 * m_uv)
                xyz_m = calc_xyz_fn(st_mid, repeat3=False)
                uv_m = self._proj_midpoint(xyz_m[:, None], sl=fi_t)[:, 0]
                return _t(ex_uv, device=self.device) - uv_m

            self.loc_b_rs = _rs_for_points(
                self.loc_b_fi,
                lambda s, repeat3: (
                    s["J"][torch.arange(len(s["J"]), device=self.device), self.loc_b_jid.repeat_interleave(3)]
                    + mv(s["R"][torch.arange(len(s["R"]), device=self.device), self.loc_b_jid.repeat_interleave(3)], self.loc_b_off.repeat_interleave(3, dim=0))
                ) if repeat3 else (s["J"][self.loc_b_fi, self.loc_b_jid] + mv(s["R"][self.loc_b_fi, self.loc_b_jid], self.loc_b_off)),
            )
            self.loc_hi_rs = _rs_for_points(
                self.loc_hi_fi,
                lambda s, repeat3: (
                    s["J"][torch.arange(len(s["J"]), device=self.device), (20 + self.loc_hi_h).repeat_interleave(3)]
                    + mv(s["R"][torch.arange(len(s["R"]), device=self.device), (20 + self.loc_hi_h).repeat_interleave(3)], self.loc_hi_off.repeat_interleave(3, dim=0))
                ) if repeat3 else (s["J"][self.loc_hi_fi, 20 + self.loc_hi_h] + mv(s["R"][self.loc_hi_fi, 20 + self.loc_hi_h], self.loc_hi_off)),
            )
            self.loc_sk_rs = _rs_for_points(
                self.loc_sk_fi,
                lambda s, repeat3: (
                    s["O_sk"][torch.arange(len(s["O_sk"]), device=self.device), self.loc_sk_f.repeat_interleave(3)]
                    + mv(s["R_sk"][torch.arange(len(s["R_sk"]), device=self.device), self.loc_sk_f.repeat_interleave(3)], self.loc_sk_off.repeat_interleave(3, dim=0))
                ) if repeat3 else (s["O_sk"][self.loc_sk_fi, self.loc_sk_f] + mv(s["R_sk"][self.loc_sk_fi, self.loc_sk_f], self.loc_sk_off)),
            )
            self.loc_rs_rs0 = _rs_for_points(
                self.loc_rs_fi,
                lambda s, repeat3: (
                    s["O_sk"][torch.arange(len(s["O_sk"]), device=self.device), self.loc_rs_f.repeat_interleave(3)]
                    + mv(s["R_sk"][torch.arange(len(s["R_sk"]), device=self.device), self.loc_rs_f.repeat_interleave(3)], self.btail_full_local_t[self.loc_rs_f].repeat_interleave(3, dim=0))
                ) if repeat3 else (s["O_sk"][self.loc_rs_fi, self.loc_rs_f] + mv(s["R_sk"][self.loc_rs_fi, self.loc_rs_f], self.btail_full_local_t[self.loc_rs_f])),
            )
            self.loc_rs_rs1 = _rs_for_points(
                self.loc_rs_fi,
                lambda s, repeat3: (
                    s["O_sk"][torch.arange(len(s["O_sk"]), device=self.device), self.loc_rs_f.repeat_interleave(3)]
                    + mv(s["R_sk"][torch.arange(len(s["R_sk"]), device=self.device), self.loc_rs_f.repeat_interleave(3)], self.bpick_local_t[self.loc_rs_f].repeat_interleave(3, dim=0))
                ) if repeat3 else (s["O_sk"][self.loc_rs_fi, self.loc_rs_f] + mv(s["R_sk"][self.loc_rs_fi, self.loc_rs_f], self.bpick_local_t[self.loc_rs_f])),
            )

    @staticmethod
    def _cdist_cam_ray(
        pts_a: torch.Tensor,
        pts_b: torch.Tensor,
        r_cam_hat: torch.Tensor | None = None,
        trans_alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact 3D pairwise Euclidean distance whose non-spin L/R gradient acts preferentially along the camera viewing ray
        so crossing legs separate cleanly in front/back camera depth instead of splaying horizontally in the 2D image plane."""
        if r_cam_hat is None or trans_alpha is None:
            return torch.cdist(pts_a, pts_b, compute_mode="donot_use_mm_for_euclid_dist")
        delta = pts_a[:, :, None, :] - pts_b[:, None, :, :]
        r_u = r_cam_hat[:, None, None, :]
        delta_ray = (delta * r_u).sum(dim=-1, keepdim=True) * r_u
        delta_perp = delta - delta_ray
        a_w = trans_alpha[:, None, None, None]
        delta_eff = delta_ray + a_w * delta_perp + (1.0 - a_w) * delta_perp.detach()
        return (delta_eff.square().sum(dim=-1) + 1e-12).sqrt()

    def _solid_leg_and_skate_pen(
        self,
        J_state: torch.Tensor,
        O_pair: torch.Tensor,
        R_pair: torch.Tensor,
        r_cam_hat: torch.Tensor | None = None,
        trans_alpha: torch.Tensor | None = None,
        R_state: torch.Tensor | None = None,
        arm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if len(J_state) == 0:
            return torch.zeros((), device=self.device)
        th_L = (1.0 - self.leg_th_s_t) * J_state[:, 1:2] + self.leg_th_s_t * J_state[:, 4:5]
        sh_L = (1.0 - self.leg_sh_s_t) * J_state[:, 4:5] + self.leg_sh_s_t * J_state[:, 7:8]
        legL = torch.cat([th_L, sh_L], dim=1)

        th_R = (1.0 - self.leg_th_s_t) * J_state[:, 2:3] + self.leg_th_s_t * J_state[:, 5:6]
        sh_R = (1.0 - self.leg_sh_s_t) * J_state[:, 5:6] + self.leg_sh_s_t * J_state[:, 8:9]
        legR = torch.cat([th_R, sh_R], dim=1)

        mid_c = 0.5 * (J_state[:, 4:5] + J_state[:, 5:6])
        legL_c = legL - mid_c
        legR_c = legR - mid_c

        d_ll = self._cdist_cam_ray(legL_c, legR_c, r_cam_hat, trans_alpha)
        pen_ll = (self.leg_pair_rad_t[None] - d_ll).clamp_min(0.0) * 100.0

        skL_c = (O_pair[:, 0, None] - mid_c) + torch.einsum("nij,kj->nki", R_pair[:, 0], self.skate_sph_L_t)
        d_sl_lr = self._cdist_cam_ray(skL_c, legR_c, r_cam_hat, trans_alpha)
        pen_sl_lr = (self.skL_leg_rad_t[None] - d_sl_lr).clamp_min(0.0) * 100.0

        skR_c = (O_pair[:, 1, None] - mid_c) + torch.einsum("nij,kj->nki", R_pair[:, 1], self.skate_sph_R_t)
        d_sr_ll = self._cdist_cam_ray(skR_c, legL_c, r_cam_hat, trans_alpha)
        pen_sr_ll = (self.skR_leg_rad_t[None] - d_sr_ll).clamp_min(0.0) * 100.0

        fmax = torch.maximum(pen_ll.amax(dim=(-1, -2)), torch.maximum(pen_sl_lr.amax(dim=(-1, -2)), pen_sr_ll.amax(dim=(-1, -2))))
        fsum = pen_ll.square().sum(dim=(-1, -2)) + pen_sl_lr.square().sum(dim=(-1, -2)) + pen_sr_ll.square().sum(dim=(-1, -2))

        # Whole-body upper-torso/hip/head & arm/hand solid self-collision (prevents chest-through-thighs & arm-through-ribcage/hips/legs!)
        hd_c = J_state[:, 15:16] + 0.42 * (J_state[:, 15:16] - J_state[:, 12:13])
        pelv_m = 0.5 * (J_state[:, 1:2] + J_state[:, 2:3])
        tor4_c = torch.cat([J_state[:, 3:4], J_state[:, 6:7], J_state[:, 9:10], hd_c], dim=1) - mid_c
        tlegs_c = torch.cat([legL_c[:, 3:13], legR_c[:, 3:13]], dim=1)
        d_tl = torch.cdist(tor4_c, tlegs_c, compute_mode="donot_use_mm_for_euclid_dist")
        pen_tl = (self.tor_leg_rad_t[None] - d_tl).clamp_min(0.0) * 100.0

        uaL_c = ((1.0 - self.arm_ua_s_t) * J_state[:, 16:17] + self.arm_ua_s_t * J_state[:, 18:19]) - mid_c
        faL_c = ((1.0 - self.arm_fa_s_t) * J_state[:, 18:19] + self.arm_fa_s_t * J_state[:, 20:21]) - mid_c
        uaR_c = ((1.0 - self.arm_ua_s_t) * J_state[:, 17:18] + self.arm_ua_s_t * J_state[:, 19:20]) - mid_c
        faR_c = ((1.0 - self.arm_fa_s_t) * J_state[:, 19:20] + self.arm_fa_s_t * J_state[:, 21:22]) - mid_c
        if R_state is not None:
            pL_h = (J_state[:, 20] + mv(R_state[:, 20], 1.35 * self.palm_heel_local_t[0][None]))[:, None, :] - mid_c
            pR_h = (J_state[:, 21] + mv(R_state[:, 21], 1.35 * self.palm_heel_local_t[1][None]))[:, None, :] - mid_c
            faL_c = torch.cat([faL_c[:, :4], pL_h], dim=1)
            faR_c = torch.cat([faR_c[:, :4], pR_h], dim=1)
        armL_c = torch.cat([uaL_c, faL_c], dim=1)
        armR_c = torch.cat([uaR_c, faR_c], dim=1)
        arms_c = torch.cat([armL_c, armR_c], dim=1)

        d_hip = J_state[:, 1:2] - J_state[:, 2:3]
        u_hip = d_hip / torch.linalg.vector_norm(d_hip, dim=-1, keepdim=True).clamp_min(0.05)
        d_sho = J_state[:, 16:17] - J_state[:, 17:18]
        u_sho = d_sho / torch.linalg.vector_norm(d_sho, dim=-1, keepdim=True).clamp_min(0.08)
        d_up_sp = J_state[:, 9:10] - pelv_m
        u_up_sp = d_up_sp / torch.linalg.vector_norm(d_up_sp, dim=-1, keepdim=True).clamp_min(0.10)
        v_ant_sp = torch.cross(u_sho, u_up_sp, dim=-1)
        u_ant_sp = v_ant_sp / torch.linalg.vector_norm(v_ant_sp, dim=-1, keepdim=True).clamp_min(0.05)
        tor13_c = torch.cat([
            pelv_m + 0.016 * u_ant_sp,
            J_state[:, 1:2] + 0.024 * u_hip, J_state[:, 2:3] - 0.024 * u_hip,
            J_state[:, 3:4] + 0.024 * u_ant_sp, J_state[:, 3:4] + 0.024 * u_ant_sp + 0.072 * u_hip, J_state[:, 3:4] + 0.024 * u_ant_sp - 0.072 * u_hip,
            J_state[:, 6:7] + 0.026 * u_ant_sp, J_state[:, 6:7] + 0.026 * u_ant_sp + 0.076 * u_sho, J_state[:, 6:7] + 0.026 * u_ant_sp - 0.076 * u_sho,
            J_state[:, 9:10] + 0.024 * u_ant_sp, J_state[:, 9:10] + 0.024 * u_ant_sp + 0.068 * u_sho, J_state[:, 9:10] + 0.024 * u_ant_sp - 0.068 * u_sho,
            hd_c,
        ], dim=1) - mid_c
        d_at = torch.cdist(arms_c, tor13_c, compute_mode="donot_use_mm_for_euclid_dist")
        pen_at = (self.arm_tor_rad_t[None] - d_at).clamp_min(0.0) * 100.0

        alegs_c = torch.cat([legL_c[:, 0:4], legR_c[:, 0:4]], dim=1)
        d_al = torch.cdist(arms_c, alegs_c, compute_mode="donot_use_mm_for_euclid_dist")
        pen_al = (self.arm_leg_rad_t[None] - d_al).clamp_min(0.0) * 100.0

        d_aa = torch.cdist(armL_c, armR_c, compute_mode="donot_use_mm_for_euclid_dist")
        pen_aa = (self.arm_pair_rad_t[None] - d_aa).clamp_min(0.0) * 100.0

        bmax = torch.maximum(
            torch.maximum(pen_tl.amax(dim=(-1, -2)), pen_at.amax(dim=(-1, -2))),
            torch.maximum(pen_al.amax(dim=(-1, -2)), pen_aa.amax(dim=(-1, -2))),
        )
        bsum = pen_tl.square().sum(dim=(-1, -2)) + pen_at.square().sum(dim=(-1, -2)) + pen_al.square().sum(dim=(-1, -2)) + pen_aa.square().sum(dim=(-1, -2))

        if self.arm_dleg_rad_t is not None or self.arm_bootL_rad_t is not None:
            if R_state is not None:
                ftL_c = (J_state[:, 20] + mv(R_state[:, 20], 2.05 * self.palm_heel_local_t[0][None]))[:, None, :] - mid_c
                ftR_c = (J_state[:, 21] + mv(R_state[:, 21], 2.05 * self.palm_heel_local_t[1][None]))[:, None, :] - mid_c
            else:
                ftL_c = (J_state[:, 20:21] + 0.45 * (J_state[:, 20:21] - J_state[:, 18:19])) - mid_c
                ftR_c = (J_state[:, 21:22] + 0.45 * (J_state[:, 21:22] - J_state[:, 19:20])) - mid_c
            fa12_c = torch.cat([faL_c, ftL_c, faR_c, ftR_c], dim=1)
            am_w = arm_mask[:, None, None] if arm_mask is not None else 1.0
            if self.arm_dleg_rad_t is not None:
                dlegs_c = torch.cat([legL_c[:, 4:11], legR_c[:, 4:12]], dim=1)
                d_adl = torch.cdist(fa12_c, dlegs_c, compute_mode="donot_use_mm_for_euclid_dist")
                pen_adl = (self.arm_dleg_rad_t[None] - d_adl).clamp_min(0.0) * 100.0 * am_w
                bmax = torch.maximum(bmax, pen_adl.amax(dim=(-1, -2)))
                bsum = bsum + pen_adl.square().sum(dim=(-1, -2))
            if self.arm_bootL_rad_t is not None:
                bbL_c = (O_pair[:, 0, None] - mid_c) + torch.einsum("nij,kj->nki", R_pair[:, 0], self.boot_body_sph_L_t)
                bbR_c = (O_pair[:, 1, None] - mid_c) + torch.einsum("nij,kj->nki", R_pair[:, 1], self.boot_body_sph_R_t)
                pen_abL = (self.arm_bootL_rad_t[None] - torch.cdist(fa12_c, bbL_c, compute_mode="donot_use_mm_for_euclid_dist")).clamp_min(0.0) * 100.0 * am_w
                pen_abR = (self.arm_bootR_rad_t[None] - torch.cdist(fa12_c, bbR_c, compute_mode="donot_use_mm_for_euclid_dist")).clamp_min(0.0) * 100.0 * am_w
                bmax = torch.maximum(bmax, torch.maximum(pen_abL.amax(dim=(-1, -2)), pen_abR.amax(dim=(-1, -2))))
                bsum = bsum + pen_abL.square().sum(dim=(-1, -2)) + pen_abR.square().sum(dim=(-1, -2))
        fmax = torch.maximum(fmax, bmax)
        fsum = fsum + bsum
        norm_div = max(float(len(J_state)) / 360.0, 1.0)
        return (
            (fmax.square() * 4.2 + fsum * 0.25).mean()
            + (fmax.square().amax() * 0.90 + (fmax - 0.10).clamp_min(0.0).square().sum() * 1.55) / norm_div
        )

    def _mask_frozen_controls(self):
        with torch.no_grad():
            if self.dp_body.grad is not None:
                self.dp_body.grad.mul_(self.ctrl_mask_p_t)
            if self.dw_body.grad is not None:
                self.dw_body.grad.mul_(self.ctrl_mask_b_t)
            if self.dp_skate.grad is not None:
                self.dp_skate.grad.mul_(self.ctrl_mask_s_t)
            if self.dw_skate.grad is not None:
                self.dw_skate.grad.mul_(self.ctrl_mask_s_t)

    def _clamp_frozen_zero(self):
        with torch.no_grad():
            self.dp_body.mul_(self.ctrl_mask_p_t)
            self.dw_body.mul_(self.ctrl_mask_b_t)
            self.dp_skate.mul_(self.ctrl_mask_s_t)
            self.dw_skate.mul_(self.ctrl_mask_s_t)

    def compute_local_loss(self, stage_cfg: dict) -> tuple[torch.Tensor, dict]:
        st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
        mid = self.evaluate_at(self.idx_p_mid, self.b_p_mid, self.idx_mid, self.b_mid, self.beta_mid)
        n_proj = self.shoe_proj_local.shape[1]
        h_exp = self.halo_exp_t
        h_mid = self.halo_mid_t
        n_act = h_exp.sum().clamp_min(1.0)
        n_act_mid = h_mid.sum().clamp_min(1.0)

        # 1. Tight window-normalized ankle-skate coupling + strict leg-reach closure barrier (< 0.5 mm post-IK gap!)
        ank_fk_pos, ank_fk_R = st["J"][:, [7, 8]], st["R"][:, [7, 8]]
        err_exp_cm2 = ((ank_fk_pos - st["O_sk"]) * 100.0).square().sum(-1)
        err_mid_cm2 = ((mid["J"][:, [7, 8]] - mid["O_sk"]) * 100.0).square().sum(-1)
        couple_pos = (
            ((err_exp_cm2 + 18.0 * (err_exp_cm2 - 0.02).clamp_min(0.0).square()).mean(-1) * h_exp).sum() / n_act
            + ((err_mid_cm2 + 18.0 * (err_mid_cm2 - 0.02).clamp_min(0.0).square()).mean(-1) * h_mid).sum() / n_act_mid
        )
        max_reach_strict = self.max_leg_reach_t[None]  # 0.997 * (L_thigh + L_shank)
        hip_to_sk = torch.linalg.vector_norm(st["O_sk"] - st["J"][:, [1, 2]], dim=-1)
        hip_to_sk_mid = torch.linalg.vector_norm(mid["O_sk"] - mid["J"][:, [1, 2]], dim=-1)
        reach_pen = (
            (((hip_to_sk - max_reach_strict).clamp_min(0.0) * 100.0).square().sum(-1) * h_exp).sum() / n_act
            + (((hip_to_sk_mid - max_reach_strict).clamp_min(0.0) * 100.0).square().sum(-1) * h_mid).sum() / n_act_mid
            + (((self.min_leg_reach_t[None] - hip_to_sk).clamp_min(0.0) * 100.0).square().sum(-1) * h_exp).sum() / n_act
        ) * 85.0
        couple_pos = couple_pos + reach_pen

        rel_R = torch.matmul(ank_fk_R.transpose(-1, -2), st["R_sk"])
        rel_R_mid = torch.matmul(mid["R"][:, [7, 8]].transpose(-1, -2), mid["R_sk"])
        couple_rot = (
            ((3.0 - rel_R.diagonal(dim1=-2, dim2=-1).sum(-1)).mean(-1) * h_exp).sum() / n_act
            + ((3.0 - rel_R_mid.diagonal(dim1=-2, dim2=-1).sum(-1)).mean(-1) * h_mid).sum() / n_act_mid
        )

        # 2. 2D Automatic Body (full-gradient nose in close-ups!) + Foot + Whole-Shoe Mask inside active window
        c_scale = float(stage_cfg.get("charb_scale", 2.6))
        markers = st["J"][:, self.obs_joint_ids_t] + mv(st["R"][:, self.obs_joint_ids_t], self.body_offsets_t)
        uv_body = self._proj_midpoint(markers) + self.body_rs_corr
        raw_b_px = torch.linalg.vector_norm(uv_body - self.body_uv_t, dim=-1)
        err_body_13 = (
            charbonnier((uv_body - self.body_uv_t) / 3.8, c_scale).sum(-1)
            + 0.22 * self.no_src_body_t[:, None] * ((raw_b_px - 16.0).clamp_min(0.0) / 5.5).square()
        )
        w_body_tot = (self.body_w_t * h_exp[:, None]).sum()
        num_body_tot = (err_body_13 * self.body_w_t * h_exp[:, None]).sum()
        if self.unord_hip_fi_t is not None:
            f_uh = self.unord_hip_fi_t
            c_uh_same = (
                charbonnier((uv_body[f_uh, 7] - self.unord_hip_uv0_t) / 3.8, c_scale).sum(-1)
                + charbonnier((uv_body[f_uh, 8] - self.unord_hip_uv1_t) / 3.8, c_scale).sum(-1)
            )
            c_uh_swap = (
                charbonnier((uv_body[f_uh, 7] - self.unord_hip_uv1_t) / 3.8, c_scale).sum(-1)
                + charbonnier((uv_body[f_uh, 8] - self.unord_hip_uv0_t) / 3.8, c_scale).sum(-1)
            )
            num_body_tot = num_body_tot + (torch.minimum(c_uh_same, c_uh_swap) * self.unord_hip_w_t).sum()
            w_body_tot = w_body_tot + (2.0 * self.unord_hip_w_t).sum()
        if self.unord_sho_fi_t is not None:
            f_us = self.unord_sho_fi_t
            c_us_same = (
                charbonnier((uv_body[f_us, 1] - self.unord_sho_uv0_t) / 3.8, c_scale).sum(-1)
                + charbonnier((uv_body[f_us, 2] - self.unord_sho_uv1_t) / 3.8, c_scale).sum(-1)
            )
            c_us_swap = (
                charbonnier((uv_body[f_us, 1] - self.unord_sho_uv1_t) / 3.8, c_scale).sum(-1)
                + charbonnier((uv_body[f_us, 2] - self.unord_sho_uv0_t) / 3.8, c_scale).sum(-1)
            )
            num_body_tot = num_body_tot + (torch.minimum(c_us_same, c_us_swap) * self.unord_sho_w_t).sum()
            w_body_tot = w_body_tot + (2.0 * self.unord_sho_w_t).sum()
        loss_body2d = num_body_tot / w_body_tot.clamp_min(1e-6)

        shoes_3d = st["O_sk"][:, :, None] + torch.einsum("nfij,fvj->nfvi", st["R_sk"], self.shoe_proj_local_t)
        uv_shoe = self._proj_midpoint(shoes_3d.flatten(1, 2)).reshape(self.n, 2, n_proj, 2) + self.shoe_rs_corr
        uv_collar = uv_shoe[:, :, 0]
        uv_anat_foot = uv_shoe[:, :, 1:4]
        uv_support = uv_shoe[:, :, 4:]

        raw_f_px = torch.linalg.vector_norm(uv_anat_foot - self.anat_foot_uv_t, dim=-1)
        w_tail_f = 0.16 + 0.84 * self.no_src_skate_t[:, :, None]
        loss_foot2d = mean_weighted(
            charbonnier((uv_anat_foot - self.anat_foot_uv_t) / 2.8, c_scale).sum(-1)
            + 0.48 * w_tail_f * ((raw_f_px - 7.5).clamp_min(0.0) / 3.2).square(),
            self.anat_foot_w_t * h_exp[:, None, None],
        )
        vec_ft_pred = (0.65 * uv_anat_foot[:, :, 0] + 0.35 * uv_anat_foot[:, :, 1]) - uv_anat_foot[:, :, 2]
        vec_ft_obs = (0.65 * self.anat_foot_uv_t[:, :, 0] + 0.35 * self.anat_foot_uv_t[:, :, 1]) - self.anat_foot_uv_t[:, :, 2]
        w_ft_vec = torch.minimum(self.anat_foot_w_t[:, :, 0], self.anat_foot_w_t[:, :, 2]) * (0.25 + 0.75 * self.no_src_skate_t) * h_exp[:, None]
        loss_foot2d = loss_foot2d + 0.65 * mean_weighted(charbonnier((vec_ft_pred - vec_ft_obs) / 2.6, c_scale).sum(-1), w_ft_vec)

        knee_uv_pred, ank_uv_pred = uv_body[:, 9:11], uv_body[:, 11:13]
        shin_up = knee_uv_pred - ank_uv_pred
        shin_up = shin_up / torch.linalg.vector_norm(shin_up, dim=-1, keepdim=True).clamp_min(1.0)
        shin_perp = torch.stack([-shin_up[:, :, 1], shin_up[:, :, 0]], dim=-1).detach()
        collar_trans = ((uv_collar - self.body_uv_t[:, 11:13]) * shin_perp).sum(-1) / 4.5
        loss_collar = mean_weighted(charbonnier(collar_trans, 2.0), self.body_w_t[:, 11:13] * h_exp[:, None]) * 0.35

        dot_up = torch.einsum("nfd,kd->nfk", shin_up.detach(), self.dirs16_t)
        dir_keep = torch.sigmoid((0.08 - dot_up) / 0.08)
        ext_pred = torch.einsum("nfvd,kd->nfvk", uv_support, self.dirs16_t).amax(dim=2)
        diff_own = ext_pred - self.ext_mask_t
        diff_uni = ext_pred - self.ext_union_t[:, None, :]
        mode = self.mask_mode_t[:, :, None]
        res_mode2 = torch.where(self.mask_is_outward_t, diff_own, diff_uni.clamp_min(0.0))
        res_mask = torch.zeros_like(diff_own)
        res_mask = torch.where(mode == 1, diff_own, res_mask)
        res_mask = torch.where(mode == 2, res_mode2, res_mask)
        res_mask = torch.where(mode == 3, diff_own.clamp_max(0.0), res_mask)
        w_mask = self.mask_conf_t[:, :, None] * dir_keep * (mode > 0).float() * h_exp[:, None, None]
        loss_mask = mean_weighted(charbonnier(res_mask / 3.8, 2.5), w_mask)

        # 3. Zero-Holdout Programme Source Observations (Full-Gradient Body/Head, Skate Landmarks, Runner Lines, Hand-Ice!)
        loss_src = torch.zeros((), device=self.device)
        if self.loc_b_fi is not None:
            pt3d_b = st["J"][self.loc_b_fi, self.loc_b_jid] + mv(st["R"][self.loc_b_fi, self.loc_b_jid], self.loc_b_off)
            uv_b_pred = self._proj_midpoint(pt3d_b[:, None], sl=self.loc_b_fi)[:, 0] + self.loc_b_rs
            loss_src = loss_src + charbonnier((uv_b_pred - self.loc_b_uv) / self.loc_b_sig, 2.4).sum(-1).mean() * 2.20

        if self.loc_cv_fi is not None:
            # Topmost visible head/hair tangent in camera vertical (-cam_y) direction
            c_sub = self.camera_t[self.loc_cv_fi]
            r_cam = c_sub[:, 4:13].reshape(-1, 3, 3)
            cam_up_world = -r_cam[:, 1, :]  # -y_cam is screen up (-v)
            pt_top = st["J"][self.loc_cv_fi, 15] + cam_up_world * self.loc_cv_rad
            v_top_pred = self._proj_midpoint(pt_top[:, None], sl=self.loc_cv_fi)[:, 0, 1:2]
            loss_src = loss_src + charbonnier((v_top_pred - self.loc_cv_v) / self.loc_cv_sig, 2.4).mean() * 1.40

        if self.loc_uw_fi is not None:
            w2_3d = st["J"][self.loc_uw_fi][:, 20:22]
            w2_uv = self._proj_midpoint(w2_3d, sl=self.loc_uw_fi)
            d0 = ((w2_uv[:, 0] - self.loc_uw_uv) / self.loc_uw_sig).square().sum(-1)
            d1 = ((w2_uv[:, 1] - self.loc_uw_uv) / self.loc_uw_sig).square().sum(-1)
            loss_src = loss_src + torch.minimum(d0, d1).sqrt().mean() * 2.00

        if self.loc_up_fi is not None:
            wp_3d = st["J"][self.loc_up_fi][:, 20:22]
            wp_uv = self._proj_midpoint(wp_3d, sl=self.loc_up_fi)
            c_same = ((wp_uv[:, 0] - self.loc_up_uv0) / self.loc_up_sig).square().sum(-1) + ((wp_uv[:, 1] - self.loc_up_uv1) / self.loc_up_sig).square().sum(-1)
            c_swap = ((wp_uv[:, 1] - self.loc_up_uv0) / self.loc_up_sig).square().sum(-1) + ((wp_uv[:, 0] - self.loc_up_uv1) / self.loc_up_sig).square().sum(-1)
            loss_src = loss_src + torch.minimum(c_same, c_swap).mean() * 1.80

        if self.loc_hi_fi is not None:
            wj = 20 + self.loc_hi_h
            pt3d_h = st["J"][self.loc_hi_fi, wj] + mv(st["R"][self.loc_hi_fi, wj], self.loc_hi_off)
            uv_h_pred = self._proj_midpoint(pt3d_h[:, None], sl=self.loc_hi_fi)[:, 0] + self.loc_hi_rs
            loss_src = loss_src + charbonnier((uv_h_pred - self.loc_hi_uv) / self.loc_hi_sig, 2.4).sum(-1).mean() * 2.80

        if self.loc_sk_fi is not None:
            pt3d_s = st["O_sk"][self.loc_sk_fi, self.loc_sk_f] + mv(st["R_sk"][self.loc_sk_fi, self.loc_sk_f], self.loc_sk_off)
            uv_s_pred = self._proj_midpoint(pt3d_s[:, None], sl=self.loc_sk_fi)[:, 0] + self.loc_sk_rs
            loss_src = loss_src + charbonnier((uv_s_pred - self.loc_sk_uv) / self.loc_sk_sig, 2.4).sum(-1).mean() * 2.80

        if self.loc_rs_fi is not None:
            bt_s = st["B_tail"][self.loc_rs_fi, self.loc_rs_f]
            bf_s = st["B_front"][self.loc_rs_fi, self.loc_rs_f]
            bp_s = st["B_pick"][self.loc_rs_fi, self.loc_rs_f]
            u_bl = (bf_s - bt_s) / torch.linalg.vector_norm(bf_s - bt_s, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_full = bt_s - 0.018 * u_bl
            uv_bl = self._proj_midpoint(torch.stack([bt_full, bp_s], dim=1), sl=self.loc_rs_fi)
            a_bl = uv_bl[:, 0] + (self.loc_rs_rs0 if getattr(self, "loc_rs_rs0", None) is not None else 0.0)
            b_bl = uv_bl[:, 1] + (self.loc_rs_rs1 if getattr(self, "loc_rs_rs1", None) is not None else 0.0)
            ab_bl = b_bl - a_bl
            ab_l2 = ab_bl.square().sum(-1, keepdim=True).clamp_min(1.0)
            for p_obs in (self.loc_rs_p0, self.loc_rs_p1):
                t_pr = (((p_obs - a_bl) * ab_bl).sum(-1, keepdim=True) / ab_l2).clamp(0.0, 1.0)
                near_pt = a_bl + t_pr * ab_bl
                loss_src = loss_src + charbonnier((p_obs - near_pt) / self.loc_rs_sig, 2.4).sum(-1).mean() * 1.60
            obs_rs_len = torch.linalg.vector_norm(self.loc_rs_p1 - self.loc_rs_p0, dim=-1, keepdim=True)
            full_ch_w = ((obs_rs_len / ab_l2.sqrt().clamp_min(6.0) - 0.58) / 0.16).clamp(0.0, 1.0).detach()
            e_rs_same = charbonnier((a_bl - self.loc_rs_p0) / self.loc_rs_sig, 2.4).sum(-1) + charbonnier((b_bl - self.loc_rs_p1) / self.loc_rs_sig, 2.4).sum(-1)
            e_rs_swap = charbonnier((a_bl - self.loc_rs_p1) / self.loc_rs_sig, 2.4).sum(-1) + charbonnier((b_bl - self.loc_rs_p0) / self.loc_rs_sig, 2.4).sum(-1)
            loss_src = loss_src + (full_ch_w[:, 0] * torch.minimum(e_rs_same, e_rs_swap)).mean() * 0.75

        if self.loc_ryb_fi is not None:
            bt_y = st["B_tail"][self.loc_ryb_fi, self.loc_ryb_f]
            bf_y = st["B_front"][self.loc_ryb_fi, self.loc_ryb_f]
            bp_y = st["B_pick"][self.loc_ryb_fi, self.loc_ryb_f]
            u_bly = (bf_y - bt_y) / torch.linalg.vector_norm(bf_y - bt_y, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_fy = bt_y - 0.018 * u_bly
            uv_bly = self._proj_midpoint(torch.stack([bt_fy, bp_y], dim=1), sl=self.loc_ryb_fi)
            v_min_y = uv_bly[:, :, 1].amin(dim=1, keepdim=True)
            v_max_y = uv_bly[:, :, 1].amax(dim=1, keepdim=True)
            err_yb = (self.loc_ryb_band[:, 0:1] - v_min_y).clamp_min(0.0) + (v_max_y - self.loc_ryb_band[:, 1:2]).clamp_min(0.0)
            loss_src = loss_src + charbonnier(err_yb / self.loc_ryb_sig, 2.4).mean() * 1.80

        if self.loc_rb_fi is not None:
            bt_b = st["B_tail"][self.loc_rb_fi, self.loc_rb_f]
            bf_b = st["B_front"][self.loc_rb_fi, self.loc_rb_f]
            bp_b = st["B_pick"][self.loc_rb_fi, self.loc_rb_f]
            u_blb = (bf_b - bt_b) / torch.linalg.vector_norm(bf_b - bt_b, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_fb = bt_b - 0.018 * u_blb
            uv_blb = self._proj_midpoint(torch.stack([bt_fb, bp_b], dim=1), sl=self.loc_rb_fi)
            u_min = uv_blb[:, :, 0].amin(dim=1, keepdim=True)
            u_max = uv_blb[:, :, 0].amax(dim=1, keepdim=True)
            v_max = uv_blb[:, :, 1].amax(dim=1, keepdim=True)
            pred_band = torch.cat([u_min, u_max, v_max], dim=1)
            loss_src = loss_src + charbonnier((pred_band - self.loc_rb_band) / self.loc_rb_sig, 2.4).sum(-1).mean() * 2.20

        def _boot_seg_dist2(fi_idx: torch.Tensor, obs_uv: torch.Tensor, sig_uv: torch.Tensor) -> torch.Tensor:
            # Project [vamp_local, boot_centre_local] segment for both feet (N_obs, 2, 2, 2)
            p_a = st["O_sk"][fi_idx] + torch.einsum("nfij,fj->nfi", st["R_sk"][fi_idx], self.vamp_local_t)
            p_b = st["O_sk"][fi_idx] + torch.einsum("nfij,fj->nfi", st["R_sk"][fi_idx], self.boot_centre_local_t)
            uv_ab = self._proj_midpoint(torch.cat([p_a, p_b], dim=1), sl=fi_idx)
            uv_a, uv_b = uv_ab[:, :2], uv_ab[:, 2:]
            d_ab = uv_b - uv_a
            l2_ab = d_ab.square().sum(-1, keepdim=True).clamp_min(1.0)
            t_seg = (((obs_uv[:, None, :] - uv_a) * d_ab).sum(-1, keepdim=True) / l2_ab).clamp(0.0, 1.0)
            near_uv = uv_a + t_seg * d_ab
            return ((near_uv - obs_uv[:, None, :]) / sig_uv[:, None, :]).square().sum(-1)

        if self.loc_ub_fi is not None:
            d2_ub = _boot_seg_dist2(self.loc_ub_fi, self.loc_ub_uv, self.loc_ub_sig)
            div_ub = max(float(len(self.loc_ub_fi)), 16.0)
            loss_src = loss_src + ((torch.minimum(d2_ub[:, 0], d2_ub[:, 1]) + 1e-6).sqrt().sum() / div_ub) * 2.00

        if self.loc_ubp_fi is not None:
            d2_p0 = _boot_seg_dist2(self.loc_ubp_fi, self.loc_ubp_uv0, self.loc_ubp_sig)
            d2_p1 = _boot_seg_dist2(self.loc_ubp_fi, self.loc_ubp_uv1, self.loc_ubp_sig)
            cb_same = (d2_p0[:, 0] + 1e-6).sqrt() + (d2_p1[:, 1] + 1e-6).sqrt()
            cb_swap = (d2_p0[:, 1] + 1e-6).sqrt() + (d2_p1[:, 0] + 1e-6).sqrt()
            div_ubp = max(float(len(self.loc_ubp_fi)), 16.0)
            loss_src = loss_src + (torch.minimum(cb_same, cb_swap).sum() / div_ubp) * 1.50

        if self.loc_uc_fi is not None:
            c2_3d = st["O_sk"][self.loc_uc_fi] + torch.einsum("nfij,fj->nfi", st["R_sk"][self.loc_uc_fi], self.collar_local_t)
            c2_uv = self._proj_midpoint(c2_3d, sl=self.loc_uc_fi)
            dc0 = ((c2_uv[:, 0] - self.loc_uc_uv) / self.loc_uc_sig).square().sum(-1)
            dc1 = ((c2_uv[:, 1] - self.loc_uc_uv) / self.loc_uc_sig).square().sum(-1)
            div_uc = max(float(len(self.loc_uc_fi)), 16.0)
            loss_src = loss_src + ((torch.minimum(dc0, dc1) + 1e-6).sqrt().sum() / div_uc) * 2.00

        if self.loc_ucp_fi is not None:
            cp2_3d = st["O_sk"][self.loc_ucp_fi] + torch.einsum("nfij,fj->nfi", st["R_sk"][self.loc_ucp_fi], self.collar_local_t)
            cp2_uv = self._proj_midpoint(cp2_3d, sl=self.loc_ucp_fi)
            cc_same = (((cp2_uv[:, 0] - self.loc_ucp_uv0) / self.loc_ucp_sig).square().sum(-1) + 1e-6).sqrt() + (((cp2_uv[:, 1] - self.loc_ucp_uv1) / self.loc_ucp_sig).square().sum(-1) + 1e-6).sqrt()
            cc_swap = (((cp2_uv[:, 1] - self.loc_ucp_uv0) / self.loc_ucp_sig).square().sum(-1) + 1e-6).sqrt() + (((cp2_uv[:, 0] - self.loc_ucp_uv1) / self.loc_ucp_sig).square().sum(-1) + 1e-6).sqrt()
            div_ucp = max(float(len(self.loc_ucp_fi)), 16.0)
            loss_src = loss_src + (torch.minimum(cc_same, cc_swap).sum() / div_ucp) * 1.50

        if self.loc_uk_fi is not None:
            kn_uv = self._proj_midpoint(st["J"][self.loc_uk_fi][:, 4:6], sl=self.loc_uk_fi)
            dk0 = ((kn_uv[:, 0] - self.loc_uk_uv) / self.loc_uk_sig).square().sum(-1)
            dk1 = ((kn_uv[:, 1] - self.loc_uk_uv) / self.loc_uk_sig).square().sum(-1)
            div_uk = max(float(len(self.loc_uk_fi)), 16.0)
            loss_src = loss_src + ((torch.minimum(dk0, dk1) + 1e-6).sqrt().sum() / div_uk) * 1.80

        if self.loc_ukp_fi is not None:
            knp_uv = self._proj_midpoint(st["J"][self.loc_ukp_fi][:, 4:6], sl=self.loc_ukp_fi)
            ck_same = (((knp_uv[:, 0] - self.loc_ukp_uv0) / self.loc_ukp_sig).square().sum(-1) + 1e-6).sqrt() + (((knp_uv[:, 1] - self.loc_ukp_uv1) / self.loc_ukp_sig).square().sum(-1) + 1e-6).sqrt()
            ck_swap = (((knp_uv[:, 1] - self.loc_ukp_uv0) / self.loc_ukp_sig).square().sum(-1) + 1e-6).sqrt() + (((knp_uv[:, 0] - self.loc_ukp_uv1) / self.loc_ukp_sig).square().sum(-1) + 1e-6).sqrt()
            div_ukp = max(float(len(self.loc_ukp_fi)), 16.0)
            loss_src = loss_src + (torch.minimum(ck_same, ck_swap).sum() / div_ukp) * 1.40

        if self.loc_urs_fi is not None:
            errs_lr = []
            for f_u in (0, 1):
                bt_u = st["B_tail"][self.loc_urs_fi, f_u]
                bf_u = st["B_front"][self.loc_urs_fi, f_u]
                bp_u = st["B_pick"][self.loc_urs_fi, f_u]
                u_blu = (bf_u - bt_u) / torch.linalg.vector_norm(bf_u - bt_u, dim=-1, keepdim=True).clamp_min(1e-4)
                bt_fu = bt_u - 0.018 * u_blu
                uv_blu = self._proj_midpoint(torch.stack([bt_fu, bp_u], dim=1), sl=self.loc_urs_fi)
                a_u, b_u = uv_blu[:, 0], uv_blu[:, 1]
                ab_u = b_u - a_u
                ab_ul2 = ab_u.square().sum(-1, keepdim=True).clamp_min(1.0)
                e_f = torch.zeros(len(self.loc_urs_fi), device=self.device)
                for p_uo in (self.loc_urs_p0, self.loc_urs_p1):
                    t_uo = (((p_uo - a_u) * ab_u).sum(-1, keepdim=True) / ab_ul2).clamp(0.0, 1.0)
                    near_uo = a_u + t_uo * ab_u
                    e_f = e_f + charbonnier((p_uo - near_uo) / self.loc_urs_sig, 2.4).sum(-1)
                errs_lr.append(e_f)
            loss_src = loss_src + torch.minimum(errs_lr[0], errs_lr[1]).mean() * 1.60

        if self.loc_lrb_fi is not None:
            ext3d = (
                st["O_sk"][self.loc_lrb_fi, :, None]
                + torch.einsum("nfij,fkj->nfki", st["R_sk"][self.loc_lrb_fi], self.skate_ext_local_t)
            ).flatten(1, 2)
            uv_ext = self._proj_midpoint(ext3d, sl=self.loc_lrb_fi)
            pred_lrb = torch.stack([
                uv_ext[:, :, 0].amin(dim=1),
                uv_ext[:, :, 0].amax(dim=1),
                uv_ext[:, :, 1].amax(dim=1),
            ], dim=1)
            loss_src = loss_src + charbonnier((pred_lrb - self.loc_lrb_box) / self.loc_lrb_sig, 2.4).sum(-1).mean() * 2.40

        if self.loc_ltp_fi is not None:
            ext3d_t = (
                st["O_sk"][self.loc_ltp_fi, :, None]
                + torch.einsum("nfij,fkj->nfki", st["R_sk"][self.loc_ltp_fi], self.skate_ext_local_t)
            ).flatten(1, 2)
            uv_ext_t = self._proj_midpoint(ext3d_t, sl=self.loc_ltp_fi)
            k_low = uv_ext_t[:, :, 1].argmax(dim=1)
            uv_low = uv_ext_t[torch.arange(len(k_low), device=self.device), k_low]
            loss_src = loss_src + charbonnier((uv_low - self.loc_ltp_uv) / self.loc_ltp_sig, 2.4).sum(-1).mean() * 2.40

        if self.loc_kb_fi is not None:
            kn2_uv = self._proj_midpoint(st["J"][self.loc_kb_fi][:, 4:6], sl=self.loc_kb_fi)
            u_lo_k = self.loc_kb_box[:, 0:1]
            u_hi_k = self.loc_kb_box[:, 1:2]
            v_mid_k = self.loc_kb_box[:, 2:3]
            du_kn = (u_lo_k - kn2_uv[:, :, 0]).clamp_min(0.0) + (kn2_uv[:, :, 0] - u_hi_k).clamp_min(0.0)
            dv_kn = (kn2_uv[:, :, 1] - v_mid_k).abs()
            loss_src = loss_src + (
                charbonnier(du_kn / self.loc_kb_sig[:, 0:1], 2.4).mean()
                + charbonnier(dv_kn / self.loc_kb_sig[:, 1:2], 2.4).mean()
            ) * 1.80

        if self.loc_rx_fi is not None:
            bt_x = st["B_tail"][self.loc_rx_fi, self.loc_rx_f]
            bf_x = st["B_front"][self.loc_rx_fi, self.loc_rx_f]
            bp_x = st["B_pick"][self.loc_rx_fi, self.loc_rx_f]
            u_blx = (bf_x - bt_x) / torch.linalg.vector_norm(bf_x - bt_x, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_fx = bt_x - 0.018 * u_blx
            uv_blx = self._proj_midpoint(torch.stack([bt_fx, bp_x], dim=1), sl=self.loc_rx_fi)
            u_min_x = uv_blx[:, :, 0].amin(dim=1, keepdim=True)
            u_max_x = uv_blx[:, :, 0].amax(dim=1, keepdim=True)
            obs_lo, obs_hi = self.loc_rx_span[:, 0:1], self.loc_rx_span[:, 1:2]
            err_two = torch.cat([u_min_x - obs_lo, u_max_x - obs_hi], dim=1)
            err_end = torch.cat([(obs_lo - 2.0 - u_min_x).clamp_min(0.0), (u_max_x - obs_hi - 2.0).clamp_min(0.0)], dim=1)
            err_rx = torch.where(self.loc_rx_endon > 0.5, err_end, err_two)
            loss_src = loss_src + charbonnier(err_rx / self.loc_rx_sig, 2.4).sum(-1).mean() * 2.00

        if self.loc_ts_fi is not None:
            bt_t = st["B_tail"][self.loc_ts_fi, self.loc_ts_f]
            bf_t = st["B_front"][self.loc_ts_fi, self.loc_ts_f]
            bp_t = st["B_pick"][self.loc_ts_fi, self.loc_ts_f]
            u_blt = (bf_t - bt_t) / torch.linalg.vector_norm(bf_t - bt_t, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_ft = bt_t - 0.018 * u_blt
            uv_blt = self._proj_midpoint(torch.stack([bt_ft, bp_t], dim=1), sl=self.loc_ts_fi)
            du_pred = uv_blt[:, 1, 0:1] - uv_blt[:, 0, 0:1]
            ts_pen = ((self.loc_ts_du - self.loc_ts_sgn * du_pred).clamp_min(0.0) / self.loc_ts_sig).square().mean()
            loss_src = loss_src + ts_pen * 1.80

        if self.loc_ls_fi is not None:
            pa_3d = st["J"][self.loc_ls_fi, self.loc_ls_ja]
            pb_3d = st["J"][self.loc_ls_fi, self.loc_ls_jb]
            uv_ls = self._proj_midpoint(torch.stack([pa_3d, pb_3d], dim=1), sl=self.loc_ls_fi)
            a_ls, b_ls = uv_ls[:, 0], uv_ls[:, 1]
            ab_ls = b_ls - a_ls
            ab_ls2 = ab_ls.square().sum(-1, keepdim=True).clamp_min(1.0)
            for p_lo in (self.loc_ls_p0, self.loc_ls_p1):
                t_lo = (((p_lo - a_ls) * ab_ls).sum(-1, keepdim=True) / ab_ls2).clamp(0.0, 1.0)
                near_lo = a_ls + t_lo * ab_ls
                loss_src = loss_src + charbonnier((p_lo - near_lo) / self.loc_ls_sig, 2.4).sum(-1).mean() * 1.40

        if self.loc_ufa_fi is not None:
            fa_errs = []
            for ja_f, jb_f in ((18, 20), (19, 21)):
                uv_fa = self._proj_midpoint(torch.stack([st["J"][self.loc_ufa_fi, ja_f], st["J"][self.loc_ufa_fi, jb_f]], dim=1), sl=self.loc_ufa_fi)
                a_fa, b_fa = uv_fa[:, 0], uv_fa[:, 1]
                ab_fa = b_fa - a_fa
                ab_fa2 = ab_fa.square().sum(-1, keepdim=True).clamp_min(1.0)
                e_fa = torch.zeros(len(self.loc_ufa_fi), device=self.device)
                for p_fo in (self.loc_ufa_p0, self.loc_ufa_p1):
                    t_fo = (((p_fo - a_fa) * ab_fa).sum(-1, keepdim=True) / ab_fa2).clamp(0.0, 1.0)
                    near_fo = a_fa + t_fo * ab_fa
                    e_fa = e_fa + charbonnier((p_fo - near_fo) / self.loc_ufa_sig, 2.4).sum(-1)
                fa_errs.append(e_fa)
            loss_src = loss_src + torch.minimum(fa_errs[0], fa_errs[1]).mean() * 1.40

        if self.loc_lc_fi is not None:
            hip_3d = st["J"][self.loc_lc_fi, 1 + self.loc_lc_f]
            kn_3d = st["J"][self.loc_lc_fi, 4 + self.loc_lc_f]
            ak_3d = st["J"][self.loc_lc_fi, 7 + self.loc_lc_f]
            uv_hka = self._proj_midpoint(torch.stack([hip_3d, kn_3d, ak_3d], dim=1), sl=self.loc_lc_fi)
            ab_th = uv_hka[:, 1] - uv_hka[:, 0]
            t_th = (((self.loc_lc_uv - uv_hka[:, 0]) * ab_th).sum(-1, keepdim=True) / ab_th.square().sum(-1, keepdim=True).clamp_min(1.0)).clamp(0.0, 1.0)
            d_th = ((self.loc_lc_uv - (uv_hka[:, 0] + t_th * ab_th)) / self.loc_lc_sig).square().sum(-1)
            ab_sh = uv_hka[:, 2] - uv_hka[:, 1]
            t_sh = (((self.loc_lc_uv - uv_hka[:, 1]) * ab_sh).sum(-1, keepdim=True) / ab_sh.square().sum(-1, keepdim=True).clamp_min(1.0)).clamp(0.0, 1.0)
            d_sh = ((self.loc_lc_uv - (uv_hka[:, 1] + t_sh * ab_sh)) / self.loc_lc_sig).square().sum(-1)
            loss_src = loss_src + charbonnier((torch.minimum(d_th, d_sh) + 1e-6).sqrt(), 2.4).mean() * 1.65

        if self.loc_hly_fi is not None:
            wj_ly = 20 + self.loc_hly_h
            p_ly_p = st["J"][self.loc_hly_fi, wj_ly] + mv(st["R"][self.loc_hly_fi, wj_ly], self.palm_heel_local_t[self.loc_hly_h])
            p_ly_f = st["J"][self.loc_hly_fi, wj_ly] + mv(st["R"][self.loc_hly_fi, wj_ly], self.fingertip_local_t[self.loc_hly_fi, self.loc_hly_h])
            uv_ly = self._proj_midpoint(torch.stack([p_ly_p, p_ly_f], dim=1), sl=self.loc_hly_fi)
            v_bot_pred = uv_ly[:, :, 1].amax(dim=1, keepdim=True) + 3.5
            loss_src = loss_src + charbonnier((v_bot_pred - self.loc_hly_y) / self.loc_hly_sig, 2.4).mean() * 2.20

        if self.spin_grasp_cfgs:
            grasp_pen = torch.zeros((), device=self.device)

            def _pt_to_segs_dist(pt_w: torch.Tensor, segs_w: torch.Tensor) -> torch.Tensor:
                ab_g = segs_w[:, :, 1] - segs_w[:, :, 0]
                t_g = (((pt_w[:, None, :] - segs_w[:, :, 0]) * ab_g).sum(-1, keepdim=True) / ab_g.square().sum(-1, keepdim=True).clamp_min(1e-6)).clamp(0.0, 1.0)
                near_g = segs_w[:, :, 0] + t_g * ab_g
                return torch.linalg.vector_norm(pt_w[:, None, :] - near_g, dim=-1)  # (N_s, K)

            for gr_d in self.spin_grasp_cfgs:
                f_g, hm, tol_g = gr_d["f_id"], gr_d["h_mode"], gr_d["tol_m"]
                for state_d, idx_g, w_g in ((st, gr_d["idx_exp"], 1.0), (mid, gr_d["idx_mid"], 0.75)):
                    if len(idx_g) == 0:
                        continue
                    segs_w = state_d["O_sk"][idx_g, f_g][:, None, None, :] + torch.einsum(
                        "nij,kej->nkei", state_d["R_sk"][idx_g, f_g], gr_d["segs_loc_t"]
                    )  # (N_s, K, 2, 3)
                    p_hL = state_d["J"][idx_g, 20] + mv(state_d["R"][idx_g, 20], self.hand_grip_off_t[0][None])
                    p_hR = state_d["J"][idx_g, 21] + mv(state_d["R"][idx_g, 21], self.hand_grip_off_t[1][None])
                    dL_k = _pt_to_segs_dist(p_hL, segs_w)
                    dR_k = _pt_to_segs_dist(p_hR, segs_w)
                    dL = dL_k.amin(dim=-1)
                    dR = dR_k.amin(dim=-1)
                    if hm == "left":
                        e_gr = ((dL - tol_g).clamp_min(0.0) * 100.0 / 1.05).square()
                    elif hm == "right":
                        e_gr = ((dR - tol_g).clamp_min(0.0) * 100.0 / 1.05).square()
                    elif hm == "both":
                        if gr_d["split_ends"]:
                            c_01 = ((dL_k[:, 0] - tol_g).clamp_min(0.0) * 100.0 / 1.1).square() + ((dR_k[:, 1] - tol_g).clamp_min(0.0) * 100.0 / 1.1).square()
                            c_10 = ((dL_k[:, 1] - tol_g).clamp_min(0.0) * 100.0 / 1.1).square() + ((dR_k[:, 0] - tol_g).clamp_min(0.0) * 100.0 / 1.1).square()
                            e_gr = torch.minimum(c_01, c_10)
                        else:
                            e_gr = ((dL - tol_g).clamp_min(0.0) * 100.0 / 1.1).square() + ((dR - tol_g).clamp_min(0.0) * 100.0 / 1.1).square()
                    else:
                        e_gr = ((torch.minimum(dL, dR) - tol_g).clamp_min(0.0) * 100.0 / 1.05).square()
                    grasp_pen = grasp_pen + w_g * e_gr.mean() * 5.20
            loss_src = loss_src + grasp_pen

        # 4. Window-Normalized Hard Ice Floor (both O_sk AND J_fk so post-IK mesh never dips below ice!) + Ground Contact
        cp = self.contact_prob
        on_foot = cp @ self.bits_t
        kd_w = self.knee_down_t
        any_kd = kd_w.amax(dim=-1)
        # Note: left skate CAN remain grounded (e.g. heel slide in front) while right knee is on ice (kd_w[:, 1] == 1, kd_w[:, 0] == 0)!
        ground_w = on_foot.pow(1.35) * (1.0 - kd_w) * (1.0 - self.side_boot_t) * self.ground_keep_2d_t
        flat_frac = (1.0 - self.heel_lift_gate - self.toe_lift_gate).clamp_min(0.0)
        flat_w = ground_w * flat_frac * h_exp[:, None]
        tip_w = ground_w * self.heel_lift_gate * h_exp[:, None]
        heel_w = ground_w * self.toe_lift_gate * h_exp[:, None]

        mid_flat_w = torch.minimum(flat_w[:-1], flat_w[1:]) * h_mid[:, None]
        mid_heel_w = torch.minimum(heel_w[:-1], heel_w[1:]) * h_mid[:, None]
        mid_kd_w = torch.minimum(kd_w[:-1], kd_w[1:]) * h_mid[:, None]

        z_fk_low = (ank_fk_pos[:, :, 2:3] + torch.einsum("nfj,fsj->nfs", ank_fk_R[:, :, 2, :], self.steel_hull_t)).amin(dim=-1)
        z_fk_boot = (ank_fk_pos[:, :, 2:3] + torch.einsum("nfj,fvj->nfv", ank_fk_R[:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
        ank_fk_mid_pos, ank_fk_mid_R = mid["J"][:, [7, 8]], mid["R"][:, [7, 8]]
        z_fk_mid_low = (ank_fk_mid_pos[:, :, 2:3] + torch.einsum("nfj,fsj->nfs", ank_fk_mid_R[:, :, 2, :], self.steel_hull_t)).amin(dim=-1)
        z_fk_mid_boot = (ank_fk_mid_pos[:, :, 2:3] + torch.einsum("nfj,fvj->nfv", ank_fk_mid_R[:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
        z_boot_exp = (st["O_sk"][:, :, 2:3] + torch.einsum("nfj,fvj->nfv", st["R_sk"][:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
        z_boot_mid = (mid["O_sk"][:, :, 2:3] + torch.einsum("nfj,fvj->nfv", mid["R_sk"][:, :, 2, :], self.boot_hull_t)).amin(dim=-1)

        palm_exp_all = st["J"][:, [20, 21]] + torch.einsum("nhij,hj->nhi", st["R"][:, [20, 21]], self.palm_heel_local_t)
        ftip_exp_all = st["J"][:, [20, 21]] + torch.einsum("nhij,nhj->nhi", st["R"][:, [20, 21]], self.fingertip_local_t)
        palm_mid_all = mid["J"][:, [20, 21]] + torch.einsum("nhij,hj->nhi", mid["R"][:, [20, 21]], self.palm_heel_local_t)
        ftip_mid_all = mid["J"][:, [20, 21]] + torch.einsum("nhij,nhj->nhi", mid["R"][:, [20, 21]], self.fingertip_mid_local_t)
        f5_exp_z = st["J"][:, 20:22, None, 2] + torch.einsum("nhj,nhfj->nhf", st["R"][:, 20:22, 2, :], self.finger5_local_t)
        f5_mid_z = mid["J"][:, 20:22, None, 2] + torch.einsum("nhj,nhfj->nhf", mid["R"][:, 20:22, 2, :], self.finger5_mid_local_t)
        f5_pen_e = ((0.008 - f5_exp_z) * 100.0).clamp_min(0.0)
        f5_pen_m = ((0.008 - f5_mid_z) * 100.0).clamp_min(0.0)

        st_pen_e = ((0.0005 - st["z_low"]) * 100.0).clamp_min(0.0)
        fk_pen_e = ((0.0005 - z_fk_low) * 100.0).clamp_min(0.0)
        st_pen_m = ((0.0010 - mid["z_low"]) * 100.0).clamp_min(0.0)
        fk_pen_m = ((0.0010 - z_fk_mid_low) * 100.0).clamp_min(0.0)
        bt_pen_e = (-z_boot_exp * 100.0).clamp_min(0.0)
        fk_bt_e = (-z_fk_boot * 100.0).clamp_min(0.0)
        bt_pen_m = (-z_boot_mid * 100.0).clamp_min(0.0)
        fk_bt_m = (-z_fk_mid_boot * 100.0).clamp_min(0.0)
        norm_ice_div = max(float(n_act.item()) / 320.0, 1.0)
        bt_act_e = self.active_exp_t[:, None] * (1.0 - self.side_boot_t)
        bt_act_m = self.active_mid_t[:, None] * (1.0 - torch.maximum(self.side_boot_t[:-1], self.side_boot_t[1:]))
        st_act_e = self.active_exp_t[:, None]
        st_act_m = self.active_mid_t[:, None]
        loss_ice_pen = (
            ((st_pen_e.square().sum(-1) * h_exp).sum() / n_act)
            + ((fk_pen_e.square().sum(-1) * h_exp).sum() / n_act)
            + ((st_pen_m.square().sum(-1) * h_mid).sum() / n_act_mid)
            + ((fk_pen_m.square().sum(-1) * h_mid).sum() / n_act_mid)
            + ((bt_pen_e.square().sum(-1) * h_exp).sum() / n_act)
            + ((fk_bt_e.square().sum(-1) * h_exp).sum() / n_act)
            + ((bt_pen_m.square().sum(-1) * h_mid).sum() / n_act_mid)
            + ((fk_bt_m.square().sum(-1) * h_mid).sum() / n_act_mid)
            + (
                ((((bt_pen_e - 0.10).clamp(0.0, 1.4).square() + (fk_bt_e - 0.10).clamp(0.0, 1.4).square()) * bt_act_e).sum() * 2.2)
                + ((((bt_pen_m - 0.10).clamp(0.0, 1.4).square() + (fk_bt_m - 0.10).clamp(0.0, 1.4).square()) * bt_act_m).sum() * 2.2)
                + ((((st_pen_e - 0.15).clamp(0.0, 1.2).square() + (fk_pen_e - 0.15).clamp(0.0, 1.2).square()) * st_act_e).sum() * 2.0)
                + ((((st_pen_m - 0.15).clamp(0.0, 1.2).square() + (fk_pen_m - 0.15).clamp(0.0, 1.2).square()) * st_act_m).sum() * 2.0)
            ) / norm_ice_div
            + (((((0.050 + 0.015 * (1.0 - kd_w) - st["J"][:, [4, 5], 2]).clamp_min(0.0) * 100.0).square().sum(-1)) * h_exp).sum() / n_act)
            + (((((0.050 + 0.015 * (1.0 - torch.maximum(kd_w[:-1], kd_w[1:])) - mid["J"][:, [4, 5], 2]).clamp_min(0.0) * 100.0).square().sum(-1)) * h_mid).sum() / n_act_mid)
            + ((((0.008 - palm_exp_all[:, :, 2]).clamp_min(0.0) * 100.0).square().sum(-1) * h_exp).sum() / n_act)
            + ((((0.006 - ftip_exp_all[:, :, 2]).clamp_min(0.0) * 100.0).square().sum(-1) * h_exp).sum() / n_act)
            + ((((0.008 - palm_mid_all[:, :, 2]).clamp_min(0.0) * 100.0).square().sum(-1) * h_mid).sum() / n_act_mid)
            + ((((0.006 - ftip_mid_all[:, :, 2]).clamp_min(0.0) * 100.0).square().sum(-1) * h_mid).sum() / n_act_mid)
            + ((f5_pen_e.square().sum(dim=(-1, -2)) * h_exp).sum() / n_act)
            + ((f5_pen_m.square().sum(dim=(-1, -2)) * h_mid).sum() / n_act_mid)
            + (
                ((f5_pen_e.clamp(0.0, 2.5).square().sum(dim=(-1, -2)) * self.active_exp_t).sum() * 1.8)
                + ((f5_pen_m.clamp(0.0, 2.5).square().sum(dim=(-1, -2)) * self.active_mid_t).sum() * 1.8)
            ) / norm_ice_div
        )

        z_tgt_e_cm = self.soft_ground_target_cm_t[:, None, None]
        z_tgt_m_cm = self.soft_ground_target_mid_cm_t[:, None, None]
        z_gliding_exp_cm = (st["blade_pts"][:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0 - z_tgt_e_cm
        z_gliding_mid_cm = (mid["blade_pts"][:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0 - z_tgt_m_cm
        dz_pitch_exp_cm = z_gliding_exp_cm[:, :, 2] - z_gliding_exp_cm[:, :, 0]
        dz_pitch_mid_cm = z_gliding_mid_cm[:, :, 2] - z_gliding_mid_cm[:, :, 0]
        pitch_tol_exp = torch.where(self.spin_zone_t[:, None] > 0.5, 0.65, 0.28)
        pitch_tol_mid = torch.maximum(pitch_tol_exp[:-1], pitch_tol_exp[1:])

        w_sg_e = self.soft_ground_w_t[:, None]
        w_sg_m = 0.5 * (w_sg_e[:-1] + w_sg_e[1:])
        tol_sg_e = self.soft_ground_tol_cm_t[:, None]
        tol_sg_m = 0.5 * (tol_sg_e[:-1] + tol_sg_e[1:])

        vert_tol_exp = pitch_tol_exp + w_sg_e * (tol_sg_e - pitch_tol_exp)
        vert_tol_mid = pitch_tol_mid + w_sg_m * (tol_sg_m - pitch_tol_mid)
        touch_tol_exp = 0.18 + w_sg_e * (tol_sg_e - 0.18)
        touch_tol_mid = 0.20 + w_sg_m * (tol_sg_m - 0.20)

        z_mean_exp_cm = z_gliding_exp_cm.mean(dim=-1, keepdim=True)
        z_mean_mid_cm = z_gliding_mid_cm.mean(dim=-1, keepdim=True)
        z_level_exp_cm = z_gliding_exp_cm - z_mean_exp_cm
        z_level_mid_cm = z_gliding_mid_cm - z_mean_mid_cm

        z_tgt_e_m = self.soft_ground_target_cm_t[:, None] * 0.01
        z_tgt_m_m = self.soft_ground_target_mid_cm_t[:, None] * 0.01
        strict_flat_e = (w_sg_e < 0.5).float()
        strict_flat_m = (w_sg_m < 0.5).float()

        t_sk_e = (st["z_low"] - z_tgt_e_m - 0.0018).clamp_min(0.0) * 100.0 / touch_tol_exp
        t_fk_e = (z_fk_low - z_tgt_e_m - 0.0018).clamp_min(0.0) * 100.0 / touch_tol_exp
        t_sk_m = (mid["z_low"] - z_tgt_m_m - 0.0020).clamp_min(0.0) * 100.0 / touch_tol_mid
        t_fk_m = (z_fk_mid_low - z_tgt_m_m - 0.0020).clamp_min(0.0) * 100.0 / touch_tol_mid
        z_touch_exp = torch.where(strict_flat_e > 0.5, t_sk_e.square() + t_fk_e.square(), charbonnier(t_sk_e, 2.8) + charbonnier(t_fk_e, 2.8))
        z_touch_mid = torch.where(strict_flat_m > 0.5, t_sk_m.square() + t_fk_m.square(), charbonnier(t_sk_m, 2.8) + charbonnier(t_fk_m, 2.8))
        touch_w_exp = ground_w * h_exp[:, None]
        touch_w_mid = torch.minimum(ground_w[:-1], ground_w[1:]) * h_mid[:, None]

        # Quadratic minimum-skate support guard: at least one skate stays locked to the ice whenever grounded!
        any_foot_w_e = on_foot.amax(dim=-1) * (1.0 - any_kd) * (1.0 - self.side_boot_t.amax(dim=-1)) * h_exp
        any_foot_w_m = torch.minimum(any_foot_w_e[:-1], any_foot_w_e[1:]) * h_mid
        min_z_touch_e = ((st["z_low"].amin(dim=-1) - self.soft_ground_target_cm_t * 0.01 - 0.0018).clamp_min(0.0) * 100.0 / touch_tol_exp[:, 0]).square()
        min_z_touch_m = ((mid["z_low"].amin(dim=-1) - self.soft_ground_target_mid_cm_t * 0.01 - 0.0020).clamp_min(0.0) * 100.0 / touch_tol_mid[:, 0]).square()

        flat_term_e = torch.where(
            strict_flat_e > 0.5,
            (z_mean_exp_cm.squeeze(-1) / vert_tol_exp).square()
            + (z_level_exp_cm / pitch_tol_exp[:, :, None]).square().mean(dim=-1)
            + 0.65 * (dz_pitch_exp_cm / pitch_tol_exp).square(),
            charbonnier(z_mean_exp_cm.squeeze(-1) / vert_tol_exp, 2.5)
            + charbonnier(z_level_exp_cm / pitch_tol_exp[:, :, None], 2.2).mean(dim=-1)
            + 0.65 * charbonnier(dz_pitch_exp_cm / pitch_tol_exp, 2.2),
        )
        flat_term_m = torch.where(
            strict_flat_m > 0.5,
            (z_mean_mid_cm.squeeze(-1) / vert_tol_mid).square()
            + (z_level_mid_cm / pitch_tol_mid[:, :, None]).square().mean(dim=-1)
            + 0.65 * (dz_pitch_mid_cm / pitch_tol_mid).square(),
            charbonnier(z_mean_mid_cm.squeeze(-1) / vert_tol_mid, 2.5)
            + charbonnier(z_level_mid_cm / pitch_tol_mid[:, :, None], 2.2).mean(dim=-1)
            + 0.65 * charbonnier(dz_pitch_mid_cm / pitch_tol_mid, 2.2),
        )

        loss_flat_blade = (
            mean_weighted(flat_term_e, flat_w)
            + mean_weighted(flat_term_m, mid_flat_w)
            + mean_weighted(z_touch_exp, touch_w_exp) * 1.05
            + mean_weighted(z_touch_mid, touch_w_mid) * 1.05
            + mean_weighted(min_z_touch_e, any_foot_w_e) * 0.85
            + mean_weighted(min_z_touch_m, any_foot_w_m) * 0.85
        )
        z_tip_cm = torch.minimum(st["B_front"][:, :, 2], st["B_pick"][:, :, 2]) * 100.0
        loss_tip_ground = mean_weighted((z_tip_cm / 0.35).square(), tip_w + 0.6 * self.toe_pick_w_t * (1.0 - kd_w) * h_exp[:, None])

        # For upturned heel slide (heel_w > 0), rest the rear runner tail within [2, 26] mm rocker clearance on the ice
        u_bl_all = (st["B_front"] - st["B_tail"]) / torch.linalg.vector_norm(st["B_front"] - st["B_tail"], dim=-1, keepdim=True).clamp_min(1e-4)
        btail_full_exp = st["B_tail"] - 0.018 * u_bl_all
        u_bl_mid = (mid["B_front"] - mid["B_tail"]) / torch.linalg.vector_norm(mid["B_front"] - mid["B_tail"], dim=-1, keepdim=True).clamp_min(1e-4)
        btail_full_mid = mid["B_tail"] - 0.018 * u_bl_mid
        zt_e = torch.minimum(st["B_tail"][:, :, 2], btail_full_exp[:, :, 2])
        zt_m = torch.minimum(mid["B_tail"][:, :, 2], btail_full_mid[:, :, 2])
        z_heel_exp_cm = ((0.002 - zt_e).clamp_min(0.0) + (zt_e - 0.026).clamp_min(0.0)) * 100.0
        z_heel_mid_cm = ((0.002 - zt_m).clamp_min(0.0) + (zt_m - 0.026).clamp_min(0.0)) * 100.0
        loss_heel_ground = (
            mean_weighted((z_heel_exp_cm / 0.30).square(), heel_w)
            + mean_weighted((z_heel_mid_cm / 0.30).square(), mid_heel_w)
        )
        # Side-lying boot rests gently near ice (0.2 - 1.2 cm)
        loss_side_boot = mean_weighted(((z_boot_exp - 0.006) * 100.0 / 0.65).square(), self.side_boot_t * h_exp[:, None])
        loss_knee_ground = (
            mean_weighted(((st["J"][:, [4, 5], 2] - 0.052) * 100.0 / 0.80).square(), kd_w.pow(1.5) * h_exp[:, None])
            + mean_weighted(((mid["J"][:, [4, 5], 2] - 0.052) * 100.0 / 0.80).square(), mid_kd_w.pow(1.5))
        )
        loss_ground = loss_flat_blade + loss_tip_ground + loss_heel_ground + loss_side_boot + loss_knee_ground

        if self.palm_support_t is not None:
            pL = st["J"][:, 20] + mv(st["R"][:, 20], self.palm_contact_off_t[:, 0])
            pR = st["J"][:, 21] + mv(st["R"][:, 21], self.palm_contact_off_t[:, 1])
            z_palms = torch.stack([pL[:, 2], pR[:, 2]], dim=-1)
            loss_ground = loss_ground + mean_weighted(((z_palms - 0.016) * 100.0 / 1.1).square(), self.palm_support_t * h_exp[:, None])
            if self.flat_hand_support_t is not None:
                fh_w = self.flat_hand_support_t * h_exp[:, None]
                loss_ground = loss_ground + (
                    mean_weighted(((palm_exp_all[:, :, 2] - 0.018) * 100.0 / 0.85).square(), fh_w)
                    + mean_weighted(((ftip_exp_all[:, :, 2] - 0.012) * 100.0 / 0.75).square(), fh_w)
                )

        # 5. Velocity, Non-Holonomic Carving & SI Dynamics inside active window
        dt_sp2 = self.dt_phys_span2_t[:, None, None]
        dt_1f = self.dt_phys_1f_t
        dt_mid = self.dt_phys_mid_t
        v_pick = (st["B_pick"][2:] - st["B_pick"][:-2]) / dt_sp2
        v_bmid = (st["B_mid"][2:] - st["B_mid"][:-2]) / dt_sp2
        v_btail = (btail_full_exp[2:] - btail_full_exp[:-2]) / dt_sp2
        v_knee = (st["J"][2:, [4, 5]] - st["J"][:-2, [4, 5]]) / dt_sp2
        d2_act = self.valid_d2_t * self.halo_d2_t

        loss_toepick_pivot = mean_weighted(
            charbonnier(v_pick[:, :, :2] / 0.14, 1.8).sum(-1),
            self.toe_pick_w_t[1:-1] * (1.0 - kd_w[1:-1]) * d2_act[:, None],
        )
        if self.standing_lock.any():
            loss_toepick_pivot = loss_toepick_pivot + mean_weighted(
                charbonnier(v_bmid[:, :, :2] / 0.06, 1.5).sum(-1),
                self.standing_d2_w_t[:, None] * ground_w[1:-1] * d2_act[:, None],
            ) * 1.8

        vz_tol_flat = 0.14 - 0.085 * self.soft_ground_w_t[1:-1, None] - 0.015 * self.soft_ground_has_tgt_t[1:-1, None]
        loss_vz = (
            mean_weighted(charbonnier((v_bmid[:, :, 2] - self.soft_ground_target_vz_t[:, None]) / vz_tol_flat, 1.5), flat_w[1:-1] * d2_act[:, None])
            + 0.6 * mean_weighted(charbonnier(v_btail[:, :, 2] / 0.14, 1.5), heel_w[1:-1] * d2_act[:, None])
            + 0.6 * mean_weighted(charbonnier(v_knee[:, :, 2] / 0.14, 1.5), kd_w[1:-1] * d2_act[:, None])
        )

        chord_xy = st["B_front"][1:-1, :, :2] - st["B_tail"][1:-1, :, :2]
        chord_norm = torch.linalg.vector_norm(chord_xy, dim=-1)
        h_unit = chord_xy / chord_norm.clamp_min(0.05)[..., None]
        n_perp = torch.stack([-h_unit[:, :, 1], h_unit[:, :, 0]], dim=-1)
        v_xy = v_bmid[:, :, :2]
        speed_xy = torch.linalg.vector_norm(v_xy, dim=-1)
        v_perp = (v_xy * n_perp).sum(dim=-1)
        v_bmid_1f_xy = (st["B_mid"][1:, :, :2] - st["B_mid"][:-1, :, :2]) / dt_1f[:, None, None]
        a_sk_xy = torch.linalg.vector_norm(
            (v_bmid_1f_xy[1:] - v_bmid_1f_xy[:-1]) / dt_mid[:, None, None],
            dim=-1,
        )
        skid_relax = 1.0 / (1.0 + (a_sk_xy / 5.5).square())
        moving_mask = ((speed_xy - 0.85) / 0.65).clamp(0.0, 1.0)
        glide_w = (
            flat_w[1:-1]
            * self.pivot_relax_t[1:-1]
            * skid_relax
            * (1.0 - self.toe_pick_w_t[1:-1])
            * (1.0 - self.spin_zone_t[1:-1, None])
            * moving_mask
            * (chord_norm > 0.10).float()
            * d2_act[:, None]
        )
        loss_glide = mean_weighted(charbonnier(v_perp / 0.11, 1.8), glide_w)

        com = st["com"]
        P_pos = st["P"]
        O_pos = st["O_sk"]
        v_com_1f = (com[1:] - com[:-1]) / dt_1f[:, None]
        v_P_1f = (P_pos[1:] - P_pos[:-1]) / dt_1f[:, None]
        acc_com = (v_com_1f[1:] - v_com_1f[:-1]) / dt_mid[:, None]
        acc_P = (v_P_1f[1:] - v_P_1f[:-1]) / dt_mid[:, None]
        a_xy_norm = torch.linalg.vector_norm(acc_com[:, :2], dim=-1)
        a_P_xy_norm = torch.linalg.vector_norm(acc_P[:, :2], dim=-1)
        on_ice_any = (1.0 - cp[1:-1, 0] + any_kd[1:-1]).clamp(0.0, 1.0)
        gw_acc = self.grounded_acc_w_t * on_ice_any * self.halo_d2_t
        hw_acc = self.horiz_acc_w_t * on_ice_any * self.halo_d2_t
        loss_com_acc = (
            mean_weighted(
                (acc_com[:, :2] / 5.5).square().sum(-1)
                + 6.0 * ((a_xy_norm - 9.0).clamp_min(0.0) / 1.8).square()
                + 4.0 * ((a_P_xy_norm - 11.5).clamp_min(0.0) / 2.0).square(),
                hw_acc,
            )
            + mean_weighted((acc_com[:, 2] / 3.4).square(), gw_acc)
            + mean_weighted(
                ((acc_com[:, 2].abs() - 36.0).clamp_min(0.0) / 4.0).square()
                + ((acc_P[:, 2].abs() - 42.0).clamp_min(0.0) / 4.5).square(),
                self.impulse_d2_w_t * self.halo_d2_t,
            )
        )

        w_sup_bl = on_foot[1:-1] * (1.0 - kd_w[1:-1]) * (1.0 - self.side_boot_t[1:-1])
        w_sup_kn = kd_w[1:-1]
        w_sup_sum = (w_sup_bl + w_sup_kn).sum(dim=-1, keepdim=True)
        c_sup_xy = (
            (st["B_mid"][1:-1, :, :2] * w_sup_bl[:, :, None]).sum(dim=1)
            + (st["J"][1:-1, [4, 5], :2] * w_sup_kn[:, :, None]).sum(dim=1)
        ) / w_sup_sum.clamp_min(0.10)
        has_hi_mid = (self.palm_support_t[1:-1].amax(dim=-1) > 0.1).float() if self.palm_support_t is not None else torch.zeros_like(any_kd[1:-1])
        low_posture_mid = torch.maximum(any_kd[1:-1], torch.maximum(has_hi_mid, self.deep_edge_mid_w_t))
        z_com_mid = torch.where(low_posture_mid > 0.1, com[1:-1, 2].clamp_min(0.26), com[1:-1, 2].clamp_min(0.45))
        a_lean_xy = GRAVITY_M_S2 * (com[1:-1, :2] - c_sup_xy) / z_com_mid[:, None]
        lean_w = gw_acc * (w_sup_sum[:, 0] > 0.55).float() * (1.0 - 0.75 * low_posture_mid)
        loss_balance = mean_weighted(charbonnier((acc_com[:, :2] - a_lean_xy) / 2.4, 1.6).sum(-1), lean_w)

        dt3 = 3.0 * DT_S
        jerk_com = (com[6:] - 3.0 * com[4:-2] + 3.0 * com[2:-4] - com[:-6]) / (dt3 ** 3)
        jerk_P = (P_pos[6:] - 3.0 * P_pos[4:-2] + 3.0 * P_pos[2:-4] - P_pos[:-6]) / (dt3 ** 3)
        jerk_sk = (O_pos[6:] - 3.0 * O_pos[4:-2] + 3.0 * O_pos[2:-4] - O_pos[:-6]) / (dt3 ** 3)
        v_sk_1f = (O_pos[1:] - O_pos[:-1]) / dt_1f[:, None, None]
        acc_sk_1f = (v_sk_1f[1:] - v_sk_1f[:-1]) / dt_mid[:, None, None]
        s3_h_w = self.stride3_horiz_jerk_w_t * self.halo_s3_t
        s3_w = self.stride3_jerk_w_t * self.halo_s3_t
        loss_si_jerk = (
            mean_weighted((jerk_com[:, :2] / 19.0).square().sum(-1) + (jerk_P[:, :2] / 24.0).square().sum(-1), s3_h_w)
            + mean_weighted((jerk_com[:, 2] / 22.0).square() + (jerk_P[:, 2] / 26.0).square(), s3_w)
            + mean_weighted((jerk_sk / 48.0).square().sum((-1, -2)), s3_w)
            + mean_weighted((acc_sk_1f / 11.5).square().sum((-1, -2)), d2_act * self.non_acro_d2_t) * 0.55
        )
        cut_d3_w = self.cut_d3_w_t * self.halo_d3_t
        if float(cut_d3_w.sum().item()) > 1e-6:
            jerk_com_1f = (com[3:] - 3.0 * com[2:-1] + 3.0 * com[1:-2] - com[:-3]) / (DT_S ** 3)
            jerk_P_1f = (P_pos[3:] - 3.0 * P_pos[2:-1] + 3.0 * P_pos[1:-2] - P_pos[:-3]) / (DT_S ** 3)
            jerk_sk_1f = (O_pos[3:] - 3.0 * O_pos[2:-1] + 3.0 * O_pos[1:-2] - O_pos[:-3]) / (DT_S ** 3)
            loss_si_jerk = loss_si_jerk + mean_weighted(
                (jerk_com_1f[:, :2] / 38.0).square().sum(-1)
                + (jerk_P_1f[:, :2] / 46.0).square().sum(-1)
                + (jerk_sk_1f / 72.0).square().sum((-1, -2)),
                cut_d3_w,
            )

        # Airborne free-flight (only when truly airborne without hand/knee ice support!)
        has_hand_ice = (self.palm_support_t.amax(dim=-1) > 0.1).float() if self.palm_support_t is not None else 0.0
        air_w = cp[:, 0].square() * (1.0 - any_kd).square() * (1.0 - has_hand_ice)
        air_d2_w = air_w[1:-1] * d2_act
        g_vec = _t([0.0, 0.0, -GRAVITY_M_S2], device=self.device)
        thorax = st["J"][:, 9]
        v_thorax_1f = (thorax[1:] - thorax[:-1]) / dt_1f[:, None]
        acc_thorax = (v_thorax_1f[1:] - v_thorax_1f[:-1]) / dt_mid[:, None]
        fl_acc_sc = float(stage_cfg.get("flight_acc_scale", 1.1))
        loss_flight = mean_weighted(
            ((acc_com - g_vec) / fl_acc_sc).square().sum(-1)
            + ((acc_P - acc_com) / 7.5).square().sum(-1)
            + ((acc_thorax - acc_com) / 8.5).square().sum(-1),
            air_d2_w,
        )

        # Exact solid-boot + blade 3D volume non-interpenetration inside active window (both O_sk and FK ankles, exposures & midpoints!)
        def _solid_skate_pen(
            O_pair: torch.Tensor,
            R_pair: torch.Tensor,
            r_cam_hat: torch.Tensor | None = None,
            trans_alpha: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if len(O_pair) == 0:
                return torch.zeros((), device=self.device)
            mid_o = 0.5 * (O_pair[:, 0:1] + O_pair[:, 1:2])
            sL = (O_pair[:, 0, None] - mid_o) + torch.einsum("nij,kj->nki", R_pair[:, 0], self.skate_sph_L_t)
            sR = (O_pair[:, 1, None] - mid_o) + torch.einsum("nij,kj->nki", R_pair[:, 1], self.skate_sph_R_t)
            d_lr = self._cdist_cam_ray(sL, sR, r_cam_hat, trans_alpha)
            pen_cm = (self.skate_pair_rad_t[None] - d_lr).clamp_min(0.0) * 100.0
            frame_max = pen_cm.amax(dim=(-1, -2))
            norm_sk_div = max(float(len(O_pair)) / 360.0, 1.0)
            return (
                (frame_max.square() * 4.0 + pen_cm.square().sum(dim=(-1, -2)) * 0.25).mean()
                + (frame_max.square().amax() * 1.20 + (frame_max - 0.08).clamp_min(0.0).square().sum() * 4.50) / norm_sk_div
            )

        ie_h = self.idx_halo_exp_t
        im_h = self.idx_halo_mid_t
        with torch.no_grad():
            v_ray_e = 0.5 * (st["J"][ie_h, 4] + st["J"][ie_h, 5]) - self.cam_center_exp_t[ie_h]
            r_cam_e = v_ray_e / torch.linalg.vector_norm(v_ray_e, dim=-1, keepdim=True).clamp_min(0.25)
            v_ray_m = 0.5 * (mid["J"][im_h, 4] + mid["J"][im_h, 5]) - self.cam_center_mid_t[im_h]
            r_cam_m = v_ray_m / torch.linalg.vector_norm(v_ray_m, dim=-1, keepdim=True).clamp_min(0.25)
        alpha_e = self.trans_clr_alpha_exp_t[ie_h]
        alpha_m = self.trans_clr_alpha_mid_t[im_h]
        loss_clearance = (
            _solid_skate_pen(st["O_sk"][ie_h], st["R_sk"][ie_h], r_cam_e, alpha_e)
            + _solid_skate_pen(st["J"][ie_h][:, [7, 8]], st["R"][ie_h][:, [7, 8]], r_cam_e, alpha_e)
            + 0.75 * _solid_skate_pen(mid["O_sk"][im_h], mid["R_sk"][im_h], r_cam_m, alpha_m)
            + 0.75 * _solid_skate_pen(mid["J"][im_h][:, [7, 8]], mid["R"][im_h][:, [7, 8]], r_cam_m, alpha_m)
            + 0.65 * _solid_skate_pen(0.5 * (st["O_sk"][im_h] + st["O_sk"][im_h + 1]), mid["R_sk"][im_h])
            + 0.65 * _solid_skate_pen(0.5 * (st["J"][im_h][:, [7, 8]] + st["J"][im_h + 1][:, [7, 8]]), mid["R"][im_h][:, [7, 8]])
            + self._solid_leg_and_skate_pen(st["J"][ie_h], st["O_sk"][ie_h], st["R_sk"][ie_h], r_cam_e, alpha_e, st["R"][ie_h], self.arm_clr_exp_t)
            + 0.75 * self._solid_leg_and_skate_pen(mid["J"][im_h], mid["O_sk"][im_h], mid["R_sk"][im_h], r_cam_m, alpha_m, mid["R"][im_h], self.arm_clr_mid_t)
        )

        if self.free_leg_uncross_cfgs:
            uc_pen = torch.zeros((), device=self.device)
            for uc_d in self.free_leg_uncross_cfgs:
                for state_d, idx_s in ((st, uc_d["idx_exp"]), (mid, uc_d["idx_mid"])):
                    if len(idx_s) == 0:
                        continue
                    J_u = state_d["J"][idx_s]
                    R_u = state_d["R"][idx_s]
                    p_ant = torch.stack([R_u[:, 0, 0, 2], R_u[:, 0, 1, 2], torch.zeros_like(R_u[:, 0, 0, 2])], dim=-1)
                    p_ant = p_ant / torch.linalg.vector_norm(p_ant, dim=-1, keepdim=True).clamp_min(1e-5)
                    p_med = uc_d["med_sgn"] * torch.stack([-p_ant[:, 1], p_ant[:, 0], torch.zeros_like(p_ant[:, 0])], dim=-1)

                    d_ak = J_u[:, uc_d["ak_f"]] - J_u[:, uc_d["ak_s"]]
                    d_sh = 0.5 * (J_u[:, uc_d["kn_f"]] + J_u[:, uc_d["ak_f"]]) - 0.5 * (J_u[:, uc_d["kn_s"]] + J_u[:, uc_d["ak_s"]])
                    d_kn = J_u[:, uc_d["kn_f"]] - J_u[:, uc_d["kn_s"]]
                    lat_med = (d_ak * p_med).sum(dim=-1)
                    c_gate = torch.sigmoid((uc_d["clear_med_m"] - lat_med) / 0.045)

                    ant_ak = (d_ak * p_ant).sum(dim=-1)
                    ant_sh = (d_sh * p_ant).sum(dim=-1)
                    ant_kn = (d_kn * p_ant).sum(dim=-1)
                    m_a = uc_d["min_ant_m"]
                    uc_pen = uc_pen + (
                        (c_gate * ((m_a - ant_ak).clamp_min(0.0) * 100.0).square()).mean() * 2.8
                        + (c_gate * ((0.85 * m_a - ant_sh).clamp_min(0.0) * 100.0).square()).mean() * 2.6
                        + (c_gate * ((0.55 * m_a - ant_kn).clamp_min(0.0) * 100.0).square()).mean() * 2.0
                    )
            loss_clearance = loss_clearance + uc_pen

        if self.camera_depth_order_cfgs:
            dc_pen = torch.zeros((), device=self.device)
            for dc_d in self.camera_depth_order_cfgs:
                for state_d, idx_s, cam_c, w_s in (
                    (st, dc_d["idx_exp"], self.cam_center_exp_t, 1.0),
                    (mid, dc_d["idx_mid"], self.cam_center_mid_t, 0.75),
                ):
                    if len(idx_s) == 0:
                        continue
                    O_u = state_d["O_sk"][idx_s]
                    J_u = state_d["J"][idx_s]
                    with torch.no_grad():
                        vc_u = 0.5 * (O_u[:, 0] + O_u[:, 1]) - cam_c[idx_s]
                        r3_u = vc_u / torch.linalg.vector_norm(vc_u, dim=-1, keepdim=True).clamp_min(0.25)
                        rxy_u = vc_u[:, :2] / torch.linalg.vector_norm(vc_u[:, :2], dim=-1, keepdim=True).clamp_min(0.25)
                    d_sk_u = O_u[:, dc_d["f_bk"]] - O_u[:, dc_d["f_fr"]]
                    d_prp_u = torch.linalg.vector_norm(d_sk_u - (d_sk_u * r3_u).sum(-1, keepdim=True) * r3_u, dim=-1)
                    t_gt_u = torch.sigmoid((dc_d["clear_tr"] - d_prp_u) / 0.045)
                    sep_sk_u = (d_sk_u[:, :2] * rxy_u).sum(-1)
                    sep_ak_u = ((J_u[:, dc_d["ak_bk"], :2] - J_u[:, dc_d["ak_fr"], :2]) * rxy_u).sum(-1)
                    sh_bk_u = 0.5 * (J_u[:, 4 + dc_d["f_bk"], :2] + J_u[:, dc_d["ak_bk"], :2])
                    sh_fr_u = 0.5 * (J_u[:, 4 + dc_d["f_fr"], :2] + J_u[:, dc_d["ak_fr"], :2])
                    sep_sh_u = ((sh_bk_u - sh_fr_u) * rxy_u).sum(-1)
                    d_kn_u = J_u[:, 4 + dc_d["f_bk"]] - J_u[:, 4 + dc_d["f_fr"]]
                    d_prp_kn = torch.linalg.vector_norm(d_kn_u - (d_kn_u * r3_u).sum(-1, keepdim=True) * r3_u, dim=-1)
                    t_gt_kn = torch.sigmoid((dc_d["clear_tr"] - d_prp_kn) / 0.045)
                    sep_kn_u = (d_kn_u[:, :2] * rxy_u).sum(-1)
                    dc_pen = dc_pen + w_s * (
                        (
                            t_gt_u * (
                                ((dc_d["min_sep"] - sep_sk_u).clamp_min(0.0) * 100.0).square()
                                + ((dc_d["min_sep"] - sep_ak_u).clamp_min(0.0) * 100.0).square()
                                + ((0.78 * dc_d["min_sep"] - sep_sh_u).clamp_min(0.0) * 100.0).square() * 0.85
                            )
                            + t_gt_kn * ((0.65 * dc_d["min_sep"] - sep_kn_u).clamp_min(0.0) * 100.0).square() * 0.70
                        ).mean() * 3.4
                    )
            loss_clearance = loss_clearance + dc_pen

        # Anterior arm-on-chest & tapered 3D chest skin surface clearance (rotationally invariant wrt torso P, R_0..R_9!)
        if self.anterior_arm_cfgs:
            arm_pen = torch.zeros((), device=self.device)

            def _chest_skin_z(loc_xyz: torch.Tensor) -> torch.Tensor:
                lat_fac = (1.0 - (loc_xyz[:, 0] / 0.148).square()).clamp_min(1e-6).sqrt()
                return (0.026 + 0.062 * torch.sigmoid((0.085 - loc_xyz[:, 1]) / 0.028)) * lat_fac

            for ac in self.anterior_arm_cfgs:
                for state_d, idx_s in ((st, ac["idx_exp"]), (mid, ac["idx_mid"])):
                    if len(idx_s) == 0:
                        continue
                    # Do NOT detach j9 or r9: r9^T @ (jw - j9) depends ONLY on arm joints (14,17,19), zero grad on torso!
                    j9 = state_d["J"][idx_s, 9]
                    r9 = state_d["R"][idx_s, 9]
                    jw = state_d["J"][idx_s, ac["wri_j"]]
                    je = state_d["J"][idx_s, ac["elb_j"]]
                    jf = 0.5 * (jw + je)
                    jh = jw + 0.25 * (jw - je)

                    loc_w = torch.einsum("nji,nj->ni", r9, jw - j9)
                    loc_f = torch.einsum("nji,nj->ni", r9, jf - j9)
                    loc_h = torch.einsum("nji,nj->ni", r9, jh - j9)
                    loc_e = torch.einsum("nji,nj->ni", r9, je - j9)

                    c_min = ac["min_skin_clear_m"]
                    arm_pen = arm_pen + (
                        ((_chest_skin_z(loc_w) + c_min - loc_w[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 4.5
                        + ((_chest_skin_z(loc_f) + c_min - loc_f[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 4.5
                        + ((_chest_skin_z(loc_h) + c_min - loc_h[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 4.0
                        + ((ac["min_elbow_fwd_m"] - loc_e[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 3.0
                    )
                    if state_d is st:
                        h_ac = ac["h_id"]
                        p_ac_p = jw + mv(state_d["R"][idx_s, ac["wri_j"]], self.palm_heel_local_t[h_ac][None])
                        p_ac_f = jw + mv(state_d["R"][idx_s, ac["wri_j"]], self.fingertip_local_t[idx_s, h_ac])
                        loc_p_ac = torch.einsum("nji,nj->ni", r9, p_ac_p - j9)
                        loc_ft_ac = torch.einsum("nji,nj->ni", r9, p_ac_f - j9)
                        arm_pen = arm_pen + (
                            ((_chest_skin_z(loc_p_ac) + c_min - loc_p_ac[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 4.5
                            + ((_chest_skin_z(loc_ft_ac) + 0.75 * c_min - loc_ft_ac[:, 2]).clamp_min(0.0) * 100.0).square().mean() * 4.5
                        )
                if ac["idx_rest_exp"] is not None and len(ac["idx_rest_exp"]) > 0:
                    ir_e = ac["idx_rest_exp"]
                    loc_wr = torch.einsum("nji,nj->ni", st["R"][ir_e, 9], st["J"][ir_e, ac["wri_j"]] - st["J"][ir_e, 9])
                    z_max_r = _chest_skin_z(loc_wr) + ac["max_skin_clear_m"]
                    arm_pen = arm_pen + ((loc_wr[:, 2] - z_max_r).clamp_min(0.0) * 100.0).square().mean() * 2.8
            loss_clearance = loss_clearance + arm_pen

        # Inertial front-back split / kneel slide constant leg-line heading & collinear deceleration track
        if self.split_slide_cfgs:
            split_pen = torch.zeros((), device=self.device)
            for sc_d in self.split_slide_cfgs:
                ia = sc_d["idx_apply"]
                ir = sc_d["idx_ref"]
                ff, fr, kr = sc_d["f_front"], sc_d["f_rear"], sc_d["k_rear"]

                with torch.no_grad():
                    d_ss_r = st["O_sk"][ir, ff, :2] - st["O_sk"][ir, fr, :2]
                    u_ss_r = d_ss_r / torch.linalg.vector_norm(d_ss_r, dim=-1, keepdim=True).clamp_min(0.10)
                    ref_ss = u_ss_r.mean(dim=0, keepdim=True)
                    ref_ss = ref_ss / torch.linalg.vector_norm(ref_ss, dim=-1, keepdim=True).clamp_min(1e-6)

                    d_sk_r = st["O_sk"][ir, ff, :2] - st["J"][ir, kr, :2]
                    u_sk_r = d_sk_r / torch.linalg.vector_norm(d_sk_r, dim=-1, keepdim=True).clamp_min(0.10)
                    ref_sk = u_sk_r.mean(dim=0, keepdim=True)
                    ref_sk = ref_sk / torch.linalg.vector_norm(ref_sk, dim=-1, keepdim=True).clamp_min(1e-6)

                    d_sp_r = st["O_sk"][ir, ff, :2] - st["P"][ir, :2]
                    u_sp_r = d_sp_r / torch.linalg.vector_norm(d_sp_r, dim=-1, keepdim=True).clamp_min(0.10)
                    ref_sp = u_sp_r.mean(dim=0, keepdim=True)
                    ref_sp = ref_sp / torch.linalg.vector_norm(ref_sp, dim=-1, keepdim=True).clamp_min(1e-6)

                    p_anchor = st["P"][ir[-1], :2]
                    of_anchor = st["O_sk"][ir[-1], ff, :2]

                o_f = st["O_sk"][ia, ff, :2]
                o_r = st["O_sk"][ia, fr, :2]
                j_kr = st["J"][ia, kr, :2]
                p_xy = st["P"][ia, :2]

                d_ss = o_f - o_r
                u_ss = d_ss / torch.linalg.vector_norm(d_ss, dim=-1, keepdim=True).clamp_min(0.10)
                d_sk = o_f - j_kr
                u_sk = d_sk / torch.linalg.vector_norm(d_sk, dim=-1, keepdim=True).clamp_min(0.10)
                d_sp = o_f - p_xy
                u_sp = d_sp / torch.linalg.vector_norm(d_sp, dim=-1, keepdim=True).clamp_min(0.10)

                deg_tol_ss = float(np.deg2rad(1.6))
                deg_tol_sp = float(np.deg2rad(2.0))
                deg_step = float(np.deg2rad(0.35))
                split_pen = split_pen + (
                    ((u_ss - ref_ss) / deg_tol_ss).square().sum(-1).mean() * 3.0
                    + ((u_sk - ref_sk) / deg_tol_ss).square().sum(-1).mean() * 3.0
                    + ((u_sp - ref_sp) / deg_tol_sp).square().sum(-1).mean() * 2.0
                    + ((u_ss[1:] - u_ss[:-1]) / deg_step).square().sum(-1).mean() * 1.8
                    + ((u_sk[1:] - u_sk[:-1]) / deg_step).square().sum(-1).mean() * 1.8
                )

                # Collinear inertial track anchored to ref_range end (forbids sideways lane-change before close-up cut!)
                n_perp_s = torch.stack([-ref_ss[0, 1], ref_ss[0, 0]])
                u_par_s = ref_ss[0]
                vp = (p_xy[1:] - p_xy[:-1]) / DT_S
                v_of = (o_f[1:] - o_f[:-1]) / DT_S
                v_kr = (j_kr[1:] - j_kr[:-1]) / DT_S
                split_pen = split_pen + (
                    (((p_xy - p_anchor[None, :]) @ n_perp_s) / 0.030).square().mean() * 2.5
                    + (((o_f - of_anchor[None, :]) @ n_perp_s) / 0.035).square().mean() * 2.2
                    + ((vp @ n_perp_s) / 0.05).square().mean() * 1.8
                    + ((v_of @ n_perp_s) / 0.05).square().mean() * 1.8
                    + ((v_kr @ n_perp_s) / 0.05).square().mean() * 1.8
                )
                v_par = vp @ u_par_s
                dv_par = v_par[1:] - v_par[:-1]
                split_pen = split_pen + (
                    ((-v_par).clamp_min(0.0) / 0.05).square().mean() * 2.2
                    + ((dv_par - 0.008).clamp_min(0.0) / 0.025).square().mean() * 2.2
                )
            loss_glide = loss_glide + split_pen

        # Two-foot Spread-Eagle / Ina Bauer signed non-holonomic concentric curve carving (no skid_relax escape!)
        if self.spread_eagle_cfgs:
            se_pen = torch.zeros((), device=self.device)
            ch_full = st["B_front"][:, :, :2] - st["B_tail"][:, :, :2]
            h_full = ch_full / torch.linalg.vector_norm(ch_full, dim=-1, keepdim=True).clamp_min(0.05)
            bmid_xy = st["B_mid"][:, :, :2]
            for se_d in self.spread_eagle_cfgs:
                ia = se_d["idx_ia"]
                if len(ia) == 0:
                    continue
                v_com_se = (com[ia + 1, :2] - com[ia - 1, :2]) / (2.0 * DT_S)
                u_vc_se = v_com_se / torch.linalg.vector_norm(v_com_se, dim=-1, keepdim=True).clamp_min(0.40)

                for f_id, sgn in ((se_d["f_lead"], 1.0), (se_d["f_trail"], -1.0)):
                    vb_f = (bmid_xy[ia + 1, f_id] - bmid_xy[ia - 1, f_id]) / (2.0 * DT_S)
                    ab_f = (bmid_xy[ia + 1, f_id] - 2.0 * bmid_xy[ia, f_id] + bmid_xy[ia - 1, f_id]) / (DT_S ** 2)
                    jb_f = (
                        bmid_xy[ia + 2, f_id] - 2.0 * bmid_xy[ia + 1, f_id]
                        + 2.0 * bmid_xy[ia - 1, f_id] - bmid_xy[ia - 2, f_id]
                    ) / (2.0 * (DT_S ** 3))
                    uvb_f = vb_f / torch.linalg.vector_norm(vb_f, dim=-1, keepdim=True).clamp_min(0.40)
                    h_f = h_full[ia, f_id]
                    ach_f = (h_full[ia + 1, f_id] - 2.0 * h_full[ia, f_id] + h_full[ia - 1, f_id]) / (DT_S ** 2)
                    n_perp_f = torch.stack([-h_f[:, 1], h_f[:, 0]], dim=-1)
                    vp_f = (vb_f * n_perp_f).sum(dim=-1)
                    a_tan_f = (ab_f * uvb_f).sum(dim=-1)

                    cos_bv = (sgn * h_f * uvb_f).sum(dim=-1)
                    cos_bc = (sgn * h_f * u_vc_se).sum(dim=-1)
                    se_pen = se_pen + (
                        ((1.0 - cos_bv).clamp_min(0.0) / 0.0020).mean() * 2.8
                        + ((1.0 - cos_bc).clamp_min(0.0) / 0.0140).mean() * 1.4
                        + (vp_f / 0.055).square().mean() * 2.4
                        + (a_tan_f / 2.60).square().mean() * 1.4
                        + (jb_f / 28.0).square().sum(-1).mean() * 1.8
                        + ((vb_f - v_com_se) / 0.55).square().sum(-1).mean() * 1.0
                        + (ach_f / 1.60).square().sum(-1).mean() * 2.2
                    )
            loss_glide = loss_glide + se_pen

        # Single-foot directed non-holonomic edge glide (prevents false end-on 2D sideways blade turns!)
        if self.directed_glide_cfgs:
            dg_pen = torch.zeros((), device=self.device)
            ch_full_g = st["B_front"][:, :, :2] - st["B_tail"][:, :, :2]
            h_full_g = ch_full_g / torch.linalg.vector_norm(ch_full_g, dim=-1, keepdim=True).clamp_min(0.05)
            bmid_xy_g = st["B_mid"][:, :, :2]
            for dg_d in self.directed_glide_cfgs:
                ia = dg_d["idx_ia"]
                if len(ia) == 0:
                    continue
                f_id, sgn, cos_m = dg_d["f_id"], dg_d["sgn"], dg_d["cos_min"]
                vb_f = (bmid_xy_g[ia + 1, f_id] - bmid_xy_g[ia - 1, f_id]) / (2.0 * DT_S)
                ab_f = (bmid_xy_g[ia + 1, f_id] - 2.0 * bmid_xy_g[ia, f_id] + bmid_xy_g[ia - 1, f_id]) / (DT_S ** 2)
                uvb_f = vb_f / torch.linalg.vector_norm(vb_f, dim=-1, keepdim=True).clamp_min(0.35)
                uvb_det = uvb_f.detach()
                h_f = h_full_g[ia, f_id]
                ach_f = (h_full_g[ia + 1, f_id] - 2.0 * h_full_g[ia, f_id] + h_full_g[ia - 1, f_id]) / (DT_S ** 2)
                a_tan_f = (ab_f * uvb_det).sum(dim=-1)
                cos_bv = (sgn * h_f * uvb_det).sum(dim=-1)
                dg_pen = dg_pen + (
                    ((cos_m - cos_bv).clamp_min(0.0) / 0.008).square().mean() * 2.5
                    + ((1.0 - cos_bv).clamp_min(0.0) / 0.005).mean() * 2.2
                    + (a_tan_f / 3.00).square().mean() * 0.9
                    + (ach_f / 2.20).square().sum(-1).mean() * 1.4
                )
            loss_glide = loss_glide + dg_pen

        # Deep-edge low glide biomechanics (Hydroblade / Cantilever inside-or-outside edge lean, low pelvis, straight hovering free leg)
        if self.deep_edge_glide_cfgs:
            de_pen = torch.zeros((), device=self.device)
            for de_d in self.deep_edge_glide_cfgs:
                fs_de, ff_de, stol_de = de_d["f_sup"], de_d["f_free"], de_d["sin_tol"]
                for state_d, idx_s, w_s, m_tgt, u_tgt, mult_s in (
                    (st, de_d["idx_exp"], de_d["w_exp"], de_d["med_tgt_exp"], de_d["up_tgt_exp"], 1.0),
                    (mid, de_d["idx_mid"], de_d["w_mid"], de_d["med_tgt_mid"], de_d["up_tgt_mid"], 0.75),
                ):
                    if len(idx_s) == 0:
                        continue
                    med_z_d = torch.einsum("nj,j->n", state_d["R_sk"][idx_s, fs_de, 2, :], self.skate_med_local_t[fs_de])
                    up_z_d = torch.einsum("nj,j->n", state_d["R_sk"][idx_s, fs_de, 2, :], self.skate_up_local_t[fs_de])
                    e_med = ((med_z_d - m_tgt).abs() - stol_de).clamp_min(0.0) / 0.055
                    e_up = ((up_z_d - u_tgt).abs() - stol_de).clamp_min(0.0) / 0.055
                    de_pen = de_pen + mult_s * (w_s * (e_med.square() * 3.8 + e_up.square() * 2.8)).mean()
                if len(de_d["idx_low"]) > 0:
                    il_de = de_d["idx_low"]
                    de_pen = de_pen + (((st["P"][il_de, 2] - de_d["max_pz"]).clamp_min(0.0)) * 100.0 / 1.35).square().mean() * 3.2
                    if de_d["max_thz"] is not None:
                        de_pen = de_pen + (((st["J"][il_de, 9, 2] - de_d["max_thz"]).clamp_min(0.0)) * 100.0 / 1.65).square().mean() * 2.8
                for state_d, idx_x, mult_x in ((st, de_d["idx_ext_exp"], 1.0), (mid, de_d["idx_ext_mid"], 0.75)):
                    if len(idx_x) == 0:
                        continue
                    uth_x = state_d["J"][idx_x, 4 + ff_de] - state_d["J"][idx_x, 1 + ff_de]
                    uth_x = uth_x / torch.linalg.vector_norm(uth_x, dim=-1, keepdim=True).clamp_min(1e-4)
                    ush_x = state_d["J"][idx_x, 7 + ff_de] - state_d["J"][idx_x, 4 + ff_de]
                    ush_x = ush_x / torch.linalg.vector_norm(ush_x, dim=-1, keepdim=True).clamp_min(1e-4)
                    cos_kx = (uth_x * ush_x).sum(dim=-1)
                    de_pen = de_pen + mult_x * (((de_d["cos_kn_min"] - cos_kx).clamp_min(0.0) / 0.014).square().mean() * 4.5)
                    if de_d["z_lo"] is not None and de_d["z_hi"] is not None:
                        zf_x = state_d["z_low"][idx_x, ff_de]
                        ez_x = ((de_d["z_lo"] - zf_x).clamp_min(0.0) + (zf_x - de_d["z_hi"]).clamp_min(0.0)) * 100.0 / 0.65
                        de_pen = de_pen + mult_x * (ez_x.square().mean() * 3.2)
            loss_glide = loss_glide + de_pen

        # Grounded blind-shot stance & minimum-jerk step tracks (forbids optical-axis scissor drift & stationary foot wobble!)
        if self.grounded_stance_cfgs:
            gs_pen = torch.zeros((), device=self.device)
            bmid_all_gs = 0.5 * (st["B_tail"][:, :, :2] + st["B_pick"][:, :, :2])
            ch_all_gs = st["B_front"][:, :, :2] - st["B_tail"][:, :, :2]
            h_all_gs = ch_all_gs / torch.linalg.vector_norm(ch_all_gs, dim=-1, keepdim=True).clamp_min(0.04)
            for gs_d in self.grounded_stance_cfgs:
                ig = gs_d["idx_exp"]
                bm_g = bmid_all_gs[ig]
                h_g = h_all_gs[ig]
                lat_z_g = torch.einsum("nfj,fj->nf", st["R_sk"][ig, :, 2, :], self.skate_lat_local_t)
                v_bm_g = (bm_g[1:] - bm_g[:-1]) / DT_S
                om_sk_g = qlog(qmul(qconj(st["q_sk"][ig[:-1]]), st["q_sk"][ig[1:]])) / DT_S
                hd1 = gs_d["hold_d1_t"]
                gs_pen = gs_pen + (
                    charbonnier((bm_g - gs_d["xy_tgt_t"]) / gs_d["sig_xy_t"], 2.4).sum(-1).mean() * 3.2
                    + ((1.0 - (h_g * gs_d["h_vec_t"]).sum(-1)) / gs_d["cos_denom"]).mean() * 2.8
                    + ((lat_z_g.abs() - 0.08).clamp_min(0.0) / 0.06).square().mean() * 2.4
                    + ((st["P"][ig, 0] - gs_d["px_tgt_t"]) / gs_d["sig_px"]).square().mean() * 2.0
                    + (((v_bm_g / 0.025).square().sum(-1) * hd1).sum() / hd1.sum().clamp_min(1.0)) * 2.6
                    + (((om_sk_g / 0.14).square().sum(-1) * hd1).sum() / hd1.sum().clamp_min(1.0)) * 2.2
                )
            loss_glide = loss_glide + gs_pen

        # Stationary ice contact & frozen pose mean-anchored locks (full 6-DOF zero-drift kneeling knees / held skates / frozen pose)
        sh_pose_pen = torch.zeros((), device=self.device)
        if self.stationary_hold_cfgs:
            sh_pos_pen = torch.zeros((), device=self.device)
            for sh_d in self.stationary_hold_cfgs:
                ish = sh_d["idx_exp"]
                id1_sh = sh_d["idx_d1"]
                sig_sh = sh_d["sig_m"]
                sig_rot = sh_d["sig_rot_rad"]
                for k_j in sh_d["kn_jids"]:
                    kn_xyz = st["J"][ish, k_j, :3]
                    kn_mu = kn_xyz.mean(dim=0, keepdim=True)
                    sh_pos_pen = sh_pos_pen + ((kn_xyz - kn_mu) / sig_sh).square().sum(-1).mean() * 5.0
                    if len(id1_sh) > 0:
                        v_kn_sh = (st["J"][id1_sh + 1, k_j, :3] - st["J"][id1_sh, k_j, :3]) / DT_S
                        sh_pos_pen = sh_pos_pen + (v_kn_sh / 0.012).square().sum(-1).mean() * 3.0
                for f_s in sh_d["sk_fids"]:
                    o_xyz = st["O_sk"][ish, f_s, :3]
                    tl_xyz = st["B_tail"][ish, f_s, :3]
                    pk_xyz = st["B_pick"][ish, f_s, :3]
                    ak_xyz = st["J"][ish, 7 + f_s, :3]
                    sh_pos_pen = sh_pos_pen + (
                        ((o_xyz - o_xyz.mean(dim=0, keepdim=True)) / sig_sh).square().sum(-1).mean() * 5.2
                        + ((tl_xyz - tl_xyz.mean(dim=0, keepdim=True)) / sig_sh).square().sum(-1).mean() * 5.2
                        + ((pk_xyz - pk_xyz.mean(dim=0, keepdim=True)) / sig_sh).square().sum(-1).mean() * 5.2
                        + ((ak_xyz - ak_xyz.mean(dim=0, keepdim=True)) / (sig_sh * 1.25)).square().sum(-1).mean() * 3.8
                    )
                    if len(id1_sh) > 0:
                        v_o_sh = (st["O_sk"][id1_sh + 1, f_s, :3] - st["O_sk"][id1_sh, f_s, :3]) / DT_S
                        v_tl_sh = (st["B_tail"][id1_sh + 1, f_s, :3] - st["B_tail"][id1_sh, f_s, :3]) / DT_S
                        v_pk_sh = (st["B_pick"][id1_sh + 1, f_s, :3] - st["B_pick"][id1_sh, f_s, :3]) / DT_S
                        sh_pos_pen = sh_pos_pen + (
                            (v_o_sh / 0.010).square().sum(-1).mean() * 3.0
                            + (v_tl_sh / 0.010).square().sum(-1).mean() * 3.0
                            + (v_pk_sh / 0.010).square().sum(-1).mean() * 3.0
                        )
                    if sh_d["freeze_skate_pose"]:
                        q_s = st["q_sk"][ish, f_s]
                        sgn_q = torch.where((q_s * q_s[:1]).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
                        q_s_al = q_s * sgn_q
                        q_mu = q_s_al.mean(dim=0, keepdim=True)
                        q_mu = q_mu / torch.linalg.vector_norm(q_mu, dim=-1, keepdim=True).clamp_min(1e-8)
                        dq_mu = qmul(qconj(q_mu.expand_as(q_s_al)), q_s_al)
                        dq_mu = torch.where(dq_mu[..., 3:4] < 0.0, -dq_mu, dq_mu)
                        sh_pose_pen = sh_pose_pen + (qlog(dq_mu) / sig_rot).square().sum(-1).mean() * 5.5
                        if len(id1_sh) > 0:
                            dq_st = qmul(qconj(st["q_sk"][id1_sh, f_s]), st["q_sk"][id1_sh + 1, f_s])
                            dq_st = torch.where(dq_st[..., 3:4] < 0.0, -dq_st, dq_st)
                            sh_pose_pen = sh_pose_pen + (qlog(dq_st) / (DT_S * 0.045)).square().sum(-1).mean() * 3.6
                if sh_d["freeze_pelvis"]:
                    p_sh = st["P"][ish]
                    sh_pos_pen = sh_pos_pen + ((p_sh - p_sh.mean(dim=0, keepdim=True)) / (sig_sh * 1.25)).square().sum(-1).mean() * 3.8
                    if len(id1_sh) > 0:
                        v_p_sh = (st["P"][id1_sh + 1] - st["P"][id1_sh]) / DT_S
                        sh_pos_pen = sh_pos_pen + (v_p_sh / 0.020).square().sum(-1).mean() * 2.4
                if sh_d["freeze_body_pose"] and len(id1_sh) > 0:
                    dq_bd = qmul(qconj(st["local_q"][id1_sh]), st["local_q"][id1_sh + 1])
                    dq_bd = torch.where(dq_bd[..., 3:4] < 0.0, -dq_bd, dq_bd)
                    dq_sk_all = qmul(qconj(st["q_sk"][id1_sh]), st["q_sk"][id1_sh + 1])
                    dq_sk_all = torch.where(dq_sk_all[..., 3:4] < 0.0, -dq_sk_all, dq_sk_all)
                    sh_pose_pen = sh_pose_pen + (
                        (qlog(dq_bd) / (DT_S * 0.14)).square().sum(-1).mean() * 2.0
                        + (qlog(dq_sk_all) / (DT_S * 0.12)).square().sum(-1).mean() * 2.2
                    )
            loss_glide = loss_glide + sh_pos_pen

        # Priors, rotational smoothness & anatomy inside active window
        dq_prior_err = qmul(qconj(self.prior_q21_t), st["local_q"][:, 1:22])
        ang_err2_21 = qlog(dq_prior_err).square().sum(-1)
        dq_root_err = qmul(qconj(self.prior_root_q_t), st["local_q"][:, 0])
        ang_err2_root = qlog(dq_root_err).square().sum(-1) / (np.deg2rad(22.0) ** 2)
        loss_prior_pose = (
            (((ang_err2_21 * self.prior_inv_var_t).sum(-1) * h_exp).sum() / n_act) * 0.10
            + ((ang_err2_root * self.prior_root_w_t * h_exp).sum() / n_act) * 0.22
        )

        omega_body_1 = qlog(qmul(qconj(st["local_q"][:-1]), st["local_q"][1:])) / dt_1f[:, None, None]
        omega_skate_1 = qlog(qmul(qconj(st["q_sk"][:-1]), st["q_sk"][1:])) / dt_1f[:, None, None]
        n_d1 = self.halo_d1_t.sum().clamp_min(1.0)
        n_d2 = self.halo_d2_t.sum().clamp_min(1.0)
        n_d3 = self.halo_d3_t.sum().clamp_min(1.0)

        vel_err2 = ((omega_body_1[:, 1:22] - self.prior_omega21_t) / 2.2).square().sum(-1)
        loss_prior_vel = (((vel_err2 * self.prior_vel_w21_t).sum(-1) * self.halo_d1_t).sum() / n_d1) * 0.10

        alpha_body_1 = (omega_body_1[1:] - omega_body_1[:-1]) / dt_mid[:, None, None]
        alpha_skate_1 = (omega_skate_1[1:] - omega_skate_1[:-1]) / dt_mid[:, None, None]
        jerk_skate_1 = (alpha_skate_1[1:] - alpha_skate_1[:-1]) / DT_S

        q_loc = st["local_q"]
        q_w_shin_L = qmul(qmul(q_loc[:, 0], q_loc[:, 1]), q_loc[:, 4])
        q_w_shin_R = qmul(qmul(q_loc[:, 0], q_loc[:, 2]), q_loc[:, 5])
        q_eff = torch.stack([qmul(qconj(q_w_shin_L), st["q_sk"][:, 0]), qmul(qconj(q_w_shin_R), st["q_sk"][:, 1])], dim=1)
        dq_eff = qmul(qconj(q_eff[:-1]), q_eff[1:])
        dq_eff = torch.where(dq_eff[..., 3:4] < 0.0, -dq_eff, dq_eff)
        omega_eff = qlog(dq_eff) / dt_1f[:, None, None]
        alpha_eff = (omega_eff[1:] - omega_eff[:-1]) / dt_mid[:, None, None]

        loss_rot_smooth = (
            (((alpha_body_1.square().sum(-1) * self.body_alpha_inv_sc2_t).sum(-1) * self.halo_d2_t).sum() / n_d2) * 0.065
            + (((alpha_skate_1.square() * self.skate_alpha_w_t).sum((-1, -2)) * self.halo_d2_t).sum() / n_d2) * 0.35
            + (((jerk_skate_1.square() * self.skate_jerk_w_t).sum((-1, -2)) * self.halo_d3_t).sum() / n_d3) * 0.22
            + (((omega_eff.square() * self.eff_ank_vel_w_t).sum((-1, -2)) * self.halo_d1_t).sum() / n_d1) * 0.12
            + (((alpha_eff.square() * self.eff_ank_acc_w_t).sum((-1, -2)) * self.halo_d2_t).sum() / n_d2) * 0.16
            + sh_pose_pen
        )
        if torch.any(self.held_slide_d1_t > 0.5):
            hs_w = self.held_slide_d1_t * self.halo_d1_t
            n_hs = hs_w.sum().clamp_min(1.0)
            loss_rot_smooth = loss_rot_smooth + (
                (((omega_body_1[:, :10] / 0.85).square().sum((-1, -2)) * hs_w).sum() / n_hs) * 0.45
                + (((omega_skate_1 / 0.90).square().sum((-1, -2)) * hs_w).sum() / n_hs) * 0.35
            )

        act_idx = torch.nonzero(self.halo_exp_t > 0.5, as_tuple=False).squeeze(-1)
        q_for_anat = q_loc[act_idx].clone()
        q_for_anat[:, 7] = q_eff[act_idx, 0]
        q_for_anat[:, 8] = q_eff[act_idx, 1]
        # Temporarily slice flight_lock_t, spread_eagle_turnout_t & spin_flexibility_t for _anatomical_structure_loss
        orig_fl = self.flight_lock_t
        self.flight_lock_t = orig_fl[act_idx]
        self.spread_eagle_turnout_t = self.spread_eagle_mask_t[act_idx] if self.spread_eagle_mask_t is not None else None
        self.spin_flexibility_t = self.spin_flex_mask_t[act_idx] if self.spin_flex_mask_t is not None else None
        self.sit_spin_fold_t = self.sit_fold_mask_t[act_idx] if self.sit_fold_mask_t is not None else None
        self.layback_flex_t = self.layback_flex_mask_t[act_idx] if self.layback_flex_mask_t is not None else None
        loss_anatomy = self._anatomical_structure_loss(q_for_anat)
        self.flight_lock_t = orig_fl
        self.spread_eagle_turnout_t = None
        self.spin_flexibility_t = None
        self.sit_spin_fold_t = None
        self.layback_flex_t = None

        if self.corotating_spin_cfgs:
            for cs_d in self.corotating_spin_cfgs:
                ics = cs_d["idx_exp"]
                R_rel_c = cs_d["R_rel_t"]
                p_rel_j = torch.einsum("nij,nkj->nki", R_rel_c, st["J"][ics][:, cs_d["pos_nodes"]] - st["P"][ics, None])
                o_rel_f = torch.einsum("nij,nj->ni", R_rel_c, st["O_sk"][ics, cs_d["f_free"]] - st["P"][ics])
                W_rel_j = torch.matmul(R_rel_c[:, None], st["R"][ics][:, cs_d["rot_nodes"]])
                W_rel_sk = torch.matmul(R_rel_c, st["R_sk"][ics, cs_d["f_free"]])

                pos_c_loss = (
                    ((p_rel_j[4:] - p_rel_j[:-4]) / 0.032).square().mean() * 0.45
                    + ((p_rel_j[4:] + p_rel_j[:-4] - 2.0 * p_rel_j[2:-2]) / 0.015).square().mean() * 1.35
                    + ((p_rel_j[2:] + p_rel_j[:-2] - 2.0 * p_rel_j[1:-1]) / 0.008).square().mean() * 1.15
                    + ((o_rel_f[4:] - o_rel_f[:-4]) / 0.030).square().mean() * 0.55
                    + ((o_rel_f[4:] + o_rel_f[:-4] - 2.0 * o_rel_f[2:-2]) / 0.013).square().mean() * 1.60
                )
                rot_c_loss = (
                    ((W_rel_j[3:] - W_rel_j[:-3]) / 0.13).square().mean() * 0.40
                    + ((W_rel_j[4:] + W_rel_j[:-4] - 2.0 * W_rel_j[2:-2]) / 0.060).square().mean() * 1.35
                    + ((W_rel_j[2:] + W_rel_j[:-2] - 2.0 * W_rel_j[1:-1]) / 0.032).square().mean() * 1.25
                    + ((W_rel_sk[4:] + W_rel_sk[:-4] - 2.0 * W_rel_sk[2:-2]) / 0.060).square().mean() * 1.15
                )
                loss_rot_smooth = loss_rot_smooth + pos_c_loss * cs_d["pos_weight"] + rot_c_loss * cs_d["rot_weight"]

        if self.spin_hold_cfgs:
            for sh_d in self.spin_hold_cfgs:
                id1 = sh_d["idx_d1"]
                om_loc_h = omega_body_1[id1][:, sh_d["hold_j_cols"]]
                loss_rot_smooth = loss_rot_smooth + (om_loc_h / sh_d["loc_sc"]).square().sum(-1).mean() * 0.45

                q0_a = q_loc[id1, 0]
                q0_b = q_loc[id1 + 1, 0]
                dq_w = qmul(q0_b, qconj(q0_a))
                dq_w = torch.where(dq_w[..., 3:4] < 0.0, -dq_w, dq_w)
                om_w = qlog(dq_w) / DT_S
                loss_rot_smooth = loss_rot_smooth + (om_w[:, :2] / sh_d["tilt_sc"]).square().sum(-1).mean() * 0.65

                if (sh_d["square_torso"] or sh_d["zero_axial_twist"]) and len(sh_d["idx_exp"]) > 0:
                    iq_s = sh_d["idx_exp"]
                    q_tr_s = qmul(q_loc[iq_s, 3], qmul(q_loc[iq_s, 6], q_loc[iq_s, 9]))
                    rv_tr_s = qlog(q_tr_s)
                    ax_pen = ((rv_tr_s[:, 1].abs() - float(np.deg2rad(8.5))).clamp_min(0.0) / float(np.deg2rad(2.4))).square()
                    if sh_d["square_torso"]:
                        lat_pen = ((rv_tr_s[:, 2].abs() - float(np.deg2rad(9.5))).clamp_min(0.0) / float(np.deg2rad(2.5))).square()
                        loss_anatomy = loss_anatomy + (ax_pen + lat_pen).mean() * 2.4
                    else:
                        loss_anatomy = loss_anatomy + ax_pen.mean() * 2.8

        if self.upright_rocker_cfgs:
            rk_pen = torch.zeros((), device=self.device)
            for rk_d in self.upright_rocker_cfgs:
                fs_rk = rk_d["f_sup"]
                id2_rk = rk_d["idx_d2"]
                p_rk = 0.65 * st["B_front"][:, fs_rk, :2] + 0.35 * st["B_mid"][:, fs_rk, :2]
                v_rk = (p_rk[id2_rk + 1] - p_rk[id2_rk - 1]) / (2.0 * DT_S)
                a_rk = (p_rk[id2_rk + 1] - 2.0 * p_rk[id2_rk] + p_rk[id2_rk - 1]) / (DT_S ** 2)
                rk_pen = rk_pen + (
                    charbonnier(v_rk / rk_d["vel_tol"], 1.6).sum(-1).mean() * 1.6
                    + (a_rk / rk_d["acc_tol"]).square().sum(-1).mean() * 1.4
                )
            loss_glide = loss_glide + rk_pen

        if self.idx_upright_spin_t is not None:
            iu = self.idx_upright_spin_t
            rv_sp_up = qlog(q_loc[iu][:, [3, 6, 9]])[..., 0]
            kn_up_ang = qlog(q_loc[iu, self.upright_sup_knee_j]).norm(dim=-1)
            up_pen = (
                ((rv_sp_up - float(np.deg2rad(2.0))).clamp_min(0.0) / float(np.deg2rad(2.4))).square().sum(-1)
                + ((0.986 - st["R"][iu, 9, 2, 1]).clamp_min(0.0) / 0.013).square()
                + ((kn_up_ang - float(np.deg2rad(6.5))).clamp_min(0.0) / float(np.deg2rad(2.5))).square()
            )
            if self.upright_split_180:
                kn_fr_ang = qlog(q_loc[iu, self.upright_free_knee_j]).norm(dim=-1)
                dz_hips = st["J"][iu, self.upright_free_hip_j, 2] - st["J"][iu, self.upright_sup_hip_j, 2]
                up_pen = up_pen + (
                    ((kn_fr_ang - float(np.deg2rad(6.0))).clamp_min(0.0) / float(np.deg2rad(3.0))).square()
                    + ((0.092 - dz_hips).clamp_min(0.0) / 0.016).square()
                )
            loss_anatomy = loss_anatomy + up_pen.mean()

        if self.idx_layback_head_t is not None:
            il = self.idx_layback_head_t
            rv_sp_all_l = qlog(q_loc[il][:, [3, 6, 9]])
            rv_sp3_l = rv_sp_all_l[:, 2]
            rv_nk_l = qlog(q_loc[il, 12])
            rv_hd_l = qlog(q_loc[il, 15])
            t_up_z = st["R"][il, 9, 2, 1]
            # Combined sagittal back-arch (-X) and sideways-layback lateral lean (+-Z) per vertebra
            sp_incl_l = (rv_sp_all_l[..., 0].clamp_max(0.0).square() + rv_sp_all_l[..., 2].square() + 1e-8).sqrt()
            nk_incl_l = (rv_nk_l[:, 0].clamp_max(0.0).square() + rv_nk_l[:, 2].square() + 1e-8).sqrt()
            kn_fr_loc = torch.einsum("nji,nj->ni", st["R"][il, 0], st["J"][il, self.layback_free_knee_j] - st["J"][il, self.layback_free_hip_j])
            ak_fr_loc = torch.einsum("nji,nj->ni", st["R"][il, 0], st["J"][il, self.layback_free_ank_j] - st["J"][il, self.layback_free_hip_j])
            loss_anatomy = loss_anatomy + (
                ((t_up_z - self.layback_cos_max).clamp_min(0.0) / 0.045).square() * 2.2
                + ((float(np.deg2rad(10.0)) - sp_incl_l).clamp_min(0.0) / float(np.deg2rad(3.2))).square().sum(-1)
                + ((float(np.deg2rad(5.0)) - nk_incl_l).clamp_min(0.0) / float(np.deg2rad(3.5))).square()
                + ((rv_hd_l[:, 0] - float(np.deg2rad(4.0))).clamp_min(0.0) / float(np.deg2rad(3.5))).square()
                + ((kn_fr_loc[:, 2] - 0.015).clamp_min(0.0) * 100.0 / 2.2).square() * 1.8
                + ((ak_fr_loc[:, 2] + 0.120).clamp_min(0.0) * 100.0 / 2.8).square() * 1.5
                + ((rv_nk_l - 0.85 * rv_sp3_l) / float(np.deg2rad(16.0))).square().sum(-1) * 0.45
                + ((rv_hd_l - 0.65 * rv_nk_l) / float(np.deg2rad(16.0))).square().sum(-1) * 0.45
            ).mean()

        terms = dict(
            couple_pos=couple_pos * stage_cfg["w_couple_pos"],
            couple_rot=couple_rot * stage_cfg["w_couple_rot"],
            body2d=loss_body2d * stage_cfg["w_body2d"],
            foot2d=loss_foot2d * stage_cfg["w_foot2d"],
            src_obs=loss_src * stage_cfg["w_src_obs"],
            collar2d=loss_collar * stage_cfg["w_body2d"],
            mask_env=loss_mask * stage_cfg["w_mask"],
            ice_pen=loss_ice_pen * stage_cfg["w_ice_pen"],
            ground=loss_ground * stage_cfg["w_ground"],
            toepick=loss_toepick_pivot * stage_cfg["w_toepick"],
            vz=loss_vz * stage_cfg["w_vz"],
            glide=loss_glide * stage_cfg["w_glide"],
            com_dyn=(loss_com_acc + loss_si_jerk) * (stage_cfg["w_com_dyn"] * self.com_dyn_frozen_root_scale),
            balance=loss_balance * (stage_cfg["w_balance"] * self.com_dyn_frozen_root_scale),
            flight=loss_flight * (stage_cfg["w_flight"] * self.com_dyn_frozen_root_scale),
            clearance=loss_clearance * stage_cfg["w_clearance"],
            prior_pose=loss_prior_pose * stage_cfg["w_prior_pose"],
            prior_vel=loss_prior_vel * stage_cfg["w_prior_vel"],
            rot_smooth=loss_rot_smooth * stage_cfg["w_rot_smooth"],
            anatomy=loss_anatomy * stage_cfg["w_anatomy"],
        )
        total = sum(terms.values())
        return total, {k: float(v.detach()) for k, v in terms.items()}

    def run_local(self, log_path: Path | None = None) -> dict:
        stages = [
            dict(
                name="local_s1_basin_and_pose",
                steps=340, lr_pos=0.015, lr_rot=0.008, charb_scale=5.0, flight_acc_scale=1.10,
                w_couple_pos=8.0, w_couple_rot=35.0,
                w_body2d=5.8, w_foot2d=6.8, w_src_obs=8.0, w_mask=3.5,
                w_ice_pen=260.0, w_ground=5.5, w_toepick=8.0, w_vz=2.2, w_glide=3.8,
                w_com_dyn=2.6, w_balance=1.4, w_flight=9.5, w_clearance=5.0,
                w_prior_pose=1.2, w_prior_vel=1.2, w_rot_smooth=2.2, w_anatomy=3.8,
            ),
            dict(
                name="local_s2_exact_closure_and_polish",
                steps=280, lr_pos=0.004, lr_rot=0.003, charb_scale=2.5, flight_acc_scale=0.52,
                w_couple_pos=32.0, w_couple_rot=90.0,
                w_body2d=6.2, w_foot2d=7.2, w_src_obs=9.5, w_mask=4.2,
                w_ice_pen=850.0, w_ground=7.8, w_toepick=9.0, w_vz=2.8, w_glide=4.2,
                w_com_dyn=2.8, w_balance=1.5, w_flight=13.5, w_clearance=6.0,
                w_prior_pose=1.0, w_prior_vel=1.1, w_rot_smooth=2.6, w_anatomy=4.4,
            ),
        ]

        t0 = time.perf_counter()
        history = []

        for s_idx, cfg in enumerate(stages):
            if s_idx > 0:
                self._clamp_frozen_zero()
                self._fold_parameters()
                self.refresh_rolling_shutter()
            params = [self.dp_body, self.dw_body, self.dp_skate, self.dw_skate]
            opt = torch.optim.Adam([
                {"params": [self.dp_body, self.dp_skate], "lr": cfg["lr_pos"]},
                {"params": [self.dw_body, self.dw_skate], "lr": cfg["lr_rot"]},
            ])
            steps = cfg["steps"]
            for it in range(steps + 1):
                opt.zero_grad()
                loss, parts = self.compute_local_loss(cfg)
                if it < steps:
                    loss.backward()
                    self._mask_frozen_controls()
                    torch.nn.utils.clip_grad_norm_(params, 12.0)
                    opt.step()
                    self._clamp_frozen_zero()
                    if it in (int(steps * 0.55), int(steps * 0.82)):
                        for g in opt.param_groups:
                            g["lr"] *= 0.5
                if it % 40 == 0 or it == steps:
                    row = dict(
                        stage=cfg["name"], step=it, total=round(float(loss.detach()), 4),
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        top_terms={k: round(v, 3) for k, v in parts.items() if v >= 0.02},
                    )
                    history.append(row)
                    print(f"[{cfg['name']} {it:03d}/{steps}] loss={row['total']:.4f} ({row['elapsed_s']}s) {row['top_terms']}", flush=True)
                    if log_path is not None:
                        with log_path.open("a", encoding="utf8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        self._clamp_frozen_zero()
        self._fold_parameters()
        self.refresh_rolling_shutter()
        cp = self.contact_prob.cpu().numpy()
        return dict(history=history, contact_prob=cp, elapsed_s=round(time.perf_counter() - t0, 2))

    def export_refined_motion(self, out_npz_path: Path, run_info: dict) -> dict:
        """Export full-programme packet preserving bit-exact outside-window frames and exact C2 active windows."""
        bp = self.base_pkt
        b = self.bundle
        act = self.active_exp_np

        with torch.no_grad():
            st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
            P_eval = st["P"].cpu().numpy().astype(np.float64)
            local_R22_eval = st["local_R"].cpu().numpy().astype(np.float64)
            J_fk_eval = st["J"].cpu().numpy().astype(np.float64)
            O_sk_eval = st["O_sk"].cpu().numpy().astype(np.float64)
            R_sk_eval = st["R_sk"].cpu().numpy().astype(np.float64)
            blade_pts_eval = st["blade_pts"].cpu().numpy().astype(np.float64)
            heel_gate_eval = self.heel_lift_gate.cpu().numpy().astype(np.float32)
            toe_gate_eval = self.toe_lift_gate.cpu().numpy().astype(np.float32)

        # Verify bit-exact preservation of controls outside unfrozen mask
        np.testing.assert_allclose(
            self.p_body_base.cpu().numpy()[~self.unfreeze_p_np],
            bp["body_position_controls_m"][~self.unfreeze_p_np],
            rtol=0, atol=1e-6,
        )

        act_indices = np.flatnonzero(act)
        pre_gap_win_mm = float(np.max(np.linalg.norm(J_fk_eval[act_indices][:, [7, 8]] - O_sk_eval[act_indices], axis=-1)) * 1000.0)

        R_closed = local_R22_eval.copy()
        legs = [1, 2, 4, 5, 7, 8]
        bones_leg = np.stack([
            self.rest[[1, 2]] - self.rest[0],
            self.rest[[4, 5]] - self.rest[[1, 2]],
            self.rest[[7, 8]] - self.rest[[4, 5]],
        ])
        basis_np = authored_bases(self.rest)
        knee_hinges = basis_np[:2, :, 0]
        move_ankle_endpoints(
            R_closed, legs, act_indices, (O_sk_eval - J_fk_eval[:, [7, 8]])[act_indices], bones_leg, knee_hinges
        )

        body_dict = dict(
            rest=self.rest, parents=self.parents,
            mass_ids=self.mass_ids, mass_offsets=b["mass_offsets"], mass_fraction=b["mass_fraction"],
        )
        local55_act = np.empty((len(act_indices), 55, 3, 3), dtype=np.float64)
        local55_act[:, :22] = R_closed[act_indices]
        tail33_quat = self.tail33_quat_stabilized.copy()
        hand_mod_mask = self.hand_mod_mask_stabilized.copy()
        local55_act[:, 22:] = quat_matrices(tail33_quat[act_indices])
        if self.only_body_joints_np is not None and self.freeze_skates_only:
            P_out = bp["pelvis_world_m"].copy()
            if not self.freeze_pelvis_only:
                P_out[act_indices] = P_eval[act_indices]
            quat_out = bp["local_quaternion"].copy()
            quat_sub = make_quat(local_R22_eval[act_indices][:, self.only_body_joints_np])
            quat_out[np.ix_(act_indices, self.only_body_joints_np)] = quat_sub
            if np.any(hand_mod_mask):
                quat_out[hand_mod_mask, 22:] = tail33_quat[hand_mod_mask]
            if np.any(np.sum(quat_out[1:] * quat_out[:-1], axis=-1) < 0.0):
                quat_out = align_quaternion_signs(quat_out)
            O_sk_out = bp["skate_world_origin_m"].copy()
            R_sk_out = bp["skate_world_rotation"].copy()
            blade_out = bp["blade_endpoints_world_m"].copy()
            hl_out = bp["heel_lift_gate"].copy()
            tl_out = bp["toe_lift_gate"].copy()
            cp_out = bp["contact_state_probabilities"].copy()
            post_gap_win_mm = pre_gap_win_mm
        else:
            _, glob_R_act, _, _ = evaluate_fk(P_eval[act_indices], local55_act, body_dict, self.mount_local)
            for f, (shin_j, ank_j) in enumerate(((4, 7), (5, 8))):
                local55_act[:, ank_j] = glob_R_act[:, shin_j].swapaxes(-1, -2) @ R_sk_eval[act_indices, f]
            pos_act, _, _, _ = evaluate_fk(P_eval[act_indices], local55_act, body_dict, self.mount_local)
            post_gap_win_mm = float(np.max(np.linalg.norm(pos_act[:, [7, 8]] - O_sk_eval[act_indices], axis=-1)) * 1000.0)

            # Merge into base_motion arrays: outside `act` is 100% bit-identical to base_motion!
            P_out = bp["pelvis_world_m"].copy()
            P_out[act_indices] = P_eval[act_indices]

            quat_out = bp["local_quaternion"].copy()
            quat_act = make_quat(local55_act)
            # Align quaternion hemisphere signs within each contiguous active block to match frozen neighbors
            act_diff = np.diff(act.astype(int), prepend=0, append=0)
            blk_starts = np.flatnonzero(act_diff == 1)
            blk_ends = np.flatnonzero(act_diff == -1) - 1
            quat_out[act_indices] = quat_act
            hand_only = hand_mod_mask & (~act)
            if np.any(hand_only):
                quat_out[hand_only, 22:] = tail33_quat[hand_only]
            for bs, be in zip(blk_starts, blk_ends):
                if bs > 0:
                    for i in range(bs, be + 1):
                        flip = np.sum(quat_out[i] * quat_out[i - 1], axis=-1, keepdims=True) < 0.0
                        quat_out[i] = np.where(flip, -quat_out[i], quat_out[i])
                elif be + 1 < self.n:
                    for i in range(be, bs - 1, -1):
                        flip = np.sum(quat_out[i] * quat_out[i + 1], axis=-1, keepdims=True) < 0.0
                        quat_out[i] = np.where(flip, -quat_out[i], quat_out[i])
            if np.any(np.sum(quat_out[1:] * quat_out[:-1], axis=-1) < 0.0):
                quat_out = align_quaternion_signs(quat_out)

            O_sk_out = bp["skate_world_origin_m"].copy()
            O_sk_out[act_indices] = pos_act[:, [7, 8]]

            R_sk_out = bp["skate_world_rotation"].copy()
            R_sk_out[act_indices] = R_sk_eval[act_indices]

            blade_out = bp["blade_endpoints_world_m"].copy()
            blade_out[act_indices] = pos_act[:, [7, 8], None] + np.einsum("nfij,fkj->nfki", R_sk_eval[act_indices], self.blade_pts_local)

            hl_out = bp["heel_lift_gate"].copy()
            hl_out[act_indices] = heel_gate_eval[act_indices]
            tl_out = bp["toe_lift_gate"].copy()
            tl_out[act_indices] = toe_gate_eval[act_indices]
            cp_out = bp["contact_state_probabilities"].copy()
            cp_out[act_indices] = run_info["contact_prob"][act_indices].astype(np.float32)

        # Verify bit-exact preservation outside active_exp_np
        np.testing.assert_array_equal(P_out[~act], bp["pelvis_world_m"][~act])
        np.testing.assert_array_equal(O_sk_out[~act], bp["skate_world_origin_m"][~act])

        body_rot_ctrl = bp["body_rotation_controls"].copy()
        body_rot_ctrl_new = Rotation.from_quat(self.q_body_base.cpu().numpy().reshape(-1, 4)).as_matrix().reshape(self.m, 22, 3, 3)
        if self.only_body_joints_np is not None:
            body_rot_ctrl[np.ix_(self.unfreeze_s_np, self.only_body_joints_np)] = body_rot_ctrl_new[np.ix_(self.unfreeze_s_np, self.only_body_joints_np)]
        else:
            body_rot_ctrl[self.unfreeze_s_np] = body_rot_ctrl_new[self.unfreeze_s_np]

        skate_rot_ctrl = bp["skate_rotation_controls"].copy()
        if not self.freeze_skates_only:
            skate_rot_ctrl_new = Rotation.from_quat(self.q_skate_base.cpu().numpy().reshape(-1, 4)).as_matrix().reshape(self.m, 2, 3, 3)
            skate_rot_ctrl[self.unfreeze_s_np] = skate_rot_ctrl_new[self.unfreeze_s_np]

        p_body_ctrl = bp["body_position_controls_m"].copy()
        if not self.freeze_pelvis_only:
            p_body_ctrl[self.unfreeze_p_np] = self.p_body_base.cpu().numpy()[self.unfreeze_p_np]

        p_skate_ctrl = bp["skate_position_controls_m"].copy()
        if not self.freeze_skates_only:
            p_skate_ctrl[self.unfreeze_s_np] = self.p_skate_base.cpu().numpy()[self.unfreeze_s_np]

        out_dict = dict(bp)
        out_dict.update(
            pelvis_world_m=P_out,
            local_quaternion=quat_out,
            body_position_controls_m=p_body_ctrl,
            body_rotation_controls=body_rot_ctrl,
            body_edge_reference_quaternion=edge_chart_from_quat_controls(align_quaternion_signs(rot_to_quat_np(body_rot_ctrl))),
            skate_position_controls_m=p_skate_ctrl,
            skate_rotation_controls=skate_rot_ctrl,
            skate_edge_reference_quaternion=edge_chart_from_quat_controls(align_quaternion_signs(rot_to_quat_np(skate_rot_ctrl))),
            skate_world_origin_m=O_sk_out,
            skate_world_rotation=R_sk_out,
            blade_endpoints_world_m=blade_out,
            heel_lift_gate=hl_out,
            toe_lift_gate=tl_out,
            contact_state_probabilities=cp_out,
        )
        write_packet(out_npz_path, **out_dict)

        return dict(
            motion_npz=str(out_npz_path),
            motion_sha256=sha256(out_npz_path.read_bytes()).hexdigest(),
            base_motion_sha256=sha256(self.base_motion_path.read_bytes()).hexdigest(),
            batch_id=self.batch_cfg.get("id", "local"),
            active_frames=int(act.sum()),
            unchanged_frames=int((~act).sum()),
            window_pre_closure_gap_max_mm=round(pre_gap_win_mm, 3),
            window_post_closure_gap_max_mm=round(post_gap_win_mm, 3),
            elapsed_s=run_info["elapsed_s"],
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--base-motion", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--batch", type=str, required=True)
    ap.add_argument("--masks-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text("utf8"))
    batches = {b["id"]: b for b in spec["batches"]}
    if args.batch not in batches:
        raise KeyError(f"Batch '{args.batch}' not in {list(batches)}")
    batch_cfg = batches[args.batch]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"{args.batch}_fit_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    refiner = CoupledLocalRefiner(
        args.registration,
        args.bundle,
        args.base_motion,
        spec,
        batch_cfg,
        prog_dir=args.spec.parent,
        masks_dir=args.masks_dir,
    )
    run_info = refiner.run_local(log_path=log_path)
    out_npz = args.output_dir / "coupled_motion.npz"
    summary = refiner.export_refined_motion(out_npz, run_info)
    (args.output_dir / "local_fit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
