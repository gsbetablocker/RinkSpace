"""Read native-PTS refinement observations and select glide windows on CPU.

The solver re-exports these names for existing callers. This module only
decodes the established observation formats and masks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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

        # Support pose_observations schemas (heel_to_toe, extra_visible_runners, free_foot_boxes, upper_limb_readings)
        coco_to_smplx22 = {
            5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21,
            11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8,
        }
        for ht_row in doc.get("heel_to_toe", []):
            if isinstance(ht_row, dict) and int(ht_row.get("pts", -1)) in pts_map and isinstance(ht_row.get("uv"), list) and len(ht_row["uv"]) >= 2 and "foot" in ht_row:
                if str(ht_row.get("role", "fit")).lower() == "excluded":
                    continue
                fi_ht = pts_map[int(ht_row["pts"])]
                f_ht = _map_foot(_side_to_foot(ht_row["foot"]))
                (u0, v0), (u1, v1) = ht_row["uv"][0], ht_row["uv"][-1]
                runner_seg_rows.append([float(fi_ht), float(f_ht), float(u0), float(v0), float(u1), float(v1), 4.8])
                add_skate_pt(fi_ht, f_ht, btail_full_local[f_ht], [u0, v0], 5.6)
                add_skate_pt(fi_ht, f_ht, bpick_local[f_ht], [u1, v1], 5.6)

        for ev_row in doc.get("extra_visible_runners", []):
            if isinstance(ev_row, dict) and int(ev_row.get("pts", -1)) in pts_map and isinstance(ev_row.get("uv"), list) and len(ev_row["uv"]) >= 2 and "foot" in ev_row:
                if str(ev_row.get("role", "fit")).lower() == "excluded":
                    continue
                fi_ev = pts_map[int(ev_row["pts"])]
                f_ev = _map_foot(_side_to_foot(ev_row["foot"]))
                (u0, v0), (u1, v1) = ev_row["uv"][0], ev_row["uv"][-1]
                runner_seg_rows.append([float(fi_ev), float(f_ev), float(u0), float(v0), float(u1), float(v1), 5.0])

        for ffb_row in doc.get("free_foot_boxes", []):
            if isinstance(ffb_row, dict) and int(ffb_row.get("pts", -1)) in pts_map and isinstance(ffb_row.get("bounds"), list) and len(ffb_row["bounds"]) >= 2 and "foot" in ffb_row:
                fi_ffb = pts_map[int(ffb_row["pts"])]
                f_ffb = _map_foot(_side_to_foot(ffb_row["foot"]))
                b0, b1 = np.asarray(ffb_row["bounds"][0], dtype=np.float64), np.asarray(ffb_row["bounds"][-1], dtype=np.float64)
                c_ffb = 0.5 * (b0 + b1)
                sig_ffb = max(0.32 * float(np.max(np.abs(b1 - b0))), 7.5)
                add_skate_pt(fi_ffb, f_ffb, vamp_local[f_ffb], c_ffb, sig_ffb)

        for ul_row in doc.get("upper_limb_readings", []):
            if isinstance(ul_row, dict) and int(ul_row.get("pts", -1)) in pts_map and isinstance(ul_row.get("coco_ids"), list) and isinstance(ul_row.get("uv"), list):
                fi_ul = pts_map[int(ul_row["pts"])]
                for cid_u, uv_u in zip(ul_row["coco_ids"], ul_row["uv"]):
                    if int(cid_u) in coco_to_smplx22 and uv_u is not None:
                        add_body_pt(fi_ul, coco_to_smplx22[int(cid_u)], np.zeros(3), uv_u, 6.5)

        # Support COCO (0..16) + 7-node boot (17..23 left, 24..30 right; local 3=rear steel, 4=front steel, 6=collar)
        # in both doc["records"] and doc["rows"], plus box / box_px / directed_ends / both_ends_in_region schemas!
        paired_steel_ends: dict[tuple[int, int], dict[int, tuple[np.ndarray, float, bool, np.ndarray | None]]] = {}
        feat_row_sources = []
        if isinstance(doc.get("records"), list):
            feat_row_sources.extend(doc["records"])
        if isinstance(doc.get("rows"), list):
            feat_row_sources.extend(
                r for r in doc["rows"]
                if isinstance(r, dict) and ("feature" in r or "box_px" in r or "box" in r or ("foot" in r and "uv" in r and "side" not in r))
            )
        for f_row in feat_row_sources:
            if not isinstance(f_row, dict) or "pts" not in f_row:
                continue
            if str(f_row.get("role", "fit")).lower() == "excluded" or f_row.get("fit") is False:
                continue
            p_f = int(f_row["pts"])
            if p_f not in pts_map or (fn_key, p_f) in excluded_file_pts:
                continue
            fi_f = pts_map[p_f]
            bx_raw = f_row.get("box_px") or f_row.get("box")
            bx_arr = np.asarray(bx_raw, dtype=np.float64) if (isinstance(bx_raw, list) and len(bx_raw) >= 2) else None
            if bx_arr is not None and bx_arr.shape == (2, 2):
                uv_c = 0.5 * (bx_arr[0] + bx_arr[1])
                sig_bx = max(0.35 * float(np.linalg.norm(bx_arr[1] - bx_arr[0])), 4.8)
            elif "uv" in f_row and isinstance(f_row["uv"], list) and len(f_row["uv"]) == 2 and not isinstance(f_row["uv"][0], (list, tuple)):
                uv_c = np.asarray(f_row["uv"], dtype=np.float64)
                sig_bx = max(float(f_row.get("radius_px", f_row.get("sigma_px", 5.5))) * 0.85, 4.8)
            else:
                uv_c = None
                sig_bx = max(float(f_row.get("radius_px", f_row.get("sigma_px", 5.5))) * 0.85, 4.8)

            if "feature" in f_row and isinstance(f_row["feature"], int) and uv_c is not None:
                feat_id = int(f_row["feature"])
                if "foot" not in f_row and 0 <= feat_id <= 16:
                    if feat_id == 0:
                        add_body_pt(fi_f, 15, head_offsets["nose"], uv_c, max(sig_bx, 5.5))
                    elif feat_id in coco_to_smplx22:
                        jid_c = coco_to_smplx22[feat_id]
                        add_body_pt(fi_f, jid_c, np.zeros(3), uv_c, max(sig_bx, 7.5 if jid_c in (4, 5) else 6.5))
                else:
                    if "foot" in f_row:
                        f_idx = _map_foot(_side_to_foot(f_row["foot"]))
                        loc_feat = feat_id - (17 if 17 <= feat_id < 24 else (24 if feat_id >= 24 else 0))
                    elif 17 <= feat_id <= 30:
                        f_idx = _map_foot(0 if feat_id < 24 else 1)
                        loc_feat = feat_id - (17 if feat_id < 24 else 24)
                    else:
                        continue
                    is_end_on = bool(f_row.get("end_on", False))
                    if loc_feat in (3, 4):
                        paired_steel_ends.setdefault((fi_f, f_idx), {})[loc_feat] = (uv_c, sig_bx, is_end_on, bx_arr)
                    elif loc_feat in (0, 6):
                        add_skate_pt(fi_f, f_idx, collar_local[f_idx], uv_c, max(sig_bx, 5.8))
                    elif loc_feat == 1:
                        add_skate_pt(fi_f, f_idx, toe_local[f_idx], uv_c, max(sig_bx, 5.8))
                    elif loc_feat == 2:
                        add_skate_pt(fi_f, f_idx, heel_local[f_idx], uv_c, max(sig_bx, 5.8))
                    elif loc_feat == 5:
                        add_skate_pt(fi_f, f_idx, bpick_local[f_idx], uv_c, max(sig_bx, 5.5))
            elif "foot" in f_row and f_row.get("foot") is not None:
                f_idx = _map_foot(_side_to_foot(f_row["foot"]))
                kind_f = str(f_row.get("kind", "")).lower()
                if kind_f == "both_ends_in_region" and bx_arr is not None and bx_arr.shape == (2, 2):
                    u_lo_b, u_hi_b = float(min(bx_arr[0, 0], bx_arr[1, 0])), float(max(bx_arr[0, 0], bx_arr[1, 0]))
                    v_lo_b, v_hi_b = float(min(bx_arr[0, 1], bx_arr[1, 1])), float(max(bx_arr[0, 1], bx_arr[1, 1]))
                    runner_xspan_rows.append([float(fi_f), float(f_idx), u_lo_b, u_hi_b, 1.0, 5.0])
                    runner_yband_rows.append([float(fi_f), float(f_idx), v_lo_b, v_hi_b, 5.0])
                elif isinstance(f_row.get("uv"), list) and len(f_row["uv"]) >= 2 and isinstance(f_row["uv"][0], (list, tuple)):
                    (u0, v0), (u1, v1) = f_row["uv"][0], f_row["uv"][-1]
                    runner_seg_rows.append([float(fi_f), float(f_idx), float(u0), float(v0), float(u1), float(v1), min(sig_bx, 5.2)])
                    if kind_f == "directed_ends":
                        add_skate_pt(fi_f, f_idx, btail_full_local[f_idx], [u0, v0], max(sig_bx, 5.5))
                        add_skate_pt(fi_f, f_idx, bpick_local[f_idx], [u1, v1], max(sig_bx, 5.5))

        for (fi_ps, f_ps), ends_d in paired_steel_ends.items():
            has3, has4 = (3 in ends_d), (4 in ends_d)
            if has3 and has4 and (ends_d[3][2] or ends_d[4][2]):
                bx_eo = ends_d[3][3] if ends_d[3][3] is not None else ends_d[4][3]
                if bx_eo is not None:
                    u_lo_e, u_hi_e = float(min(bx_eo[0, 0], bx_eo[1, 0])), float(max(bx_eo[0, 0], bx_eo[1, 0]))
                    v_lo_e, v_hi_e = float(min(bx_eo[0, 1], bx_eo[1, 1])), float(max(bx_eo[0, 1], bx_eo[1, 1]))
                    runner_xspan_rows.append([float(fi_ps), float(f_ps), u_lo_e, u_hi_e, 1.0, 5.0])
                    runner_yband_rows.append([float(fi_ps), float(f_ps), v_lo_e, v_hi_e, 5.0])
                else:
                    add_skate_pt(fi_ps, f_ps, bmid_local[f_ps], ends_d[3][0], ends_d[3][1])
            else:
                if has3 and not ends_d[3][2]:
                    add_skate_pt(fi_ps, f_ps, btail_full_local[f_ps], ends_d[3][0], ends_d[3][1])
                if has4 and not ends_d[4][2]:
                    add_skate_pt(fi_ps, f_ps, bpick_local[f_ps], ends_d[4][0], ends_d[4][1])
                if has3 and has4 and not (ends_d[3][2] or ends_d[4][2]):
                    u0_p, v0_p = ends_d[3][0]
                    u1_p, v1_p = ends_d[4][0]
                    sig_p = min(0.5 * (ends_d[3][1] + ends_d[4][1]), 5.2)
                    runner_seg_rows.append([float(fi_ps), float(f_ps), float(u0_p), float(v0_p), float(u1_p), float(v1_p), sig_p])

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


def build_auto_glide_windows(
    times: np.ndarray,
    stream_drops: np.ndarray,
    prog_dir: Path,
    auto_cfg: dict,
    *,
    bundle: dict | None = None,
    spec: dict | None = None,
    base_pkt: dict | None = None,
) -> list[dict]:
    """Declaratively construct pure-glide local refinement windows excluding flights, spins, cuts, drops, and protected spans."""
    n = len(times)
    locked = np.zeros(n, dtype=bool)
    if bundle is not None and bool(auto_cfg.get("lock_bundle_masks", True)):
        for mk in ("spin_zone_mask", "standing_lock_mask", "boots_offscreen_mask"):
            if mk in bundle and len(bundle[mk]) == n:
                locked |= np.asarray(bundle[mk], dtype=bool)
        if "knee_contact_mask" in bundle and len(bundle["knee_contact_mask"]) == n:
            kc = np.asarray(bundle["knee_contact_mask"], dtype=np.float64)
            locked |= (kc.max(axis=1) if kc.ndim > 1 else kc) > 0.35
        cut_pad = float(auto_cfg.get("shot_cut_pad_s", 0.24))
        if cut_pad > 0.0 and "shot_ids" in bundle and len(bundle["shot_ids"]) == n:
            sids = np.asarray(bundle["shot_ids"])
            for ci in (np.flatnonzero(sids[1:] != sids[:-1]) + 1):
                locked |= np.abs(times - float(times[ci])) <= cut_pad

    ev_rel = auto_cfg.get("events_file")
    if ev_rel:
        ev_path = Path(ev_rel) if Path(ev_rel).is_absolute() else (Path(prog_dir) / str(ev_rel))
        ev_doc = json.loads(ev_path.read_text("utf-8"))
        fl_pre = float(auto_cfg.get("flight_pre_pad_s", 0.36))
        fl_post = float(auto_cfg.get("flight_post_pad_s", 0.42))
        sp_pre = float(auto_cfg.get("spin_pre_pad_s", 0.45))
        sp_post = float(auto_cfg.get("spin_post_pad_s", 0.45))
        for fl in ev_doc.get("flights", []):
            locked |= (times >= float(fl["takeoff"][0]) - fl_pre) & (times <= float(fl["landing"][1]) + fl_post)
        for rot in ev_doc.get("rotations", []):
            if rot.get("kind") == "spin":
                locked |= (times >= float(rot["range"][0]) - sp_pre) & (times <= float(rot["range"][1]) + sp_post)

    drop_pad = float(auto_cfg.get("stream_drop_pad_s", 0.30))
    if drop_pad > 0.0:
        if np.any(stream_drops):
            for di in np.flatnonzero(stream_drops):
                locked |= np.abs(times - float(times[di])) <= drop_pad
        if spec is not None:
            tb_s = spec.get("time_base", [1, 12800])
            tb_val = float(tb_s[0]) / float(tb_s[1])
            for dp in spec.get("stream_drop_pts", []):
                p_dp = int(dp["pts"]) if isinstance(dp, dict) else int(dp)
                locked |= np.abs(times - p_dp * tb_val) <= drop_pad

    for ex in auto_cfg.get("exclude_ranges_s", []):
        r = ex["range_s"] if isinstance(ex, dict) else ex
        locked |= (times >= float(r[0]) - 1e-4) & (times <= float(r[1]) + 1e-4)

    high_leg_thr = auto_cfg.get("lock_high_free_leg_above_m")
    if high_leg_thr is not None and base_pkt is not None and "blade_endpoints_world_m" in base_pkt:
        be_bp = np.asarray(base_pkt["blade_endpoints_world_m"], dtype=np.float64)
        if len(be_bp) == n:
            z_max_ft = np.max(np.min(be_bp[:, :, :, 2], axis=2), axis=1)
            hl_pad = float(auto_cfg.get("high_free_leg_pad_s", 0.24))
            for hi in np.flatnonzero(z_max_ft >= float(high_leg_thr)):
                locked |= np.abs(times - float(times[hi])) <= hl_pad

    pad_s = float(auto_cfg.get("pad_s", 0.18))
    min_win_s = float(auto_cfg.get("min_window_s", max(0.85, 2.0 * pad_s + 0.30)))
    uj = auto_cfg.get("unfreeze_joints")
    fr_p = auto_cfg.get("freeze_pelvis")
    fr_sk = auto_cfg.get("freeze_skates")

    free = ~locked
    fd = np.diff(free.astype(np.int8), prepend=0, append=0)
    out_wins: list[dict] = []
    for s_i, e_i in zip(np.flatnonzero(fd == 1), np.flatnonzero(fd == -1) - 1):
        t0_f, t1_f = float(times[s_i]), float(times[e_i])
        if (t1_f - t0_f) < min_win_s:
            continue
        c0 = t0_f + pad_s if s_i > 0 else t0_f
        c1 = t1_f - pad_s if e_i < (n - 1) else t1_f
        if c1 <= c0 + 0.08:
            continue
        w_d: dict = {"core_range_s": [round(c0, 3), round(c1, 3)], "pad_s": pad_s}
        if uj is not None:
            w_d["unfreeze_joints"] = list(uj)
        if fr_p is not None:
            w_d["freeze_pelvis"] = bool(fr_p)
        if fr_sk is not None:
            w_d["freeze_skates"] = bool(fr_sk)
        out_wins.append(w_d)
    return out_wins
