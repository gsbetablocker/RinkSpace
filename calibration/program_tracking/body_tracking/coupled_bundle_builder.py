"""Build zero-holdout coupled body+skate observation & prior bundle on native PTS clock.

Combines calibrated multi-camera geometry, limb-associated RTMW133 + automatic dehazed
RTMW-X foot keypoints, SAM2 `exposed_lower` whole-skate contours, selective per-point
2D self-occlusion filtering, outward-facing overlap mask directions, intrinsic spin/jump
orientation unwrapping, physiologically sanitized priors, and zero-holdout programme event
observations into a self-contained `.npz` input bundle for `coupled_body_skate_fit`.

No event or athlete names are hardcoded.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[3] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp

from .action_clip_input import _official_frames
from .body_prior import SMPLX_MODEL
from .programme_motion_overlay import camera_nodes, optical
from .programme_seed import write_packet
from .programme_skate_assembly import _material_surfaces, complete_equipment, unmounted_geometry
from .programme_world_fit import calibration
from .programme_world_motion import evaluate_fk, quat_matrices
from .skate_binding import NEW_B_TO_OLD
from .skate_template import FT, SkateParameters, _sole_bottom
from .spin_tomography import apply_spin_tomography_to_priors

FLIP_PAIRS_23 = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16),
    (17, 20), (18, 21), (19, 22),
]

_ISU_JUMP_RE = re.compile(r"^\s*([1-4])\s*(Lz|Lo|A|T|S|F)(?:\b|$|[^A-Za-z])", re.IGNORECASE)
_CHOREO_LEAP_TOKENS = ("旋转", "分腿", "劈叉", "小跳", "split", "leap", "hop", "stag", "waltz", "bunny")
_EDGE_JUMP_TOKENS = ("axel", "salchow", "loop")


def _parse_isu_jump(name: str) -> tuple[int, str] | None:
    """Parse a standard ISU jump code (e.g. '3Lz', '2A', '3F', '3T', '3Lo', '3S')."""
    m = _ISU_JUMP_RE.match(str(name).strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2).lower()


def _is_edge_or_choreo_flight(name: str) -> bool:
    """Return True if a flight is an edge jump (A/S/Lo) or non-toe-pick choreographic leap/hop."""
    parsed = _parse_isu_jump(name)
    if parsed is not None:
        _, kind = parsed
        return kind in ("a", "s", "lo")
    low = str(name).lower()
    return any(tok in low for tok in _EDGE_JUMP_TOKENS) or any(tok in low for tok in _CHOREO_LEAP_TOKENS)


def _isotonic_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Exact O(N) Pool Adjacent Violators Algorithm (L2-optimal non-decreasing projection, zero cumulative drift)."""
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        return arr.copy()
    sums: list[float] = []
    counts: list[int] = []
    for val in arr:
        s = float(val)
        c = 1
        while sums and (sums[-1] / counts[-1]) > (s / c):
            s += sums.pop()
            c += counts.pop()
        sums.append(s)
        counts.append(c)
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in zip(sums, counts):
        out[pos : pos + c] = s / c
        pos += c
    return out


def auto_skate_geom_from_smplx(betas: np.ndarray, rest: np.ndarray) -> dict:
    """Derive anatomically proportioned standard figure-skate geometry from neutral SMPL-X foot dimensions."""
    with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
        skin = sm["v_template"] + sm["shapedirs"][:, :, :10] @ np.asarray(betas, dtype=np.float64)
        nj = sm["J_regressor"] @ skin
        owners = sm["weights"].argmax(1)
    pred = nj[1:] - nj[0]
    act = np.asarray(rest, dtype=np.float64)[1:] - np.asarray(rest, dtype=np.float64)[0]
    scale = float(np.sum(pred * act) / np.sum(pred * pred))
    flens, fwids = [], []
    for side in (0, 1):
        foot = (skin[np.isin(owners, [7 + side, 10 + side])] - nj[7 + side]) * scale
        sole = foot[foot[:, 1] < -0.020 * scale]
        heel_skin = sole[sole[:, 2] <= np.quantile(sole[:, 2], 0.18)].mean(0)
        ball_skin = sole[sole[:, 2] >= np.quantile(sole[:, 2], 0.75)].mean(0)
        fwd = ball_skin - heel_skin
        fwd[1] = 0.0
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 1.0, 0.0])
        basis = np.stack((fwd, np.cross(up, fwd), up), axis=1)
        loc = sole @ basis
        flens.append(float(np.quantile(loc[:, 0], 0.995) - np.quantile(loc[:, 0], 0.005)))
        fwids.append(float(np.quantile(loc[:, 1], 0.98) - np.quantile(loc[:, 1], 0.02)))
    return dict(
        sole_length_mm=round((float(np.mean(flens)) + 0.014) * 1000.0, 2),
        sole_width_mm=round((float(np.mean(fwids)) + 0.012) * 1000.0, 2),
        front_mount_height_mm=46.0,
        rear_mount_height_mm=46.0,
        heel_block_height_mm=20.0,
        runner_rear_extension_mm=15.0,
        toe_head_length_mm=24.0,
        blade_web_height_mm=12.0,
        main_rocker_ft=7.0,
        upper_height_scale=1.0,
        cuff_width_mm=-4.0,
        cuff_rear_mm=4.0,
        cuff_front_mm=0.0,
    )


def build_whole_skate_from_rig(betas: np.ndarray, rest: np.ndarray, geom: dict) -> dict:
    """Build one complete whole rigid skate per foot plus exact anatomical foot & straight-blade endpoints."""
    p = SkateParameters.from_registration(geom)
    rise = (.001 * float(geom["upper_rise_mm"]) if "upper_rise_mm" in geom
            else 0.145 * float(geom.get("upper_height_scale", 1.0)))
    upper_profile = (
        (float(geom.get("cuff_front_mm", 0.0)) - float(geom.get("cuff_rear_mm", 0.0))) * 0.001,
        1.0 + float(geom.get("cuff_width_mm", 0.0)) * 0.001 / p.sole_width_m,
    )
    base, frac, x, heights, cuff, upper, mesh, faces, parts, regions = unmounted_geometry(p, rise, upper_profile)
    neutral = np.broadcast_to(mesh @ NEW_B_TO_OLD.T, (2, *mesh.shape)).copy()
    geometry = dict(
        skate_mesh_local_m=neutral,
        skate_mesh_faces=faces.astype(np.int32),
        skate_mesh_parts=parts,
        skate_mesh_regions=regions.astype(np.int32),
        skate_upper_rings=np.int32(len(x)),
    )
    surfaces = _material_surfaces(geometry)
    edge = surfaces["skate_edge_local_m"][0].mean(axis=0) @ NEW_B_TO_OLD
    tip_group = next(k for k in base["contact_point_groups"] if k["id"] == "tooth_tips")
    teeth = np.asarray(tip_group["points"], float)
    tip = teeth[teeth[:, 0].argmax()].copy()
    tip[1] = 0.0
    rings = upper[: len(x) * 6].reshape(-1, 6, 3)
    toe, heel = rings[-1, :2].mean(0), rings[0, :2].mean(0)
    toe[2] -= p.sole_thickness_m
    heel[2] -= p.sole_thickness_m + p.heel_block_height_m
    mount_b = np.stack([
        rings[(frac >= 0.12) & (frac <= 0.43), 3:5].mean((0, 1)),
        toe,
        heel,
        edge[0],
        edge[len(edge) // 2],
        tip,
    ])
    stations = [0, -1, -1, int(np.abs(frac - 0.62).argmin()), cuff, 1, 0]
    shell = np.vstack([rings[stations, ids] for ids in ([0, 0, 4, 4, 4, 4, 4], [1, 1, 3, 3, 3, 3, 3])])

    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        skin = model["v_template"] + model["shapedirs"][:, :, :10] @ betas
        owners = model["weights"].argmax(1)

    mounts, offsets = [], []
    anat_foot_local = np.zeros((2, 3, 3), dtype=np.float64)
    for side in range(2):
        foot = skin[np.isin(owners, [7 + side, 10 + side])] - rest[7 + side]
        sole = foot[foot[:, 1] < -0.020]
        heel_skin = sole[sole[:, 2] <= np.quantile(sole[:, 2], 0.18)].mean(0)
        ball_skin = sole[sole[:, 2] >= np.quantile(sole[:, 2], 0.75)].mean(0)
        forward = ball_skin - heel_skin
        forward[1] = 0.0
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 1.0, 0.0])
        basis = np.stack((forward, np.cross(up, forward), up), axis=1)
        local = sole @ basis
        heel_x = np.quantile(local[:, 0], 0.01) - 0.005
        sole_floor = _sole_bottom(np.clip(local[:, 0] - heel_x, 0.0, p.sole_length_m), p)
        z = np.quantile(local[:, 2] - sole_floor - p.sole_thickness_m, 0.02) - 0.003
        centre_y = np.mean(np.quantile(local[:, 1], [0.02, 0.98]))
        mounts.append(basis)
        offsets.append([heel_x, centre_y, z])

        toe_front = foot[foot[:, 2] >= np.quantile(foot[:, 2], 0.92)]
        heel_back = foot[foot[:, 2] <= np.quantile(foot[:, 2], 0.08)]
        med_sign = -1.0 if side == 0 else 1.0
        med_vals = toe_front[:, 0] * med_sign
        big_toe_pt = toe_front[med_vals >= np.median(med_vals)].mean(0)
        anat_foot_local[side, 0] = toe_front.mean(0)
        anat_foot_local[side, 1] = big_toe_pt
        anat_foot_local[side, 2] = heel_back.mean(0)

    mounts, offsets = np.asarray(mounts), np.asarray(offsets)
    geometry.update(surfaces)
    coordinates = dict(
        skate_mesh_local_m=np.broadcast_to(mesh, (2, *mesh.shape)),
        skate_edge_local_m=surfaces["skate_edge_local_m"] @ NEW_B_TO_OLD,
        skate_cavity_local_m=surfaces["skate_cavity_local_m"] @ NEW_B_TO_OLD,
        mount_local_m=np.stack([mount_b] * 2),
        boot_shell_local_m=np.stack([shell] * 2),
    )
    for name, values in coordinates.items():
        translated = values + offsets.reshape((2,) + (1,) * (values.ndim - 2) + (3,))
        geometry[name] = np.einsum("fij,f...j->f...i", mounts, translated)

    blade_pts_local = np.zeros((2, 4, 3), dtype=np.float64)
    blade_rocker_clear = np.zeros((2, 3), dtype=np.float64)
    for side in range(2):
        edge_mid = geometry["skate_edge_local_m"][side].mean(axis=0)
        z_e = edge_mid[:, 2]
        idx_tail = int(np.argmin(np.abs(z_e - (z_e.min() + 0.018))))
        idx_mid = int(np.argmin(edge_mid[:, 1]))
        target_y = edge_mid[idx_tail, 1]
        front_cands = np.flatnonzero(z_e > edge_mid[idx_mid, 2] + 0.04)
        idx_front = int(front_cands[np.argmin(np.abs(edge_mid[front_cands, 1] - target_y))])
        blade_pts_local[side, 0] = edge_mid[idx_tail]
        blade_pts_local[side, 1] = edge_mid[idx_mid]
        blade_pts_local[side, 2] = edge_mid[idx_front]

        tp_v = geometry["skate_mesh_local_m"][side][np.unique(faces[parts == "toe_pick_head"])]
        pick_score = -tp_v[:, 1] + 0.35 * tp_v[:, 2]
        blade_pts_local[side, 3] = tp_v[np.argmax(pick_score)]

        y_apex = blade_pts_local[side, 1, 1]
        blade_rocker_clear[side] = np.array([
            blade_pts_local[side, 0, 1] - y_apex,
            0.0,
            blade_pts_local[side, 2, 1] - y_apex,
        ])

    geometry["skate_mesh_local_m"] = geometry["skate_mesh_local_m"].astype(np.float32)
    geometry["skate_cavity_local_m"] = geometry["skate_cavity_local_m"].astype(np.float32)
    geometry["skate_edge_local_m"] = geometry["skate_edge_local_m"].astype(np.float32)
    geometry["skate_dimensions_m"] = np.array([
        p.sole_length_m, p.sole_width_m, rise, p.front_mount_height_m,
        p.runner_rear_extension_m, p.toe_head_length_m,
    ], dtype=np.float64)
    geometry["shoe_mount_basis"] = mounts
    geometry["shoe_anchor_local_m"] = -offsets
    geometry["anat_foot_local_m"] = anat_foot_local
    geometry["blade_pts_local_m"] = blade_pts_local
    geometry["blade_rocker_clear_m"] = blade_rocker_clear
    return geometry


def build_whole_skate_from_static(st_pkt: dict) -> dict:
    """Derive whole rigid skate assembly & 4-station blade/foot landmarks from registered athlete packet."""
    eq = complete_equipment(st_pkt)
    betas = np.asarray(st_pkt["betas"], dtype=np.float64)
    rest = np.asarray(st_pkt["rest"], dtype=np.float64)
    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        shaped = model["v_template"] + model["shapedirs"][:, :, :10] @ betas
        nj = model["J_regressor"] @ shaped
        owners = model["weights"].argmax(1)
    pred = nj[1:] - nj[0]
    act = rest[1:] - rest[0]
    scale = float(np.sum(pred * act) / np.sum(pred * pred))

    anat_foot_local = np.zeros((2, 3, 3), dtype=np.float64)
    for side in range(2):
        foot = (shaped[np.isin(owners, [7 + side, 10 + side])] - nj[7 + side]) * scale
        toe_front = foot[foot[:, 2] >= np.quantile(foot[:, 2], 0.92)]
        heel_back = foot[foot[:, 2] <= np.quantile(foot[:, 2], 0.08)]
        med_sign = -1.0 if side == 0 else 1.0
        med_vals = toe_front[:, 0] * med_sign
        big_toe_pt = toe_front[med_vals >= np.median(med_vals)].mean(0)
        anat_foot_local[side, 0] = toe_front.mean(0)
        anat_foot_local[side, 1] = big_toe_pt
        anat_foot_local[side, 2] = heel_back.mean(0)

    faces = np.asarray(eq["skate_mesh_faces"], dtype=np.int32)
    parts = np.asarray(eq["skate_mesh_parts"])
    blade_pts_local = np.zeros((2, 4, 3), dtype=np.float64)
    blade_rocker_clear = np.zeros((2, 3), dtype=np.float64)
    for side in range(2):
        edge_mid = np.asarray(eq["skate_edge_local_m"][side], dtype=np.float64).mean(axis=0)
        z_e = edge_mid[:, 2]
        idx_tail = int(np.argmin(np.abs(z_e - (z_e.min() + 0.018))))
        idx_mid = int(np.argmin(edge_mid[:, 1]))
        z_front_target = max(float(z_e.max() - 0.028), float(edge_mid[idx_mid, 2] + 0.055))
        idx_front = int(np.argmin(np.abs(z_e - z_front_target)))
        blade_pts_local[side, 0] = edge_mid[idx_tail]
        blade_pts_local[side, 1] = edge_mid[idx_mid]
        blade_pts_local[side, 2] = edge_mid[idx_front]

        tp_v = np.asarray(eq["skate_mesh_local_m"][side], dtype=np.float64)[np.unique(faces[parts == "toe_pick_head"])]
        pick_score = -tp_v[:, 1] + 0.35 * tp_v[:, 2]
        blade_pts_local[side, 3] = tp_v[np.argmax(pick_score)]

        y_apex = blade_pts_local[side, 1, 1]
        blade_rocker_clear[side] = np.array([
            blade_pts_local[side, 0, 1] - y_apex,
            0.0,
            blade_pts_local[side, 2, 1] - y_apex,
        ])

    return dict(
        mount_local_m=np.asarray(eq["mount_local_m"], dtype=np.float64),
        boot_shell_local_m=np.asarray(eq["boot_shell_local_m"], dtype=np.float64),
        skate_mesh_local_m=np.asarray(eq["skate_mesh_local_m"], dtype=np.float32),
        skate_mesh_faces=faces,
        skate_mesh_parts=parts,
        skate_mesh_regions=np.asarray(eq["skate_mesh_regions"], dtype=np.int32),
        skate_upper_rings=np.int32(eq["skate_upper_rings"]),
        skate_dimensions_m=np.asarray(eq["skate_dimensions_m"], dtype=np.float64),
        skate_cavity_local_m=np.asarray(eq["skate_cavity_local_m"], dtype=np.float32),
        skate_cavity_faces=np.asarray(eq["skate_cavity_faces"], dtype=np.int32),
        skate_edge_local_m=np.asarray(eq["skate_edge_local_m"], dtype=np.float32),
        anat_foot_local_m=anat_foot_local,
        blade_pts_local_m=blade_pts_local,
        blade_rocker_clear_m=blade_rocker_clear,
    )


def build_whole_skate_from_reference_npz(ref_path: Path, betas: np.ndarray, rest: np.ndarray) -> dict:
    """Extract calibrated athlete whole-skate geometry from either a 'world' packet or an evaluated 'mounted' runtime archive."""
    with np.load(ref_path, allow_pickle=True) as rz:
        pkt = {k: rz[k] for k in rz.files}

    if "skate_mesh_local_m" in pkt or (
        "mount_local_m" in pkt and np.max(np.abs(np.asarray(pkt["mount_local_m"])[:, 4, 0])) >= 1e-4
    ):
        merged = dict(pkt)
        merged.setdefault("betas", betas)
        merged.setdefault("rest", rest)
        return build_whole_skate_from_static(merged)

    req_mounted = {
        "skate_upper_world_mid", "skate_lower_world_mid", "skate_cavity_world_mid",
        "skate_edge_world_mid", "boot_world_mid", "skate_R_world_mid", "native22_world_mid",
        "skate_upper_faces", "skate_lower_faces", "skate_lower_face_parts",
        "skate_upper_region_ids", "skate_cavity_faces",
    }
    missing = req_mounted.difference(pkt)
    if missing:
        raise ValueError(f"Skate reference {ref_path} lacks required local or mounted skate arrays: {sorted(missing)}")

    fi0 = 0
    if "footwear_binding_applied_mask" in pkt and np.any(pkt["footwear_binding_applied_mask"]):
        fi0 = int(np.flatnonzero(pkt["footwear_binding_applied_mask"])[0])

    R_B_w = np.asarray(pkt["skate_R_world_mid"][fi0], dtype=np.float64)  # (2, 3, 3)
    R_ank_frame = np.einsum("fij,kj->fik", R_B_w, NEW_B_TO_OLD)
    if "Q_world_mid" in pkt and "local_R_mid" in pkt:
        with np.load(SMPLX_MODEL, allow_pickle=False) as sm_k:
            kintree = sm_k["kintree_table"][0, :22].astype(int)
        rw0 = np.zeros((22, 3, 3), dtype=np.float64)
        rw0[0] = np.asarray(pkt["Q_world_mid"][fi0], dtype=np.float64)
        loc0 = np.asarray(pkt["local_R_mid"][fi0], dtype=np.float64)
        for j_k in range(1, 22):
            rw0[j_k] = rw0[kintree[j_k]] @ (loc0[j_k - 1] if loc0.shape[0] == 21 else loc0[j_k])
        R_ank_frame = rw0[[7, 8]]
    elif "footwear_binding_json" in pkt:
        fb_raw0 = pkt["footwear_binding_json"].item() if hasattr(pkt["footwear_binding_json"], "item") else str(pkt["footwear_binding_json"])
        fb_doc0 = json.loads(fb_raw0)
        if "T_FB" in fb_doc0:
            r_fb0 = np.asarray(fb_doc0["T_FB"], dtype=np.float64)[:, :3, :3]
            R_ank_frame = np.einsum("fij,fkj->fik", R_B_w, r_fb0)
    j22_0 = np.asarray(pkt["native22_world_mid"][fi0], dtype=np.float64)
    up_faces = np.asarray(pkt["skate_upper_faces"], dtype=np.int32)
    low_faces = np.asarray(pkt["skate_lower_faces"], dtype=np.int32)
    low_parts = np.asarray(pkt["skate_lower_face_parts"])
    up_n = int(pkt["skate_upper_world_mid"].shape[2])
    rings_n = (up_n - 4) // 6

    meshes, edges, cavs, shells, mounts = [], [], [], [], []
    for side, jid in ((0, 7), (1, 8)):
        ank = j22_0[jid]
        Rsk = R_ank_frame[side]
        up_l = (np.asarray(pkt["skate_upper_world_mid"][fi0, side], dtype=np.float64) - ank) @ Rsk
        low_l = (np.asarray(pkt["skate_lower_world_mid"][fi0, side], dtype=np.float64) - ank) @ Rsk
        cav_l = (np.asarray(pkt["skate_cavity_world_mid"][fi0, side], dtype=np.float64) - ank) @ Rsk
        ed_l = np.einsum(
            "eki,ij->ekj",
            np.asarray(pkt["skate_edge_world_mid"][fi0, side], dtype=np.float64) - ank[None, None, :],
            Rsk,
        )
        bt_l = (np.asarray(pkt["boot_world_mid"][fi0, side], dtype=np.float64) - ank) @ Rsk
        meshes.append(np.vstack([up_l, low_l]))
        edges.append(ed_l)
        cavs.append(cav_l)
        shells.append(bt_l)

        ed_mid = ed_l.mean(axis=0)
        tp_v = low_l[np.unique(low_faces[low_parts == "toe_pick_head"])]
        pick_pt = tp_v[np.argmax(-tp_v[:, 1] + 0.35 * tp_v[:, 2])]
        rings = up_l[: rings_n * 6].reshape(rings_n, 6, 3)
        c_lo, c_hi = max(1, int(round(0.15 * rings_n))), max(2, int(round(0.46 * rings_n)))
        collar_pt = rings[c_lo : c_hi + 1, 3:5].mean(axis=(0, 1))
        out_v = low_l[np.unique(low_faces[low_parts == "outsole"])]
        toe_pt = out_v[out_v[:, 2] >= np.quantile(out_v[:, 2], 0.92)].mean(axis=0)
        hb_v = low_l[np.unique(low_faces[low_parts == "heel_block"])]
        heel_pt = hb_v[hb_v[:, 1] <= np.quantile(hb_v[:, 1], 0.25)].mean(axis=0)
        mounts.append(np.stack([collar_pt, toe_pt, heel_pt, ed_mid[0], ed_mid[len(ed_mid) // 2], pick_pt]))

    dims_m = None
    if "footwear_binding_json" in pkt:
        fb_raw = pkt["footwear_binding_json"].item() if hasattr(pkt["footwear_binding_json"], "item") else str(pkt["footwear_binding_json"])
        fb_doc = json.loads(fb_raw)
        sp = fb_doc.get("shape_parameters", {})
        up_sc = float(fb_doc.get("parameter_provenance", {}).get("shared_upper_height_scale", 1.0))
        if "sole_length_m" in sp and "sole_width_m" in sp and "front_mount_height_m" in sp:
            dims_m = np.array([
                float(sp["sole_length_m"]),
                float(sp["sole_width_m"]),
                0.145 * up_sc,
                float(sp["front_mount_height_m"]),
                0.015,
                0.024,
            ], dtype=np.float64)
    if dims_m is None:
        m_arr = np.stack(mounts)
        sh_arr = np.stack(shells)
        _, toe_m, heel_m, tail_m, mid_m, pick_m = m_arr.mean(axis=0)
        dims_m = np.array([
            float(toe_m[2] - heel_m[2]),
            float(np.ptp(sh_arr[:, :, 0], axis=1).mean()),
            float((m_arr[:, 0, 1] - m_arr[:, 1, 1]).mean()),
            float(0.5 * (toe_m[1] + heel_m[1]) - mid_m[1]),
            float(heel_m[2] - tail_m[2]),
            float(pick_m[2] - toe_m[2]),
        ], dtype=np.float64)

    assembled = dict(
        betas=betas,
        rest=rest,
        mount_local_m=np.stack(mounts),
        boot_shell_local_m=np.stack(shells),
        skate_mesh_local_m=np.stack(meshes).astype(np.float32),
        skate_mesh_faces=np.vstack([up_faces, low_faces + up_n]).astype(np.int32),
        skate_mesh_parts=np.r_[np.repeat("upper", len(up_faces)), low_parts],
        skate_mesh_regions=np.r_[
            np.asarray(pkt["skate_upper_region_ids"], dtype=np.int32),
            np.full(len(low_faces), -1, dtype=np.int32),
        ].astype(np.int32),
        skate_upper_rings=np.int32(rings_n),
        skate_dimensions_m=dims_m,
        skate_cavity_local_m=np.stack(cavs).astype(np.float32),
        skate_cavity_faces=np.asarray(pkt["skate_cavity_faces"], dtype=np.int32),
        skate_edge_local_m=np.stack(edges).astype(np.float32),
    )
    return build_whole_skate_from_static(assembled)


def load_body_observations_general(
    inputs_dir: Path | None,
    body_obs_path: Path | None,
    idx: np.ndarray,
    pts: np.ndarray,
    betas: np.ndarray,
    rest: np.ndarray,
) -> dict:
    """Load 13-slot native body observations + optional face/silhouette across upstream cache schemas."""
    path = body_obs_path
    if path is None and inputs_dir is not None:
        for cand in ("body_observations.npz", "body_action_rest_markers_cuff.npz"):
            if (inputs_dir / cand).is_file():
                path = inputs_dir / cand
                break
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Could not locate body observations in {inputs_dir} or {body_obs_path}")

    n = len(pts)
    with np.load(path, allow_pickle=False) as bo:
        np.testing.assert_array_equal(bo["pts"][idx], pts)
        if "native_joint_ids" in bo and "body_uv" in bo:
            native_joint_ids = bo["native_joint_ids"][:13].astype(np.int32)
            body_uv = bo["body_uv"][idx, :13].astype(np.float32).copy()
            body_conf = bo["body_confidence"][idx, :13].astype(np.float32).copy()
            joint_offsets = bo["joint_offsets"][idx, :13].astype(np.float32)
        elif "joint_ids" in bo and "pose" in bo:
            jids = bo["joint_ids"].astype(np.int32)
            if len(jids) >= 13 and int(jids[0]) == 15:
                native_joint_ids = jids[:13]
                body_uv = bo["pose"][idx, :13].astype(np.float32).copy()
                body_conf = bo["confidence"][idx, :13].astype(np.float32).copy()
                joint_offsets = bo["joint_offsets"][idx, :13].astype(np.float32)
            elif len(jids) == 12 and "coco23" in bo:
                with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
                    shaped = sm["v_template"] + sm["shapedirs"][:, :, :10] @ betas
                    nj = sm["J_regressor"] @ shaped
                pred, act = nj[1:] - nj[0], rest[1:] - rest[0]
                sc = float(np.sum(pred * act) / np.sum(pred * pred))
                nose_off = ((shaped[9120] - nj[15]) * sc).astype(np.float32)
                native_joint_ids = np.r_[np.int32(15), jids].astype(np.int32)
                c23 = bo["coco23"][idx]
                pose12 = bo["pose"][idx].astype(np.float32)
                conf12 = bo["confidence"][idx].astype(np.float32)
                nose_uv = c23[:, 0:1, :2].astype(np.float32)
                nose_cf = c23[:, 0:1, 2].astype(np.float32).copy()
                # Suppress unassociated coco23 nose detections when 12-joint body tracker dropped the subject
                torso_valid = (conf12[:, [0, 1, 6, 7]] > 0.25) & np.isfinite(pose12[:, [0, 1, 6, 7]]).all(axis=-1)
                no_torso_anchor = torso_valid.sum(axis=1) == 0
                nose_cf[no_torso_anchor, 0] = 0.0
                sh_ok = (conf12[:, 0:2] > 0.25) & np.isfinite(pose12[:, 0:2]).all(axis=-1)
                has_sh = sh_ok.any(axis=1)
                for gi_sh in np.flatnonzero(has_sh & (nose_cf[:, 0] > 0.0)):
                    sh_pts = pose12[gi_sh, 0:2][sh_ok[gi_sh]]
                    sh_ctr = sh_pts.mean(axis=0)
                    sh_span = float(np.linalg.norm(pose12[gi_sh, 0] - pose12[gi_sh, 1])) if sh_ok[gi_sh].all() else 45.0
                    if np.linalg.norm(nose_uv[gi_sh, 0] - sh_ctr) > max(1.8 * sh_span + 55.0, 155.0):
                        nose_cf[gi_sh, 0] = 0.0
                body_uv = np.concatenate([nose_uv, pose12], axis=1)
                body_conf = np.concatenate([nose_cf, conf12], axis=1)
                joint_offsets = np.concatenate([np.broadcast_to(nose_off[None, None, :], (n, 1, 3)), bo["joint_offsets"][idx].astype(np.float32)], axis=1)
            else:
                raise ValueError(f"Unsupported joint_ids layout in {path}: {jids}")
        else:
            raise ValueError(f"Unsupported body observations schema in {path}")

        if "source_face_uv" in bo:
            face_uv = bo["source_face_uv"][idx].astype(np.float32)
            face_conf = bo["source_face_confidence"][idx].astype(np.float32)
        elif "coco23" in bo:
            face_uv = bo["coco23"][idx, 1:5, :2].astype(np.float32)
            face_conf = bo["coco23"][idx, 1:5, 2].astype(np.float32).copy()
            face_conf[body_conf[:, 0] <= 0.05] = 0.0
        else:
            face_uv = np.zeros((n, 4, 2), dtype=np.float32)
            face_conf = np.zeros((n, 4), dtype=np.float32)

        if "silhouette_bits" in bo:
            sil_roi = bo["silhouette_roi"][idx].astype(np.float32)
            sil_bits = bo["silhouette_bits"][idx]
            sil_qual = bo["silhouette_quality"][idx].astype(np.float32)
        else:
            sil_roi = np.zeros((n, 3), dtype=np.float32)
            sil_bits = np.zeros((n, 128, 16), dtype=np.uint8)
            sil_qual = np.zeros(n, dtype=np.float32)

    return dict(
        native_joint_ids=native_joint_ids,
        body_uv=body_uv,
        body_conf=body_conf,
        joint_offsets=joint_offsets,
        face_uv=face_uv,
        face_conf=face_conf,
        sil_roi=sil_roi,
        sil_bits=sil_bits,
        sil_qual=sil_qual,
    )


def load_pose_priors_general(
    inputs_dir: Path | None,
    pose_priors_path: Path | None,
    idx: np.ndarray,
    pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Load world-aligned 3D pose priors across GVHMR / segmented / ExMR camera-prior schemas."""
    path = pose_priors_path
    if path is None and inputs_dir is not None:
        for cand in ("pose_priors.npz", "body_priors_segmented.npz", "exmr_final_qualified.npz", "camera_prior_qualified.npz"):
            if (inputs_dir / cand).is_file():
                path = inputs_dir / cand
                break
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Could not locate pose priors in {inputs_dir} or {pose_priors_path}")

    with np.load(path, allow_pickle=False) as pp:
        np.testing.assert_array_equal(pp["pts"][idx], pts)
        cv_raw = pp["crop_valid"][idx]
        crop_valid = (cv_raw.mean(axis=-1) > 0.5) if cv_raw.ndim == 2 else (cv_raw > 0.5)
        if "prior_root" in pp and "prior" in pp:
            raw_root = pp["prior_root"][idx].astype(np.float64)
            raw_prior = pp["prior"][idx].astype(np.float64)
        elif "body_pose" in pp and "global_orient" in pp and "R_w2c" in pp:
            raw_prior = Rotation.from_rotvec(pp["body_pose"][idx].astype(np.float64).reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
            raw_root = pp["R_w2c"][idx].astype(np.float64).swapaxes(-1, -2) @ Rotation.from_rotvec(pp["global_orient"][idx].astype(np.float64)).as_matrix()
        else:
            raise ValueError(f"Unsupported pose priors schema in {path}")
        raw_pelvis = pp["gvhmr_pelvis_subject_world_m"][idx].astype(np.float64) if "gvhmr_pelvis_subject_world_m" in pp else None

    return crop_valid, raw_root, raw_prior, raw_pelvis


def upright_root_matrix(yaw_rad: np.ndarray) -> np.ndarray:
    """Exact SO(3) upright SMPL-X root rotation in RinkSpace world (+Z up): body +Y -> world +Z, body +X -> [cos, sin, 0]."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    z = np.zeros_like(c)
    o = np.ones_like(c)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([s, z, -c], axis=-1),
        np.stack([z, o, z], axis=-1),
    ], axis=-2)


def sanitize_spin_local_pose(loc21: np.ndarray, limb_sigma: float = 1.1) -> np.ndarray:
    """Project local 21-joint rotations onto smooth, kink-free elite figure-skating physiological bounds."""
    out = loc21.copy()
    # Spine segments (indices 2, 5, 8 in 21-joint array = joints 3, 6, 9):
    # Redistribute cumulative trunk curve evenly across the 3 segments and clamp each strictly!
    r_s1, r_s2, r_s3 = out[:, 2], out[:, 5], out[:, 8]
    r_trunk = np.einsum("nij,njk,nkl->nil", r_s1, r_s2, r_s3)
    rv_total = Rotation.from_matrix(r_trunk).as_rotvec()
    for c in range(3):
        rv_total[:, c] = gaussian_filter1d(rv_total[:, c], sigma=1.4)
    rv_each = rv_total / 3.0
    rv_each[:, 0] = np.clip(rv_each[:, 0], np.deg2rad(-22.0), np.deg2rad(26.0))
    rv_each[:, 1] = np.clip(rv_each[:, 1], np.deg2rad(-13.5), np.deg2rad(13.5))
    rv_each[:, 2] = np.clip(rv_each[:, 2], np.deg2rad(-13.5), np.deg2rad(13.5))
    r_seg = Rotation.from_rotvec(rv_each).as_matrix()
    out[:, 2] = r_seg
    out[:, 5] = r_seg
    out[:, 8] = r_seg

    # Neck (idx 11 = joint 12), Collars (idx 12, 13 = joints 13, 14), Head (idx 14 = joint 15):
    r_col_L_old = out[:, 12].copy()
    r_col_R_old = out[:, 13].copy()
    for idx_j, lim_x, lim_y, lim_z in [
        (11, (-30.0, 26.0), (-26.0, 26.0), (-16.0, 16.0)),
        (12, (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0)),
        (13, (-14.0, 14.0), (-14.0, 14.0), (-14.0, 14.0)),
        (14, (-32.0, 26.0), (-32.0, 32.0), (-18.0, 18.0)),
    ]:
        rv = Rotation.from_matrix(out[:, idx_j]).as_rotvec()
        for c in range(3):
            rv[:, c] = gaussian_filter1d(rv[:, c], sigma=1.4)
        rv[:, 0] = np.clip(rv[:, 0], np.deg2rad(lim_x[0]), np.deg2rad(lim_x[1]))
        rv[:, 1] = np.clip(rv[:, 1], np.deg2rad(lim_y[0]), np.deg2rad(lim_y[1]))
        rv[:, 2] = np.clip(rv[:, 2], np.deg2rad(lim_z[0]), np.deg2rad(lim_z[1]))
        out[:, idx_j] = Rotation.from_rotvec(rv).as_matrix()
    # Transfer residual collar rotation into child shoulders (15, 16) so world upper-arm/elbow tuck stays exact!
    out[:, 15] = np.einsum("nji,njk,nkl->nil", out[:, 12], r_col_L_old, out[:, 15])
    out[:, 16] = np.einsum("nji,njk,nkl->nil", out[:, 13], r_col_R_old, out[:, 16])

    # Smooth hip/knee/arm trajectories slightly to remove any 1-frame jitter while preserving full Camel/Sit/Biellmann range
    for idx_j in (0, 1, 3, 4, 6, 7, 15, 16, 17, 18, 19, 20):
        q = Rotation.from_matrix(out[:, idx_j]).as_quat()
        for k in range(1, len(q)):
            if np.dot(q[k - 1], q[k]) < 0.0:
                q[k] *= -1.0
        if limb_sigma > 0.0:
            for c in range(4):
                q[:, c] = gaussian_filter1d(q[:, c], sigma=limb_sigma)
        q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-8)
        out[:, idx_j] = Rotation.from_quat(q).as_matrix()
    return out


def dehaze_mist_crop(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(6, 6))
    enh = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blend = cv2.addWeighted(enh, 0.65, bgr, 0.35, 0)
    blur = cv2.GaussianBlur(blend, (0, 0), 1.4)
    return cv2.addWeighted(blend, 1.30, blur, -0.30, 0)


def extract_dehazed_rtmwx_auto(
    source_video: Path,
    pts: np.ndarray,
    times_s: np.ndarray,
    ref_body_uv: np.ndarray,
    rtm_kps: np.ndarray,
    jump_brackets_s: np.ndarray,
    onnx_path: Path,
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Automatically run dehazed RTMW-X (384x288 3-way TTA) on jump windows & weak-contrast mist frames."""
    need = np.zeros(len(pts), dtype=bool)
    for br in jump_brackets_s:
        t0, t1 = float(br[0, 0]) - 0.85, float(br[1, 1]) + 0.85
        need |= (times_s >= t0) & (times_s <= t1)
    # Also include any frame where knees are clearly in-frame but RTMW foot confidence dropped (< 3.2) due to mist/glare
    knees_in = (
        (rtm_kps[:, 13, 2] > 2.5) & (rtm_kps[:, 14, 2] > 2.5)
        & (rtm_kps[:, 13, 1] < 980.0) & (rtm_kps[:, 14, 1] < 980.0)
    )
    weak_foot = (np.minimum(rtm_kps[:, 17, 2], rtm_kps[:, 19, 2]) < 3.1) | (np.minimum(rtm_kps[:, 20, 2], rtm_kps[:, 22, 2]) < 3.1)
    need |= knees_in & weak_foot
    target_idx = np.flatnonzero(need)
    if len(target_idx) == 0 or not onnx_path.is_file():
        return np.zeros(0, dtype=np.int32), np.zeros((0, 23, 3), dtype=np.float32)

    pts_digest = sha256(pts[target_idx].tobytes()).hexdigest()[:16]
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cz:
            if str(cz.get("pts_digest", "")) == pts_digest and len(cz["kps23"]) == len(target_idx):
                print(f"  Loaded cached dehazed RTMW-X ({len(target_idx)} frames) from {cache_path.name}")
                return target_idx, cz["kps23"].astype(np.float32)

    from .programme_seed import _open_rtmw_session
    sess = _open_rtmw_session(onnx_path)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    kps23_all = np.zeros((len(target_idx), 23, 3), dtype=np.float32)
    raw_iter = _official_frames(source_video, pts[target_idx])
    print(f"  Running automatic dehazed RTMW-X TTA on {len(target_idx)} jump/mist frames...")
    for k_loc, (stamp, raw_bgr) in enumerate(raw_iter):
        gi = int(target_idx[k_loc])
        assert int(stamp) == int(pts[gi])
        vb = ref_body_uv[gi][np.isfinite(ref_body_uv[gi]).all(-1)]
        if len(vb) == 0:
            vb = rtm_kps[gi, :17, :2]
        lo, hi = vb.min(0), vb.max(0)
        center = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]) + 28.0])
        box_h = max(360.0, float(hi[1] - lo[1]) * 1.48)
        box_w = box_h * (288.0 / 384.0)
        x0 = center[0] - 0.5 * box_w
        y0 = center[1] - 0.5 * box_h
        sx = 288.0 / box_w
        sy = 384.0 / box_h
        M = np.array([[sx, 0.0, -x0 * sx], [0.0, sy, -y0 * sy]], dtype=np.float32)
        crop = cv2.warpAffine(raw_bgr, M, (288, 384), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        crop_enh = dehaze_mist_crop(crop)

        rgb0 = cv2.cvtColor(crop_enh, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb1 = rgb0[:, ::-1, :].copy()
        rgb2 = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = np.stack([(im - mean) / std for im in (rgb0, rgb1, rgb2)], axis=0).transpose(0, 3, 1, 2)

        sx_out, sy_out = sess.run(None, {"input": inp})
        sx0, sy0 = sx_out[0, :23], sy_out[0, :23]
        sx1, sy1 = sx_out[1, :23, ::-1].copy(), sy_out[1, :23].copy()
        for a, b in FLIP_PAIRS_23:
            sx1[[a, b]] = sx1[[b, a]]
            sy1[[a, b]] = sy1[[b, a]]
        sx_ens = 0.45 * sx0 + 0.35 * sx1 + 0.20 * sx_out[2, :23]
        sy_ens = 0.45 * sy0 + 0.35 * sy1 + 0.20 * sy_out[2, :23]

        px = np.argmax(sx_ens, axis=-1)
        py = np.argmax(sy_ens, axis=-1)
        sc = np.minimum(sx_ens[np.arange(23), px], sy_ens[np.arange(23), py])
        u_sub = np.zeros(23, dtype=np.float32)
        v_sub = np.zeros(23, dtype=np.float32)
        for j in range(23):
            ia, ib = max(0, px[j] - 3), min(576, px[j] + 4)
            wx = np.exp((sx_ens[j, ia:ib] - sx_ens[j, px[j]]) * 4.0)
            u_sub[j] = (np.sum(np.arange(ia, ib) * wx) / np.sum(wx)) * 0.5
            ja, jb = max(0, py[j] - 3), min(768, py[j] + 4)
            wy = np.exp((sy_ens[j, ja:jb] - sy_ens[j, py[j]]) * 4.0)
            v_sub[j] = (np.sum(np.arange(ja, jb) * wy) / np.sum(wy)) * 0.5
        kps23_all[k_loc, :, 0] = x0 + u_sub / sx
        kps23_all[k_loc, :, 1] = y0 + v_sub / sy
        kps23_all[k_loc, :, 2] = sc

    np.savez_compressed(cache_path, pts_digest=pts_digest, pts=pts[target_idx], kps23=kps23_all)
    print(f"  Saved dehazed RTMW-X cache to {cache_path.name}")
    return target_idx, kps23_all


def detect_refined_flights_and_toepicks(
    times_s: np.ndarray,
    jump_names: list[str],
    raw_brackets_s: np.ndarray,
    takeoff_feet: list[int | None],
    edge_only_flags: list[bool],
    rtm_kps: np.ndarray,
):
    """Refine airborne takeoff/landing frames and stationary toe-pick fulcrums from RTMW133 foot trajectories."""
    refined = raw_brackets_s.copy()
    toe_picks = []
    toe_L_v = 0.5 * (rtm_kps[:, 17, 1] + rtm_kps[:, 18, 1])
    toe_R_v = 0.5 * (rtm_kps[:, 20, 1] + rtm_kps[:, 21, 1])
    hl_L_v = rtm_kps[:, 19, 1]
    hl_R_v = rtm_kps[:, 22, 1]
    low_foot_v = np.maximum(np.maximum(toe_L_v, hl_L_v), np.maximum(toe_R_v, hl_R_v))

    for j_idx, (name, br) in enumerate(zip(jump_names, raw_brackets_s)):
        t_t0, t_t1 = float(br[0, 0]), float(br[0, 1])
        t_l0, t_l1 = float(br[1, 0]), float(br[1, 1])
        if t_l1 < times_s[0] or t_t0 > times_s[-1]:
            continue
        mid_win = np.flatnonzero((times_s >= t_t0 + 0.04) & (times_s <= t_l0 - 0.04))
        hip_v = median_filter(0.5 * (rtm_kps[:, 11, 1] + rtm_kps[:, 12, 1]), size=3)
        apex_idx = int(mid_win[np.argmin(hip_v[mid_win])]) if len(mid_win) else int(np.searchsorted(times_s, 0.5 * (t_t1 + t_l0)))
        t_apex = float(times_s[apex_idx])

        post_f = (times_s >= t_l1 - 0.02) & (times_s <= t_l1 + 0.24)
        v_ice_post = float(np.percentile(low_foot_v[post_f], 70)) if post_f.any() else float(low_foot_v[apex_idx] + 40.0)
        cand_land = np.flatnonzero((times_s >= t_l0 - 0.02) & (times_s <= t_l1 + 0.06))
        touched = [k for k in cand_land if low_foot_v[k] >= v_ice_post - 11.0]
        first_land_idx = touched[0] if touched else int(np.searchsorted(times_s, 0.5 * (t_l0 + t_l1)))
        t_first_touch = float(times_s[first_land_idx])

        pre_f = (times_s >= t_t0 - 0.16) & (times_s <= t_t0 + 0.02)
        v_ice_pre = float(np.percentile(low_foot_v[pre_f], 75)) if pre_f.any() else v_ice_post
        cand_take = np.flatnonzero((times_s >= t_t0) & (times_s <= t_t1 + 0.04))
        lifted = [k for k in cand_take if low_foot_v[k] < v_ice_pre - 12.0]
        idx_t1 = int(np.searchsorted(times_s, t_t1 - 0.005))
        first_air_idx = max(lifted[0], idx_t1) if lifted else idx_t1
        t_last_ice = float(times_s[max(0, first_air_idx - 1)])

        refined[j_idx, 0] = [t_last_ice - 0.04, t_last_ice + 0.005]
        refined[j_idx, 1] = [t_first_touch - 0.005, t_first_touch + 0.04]
        print(f"  Refined flight {name}: last_ice={t_last_ice:.2f}s, apex={t_apex:.2f}s, "
              f"air=[{times_s[first_air_idx]:.2f}..{times_s[max(first_air_idx, first_land_idx-1)]:.2f}s] "
              f"({max(0, first_land_idx - first_air_idx)}f), first_touch={t_first_touch:.2f}s")

        if edge_only_flags[j_idx]:
            continue
        win_tp = np.flatnonzero((times_s >= t_last_ice - 0.12) & (times_s <= t_last_ice + 0.005))
        if len(win_tp) < 2:
            continue
        toe_L_xy = 0.5 * (rtm_kps[win_tp, 17, :2] + rtm_kps[win_tp, 18, :2])
        toe_R_xy = 0.5 * (rtm_kps[win_tp, 20, :2] + rtm_kps[win_tp, 21, :2])
        pitch_L = float(np.median(toe_L_v[win_tp] - hl_L_v[win_tp]))
        pitch_R = float(np.median(toe_R_v[win_tp] - hl_R_v[win_tp]))
        disp_L = float(np.linalg.norm(toe_L_xy[-1] - toe_L_xy[0]))
        disp_R = float(np.linalg.norm(toe_R_xy[-1] - toe_R_xy[0]))
        known_tf = takeoff_feet[j_idx]
        if known_tf is not None:
            p_val = pitch_L if known_tf == 0 else pitch_R
            d_val = disp_L if known_tf == 0 else disp_R
            if p_val > 10.0:
                toe_picks.append([float(known_tf), float(times_s[win_tp[0]]), t_last_ice + 0.005])
                print(f"    Toe-pick pivot ({'Left' if known_tf == 0 else 'Right'}) for {name}: "
                      f"[{times_s[win_tp[0]]:.2f}..{t_last_ice:.2f}s] (pitch={p_val:.1f}px, disp={d_val:.1f}px)")
        else:
            cands_tp = []
            if pitch_L > 14.0 and np.max(toe_L_v[win_tp]) > v_ice_pre - 28.0:
                cands_tp.append((disp_L - 0.8 * pitch_L, 0, pitch_L, disp_L))
            if pitch_R > 14.0 and np.max(toe_R_v[win_tp]) > v_ice_pre - 28.0:
                cands_tp.append((disp_R - 0.8 * pitch_R, 1, pitch_R, disp_R))
            if cands_tp:
                cands_tp.sort(key=lambda x: x[0])
                _, pick_f, p_val, d_val = cands_tp[0]
                toe_picks.append([float(pick_f), float(times_s[win_tp[0]]), t_last_ice + 0.005])
                print(f"    Toe-pick pivot ({'Left' if pick_f == 0 else 'Right'}) for {name}: "
                      f"[{times_s[win_tp[0]]:.2f}..{t_last_ice:.2f}s]")

    tp_arr = np.asarray(toe_picks, dtype=np.float64) if toe_picks else np.zeros((0, 3), dtype=np.float64)
    return refined, tp_arr


def _swing_rot_vec(a_unit: np.ndarray, v_unit: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation matrices taking unit vector a_unit (3,) to unit vectors v_unit (N,3)."""
    a_b = np.broadcast_to(a_unit, v_unit.shape)
    cr = np.cross(a_b, v_unit)
    dt = np.clip((a_b * v_unit).sum(-1), -1.0, 1.0)
    sn = np.linalg.norm(cr, axis=-1)
    ang = np.arctan2(sn, dt)
    perp = np.array([1.0, 0.0, 0.0]) if abs(a_unit[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    perp = perp - np.dot(perp, a_unit) * a_unit
    perp /= np.linalg.norm(perp)
    ax = np.where(sn[:, None] > 1e-7, cr / np.maximum(sn[:, None], 1e-7), perp[None, :])
    return Rotation.from_rotvec(ax * ang[:, None]).as_matrix()


def sanitize_legs_anatomically(
    root_R: np.ndarray,
    local21: np.ndarray,
    rest: np.ndarray,
    parents: np.ndarray,
    mass_ids: np.ndarray,
    mass_offsets: np.ndarray,
    mass_fraction: np.ndarray,
    mount_local_m: np.ndarray,
) -> np.ndarray:
    """Reconstruct anatomically untwisted (L_hip, R_hip, L_knee, R_knee, L_ankle, R_ankle)
    across all frames so no straight-leg or spin prior ever injects +-180 deg shaft twists.
    """
    n = len(root_R)
    loc55 = np.broadcast_to(np.eye(3), (n, 55, 3, 3)).copy()
    loc55[:, 0] = root_R
    loc55[:, 1:22] = local21
    J_w, R_w, _, _ = evaluate_fk(
        np.zeros((n, 3)), loc55,
        dict(rest=rest, parents=parents, mass_ids=mass_ids, mass_offsets=mass_offsets, mass_fraction=mass_fraction),
        mount_local_m,
    )
    out = local21.copy()
    specs = [
        (0, 1, 4, 7, -56.0, +24.0, -20.0),
        (1, 2, 5, 8, -24.0, +56.0, +20.0),
    ]
    for _side, j_h, j_k, j_a, t_lo, t_hi, t_nat in specs:
        b_th = rest[j_k] - rest[j_h]
        b_sh = rest[j_a] - rest[j_k]
        L_th = float(np.linalg.norm(b_th))
        L_sh = float(np.linalg.norm(b_sh))
        u_th0 = b_th / L_th

        d_hk_pelv = np.einsum("nji,nj->ni", root_R, J_w[:, j_k] - J_w[:, j_h])
        d_ha_pelv = np.einsum("nji,nj->ni", root_R, J_w[:, j_a] - J_w[:, j_h])
        dist = np.linalg.norm(d_ha_pelv, axis=-1).clip(abs(L_th - L_sh) + 0.015, 0.998 * (L_th + L_sh))

        cos_k = np.clip((L_th**2 + L_sh**2 - dist**2) / (2.0 * L_th * L_sh), -1.0, 1.0)
        theta_k = np.pi - np.arccos(cos_k)
        R_knee_clean = Rotation.from_rotvec(np.column_stack([theta_k, np.zeros(n), np.zeros(n)])).as_matrix()

        R_hip_in = local21[:, j_h - 1]
        u_th_cur = d_hk_pelv / np.linalg.norm(d_hk_pelv, axis=-1, keepdims=True).clip(1e-6)
        R_sw_cur = _swing_rot_vec(u_th0, u_th_cur)
        R_tw_cur = np.einsum("nji,njk->nik", R_sw_cur, R_hip_in)
        tau_cur = np.degrees((Rotation.from_matrix(R_tw_cur).as_rotvec() * u_th0).sum(-1))

        bend_w = np.clip((np.degrees(theta_k) - 8.0) / 18.0, 0.0, 1.0)
        tau_clean = bend_w * np.clip(tau_cur, t_lo, t_hi) + (1.0 - bend_w) * t_nat
        tau_clean = np.clip(gaussian_filter1d(median_filter(tau_clean, size=5), sigma=1.5), t_lo, t_hi)

        v_local = b_th[None, :] + (R_knee_clean @ b_sh)
        u_local = v_local / np.linalg.norm(v_local, axis=-1, keepdims=True).clip(1e-6)
        u_target = d_ha_pelv / np.linalg.norm(d_ha_pelv, axis=-1, keepdims=True).clip(1e-6)

        R_hip_0 = R_sw_cur @ Rotation.from_rotvec(u_th0[None, :] * np.radians(tau_clean)[:, None]).as_matrix()
        u_pred = np.einsum("nij,nj->ni", R_hip_0, u_local)
        cr = np.cross(u_pred, u_target)
        dt = np.clip((u_pred * u_target).sum(-1), -1.0, 1.0)
        sn = np.linalg.norm(cr, axis=-1)
        ang = np.arctan2(sn, dt)
        ax = np.where(sn[:, None] > 1e-7, cr / np.maximum(sn[:, None], 1e-7), np.array([[1.0, 0.0, 0.0]]))
        R_hip_1 = np.einsum("nij,njk->nik", Rotation.from_rotvec(ax * ang[:, None]).as_matrix(), R_hip_0)

        # Final hard projection onto physiological femoral twist [t_lo, t_hi]:
        u_th_f = R_hip_1 @ u_th0
        R_sw_f = _swing_rot_vec(u_th0, u_th_f)
        R_tw_f = np.einsum("nji,njk->nik", R_sw_f, R_hip_1)
        tau_f = np.clip(np.degrees((Rotation.from_matrix(R_tw_f).as_rotvec() * u_th0).sum(-1)), t_lo, t_hi)
        R_hip_clean = R_sw_f @ Rotation.from_rotvec(u_th0[None, :] * np.radians(tau_f)[:, None]).as_matrix()

        out[:, j_h - 1] = R_hip_clean
        out[:, j_k - 1] = R_knee_clean

        R_shin_new = np.einsum("nij,njk,nkl->nil", root_R, R_hip_clean, R_knee_clean)
        R_ank_rel = np.einsum("nji,njk->nik", R_shin_new, R_w[:, j_a])
        rv_a = Rotation.from_matrix(R_ank_rel).as_rotvec()
        rv_a[np.linalg.norm(rv_a, axis=-1) > np.radians(52.0)] = 0.0
        rv_a[:, 0] = np.clip(rv_a[:, 0], np.radians(-20.0), np.radians(28.0))
        rv_a[:, 1] = np.clip(rv_a[:, 1], np.radians(-6.0), np.radians(6.0))
        rv_a[:, 2] = np.clip(rv_a[:, 2], np.radians(-8.0), np.radians(8.0))
        for c_a in range(3):
            rv_a[:, c_a] = gaussian_filter1d(rv_a[:, c_a], sigma=1.1)
        out[:, j_a - 1] = Rotation.from_rotvec(rv_a).as_matrix()

    return out


def denoise_per_frame_pose_priors(
    raw_root: np.ndarray,
    raw_prior: np.ndarray,
    good_mask: np.ndarray,
    shot_ids: np.ndarray,
    times_s: np.ndarray,
    jump_brackets_s: np.ndarray,
    spin_zone_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress uncorrelated 50Hz frame-to-frame jitter when pose priors originate from
    per-frame single-image estimators (e.g. ExMR) rather than temporal sequence models (GVHMR).
    Leaves already-smooth sequence priors (median 1-frame angular acceleration <= 35 rad/s^2) untouched.
    """
    n = len(times_s)
    if n < 6 or good_mask.sum() < 6:
        return raw_root, raw_prior

    ok2 = good_mask[:-2] & good_mask[1:-1] & good_mask[2:] & (shot_ids[:-2] == shot_ids[2:])
    if not ok2.any():
        return raw_root, raw_prior

    dR = np.matmul(raw_prior[:-1].swapaxes(-1, -2), raw_prior[1:])
    om = Rotation.from_matrix(dR.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, 21, 3) / 0.02
    al = np.linalg.norm(np.diff(om, axis=0) / 0.02, axis=-1)
    med_alpha = float(np.median(al[ok2]))
    if med_alpha <= 35.0:
        return raw_root, raw_prior

    in_jump = np.zeros(n, dtype=bool)
    for br in jump_brackets_s:
        in_jump |= (times_s >= float(br[0, 0]) - 0.08) & (times_s <= float(br[1, 1]) + 0.08)

    q_loc = Rotation.from_matrix(raw_prior.reshape(-1, 3, 3)).as_quat().reshape(n, 21, 4)
    q_root = Rotation.from_matrix(raw_root).as_quat()
    for k in range(1, n):
        flip = (q_loc[k - 1] * q_loc[k]).sum(-1) < 0.0
        q_loc[k, flip] *= -1.0
        if np.dot(q_root[k - 1], q_root[k]) < 0.0:
            q_root[k] *= -1.0

    q_loc_sm = q_loc.copy()
    q_root_sm = q_root.copy()
    for sh in np.unique(shot_ids):
        sel = np.flatnonzero(shot_ids == sh)
        val = sel[good_mask[sel]]
        if len(val) < 5:
            continue
        q_l_sh = np.empty((len(sel), 21, 4), dtype=np.float64)
        for j in range(21):
            for c in range(4):
                col = np.interp(sel, val, q_loc[val, j, c])
                col_med = median_filter(col, size=3)
                c_slow = gaussian_filter1d(col_med, sigma=1.85)
                c_fast = gaussian_filter1d(col_med, sigma=0.80)
                q_l_sh[:, j, c] = np.where(in_jump[sel], c_fast, c_slow)
        q_l_sh /= np.linalg.norm(q_l_sh, axis=-1, keepdims=True).clip(1e-8)
        q_loc_sm[sel] = q_l_sh

        q_r_sh = np.empty((len(sel), 4), dtype=np.float64)
        for c in range(4):
            col = np.interp(sel, val, q_root[val, c])
            col_med = median_filter(col, size=3)
            c_slow = gaussian_filter1d(col_med, sigma=1.70)
            c_fast = gaussian_filter1d(col_med, sigma=0.65)
            q_r_sh[:, c] = np.where(in_jump[sel] | spin_zone_mask[sel], c_fast, c_slow)
        q_r_sh /= np.linalg.norm(q_r_sh, axis=-1, keepdims=True).clip(1e-8)
        q_root_sm[sel] = q_r_sh

    sm_prior = Rotation.from_quat(q_loc_sm.reshape(-1, 4)).as_matrix().reshape(n, 21, 3, 3)
    sm_root = Rotation.from_quat(q_root_sm).as_matrix()
    dR_after = np.matmul(sm_prior[:-1].swapaxes(-1, -2), sm_prior[1:])
    om_after = Rotation.from_matrix(dR_after.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, 21, 3) / 0.02
    al_after = np.linalg.norm(np.diff(om_after, axis=0) / 0.02, axis=-1)
    print(
        f"  Denoised per-frame pose prior chatter: median valid angular acc "
        f"{med_alpha:.1f} -> {float(np.median(al_after[ok2])):.1f} rad/s^2 "
        f"(p95 {float(np.percentile(al[ok2], 95)):.1f} -> {float(np.percentile(al_after[ok2], 95)):.1f} rad/s^2)."
    )
    return sm_root, sm_prior


def unswap_leg_priors_2bone(
    r_root: np.ndarray,
    r_prior: np.ndarray,
    rest: np.ndarray,
    parents: np.ndarray,
    sel_mask: np.ndarray,
) -> np.ndarray:
    """Closed-form 2-bone analytical IK swap of L/R 3D SMPL-X lower-limb rotations on inverted windows."""
    out = r_prior.copy()
    idx_s = np.flatnonzero(sel_mask)
    if len(idx_s) == 0:
        return out
    loc22 = np.broadcast_to(np.eye(3), (len(idx_s), 22, 3, 3)).copy()
    loc22[:, 0] = r_root[idx_s]
    loc22[:, 1:22] = r_prior[idx_s]
    J = np.zeros((len(idx_s), 22, 3), dtype=np.float64)
    Rw = np.zeros((len(idx_s), 22, 3, 3), dtype=np.float64)
    Rw[:, 0] = loc22[:, 0]
    for j in range(1, 22):
        p = int(parents[j])
        J[:, j] = J[:, p] + np.einsum("nij,j->ni", Rw[:, p], rest[j] - rest[p])
        Rw[:, j] = np.einsum("nij,njk->nik", Rw[:, p], loc22[:, j])
    for side, oth in ((0, 1), (1, 0)):
        jh, jk, ja = 1 + side, 4 + side, 7 + side
        jko, jao = 4 + oth, 7 + oth
        d1 = rest[jk] - rest[jh]
        d2 = rest[ja] - rest[jk]
        L1, L2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        v_tgt_p = np.einsum("nji,nj->ni", Rw[:, 0], J[:, jao] - J[:, jh])
        kn_tgt_p = np.einsum("nji,nj->ni", Rw[:, 0], J[:, jko] - J[:, jh])
        dist = np.linalg.norm(v_tgt_p, axis=-1).clip(abs(L1 - L2) + 1e-4, 0.996 * (L1 + L2))
        A = d1[1] * d2[1] + d1[2] * d2[2]
        B = d1[2] * d2[1] - d1[1] * d2[2]
        C = 0.5 * (dist ** 2 - L1 ** 2 - L2 ** 2) - d1[0] * d2[0]
        amp = float(np.hypot(A, B))
        phi = float(np.arctan2(B, A))
        delta = np.arccos(np.clip(C / max(amp, 1e-8), -1.0, 1.0))
        th1, th2 = phi + delta, phi - delta
        th = np.where(np.abs(th1 - 1.0) <= np.abs(th2 - 1.0), th1, th2)
        th = np.clip(th, 0.02, 2.55)
        R_kn = Rotation.from_rotvec(np.column_stack([th, np.zeros_like(th), np.zeros_like(th)])).as_matrix()
        u_leg = d1[None, :] + np.einsum("nij,j->ni", R_kn, d2)
        a_dir = u_leg / np.linalg.norm(u_leg, axis=-1, keepdims=True).clip(1e-8)
        b_dir = v_tgt_p / np.linalg.norm(v_tgt_p, axis=-1, keepdims=True).clip(1e-8)
        v_cr = np.cross(a_dir, b_dir)
        s_cr = np.linalg.norm(v_cr, axis=-1, keepdims=True)
        c_cr = (a_dir * b_dir).sum(-1, keepdims=True)
        rv_align = v_cr * np.arctan2(s_cr, c_cr) / np.maximum(s_cr, 1e-8)
        R_hip0 = Rotation.from_rotvec(rv_align).as_matrix()
        k_cur = np.einsum("nij,j->ni", R_hip0, d1)
        k_cur_p = k_cur - (k_cur * b_dir).sum(-1, keepdims=True) * b_dir
        k_tgt_p = kn_tgt_p - (kn_tgt_p * b_dir).sum(-1, keepdims=True) * b_dir
        n_cur = np.linalg.norm(k_cur_p, axis=-1, keepdims=True)
        n_tgt = np.linalg.norm(k_tgt_p, axis=-1, keepdims=True)
        ok_tw = (n_cur[:, 0] > 0.03) & (n_tgt[:, 0] > 0.03)
        tw = np.zeros(len(idx_s), dtype=np.float64)
        if ok_tw.any():
            kc_u = k_cur_p[ok_tw] / n_cur[ok_tw]
            kt_u = k_tgt_p[ok_tw] / n_tgt[ok_tw]
            tw[ok_tw] = np.arctan2((np.cross(kc_u, kt_u) * b_dir[ok_tw]).sum(-1), (kc_u * kt_u).sum(-1))
        tw = np.clip(tw, -1.05, 1.05)
        R_tw = Rotation.from_rotvec(b_dir * tw[:, None]).as_matrix()
        R_hip = np.einsum("nij,njk->nik", R_tw, R_hip0)
        Rw_shin = np.einsum("nij,njk,nkl->nil", Rw[:, 0], R_hip, R_kn)
        R_ank = np.einsum("nji,njk->nik", Rw_shin, Rw[:, jao])
        out[idx_s, jh - 1] = R_hip
        out[idx_s, jk - 1] = R_kn
        out[idx_s, ja - 1] = R_ank
    return out


def fuse_and_unwrap_priors(
    times_s: np.ndarray,
    prior_root_gv: np.ndarray,
    prior_local_gv: np.ndarray,
    static_root: np.ndarray,
    static_local: np.ndarray,
    sh_diff_x: np.ndarray,
    jump_brackets_s: np.ndarray,
    spin_ranges_s: list[tuple[float, float, str]],
    offscreen_ranges_s: list[tuple[float, float]],
    hand_support_ranges_s: list[tuple[float, float]] | None = None,
    jump_names: list[str] | None = None,
    shot_ids: np.ndarray | None = None,
    prior_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build monotonic unwrapped intrinsic root rotations & kink-free physiological local priors."""
    n = len(times_s)
    yaw_gv = np.unwrap(np.arctan2(prior_root_gv[:, 1, 0], prior_root_gv[:, 0, 0]))
    r_up_gv = upright_root_matrix(yaw_gv)
    tilt_gv_rv = Rotation.from_matrix(np.einsum("nji,njk->nik", r_up_gv, prior_root_gv)).as_rotvec()

    yaw_st = np.unwrap(np.arctan2(static_root[:, 1, 0], static_root[:, 0, 0]))
    r_up_st = upright_root_matrix(yaw_st)
    tilt_st_rv = Rotation.from_matrix(np.einsum("nji,njk->nik", r_up_st, static_root)).as_rotvec()

    yaw = yaw_gv.copy()
    tilt_rv = tilt_gv_rv.copy()
    local_out = prior_local_gv.copy()

    # 0) Recover multi-frame (>= 3f) missing/excluded prior spans from continuous zero-holdout static reference
    # instead of robotic linear Slerp across jumps, shots, or transitions (leaves 1-2f stream glitches untouched).
    if prior_valid is not None and (~prior_valid).any():
        handled_elsewhere = np.zeros(n, dtype=bool)
        for t_s0, t_s1, _ in spin_ranges_s:
            handled_elsewhere |= (times_s >= t_s0 - 0.10) & (times_s <= t_s1 + 0.10)
        for t_h0, t_h1 in (hand_support_ranges_s or []):
            handled_elsewhere |= (times_s >= t_h0 - 0.10) & (times_s <= t_h1 + 0.10)
        in_any_jump = np.zeros(n, dtype=bool)
        for br in jump_brackets_s:
            in_any_jump |= (times_s >= float(br[0, 0]) - 0.08) & (times_s <= float(br[1, 1]) + 0.08)

        shot_arr0 = np.zeros(n, dtype=np.int32) if shot_ids is None else np.asarray(shot_ids)
        unique_sh0 = []
        for s_val in shot_arr0:
            if not unique_sh0 or unique_sh0[-1] != s_val:
                unique_sh0.append(s_val)
        gap_repaired_frames = 0
        gap_repaired_segs = 0
        for s_val in unique_sh0:
            sh_sel = np.flatnonzero(shot_arr0 == s_val)
            if len(sh_sel) < 3:
                continue
            sh_a, sh_b = int(sh_sel[0]), int(sh_sel[-1])
            miss = (~prior_valid[sh_a : sh_b + 1]) & (~handled_elsewhere[sh_a : sh_b + 1])
            if not miss.any():
                continue
            miss_idx = np.flatnonzero(miss)
            segs_gap: list[list[int]] = [[int(miss_idx[0]), int(miss_idx[0])]]
            for loc_k in miss_idx[1:]:
                if int(loc_k) - segs_gap[-1][1] <= 3:
                    segs_gap[-1][1] = int(loc_k)
                else:
                    segs_gap.append([int(loc_k), int(loc_k)])
            for loc0, loc1 in segs_gap:
                if (loc1 - loc0 + 1) < 3:
                    continue
                ic0 = max(sh_a, sh_a + loc0 - 1)
                ic1 = min(sh_b, sh_a + loc1 + 1)
                ia = max(sh_a, ic0 - 6)
                ib = min(sh_b, ic1 + 6)
                if ic0 <= sh_a + 3:
                    ic0 = sh_a
                    ia = sh_a
                if ic1 >= sh_b - 3:
                    ic1 = sh_b
                    ib = sh_b
                overlaps_jump = bool(in_any_jump[ia : ib + 1].any())
                sig_yaw = 0.55 if overlaps_jump else 1.15
                sig_tilt = 0.65 if overlaps_jump else 1.60

                st_yaw_win = gaussian_filter1d(yaw_st[ia : ib + 1].copy(), sigma=sig_yaw)
                off_start = np.round((yaw[ia] - st_yaw_win[0]) / (2.0 * np.pi)) * (2.0 * np.pi)
                st_yaw_aligned = st_yaw_win + off_start
                end_k2pi = np.round((st_yaw_aligned[-1] - yaw[ib]) / (2.0 * np.pi)) * (2.0 * np.pi)

                w_gap = np.ones(ib - ia + 1, dtype=np.float64)
                if ic0 > ia:
                    w_gap[: ic0 - ia] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ic0 - ia, endpoint=False)))
                if ib > ic1:
                    w_gap[ic1 - ia + 1 :] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, ib - ic1 + 1)[1:]))

                gv_br = yaw[ia : ib + 1].copy()
                if ib > ic1:
                    gv_br[ic1 - ia :] = yaw[ic1 : ib + 1] + end_k2pi
                yaw[ib + 1 :] += end_k2pi
                yaw[ia : ib + 1] = (1.0 - w_gap) * gv_br + w_gap * st_yaw_aligned

                st_tilt_seg = tilt_st_rv[ia : ib + 1].copy()
                med_k = 3 if (overlaps_jump or len(st_tilt_seg) < 5) else 5
                for c in range(3):
                    st_tilt_seg[:, c] = gaussian_filter1d(median_filter(st_tilt_seg[:, c], size=med_k), sigma=sig_tilt)
                tilt_rv[ia : ib + 1] = (1.0 - w_gap[:, None]) * tilt_rv[ia : ib + 1] + w_gap[:, None] * st_tilt_seg

                r_root_gap_new = np.einsum(
                    "nij,njk->nik",
                    upright_root_matrix(st_yaw_aligned),
                    Rotation.from_rotvec(st_tilt_seg).as_matrix(),
                )
                dyaw_gap = st_yaw_aligned - yaw_st[ia : ib + 1]
                rz_gap = Rotation.from_rotvec(np.column_stack([np.zeros_like(dyaw_gap), np.zeros_like(dyaw_gap), dyaw_gap])).as_matrix()
                r_comp_gap = np.einsum("nji,njk,nkl->nil", r_root_gap_new, rz_gap, static_root[ia : ib + 1])
                gap_loc_raw = static_local[ia : ib + 1].copy()
                for ch_i in (0, 1, 2):
                    gap_loc_raw[:, ch_i] = np.einsum("nij,njk->nik", r_comp_gap, gap_loc_raw[:, ch_i])
                gap_loc_san = sanitize_spin_local_pose(gap_loc_raw, limb_sigma=0.55 if overlaps_jump else 1.1)

                q_gv_g = Rotation.from_matrix(local_out[ia : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
                q_st_g = Rotation.from_matrix(gap_loc_san.reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
                q_st_g = np.where((q_gv_g * q_st_g).sum(axis=-1, keepdims=True) < 0.0, -q_st_g, q_st_g)
                q_mix_g = (1.0 - w_gap[:, None, None]) * q_gv_g + w_gap[:, None, None] * q_st_g
                q_mix_g /= np.linalg.norm(q_mix_g, axis=-1, keepdims=True).clip(1e-8)
                local_out[ia : ib + 1] = Rotation.from_quat(q_mix_g.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)
                gap_repaired_frames += int(ic1 - ic0 + 1)
                gap_repaired_segs += 1
        if gap_repaired_segs:
            print(f"  Recovered {gap_repaired_segs} multi-frame missing-prior spans ({gap_repaired_frames} core frames) from continuous reference.")

    # Determine the skater's natural spin direction from on-ice spins if available (falls back to +1 CCW).
    prog_spin_dir = 0.0
    for t_s0, t_s1, _ in spin_ranges_s:
        if t_s1 < times_s[0] or t_s0 > times_s[-1]:
            continue
        si0 = max(0, int(np.searchsorted(times_s, t_s0)))
        si1 = min(n - 1, int(np.searchsorted(times_s, t_s1)))
        if si1 > si0 + 4:
            prog_spin_dir += float(yaw_st[si1] - yaw_st[si0])
    default_spin_sign = -1.0 if prog_spin_dir < -np.pi else 1.0

    # 1) Repair airborne jump revolutions intrinsically (cross-checked with static_root, 2D shoulder crossings & ISU code!)
    for j_k, br in enumerate(jump_brackets_s):
        t0, t1 = float(br[0, 0]), float(br[1, 1])
        if t1 < times_s[0] or t0 > times_s[-1]:
            continue
        t_air0, t_air1 = float(br[0, 1]), float(br[1, 0]) + 0.02
        i0 = max(0, int(np.searchsorted(times_s, t_air0 - 0.04)))
        i1 = min(n - 1, int(np.searchsorted(times_s, t_air1 + 0.02)))
        if i1 <= i0 + 2:
            continue

        st_delta = yaw_st[i1] - yaw_st[i0]
        gv_delta = yaw[i1] - yaw[i0]
        j_nm = jump_names[j_k] if (jump_names is not None and j_k < len(jump_names)) else ""
        isu_jump = _parse_isu_jump(j_nm)
        is_choreo_leap = (isu_jump is None) and any(tok in j_nm.lower() for tok in _CHOREO_LEAP_TOKENS)

        sig = median_filter(sh_diff_x[i0 : i1 + 1], size=3)
        amp = max(np.percentile(np.abs(sig), 90), 25.0)
        norm_sig = np.clip(sig / amp, -1.0, 1.0)
        state = 1 if norm_sig[0] >= 0 else -1
        half_turns = 0
        for val in norm_sig[1:]:
            if state == 1 and val < -0.22:
                state = -1
                half_turns += 1
            elif state == -1 and val > 0.22:
                state = 1
                half_turns += 1
        if abs(st_delta) > np.deg2rad(60.0):
            spin_sign = 1.0 if st_delta >= 0.0 else -1.0
        elif abs(gv_delta) > np.deg2rad(60.0):
            spin_sign = 1.0 if gv_delta >= 0.0 else -1.0
        else:
            spin_sign = default_spin_sign

        if isu_jump is not None:
            n_rev, j_kind = isu_jump
            isu_expected_mag = np.deg2rad(360.0 * ((n_rev + 0.15) if j_kind == "a" else (n_rev - 0.35)))
            # Use measured st_delta when it captured the full revolutions; if 25 Hz prior aliased and dropped >=1 rev,
            # restore the missing integer 2*pi multiple(s) while keeping exact observed takeoff/landing orientations!
            if abs(abs(st_delta) - isu_expected_mag) <= np.deg2rad(220.0) and st_delta * spin_sign > 0.0:
                approx_expected = st_delta
            else:
                approx_expected = spin_sign * isu_expected_mag
        elif is_choreo_leap or abs(st_delta) > np.deg2rad(150.0):
            approx_expected = st_delta
        else:
            approx_expected = spin_sign * half_turns * np.pi

        k_2pi = int(np.round((approx_expected - gv_delta) / (2.0 * np.pi)))
        target_end_yaw = yaw[i1] + k_2pi * 2.0 * np.pi
        target_delta = target_end_yaw - yaw[i0]
        dir_j = 1.0 if target_delta >= 0.0 else -1.0
        need_monotonic_unwrap = (k_2pi != 0) or (
            (not is_choreo_leap)
            and (abs(target_delta) > np.deg2rad(150.0))
            and bool(np.any(np.diff(yaw[i0 : i1 + 1]) * dir_j < -0.10))
        )

        if need_monotonic_unwrap:
            # Build strictly monotonic u in [0, 1] without amplifying noisy/oscillating st_seg!
            st_seg = gaussian_filter1d(yaw_st[i0 : i1 + 1].copy(), sigma=1.1, mode="nearest")
            st_mono = dir_j * _isotonic_nondecreasing(dir_j * st_seg)
            st_mono = gaussian_filter1d(st_mono, sigma=0.7, mode="nearest")
            mono_span = float((st_mono[-1] - st_mono[0]) * dir_j)
            u_lin = (times_s[i0 : i1 + 1] - times_s[i0]) / max(times_s[i1] - times_s[i0], 1e-4)
            u_scurve = 0.85 * u_lin + 0.15 * (0.5 - 0.5 * np.cos(np.pi * u_lin))
            if mono_span >= max(0.55 * abs(target_delta), np.deg2rad(120.0)):
                u_raw = np.clip((st_mono - st_mono[0]) / (st_mono[-1] - st_mono[0]), 0.0, 1.0)
                max_step = float(np.max(np.diff(u_raw))) if len(u_raw) > 1 else 0.0
                avg_step = 1.0 / max(len(u_raw) - 1, 1)
                u = (0.75 * u_raw + 0.25 * u_scurve) if max_step <= 2.6 * avg_step else u_scurve
            else:
                u = u_scurve
            yaw_mono = yaw[i0] + u * target_delta
            yaw[i0 : i1 + 1] = yaw_mono
            yaw[i1 + 1 :] += k_2pi * 2.0 * np.pi
            print(f"  Jump '{j_nm}' [{times_s[i0]:.2f}..{times_s[i1]:.2f}s] spin unwrapped: "
                  f"{np.degrees(gv_delta):+.1f}° -> {np.degrees(target_delta):+.1f}° (k_2pi={k_2pi})")
        else:
            seg = yaw[i0 : i1 + 1].copy()
            sm = gaussian_filter1d(seg, sigma=1.15)
            u = np.linspace(0.0, 1.0, len(seg))
            sm += (1.0 - u) * (seg[0] - sm[0]) + u * (seg[-1] - sm[-1])
            yaw[i0 : i1 + 1] = sm

        pad_a, pad_b = max(0, i0 - 4), min(n - 1, i1 + 4)
        rv_win = tilt_rv[pad_a : pad_b + 1].copy()
        for c in range(3):
            rv_win[:, c] = gaussian_filter1d(median_filter(rv_win[:, c], size=7), sigma=1.8)
        ang_w = np.linalg.norm(rv_win, axis=-1, keepdims=True)
        max_air_tilt = np.deg2rad(14.0)
        rv_win = np.where(ang_w > max_air_tilt, rv_win * (max_air_tilt / np.maximum(ang_w, 1e-8)), rv_win)
        tilt_rv[i0 : i1 + 1] = rv_win[i0 - pad_a : i1 - pad_a + 1]

    # 2) Repair multi-revolution on-ice spins (Camel, Sit, Front-Catch, Layback, Biellmann) with smooth entry/exit blend!
    clean_static_loc = sanitize_spin_local_pose(static_local)
    for t_s0, t_s1, sp_name in spin_ranges_s:
        if t_s1 < times_s[0] or t_s0 > times_s[-1]:
            continue
        ia = max(0, int(np.searchsorted(times_s, t_s0 - 0.30)))
        ib = min(n - 1, int(np.searchsorted(times_s, t_s1 + 0.30)))
        ic0 = max(ia, int(np.searchsorted(times_s, t_s0)))
        ic1 = min(ib, int(np.searchsorted(times_s, t_s1)))
        if ic1 <= ic0 + 4:
            continue

        # Smooth monotonic yaw from static_root across the spin via PAVA isotonic regression
        # (L2-closest monotonic curve: zero cumulative jitter drift, exact entry/exit phase lock!).
        st_yaw_win = gaussian_filter1d(yaw_st[ia : ib + 1].copy(), sigma=1.2, mode="nearest")
        spin_dir = 1.0 if (st_yaw_win[-1] - st_yaw_win[0]) >= 0.0 else -1.0
        st_yaw_mono = spin_dir * _isotonic_nondecreasing(spin_dir * st_yaw_win)
        st_yaw_mono = gaussian_filter1d(st_yaw_mono, sigma=0.9, mode="nearest")

        off_start = np.round((yaw[ia] - st_yaw_mono[0]) / (2.0 * np.pi)) * (2.0 * np.pi)
        st_yaw_aligned = st_yaw_mono + off_start
        end_k2pi = np.round((st_yaw_aligned[-1] - yaw[ib]) / (2.0 * np.pi)) * (2.0 * np.pi)

        w_blend = np.ones(ib - ia + 1, dtype=np.float64)
        if ic0 > ia:
            w_blend[: ic0 - ia] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ic0 - ia, endpoint=False)))
        if ib > ic1:
            w_blend[ic1 - ia + 1 :] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, ib - ic1 + 1)[1:]))

        gv_bridge = yaw[ia : ib + 1].copy()
        if ib > ic1:
            # Shift the ENTIRE post-core exit window onto st_yaw_aligned's 2pi branch so zero 360-deg exit whip occurs!
            gv_bridge[ic1 - ia :] = yaw[ic1 : ib + 1] + end_k2pi
        yaw[ib + 1 :] += end_k2pi
        yaw[ia : ib + 1] = (1.0 - w_blend) * gv_bridge + w_blend * st_yaw_aligned

        # Smooth body tilt in spin (clamped <= 78° for horizontal camel, zero 1-frame spikes)
        st_tilt_win = tilt_st_rv[ia : ib + 1].copy()
        for c in range(3):
            st_tilt_win[:, c] = gaussian_filter1d(median_filter(st_tilt_win[:, c], size=5), sigma=2.0)
        t_ang = np.linalg.norm(st_tilt_win, axis=-1, keepdims=True)
        max_sp_tilt = np.deg2rad(78.0)
        st_tilt_win = np.where(t_ang > max_sp_tilt, st_tilt_win * (max_sp_tilt / np.maximum(t_ang, 1e-8)), st_tilt_win)
        tilt_rv[ia : ib + 1] = (1.0 - w_blend[:, None]) * tilt_rv[ia : ib + 1] + w_blend[:, None] * st_tilt_win

        # Compensate immediate pelvis children (L_hip=0, R_hip=1, spine1=2) for smoothed spin root so 3D world limbs stay exact!
        r_root_sp_new = np.einsum(
            "nij,njk->nik",
            upright_root_matrix(st_yaw_aligned),
            Rotation.from_rotvec(st_tilt_win).as_matrix(),
        )
        dyaw_sp = st_yaw_aligned - yaw_st[ia : ib + 1]
        rz_sp = Rotation.from_rotvec(np.column_stack([np.zeros_like(dyaw_sp), np.zeros_like(dyaw_sp), dyaw_sp])).as_matrix()
        r_comp_sp = np.einsum("nji,njk,nkl->nil", r_root_sp_new, rz_sp, static_root[ia : ib + 1])
        sp_loc_raw = static_local[ia : ib + 1].copy()
        for ch_i in (0, 1, 2):
            sp_loc_raw[:, ch_i] = np.einsum("nij,njk->nik", r_comp_sp, sp_loc_raw[:, ch_i])
        sp_loc_san = sanitize_spin_local_pose(sp_loc_raw)

        # Blend physiologically-sanitized local limbs/spine for Camel/Sit/Catch/Layback/Biellmann
        q_gv = Rotation.from_matrix(local_out[ia : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
        q_st = Rotation.from_matrix(sp_loc_san.reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
        dot_qs = (q_gv * q_st).sum(axis=-1, keepdims=True)
        q_st = np.where(dot_qs < 0.0, -q_st, q_st)
        q_mix = (1.0 - w_blend[:, None, None]) * q_gv + w_blend[:, None, None] * q_st
        q_mix /= np.linalg.norm(q_mix, axis=-1, keepdims=True).clip(1e-8)
        local_out[ia : ib + 1] = Rotation.from_quat(q_mix.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)
        print(f"  Spin '{sp_name}' [{t_s0:.2f}..{t_s1:.2f}s] monotonic yaw={np.degrees(st_yaw_aligned[-1]-st_yaw_aligned[0]):+.1f}° & kink-free pose fused.")

    # 2b) Repair monocular ~180° front/back pelvis inversions outside jumps, spins & hand-support
    protected_inv = np.zeros(n, dtype=bool)
    for br in jump_brackets_s:
        protected_inv |= (times_s >= float(br[0, 1]) - 0.06) & (times_s <= float(br[1, 0]) + 0.04)
    for t_s0, t_s1, _ in spin_ranges_s:
        protected_inv |= (times_s >= t_s0 - 0.30) & (times_s <= t_s1 + 0.30)
    for t_h0, t_h1 in (hand_support_ranges_s or []):
        protected_inv |= (times_s >= t_h0 - 0.35) & (times_s <= t_h1 + 0.35)
    for t_o0, t_o1 in offscreen_ranges_s:
        protected_inv |= (times_s >= t_o0 - 0.15) & (times_s <= t_o1 + 0.15)

    shot_arr = np.zeros(n, dtype=np.int32) if shot_ids is None else np.asarray(shot_ids)
    unique_sh_inv = []
    for s_val in shot_arr:
        if not unique_sh_inv or unique_sh_inv[-1] != s_val:
            unique_sh_inv.append(s_val)
    inv_repaired_frames = 0
    inv_repaired_segs = 0
    for s_val in unique_sh_inv:
        sh_sel = np.flatnonzero(shot_arr == s_val)
        if len(sh_sel) < 4:
            continue
        sh_a, sh_b = int(sh_sel[0]), int(sh_sel[-1])
        dyaw_wr = (yaw[sh_a : sh_b + 1] - yaw_st[sh_a : sh_b + 1] + np.pi) % (2.0 * np.pi) - np.pi
        raw_inv = (~protected_inv[sh_a : sh_b + 1]) & (np.abs(dyaw_wr) > np.deg2rad(72.0))
        if not raw_inv.any():
            continue
        # Bridge short <=10-frame dips within the same shot so back-to-back inversions merge cleanly
        inv_idx = np.flatnonzero(raw_inv)
        segs_loc: list[list[int]] = [[int(inv_idx[0]), int(inv_idx[0])]]
        for loc_k in inv_idx[1:]:
            if int(loc_k) - segs_loc[-1][1] <= 10:
                segs_loc[-1][1] = int(loc_k)
            else:
                segs_loc.append([int(loc_k), int(loc_k)])
        for loc0, loc1 in segs_loc:
            peak_deg = float(np.degrees(np.max(np.abs(dyaw_wr[loc0 : loc1 + 1]))))
            if (loc1 - loc0 + 1) < 3 or peak_deg < 85.0:
                continue
            ic0 = max(sh_a, sh_a + loc0 - 2)
            ic1 = min(sh_b, sh_a + loc1 + 2)
            ia = max(sh_a, ic0 - 7)
            ib = min(sh_b, ic1 + 7)
            if ic0 <= sh_a + 3:
                ic0 = sh_a
                ia = sh_a
            if ic1 >= sh_b - 3:
                ic1 = sh_b
                ib = sh_b

            st_yaw_win = gaussian_filter1d(yaw_st[ia : ib + 1].copy(), sigma=1.2)
            off_start = np.round((yaw[ia] - st_yaw_win[0]) / (2.0 * np.pi)) * (2.0 * np.pi)
            st_yaw_aligned = st_yaw_win + off_start
            end_k2pi = np.round((st_yaw_aligned[-1] - yaw[ib]) / (2.0 * np.pi)) * (2.0 * np.pi)

            w_inv = np.ones(ib - ia + 1, dtype=np.float64)
            if ic0 > ia:
                w_inv[: ic0 - ia] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ic0 - ia, endpoint=False)))
            if ib > ic1:
                w_inv[ic1 - ia + 1 :] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, ib - ic1 + 1)[1:]))

            gv_br = yaw[ia : ib + 1].copy()
            if ib > ic1:
                gv_br[ic1 - ia :] = yaw[ic1 : ib + 1] + end_k2pi
            yaw[ib + 1 :] += end_k2pi
            yaw[ia : ib + 1] = (1.0 - w_inv) * gv_br + w_inv * st_yaw_aligned

            st_tilt_seg = tilt_st_rv[ia : ib + 1].copy()
            for c in range(3):
                st_tilt_seg[:, c] = gaussian_filter1d(median_filter(st_tilt_seg[:, c], size=5), sigma=1.8)
            tilt_rv[ia : ib + 1] = (1.0 - w_inv[:, None]) * tilt_rv[ia : ib + 1] + w_inv[:, None] * st_tilt_seg

            r_root_inv_new = np.einsum(
                "nij,njk->nik",
                upright_root_matrix(st_yaw_aligned),
                Rotation.from_rotvec(st_tilt_seg).as_matrix(),
            )
            dyaw_inv = st_yaw_aligned - yaw_st[ia : ib + 1]
            rz_inv = Rotation.from_rotvec(np.column_stack([np.zeros_like(dyaw_inv), np.zeros_like(dyaw_inv), dyaw_inv])).as_matrix()
            r_comp_inv = np.einsum("nji,njk,nkl->nil", r_root_inv_new, rz_inv, static_root[ia : ib + 1])
            inv_loc_raw = static_local[ia : ib + 1].copy()
            for ch_i in (0, 1, 2):
                inv_loc_raw[:, ch_i] = np.einsum("nij,njk->nik", r_comp_inv, inv_loc_raw[:, ch_i])
            inv_loc_san = sanitize_spin_local_pose(inv_loc_raw)

            q_gv_i = Rotation.from_matrix(local_out[ia : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
            q_st_i = Rotation.from_matrix(inv_loc_san.reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
            q_st_i = np.where((q_gv_i * q_st_i).sum(axis=-1, keepdims=True) < 0.0, -q_st_i, q_st_i)
            q_mix_i = (1.0 - w_inv[:, None, None]) * q_gv_i + w_inv[:, None, None] * q_st_i
            q_mix_i /= np.linalg.norm(q_mix_i, axis=-1, keepdims=True).clip(1e-8)
            local_out[ia : ib + 1] = Rotation.from_quat(q_mix_i.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)
            inv_repaired_frames += int(ic1 - ic0 + 1)
            inv_repaired_segs += 1
    if inv_repaired_segs:
        print(f"  Repaired {inv_repaired_segs} monocular ~180° root-inversion segments ({inv_repaired_frames} core frames).")

    # 3) Off-screen lower-body opening/ending window (e.g. S01 or S20 close-up): use sanitized lower-body stance & smooth root
    clean_full_loc = sanitize_spin_local_pose(static_local)
    for t_o0, t_o1 in offscreen_ranges_s:
        if t_o1 < times_s[0] or t_o0 > times_s[-1]:
            continue
        ic0 = max(0, int(np.searchsorted(times_s, t_o0)))
        ia = max(0, int(np.searchsorted(times_s, t_o0 - 0.25))) if ic0 > 0 else 0
        ib = min(n - 1, int(np.searchsorted(times_s, t_o1 + 0.25)))
        ic1 = min(ib, int(np.searchsorted(times_s, t_o1)))
        w_o = np.ones(ib - ia + 1, dtype=np.float64)
        if ic0 > ia:
            w_o[: ic0 - ia] = np.linspace(0.0, 1.0, ic0 - ia, endpoint=False)
        if ib > ic1:
            w_o[ic1 - ia + 1 :] = np.linspace(1.0, 0.0, ib - ic1)
        if ic0 > 0:
            tilt_rv[ia : ib + 1] = (1.0 - w_o[:, None]) * tilt_rv[ia : ib + 1] + w_o[:, None] * tilt_st_rv[ia : ib + 1]
        # Blend lower-body joints [0,1,3,4,6,7,9,10] from static opening/ending stance while keeping upper body expressive
        for j_low in (0, 1, 3, 4, 6, 7, 9, 10):
            q_gv = Rotation.from_matrix(local_out[ia : ib + 1, j_low]).as_quat()
            q_st = Rotation.from_matrix(clean_full_loc[ia : ib + 1, j_low]).as_quat()
            q_st = np.where((q_gv * q_st).sum(-1, keepdims=True) < 0.0, -q_st, q_st)
            q_m = (1.0 - w_o[:, None]) * q_gv + w_o[:, None] * q_st
            q_m /= np.linalg.norm(q_m, axis=-1, keepdims=True).clip(1e-8)
            local_out[ia : ib + 1, j_low] = Rotation.from_quat(q_m).as_matrix()

    r_up_final = upright_root_matrix(yaw)
    r_tilt_final = Rotation.from_rotvec(tilt_rv).as_matrix()
    root_out = np.einsum("nij,njk->nik", r_up_final, r_tilt_final)

    # 4) Inverted hand-support / cartwheel windows: blend directly on SO(3) quaternions to avoid upright-yaw gimbal lock
    for t_h0, t_h1 in (hand_support_ranges_s or []):
        if t_h1 < times_s[0] or t_h0 > times_s[-1]:
            continue
        ia = max(0, int(np.searchsorted(times_s, t_h0 - 0.35)))
        ib = min(n - 1, int(np.searchsorted(times_s, t_h1 + 0.35)))
        ic0 = max(ia, int(np.searchsorted(times_s, t_h0 - 0.08)))
        ic1 = min(ib, int(np.searchsorted(times_s, t_h1 + 0.08)))
        w_h = np.ones(ib - ia + 1, dtype=np.float64)
        if ic0 > ia:
            w_h[: ic0 - ia] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ic0 - ia, endpoint=False)))
        if ib > ic1:
            w_h[ic1 - ia + 1 :] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, ib - ic1 + 1)[1:]))
        qr_gv = Rotation.from_matrix(root_out[ia : ib + 1]).as_quat()
        qr_st = Rotation.from_matrix(static_root[ia : ib + 1]).as_quat()
        for k_q in range(1, len(qr_st)):
            if np.dot(qr_st[k_q - 1], qr_st[k_q]) < 0.0:
                qr_st[k_q] *= -1.0
        if np.dot(qr_gv[0], qr_st[0]) < 0.0:
            qr_st *= -1.0
        if np.dot(qr_gv[-1], qr_st[-1]) < 0.0:
            # Flip tail of root_out if cartwheel changed hemisphere sign
            qr_gv = np.where((qr_gv * qr_st).sum(-1, keepdims=True) < 0.0, -qr_gv, qr_gv)
        qr_mix = (1.0 - w_h[:, None]) * qr_gv + w_h[:, None] * qr_st
        qr_mix /= np.linalg.norm(qr_mix, axis=-1, keepdims=True).clip(1e-8)
        root_out[ia : ib + 1] = Rotation.from_quat(qr_mix).as_matrix()

        ql_gv = Rotation.from_matrix(local_out[ia : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
        ql_st = Rotation.from_matrix(clean_full_loc[ia : ib + 1].reshape(-1, 3, 3)).as_quat().reshape(-1, 21, 4)
        ql_st = np.where((ql_gv * ql_st).sum(-1, keepdims=True) < 0.0, -ql_st, ql_st)
        ql_mix = (1.0 - w_h[:, None, None]) * ql_gv + w_h[:, None, None] * ql_st
        ql_mix /= np.linalg.norm(ql_mix, axis=-1, keepdims=True).clip(1e-8)
        local_out[ia : ib + 1] = Rotation.from_quat(ql_mix.reshape(-1, 4)).as_matrix().reshape(-1, 21, 3, 3)

    return root_out, local_out


def temporal_leg_identity(rtm, shot_ids, pts, px_per_m, spin_support):
    """Infer the permutation of a bilateral track before consulting a single-frame fit.

    Use left-minus-right vectors to remove camera translation. The two-state
    second-order path pays for both speed and acceleration, so a genuine
    crossover can continue through overlap. Invalid pairs supply no motion
    evidence. Never carry screen coordinates across a cut or missing frame.
    """
    n = len(pts)
    if n < 3:
        return np.zeros(n, dtype=bool)
    scale = np.maximum(120., px_per_m)
    pair = rtm[:, [[13, 14], [15, 16], [19, 22]]]
    w = np.clip((np.nan_to_num(pair[..., 2]).min(2) - 1.5) / 2.4, 0., 1.)
    w *= np.isfinite(pair[..., :2]).all(axis=(2, 3))
    w *= np.array([0.65, 1.0, 0.36])
    delta = np.nan_to_num(pair[:, :, 0, :2] - pair[:, :, 1, :2]) / scale[:, None, None]
    prev = (shot_ids[1:] == shot_ids[:-1]) & (np.diff(pts) == np.median(np.diff(pts)))
    w1 = np.minimum(w[:-1], w[1:]) * prev[:, None]
    w2 = np.minimum(w1[:-1], w1[1:])
    def cost(d, weight, sigma):
        return (np.log1p(np.sum(d*d, axis=-1)/sigma**2) * weight).sum(-1)

    # The detector labels serve as a weak anchor, especially after a cut.
    unary = np.stack((np.zeros(n), 0.18 + 0.26*w.sum(1)), axis=1)
    support = np.where(spin_support == 0, 1., -1.)
    cue = np.clip(delta[:, 1, 1] * support, -1., 1.)
    for k, sign in enumerate((1., -1.)):
        unary[:, k] += (spin_support >= 0) * w[:, 1] * np.maximum(-sign*cue - .22, 0) * 25
    speed = np.zeros((n, 2, 2))
    accel = np.zeros((n, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            speed[1:, i, j] = cost(delta[1:] - (-1)**(i+j)*delta[:-1], w1, .12)
            for k in range(2):
                d2 = delta[2:] - 2*(-1)**(j+k)*delta[1:-1] + (-1)**(i+k)*delta[:-2]
                accel[2:, i, j, k] = 1.35*cost(d2, w2, .085)
    back = np.zeros((n, 2, 2), dtype=np.int8)
    score = unary[0, :, None] + unary[1, None, :] + speed[1]
    for i in range(2, n):
        candidates = score[:, :, None] + accel[i]
        back[i] = candidates.argmin(0)
        score = candidates.min(0) + speed[i] + unary[i]
    states = np.zeros(n, dtype=np.int8)
    states[-2:] = np.unravel_index(score.argmin(), (2, 2))
    for i in range(n - 1, 1, -1):
        states[i-2] = back[i, states[i-1], states[i]]
    return states.astype(bool)


def reconcile_leg_tracks(body_uv, body_conf, rtm, swapped, scale):
    """Resolve agreement of the two sensors without overwriting original input files."""
    order = [12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19]
    rtm[swapped, 11:23] = rtm[swapped][:, order]
    scores = np.clip((rtm[:, 13:17, 2] - 1.7) / 2.2, 0., 1.)
    raw = rtm[:, 13:17, :2]
    old = body_uv[:, 9:13]
    paired = scores * (body_conf[:, 9:13] > .22)
    paired *= np.isfinite(old).all(-1) & np.isfinite(raw).all(-1)
    same = np.linalg.norm(old - raw, axis=-1)
    reverse = np.linalg.norm(old[:, [1, 0, 3, 2]] - raw, axis=-1)
    gain = np.nansum((same-reverse)*paired, axis=1)
    ok = (scores[:, 2:].min(1) > .2) | (scores.min(1) > .1)
    wrong = ok & (gain > .11*scale + 9.)
    for obs in (body_uv, body_conf):
        obs[wrong, 7:13] = obs[wrong][:, [8, 7, 10, 9, 12, 11]]
    # Recover a separated pair when an occluded shoe has snapped to its
    # partner. Reuse the actual pixels, never fill these observations with FK.
    for left in (9, 11):
        sl = slice(left, left+2)
        xy = rtm[:, left+4:left+6, :2]
        sc = scores[:, left-9:left-7]
        gap = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=-1)
        trusted = (sc.min(1) > .42) & (gap > .14*scale)
        far = np.linalg.norm(body_uv[:, sl]-xy, axis=-1) > (.105*scale + 7)[:, None]
        use = trusted[:, None] & (far | (body_conf[:, sl] < .25))
        body_uv[:, sl][use] = xy[use]
        body_conf[:, sl][use] = (.64 + .24*sc)[use]
    return ok, wrong


def build_bundle(
    reg_path: Path,
    user_rig_path: Path | None,
    static_path: Path,
    inputs_dir: Path | None,
    masks_dir: Path,
    out_bundle_path: Path,
    pretrained_dir: Path,
    events_json_path: Path | None = None,
    selected_shots: list[str] | None = None,
    body_obs_path: Path | None = None,
    pose_priors_path: Path | None = None,
    skate_from_path: Path | None = None,
) -> Path:
    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    record, all_pts, _, cam = calibration(reg_path)
    all_shot_ids = np.asarray(cam.shot_ids)
    if selected_shots:
        shots = list(selected_shots)
        idx = np.flatnonzero(np.isin(all_shot_ids, shots))
    else:
        shots = []
        for s in all_shot_ids:
            if not shots or shots[-1] != str(s):
                shots.append(str(s))
        idx = np.arange(len(all_pts), dtype=np.int64)

    pts = all_pts[idx]
    times_s = pts * (1.0 / 12800.0)
    shot_ids = np.asarray(all_shot_ids[idx])
    n = len(pts)

    # 1. Detect livestream frame-drops from calibrated camera pan jumps (excluding shot cuts)
    c_rot = cam.midpoint["rotation"][idx]
    fx_arr = cam.midpoint["fx"][idx]
    fy_arr = cam.midpoint["fy"][idx]
    cam_yaw = np.unwrap(np.arctan2(c_rot[:, 2, 1], c_rot[:, 2, 0]))
    dyaw_px = np.diff(cam_yaw, prepend=cam_yaw[0]) * fx_arr
    d2yaw_px = np.diff(dyaw_px, prepend=dyaw_px[0])
    cuts = np.flatnonzero(shot_ids[1:] != shot_ids[:-1]) + 1
    for c_i in cuts:
        dyaw_px[c_i] = 0.0
        d2yaw_px[max(0, c_i - 1) : min(n, c_i + 2)] = 0.0
    med_pan = median_filter(np.abs(dyaw_px), size=9)
    stream_drop_mask = (np.abs(d2yaw_px) > 18.0) & (np.abs(dyaw_px) > 1.65 * np.maximum(med_pan, 6.0))
    drop_indices = np.flatnonzero(stream_drop_mask)
    print(f"Detected {len(drop_indices)} broadcast stream-drop step frames:",
          [(int(k), round(float(times_s[k]), 3)) for k in drop_indices])

    rig = json.loads(user_rig_path.read_text("utf8")) if (user_rig_path and user_rig_path.is_file()) else None
    with np.load(static_path, allow_pickle=False) as st:
        if "source_sha256" in st and str(st["source_sha256"]) != record["source"]["sha256"]:
            raise ValueError(f"Static reference has a different source: {static_path}")
        if "camera_sha256" in st and str(st["camera_sha256"]) != record["camera"]["sha256"]:
            print(f"  Note: upgrading static reference from historical camera {str(st['camera_sha256'])[:12]} to {record['camera']['sha256'][:12]}.")
        if "pts" in st:
            np.testing.assert_array_equal(st["pts"][idx], pts)
        if "time_base" in st:
            np.testing.assert_array_equal(st["time_base"], [1, 12800])
        st_pkt = {k: st[k] for k in st.files}
        betas = st["betas"].astype(np.float64)
        rest = st["rest"].astype(np.float64)
        parents = st["parents"].astype(np.int32)
        stature_m = st["stature_barefoot_m"]
        stature_parent = st["stature_parent_sha256"]
        stature_method = st["stature_method"]
        mass_ids = st["mass_ids"].astype(np.int32)
        mass_offsets = st["mass_offsets"].astype(np.float64)
        mass_fraction = st["mass_fraction"].astype(np.float64)
        mass_inertia = st["mass_inertia"].astype(np.float64)
        rel_skate_mass = st["relative_mass_per_skate"].astype(np.float64)
        st_jump_names = [str(x) for x in st["filmed_jump_names"].tolist()] if "filmed_jump_names" in st else []
        st_jump_brackets = st["filmed_jump_brackets_s"].astype(np.float64) if "filmed_jump_brackets_s" in st else np.zeros((0, 2, 2), dtype=np.float64)
        tail_local_quat = st["local_quaternion"][idx, 22:].astype(np.float64)
        static_pelvis = st["pelvis_world_m"][idx].astype(np.float64)
        static_loc55 = quat_matrices(st["local_quaternion"][idx])
        static_root = static_loc55[:, 0]
        static_local = static_loc55[:, 1:22]

    if skate_from_path is not None and skate_from_path.is_file():
        skate_geom = build_whole_skate_from_reference_npz(skate_from_path, betas, rest)
        print(
            f"  Loaded calibrated athlete figure-skate geometry from {skate_from_path.name} "
            f"(blade apex y={skate_geom['blade_pts_local_m'][:, 1, 1].mean() * 100.0:.2f} cm)."
        )
    elif rig is not None and "geom" in rig:
        skate_geom = build_whole_skate_from_rig(betas, rest, rig["geom"])
    elif ("skate_mesh_local_m" not in st_pkt) and (np.max(np.abs(np.asarray(st_pkt["mount_local_m"])[:, 4, 0])) < 1e-4):
        auto_g = auto_skate_geom_from_smplx(betas, rest)
        skate_geom = build_whole_skate_from_rig(betas, rest, auto_g)
        print(f"  Built anatomical figure-skate geometry from neutral SMPL-X feet "
              f"(sole {auto_g['sole_length_mm']:.1f}x{auto_g['sole_width_mm']:.1f} mm).")
    else:
        skate_geom = build_whole_skate_from_static(st_pkt)

    # Parse optional zero-holdout programme events JSON
    events = json.loads(events_json_path.read_text("utf8")) if (events_json_path and events_json_path.is_file()) else {}
    if "source_sha256" in events and events["source_sha256"] != record["source"]["sha256"]:
        raise ValueError("Programme events belong to a different source")

    fast_leg_mask = np.zeros(n, dtype=bool)
    for fl_r in events.get("fast_leg_ranges_s", []):
        fast_leg_mask |= (times_s >= float(fl_r[0]) - 1e-4) & (times_s <= float(fl_r[1]) + 1e-4)

    sel_st_swap = np.zeros(n, dtype=bool)
    for sw_r in events.get("static_lr_swap_ranges", []):
        sel_st_swap |= (times_s >= float(sw_r[0]) - 1e-4) & (times_s <= float(sw_r[1]) + 1e-4)
    if sel_st_swap.any():
        static_local = unswap_leg_priors_2bone(static_root, static_local, rest, parents, sel_st_swap)
        static_loc55[:, 1:22] = static_local
        print(f"  Un-swapped 3D static reference L/R legs across {int(sel_st_swap.sum())} frames.")

    # Build unified flight list (incorporating any flying spin entry or choreographic jump from events["flights"]!)
    jump_names = list(st_jump_names)
    raw_brackets_list = [row.copy() for row in st_jump_brackets]
    takeoff_feet: list[int | None] = [None] * len(jump_names)
    landing_feet: list[int | None] = [None] * len(jump_names)
    edge_only_flags: list[bool] = [_is_edge_or_choreo_flight(nm) for nm in jump_names]

    for fl in events.get("flights", []):
        nm = str(fl["name"])
        tf_str = fl.get("takeoff_foot")
        lf_str = fl.get("landing_foot")
        tf_id = (0 if tf_str == "left" else 1) if tf_str in ("left", "right") else None
        lf_id = (0 if lf_str == "left" else 1) if lf_str in ("left", "right") else None
        is_edge = _is_edge_or_choreo_flight(nm)
        if nm in jump_names:
            k_j = jump_names.index(nm)
            takeoff_feet[k_j] = tf_id
            landing_feet[k_j] = lf_id
            edge_only_flags[k_j] = is_edge
        else:
            jump_names.append(nm)
            raw_brackets_list.append(np.array([fl["takeoff"], fl["landing"]], dtype=np.float64))
            takeoff_feet.append(tf_id)
            landing_feet.append(lf_id)
            edge_only_flags.append(is_edge)
    raw_jump_brackets_s = np.asarray(raw_brackets_list, dtype=np.float64) if raw_brackets_list else np.zeros((0, 2, 2), dtype=np.float64)

    spin_ranges_s = [
        (float(r["range"][0]), float(r["range"][1]), str(r["name"]))
        for r in events.get("rotations", [])
        if r.get("kind") == "spin"
    ]
    offscreen_ranges_s = [
        (float(c["range"][0]), float(c.get("release_end", c["range"][1])))
        for c in events.get("lower_body_crop", [])
        if c.get("both_boots_below_image", True)
    ]

    knee_contact_mask = np.zeros((n, 2), dtype=np.float32)
    for kc in events.get("knee_contacts", []):
        t_k0, t_k1 = float(kc["range"][0]), float(kc["range"][1])
        f_kc = 0 if kc.get("side") == "left" else 1
        knee_contact_mask[(times_s >= t_k0) & (times_s <= t_k1), f_kc] = 1.0

    palm_support_mask = np.zeros((n, 2), dtype=np.float32)
    for ps in events.get("palm_support", []):
        t_p0, t_p1 = float(ps["range"][0]), float(ps["range"][1])
        f_ps = 0 if ps.get("side") == "left" else 1
        palm_support_mask[(times_s >= t_p0) & (times_s <= t_p1), f_ps] = 1.0

    hand_support_ranges_s = [(float(r[0]), float(r[1])) for r in events.get("blades_off_during_hand_support", [])]
    hand_support_mask = np.zeros(n, dtype=bool)
    for t_h0, t_h1 in hand_support_ranges_s:
        hand_support_mask |= (times_s >= t_h0) & (times_s <= t_h1)

    # Spin support & hand-to-skate grasp masks
    spin_zone_mask = np.zeros(n, dtype=bool)
    for t_s0, t_s1, _ in spin_ranges_s:
        spin_zone_mask |= (times_s >= t_s0 - 0.15) & (times_s <= t_s1 + 0.15)

    spin_support_foot = np.full(n, -1, dtype=np.int8)
    grasp_mode = np.zeros(n, dtype=np.uint8)  # 0=none, 1=nearest wrist, 2=both wrists
    grasp_foot = np.zeros(n, dtype=np.uint8)
    grasp_span_full_mask = np.zeros(n, dtype=bool)
    spin_flex_mask = np.zeros(n, dtype=bool)
    sit_fold_mask = np.zeros(n, dtype=bool)
    layback_flex_mask = np.zeros(n, dtype=bool)
    overhead_collar_mask = np.zeros(n, dtype=bool)
    for sh_hold in events.get("spin_holds", []):
        t_h0, t_h1 = float(sh_hold["range"][0]), float(sh_hold["range"][1])
        sel_h = (times_s >= t_h0) & (times_s <= t_h1)
        sel_pad = (times_s >= t_h0 - 0.14) & (times_s <= t_h1 + 0.14)
        sup_f = 0 if sh_hold.get("support") == "left" else 1
        spin_support_foot[sel_h] = sup_f
        spin_zone_mask |= sel_pad
        spin_flex_mask |= sel_pad
        f_low = str(sh_hold.get("form", "")).lower()
        v_low = f"{sh_hold.get('variation', '')} {sh_hold.get('name', '')}".lower()
        g_type = sh_hold.get("grasp")
        if "sit" in f_low:
            sit_fold_mask |= sel_pad
        if ("layback" in f_low) or any(tok in v_low for tok in ("biellmann", "side", "camel_catch", "donut")):
            layback_flex_mask |= sel_pad
        if (g_type == "both") or any(tok in v_low for tok in ("biellmann", "i_spin", "overhead")):
            overhead_collar_mask |= sel_pad
        if g_type in ("nearest", "both"):
            grasp_mode[sel_h] = 1 if g_type == "nearest" else 2
            grasp_foot[sel_h] = 1 - sup_f
            if any(tok in v_low for tok in ("i_spin", "side", "y_spin", "overhead", "front", "up")):
                grasp_span_full_mask[sel_h] = True

    bc_cfg = events.get("broadcast_clock", {})
    broadcast_clock_pts_range = np.array([
        int(bc_cfg.get("programme_start_pts", pts[0])),
        int(bc_cfg.get("programme_end_pts", pts[-1])),
    ], dtype=np.int64)

    # Load SAM2 exposed_lower contours & RTMW133 associated keypoints across all selected shots
    contours_list, mask_valid_list, area_list, rtm_list = [], [], [], []
    for s in shots:
        with np.load(masks_dir / f"shots/{s}/{s}_exposed_lower.npz", allow_pickle=False) as mz:
            np.testing.assert_array_equal(mz["pts"], pts[shot_ids == s])
            np.testing.assert_array_equal(mz["time_base"], [1, 12800])
            c = mz["contours_uv"].astype(np.float32)
            v = mz["valid"].astype(bool)
            packed = mz["masks"]
            ms = tuple(int(x) for x in mz["mask_shape"])
            unpacked = np.unpackbits(packed, axis=-1)[..., : ms[3]]
            areas = unpacked.sum(axis=(-2, -1)).astype(np.float32)
            contours_list.append(c)
            mask_valid_list.append(v)
            area_list.append(areas)
        with np.load(masks_dir / f"shots/{s}/rtmw133_associated.npz", allow_pickle=False) as rz:
            rtm_list.append(rz["kps"].astype(np.float32))

    contours_uv = np.concatenate(contours_list, axis=0)
    mask_valid = np.concatenate(mask_valid_list, axis=0)
    mask_area = np.concatenate(area_list, axis=0)
    rtm_kps = np.concatenate(rtm_list, axis=0).copy()

    bo_data = load_body_observations_general(inputs_dir, body_obs_path, idx, pts, betas, rest)
    native_joint_ids = bo_data["native_joint_ids"]
    body_uv = bo_data["body_uv"]
    body_conf = bo_data["body_conf"]
    joint_offsets = bo_data["joint_offsets"]
    face_uv = bo_data["face_uv"]
    face_conf = bo_data["face_conf"]
    sil_roi = bo_data["sil_roi"]
    sil_bits = bo_data["sil_bits"]
    sil_qual = bo_data["sil_qual"]

    # Compute crouch-invariant camera perspective scale s_i [px/m] & subject reference hip 2D center to block spectator false positives!
    scale_scene = float(cam.info["metres_per_scene_unit"])
    c_centre_m = cam.midpoint["centre"][idx] * scale_scene
    pelv_ref = static_pelvis.copy()
    pelv_ref[:, 0] = np.clip(pelv_ref[:, 0], -30.5, 30.5)
    pelv_ref[:, 1] = np.clip(pelv_ref[:, 1], -15.5, 15.5)
    pelv_ref[:, 2] = np.clip(pelv_ref[:, 2], 0.30, 1.60)
    dist_cam_m = np.linalg.norm(pelv_ref - c_centre_m, axis=-1).clip(3.5, 68.0)
    px_per_m = np.zeros(n, dtype=np.float64)
    for s in shots:
        sel = np.flatnonzero(shot_ids == s)
        px_per_m[sel] = gaussian_filter1d(median_filter(fy_arr[sel] / dist_cam_m[sel], size=9), sigma=2.5)

    uv_pelv_ref = optical(pelv_ref[:, None, :], camera_nodes(cam)[1], idx, scale_scene)[:, 0, :]
    bo_hip_ok = (body_conf[:, 7] > 0.35) & (body_conf[:, 8] > 0.35) & np.isfinite(body_uv[:, 7:9]).all(axis=(1, 2))
    ref_hip_uv = np.where(bo_hip_ok[:, None], 0.5 * (body_uv[:, 7] + body_uv[:, 8]), uv_pelv_ref)
    rtm_hip_uv = 0.5 * (rtm_kps[:, 11, :2] + rtm_kps[:, 12, :2])
    rtm_off_subject = np.linalg.norm(rtm_hip_uv - ref_hip_uv, axis=-1) > (0.48 * px_per_m + 55.0)
    if rtm_off_subject.any():
        rtm_kps[rtm_off_subject, :, 2] = 0.0
        mask_valid[rtm_off_subject] = False
        print(f"  Rejected {int(rtm_off_subject.sum())} off-subject spectator RTMW/mask frames (preserving true skater track).")

    # Automatic dehazed RTMW-X on jump windows & weak-contrast mist frames
    onnx_rtmwx = pretrained_dir / "exmr/rtmw/rtmw-x_384x288_fp16.onnx"
    cache_rtmwx = out_bundle_path.parent / f"rtmwx_dehazed_{out_bundle_path.stem}_cache.npz"
    mist_idx, dehazed_kps23 = extract_dehazed_rtmwx_auto(
        Path(record["source"]["path"]), pts, times_s, body_uv, rtm_kps,
        raw_jump_brackets_s, onnx_rtmwx, cache_rtmwx,
    )
    dehazed_fused = 0
    for loc_k, gi in enumerate(mist_idx):
        dk = dehazed_kps23[loc_k]
        dk_hip = 0.5 * (dk[11, :2] + dk[12, :2])
        if np.linalg.norm(dk_hip - ref_hip_uv[gi]) > (0.48 * px_per_m[gi] + 55.0):
            continue
        ref_knL, ref_knR = rtm_kps[gi, 13, :2], rtm_kps[gi, 14, :2]
        if (rtm_kps[gi, 13, 2] > 1.0) and np.linalg.norm(ref_knL - ref_knR) > 14.0:
            cost_id = np.linalg.norm(dk[13, :2] - ref_knL) + np.linalg.norm(dk[14, :2] - ref_knR)
            cost_sw = np.linalg.norm(dk[14, :2] - ref_knL) + np.linalg.norm(dk[13, :2] - ref_knR)
            if cost_sw + 8.0 < cost_id:
                dk = dk.copy()
                for a, b in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                    dk[[a, b]] = dk[[b, a]]
        for f in range(2):
            ank_id = 15 + f
            ft_ids = [17 + 3 * f, 18 + 3 * f, 19 + 3 * f]
            other_ft_mid = 0.5 * (dk[17 + 3 * (1 - f), :2] + dk[19 + 3 * (1 - f), :2])
            own_ft_mid = 0.5 * (dk[ft_ids[0], :2] + dk[ft_ids[2], :2])
            ank_ref = rtm_kps[gi, ank_id, :2] if rtm_kps[gi, ank_id, 2] > 1.5 else body_uv[gi, 11 + f]
            if np.isfinite(ank_ref).all() and np.linalg.norm(dk[ank_id, :2] - ank_ref) < 26.0 and np.linalg.norm(own_ft_mid - other_ft_mid) > 18.0:
                if dk[ft_ids[0], 2] > 0.35 and dk[ft_ids[2], 2] > 0.35:
                    w_d = 1.0 if rtm_kps[gi, ft_ids[0], 2] < 1.5 else (0.65 if rtm_kps[gi, ft_ids[0], 2] < 3.2 else 0.45)
                    for fid in ft_ids:
                        rtm_kps[gi, fid, :2] = (1.0 - w_d) * rtm_kps[gi, fid, :2] + w_d * dk[fid, :2]
                        rtm_kps[gi, fid, 2] = max(float(rtm_kps[gi, fid, 2]), float(dk[fid, 2]) * 6.5)
                    dehazed_fused += 1
    print(f"  Fused dehazed RTMW-X foot observations on {dehazed_fused} foot-frames.")

    # 1a) Fix truly isolated 1-frame L/R ankle/knee swaps in body_uv via read-only two-sided temporal check
    #     (NEVER mutate sequentially from g_prev alone, which causes a domino cascade across leg crossovers!)
    orig_bo_uv = body_uv.copy()
    orig_bo_cf = body_conf.copy()
    iso_swap_indices = []
    for s in shots:
        sel = np.flatnonzero(shot_ids == s)
        for loc_i in range(1, len(sel) - 1):
            gi = sel[loc_i]
            g_prev = sel[loc_i - 1]
            g_next = sel[loc_i + 1]
            if (
                orig_bo_cf[gi, 11] > 0.30 and orig_bo_cf[gi, 12] > 0.30
                and orig_bo_cf[g_prev, 11] > 0.30 and orig_bo_cf[g_prev, 12] > 0.30
                and orig_bo_cf[g_next, 11] > 0.30 and orig_bo_cf[g_next, 12] > 0.30
            ):
                sep_prev = np.linalg.norm(orig_bo_uv[g_prev, 11] - orig_bo_uv[g_prev, 12])
                sep_next = np.linalg.norm(orig_bo_uv[g_next, 11] - orig_bo_uv[g_next, 12])
                pxm_gi = float(px_per_m[gi])
                min_sep_1f = max(20.0, 0.13 * pxm_gi)
                min_id_1f = max(36.0, 0.23 * pxm_gi)
                mrg_1f = max(16.0, 0.10 * pxm_gi)
                if sep_prev > min_sep_1f and sep_next > min_sep_1f:
                    d_id_p = np.linalg.norm(orig_bo_uv[gi, 11] - orig_bo_uv[g_prev, 11]) + np.linalg.norm(orig_bo_uv[gi, 12] - orig_bo_uv[g_prev, 12])
                    d_sw_p = np.linalg.norm(orig_bo_uv[gi, 12] - orig_bo_uv[g_prev, 11]) + np.linalg.norm(orig_bo_uv[gi, 11] - orig_bo_uv[g_prev, 12])
                    d_id_n = np.linalg.norm(orig_bo_uv[gi, 11] - orig_bo_uv[g_next, 11]) + np.linalg.norm(orig_bo_uv[gi, 12] - orig_bo_uv[g_next, 12])
                    d_sw_n = np.linalg.norm(orig_bo_uv[gi, 12] - orig_bo_uv[g_next, 11]) + np.linalg.norm(orig_bo_uv[gi, 11] - orig_bo_uv[g_next, 12])
                    if d_id_p > min_id_1f and d_id_n > min_id_1f and (d_sw_p + mrg_1f < d_id_p) and (d_sw_n + mrg_1f < d_id_n):
                        iso_swap_indices.append(int(gi))
    for gi in iso_swap_indices:
        for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
            body_uv[gi, [s_a, s_b]] = orig_bo_uv[gi, [s_b, s_a]]
            body_conf[gi, [s_a, s_b]] = orig_bo_cf[gi, [s_b, s_a]]
    if iso_swap_indices:
        print(f"  Un-swapped {len(iso_swap_indices)} isolated 1-frame L/R swaps in body_observations.")

    # 1a-temp) Repair 2-4 frame transient L/R lower-limb swaps & sudden duplicate-collapse spikes in body_uv
    #          outside fast spins/jumps/kicks using a per-shot 9-frame temporal median BEFORE mask/RTMW un-swapping.
    in_fast_bo = spin_zone_mask | fast_leg_mask
    for br in raw_jump_brackets_s:
        in_fast_bo |= (times_s >= float(br[0, 0]) - 0.10) & (times_s <= float(br[1, 1]) + 0.14)
    temp_swap_cnt, temp_spike_cnt = 0, 0
    for s in shots:
        sel = np.flatnonzero((shot_ids == s) & (~in_fast_bo))
        if len(sel) < 9:
            continue
        med_lb = np.full((len(sel), 6, 2), np.nan, dtype=np.float64)
        for k_j, sl_j in enumerate((7, 8, 9, 10, 11, 12)):
            v_loc = np.flatnonzero((body_conf[sel, sl_j] > 0.30) & np.isfinite(body_uv[sel, sl_j]).all(-1))
            if len(v_loc) >= 5:
                for c in (0, 1):
                    interp_c = np.interp(np.arange(len(sel)), v_loc, body_uv[sel[v_loc], sl_j, c])
                    med_lb[:, k_j, c] = median_filter(interp_c, size=9)
        if not np.isfinite(med_lb[:, 4:6]).all():
            continue
        sep_med = np.linalg.norm(med_lb[:, 4] - med_lb[:, 5], axis=-1)
        for loc_i, gi in enumerate(sel):
            if sep_med[loc_i] > 30.0 and body_conf[gi, 11] > 0.25 and body_conf[gi, 12] > 0.25 and np.isfinite(body_uv[gi, 11:13]).all():
                d_same = np.linalg.norm(body_uv[gi, 11] - med_lb[loc_i, 4]) + np.linalg.norm(body_uv[gi, 12] - med_lb[loc_i, 5])
                d_swap = np.linalg.norm(body_uv[gi, 12] - med_lb[loc_i, 4]) + np.linalg.norm(body_uv[gi, 11] - med_lb[loc_i, 5])
                if body_conf[gi, 9] > 0.25 and body_conf[gi, 10] > 0.25 and np.isfinite(body_uv[gi, 9:11]).all():
                    d_same += 0.5 * (np.linalg.norm(body_uv[gi, 9] - med_lb[loc_i, 2]) + np.linalg.norm(body_uv[gi, 10] - med_lb[loc_i, 3]))
                    d_swap += 0.5 * (np.linalg.norm(body_uv[gi, 10] - med_lb[loc_i, 2]) + np.linalg.norm(body_uv[gi, 9] - med_lb[loc_i, 3]))
                if (d_swap + max(42.0, 0.14 * float(px_per_m[gi])) < d_same) and (d_swap < 0.36 * float(px_per_m[gi]) + 45.0):
                    for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                        body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                        body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                    temp_swap_cnt += 1
            thr_sp = max(92.0, 0.25 * float(px_per_m[gi]))
            for k_j, sl_j in ((2, 9), (3, 10), (4, 11), (5, 12)):
                if body_conf[gi, sl_j] > 0.25 and np.isfinite(body_uv[gi, sl_j]).all() and np.isfinite(med_lb[loc_i, k_j]).all():
                    if np.linalg.norm(body_uv[gi, sl_j] - med_lb[loc_i, k_j]) > thr_sp:
                        # Protect genuinely smooth fast leg sweeps where neighbors bracket the current point linearly
                        is_smooth_sweep = False
                        if 0 < loc_i < len(sel) - 1:
                            gp, gn = int(sel[loc_i - 1]), int(sel[loc_i + 1])
                            if body_conf[gp, sl_j] > 0.30 and body_conf[gn, sl_j] > 0.30 and np.isfinite(body_uv[gp, sl_j]).all() and np.isfinite(body_uv[gn, sl_j]).all():
                                lin_res = float(np.linalg.norm(body_uv[gi, sl_j] - 0.5 * (body_uv[gp, sl_j] + body_uv[gn, sl_j])))
                                is_smooth_sweep = lin_res < 28.0
                        if not is_smooth_sweep:
                            body_conf[gi, sl_j] = 0.0
                            temp_spike_cnt += 1
    if temp_swap_cnt or temp_spike_cnt:
        print(f"  Temporal lower-limb guard fixed {temp_swap_cnt} multi-frame L/R swaps and suppressed {temp_spike_cnt} transient spikes in body_observations.")

    # Project 3D static reference skeleton to 2D to repair multi-frame L/R leg swaps & guide multi-frame dropout recovery
    j_st_world, _, _, _ = evaluate_fk(
        pelv_ref, static_loc55,
        dict(rest=rest, parents=parents, mass_ids=mass_ids, mass_offsets=mass_offsets, mass_fraction=mass_fraction),
        skate_geom["mount_local_m"],
    )
    uv_static_22 = optical(j_st_world[:, :22], camera_nodes(cam)[1], idx, scale_scene)
    uv_static_slots = uv_static_22[:, native_joint_ids].copy()

    # 1a-ext) Un-swap multi-frame L/R lower-limb inversions in body_uv outside spins relative to 3D static reference
    bo_both_kn = (body_conf[:, 9] > 0.20) & (body_conf[:, 10] > 0.20) & np.isfinite(body_uv[:, 9:11]).all(axis=(1, 2))
    bo_sep_ok = (
        (np.linalg.norm(body_uv[:, 11] - body_uv[:, 12], axis=-1) > 32.0)
        & (np.linalg.norm(uv_static_slots[:, 11] - uv_static_slots[:, 12], axis=-1) > 32.0)
    ) | (
        bo_both_kn
        & (np.linalg.norm(body_uv[:, 9] - body_uv[:, 10], axis=-1) > 36.0)
        & (np.linalg.norm(uv_static_slots[:, 9] - uv_static_slots[:, 10], axis=-1) > 36.0)
    )
    bo_both_ank = (
        (~spin_zone_mask)
        & (body_conf[:, 11] > 0.20) & (body_conf[:, 12] > 0.20)
        & np.isfinite(body_uv[:, 11:13]).all(axis=(1, 2))
        & bo_sep_ok
    )
    d_bo_same = np.linalg.norm(body_uv[:, 11] - uv_static_slots[:, 11], axis=-1) + np.linalg.norm(body_uv[:, 12] - uv_static_slots[:, 12], axis=-1)
    d_bo_swap = np.linalg.norm(body_uv[:, 12] - uv_static_slots[:, 11], axis=-1) + np.linalg.norm(body_uv[:, 11] - uv_static_slots[:, 12], axis=-1)
    d_bo_same = np.where(bo_both_kn, d_bo_same + 0.5 * (np.linalg.norm(body_uv[:, 9] - uv_static_slots[:, 9], axis=-1) + np.linalg.norm(body_uv[:, 10] - uv_static_slots[:, 10], axis=-1)), d_bo_same)
    d_bo_swap = np.where(bo_both_kn, d_bo_swap + 0.5 * (np.linalg.norm(body_uv[:, 10] - uv_static_slots[:, 9], axis=-1) + np.linalg.norm(body_uv[:, 9] - uv_static_slots[:, 10], axis=-1)), d_bo_swap)
    bo_multi_swap = np.flatnonzero(
        bo_both_ank
        & (d_bo_swap + np.maximum(35.0, 0.16 * px_per_m) < d_bo_same)
        & (d_bo_swap < 0.45 * px_per_m + 55.0)
    )
    for gi in bo_multi_swap:
        for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
            body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
            body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
    if len(bo_multi_swap):
        print(f"  Un-swapped {len(bo_multi_swap)} multi-frame L/R leg swaps in body_observations.")

    # 1a-single) When one ankle dropped out in body_observations and the surviving ankle latched onto the opposite leg, reassign it!
    single_reassign_cnt = 0
    st_ank_sep = np.linalg.norm(uv_static_slots[:, 11] - uv_static_slots[:, 12], axis=-1)
    for f_s in (0, 1):
        oth = 1 - f_s
        only_one = (
            (~spin_zone_mask)
            & (body_conf[:, 11 + f_s] > 0.20)
            & (body_conf[:, 11 + oth] <= 0.20)
            & np.isfinite(body_uv[:, 11 + f_s]).all(axis=-1)
            & (st_ank_sep > 30.0)
        )
        d_own_s = np.linalg.norm(body_uv[:, 11 + f_s] - uv_static_slots[:, 11 + f_s], axis=-1)
        d_oth_s = np.linalg.norm(body_uv[:, 11 + f_s] - uv_static_slots[:, 11 + oth], axis=-1)
        latch_wrong = np.flatnonzero(only_one & (d_oth_s + 22.0 < d_own_s) & (d_oth_s < 0.38 * px_per_m + 45.0))
        for gi in latch_wrong:
            for base_sl in (7, 9, 11):
                if body_conf[gi, base_sl + oth] <= 0.20 and body_conf[gi, base_sl + f_s] > 0.20:
                    body_uv[gi, base_sl + oth] = body_uv[gi, base_sl + f_s]
                    body_conf[gi, base_sl + oth] = body_conf[gi, base_sl + f_s]
                body_conf[gi, base_sl + f_s] = 0.0
            single_reassign_cnt += 1
    if single_reassign_cnt:
        print(f"  Reassigned {single_reassign_cnt} single-ankle cross-leg latches in body_observations.")

    # 1b) Un-swap RTMW133 & exposed_lower masks whenever RTMW swapped L/R legs relative to tracked/reference ankles!
    guide_ank_uv = uv_static_slots[:, 11:13].astype(np.float64).copy()
    guide_kn_uv = uv_static_slots[:, 9:11].astype(np.float64).copy()
    guide_ank_ready = (~spin_zone_mask).copy()
    for f_s in range(2):
        oth = 1 - f_s
        bo_a_ok = (body_conf[:, 11 + f_s] > 0.25) & np.isfinite(body_uv[:, 11 + f_s]).all(axis=-1)
        d_a_own = np.linalg.norm(body_uv[:, 11 + f_s] - uv_static_slots[:, 11 + f_s], axis=-1)
        d_a_oth = np.linalg.norm(body_uv[:, 11 + f_s] - uv_static_slots[:, 11 + oth], axis=-1)
        bo_a_trust = bo_a_ok & (spin_zone_mask | ((d_a_own < (0.38 * px_per_m + 48.0)) & ((st_ank_sep <= 28.0) | (d_a_own <= d_a_oth + 10.0))))
        guide_ank_uv[bo_a_trust, f_s] = body_uv[bo_a_trust, 11 + f_s]
        bo_k_ok = (body_conf[:, 9 + f_s] > 0.25) & np.isfinite(body_uv[:, 9 + f_s]).all(axis=-1)
        bo_k_trust = bo_k_ok & (spin_zone_mask | (np.linalg.norm(body_uv[:, 9 + f_s] - uv_static_slots[:, 9 + f_s], axis=-1) < (0.38 * px_per_m + 48.0)))
        guide_kn_uv[bo_k_trust, f_s] = body_uv[bo_k_trust, 9 + f_s]
    spin_both_bo = spin_zone_mask & (body_conf[:, 11] > 0.35) & (body_conf[:, 12] > 0.35) & np.isfinite(body_uv[:, 11:13]).all(axis=(1, 2))
    guide_ank_ready |= spin_both_bo

    both_kn = guide_ank_ready & (rtm_kps[:, 13, 2] > 1.2) & (rtm_kps[:, 14, 2] > 1.2)
    rtm_sep_ok = (np.linalg.norm(guide_ank_uv[:, 0] - guide_ank_uv[:, 1], axis=-1) > 22.0) | (
        both_kn & (np.linalg.norm(guide_kn_uv[:, 0] - guide_kn_uv[:, 1], axis=-1) > 32.0)
    )
    both_bo_ank = (
        guide_ank_ready
        & rtm_sep_ok
        & (rtm_kps[:, 15, 2] > 1.2) & (rtm_kps[:, 16, 2] > 1.2)
    )
    d_rtm_same = np.linalg.norm(rtm_kps[:, 15, :2] - guide_ank_uv[:, 0], axis=-1) + np.linalg.norm(rtm_kps[:, 16, :2] - guide_ank_uv[:, 1], axis=-1)
    d_rtm_swap = np.linalg.norm(rtm_kps[:, 16, :2] - guide_ank_uv[:, 0], axis=-1) + np.linalg.norm(rtm_kps[:, 15, :2] - guide_ank_uv[:, 1], axis=-1)
    d_rtm_same = np.where(both_kn, d_rtm_same + 0.5 * (np.linalg.norm(rtm_kps[:, 13, :2] - guide_kn_uv[:, 0], axis=-1) + np.linalg.norm(rtm_kps[:, 14, :2] - guide_kn_uv[:, 1], axis=-1)), d_rtm_same)
    d_rtm_swap = np.where(both_kn, d_rtm_swap + 0.5 * (np.linalg.norm(rtm_kps[:, 14, :2] - guide_kn_uv[:, 0], axis=-1) + np.linalg.norm(rtm_kps[:, 13, :2] - guide_kn_uv[:, 1], axis=-1)), d_rtm_swap)
    both_ft = (rtm_kps[:, 17, 2] > 1.2) & (rtm_kps[:, 19, 2] > 1.2) & (rtm_kps[:, 20, 2] > 1.2) & (rtm_kps[:, 22, 2] > 1.2)
    rtm_ftL = 0.5 * (rtm_kps[:, 17, :2] + rtm_kps[:, 19, :2])
    rtm_ftR = 0.5 * (rtm_kps[:, 20, :2] + rtm_kps[:, 22, :2])
    d_rtm_same = np.where(both_ft, d_rtm_same + 0.35 * (np.linalg.norm(rtm_ftL - guide_ank_uv[:, 0], axis=-1) + np.linalg.norm(rtm_ftR - guide_ank_uv[:, 1], axis=-1)), d_rtm_same)
    d_rtm_swap = np.where(both_ft, d_rtm_swap + 0.35 * (np.linalg.norm(rtm_ftR - guide_ank_uv[:, 0], axis=-1) + np.linalg.norm(rtm_ftL - guide_ank_uv[:, 1], axis=-1)), d_rtm_swap)
    if events.get("temporal_leg_identity", False):
        temporal_swap = temporal_leg_identity(rtm_kps, shot_ids, pts, px_per_m, spin_support_foot)
        anchored, repaired = reconcile_leg_tracks(body_uv, body_conf, rtm_kps, temporal_swap, px_per_m)
        for arr in (contours_uv, mask_valid, mask_area):
            arr[temporal_swap] = arr[temporal_swap][:, ::-1]
        both_bo_ank &= ~anchored & ~temporal_swap
        print(f"  Temporal leg identity: {temporal_swap.sum()} detector and {repaired.sum()} body corrections.")
    rtm_lr_swapped = np.flatnonzero(both_bo_ank & (d_rtm_swap + 18.0 < d_rtm_same))
    for gi in rtm_lr_swapped:
        for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
            rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
        contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
        mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
        mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
    if len(rtm_lr_swapped):
        print(f"  Un-swapped {len(rtm_lr_swapped)} RTMW133/mask frames that inverted L/R legs relative to tracked/reference ankles.")

    # Fuse calibrated RTMW133 into body_uv across all 13 native slots for missing (~b_ok) or locally-consistent slots
    rtm_to_body_slots = [
        (0, 0), (5, 1), (6, 2), (7, 3), (8, 4), (9, 5), (10, 6),
        (11, 7), (12, 8), (13, 9), (14, 10), (15, 11), (16, 12),
    ]
    replaced_cnt = 0
    for r_id, b_slot in rtm_to_body_slots:
        r_uv = rtm_kps[:, r_id, :2].copy()
        r_sc = np.clip((rtm_kps[:, r_id, 2] - 1.5) / 4.5, 0.0, 0.95).astype(np.float32)
        b_ok = np.isfinite(body_uv[:, b_slot]).all(-1) & (body_conf[:, b_slot] > 0.35)
        close = b_ok & (r_sc > 0.50) & (np.linalg.norm(body_uv[:, b_slot] - r_uv, axis=-1) < 20.0)
        if close.sum() >= 20:
            cal_shift = np.median(body_uv[close, b_slot] - r_uv[close], axis=0)
            r_uv = r_uv + cal_shift[None, :]
        # Short occlusions (gap_dist <= 5) enforce tight linear-chord guard; multi-frame tracker dropouts validate against 3D static ref
        interp_ok = np.zeros(n, dtype=bool)
        static_ok = np.linalg.norm(r_uv - uv_static_slots[:, b_slot], axis=-1) <= (0.42 * px_per_m + 55.0)
        for s in shots:
            sel = np.flatnonzero(shot_ids == s)
            val_k = np.flatnonzero(b_ok[sel])
            if len(val_k) >= 4:
                loc_arange = np.arange(len(sel))
                gap_dist = np.min(np.abs(loc_arange[:, None] - val_k[None, :]), axis=1)
                ref_c = np.column_stack([np.interp(loc_arange, val_k, body_uv[sel[val_k], b_slot, c]) for c in range(2)])
                max_fill_dist = np.where(spin_zone_mask[sel], 75.0, 52.0)
                chord_ok = np.linalg.norm(r_uv[sel] - ref_c, axis=-1) <= max_fill_dist
                interp_ok[sel] = np.where(gap_dist <= 5, chord_ok, static_ok[sel])
            else:
                interp_ok[sel] = static_ok[sel]
        refine_ok = (b_slot >= 7) & b_ok & (r_sc > body_conf[:, b_slot] + 0.12) & (np.linalg.norm(body_uv[:, b_slot] - r_uv, axis=-1) <= 32.0)
        use_rtm = (((~b_ok) & interp_ok) | refine_ok) & (r_sc > 0.38)
        body_uv[use_rtm, b_slot] = r_uv[use_rtm]
        body_conf[use_rtm, b_slot] = r_sc[use_rtm]
        replaced_cnt += int(use_rtm.sum())
    print(f"Repaired {replaced_cnt} missing/refined 13-slot body detections via calibrated RTMW133.")

    # Idempotent verified 2D screen-order predicates from programme events (never double-flips an already-correct frame!)
    ord_fix_bo, ord_fix_rtm = 0, 0
    for vo in events.get("verified_lr_screen_orders", []):
        t_v0, t_v1 = float(vo["range"][0]), float(vo["range"][1])
        ax_c = 0 if str(vo.get("axis", "u")).lower() in ("u", "x", "0") else 1
        left_lt = bool(vo.get("left_lt_right", True))
        min_sep = float(vo.get("min_sep_px", 16.0))
        for gi in np.flatnonzero((times_s >= t_v0 - 1e-4) & (times_s <= t_v1 + 1e-4)):
            if body_conf[gi, 11] > 0.20 and body_conf[gi, 12] > 0.20 and np.isfinite(body_uv[gi, 11:13]).all():
                du_bo = float(body_uv[gi, 12, ax_c] - body_uv[gi, 11, ax_c])
                if abs(du_bo) >= min_sep and ((du_bo < 0.0) if left_lt else (du_bo > 0.0)):
                    for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                        body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                        body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                    ord_fix_bo += 1
            r_ok_both = (rtm_kps[gi, 15, 2] > 1.2) and (rtm_kps[gi, 16, 2] > 1.2)
            rtm_swapped_here = False
            if r_ok_both:
                du_rtm = float(rtm_kps[gi, 16, ax_c] - rtm_kps[gi, 15, ax_c])
                if abs(du_rtm) >= min_sep and ((du_rtm < 0.0) if left_lt else (du_rtm > 0.0)):
                    for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                        rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                    contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                    mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                    mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                    ord_fix_rtm += 1
                    rtm_swapped_here = True
            if (not rtm_swapped_here) and mask_valid[gi, 0] and mask_valid[gi, 1]:
                m0_c = float(np.nanmean(contours_uv[gi, 0, :, ax_c]))
                m1_c = float(np.nanmean(contours_uv[gi, 1, :, ax_c]))
                du_mk = m1_c - m0_c
                if abs(du_mk) >= min_sep and ((du_mk < 0.0) if left_lt else (du_mk > 0.0)):
                    contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                    mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                    mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                    ord_fix_rtm += 1
    if ord_fix_bo or ord_fix_rtm:
        print(f"  Enforced verified 2D L/R screen order on {ord_fix_bo} body frames and {ord_fix_rtm} RTMW/mask frames.")

    # Coherent RTMW lower-limb recovery: when legacy 13-slot body_uv falsely collapsed an ankle onto the opposite leg
    # (e.g. flying spin entry) or latched an ankle onto a hand/wrist (e.g. high arabesque kick outside hand-blade grasps),
    # while RTMW133 sees two separated legs with an internally coherent (ankle + foot) cluster, adopt RTMW's leg!
    coh_rtm_rec = 0
    for gi in range(n):
        if boots_offscreen_mask[gi] if "boots_offscreen_mask" in locals() else False:
            continue
        pxm_i = float(px_per_m[gi])
        for f_c in (0, 1):
            oth_c = 1 - f_c
            r_ank = rtm_kps[gi, 15 + f_c, :2]
            r_ank_cf = float(rtm_kps[gi, 15 + f_c, 2])
            r_ft_cf = min(float(rtm_kps[gi, 17 + 3 * f_c, 2]), float(rtm_kps[gi, 19 + 3 * f_c, 2]))
            if r_ank_cf <= 2.4 or r_ft_cf <= 2.0:
                continue
            r_ft_mid = 0.5 * (rtm_kps[gi, 17 + 3 * f_c, :2] + rtm_kps[gi, 19 + 3 * f_c, :2])
            if float(np.linalg.norm(r_ft_mid - r_ank)) > (0.20 * pxm_i + 12.0):
                continue
            r_oth = rtm_kps[gi, 15 + oth_c, :2]
            if float(rtm_kps[gi, 15 + oth_c, 2]) > 1.6 and float(np.linalg.norm(r_ank - r_oth)) < max(48.0, 0.18 * pxm_i):
                continue
            b_ank = body_uv[gi, 11 + f_c]
            b_cf = float(body_conf[gi, 11 + f_c])
            if b_cf > 0.20 and np.isfinite(b_ank).all():
                if float(np.linalg.norm(b_ank - r_ank)) <= max(52.0, 0.20 * pxm_i):
                    continue
                dup_on_oth = (
                    float(body_conf[gi, 11 + oth_c]) > 0.10
                    and np.isfinite(body_uv[gi, 11 + oth_c]).all()
                    and float(np.linalg.norm(b_ank - body_uv[gi, 11 + oth_c])) < max(28.0, 0.095 * pxm_i)
                ) or (
                    float(rtm_kps[gi, 15 + oth_c, 2]) > 2.0
                    and float(np.linalg.norm(b_ank - r_oth)) < max(28.0, 0.095 * pxm_i)
                )
                latched_arm = False
                if not dup_on_oth and grasp_mode[gi] == 0:
                    arm_pts = []
                    for sl_a in (3, 4, 5, 6):
                        if float(body_conf[gi, sl_a]) > 0.25 and np.isfinite(body_uv[gi, sl_a]).all():
                            arm_pts.append(body_uv[gi, sl_a])
                    for rk_a in (7, 8, 9, 10):
                        if float(rtm_kps[gi, rk_a, 2]) > 1.8:
                            arm_pts.append(rtm_kps[gi, rk_a, :2])
                    if arm_pts:
                        d_min_arm = min(float(np.linalg.norm(b_ank - ap)) for ap in arm_pts)
                        d_rtm_arm = min(float(np.linalg.norm(r_ank - ap)) for ap in arm_pts)
                        latched_arm = (d_min_arm < max(44.0, 0.15 * pxm_i)) and (d_rtm_arm > max(68.0, 0.24 * pxm_i))
                backed_by_mask = False
                if not (dup_on_oth or latched_arm) and mask_valid[gi, f_c] and np.isfinite(contours_uv[gi, f_c]).any():
                    mk_ctr = np.nanmean(contours_uv[gi, f_c], axis=0)
                    rtm_boot_ctr = 0.5 * (r_ank + r_ft_mid)
                    # 4-way multimodal consensus: RTMW ankle + toe + heel + SAM2 boot mask all agree, while legacy body_uv jumped > 95px off
                    if (
                        float(np.linalg.norm(mk_ctr - rtm_boot_ctr)) <= max(36.0, 0.14 * pxm_i)
                        and float(np.linalg.norm(b_ank - mk_ctr)) > max(95.0, 0.35 * pxm_i)
                    ):
                        if (not mask_valid[gi, oth_c]) or float(np.linalg.norm(mk_ctr - np.nanmean(contours_uv[gi, oth_c], axis=0))) > 42.0:
                            backed_by_mask = True
                if not (dup_on_oth or latched_arm or backed_by_mask):
                    continue
            body_uv[gi, 11 + f_c] = r_ank
            body_conf[gi, 11 + f_c] = float(np.clip((r_ank_cf - 1.5) / 4.5, 0.45, 0.95))
            if float(rtm_kps[gi, 13 + f_c, 2]) > 2.0:
                body_uv[gi, 9 + f_c] = rtm_kps[gi, 13 + f_c, :2]
                body_conf[gi, 9 + f_c] = float(np.clip((float(rtm_kps[gi, 13 + f_c, 2]) - 1.5) / 4.5, 0.45, 0.95))
            coh_rtm_rec += 1
    if coh_rtm_rec:
        print(f"  Recovered {coh_rtm_rec} fast/flying free-leg observations from coherent RTMW133 ankle+foot clusters.")

    # Spin support-vs-free leg geometric invariant:
    # During a single-foot spin hold (spin_support_foot == sup), the supporting foot is on the ice (below pelvis in 2D);
    # if RTMW/2D puts the supporting ankle at/above hip height while putting the free ankle down on the ice, un-swap L/R;
    # if the supporting ankle collapsed up onto the raised free leg, suppress that false off-ice support detection.
    spin_unswap_cnt, spin_sup_dup_cnt = 0, 0
    for gi in np.flatnonzero(spin_support_foot >= 0):
        sup = int(spin_support_foot[gi])
        free = 1 - sup
        hy = float(ref_hip_uv[gi, 1])
        pxm = float(px_per_m[gi])
        r_sup_ok = rtm_kps[gi, 15 + sup, 2] > 1.2
        r_free_ok = rtm_kps[gi, 15 + free, 2] > 1.2
        if r_sup_ok and (rtm_kps[gi, 15 + sup, 1] < hy + 0.08 * pxm):
            if r_free_ok and (rtm_kps[gi, 15 + free, 1] > hy + 0.16 * pxm) and (rtm_kps[gi, 15 + free, 1] > rtm_kps[gi, 15 + sup, 1] + 0.22 * pxm):
                for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                    rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                spin_unswap_cnt += 1
            else:
                for k_off in (13 + sup, 15 + sup, 17 + 3 * sup, 18 + 3 * sup, 19 + 3 * sup):
                    rtm_kps[gi, k_off, 2] = 0.0
                mask_valid[gi, sup] = False
                spin_sup_dup_cnt += 1

        b_sup_ok = body_conf[gi, 11 + sup] > 0.15 and np.isfinite(body_uv[gi, 11 + sup]).all()
        b_free_ok = body_conf[gi, 11 + free] > 0.15 and np.isfinite(body_uv[gi, 11 + free]).all()
        if b_sup_ok and (body_uv[gi, 11 + sup, 1] < hy + 0.08 * pxm):
            if b_free_ok and (body_uv[gi, 11 + free, 1] > hy + 0.16 * pxm) and (body_uv[gi, 11 + free, 1] > body_uv[gi, 11 + sup, 1] + 0.22 * pxm):
                for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                    body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                    body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
            else:
                body_conf[gi, [9 + sup, 11 + sup]] = 0.0
    if spin_unswap_cnt or spin_sup_dup_cnt:
        print(f"  Spin support invariant un-swapped {spin_unswap_cnt} inverted spin frames and suppressed {spin_sup_dup_cnt} off-ice support duplicates.")

    # Label-symmetric 2D spin-axis ground-pivot vs orbiting-free-leg invariant:
    # P_pivot_2d(t) = (G_14(0.5*(u_hipL + u_hipR)), M_15(max(v_ankL, v_ankR))) is 100% invariant to L/R swaps.
    # In any single-foot spin hold (especially low sit / forward-upright spins where vertical dv alone is small),
    # if 2D latched the free-leg label onto the stationary ground pivot while putting the support-leg label on the
    # wide-orbiting free leg, un-swap L/R before foot-keypoint extraction and 3D spin tomography!
    piv_orb_bo_cnt, piv_orb_rtm_cnt = 0, 0
    for sh_po in events.get("spin_holds", []):
        r0_po, r1_po = float(sh_po["range"][0]), float(sh_po["range"][1])
        sup_po = 0 if sh_po.get("support") == "left" else 1
        free_po = 1 - sup_po
        sel_po = np.flatnonzero((times_s >= r0_po - 1e-4) & (times_s <= r1_po + 1e-4))
        if len(sel_po) < 6:
            continue
        ok_h_po = (
            (body_conf[sel_po, 7] > 0.20)
            & (body_conf[sel_po, 8] > 0.20)
            & np.isfinite(body_uv[sel_po, 7:9]).all(axis=(1, 2))
        )
        if int(ok_h_po.sum()) < 4:
            continue
        uh_raw_po = 0.5 * (body_uv[sel_po, 7, 0] + body_uv[sel_po, 8, 0])
        u_axis_po = gaussian_filter1d(
            np.interp(np.arange(len(sel_po)), np.flatnonzero(ok_h_po), uh_raw_po[ok_h_po]),
            sigma=14.0,
            mode="nearest",
        )
        vmax_po = np.maximum(
            np.where(body_conf[sel_po, 11] > 0.20, body_uv[sel_po, 11, 1], -1e9),
            np.where(body_conf[sel_po, 12] > 0.20, body_uv[sel_po, 12, 1], -1e9),
        )
        vok_po = np.flatnonzero(vmax_po > 0.0)
        if len(vok_po) < 4:
            continue
        m_win = min(15, len(sel_po) if len(sel_po) % 2 == 1 else max(3, len(sel_po) - 1))
        v_ice_po = median_filter(np.interp(np.arange(len(sel_po)), vok_po, vmax_po[vok_po]), size=m_win)
        piv_2d_po = np.column_stack([u_axis_po, v_ice_po])

        for loc_k, gi in enumerate(sel_po):
            pxm_g = float(px_per_m[gi])
            sep_min = max(26.0, 0.095 * pxm_g)
            margin_po = max(28.0, 0.105 * pxm_g)
            piv_max_po = max(78.0, 0.32 * pxm_g)
            piv_pt = piv_2d_po[loc_k]

            if (
                body_conf[gi, 11] > 0.20
                and body_conf[gi, 12] > 0.20
                and np.isfinite(body_uv[gi, 11:13]).all()
                and float(np.linalg.norm(body_uv[gi, 11] - body_uv[gi, 12])) > sep_min
            ):
                d_sup_b = float(np.linalg.norm(body_uv[gi, 11 + sup_po] - piv_pt))
                d_free_b = float(np.linalg.norm(body_uv[gi, 11 + free_po] - piv_pt))
                if (d_free_b + margin_po < d_sup_b) and (d_free_b < piv_max_po):
                    for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                        body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                        body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                    piv_orb_bo_cnt += 1

            rtm_sw_po = False
            if (
                rtm_kps[gi, 15, 2] > 1.2
                and rtm_kps[gi, 16, 2] > 1.2
                and float(np.linalg.norm(rtm_kps[gi, 15, :2] - rtm_kps[gi, 16, :2])) > sep_min
            ):
                dr_sup = float(np.linalg.norm(rtm_kps[gi, 15 + sup_po, :2] - piv_pt))
                dr_free = float(np.linalg.norm(rtm_kps[gi, 15 + free_po, :2] - piv_pt))
                if (dr_free + margin_po < dr_sup) and (dr_free < piv_max_po):
                    for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                        rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                    contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                    mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                    mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                    piv_orb_rtm_cnt += 1
                    rtm_sw_po = True

            if (not rtm_sw_po) and mask_valid[gi, 0] and mask_valid[gi, 1]:
                m_sup_c = np.nanmean(contours_uv[gi, sup_po], axis=0)
                m_free_c = np.nanmean(contours_uv[gi, free_po], axis=0)
                if np.isfinite(m_sup_c).all() and np.isfinite(m_free_c).all() and float(np.linalg.norm(m_sup_c - m_free_c)) > sep_min:
                    dm_sup = float(np.linalg.norm(m_sup_c - piv_pt))
                    dm_free = float(np.linalg.norm(m_free_c - piv_pt))
                    if (dm_free + margin_po < dm_sup) and (dm_free < piv_max_po + 16.0):
                        contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                        mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                        mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                        piv_orb_rtm_cnt += 1
    if piv_orb_bo_cnt or piv_orb_rtm_cnt:
        print(
            f"  Spin 2D ground-pivot vs orbit invariant un-swapped {piv_orb_bo_cnt} body and "
            f"{piv_orb_rtm_cnt} RTMW/mask sit/upright spin frames."
        )

    # Flight takeoff/landing support-foot & single-knee ice-contact geometric invariants
    flight_unswap_bo, flight_unswap_rtm = 0, 0
    for k_fl, br_fl in enumerate(raw_jump_brackets_s):
        t_tk0, t_tk1 = float(br_fl[0, 0]), float(br_fl[0, 1])
        t_ld0, t_ld1 = float(br_fl[1, 0]), float(br_fl[1, 1])
        checks_fl = []
        if k_fl < len(takeoff_feet) and takeoff_feet[k_fl] is not None:
            checks_fl.append((int(takeoff_feet[k_fl]), t_tk0 - 0.04, t_tk1 + 0.02))
        if k_fl < len(landing_feet) and landing_feet[k_fl] is not None:
            checks_fl.append((int(landing_feet[k_fl]), t_ld0 - 0.02, t_ld1 + 0.12))
        for f_ice, tw0, tw1 in checks_fl:
            f_air = 1 - f_ice
            for gi in np.flatnonzero((times_s >= tw0) & (times_s <= tw1)):
                pxm_g = float(px_per_m[gi])
                dz_thr = max(20.0, 0.115 * pxm_g)
                if rtm_kps[gi, 15 + f_ice, 2] > 1.2 and rtm_kps[gi, 15 + f_air, 2] > 1.2:
                    if float(rtm_kps[gi, 15 + f_ice, 1]) < float(rtm_kps[gi, 15 + f_air, 1]) - dz_thr:
                        for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                            rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                        contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                        mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                        mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                        flight_unswap_rtm += 1
                if (
                    body_conf[gi, 11 + f_ice] > 0.20
                    and body_conf[gi, 11 + f_air] > 0.20
                    and np.isfinite(body_uv[gi, 11:13]).all()
                ):
                    if float(body_uv[gi, 11 + f_ice, 1]) < float(body_uv[gi, 11 + f_air, 1]) - dz_thr:
                        for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                            body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                            body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                        flight_unswap_bo += 1
    if flight_unswap_bo or flight_unswap_rtm:
        print(f"  Flight support-foot invariant un-swapped {flight_unswap_bo} body and {flight_unswap_rtm} RTMW/mask takeoff/landing frames.")

    knee_unswap_bo, knee_unswap_rtm = 0, 0
    single_knee = (~spin_zone_mask) & ((knee_contact_mask[:, 0] > 0.5) ^ (knee_contact_mask[:, 1] > 0.5))
    for gi in np.flatnonzero(single_knee):
        k_on = 0 if knee_contact_mask[gi, 0] > 0.5 else 1
        k_off = 1 - k_on
        dz_kn = max(16.0, 0.095 * float(px_per_m[gi]))
        if rtm_kps[gi, 13 + k_on, 2] > 1.2 and rtm_kps[gi, 13 + k_off, 2] > 1.2:
            if float(rtm_kps[gi, 13 + k_on, 1]) < float(rtm_kps[gi, 13 + k_off, 1]) - dz_kn:
                for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                    rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                knee_unswap_rtm += 1
        if body_conf[gi, 9 + k_on] > 0.20 and body_conf[gi, 9 + k_off] > 0.20 and np.isfinite(body_uv[gi, 9:11]).all():
            if float(body_uv[gi, 9 + k_on, 1]) < float(body_uv[gi, 9 + k_off, 1]) - dz_kn:
                for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                    body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                    body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                knee_unswap_bo += 1

    # Long-window (31-frame) median L/R track consistency on kneeling sequences so 4-12f alternating flips unify cleanly
    kneel_any = (~spin_zone_mask) & (knee_contact_mask.max(axis=1) > 0.5)
    if kneel_any.any():
        for s in shots:
            sel_k = np.flatnonzero((shot_ids == s) & kneel_any)
            if len(sel_k) < 15:
                continue
            ok_pair_b = (body_conf[sel_k, 11] > 0.25) & (body_conf[sel_k, 12] > 0.25) & np.isfinite(body_uv[sel_k, 11:13]).all((1, 2))
            if ok_pair_b.sum() >= 11:
                vec_b = np.zeros((len(sel_k), 2), dtype=np.float64)
                val_b = np.flatnonzero(ok_pair_b)
                for c in (0, 1):
                    raw_d = body_uv[sel_k[val_b], 11, c] - body_uv[sel_k[val_b], 12, c]
                    vec_b[:, c] = median_filter(np.interp(np.arange(len(sel_k)), val_b, raw_d), size=min(31, len(sel_k) | 1))
                for loc_i, gi in enumerate(sel_k):
                    if ok_pair_b[loc_i] and np.linalg.norm(vec_b[loc_i]) > max(22.0, 0.12 * float(px_per_m[gi])):
                        cur_d = body_uv[gi, 11] - body_uv[gi, 12]
                        if np.linalg.norm(cur_d) > 20.0 and float(np.dot(cur_d, vec_b[loc_i])) < -0.35 * float(np.linalg.norm(cur_d) * np.linalg.norm(vec_b[loc_i])):
                            for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                                body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                                body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                            knee_unswap_bo += 1
            ok_pair_r = (rtm_kps[sel_k, 15, 2] > 1.2) & (rtm_kps[sel_k, 16, 2] > 1.2)
            if ok_pair_r.sum() >= 11:
                vec_r = np.zeros((len(sel_k), 2), dtype=np.float64)
                val_r = np.flatnonzero(ok_pair_r)
                for c in (0, 1):
                    raw_dr = rtm_kps[sel_k[val_r], 15, c] - rtm_kps[sel_k[val_r], 16, c]
                    vec_r[:, c] = median_filter(np.interp(np.arange(len(sel_k)), val_r, raw_dr), size=min(31, len(sel_k) | 1))
                for loc_i, gi in enumerate(sel_k):
                    if ok_pair_r[loc_i] and np.linalg.norm(vec_r[loc_i]) > max(22.0, 0.12 * float(px_per_m[gi])):
                        cur_dr = rtm_kps[gi, 15, :2] - rtm_kps[gi, 16, :2]
                        if np.linalg.norm(cur_dr) > 20.0 and float(np.dot(cur_dr, vec_r[loc_i])) < -0.35 * float(np.linalg.norm(cur_dr) * np.linalg.norm(vec_r[loc_i])):
                            for a, b_id in [(11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
                                rtm_kps[gi, [a, b_id]] = rtm_kps[gi, [b_id, a]]
                            contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                            mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                            mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                            knee_unswap_rtm += 1
    if knee_unswap_bo or knee_unswap_rtm:
        print(f"  Kneeling L/R invariant un-swapped {knee_unswap_bo} body and {knee_unswap_rtm} RTMW/mask kneeling frames.")

    # Anatomical foot keypoints [toe_mid, big_toe, heel]
    anat_foot_uv = np.zeros((n, 2, 3, 2), dtype=np.float32)
    anat_foot_conf = np.zeros((n, 2, 3), dtype=np.float32)
    for f in range(2):
        btoe = rtm_kps[:, 17 + 3 * f, :2]
        stoe = rtm_kps[:, 18 + 3 * f, :2]
        heel = rtm_kps[:, 19 + 3 * f, :2]
        c_bt = np.clip((rtm_kps[:, 17 + 3 * f, 2] - 1.6) / 4.2, 0.0, 0.95)
        c_st = np.clip((rtm_kps[:, 18 + 3 * f, 2] - 1.6) / 4.2, 0.0, 0.95)
        c_hl = np.clip((rtm_kps[:, 19 + 3 * f, 2] - 1.6) / 4.2, 0.0, 0.95)
        anat_foot_uv[:, f, 0] = 0.5 * (btoe + stoe)
        anat_foot_uv[:, f, 1] = btoe
        anat_foot_uv[:, f, 2] = heel
        anat_foot_conf[:, f, 0] = np.minimum(c_bt, c_st)
        anat_foot_conf[:, f, 1] = c_bt
        anat_foot_conf[:, f, 2] = c_hl

    # Handle off-screen lower-body crop (e.g. S01 waist-up opening) & near-board foreground occlusion (e.g. S19/S20)
    boots_offscreen_mask = np.zeros(n, dtype=bool)
    standing_lock_mask = np.zeros(n, dtype=bool)
    # A stationary stance may continue into the full-length view. Keep the
    # visible knees, ankles and lower-leg masks active throughout that part.
    for start_s, end_s in events.get("standing_ranges_s", []):
        if not np.isfinite([start_s, end_s]).all() or start_s > end_s:
            raise ValueError("Invalid stationary stance interval")
        standing_lock_mask |= (times_s >= start_s) & (times_s <= end_s)
    for lc in events.get("lower_body_crop", []):
        if lc.get("both_boots_below_image", True):
            t_c0, t_c1 = float(lc["range"][0]), float(lc["range"][1])
            sel_c = (times_s >= t_c0) & (times_s <= t_c1)
            boots_offscreen_mask |= sel_c
            anat_foot_conf[sel_c] = 0.0
            body_conf[sel_c, 11:13] = 0.0
            mask_valid[sel_c] = False
            if "knees_below_until" in lc:
                sel_k = (times_s >= t_c0) & (times_s <= float(lc["knees_below_until"]))
                body_conf[sel_k, 9:11] = 0.0
            if "standing_until" in lc:
                standing_lock_mask |= (times_s >= t_c0) & (times_s <= float(lc["standing_until"]))

    for nb in events.get("near_board", []):
        s_nb = str(nb["shot"])
        anchors = np.asarray(nb["anchors"], dtype=np.float64)  # [t, x_inner, x_outer] or [t, y_board, ...]
        sel_nb = np.flatnonzero(shot_ids == s_nb)
        if len(sel_nb) == 0 or len(anchors) == 0:
            continue
        side_img = str(nb.get("side_of_image", ""))
        row_lo = float(nb.get("rows", [600, 1080])[0])
        x_lim = np.interp(times_s[sel_nb], anchors[:, 0], anchors[:, 2])
        for loc_k, gi in enumerate(sel_nb):
            for f in range(2):
                u_a, v_a = body_uv[gi, 11 + f]
                in_board = (v_a >= row_lo) and ((u_a <= x_lim[loc_k]) if side_img == "left" else (u_a >= x_lim[loc_k]))
                if in_board and mask_valid[gi, f] == False:
                    anat_foot_conf[gi, f] *= 0.15
                    if body_conf[gi, 11 + f] < 0.55:
                        body_conf[gi, 11 + f] *= 0.20

    # 1) Projective 3D rigid-boot geometry + shin-axis transverse bounds (relaxed slightly during hand-held catch/Biellmann)
    mist_heel_rej, mist_toe_rej = 0, 0
    is_grasp = grasp_mode > 0
    for f in range(2):
        kn = body_uv[:, 9 + f]
        ank = body_uv[:, 11 + f]
        ank_ok = np.isfinite(ank).all(-1) & (body_conf[:, 11 + f] > 0.35)
        kn_ok = ank_ok & np.isfinite(kn).all(-1) & (body_conf[:, 9 + f] > 0.35)
        shin_vec = ank - kn
        shin_len = np.linalg.norm(shin_vec, axis=-1, keepdims=True)
        shin_u = np.where(shin_len > 12.0, shin_vec / np.maximum(shin_len, 1.0), np.array([[0.0, 1.0]]))
        shin_perp = np.stack([-shin_u[:, 1], shin_u[:, 0]], axis=-1)

        rel_hl = anat_foot_uv[:, f, 2] - ank
        d_ank_hl = np.linalg.norm(rel_hl, axis=-1)
        hl_trans = np.abs((rel_hl * shin_perp).sum(axis=-1))
        hl_upward = -(rel_hl * shin_u).sum(axis=-1)
        scale_g = np.where(is_grasp, 1.35, 1.0)
        bad_hl = ank_ok & (
            (d_ank_hl > scale_g * (0.105 * px_per_m + 9.0))
            | (kn_ok & (~is_grasp) & (hl_trans > (0.075 * px_per_m + 7.5)))
            | (kn_ok & (~is_grasp) & (hl_upward > (0.045 * px_per_m + 6.0)))
        )
        anat_foot_conf[bad_hl, f, 2] = 0.0
        mist_heel_rej += int(bad_hl.sum())

        for pt_k in (0, 1):
            d_ank_t = np.linalg.norm(anat_foot_uv[:, f, pt_k] - ank, axis=-1)
            d_hl_t = np.linalg.norm(anat_foot_uv[:, f, pt_k] - anat_foot_uv[:, f, 2], axis=-1)
            hl_valid = anat_foot_conf[:, f, 2] > 0.30
            bad_t = (ank_ok & (d_ank_t > scale_g * (0.225 * px_per_m + 10.5))) | (
                hl_valid & (d_hl_t > scale_g * (0.250 * px_per_m + 10.5))
            )
            anat_foot_conf[bad_t, f, pt_k] = 0.0
            if pt_k == 0:
                mist_toe_rej += int(bad_t.sum())
    print(f"Projective rigid-boot filter rejected {mist_heel_rej} mist-spray heels and {mist_toe_rej} mist-spray toes.")

    # Load 3D pose priors and fuse/unwrap with static spin/jump reference
    crop_valid, raw_root, raw_prior, raw_pelvis = load_pose_priors_general(inputs_dir, pose_priors_path, idx, pts)

    # Guard against GVHMR 100m spin outliers in pelvis_init
    pelvis_init = static_pelvis.copy()
    if raw_pelvis is not None:
        gv_in_rink = (
            crop_valid
            & np.isfinite(raw_pelvis).all(1)
            & (np.abs(raw_pelvis[:, 0]) < 31.0)
            & (np.abs(raw_pelvis[:, 1]) < 16.0)
            & (~spin_zone_mask)
            & (~boots_offscreen_mask)
            & (~hand_support_mask)
        )
        if gv_in_rink.any():
            pelvis_init[gv_in_rink] = 0.5 * raw_pelvis[gv_in_rink] + 0.5 * static_pelvis[gv_in_rink]

    jump_brackets_s, toe_pick_brackets = detect_refined_flights_and_toepicks(
        times_s, jump_names, raw_jump_brackets_s, takeoff_feet, edge_only_flags, rtm_kps
    )
    good = crop_valid & (np.isfinite(raw_pelvis).all(1) if raw_pelvis is not None else np.isfinite(raw_root).all((1, 2)))
    sel_pr_swap = np.zeros(n, dtype=bool)
    for sw_r in events.get("prior_lr_swap_ranges", []):
        sel_pr_swap |= good & (times_s >= float(sw_r[0]) - 1e-4) & (times_s <= float(sw_r[1]) + 1e-4)
    if sel_pr_swap.any():
        raw_prior = unswap_leg_priors_2bone(raw_root, raw_prior, rest, parents, sel_pr_swap)
        print(f"  Un-swapped 3D pose prior L/R legs across {int(sel_pr_swap.sum())} frames.")
    raw_root, raw_prior = denoise_per_frame_pose_priors(
        raw_root, raw_prior, good, shot_ids, times_s, jump_brackets_s, spin_zone_mask
    )
    good_idx = np.flatnonzero(good)
    t_good = np.clip(times_s, times_s[good_idx[0]], times_s[good_idx[-1]])
    prior_root_gv = Slerp(times_s[good_idx], Rotation.from_matrix(raw_root[good_idx]))(t_good).as_matrix()
    prior_local_gv = np.empty_like(raw_prior)
    for j in range(21):
        prior_local_gv[:, j] = Slerp(times_s[good_idx], Rotation.from_matrix(raw_prior[good_idx, j]))(t_good).as_matrix()

    # Foreground silhouette distance field (computed before 3D spin tomography so multi-view silhouette chamfer is ready)
    sil_masks = np.unpackbits(sil_bits, axis=-1)[..., :128]
    sil_dist_px = np.zeros((n, 128, 128), dtype=np.float32)
    for i in range(n):
        if sil_qual[i] > 0.2 and sil_roi[i, 2] > 16:
            outside = (sil_masks[i] == 0).astype(np.uint8)
            if outside.any() and not outside.all():
                sil_dist_px[i] = cv2.distanceTransform(outside, cv2.DIST_L2, 3) * (float(sil_roi[i, 2]) / 128.0)

    spin_holds_cfg = events.get("spin_holds", [])
    spin_ranges_unhandled = [
        (t_s0, t_s1, sp_nm)
        for (t_s0, t_s1, sp_nm) in spin_ranges_s
        if not any(min(t_s1, float(sh["range"][1])) > max(t_s0, float(sh["range"][0])) + 0.05 for sh in spin_holds_cfg)
    ]

    sh_diff_x = rtm_kps[:, 5, 0] - rtm_kps[:, 6, 0]
    prior_root, prior_local = fuse_and_unwrap_priors(
        times_s, prior_root_gv, prior_local_gv, static_root, static_local,
        sh_diff_x, jump_brackets_s, spin_ranges_unhandled, offscreen_ranges_s,
        hand_support_ranges_s=hand_support_ranges_s, jump_names=jump_names,
        shot_ids=shot_ids, prior_valid=good,
    )
    prior_local = sanitize_legs_anatomically(
        prior_root, prior_local, rest, parents, mass_ids, mass_offsets, mass_fraction, skate_geom["mount_local_m"],
    )

    # Determine skater's natural spin sign (+1 CCW / -1 CW) from unwrapped multi-rev jumps or fallback +1 CCW
    yaw_after_jumps = np.unwrap(np.arctan2(prior_root[:, 1, 0], prior_root[:, 0, 0]))
    jump_yaw_sum = 0.0
    for br_j in jump_brackets_s:
        j0 = max(0, int(np.searchsorted(times_s, float(br_j[0, 0]))))
        j1 = min(n - 1, int(np.searchsorted(times_s, float(br_j[1, 1]))))
        if j1 > j0 + 4 and abs(yaw_after_jumps[j1] - yaw_after_jumps[j0]) > np.deg2rad(200.0):
            jump_yaw_sum += float(yaw_after_jumps[j1] - yaw_after_jumps[j0])
    nat_spin_sign = -1.0 if jump_yaw_sum < -np.pi else 1.0

    prior_root, prior_local, pelvis_init, spin_tomography_mask = apply_spin_tomography_to_priors(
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
        rest,
        parents,
        skate_geom["blade_pts_local_m"],
        skate_geom["anat_foot_local_m"],
        joint_offsets,
        native_joint_ids,
        c_rot,
        c_centre_m,
        fx_arr,
        fy_arr,
        cam.midpoint["cx"][idx],
        cam.midpoint["cy"][idx],
        default_spin_sign=nat_spin_sign,
    )

    # Cross-cut stationary stance propagation & off-screen lower-body level-ice stance anchoring
    if standing_lock_mask.any() and boots_offscreen_mask.any():
        st_diff = np.diff(standing_lock_mask.astype(int), prepend=0, append=0)
        for sa, sb in zip(np.flatnonzero(st_diff == 1), np.flatnonzero(st_diff == -1) - 1):
            sub_sl = np.arange(sa, sb + 1)
            in_view_st = sub_sl[~boots_offscreen_mask[sub_sl]]
            off_view_st = sub_sl[boots_offscreen_mask[sub_sl]]
            if len(in_view_st) >= 3 and len(off_view_st) >= 1:
                pelvis_init[off_view_st] = np.median(pelvis_init[in_view_st], axis=0)
                ref_fr = int(in_view_st[-1] if in_view_st[-1] < off_view_st[0] else in_view_st[0])
                for j_low in (0, 1, 3, 4, 6, 7, 9, 10):
                    prior_local[off_view_st, j_low] = prior_local[ref_fr, j_low]
                print(
                    f"  Anchored cross-cut off-screen stationary stance [{times_s[off_view_st[0]]:.2f}..{times_s[off_view_st[-1]]:.2f}s] "
                    f"from visible stationary frames ({len(in_view_st)}f)."
                )

    off_glide_mask = boots_offscreen_mask & (~standing_lock_mask) & (~hand_support_mask)
    if off_glide_mask.any():
        og_diff = np.diff(off_glide_mask.astype(int), prepend=0, append=0)
        for oa, ob in zip(np.flatnonzero(og_diff == 1), np.flatnonzero(og_diff == -1) - 1):
            # Replace hallucinated mid-air knee-kick priors during waist-up opening/closing glides with a calm, level two-foot glide stance
            ref_idx = min(n - 1, ob + 3) if ob + 1 < n else max(0, oa - 3)
            neutral_legs = np.broadcast_to(np.eye(3, dtype=np.float64), (21, 3, 3)).copy()
            # Slight natural skating knee bend (+16 deg knee, -9 deg hip, -7 deg ankle) so both skates glide level on z=0
            neutral_legs[0] = Rotation.from_rotvec([-np.deg2rad(9.0), 0.0, 0.0]).as_matrix()
            neutral_legs[1] = Rotation.from_rotvec([-np.deg2rad(9.0), 0.0, 0.0]).as_matrix()
            neutral_legs[3] = Rotation.from_rotvec([np.deg2rad(16.0), 0.0, 0.0]).as_matrix()
            neutral_legs[4] = Rotation.from_rotvec([np.deg2rad(16.0), 0.0, 0.0]).as_matrix()
            neutral_legs[6] = Rotation.from_rotvec([-np.deg2rad(7.0), 0.0, 0.0]).as_matrix()
            neutral_legs[7] = Rotation.from_rotvec([-np.deg2rad(7.0), 0.0, 0.0]).as_matrix()
            ia_g = max(0, oa - 10)
            ib_g = min(n - 1, ob + 12)
            for gi in range(ia_g, ib_g + 1):
                if gi < oa:
                    w_g = (gi - ia_g + 1) / max(oa - ia_g + 1, 1)
                elif gi > ob:
                    w_g = (ib_g - gi + 1) / max(ib_g - ob + 1, 1)
                else:
                    w_g = 1.0
                w_g = 0.5 * (1.0 - np.cos(np.pi * np.clip(w_g, 0.0, 1.0)))
                for j_low in (0, 1, 3, 4, 6, 7, 9, 10):
                    q_cur = Rotation.from_matrix(prior_local[gi, j_low]).as_quat()
                    q_neu = Rotation.from_matrix(neutral_legs[j_low]).as_quat()
                    if np.dot(q_cur, q_neu) < 0.0:
                        q_neu = -q_neu
                    q_mix = (1.0 - w_g) * q_cur + w_g * q_neu
                    q_mix /= max(float(np.linalg.norm(q_mix)), 1e-8)
                    prior_local[gi, j_low] = Rotation.from_quat(q_mix).as_matrix()
            print(f"  Leveled off-screen lower-body gliding stance across [{times_s[oa]:.2f}..{times_s[ob]:.2f}s] (ref={times_s[ref_idx]:.2f}s).")

    # Suppress hidden free skate when occluded behind thigh/skirt (e.g. events["hidden_free_skate"])
    for hfs in events.get("hidden_free_skate", []):
        t_h0, t_h1 = float(hfs["range"][0]), float(hfs["range"][1])
        f_hid = 0 if hfs.get("side") == "left" else 1
        sel_hid = (times_s >= t_h0) & (times_s <= t_h1)
        anat_foot_conf[sel_hid, f_hid] *= 0.05
        mask_valid[sel_hid, f_hid] = False

    # 2) Selective Per-Keypoint 2D Self-Occlusion Duplicate-Collapse Guard + Spin Elevated Free-Leg Invariant
    local55 = np.broadcast_to(np.eye(3), (n, 55, 3, 3)).copy()
    local55[:, 0] = prior_root
    local55[:, 1:22] = prior_local
    j_pri, R_pri, _, _ = evaluate_fk(
        np.zeros((n, 3)), local55,
        dict(rest=rest, parents=parents, mass_ids=mass_ids, mass_offsets=mass_offsets, mass_fraction=mass_fraction),
        skate_geom["mount_local_m"],
    )

    # Filter 180°-inverted 2D toe-heel hallucinations on bare/blurred boots where RTMW swapped toe and heel on the same boot
    ft_pri_world = (pelv_ref[:, None, None, :] + j_pri[:, [7, 8], None, :]) + np.einsum(
        "nfij,fkj->nfki", R_pri[:, [7, 8]], skate_geom["anat_foot_local_m"][:, [0, 2]]
    )
    uv_ft_pri = optical(ft_pri_world.reshape(n, 4, 3), camera_nodes(cam)[1], idx, scale_scene).reshape(n, 2, 2, 2)
    vec_ft_pri = uv_ft_pri[:, :, 0] - uv_ft_pri[:, :, 1]
    vec_ft_obs = anat_foot_uv[:, :, 0].astype(np.float64) - anat_foot_uv[:, :, 2].astype(np.float64)
    len_ft_pri = np.linalg.norm(vec_ft_pri, axis=-1)
    len_ft_obs = np.linalg.norm(vec_ft_obs, axis=-1)
    cos_ft_dir = (vec_ft_pri * vec_ft_obs).sum(axis=-1) / np.maximum(len_ft_pri * len_ft_obs, 1e-6)
    inv_toe_heel = (
        (~hand_support_mask[:, None])
        & (~fast_leg_mask[:, None])
        & (grasp_mode[:, None] == 0)
        & (len_ft_pri > 16.0)
        & (len_ft_obs > 12.0)
        & ((anat_foot_conf[:, :, 0] > 0.10) | (anat_foot_conf[:, :, 2] > 0.10))
        & (cos_ft_dir < -0.22)
    )
    if inv_toe_heel.any():
        anat_foot_conf[inv_toe_heel] = 0.0
        print(f"  Rejected {int(inv_toe_heel.sum())} anatomically inverted (>103°) 2D toe-heel hallucinations.")

    # During spin_tomography holds, un-swap 2D lower-limb detections when RTMW swapped the stationary support pivot and orbiting free leg!
    uv_ank_tomo = optical(
        pelvis_init[:, None, :] + j_pri[:, [7, 8]], camera_nodes(cam)[1], idx, scale_scene
    )
    spin_tomo_leg_unswap = 0
    for gi in np.flatnonzero(spin_tomography_mask & (spin_support_foot >= 0)):
        pxm_g = float(px_per_m[gi])
        thr_leg = max(34.0, 0.14 * pxm_g)
        b_ok_both = (
            body_conf[gi, 11] > 0.25
            and body_conf[gi, 12] > 0.25
            and np.isfinite(body_uv[gi, 11:13]).all()
            and float(np.linalg.norm(body_uv[gi, 11] - body_uv[gi, 12])) > max(26.0, 0.09 * pxm_g)
        )
        if b_ok_both:
            d_id_b = float(
                np.linalg.norm(uv_ank_tomo[gi, 0] - body_uv[gi, 11])
                + np.linalg.norm(uv_ank_tomo[gi, 1] - body_uv[gi, 12])
            )
            d_sw_b = float(
                np.linalg.norm(uv_ank_tomo[gi, 0] - body_uv[gi, 12])
                + np.linalg.norm(uv_ank_tomo[gi, 1] - body_uv[gi, 11])
            )
            if (d_sw_b + thr_leg < d_id_b) and (d_sw_b < 0.55 * pxm_g + 65.0):
                for s_a, s_b in [(7, 8), (9, 10), (11, 12)]:
                    body_uv[gi, [s_a, s_b]] = body_uv[gi, [s_b, s_a]]
                    body_conf[gi, [s_a, s_b]] = body_conf[gi, [s_b, s_a]]
                anat_foot_uv[gi, [0, 1]] = anat_foot_uv[gi, [1, 0]]
                anat_foot_conf[gi, [0, 1]] = anat_foot_conf[gi, [1, 0]]
                contours_uv[gi, [0, 1]] = contours_uv[gi, [1, 0]]
                mask_valid[gi, [0, 1]] = mask_valid[gi, [1, 0]]
                mask_area[gi, [0, 1]] = mask_area[gi, [1, 0]]
                spin_tomo_leg_unswap += 1
    if spin_tomo_leg_unswap:
        print(f"  Spin tomography pivot-vs-orbit invariant un-swapped {spin_tomo_leg_unswap} 2D lower-limb spin frames.")

    # During single-foot spins (Camel, Layback, Catch, Biellmann, AND Sit spins),
    # reject or reassign false free-leg detections that collapsed onto the supporting ice skate pivot!
    spin_free_drop_rej, spin_sit_reassign = 0, 0
    for s in shots:
        sel = np.flatnonzero((shot_ids == s) & (spin_support_foot >= 0))
        if len(sel) == 0:
            continue
        for sup_val in (0, 1):
            sub = sel[spin_support_foot[sel] == sup_val]
            if len(sub) == 0:
                continue
            free_val = 1 - sup_val
            sup_ok_loc = np.flatnonzero((body_conf[sub, 11 + sup_val] > 0.30) & np.isfinite(body_uv[sub, 11 + sup_val]).all(-1))
            if len(sup_ok_loc) == 0:
                continue
            v_sup_med = float(np.median(body_uv[sub[sup_ok_loc], 11 + sup_val, 1]))
            sup_track_uv = None
            if len(sup_ok_loc) >= 4:
                sup_track_uv = np.column_stack([
                    median_filter(np.interp(np.arange(len(sub)), sup_ok_loc, body_uv[sub[sup_ok_loc], 11 + sup_val, c]), size=9)
                    for c in (0, 1)
                ])
            for loc_k, gi in enumerate(sub):
                dz_pri = float(j_pri[gi, 7 + free_val, 2] - j_pri[gi, 7 + sup_val, 2])
                pxm_g = float(px_per_m[gi])
                if dz_pri > 0.20:
                    v_max_allowed = v_sup_med - 0.40 * dz_pri * pxm_g
                    if body_conf[gi, 11 + free_val] > 0.05 and body_uv[gi, 11 + free_val, 1] > v_max_allowed:
                        body_conf[gi, 11 + free_val] = 0.0
                        anat_foot_conf[gi, free_val] = 0.0
                        mask_valid[gi, free_val] = False
                        spin_free_drop_rej += 1
                    else:
                        bad_ft = (anat_foot_conf[gi, free_val] > 0.05) & (anat_foot_uv[gi, free_val, :, 1] > v_max_allowed + 18.0)
                        if np.any(bad_ft):
                            anat_foot_conf[gi, free_val, bad_ft] = 0.0
                elif sup_track_uv is not None:
                    # Sit spin / horizontal free-leg spin: if free ankle/foot collapsed onto the stationary support pivot track,
                    # reassign to support (if support dropped out) or suppress the duplicate free-leg collapse!
                    piv_uv = sup_track_uv[loc_k]
                    tol_piv = max(28.0, 0.095 * pxm_g)
                    if body_conf[gi, 11 + free_val] > 0.15 and float(np.linalg.norm(body_uv[gi, 11 + free_val] - piv_uv)) < tol_piv:
                        if body_conf[gi, 11 + sup_val] <= 0.25:
                            body_uv[gi, 11 + sup_val] = body_uv[gi, 11 + free_val]
                            body_conf[gi, 11 + sup_val] = body_conf[gi, 11 + free_val]
                        body_conf[gi, 11 + free_val] = 0.0
                        spin_sit_reassign += 1
                    if anat_foot_conf[gi, free_val].max() > 0.15:
                        ft_c_free = 0.5 * (anat_foot_uv[gi, free_val, 0] + anat_foot_uv[gi, free_val, 2])
                        if float(np.linalg.norm(ft_c_free - piv_uv)) < tol_piv + 12.0:
                            if anat_foot_conf[gi, sup_val].max() <= 0.25:
                                anat_foot_uv[gi, sup_val] = anat_foot_uv[gi, free_val]
                                anat_foot_conf[gi, sup_val] = anat_foot_conf[gi, free_val]
                                if mask_valid[gi, free_val] and not mask_valid[gi, sup_val]:
                                    contours_uv[gi, sup_val] = contours_uv[gi, free_val]
                                    mask_valid[gi, sup_val] = True
                                    mask_area[gi, sup_val] = mask_area[gi, free_val]
                            anat_foot_conf[gi, free_val] = 0.0
                            if mask_valid[gi, free_val] and float(np.linalg.norm(np.nanmean(contours_uv[gi, free_val], axis=0) - piv_uv)) < tol_piv + 14.0:
                                mask_valid[gi, free_val] = False
                            spin_sit_reassign += 1
    if spin_free_drop_rej or spin_sit_reassign:
        print(
            f"  Spin support invariant rejected {spin_free_drop_rej} elevated free-leg collapses "
            f"and reassigned {spin_sit_reassign} sit-spin pivot cross-latches."
        )
    cam_fwd = c_rot[:, 2, :]
    depth_ank_rel = np.einsum("nfi,ni->nf", j_pri[:, [7, 8]], cam_fwd)

    # Suppress isolated 1-frame foot confidence flickers & clamp 1-frame SimCC spikes outside jumps/spins/fast kicks
    in_fast_zone = spin_zone_mask | fast_leg_mask
    for br in jump_brackets_s:
        in_fast_zone |= (times_s >= float(br[0, 0]) - 0.10) & (times_s <= float(br[1, 1]) + 0.14)
    flicker_rej, spike_clamp = 0, 0
    for s in shots:
        sel = np.flatnonzero(shot_ids == s)
        if len(sel) < 5:
            continue
        for loc_i in range(1, len(sel) - 1):
            gi = int(sel[loc_i])
            if in_fast_zone[gi]:
                continue
            gi_p, gi_n = int(sel[loc_i - 1]), int(sel[loc_i + 1])
            for f in (0, 1):
                for kp_i in range(3):
                    cf_c = float(anat_foot_conf[gi, f, kp_i])
                    if cf_c <= 0.05:
                        continue
                    cf_p, cf_n = float(anat_foot_conf[gi_p, f, kp_i]), float(anat_foot_conf[gi_n, f, kp_i])
                    if cf_p < 0.12 and cf_n < 0.12:
                        anat_foot_conf[gi, f, kp_i] = 0.0
                        flicker_rej += 1
                    elif cf_p > 0.22 and cf_n > 0.22:
                        p_p = anat_foot_uv[gi_p, f, kp_i].astype(np.float64)
                        p_n = anat_foot_uv[gi_n, f, kp_i].astype(np.float64)
                        p_c = anat_foot_uv[gi, f, kp_i].astype(np.float64)
                        p_m = 0.5 * (p_p + p_n)
                        if np.linalg.norm(p_n - p_p) < 16.0 and np.linalg.norm(p_c - p_m) > 10.5:
                            anat_foot_uv[gi, f, kp_i] = p_m.astype(np.float32)
                            anat_foot_conf[gi, f, kp_i] *= 0.75
                            spike_clamp += 1
    if flicker_rej or spike_clamp:
        print(f"  Stabilized 2D foot keypoints: suppressed {flicker_rej} 1-frame flickers, clamped {spike_clamp} 1-frame SimCC spikes.")

    # Precompute 2-frame local trajectory smoothness residual per shot to distinguish smooth tucked glides from 2-frame SimCC snaps
    ank_snap = np.zeros((n, 2), dtype=np.float64)
    ft_snap = np.zeros((n, 2, 3), dtype=np.float64)
    for s in shots:
        sel = np.flatnonzero(shot_ids == s)
        if len(sel) >= 5:
            for f in range(2):
                a_s = body_uv[sel, 11 + f].astype(np.float64)
                a_nb = 0.5 * (np.roll(a_s, 2, axis=0) + np.roll(a_s, -2, axis=0))
                a_nb[:2], a_nb[-2:] = a_s[:2], a_s[-2:]
                ank_snap[sel, f] = np.linalg.norm(a_s - a_nb, axis=-1)
                for kp_i in range(3):
                    p_s = anat_foot_uv[sel, f, kp_i].astype(np.float64)
                    p_nb = 0.5 * (np.roll(p_s, 2, axis=0) + np.roll(p_s, -2, axis=0))
                    p_nb[:2], p_nb[-2:] = p_s[:2], p_s[-2:]
                    ft_snap[sel, f, kp_i] = np.linalg.norm(p_s - p_nb, axis=-1)

    c_clean = np.where(np.isfinite(contours_uv), contours_uv, 0.0)
    lo_c = np.where(mask_valid[..., None], c_clean.min(axis=2), 0.0)
    hi_c = np.where(mask_valid[..., None], c_clean.max(axis=2), 0.0)
    m_wh = hi_c - lo_c
    both_m_valid = mask_valid[:, 0] & mask_valid[:, 1]
    inter_wh = np.maximum(0.0, np.minimum(hi_c[:, 0], hi_c[:, 1]) - np.maximum(lo_c[:, 0], lo_c[:, 1]))
    inter_a = inter_wh[:, 0] * inter_wh[:, 1]
    box_a0 = np.maximum(1.0, m_wh[:, 0, 0] * m_wh[:, 0, 1])
    box_a1 = np.maximum(1.0, m_wh[:, 1, 0] * m_wh[:, 1, 1])
    pair_overlap = np.where(both_m_valid, inter_a / np.minimum(box_a0, box_a1), 0.0)

    ft_center = 0.5 * (anat_foot_uv[:, :, 0] + anat_foot_uv[:, :, 2])
    ft_sep = np.linalg.norm(ft_center[:, 0] - ft_center[:, 1], axis=-1)
    ank_sep = np.linalg.norm(body_uv[:, 11] - body_uv[:, 12], axis=-1)
    near_pair = (ft_sep < 0.130 * px_per_m) | (ank_sep < 0.115 * px_per_m)
    occl_kp_cnt, occl_ank_cnt = 0, 0
    for i in np.flatnonzero(near_pair):
        back_f = 0 if depth_ank_rel[i, 0] >= depth_ank_rel[i, 1] else 1
        front_f = 1 - back_f
        pxm = px_per_m[i]

        # Back ankle: only suppress if truly collapsed onto front ankle (< 3.8cm) or transient crossing snap
        if (ank_sep[i] < max(0.038 * pxm, 11.5)) or (ank_sep[i] < 0.062 * pxm and ank_snap[i, back_f] > 0.052 * pxm):
            body_conf[i, 11 + back_f] *= 0.12
            occl_ank_cnt += 1

        front_pts = anat_foot_uv[i, front_f]  # (3, 2)
        has_front_poly = bool(mask_valid[i, front_f] and pair_overlap[i] < 0.45 and np.isfinite(contours_uv[i, front_f]).all())
        for kp_i in range(3):
            pt_b = anat_foot_uv[i, back_f, kp_i]
            d_min_front = float(np.min(np.linalg.norm(front_pts - pt_b[None, :], axis=-1)))
            d_same = float(np.linalg.norm(front_pts[kp_i] - pt_b))
            in_front = False
            if has_front_poly:
                in_front = cv2.pointPolygonTest(contours_uv[i, front_f], (float(pt_b[0]), float(pt_b[1])), True) > 3.5
            collapsed = (
                (d_min_front < max(0.038 * pxm, 11.5))
                or in_front
                or (d_same < 0.068 * pxm and ft_snap[i, back_f, kp_i] > 0.060 * pxm)
            )
            if collapsed:
                anat_foot_conf[i, back_f, kp_i] *= 0.06
                occl_kp_cnt += 1
    print(f"Selective duplicate-collapse guard suppressed {occl_ank_cnt} collapsed ankles and {occl_kp_cnt} collapsed foot keypoints.")

    # 3) Shot-local temporal outlier check ONLY outside rapid spins/jumps/fast kicks
    for f in range(2):
        for s in shots:
            sel = np.flatnonzero((shot_ids == s) & (~in_fast_zone))
            if len(sel) < 8:
                continue
            for k_pt in range(3):
                v_loc = np.flatnonzero(anat_foot_conf[sel, f, k_pt] > 0.25)
                if len(v_loc) >= 6:
                    interp_xy = np.column_stack([
                        np.interp(np.arange(len(sel)), v_loc, anat_foot_uv[sel[v_loc], f, k_pt, c]) for c in range(2)
                    ])
                    med_xy = np.column_stack([median_filter(interp_xy[:, c], size=7) for c in range(2)])
                    dev = np.linalg.norm(anat_foot_uv[sel, f, k_pt] - med_xy, axis=-1)
                    nb_mid = 0.5 * (np.roll(interp_xy, 1, axis=0) + np.roll(interp_xy, -1, axis=0))
                    nb_mid[0], nb_mid[-1] = interp_xy[0], interp_xy[-1]
                    lin_ft = np.linalg.norm(anat_foot_uv[sel, f, k_pt] - nb_mid, axis=-1)
                    bad_ft_out = (dev > (0.24 * px_per_m[sel] + 18.0)) & (lin_ft > 28.0)
                    anat_foot_conf[sel[bad_ft_out], f, k_pt] *= 0.04

    # Classify each foot's exposed_lower mask + build shin-trimmed union contour & outward overlap directions!
    knees_uv = body_uv[:, 9:11]
    ankles_uv = body_uv[:, 11:13]
    knees_ok = body_conf[:, 9:11] > 0.35
    ankles_ok = body_conf[:, 11:13] > 0.35
    shin_len_px = np.where(knees_ok & ankles_ok, np.linalg.norm(ankles_uv - knees_uv, axis=-1), 0.36 * px_per_m[:, None])
    shin_scale = np.median(shin_len_px, axis=1, keepdims=True).clip(35.0, 220.0)
    expected_area = (0.52 * shin_scale) ** 2
    area_ratio = mask_area / np.maximum(expected_area, 100.0)

    ankle_sep_px = np.where(ankles_ok.all(1), np.linalg.norm(ankles_uv[:, 0] - ankles_uv[:, 1], axis=-1), 999.0)
    mask_center = c_clean.mean(axis=2)
    dist_own = np.linalg.norm(mask_center - ankles_uv, axis=-1)
    dist_other = np.linalg.norm(mask_center - ankles_uv[:, ::-1], axis=-1)
    id_clear = (~ankles_ok.all(1, keepdims=True)) | (dist_own <= dist_other + 6.0)
    near_ankle = (~ankles_ok) | (dist_own < 1.15 * shin_scale)

    max_skate_px = 0.36 * px_per_m[:, None] + 12.0
    min_full_w_px = 0.10 * px_per_m[:, None]
    no_mist_plume = (m_wh[:, :, 0] <= max_skate_px) & (m_wh[:, :, 1] <= max_skate_px * 1.18)
    not_truncated = (m_wh[:, :, 0] >= min_full_w_px) & (m_wh[:, :, 1] >= 0.08 * px_per_m[:, None])

    mask_mode = np.zeros((n, 2), dtype=np.uint8)
    mask_conf = np.zeros((n, 2), dtype=np.float32)
    mask_outward_dir = np.zeros((n, 2, 2), dtype=np.float32)
    union_uv = np.full((n, 96, 2), np.nan, dtype=np.float32)
    union_valid = np.zeros(n, dtype=bool)
    mist_mask_rej = 0

    for f in range(2):
        ok_f = mask_valid[:, f] & near_ankle[:, f] & id_clear[:, f]
        mist_mask_rej += int((ok_f & (~no_mist_plume[:, f])).sum())
        ok_f = ok_f & no_mist_plume[:, f]
        sep = ok_f & (pair_overlap < 0.10) & (ankle_sep_px > 0.42 * shin_scale[:, 0])
        clear = sep & not_truncated[:, f] & (area_ratio[:, f] >= 0.30) & (area_ratio[:, f] <= 2.20)
        sliver = sep & (~clear) & (area_ratio[:, f] >= 0.12) & (area_ratio[:, f] <= 2.20)
        overlapped = ok_f & (~sep) & (area_ratio[:, f] >= 0.12)
        mask_mode[clear, f] = 1
        mask_conf[clear, f] = np.clip(1.0 - 0.35 * np.abs(np.log(np.clip(area_ratio[clear, f], 0.3, 2.2))), 0.45, 1.0)
        mask_mode[overlapped, f] = 2
        mask_conf[overlapped, f] = 0.65
        mask_mode[sliver, f] = 3
        mask_conf[sliver, f] = 0.35

    for k in range(n):
        pts_both = []
        for f in range(2):
            if mask_mode[k, f] > 0 and np.isfinite(contours_uv[k, f]).all():
                pts_f = contours_uv[k, f]
                # Trim contour points extending up into the shin above ankle!
                if ankles_ok[k, f] and knees_ok[k, f]:
                    sh_v = knees_uv[k, f] - ankles_uv[k, f]
                    sh_n = float(np.linalg.norm(sh_v))
                    if sh_n > 10.0:
                        sh_u = sh_v / sh_n
                        proj_up = ((pts_f - ankles_uv[k, f][None, :]) * sh_u[None, :]).sum(axis=1)
                        keep = proj_up <= max(0.085 * px_per_m[k], 14.0)
                        if keep.sum() >= 8:
                            pts_f = pts_f[keep]
                pts_both.append(pts_f)
        if pts_both:
            cat_p = np.vstack(pts_both)
            union_uv[k] = cat_p[np.linspace(0, len(cat_p) - 1, 96).astype(int)]
            union_valid[k] = True
        if mask_mode[k, 0] > 0 and mask_mode[k, 1] > 0 and pair_overlap[k] < 0.45:
            dv01 = mask_center[k, 0] - mask_center[k, 1]
            n01 = float(np.linalg.norm(dv01))
            if n01 > 6.0:
                u01 = dv01 / n01
                mask_outward_dir[k, 0] = u01
                mask_outward_dir[k, 1] = -u01

    print(f"Rejected {mist_mask_rej} ice-spray/mist-contaminated lower masks.")

    # Zero-holdout direct pixel observations from events JSON (both "fit" and "check" roles!)
    pts_map = {int(p_val): k_idx for k_idx, p_val in enumerate(pts)}
    fb_rows = []
    for row in events.get("free_boot_pixels", {}).get("rows", []):
        p_t = int(row["pts"])
        if p_t in pts_map:
            f_id = 0 if row["foot"] == "left" else 1
            u_c, v_c = row["boot_centre_uv"]
            rad = float(row.get("radius_px", 16.0))
            fb_rows.append([float(pts_map[p_t]), float(f_id), float(u_c), float(v_c), rad])
    free_boot_obs = np.asarray(fb_rows, dtype=np.float32) if fb_rows else np.zeros((0, 5), dtype=np.float32)

    steel_rows = []
    for row in events.get("held_out_steel", []):
        p_t = int(row["pts"])
        if p_t in pts_map:
            f_id = 0 if row["foot"] == "left" else 1
            (u0, v0), (u1, v1) = row["segment"]
            steel_rows.append([float(pts_map[p_t]), float(f_id), float(u0), float(v0), float(u1), float(v1)])
    steel_seg_obs = np.asarray(steel_rows, dtype=np.float32) if steel_rows else np.zeros((0, 6), dtype=np.float32)
    print(f"Included {len(free_boot_obs)} zero-holdout free-boot observations and {len(steel_seg_obs)} steel-blade observations.")

    if rig is not None and "key_pts" in rig and "poses" in rig:
        soft_s02_pts_raw = np.array(rig["key_pts"], dtype=np.int64)
        in_span = np.isin(soft_s02_pts_raw, pts)
        soft_s02_pts = soft_s02_pts_raw[in_span]
        soft_s02_idx = np.searchsorted(pts, soft_s02_pts)
        soft_s02_O = np.zeros((len(soft_s02_pts), 2, 3), dtype=np.float64)
        soft_s02_R = np.zeros((len(soft_s02_pts), 2, 3, 3), dtype=np.float64)
        mounts = skate_geom["shoe_mount_basis"]
        anchors = skate_geom["shoe_anchor_local_m"]
        for k, stamp in enumerate(soft_s02_pts):
            pose_k = rig["poses"][str(int(stamp))]
            for f, side_name in enumerate(("left", "right")):
                R_wb = np.asarray(pose_k[side_name]["R_WB"], dtype=np.float64)
                O_wb = np.asarray(pose_k[side_name]["O_WB_m"], dtype=np.float64)
                soft_s02_R[k, f] = R_wb @ mounts[f].T
                soft_s02_O[k, f] = O_wb + R_wb @ anchors[f]
    else:
        soft_s02_idx = np.zeros(0, dtype=np.int32)
        soft_s02_O = np.zeros((0, 2, 3), dtype=np.float64)
        soft_s02_R = np.zeros((0, 2, 3, 3), dtype=np.float64)

    write_packet(
        out_bundle_path,
        pts=pts,
        times_s=times_s,
        time_base=np.array([1, 12800], dtype=np.int32),
        frame_indices_in_programme=idx.astype(np.int32),
        shot_ids=shot_ids,
        stream_drop_mask=stream_drop_mask,
        boots_offscreen_mask=boots_offscreen_mask,
        standing_lock_mask=standing_lock_mask,
        spin_zone_mask=spin_zone_mask,
        fast_leg_mask=fast_leg_mask,
        spin_support_foot=spin_support_foot,
        spin_flex_mask=spin_flex_mask,
        sit_fold_mask=sit_fold_mask,
        layback_flex_mask=layback_flex_mask,
        overhead_collar_mask=overhead_collar_mask,
        spin_tomography_mask=spin_tomography_mask,
        grasp_mode=grasp_mode,
        grasp_foot=grasp_foot,
        grasp_span_full_mask=grasp_span_full_mask,
        broadcast_clock_pts_range=broadcast_clock_pts_range,
        knee_contact_mask=knee_contact_mask,
        palm_support_mask=palm_support_mask,
        hand_support_mask=hand_support_mask,
        px_per_m=px_per_m.astype(np.float32),
        source_sha256=np.array(record["source"]["sha256"]),
        camera_sha256=np.array(record["camera"]["sha256"]),
        betas=betas,
        rest=rest,
        parents=parents,
        stature_barefoot_m=stature_m,
        stature_parent_sha256=stature_parent,
        stature_method=stature_method,
        mass_ids=mass_ids,
        mass_offsets=mass_offsets,
        mass_fraction=mass_fraction,
        mass_inertia=mass_inertia,
        relative_mass_per_skate=rel_skate_mass,
        filmed_jump_names=np.asarray(jump_names),
        filmed_jump_brackets_s=jump_brackets_s,
        toe_pick_brackets_s=toe_pick_brackets,
        tail_local_quaternion=tail_local_quat,
        pelvis_init_world_m=pelvis_init,
        prior_root=prior_root.astype(np.float32),
        prior_local=prior_local.astype(np.float32),
        prior_crop_valid=crop_valid,
        native_joint_ids=native_joint_ids,
        body_uv=body_uv,
        body_conf=body_conf,
        joint_offsets=joint_offsets,
        face_uv=face_uv,
        face_conf=face_conf,
        sil_roi=sil_roi,
        sil_dist_px=sil_dist_px,
        sil_qual=sil_qual,
        contours_uv=contours_uv,
        union_uv=union_uv,
        union_valid=union_valid,
        mask_valid=mask_valid,
        mask_mode=mask_mode,
        mask_conf=mask_conf,
        mask_outward_dir=mask_outward_dir,
        foot_kp_uv=anat_foot_uv,
        foot_kp_conf=anat_foot_conf,
        free_boot_obs=free_boot_obs,
        steel_seg_obs=steel_seg_obs,
        soft_ref_idx=soft_s02_idx.astype(np.int32),
        soft_ref_O_m=soft_s02_O,
        soft_ref_R=soft_s02_R,
        **skate_geom,
    )
    print(f"Saved coupled input bundle: {out_bundle_path} ({out_bundle_path.stat().st_size / 1e6:.2f} MB)")
    return out_bundle_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--skate-rig", type=Path, default=None)
    ap.add_argument("--skate-from", type=Path, default=None)
    ap.add_argument("--static-ref", type=Path, required=True)
    ap.add_argument("--body-inputs-dir", type=Path, default=None)
    ap.add_argument("--body-observations", type=Path, default=None)
    ap.add_argument("--pose-priors", type=Path, default=None)
    ap.add_argument("--masks-dir", type=Path, required=True)
    ap.add_argument("--pretrained-dir", type=Path, required=True)
    ap.add_argument("--out-bundle", type=Path, required=True)
    ap.add_argument("--events-json", type=Path, default=None)
    ap.add_argument("--shots", nargs="*", default=None)
    args = ap.parse_args()
    build_bundle(
        args.registration, args.skate_rig, args.static_ref, args.body_inputs_dir,
        args.masks_dir, args.out_bundle, args.pretrained_dir,
        events_json_path=args.events_json, selected_shots=args.shots,
        body_obs_path=args.body_observations, pose_priors_path=args.pose_priors,
        skate_from_path=args.skate_from,
    )


if __name__ == "__main__":
    main()
