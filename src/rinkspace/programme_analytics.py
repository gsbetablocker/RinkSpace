"""Single-programme 3D figure skating kinematics analytics & tiered report builder.

Computes transparent, self-contained, single-programme metrics from a continuous
coupled SMPL-X + dual rigid whole-skate trajectory archive (`.npz`), optional
event annotations (`body_events*.json`), and optional calibrated camera poses.

Design principles:
  - Strictly single-programme: no cross-programme ranking or comparison logic.
  - Zero event/athlete hardcoding: all geometry, clock, and event inputs are
    read from data files or explicit arguments.
  - Explicit Tier 1..4 transparency: every metric carries a confidence tier,
    uncertainty/sensitivity bound, and structured methodology card.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

if __package__:
    from .public_results import validate_inputs
else:  # Direct execution of this file.
    from public_results import validate_inputs

SCHEMA_VERSION = "rinkspace.programme-analysis-report.v1"
GRAVITY_M_S2 = 9.80665

_ISU_JUMP_RE = re.compile(r"^\s*([1-4])\s*(Lz|Lo|A|T|S|F|Eu)(?:\b|$|[^A-Za-z])", re.IGNORECASE)
_ISU_SPIN_CODE_RE = re.compile(
    r"^\s*(FCSp|FSSp|FUSp|CCoSp|CoSp|CSSp|CCSp|CUSp|LSp|CSp|SSp|USp|ChSp)(?:[1-4BVbv]*)\s*$",
    re.IGNORECASE,
)
_CANON_JUMP_KIND = {"LZ": "Lz", "LO": "Lo", "A": "A", "T": "T", "S": "S", "F": "F", "EU": "Eu"}
_CANON_SPIN_CODE = {
    "FCSP": "FCSp",
    "FSSP": "FSSp",
    "FUSP": "FUSp",
    "CCOSP": "CCoSp",
    "COSP": "CoSp",
    "CSSP": "CSSp",
    "CCSP": "CCSp",
    "CUSP": "CUSp",
    "LSP": "LSp",
    "CSP": "CSp",
    "SSP": "SSp",
    "USP": "USp",
    "CHSP": "ChSp",
}
_SPIN_TITLES: dict[str, tuple[str, str]] = {
    "FCSp": ("跳进燕式旋转", "Flying Camel Spin"),
    "FSSp": ("跳进蹲踞旋转", "Flying Sit Spin"),
    "FUSp": ("跳进直立旋转", "Flying Upright Spin"),
    "LSp": ("躬身旋转", "Layback Spin"),
    "CCoSp": ("换足联合旋转", "Change-Foot Combination Spin"),
    "CoSp": ("联合旋转", "Combination Spin"),
    "CSSp": ("换足蹲踞旋转", "Change-Foot Sit Spin"),
    "CCSp": ("换足燕式旋转", "Change-Foot Camel Spin"),
    "CUSp": ("换足直立旋转", "Change-Foot Upright Spin"),
    "CSp": ("燕式旋转", "Camel Spin"),
    "SSp": ("蹲踞旋转", "Sit Spin"),
    "USp": ("直立旋转", "Upright Spin"),
    "ChSp": ("编排旋转", "Choreographic Spin"),
}
_JUMP_KIND_NAMES: dict[str, tuple[str, str]] = {
    "T": ("后外点冰", "Toeloop"),
    "S": ("后内结环", "Salchow"),
    "Lo": ("后外结环", "Loop"),
    "F": ("后内点冰", "Flip"),
    "Lz": ("勾手", "Lutz"),
    "A": ("阿克塞尔", "Axel"),
    "Eu": ("欧拉", "Euler"),
}
_JUMP_REV_ZH = {1: "一周", 2: "两周", 3: "三周", 4: "四周"}
_AXEL_REV_ZH = {1: "一周半", 2: "两周半", 3: "三周半", 4: "四周半"}
_JUMP_REV_EN = {1: "Single", 2: "Double", 3: "Triple", 4: "Quadruple"}
_CHOREO_FLIGHT_TOKENS = (
    "旋转", "换足", "小跳", "分腿", "劈叉", "fly", "spin", "hop", "split", "leap", "stag", "waltz",
)

TIER_DEFINITIONS = {
    "T1": dict(label_zh="条件稳健", label_en="Conditional",
               summary_zh="在给定尺度、分段和滤波口径下较稳定。没有标定绝对误差。",
               summary_en="Stable under stated assumptions. Absolute accuracy is uncalibrated."),
    "T2": dict(label_zh="模型反演", label_en="Modeled", summary_zh="依赖三维模型、标定或接触假设。",
               summary_en="Depends on the fitted model, calibration or contact assumptions."),
    "T3": dict(label_zh="实验探索", label_en="Exploratory", summary_zh="对视角、局部轨迹或分段敏感。",
               summary_en="Sensitive to viewing angle, local pose or segmentation."),
    "T4": dict(label_zh="边界探针", label_en="Probe", summary_zh="只供定位复看，不作技术判定。",
               summary_en="For review only. No technical calls."),
}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return val if np.isfinite(val) else 0.0


def _round(val: float | None, ndigits: int = 2) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), ndigits)


def _refine_flight_boundary_time(
    t: np.ndarray,
    z_min: np.ndarray,
    ta: float,
    tb: float,
    *,
    rising: bool,
    z_thr: float = 0.010,
) -> tuple[float, bool]:
    """Refine liftoff/touchdown time via sub-frame blade_min_z crossing clamped to [ta, tb]."""
    t_mid = 0.5 * (ta + tb)
    if tb - ta <= 1e-4:
        return t_mid, False
    idx = np.flatnonzero((t >= ta - 0.025) & (t <= tb + 0.025))
    if len(idx) < 2:
        return t_mid, False
    crossings: list[float] = []
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        z0, z1 = float(z_min[i0]), float(z_min[i1])
        if rising and z0 <= z_thr < z1:
            frac = (z_thr - z0) / max(z1 - z0, 1e-9)
            tc = float(t[i0] + frac * (t[i1] - t[i0]))
            if ta - 0.015 <= tc <= tb + 0.015:
                crossings.append(float(np.clip(tc, ta, tb)))
        elif (not rising) and z0 > z_thr >= z1:
            frac = (z0 - z_thr) / max(z0 - z1, 1e-9)
            tc = float(t[i0] + frac * (t[i1] - t[i0]))
            if ta - 0.015 <= tc <= tb + 0.015:
                crossings.append(float(np.clip(tc, ta, tb)))
    if not crossings:
        return t_mid, False
    # For takeoff pick the last upward crossing (final liftoff); for landing pick the first downward crossing
    return (crossings[-1] if rising else crossings[0]), True


def _interp_vec(t_q: float, t: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (N, D) vector trajectory at continuous time t_q."""
    return np.array([float(np.interp(t_q, t, arr[:, d])) for d in range(arr.shape[1])], dtype=np.float64)


def _metric(
    value: Any,
    unit: str,
    tier: str,
    *,
    uncertainty: str,
    definition: str,
    inputs_priors: str,
    uncertainty_basis: str,
    upgrade_path: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "tier": tier,
        "uncertainty": uncertainty,
        "uncertainty_type": "assumptions_or_sensitivity",
        "statistically_calibrated": False,
        "method_card": {
            "definition": definition,
            "inputs_priors": inputs_priors,
            "uncertainty_basis": uncertainty_basis,
            "upgrade_path": upgrade_path,
        },
    }
    if extra:
        obj.update(extra)
    return obj


def _parse_isu_jump(name: str) -> tuple[int, str] | None:
    m = _ISU_JUMP_RE.match(str(name).strip())
    if not m:
        return None
    return int(m.group(1)), m.group(2).upper()


def _neutral_single_jump_code(name: str) -> str:
    parsed = _parse_isu_jump(name)
    if parsed is None:
        return str(name).strip()
    revs, kind_up = parsed
    return f"{revs}{_CANON_JUMP_KIND.get(kind_up, kind_up)}"


def _neutral_jump_code(raw: str) -> str:
    parts = [p.strip() for p in str(raw).split("+") if p.strip()]
    if not parts:
        return str(raw).strip()
    cleaned: list[str] = []
    for p in parts:
        if p.upper() in ("SEQ", "COMBO"):
            continue
        cleaned.append(_neutral_single_jump_code(p))
    return "+".join(cleaned) if cleaned else str(raw).strip()


def _single_jump_titles(code: str) -> tuple[str, str]:
    parsed = _parse_isu_jump(code)
    if parsed is None:
        s = str(code).strip()
        return s, s
    revs, kind_up = parsed
    canon = _CANON_JUMP_KIND.get(kind_up, kind_up)
    zh_kind, en_kind = _JUMP_KIND_NAMES.get(canon, (canon, canon))
    if canon == "A":
        zh_rev = _AXEL_REV_ZH.get(revs, f"{revs}周半")
        zh = f"{zh_kind}{zh_rev}跳"
    else:
        zh_rev = _JUMP_REV_ZH.get(revs, f"{revs}周")
        zh = f"{zh_kind}{zh_rev}跳"
    en = f"{_JUMP_REV_EN.get(revs, str(revs))} {en_kind}"
    return zh, en


def _jump_element_titles(neutral_codes: list[str]) -> tuple[str, str]:
    if not neutral_codes:
        return "跳跃", "Jump"
    if len(neutral_codes) == 1:
        c = neutral_codes[0]
        zh, en = _single_jump_titles(c)
        return f"{zh} · {c}", f"{en} · {c}"
    joined_code = "+".join(neutral_codes)
    zh_parts = []
    en_parts = []
    for c in neutral_codes:
        zh_s, en_s = _single_jump_titles(c)
        zh_parts.append(zh_s[:-1] if zh_s.endswith("跳") else zh_s)
        en_parts.append(en_s)
    return f"{'接'.join(zh_parts)}连跳 · {joined_code}", f"{' – '.join(en_parts)} Combination · {joined_code}"


def _normalize_spin_code(raw_code: str | None, raw_name: str = "") -> str | None:
    for candidate in (raw_code, raw_name):
        if not candidate:
            continue
        m = _ISU_SPIN_CODE_RE.match(str(candidate).strip())
        if m:
            return _CANON_SPIN_CODE.get(m.group(1).upper(), m.group(1))
    low = f"{raw_code or ''} {raw_name or ''}".lower()
    if any(k in low for k in ("飞燕", "跳进燕式", "flying camel")):
        return "FCSp"
    if any(k in low for k in ("躬身", "layback")):
        return "LSp"
    if any(k in low for k in ("换足联合", "末段组合", "组合旋转", "final combination", "change-foot combination")):
        return "CCoSp"
    return None


def _spin_titles(spin_code: str | None, fallback_name: str) -> tuple[str, str]:
    if spin_code and spin_code in _SPIN_TITLES:
        zh, en = _SPIN_TITLES[spin_code]
        return f"{zh} · {spin_code}", f"{en} · {spin_code}"
    clean = str(fallback_name or "Spin").strip()
    return clean, clean


def _nominal_jump_revolutions(name: str) -> float | None:
    parsed = _parse_isu_jump(name)
    if parsed is None:
        return None
    revs, kind = parsed
    return float(revs) + (0.5 if kind == "A" else 0.0)


def _classify_flight(name: str) -> str:
    if _parse_isu_jump(name) is not None:
        return "scored_jump"
    low = str(name).lower()
    if any(tok in low for tok in ("旋转", "spin", "fly", "换足")):
        return "spin_entry_or_hop"
    return "choreo_leap_or_hop"


def _evaluate_fk_mass(packet: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute world 22-joint positions/rotations, 24-segment CoM, and vertical I_zz."""
    P = np.asarray(packet["pelvis_world_m"], dtype=np.float64)
    lq = np.asarray(packet["local_quaternion"], dtype=np.float64)[:, :22]
    lq = lq / np.maximum(np.linalg.norm(lq, axis=-1, keepdims=True), 1e-12)
    rest = np.asarray(packet["rest"], dtype=np.float64)[:22]
    parents = np.asarray(packet["parents"], dtype=np.int32)[:22]
    mass_ids = np.asarray(packet["mass_ids"], dtype=np.int32)
    mass_offsets = np.asarray(packet["mass_offsets"], dtype=np.float64)
    mass_frac = np.asarray(packet["mass_fraction"], dtype=np.float64)
    mass_inertia = (
        np.asarray(packet["mass_inertia"], dtype=np.float64)
        if "mass_inertia" in packet
        else None
    )

    n = len(P)
    R_loc = Rotation.from_quat(lq.reshape(-1, 4)).as_matrix().reshape(n, 22, 3, 3)
    pos = np.empty((n, 22, 3), dtype=np.float64)
    rot = np.empty_like(R_loc)
    pos[:, 0] = P
    rot[:, 0] = R_loc[:, 0]
    for j in range(1, 22):
        p = int(parents[j])
        pos[:, j] = pos[:, p] + np.einsum("nij,j->ni", rot[:, p], rest[j] - rest[p])
        rot[:, j] = rot[:, p] @ R_loc[:, j]

    # Segment CoMs: first 22 body segments + optional 2 skate segments
    if len(mass_ids) == 24 and "skate_world_origin_m" in packet and "skate_world_rotation" in packet:
        body_seg = pos[:, mass_ids[:22]] + np.einsum("nsij,sj->nsi", rot[:, mass_ids[:22]], mass_offsets[:22])
        O_sk = np.asarray(packet["skate_world_origin_m"], dtype=np.float64)
        R_sk = np.asarray(packet["skate_world_rotation"], dtype=np.float64)
        skate_seg = O_sk + np.einsum("nfij,fj->nfi", R_sk, mass_offsets[22:24])
        seg_pos = np.concatenate([body_seg, skate_seg], axis=1)
        seg_rot = np.concatenate([rot[:, mass_ids[:22]], R_sk], axis=1)
    else:
        seg_pos = pos[:, mass_ids] + np.einsum("nsij,sj->nsi", rot[:, mass_ids], mass_offsets)
        seg_rot = rot[:, mass_ids]

    com = np.einsum("nsi,s->ni", seg_pos, mass_frac)

    # Specific vertical moment of inertia I_zz about CoM (orbital + intrinsic), units m^2
    r_rel = seg_pos - com[:, None, :]
    I_zz = np.sum(mass_frac[None, :] * (r_rel[:, :, 0] ** 2 + r_rel[:, :, 1] ** 2), axis=1)
    if mass_inertia is not None and mass_inertia.shape[0] == len(mass_frac):
        # Intrinsic world zz component: sum_s m_s * (R_s @ I_s @ R_s^T)_{2,2}
        r_z = seg_rot[:, :, 2, :]  # (N, S, 3)
        intr_zz = np.einsum("nsi,sij,nsj->ns", r_z, mass_inertia, r_z)
        I_zz = I_zz + np.sum(mass_frac[None, :] * intr_zz, axis=1)

    return dict(joints=pos, rotations=rot, seg_pos=seg_pos, com=com, I_zz=I_zz)


def _stadium_signed_distance(
    x: np.ndarray,
    y: np.ndarray,
    half_len: float,
    half_wid: float,
    corner_r: float,
) -> np.ndarray:
    """Signed distance to rounded-rectangle rink boundary (negative inside ice)."""
    r = min(corner_r, half_len, half_wid)
    qx = np.abs(x) - (half_len - r)
    qy = np.abs(y) - (half_wid - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _compute_ice_coverage(
    com_xy: np.ndarray,
    speed_m_s: np.ndarray,
    active_mask: np.ndarray,
    dt_node: np.ndarray,
    rink_len: float = 60.0,
    rink_wid: float = 30.0,
    corner_r: float = 8.5,
    grid_step_m: float = 0.25,
) -> dict[str, Any]:
    """Compute parameter-transparent geometric sweep, grid-cell, high-speed, and quadrant coverage."""
    hl, hw = 0.5 * rink_len, 0.5 * rink_wid
    xs = np.arange(-hl + 0.5 * grid_step_m, hl, grid_step_m)
    ys = np.arange(-hw + 0.5 * grid_step_m, hw, grid_step_m)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    sdf = _stadium_signed_distance(gx, gy, hl, hw, corner_r)
    in_ice = sdf <= 0.0
    cell_area = grid_step_m ** 2
    ice_area = float(in_ice.sum() * cell_area)

    # Subsample trajectory along arc length (~0.15 m spacing) for fast exact Euclidean distance to route
    pts_all = com_xy
    step_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_all, axis=0), axis=-1))]
    keep = np.zeros(len(pts_all), dtype=bool)
    last_s = -1.0
    for i, s in enumerate(step_d):
        if s - last_s >= 0.15 or i == len(pts_all) - 1:
            keep[i] = True
            last_s = s
    route = pts_all[keep]
    # S4: Unify high-speed ice sweep threshold with high_speed_ratio (>= 18 km/h = 5.0 m/s)
    route_fast = pts_all[keep & active_mask & (speed_m_s >= 18.0 / 3.6)]

    # Compute exact distance from ice pixels to route using chunked broadcasting
    ice_pts = np.column_stack([gx[in_ice], gy[in_ice]])
    min_d2 = np.full(len(ice_pts), np.inf, dtype=np.float64)
    chunk = 400
    for k in range(0, len(route), chunk):
        sub = route[k : k + chunk]
        d2 = ((ice_pts[:, None, 0] - sub[None, :, 0]) ** 2 + (ice_pts[:, None, 1] - sub[None, :, 1]) ** 2).min(axis=1)
        min_d2 = np.minimum(min_d2, d2)
    cov_r15 = float((min_d2 <= 1.5 ** 2).mean() * 100.0)
    cov_r20 = float((min_d2 <= 2.0 ** 2).mean() * 100.0)

    if len(route_fast) > 0:
        min_d2_f = np.full(len(ice_pts), np.inf, dtype=np.float64)
        for k in range(0, len(route_fast), chunk):
            sub = route_fast[k : k + chunk]
            d2 = ((ice_pts[:, None, 0] - sub[None, :, 0]) ** 2 + (ice_pts[:, None, 1] - sub[None, :, 1]) ** 2).min(axis=1)
            min_d2_f = np.minimum(min_d2_f, d2)
        cov_fast_r15 = float((min_d2_f <= 1.5 ** 2).mean() * 100.0)
    else:
        cov_fast_r15 = 0.0

    # 2m x 2m coarse grid reach rate
    cx = np.arange(-hl + 1.0, hl, 2.0)
    cy = np.arange(-hw + 1.0, hw, 2.0)
    cgx, cgy = np.meshgrid(cx, cy, indexing="xy")
    c_in = _stadium_signed_distance(cgx, cgy, hl, hw, corner_r) <= 0.0
    ix = np.clip(np.floor((com_xy[:, 0] + hl) / 2.0).astype(int), 0, len(cx) - 1)
    iy = np.clip(np.floor((com_xy[:, 1] + hw) / 2.0).astype(int), 0, len(cy) - 1)
    visited = np.zeros_like(c_in, dtype=bool)
    visited[iy, ix] = True
    grid_2m_pct = float((visited & c_in).sum() / max(int(c_in.sum()), 1) * 100.0)

    # Near-board utilization (within 3.0 m of rink boards during active skating)
    pt_sdf = _stadium_signed_distance(com_xy[:, 0], com_xy[:, 1], hl, hw, corner_r)
    dist_to_board = np.maximum(-pt_sdf, 0.0)
    act_ds = np.linalg.norm(np.diff(com_xy, axis=0), axis=-1)
    act_edge = active_mask[:-1] & active_mask[1:]
    near_edge = act_edge & (0.5 * (dist_to_board[:-1] + dist_to_board[1:]) <= 3.0)
    near_board_pct = float(act_ds[near_edge].sum() / max(act_ds[act_edge].sum(), 1e-6) * 100.0)

    # Quadrant time share, distance share & normalized Shannon balance entropy (active skating)
    act_xy = com_xy[active_mask]
    act_dt = dt_node[active_mask]
    tot_dt = float(act_dt.sum())
    quads = {
        "q1_pos_x_pos_y": float(act_dt[(act_xy[:, 0] >= 0) & (act_xy[:, 1] >= 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q2_neg_x_pos_y": float(act_dt[(act_xy[:, 0] < 0) & (act_xy[:, 1] >= 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q3_neg_x_neg_y": float(act_dt[(act_xy[:, 0] < 0) & (act_xy[:, 1] < 0)].sum() / max(tot_dt, 1e-6) * 100.0),
        "q4_pos_x_neg_y": float(act_dt[(act_xy[:, 0] >= 0) & (act_xy[:, 1] < 0)].sum() / max(tot_dt, 1e-6) * 100.0),
    }
    mid_xy_c = 0.5 * (com_xy[:-1] + com_xy[1:])
    tot_act_ds = float(act_ds[act_edge].sum())
    quads_dist = {
        "q1_pos_x_pos_y": float(act_ds[act_edge & (mid_xy_c[:, 0] >= 0) & (mid_xy_c[:, 1] >= 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q2_neg_x_pos_y": float(act_ds[act_edge & (mid_xy_c[:, 0] < 0) & (mid_xy_c[:, 1] >= 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q3_neg_x_neg_y": float(act_ds[act_edge & (mid_xy_c[:, 0] < 0) & (mid_xy_c[:, 1] < 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
        "q4_pos_x_neg_y": float(act_ds[act_edge & (mid_xy_c[:, 0] >= 0) & (mid_xy_c[:, 1] < 0)].sum() / max(tot_act_ds, 1e-6) * 100.0),
    }
    q_vals_t = list(quads.values())
    q_spread_pp = max(q_vals_t) - min(q_vals_t) if q_vals_t else 0.0
    probs = np.array([v / 100.0 for v in quads.values()], dtype=np.float64)
    probs = probs[probs > 1e-9]
    entropy = float(-np.sum(probs * np.log(probs)) / np.log(4.0)) if len(probs) else 0.0

    # Coarse 12x6 heatmap grid (5m cells) for compact 2D overlay rendering
    hx = np.clip(np.floor((com_xy[:, 0] + hl) / 5.0).astype(int), 0, 11)
    hy = np.clip(np.floor((com_xy[:, 1] + hw) / 5.0).astype(int), 0, 5)
    dwell = np.zeros((6, 12), dtype=np.float64)
    np.add.at(dwell, (hy[active_mask], hx[active_mask]), dt_node[active_mask])

    return {
        "ice_area_m2": round(ice_area, 1),
        "sweep_r15_pct": round(cov_r15, 1),
        "sweep_r20_pct": round(cov_r20, 1),
        "grid_2m_pct": round(grid_2m_pct, 1),
        "high_speed_sweep_r15_pct": round(cov_fast_r15, 1),
        "high_speed_sweep_threshold_kmh": 18.0,
        "near_board_3m_pct": round(near_board_pct, 1),
        "quadrants_pct": {k: round(v, 1) for k, v in quads.items()},
        "quadrants_distance_pct": {k: round(v, 1) for k, v in quads_dist.items()},
        "quadrant_max_minus_min_pp": round(q_spread_pp, 1),
        "quadrant_balance_entropy": round(entropy, 3),
        "dwell_grid_6x12_s": [[round(float(v), 2) for v in row] for row in dwell],
    }


def _detect_stationary_intervals(
    t: np.ndarray,
    com_xy: np.ndarray,
    speed_m_s: np.ndarray,
    spin_mask: np.ndarray,
    *,
    v_thr: float = 0.60,
    min_dur_s: float = 0.50,
    merge_gap_s: float = 0.50,
    merge_max_disp_m: float = 0.35,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Detect stationary / in-place dance intervals outside spins and merge brief gaps."""
    low = (~spin_mask) & (speed_m_s < v_thr)
    diff = np.diff(low.astype(int), prepend=0, append=0)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1

    raw: list[list[int]] = []
    for s, e in zip(starts, ends):
        if float(t[e] - t[s]) >= min_dur_s:
            raw.append([int(s), int(e)])

    # Morphological closing of adjacent stationary fragments if the gap is short and in-place
    merged: list[list[int]] = []
    for seg in raw:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        gap_s = float(t[seg[0]] - t[prev[1]])
        gap_disp = float(np.linalg.norm(com_xy[seg[0]] - com_xy[prev[1]]))
        if gap_s <= merge_gap_s and gap_disp <= merge_max_disp_m and not spin_mask[prev[1] : seg[0] + 1].any():
            prev[1] = seg[1]
        else:
            merged.append(seg)

    mask = np.zeros(len(t), dtype=bool)
    intervals: list[dict[str, Any]] = []
    t0 = float(t[0])
    for s, e in merged:
        mask[s : e + 1] = True
        # S6: Label holds starting immediately after a spin (<= 0.20 s) as post_spin_exit_hold rather than mid_in_place_dance
        pre_spin_w = (t >= t[s] - 0.22) & (t < t[s])
        if s <= 15:
            role = "opening_hold_or_dance"
        elif e >= len(t) - 16:
            role = "closing_hold"
        elif spin_mask[pre_spin_w].any():
            role = "post_spin_exit_hold"
        else:
            role = "mid_in_place_dance"
        net_d = float(np.linalg.norm(com_xy[e] - com_xy[s]))
        intervals.append({
            "role": role,
            "frame_range": [int(s), int(e)],
            "t_prog_range": [round(float(t[s] - t0), 2), round(float(t[e] - t0), 2)],
            "source_range_s": [round(float(t[s]), 2), round(float(t[e]), 2)],
            "duration_s": round(float(t[e] - t[s]), 2),
            "net_displacement_m": round(net_d, 2),
            "mean_speed_kmh": round(float(speed_m_s[s : e + 1].mean() * 3.6), 2),
        })
    return mask, intervals


def _auto_segment_spin_holds(
    t: np.ndarray,
    m_spin: np.ndarray,
    joints: np.ndarray,
    be: np.ndarray,
    hip_yaw: np.ndarray,
    stature_m: float = 1.60,
) -> list[dict[str, Any]]:
    """Fallback hold segmentation when body_events lacks explicit spin_holds."""
    idx = np.flatnonzero(m_spin)
    if len(idx) < 25:
        return []
    z_l = be[idx, 0, :, 2].min(axis=-1)
    z_r = be[idx, 1, :, 2].min(axis=-1)
    # Smoothed support side: 0=left, 1=right
    diff_z = gaussian_filter1d(z_l - z_r, sigma=4.0)
    sup = (diff_z > 0.0).astype(int)

    # Physics-first posture class: check SIT first (deep skating-knee bend or low height-normalized pelvis,
    # so folded/pancake sit spins with horizontal trunks are never merged into camel), then CAMEL, then UPRIGHT/LAYBACK.
    def _kflex(hip_j: int, knee_j: int, ank_j: int) -> np.ndarray:
        v1 = joints[idx, hip_j] - joints[idx, knee_j]
        v2 = joints[idx, ank_j] - joints[idx, knee_j]
        cos_a = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-6)
        return 180.0 - np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    kf_sup = gaussian_filter1d(np.where(sup == 0, _kflex(1, 4, 7), _kflex(2, 5, 8)), sigma=4.0)
    z_sup = np.where(sup == 0, z_l, z_r)
    pelvis_z_rel = gaussian_filter1d(joints[idx, 0, 2] - z_sup, sigma=5.0) / max(float(stature_m), 1.0)
    trunk = joints[idx, 9] - joints[idx, 0]
    trunk_u = trunk / np.maximum(np.linalg.norm(trunk, axis=-1, keepdims=True), 1e-6)
    trunk_z = gaussian_filter1d(trunk_u[:, 2], sigma=5.0)
    free_ank_z = gaussian_filter1d(np.where(sup == 0, joints[idx, 8, 2], joints[idx, 7, 2]), sigma=4.0)
    is_sit = (kf_sup >= 60.0) | (pelvis_z_rel < 0.44)
    # Exclude overhead Biellmann/I-spin arches (free ankle > 90% stature above ice) from camel
    is_overhead_leg = (free_ank_z - z_sup) >= 0.90 * max(float(stature_m), 1.0)
    is_camel = (~is_sit) & (~is_overhead_leg) & (trunk_z < 0.55)
    form_code = np.where(is_sit, 1, np.where(is_camel, 0, 2))
    state = sup * 3 + form_code

    # Run-length merge short segments (< 0.8s)
    runs: list[list[int]] = []
    cur_s = 0
    for k in range(1, len(state) + 1):
        if k == len(state) or state[k] != state[cur_s]:
            runs.append([cur_s, k - 1, int(state[cur_s])])
            cur_s = k
    # Absorb short transitions
    cleaned: list[list[int]] = []
    for r in runs:
        dur = float(t[idx[r[1]]] - t[idx[r[0]]])
        if dur < 0.75:
            continue
        if cleaned and cleaned[-1][2] == r[2] and float(t[idx[r[0]]] - t[idx[cleaned[-1][1]]]) < 0.6:
            cleaned[-1][1] = r[1]
        else:
            cleaned.append(r)

    form_names = {0: "camel_like", 1: "sit_like", 2: "upright_or_layback"}
    out = []
    for r_i, (a, b, st) in enumerate(cleaned):
        f_id = st // 3
        f_cls = st % 3
        out.append({
            "name": f"auto_{form_names[f_cls]}_{'L' if f_id == 0 else 'R'}_{r_i + 1}",
            "form": form_names[f_cls],
            "support": "left" if f_id == 0 else "right",
            "range": [float(t[idx[a]]), float(t[idx[b]])],
            "source": "auto_segmented",
        })
    return out


def _resolve_spin_hold_posture(
    *,
    form_str: str,
    variation_str: str,
    hold_name: str,
    grasp_str: str,
    spin_code: str | None,
    sit_ang_deg: float,
    sup_knee_flex_deg: float,
    camel_knee_dz_cm: float,
    free_ank_hip_cm: float,
    free_ank_head_cm: float,
    trunk_tilt_deg: float,
    trunk_std_deg: float,
    upper_arch_deg: float | None = None,
    upper_arch_std_deg: float | None = None,
    sit_com_z_cm: float | None = None,
    sit_drop_pct: float | None = None,
) -> dict[str, str]:
    """Map spin hold form/variation + 3D skeleton geometry to bilingual labels & posture-specific metrics."""
    key = (variation_str or form_str or "").strip().lower()
    hlow = hold_name.lower()
    if key in ("", "catch", "unknown"):
        if "donut" in hlow:
            key = "donut_catch"
        elif "biellmann" in hlow:
            key = "biellmann"
        elif "catch_i" in hlow or "i_spin" in hlow:
            key = "i_spin"
        elif "fcsp" in hlow or trunk_tilt_deg >= 58.0:
            key = "camel_catch"
        elif free_ank_head_cm >= -12.0:
            key = "biellmann" if (spin_code == "LSp" or grasp_str == "both") else "i_spin"
        else:
            key = "side_catch"

    if key in ("extended_camel", "camel", "camel_like", "extension"):
        family = "camel"
        l_zh, l_en = "燕式展体", "Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮足相对髋 {free_ank_hip_cm:+.0f} cm"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free foot vs hip {free_ank_hip_cm:+.0f} cm"
    elif key == "bent_camel":
        family = "camel"
        l_zh, l_en = "屈膝燕式", "Bent-Knee Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 浮膝相对髋 {camel_knee_dz_cm:+.0f} cm"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Free knee vs hip {camel_knee_dz_cm:+.0f} cm"
    elif key == "camel_catch":
        family = "camel_catch"
        l_zh, l_en = "提刀燕式", "Catch-Foot Camel"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 抓足高髋 {free_ank_hip_cm:+.0f} cm"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Catch vs hip {free_ank_hip_cm:+.0f} cm"
    elif key == "donut_catch":
        family = "camel_catch"
        l_zh, l_en = "面包圈抓刀", "Donut Catch-Foot"
        d_zh = f"躯干倾角 {trunk_tilt_deg:.1f}° · 抓足相对髋 {free_ank_hip_cm:+.0f} cm"
        d_en = f"Trunk tilt {trunk_tilt_deg:.1f}° · Catch vs hip {free_ank_hip_cm:+.0f} cm"
    elif key in ("sit", "sit_like"):
        family = "sit"
        l_zh, l_en = "低位蹲踞", "Sit"
        if sit_com_z_cm is not None and sit_drop_pct is not None:
            if trunk_tilt_deg >= 55.0 and (sit_ang_deg < -28.0 or sup_knee_flex_deg < 92.0):
                d_zh = f"折叠低蹲 · 质心高 {sit_com_z_cm:.0f} cm（较直立降 {sit_drop_pct:.0f}%）"
                d_en = f"Folded sit · CoM {sit_com_z_cm:.0f} cm (−{sit_drop_pct:.0f}% vs upright)"
            else:
                d_zh = f"质心高 {sit_com_z_cm:.0f} cm（降 {sit_drop_pct:.0f}%）· 屈膝 {sup_knee_flex_deg:.0f}°"
                d_en = f"CoM {sit_com_z_cm:.0f} cm (−{sit_drop_pct:.0f}%) · Knee bend {sup_knee_flex_deg:.0f}°"
        else:
            d_zh = f"支撑大腿倾角 {sit_ang_deg:+.1f}° · 屈膝 {sup_knee_flex_deg:.0f}°"
            d_en = f"Skating thigh {sit_ang_deg:+.1f}° · Knee bend {sup_knee_flex_deg:.0f}°"
    elif key == "layback":
        family = "layback"
        l_zh, l_en = "躬身姿态", "Layback"
        arch_d = upper_arch_deg if upper_arch_deg is not None else trunk_tilt_deg
        arch_s = upper_arch_std_deg if upper_arch_std_deg is not None else trunk_std_deg
        d_zh = f"上体拱仰 {arch_d:.1f}° · 段内标准差 {arch_s:.1f}°"
        d_en = f"Upper-back arch {arch_d:.1f}° · ±{arch_s:.1f}°"
    elif key == "side_catch":
        family = "catch_layback"
        l_zh, l_en = "单手抓刀躬身", "Catch-Foot Layback"
        arch_d = upper_arch_deg if upper_arch_deg is not None else trunk_tilt_deg
        d_zh = f"抓刀高髋 {free_ank_hip_cm:+.0f} cm · 上体拱仰 {arch_d:.1f}°"
        d_en = f"Catch {free_ank_hip_cm:+.0f} cm vs hip · Arch {arch_d:.1f}°"
    elif key == "biellmann":
        family = "biellmann"
        l_zh, l_en = "贝尔曼姿态", "Biellmann"
        d_zh = f"双手过顶（高髋 {free_ank_hip_cm:+.0f} cm · 相对头顶 {free_ank_head_cm:+.0f} cm）"
        d_en = f"Overhead ({free_ank_hip_cm:+.0f} cm vs hip · {free_ank_head_cm:+.0f} cm vs head)"
    elif key in ("i_spin", "upright_catch"):
        family = "i_spin"
        l_zh, l_en = "直立过顶抓刀", "Upright I-Spin"
        d_zh = f"前举抓刀（高髋 {free_ank_hip_cm:+.0f} cm · 相对头顶 {free_ank_head_cm:+.0f} cm）"
        d_en = f"Upright split ({free_ank_hip_cm:+.0f} cm vs hip · {free_ank_head_cm:+.0f} cm vs head)"
    else:
        family = "upright"
        l_zh, l_en = "直立姿态", "Upright"
        d_zh = f"直立轴倾 {trunk_tilt_deg:.1f}° · 段内标准差 {trunk_std_deg:.1f}°"
        d_en = f"Axis tilt {trunk_tilt_deg:.1f}° · ±{trunk_std_deg:.1f}°"

    return {
        "variation": key,
        "posture_family": family,
        "label_zh": l_zh,
        "label_en": l_en,
        "posture_display_zh": d_zh,
        "posture_display_en": d_en,
    }


def _analyze_spin_hold(
    hold: dict[str, Any],
    t: np.ndarray,
    t0: float,
    joints: np.ndarray,
    be: np.ndarray,
    hip_yaw: np.ndarray,
    omega_hip_rps: np.ndarray,
    camera_centers_m: np.ndarray | None,
    t_phys: np.ndarray | None = None,
    spin_code: str | None = None,
    com: np.ndarray | None = None,
    standing_com_z_m: float | None = None,
) -> dict[str, Any] | None:
    m = (t >= float(hold["range"][0])) & (t <= float(hold["range"][1]))
    if int(m.sum()) < 15:
        return None
    m_idx = np.flatnonzero(m)
    ts = t[m]
    ts_phys = t_phys[m] if t_phys is not None else ts
    dur = float(ts[-1] - ts[0])
    dur_phys = float(ts_phys[-1] - ts_phys[0])
    sup_name = str(hold.get("support", "left")).lower()
    sup = 0 if sup_name.startswith("l") else 1
    free = 1 - sup
    revs = abs(float(hip_yaw[m][-1] - hip_yaw[m][0])) / (2.0 * np.pi)
    rps_arr = np.abs(omega_hip_rps[m])
    mean_rps = revs / max(dur_phys, 1e-6)
    peak_rps = max(mean_rps, float(np.percentile(rps_arr, 97)))

    # Spin contact sweet spot on figure-skating rocker: 65% B_front + 35% B_mid
    b_rocker = 0.65 * be[m, sup, 2, :2] + 0.35 * be[m, sup, 1, :2]
    n_h = len(b_rocker)
    dt_h = np.maximum(np.diff(ts), 1e-4)
    fps_h = 1.0 / float(np.median(dt_h)) if len(dt_h) else 50.0
    # Velocity-gated steady-state core trimming: at least 0.20s at each edge, and up to 25% per edge
    # while smoothed rocker XY travel speed exceeds 0.45 m/s (entry deceleration, transition glide, exit glide).
    min_trim = min(max(int(round(0.20 * fps_h)), 1), n_h // 5)
    max_trim = max(min_trim, n_h // 4)
    min_keep = max(10, n_h // 2)
    if n_h > 2 * min_trim + 8:
        sig_f = max(1.0, 0.08 * fps_h)
        rk_sm = np.column_stack([
            gaussian_filter1d(b_rocker[:, 0], sigma=sig_f, mode="nearest"),
            gaussian_filter1d(b_rocker[:, 1], sigma=sig_f, mode="nearest"),
        ])
        v_rk = np.linalg.norm(np.gradient(rk_sm, ts_phys, axis=0), axis=-1)
        i0 = min_trim
        i1 = n_h - min_trim
        while i0 < max_trim and (i1 - i0) > min_keep and v_rk[i0] > 0.45:
            i0 += 1
        while i1 > (n_h - max_trim) and (i1 - i0) > min_keep and v_rk[i1 - 1] > 0.45:
            i1 -= 1
    else:
        i0, i1 = 0, n_h
    b_core = b_rocker[i0:i1]
    t_core = ts[i0:i1]
    ctr = np.median(b_core, axis=0)
    dists = np.linalg.norm(b_core - ctr, axis=-1)
    rad_p50_cm = float(np.median(dists) * 100.0)
    rad_p90_cm = float(np.percentile(dists, 90) * 100.0)

    # Separate cyclic loop radius (detrended linear travel) vs net travel per revolution
    t_c = t_core - t_core.mean()
    A = np.column_stack([np.ones_like(t_c), t_c])
    coef, *_ = np.linalg.lstsq(A, b_core, rcond=None)
    detrended = b_core - (A @ coef)
    loop_rad_p50_cm = float(np.median(np.linalg.norm(detrended, axis=-1)) * 100.0)
    net_drift_cm = float(np.linalg.norm(b_core[-1] - b_core[0]) * 100.0)
    core_revs = max(revs * (len(b_core) / max(n_h, 1)), 0.5)
    travel_cm_per_rev = net_drift_cm / core_revs

    cov = np.cov((b_core - b_core.mean(axis=0)).T)
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    pca_std = [round(float(np.sqrt(max(evals[0], 0.0)) * 100.0), 1), round(float(np.sqrt(max(evals[1], 0.0)) * 100.0), 1)]

    # Camera LOS vs transverse decomposition if calibrated camera centres exist
    los_info: dict[str, Any] | None = None
    centering_tier = "T2"
    if camera_centers_m is not None:
        cam_sub = camera_centers_m[m]
        cam_core = cam_sub[i0:i1]
        los_vec = b_core - cam_core[:, :2]
        los_n = np.linalg.norm(los_vec, axis=-1, keepdims=True)
        valid_los = los_n[:, 0] > 1.0
        if valid_los.sum() >= 5:
            u_los = np.median(los_vec[valid_los] / los_n[valid_los], axis=0)
            u_los /= max(float(np.linalg.norm(u_los)), 1e-6)
            u_perp = np.array([-u_los[1], u_los[0]])
            rel = b_core - b_core.mean(axis=0)
            los_std = float(np.std(rel @ u_los) * 100.0)
            trans_std = float(np.std(rel @ u_perp) * 100.0)
            aniso = los_std / max(trans_std, 0.5)
            los_info = {
                "transverse_std_cm": round(trans_std, 1),
                "los_std_cm": round(los_std, 1),
                "los_to_transverse_ratio": round(aniso, 2),
            }
            if (
                (aniso >= 1.8 and los_std >= 12.0)
                or los_std >= 18.0
                or rad_p50_cm >= 25.0
                or net_drift_cm >= 55.0
            ):
                centering_tier = "T3"
    elif (
        (pca_std[1] > 0.1 and (pca_std[0] / pca_std[1]) >= 2.3 and pca_std[0] >= 14.0)
        or pca_std[0] >= 18.0
        or rad_p50_cm >= 25.0
        or net_drift_cm >= 55.0
    ):
        centering_tier = "T3"

    # Posture biomechanics from 3D skeleton
    sup_hip, sup_knee, sup_ank = (1, 4, 7) if sup == 0 else (2, 5, 8)
    free_hip, free_knee, free_ank = (2, 5, 8) if sup == 0 else (1, 4, 7)
    thigh_sup = joints[m, sup_knee] - joints[m, sup_hip]
    thigh_horiz = np.hypot(thigh_sup[:, 0], thigh_sup[:, 1])
    # Positive means knee is above hip (deep sit below parallel); negative means thigh slopes down
    sit_thigh_angle = np.degrees(np.arctan2(thigh_sup[:, 2], np.maximum(thigh_horiz, 1e-6)))
    v_sh1 = joints[m, sup_hip] - joints[m, sup_knee]
    v_sh2 = joints[m, sup_ank] - joints[m, sup_knee]
    cos_sk = (v_sh1 * v_sh2).sum(-1) / np.maximum(np.linalg.norm(v_sh1, axis=-1) * np.linalg.norm(v_sh2, axis=-1), 1e-6)
    sup_knee_flex = 180.0 - np.degrees(np.arccos(np.clip(cos_sk, -1.0, 1.0)))
    camel_free_dz_cm = (joints[m, free_knee, 2] - joints[m, free_hip, 2]) * 100.0
    free_ank_minus_hip_cm = (joints[m, free_ank, 2] - joints[m, free_hip, 2]) * 100.0
    free_ank_minus_head_cm = (joints[m, free_ank, 2] - joints[m, 15, 2]) * 100.0
    trunk_v = joints[m, 9] - joints[m, 0]
    trunk_tilt_from_vert = np.degrees(
        np.arccos(np.clip(trunk_v[:, 2] / np.maximum(np.linalg.norm(trunk_v, axis=-1), 1e-6), -1.0, 1.0))
    )
    posture_std = float(np.std(trunk_tilt_from_vert))

    # Upper-thoracic/neck arch vector (spine2 -> neck) avoids forward-hip counterbalance cancellation in Layback spins
    upper_arch_v = joints[m, 12] - joints[m, 6]
    if float(np.mean(np.linalg.norm(upper_arch_v, axis=-1))) < 0.12:
        upper_arch_v = trunk_v
    upper_arch_from_vert = np.degrees(
        np.arccos(np.clip(upper_arch_v[:, 2] / np.maximum(np.linalg.norm(upper_arch_v, axis=-1), 1e-6), -1.0, 1.0))
    )
    upper_arch_p50 = round(float(np.median(upper_arch_from_vert)), 1)
    upper_arch_std_r = round(float(np.std(upper_arch_from_vert)), 1)

    z_sup_blade = be[m, sup, :, 2].min(axis=-1)
    com_z_rel = (com[m, 2] if com is not None else joints[m, 0, 2]) - z_sup_blade
    sit_com_z_cm = round(float(np.median(com_z_rel) * 100.0), 1)
    ref_stand_m = standing_com_z_m if (standing_com_z_m is not None and standing_com_z_m > 0.40) else 0.94
    sit_drop_pct = round(max(0.0, (1.0 - (sit_com_z_cm / 100.0) / ref_stand_m) * 100.0), 1)

    sit_ang_p50 = round(float(np.median(sit_thigh_angle)), 1)
    sup_kf_p50 = round(float(np.median(sup_knee_flex)), 1)
    camel_dz_p50 = round(float(np.median(camel_free_dz_cm)), 1)
    ank_hip_p50 = round(float(np.median(free_ank_minus_hip_cm)), 1)
    ank_head_p50 = round(float(np.median(free_ank_minus_head_cm)), 1)
    trunk_tilt_p50 = round(float(np.median(trunk_tilt_from_vert)), 1)
    trunk_std_r = round(posture_std, 1)

    raw_src = hold.get("source")
    is_auto = raw_src == "auto_segmented"
    hold_source = "auto_segmented" if is_auto else "registered"
    hold_ev = hold.get("evidence") or (
        str(raw_src) if (raw_src and str(raw_src) not in ("registered", "auto_segmented")) else None
    )
    form_str = str(hold.get("form", "unknown"))
    variation_str = str(hold.get("variation") or "").strip()
    grasp_str = str(hold.get("grasp", "")).strip()
    fallback_name = f"{form_str}_{grasp_str}" if (grasp_str and form_str == "catch") else form_str
    resolved_name = str(hold.get("name") or fallback_name)
    posture_meta = _resolve_spin_hold_posture(
        form_str=form_str,
        variation_str=variation_str,
        hold_name=resolved_name,
        grasp_str=grasp_str,
        spin_code=spin_code,
        sit_ang_deg=sit_ang_p50,
        sup_knee_flex_deg=sup_kf_p50,
        camel_knee_dz_cm=camel_dz_p50,
        free_ank_hip_cm=ank_hip_p50,
        free_ank_head_cm=ank_head_p50,
        trunk_tilt_deg=trunk_tilt_p50,
        trunk_std_deg=trunk_std_r,
        upper_arch_deg=upper_arch_p50,
        upper_arch_std_deg=upper_arch_std_r,
        sit_com_z_cm=sit_com_z_cm,
        sit_drop_pct=sit_drop_pct,
    )
    out_hold: dict[str, Any] = {
        "name": resolved_name,
        "form": form_str,
        "variation": posture_meta["variation"],
        "posture_family": posture_meta["posture_family"],
        "label_zh": posture_meta["label_zh"],
        "label_en": posture_meta["label_en"],
        "posture_display_zh": posture_meta["posture_display_zh"],
        "posture_display_en": posture_meta["posture_display_en"],
        "source": hold_source,
        "support_foot": "left" if sup == 0 else "right",
        "frame_range": [int(m_idx[0]), int(m_idx[-1])],
        "t_prog_range": [round(float(ts[0] - t0), 2), round(float(ts[-1] - t0), 2)],
        "duration_s": round(dur, 2),
        "steady_core_frame_range": [int(m_idx[i0]), int(m_idx[max(i0, i1 - 1)])],
        "steady_core_t_prog_range": [round(float(t_core[0] - t0), 2), round(float(t_core[-1] - t0), 2)],
        "steady_core_duration_s": round(float(t_core[-1] - t_core[0]), 2),
        "steady_center_xy_m": [round(float(ctr[0]), 4), round(float(ctr[1]), 4)],
        "centering_point": "B_rocker (0.65*B_front + 0.35*B_mid)",
        "revolutions": round(revs, 2),
        "mean_rps": round(mean_rps, 2),
        "peak_rps": round(peak_rps, 2),
        "centering_p50_cm": round(rad_p50_cm, 1),
        "centering_p90_cm": round(rad_p90_cm, 1),
        "loop_radius_p50_cm": round(loop_rad_p50_cm, 1),
        "travel_cm_per_rev": round(travel_cm_per_rev, 1),
        "net_drift_cm": round(net_drift_cm, 1),
        "pca_std_cm": pca_std,
        "los_decomposition_cm": los_info,
        "centering_tier": centering_tier,
        "posture_metrics": {
            "sit_thigh_angle_p50_deg": sit_ang_p50,
            "skating_knee_flex_p50_deg": sup_kf_p50,
            "camel_free_knee_minus_hip_p50_cm": camel_dz_p50,
            "free_ankle_minus_hip_p50_cm": ank_hip_p50,
            "free_ankle_minus_head_p50_cm": ank_head_p50,
            "trunk_tilt_from_vertical_p50_deg": trunk_tilt_p50,
            "trunk_stability_std_deg": trunk_std_r,
            "upper_arch_from_vertical_p50_deg": upper_arch_p50,
            "upper_arch_stability_std_deg": upper_arch_std_r,
            "com_height_above_blade_p50_cm": sit_com_z_cm,
            "com_lowering_vs_standing_pct": sit_drop_pct,
        },
    }
    if hold_ev:
        out_hold["evidence"] = str(hold_ev)
    return out_hold


def build_programme_report(
    packet: dict[str, np.ndarray],
    events: dict[str, Any] | None = None,
    *,
    programme_id: str | None = None,
    parameter_sha256: str = "",
    camera_centers_m: np.ndarray | None = None,
    stream_drop_mask: np.ndarray | None = None,
    stream_drop_mult: np.ndarray | None = None,
    rink_geometry_m: dict[str, float] | None = None,
    judges_side_y_sign: int | None = None,
    timeline_hz: float = 10.0,
) -> dict[str, Any]:
    """Compute a complete single-programme analysis report dictionary."""
    if events is None:
        events = {}
    validate_inputs(packet, events, programme_id)
    programme_id = programme_id or str(events.get("programme_id") or events.get("programme") or
                                       packet.get("programme_id", "programme"))
    pts = np.asarray(packet["pts"], dtype=np.int64)
    tb = np.asarray(packet["time_base"], dtype=np.float64)
    t = pts * (tb[0] / tb[1])
    t0 = float(t[0])
    t_prog = t - t0
    n = len(t)
    dt_pts = np.diff(t)
    drop_mult = np.ones(n, dtype=np.int32)
    if stream_drop_mask is not None:
        sd = np.asarray(stream_drop_mask, dtype=bool).reshape(-1)
        if len(sd) != n:
            raise ValueError(f"stream_drop_mask length ({len(sd)}) != frames ({n})")
        drop_mult = np.maximum(drop_mult, np.where(sd, 2, 1).astype(np.int32))
    elif "stream_drop_mask" in packet and len(packet["stream_drop_mask"]) == n:
        sd = np.asarray(packet["stream_drop_mask"], dtype=bool).reshape(-1)
        drop_mult = np.maximum(drop_mult, np.where(sd, 2, 1).astype(np.int32))
    if stream_drop_mult is not None:
        sm = np.asarray(stream_drop_mult, dtype=np.int32).reshape(-1)
        if len(sm) != n:
            raise ValueError(f"stream_drop_mult length ({len(sm)}) != frames ({n})")
        drop_mult = np.maximum(drop_mult, np.clip(sm, 1, 6))
    elif "stream_drop_mult" in packet and len(packet["stream_drop_mult"]) == n:
        sm = np.asarray(packet["stream_drop_mult"], dtype=np.int32).reshape(-1)
        drop_mult = np.maximum(drop_mult, np.clip(sm, 1, 6))
    stream_drops = drop_mult > 1
    # Image jumps are evidence of a suspect interval, never a measurement of elapsed time.
    # Apply the same presentation clock to derivatives, averages and flight fits.
    if not np.all(dt_pts > 0):
        raise ValueError("Exposure PTS must increase")
    dt_arr = dt_pts
    t_phys = t
    lower_inferred = np.asarray(packet.get("source_lower_body_inferred", np.zeros(n)), dtype=bool)
    suspect = np.asarray(packet.get("source_identity_suspect", np.zeros(n)), dtype=bool)
    review_mask = np.asarray(packet.get("geometry_review_mask", np.zeros(n)), dtype=bool)
    if any(mask.shape != (n,) for mask in (lower_inferred, suspect, review_mask)):
        raise ValueError("Invalid exposure quality mask")
    speed_ok = np.ones(n, dtype=bool)
    for i in np.flatnonzero(stream_drops):
        speed_ok[np.searchsorted(t, t[max(i-1, 0)] - .32):np.searchsorted(t, t[i] + .32, side="right")] = False
    speed_ok &= ~(lower_inferred | suspect | review_mask)
    dt_med = float(np.median(dt_pts))
    native_fps = 1.0 / max(dt_med, 1e-6)
    dt_pts_node = np.r_[dt_pts[0] * 0.5, 0.5 * (dt_pts[:-1] + dt_pts[1:]), dt_pts[-1] * 0.5]
    dt_phys_node = np.r_[dt_arr[0] * 0.5, 0.5 * (dt_arr[:-1] + dt_arr[1:]), dt_arr[-1] * 0.5]
    dt_node = dt_pts_node

    fk = _evaluate_fk_mass(packet)
    joints = fk["joints"]
    rot = fk["rotations"]
    com = fk["com"]
    I_zz = fk["I_zz"]
    stature = float(packet["stature_barefoot_m"]) if "stature_barefoot_m" in packet else float(np.percentile(joints[:, 15, 2], 95) + 0.10)

    # Skate endpoints [B_tail, B_mid, B_front, B_pick]
    if "blade_endpoints_world_m" in packet:
        be = np.asarray(packet["blade_endpoints_world_m"], dtype=np.float64)
    else:
        # Minimal fallback from ankle joints if legacy packet lacks explicit blade endpoints
        ank = joints[:, [7, 8]]
        be = np.repeat(ank[:, :, None, :], 4, axis=2)
    O_sk = (
        np.asarray(packet["skate_world_origin_m"], dtype=np.float64)
        if "skate_world_origin_m" in packet
        else joints[:, [7, 8]]
    )
    cp = (
        np.asarray(packet["contact_state_probabilities"], dtype=np.float64)
        if "contact_state_probabilities" in packet
        else None
    )

    def _smooth_phys(arr: np.ndarray, sigma_s: float) -> np.ndarray:
        sig_fr = max(sigma_s / max(dt_med, 1e-6), 1.0)
        if np.allclose(dt_pts, dt_med):
            return gaussian_filter1d(arr, sigma=sig_fr, axis=0)
        n_uni = max(int(round((t_phys[-1] - t_phys[0]) / dt_med)) + 1, 2)
        t_uni = np.linspace(t_phys[0], t_phys[-1], n_uni)
        if arr.ndim == 1:
            u_arr = np.interp(t_uni, t_phys, arr)
            return np.interp(t_phys, t_uni, gaussian_filter1d(u_arr, sigma=sig_fr, axis=0))
        out_s = np.empty_like(arr, dtype=np.float64)
        for col in range(arr.shape[1]):
            u_c = np.interp(t_uni, t_phys, arr[:, col])
            out_s[:, col] = np.interp(t_phys, t_uni, gaussian_filter1d(u_c, sigma=sig_fr, axis=0))
        return out_s

    # Smooth CoM for gliding speed/curvature on uniform physical time (raw `com` stays untouched for jumps!)
    com_sm = _smooth_phys(com, 0.08)
    vel_raw = np.gradient(com_sm, t_phys, axis=0)
    spd_xy_raw = np.linalg.norm(vel_raw[:, :2], axis=-1)
    spd_xy = _smooth_phys(spd_xy_raw, 0.14)
    vel_sm = _smooth_phys(vel_raw, 0.14)
    acc_sm = np.gradient(vel_sm, t_phys, axis=0)

    cross_va = vel_sm[:, 0] * acc_sm[:, 1] - vel_sm[:, 1] * acc_sm[:, 0]
    spd_sm_xy = np.linalg.norm(vel_sm[:, :2], axis=-1)
    kappa = np.where(spd_sm_xy > 1.0, cross_va / np.maximum(spd_sm_xy ** 3, 1e-6), 0.0)
    a_centrip = np.where(spd_sm_xy > 1.0, cross_va / np.maximum(spd_sm_xy, 1e-6), 0.0)
    lean_theory_deg = np.degrees(np.arctan2(a_centrip, GRAVITY_M_S2))

    # Yaw signals: fast hip_yaw (sigma=0.03s) for airborne jumps; fused pelvis+shoulder phase (sigma=0.14s)
    # to suppress 2x-per-revolution monocular hip-depth sawtooth oscillations during multi-revolution spins.
    hip_lr = joints[:, 1] - joints[:, 2]
    hip_yaw = np.unwrap(np.arctan2(hip_lr[:, 1], hip_lr[:, 0]))
    hip_yaw_rate_sm = _smooth_phys(hip_yaw, 0.03)
    omega_hip_rps = np.gradient(hip_yaw_rate_sm, t_phys) / (2.0 * np.pi)
    sh_lr = joints[:, 16] - joints[:, 17]
    sh_yaw = np.unwrap(np.arctan2(sh_lr[:, 1], sh_lr[:, 0]))
    sh_hip_offset = float(np.median(sh_yaw - hip_yaw))
    spin_yaw_fused = 0.5 * hip_yaw + 0.5 * (sh_yaw - sh_hip_offset)
    spin_yaw_rate_sm = _smooth_phys(spin_yaw_fused, 0.14)
    omega_spin_rps = np.gradient(spin_yaw_rate_sm, t_phys) / (2.0 * np.pi)

    # Segmentation: spins, jump flights, stationary/in-place dance, active skating
    spin_mask = np.zeros(n, dtype=bool)
    spin_guard_mask = np.zeros(n, dtype=bool)
    spin_io_mask = np.zeros(n, dtype=bool)
    spin_intervals: list[dict[str, Any]] = []
    for r in events.get("rotations", []):
        if r.get("kind") == "spin":
            a, b = float(r["range"][0]), float(r["range"][1])
            m_r = (t >= a) & (t <= b)
            spin_mask |= m_r
            spin_guard_mask |= (t >= a - 0.85) & (t <= b + 0.85)
            spin_io_mask |= (t >= a - 2.5) & (t <= b + 2.0)
            r_idx = np.flatnonzero(m_r)
            raw_sp_name = str(r.get("name", "Spin"))
            sp_code = _normalize_spin_code(r.get("code"), raw_sp_name)
            sp_t_zh, sp_t_en = _spin_titles(sp_code, raw_sp_name)
            spin_intervals.append({
                "name": raw_sp_name,
                "code": sp_code,
                "title_zh": sp_t_zh,
                "title_en": sp_t_en,
                "frame_range": [int(r_idx[0]), int(r_idx[-1])] if len(r_idx) else [0, 0],
                "t_prog_range": [round(a - t0, 2), round(b - t0, 2)],
                "source_range_s": [round(a, 2), round(b, 2)],
                "duration_s": round(b - a, 2),
            })

    flight_mask = np.zeros(n, dtype=bool)
    jump_guard_mask = np.zeros(n, dtype=bool)
    for fl in events.get("flights", []):
        t_to = 0.5 * (float(fl["takeoff"][0]) + float(fl["takeoff"][1]))
        t_la = 0.5 * (float(fl["landing"][0]) + float(fl["landing"][1]))
        flight_mask |= (t >= t_to) & (t <= t_la)
        jump_guard_mask |= (t >= float(fl["takeoff"][0]) - 0.35) & (t <= float(fl["landing"][1]) + 0.35)

    stat_mask, stat_intervals = _detect_stationary_intervals(
        t, com_sm[:, :2], spd_xy, spin_mask | flight_mask,
        v_thr=0.60, min_dur_s=0.50, merge_gap_s=0.50, merge_max_disp_m=0.35,
    )
    active_mask = (~spin_mask) & (~stat_mask)
    active_edge = active_mask[:-1] & active_mask[1:]
    ds_all = np.linalg.norm(np.diff(com_sm[:, :2], axis=0), axis=-1)

    total_dur_s = float(t[-1] - t[0])
    total_phys_dur_s = float(t_phys[-1] - t_phys[0])
    spin_dur_s = float(dt_pts_node[spin_mask].sum())
    stat_dur_s = float(dt_pts_node[stat_mask].sum())
    active_dur_s = float(dt_pts_node[active_mask].sum())
    active_kin_dur_s = float(dt_arr[active_edge].sum())
    total_dist_m = float(ds_all.sum())
    active_dist_m = float(ds_all[active_edge].sum())
    active_avg_kmh = active_dist_m / max(active_kin_dur_s, 1e-6) * 3.6
    all_avg_kmh = total_dist_m / max(total_phys_dur_s, 1e-6) * 3.6

    # Sensitivity of active average speed to stationary threshold (0.90 m/s)
    stat_mask_hi, _ = _detect_stationary_intervals(t, com_sm[:, :2], spd_xy, spin_mask | flight_mask, v_thr=0.90, min_dur_s=0.50)
    act_hi = (~spin_mask) & (~stat_mask_hi)
    act_hi_e = act_hi[:-1] & act_hi[1:]
    active_avg_hi_kmh = float(ds_all[act_hi_e].sum() / max(dt_arr[act_hi_e].sum(), 1e-6) * 3.6)

    # Peak speed during active skating
    peak_pool = active_mask & speed_ok
    i_peak = int(np.argmax(np.where(peak_pool, spd_xy, -np.inf))) if peak_pool.any() else None
    peak_kmh = float(spd_xy[i_peak] * 3.6) if i_peak is not None else None
    peak_t_prog = float(t_prog[i_peak]) if i_peak is not None else None

    # Rink geometry & coverage
    rg = rink_geometry_m or {"length": 60.0, "width": 30.0, "corner_radius": 8.5}
    cov = _compute_ice_coverage(
        com_sm[:, :2], spd_xy, active_mask, dt_node,
        rink_len=float(rg["length"]), rink_wid=float(rg["width"]), corner_r=float(rg["corner_radius"]),
    )

    high_spd_pct = float(dt_node[active_mask & (spd_xy >= 18.0 / 3.6)].sum() / max(active_dur_s, 1e-6) * 100.0)

    # Pacing: speed histogram & halves / thirds
    act_kmh_samples = spd_xy[active_mask] * 3.6
    bins = [0, 5, 10, 15, 18, 22, 26, 35]
    hist_counts, _ = np.histogram(act_kmh_samples, bins=bins, weights=dt_node[active_mask])
    speed_hist = [
        {"range_kmh": [bins[i], bins[i + 1]], "pct": round(float(hist_counts[i] / max(active_dur_s, 1e-6) * 100.0), 1)}
        for i in range(len(bins) - 1)
    ]

    def _window_pacing(t_a: float, t_b: float) -> dict[str, Any]:
        wm = active_mask & (t_prog >= t_a) & (t_prog < t_b)
        we = active_edge & (t_prog[:-1] >= t_a) & (t_prog[1:] <= t_b)
        wd = float(ds_all[we].sum())
        wt_pts = float(dt_pts_node[wm].sum())
        wt_phys = float(dt_arr[we].sum())
        return {
            "t_prog_range": [round(t_a, 1), round(t_b, 1)],
            "active_duration_s": round(wt_pts, 2),
            "active_distance_m": round(wd, 1),
            "active_mean_kmh": round(wd / max(wt_phys, 1e-6) * 3.6, 2) if wt_phys > 0 else 0.0,
            "peak_kmh": round(float(spd_xy[wm & speed_ok].max() * 3.6), 2) if (wm & speed_ok).any() else None,
            "high_speed_gt18_pct": round(float(dt_pts_node[wm & (spd_xy >= 18.0 / 3.6)].sum() / max(wt_pts, 1e-6) * 100.0), 1) if wt_pts > 0 else 0.0,
        }

    mid_t = 0.5 * total_dur_s
    first_half = _window_pacing(0.0, mid_t)
    second_half = _window_pacing(mid_t, total_dur_s + 0.01)
    thirds = [_window_pacing(i * total_dur_s / 3.0, (i + 1) * total_dur_s / 3.0 + (0.01 if i == 2 else 0.0)) for i in range(3)]

    # ---- Foot support (Flat-Blade + Co-Gliding 4-State) & Edgework ----
    z_low = be[:, :, :, 2].min(axis=2)  # (N, 2) lowest station (includes toe-pick)
    z_mid = be[:, :, 1, 2]              # (N, 2) blade midpoint height
    z_hi = be[:, :, :, 2].max(axis=2)   # (N, 2) highest blade station (heel when toe-pointed)
    z_max = np.maximum(z_low[:, 0], z_low[:, 1])
    contact_geometry = "four_stations"
    if all(k in packet for k in ("skate_mesh_parts","skate_mesh_faces","skate_mesh_local_m","skate_world_rotation")):
        hard = np.isin(packet["skate_mesh_parts"], ["steel_runner","toe_pick_head"])
        vertices = np.unique(packet["skate_mesh_faces"][hard])
        if len(vertices):
            blade = packet["skate_mesh_local_m"][:,vertices]
            z_low = (packet["skate_world_rotation"][:,:,2:3] @ blade.transpose(0,2,1)).min(-1)[:,:,0] + O_sk[:,:,2]
            contact_geometry = "steel_and_pick_vertices"
    z_min = np.minimum(z_low[:, 0], z_low[:, 1])
    b_chord_vec = be[:, :, 2, :] - be[:, :, 0, :]
    b_chord_len = np.maximum(np.linalg.norm(b_chord_vec, axis=-1), 1e-6)
    blade_pitch_deg = np.degrees(np.arcsin(np.clip(b_chord_vec[:, :, 2] / b_chord_len, -1.0, 1.0)))

    st_hmm = cp.argmax(axis=1) if cp is not None else np.where(flight_mask, 0, np.where(z_max < 0.025, 3, np.where(z_mid[:, 0] < z_mid[:, 1], 1, 2)))

    # Active non-spin, non-air gliding frames
    leg_unknown = lower_inferred | suspect | review_mask
    glide_active = active_mask & (~flight_mask) & (st_hmm != 0) & ~leg_unknown

    # Flat-blade ice contact vs clearly lifted/pitched free skate (captures pointed-toe free legs!)
    flat_on = (z_low < 0.020) & (z_mid < 0.025) & (np.abs(blade_pitch_deg) < 10.0)
    clear_off = (z_low >= 0.035) | (z_mid >= 0.030) | (z_hi >= 0.045) | (np.abs(blade_pitch_deg) >= 12.0)

    # Physical co-gliding kinematics (non-rigid inter-foot speed deducting pelvis yaw + ZMP load balance)
    sig_ft = max(0.05 / max(dt_med, 1e-6), 1.0)
    sig_cg = max(0.08 / max(dt_med, 1e-6), 1.0)
    bL_xy = gaussian_filter1d(be[:, 0, 1, :2], sigma=sig_ft, axis=0)
    bR_xy = gaussian_filter1d(be[:, 1, 1, :2], sigma=sig_ft, axis=0)
    vL_xy = np.gradient(bL_xy, t_phys, axis=0)
    vR_xy = np.gradient(bR_xy, t_phys, axis=0)
    om_hip_rad = gaussian_filter1d(np.gradient(hip_yaw, t_phys), sigma=sig_ft)
    dr_lr = bL_xy - bR_xy
    v_rigid_diff = np.column_stack([-om_hip_rad * dr_lr[:, 1], om_hip_rad * dr_lr[:, 0]])
    v_nonrigid_sm = gaussian_filter1d(np.linalg.norm((vL_xy - vR_xy) - v_rigid_diff, axis=-1), sigma=sig_cg)

    p_zmp = com_sm[:, :2] - (np.clip(com_sm[:, 2], 0.45, 1.35)[:, None] / GRAVITY_M_S2) * np.clip(acc_sm[:, :2], -9.0, 9.0)
    d_zmp_L = np.linalg.norm(bL_xy - p_zmp, axis=-1)
    d_zmp_R = np.linalg.norm(bR_xy - p_zmp, axis=-1)
    zmp_ratio_sm = gaussian_filter1d(np.maximum(d_zmp_L, d_zmp_R) / np.maximum(np.minimum(d_zmp_L, d_zmp_R), 0.06), sigma=sig_cg)

    both_flat_raw = glide_active & flat_on[:, 0] & flat_on[:, 1]
    coglide_ok = both_flat_raw & (v_nonrigid_sm < 1.90) & (zmp_ratio_sm < 2.40)

    # Sustained physically verified two-foot gliding requires >= 0.24 s contiguous co-gliding
    sustained_both = np.zeros(n, dtype=bool)
    db = np.diff(coglide_ok.astype(int), prepend=0, append=0)
    for s, e in zip(np.flatnonzero(db == 1), np.flatnonzero(db == -1) - 1):
        if float(t[e] - t[s]) >= 0.24:
            sustained_both[s : e + 1] = True

    clear_L = glide_active & (~sustained_both) & flat_on[:, 0] & clear_off[:, 1]
    clear_R = glide_active & (~sustained_both) & flat_on[:, 1] & clear_off[:, 0]
    unverified_2f = glide_active & (~sustained_both) & (~clear_L) & (~clear_R) & both_flat_raw & (~coglide_ok)
    trans_support = glide_active & (~sustained_both) & (~clear_L) & (~clear_R) & (~unverified_2f)

    ga_dt = float(dt_node[glide_active].sum())
    clear_L_pct = round(float(dt_node[clear_L].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    clear_R_pct = round(float(dt_node[clear_R].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    trans_pct = round(float(dt_node[trans_support].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    sust_2f_pct = round(float(dt_node[sustained_both].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    unver_2f_pct = round(float(dt_node[unverified_2f].sum() / max(ga_dt, 1e-6) * 100.0), 1)
    four_state_pct = {
        "clear_one_foot_left": clear_L_pct,
        "clear_one_foot_right": clear_R_pct,
        "transition_low_free_foot": trans_pct,
        "unverified_near_ice_two_foot": unver_2f_pct,
        "sustained_two_foot": sust_2f_pct,
    }
    # Legacy tri_state_active_pct preserved for compatibility (merges low-free transition + unverified near-ice into transition)
    tri_pct = {
        "clear_one_foot_left": clear_L_pct,
        "clear_one_foot_right": clear_R_pct,
        "transition_low_free_foot": round(trans_pct + unver_2f_pct, 1),
        "sustained_two_foot": sust_2f_pct,
    }
    sens_2f = {
        f"{mm}mm": round(
            float(
                dt_node[
                    glide_active
                    & (z_mid[:, 0] < mm / 1000.0)
                    & (z_mid[:, 1] < mm / 1000.0)
                    & (np.abs(blade_pitch_deg[:, 0]) < 10.0)
                    & (np.abs(blade_pitch_deg[:, 1]) < 10.0)
                ].sum()
                / max(ga_dt, 1e-6)
                * 100.0
            ),
            1,
        )
        for mm in (10, 20, 40, 50)
    }
    foot_support_tier = "T2" if unver_2f_pct < 2 and trans_pct < 2 and not leg_unknown.any() else "T3"
    one_foot_clear_total = round(clear_L_pct + clear_R_pct, 1)
    one_foot_upper_bound = round(min(100.0, clear_L_pct + clear_R_pct + unver_2f_pct), 1)

    # Longest continuous one-foot glide (using non-sustained-both on the same supporting foot; prefer flat_on / lower z_mid)
    sup_foot_geom = np.where(flat_on[:, 0] & (~flat_on[:, 1]), 0, np.where(flat_on[:, 1] & (~flat_on[:, 0]), 1, np.where(z_mid[:, 1] < z_mid[:, 0], 1, 0)))
    sup_foot_all = np.where(st_hmm == 2, 1, np.where(st_hmm == 1, 0, sup_foot_geom))
    one_foot_any = clear_L | clear_R
    sup_foot_all = np.where(clear_L,0,np.where(clear_R,1,sup_foot_all))
    longest_1f_s, longest_1f_m, longest_1f_info = 0.0, 0.0, None
    for f_id in (0, 1):
        fm = one_foot_any & (sup_foot_all == f_id)
        df = np.diff(fm.astype(int), prepend=0, append=0)
        for s, e in zip(np.flatnonzero(df == 1), np.flatnonzero(df == -1) - 1):
            dur = float(t[e] - t[s])
            dist = float(ds_all[s:e].sum())
            if dist > longest_1f_m:
                longest_1f_m = dist
                longest_1f_s = dur
                longest_1f_info = {
                    "foot": "left" if f_id == 0 else "right",
                    "frame_range": [int(s), int(e)],
                    "t_prog_range": [round(float(t_prog[s]), 2), round(float(t_prog[e]), 2)],
                    "duration_s": round(dur, 2),
                    "distance_m": round(dist, 1),
                    "mean_kmh": round(dist / max(dur, 1e-6) * 3.6, 1),
                }

    # Edgework & blade geometry
    idx_n = np.arange(n)
    b_fwd_3d = be[:, :, 2, :] - be[:, :, 0, :]
    b_fwd_xy = b_fwd_3d[:, :, :2]
    b_fwd_xy_u = b_fwd_xy / np.maximum(np.linalg.norm(b_fwd_xy, axis=-1, keepdims=True), 1e-6)
    v_xy_u = vel_sm[:, :2] / np.maximum(spd_sm_xy[:, None], 1e-6)
    v_left = np.column_stack([-v_xy_u[:, 1], v_xy_u[:, 0], np.zeros(n)])

    sup_b_mid = be[idx_n, sup_foot_all, 1]
    com_vec = com - sup_b_mid
    body_lean_deg = np.degrees(np.arctan2((com_vec * v_left).sum(-1), np.maximum(com_vec[:, 2], 0.1)))

    boot_up = O_sk[idx_n, sup_foot_all] - sup_b_mid
    boot_up_u = boot_up / np.maximum(np.linalg.norm(boot_up, axis=-1, keepdims=True), 1e-6)
    b_fwd_sup_3d = b_fwd_3d[idx_n, sup_foot_all]
    b_fwd_sup_3d_u = b_fwd_sup_3d / np.maximum(np.linalg.norm(b_fwd_sup_3d, axis=-1, keepdims=True), 1e-6)
    boot_perp = boot_up_u - (boot_up_u * b_fwd_sup_3d_u).sum(-1, keepdims=True) * b_fwd_sup_3d_u
    boot_perp /= np.maximum(np.linalg.norm(boot_perp, axis=-1, keepdims=True), 1e-6)
    boot_lean_deg = np.degrees(np.arctan2((boot_perp * v_left).sum(-1), np.maximum(boot_perp[:, 2], 0.05)))

    dot_bv = (b_fwd_xy_u[idx_n, sup_foot_all] * v_xy_u).sum(axis=-1)
    slip_deg = np.degrees(np.arccos(np.clip(np.abs(dot_bv), 0.0, 1.0)))

    moving_1f = one_foot_any & (spd_xy > 1.5) & speed_ok
    clean_glide = moving_1f & (spd_xy > 2.5) & (slip_deg < 15.0)
    if clean_glide.sum() >= 30:
        r_body = _safe_corr(lean_theory_deg[clean_glide], body_lean_deg[clean_glide])
        r_boot = _safe_corr(lean_theory_deg[clean_glide], boot_lean_deg[clean_glide])
        mae_body = float(np.median(np.abs(lean_theory_deg[clean_glide] - body_lean_deg[clean_glide])))
        mae_boot = float(np.median(np.abs(lean_theory_deg[clean_glide] - boot_lean_deg[clean_glide])))
        body_minus_boot_deg = float(np.median(np.abs(body_lean_deg[clean_glide]) - np.abs(boot_lean_deg[clean_glide])))
        deep10 = clean_glide & (np.abs(lean_theory_deg) > 10.0)
        agree_pct = float((np.sign(lean_theory_deg[deep10]) == np.sign(body_lean_deg[deep10])).mean() * 100.0) if deep10.sum() >= 10 else 0.0
        agree_boot_pct = float((np.sign(lean_theory_deg[deep10]) == np.sign(boot_lean_deg[deep10])).mean() * 100.0) if deep10.sum() >= 10 else 0.0
    else:
        r_body, r_boot, mae_body, mae_boot, body_minus_boot_deg, agree_pct, agree_boot_pct = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # P1-7: Strictly decouple kinematic centripetal equivalent lean arctan(v^2*kappa/g) (T1, 0% pose fusion)
    # from measured 3D skate/boot geometric roll (T2/T3, 0% curvature-prior fusion).
    lean_los_align = np.zeros(n, dtype=np.float64)
    in_plane_phys: dict[str, float] | None = None
    if camera_centers_m is not None:
        los_xy_e = com_sm[:, :2] - camera_centers_m[:, :2]
        los_n_e = np.linalg.norm(los_xy_e, axis=-1, keepdims=True)
        los_u_e = los_xy_e / np.maximum(los_n_e, 1e-6)
        lean_los_align = np.where(los_n_e[:, 0] > 1.0, np.abs((v_left[:, :2] * los_u_e).sum(axis=-1)), 0.0)
        cg_inplane = clean_glide & (lean_los_align < 0.80)
        if cg_inplane.sum() >= 30:
            ip_d10 = cg_inplane & (np.abs(lean_theory_deg) > 10.0)
            in_plane_phys = {
                "corr_theory_vs_body_lean": round(_safe_corr(lean_theory_deg[cg_inplane], body_lean_deg[cg_inplane]), 3),
                "corr_theory_vs_boot_lean": round(_safe_corr(lean_theory_deg[cg_inplane], boot_lean_deg[cg_inplane]), 3),
                "median_abs_diff_body_deg": round(float(np.median(np.abs(lean_theory_deg[cg_inplane] - body_lean_deg[cg_inplane]))), 1),
                "median_abs_diff_boot_deg": round(float(np.median(np.abs(lean_theory_deg[cg_inplane] - boot_lean_deg[cg_inplane]))), 1),
                "deep_edge_gt10deg_sign_agreement_pct": round(
                    float((np.sign(lean_theory_deg[ip_d10]) == np.sign(body_lean_deg[ip_d10])).mean() * 100.0), 1
                ) if ip_d10.sum() >= 10 else 0.0,
                "deep_edge_gt10deg_boot_sign_agreement_pct": round(
                    float((np.sign(lean_theory_deg[ip_d10]) == np.sign(boot_lean_deg[ip_d10])).mean() * 100.0), 1
                ) if ip_d10.sum() >= 10 else 0.0,
            }

    m1_dt = float(dt_node[moving_1f].sum())
    # 1) Pure kinematic centripetal equivalent lean (0% 3D pose fusion)
    abs_theory_lean = np.abs(lean_theory_deg)
    deep_gt20_pct = float(dt_node[moving_1f & (abs_theory_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    deep_gt25_pct = float(dt_node[moving_1f & (abs_theory_lean >= 25.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    lean_p95 = float(np.percentile(abs_theory_lean[moving_1f], 95)) if moving_1f.any() else 0.0

    # 2) Pure 3D measured skate/boot geometric roll & 3D CoM-to-blade geometric body lean (0% curvature fusion)
    abs_boot_lean = np.abs(boot_lean_deg)
    abs_body_lean = np.abs(body_lean_deg)
    boot_deep_gt20_pct = float(dt_node[moving_1f & (abs_boot_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    boot_deep_gt25_pct = float(dt_node[moving_1f & (abs_boot_lean >= 25.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    boot_lean_p95 = float(np.percentile(abs_boot_lean[moving_1f], 95)) if moving_1f.any() else 0.0
    body_deep_gt20_pct = float(dt_node[moving_1f & (abs_body_lean >= 20.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    body_lean_p95 = float(np.percentile(abs_body_lean[moving_1f], 95)) if moving_1f.any() else 0.0
    skate_roll_tier = "T2" if (r_boot >= 0.80 and agree_boot_pct >= 90.0) else "T3"

    # Do not infer O/I from curvature when lateral lean points along the line of sight.
    has_3d_boot_roll = bool(np.percentile(abs_boot_lean[moving_1f], 90) > 1.0) if moving_1f.any() else False
    geom_3d_lean = (0.5 * boot_lean_deg + 0.5 * body_lean_deg) if has_3d_boot_roll else body_lean_deg
    los_depth_degraded = (camera_centers_m is not None) & (lean_los_align >= 0.78)
    los_unresolved_pct = float(dt_node[moving_1f & los_depth_degraded].sum() / max(m1_dt, 1e-6) * 100.0)
    edge_sign_lean = geom_3d_lean
    # Keep `fused_lean` alias pointing to `edge_sign_lean` strictly for turn/crossover O/I sign classification (never reported as a fused angle!)
    fused_lean = edge_sign_lean
    abs_lean = np.abs(edge_sign_lean)

    fwd_pct = float(dt_node[moving_1f & (dot_bv >= 0)].sum() / max(m1_dt, 1e-6) * 100.0)
    bwd_pct = 100.0 - fwd_pct
    ccw_pct = float(dt_node[moving_1f & (lean_theory_deg >= 8.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    cw_pct = float(dt_node[moving_1f & (lean_theory_deg <= -8.0)].sum() / max(m1_dt, 1e-6) * 100.0)
    flat_curve_pct = max(0.0, 100.0 - ccw_pct - cw_pct)

    # Four-edge classification: s_foot (+1 L, -1 R) * s_dir (+1 F, -1 B) * s_lean (+1 left/CCW, -1 right/CW) > 0 => Outside
    edge_code = np.zeros(n, dtype=np.int32)  # 0=neutral/turn, 1=FO, 2=FI, 3=BO, 4=BI
    s_foot = np.where(sup_foot_all == 0, 1.0, -1.0)
    s_dir = np.where(dot_bv >= 0.0, 1.0, -1.0)
    s_lean = np.sign(fused_lean)
    clear_edge = moving_1f & (abs_lean >= 8.0) & (slip_deg < 35.0) & ~los_depth_degraded
    if has_3d_boot_roll:
        clear_edge &= (np.sign(boot_lean_deg) == np.sign(body_lean_deg)) & (abs_boot_lean >= 5.)
    is_out = (s_foot * s_dir * s_lean) > 0.0
    edge_code[clear_edge & (s_dir > 0) & is_out] = 1
    edge_code[clear_edge & (s_dir > 0) & (~is_out)] = 2
    edge_code[clear_edge & (s_dir < 0) & is_out] = 3
    edge_code[clear_edge & (s_dir < 0) & (~is_out)] = 4

    # ---- Footwork / One-Foot & Foot-Change Turn Detection (F1-F4) ----
    b_yaw = np.unwrap(np.arctan2(b_fwd_xy[:, :, 1], b_fwd_xy[:, :, 0]), axis=0)
    b_yaw_sm = gaussian_filter1d(b_yaw, sigma=max(0.03 / dt_med, 1.0), axis=0)
    b_omega_dps = np.degrees(np.gradient(b_yaw_sm, t_phys, axis=0))
    sup_omega_abs = np.abs(b_omega_dps[idx_n, sup_foot_all])
    hip_yaw_sm = gaussian_filter1d(hip_yaw, sigma=max(0.03 / dt_med, 1.0))
    hip_omega_dps = np.degrees(np.gradient(hip_yaw_sm, t_phys))

    # Post-spin exit grace window (0.85..1.65s after spin end) & opening/closing low-speed choreo bounds
    post_spin_exit_mask = np.zeros(n, dtype=bool)
    for sp_iv in spin_intervals:
        sp_e = float(sp_iv["source_range_s"][1])
        post_spin_exit_mask |= (t > sp_e + 0.80) & (t <= sp_e + 1.80)

    def _edge_context(idx_arr: np.ndarray, f_id: int) -> tuple[str, str, str, float, float]:
        """Return (label e.g. 'LFO', fb 'F'/'B', oi 'O'/'I'/'f', edge_lean_deg, kappa_med) on grounded frames."""
        if len(idx_arr) == 0:
            return "NA", "?", "?", 0.0, 0.0
        dot_v = float(np.median((b_fwd_xy_u[idx_arr, f_id] * v_xy_u[idx_arr]).sum(axis=-1)))
        s_dir_l = 1.0 if dot_v >= 0.0 else -1.0
        s_foot_l = 1.0 if f_id == 0 else -1.0
        cv_l = com[idx_arr] - be[idx_arr, f_id, 1]
        bl_l = np.degrees(np.arctan2((cv_l * v_left[idx_arr]).sum(-1), np.maximum(cv_l[:, 2], 0.1)))
        supported = (~los_depth_degraded[idx_arr]) & (~leg_unknown[idx_arr])
        fl_l = float(np.median(bl_l[supported])) if supported.any() else 0.
        k_l = float(np.median(kappa[idx_arr]))
        side_l = "L" if f_id == 0 else "R"
        fb_l = "F" if s_dir_l > 0.0 else "B"
        if abs(fl_l) < 5.0:
            oi_l = "f"
        else:
            oi_l = "O" if (s_foot_l * s_dir_l * fl_l) > 0.0 else "I"
        return f"{side_l}{fb_l}{oi_l}", fb_l, oi_l, fl_l, k_l

    raw_turn_spans: list[tuple[int, int, int, dict[str, Any]]] = []  # (s0, e0, f_id_or_-1, event_dict)
    for f_id in (0, 1):
        is_sup_f = glide_active & (~sustained_both) & (sup_foot_all == f_id) & (~jump_guard_mask) & (~spin_guard_mask)
        # Split strictly by rotation sign so consecutive CW/CCW turns never merge into false twizzles
        for rot_sgn in (1.0, -1.0):
            fast_turn = is_sup_f & ((rot_sgn * b_omega_dps[:, f_id]) >= 200.0)
            td = np.diff(fast_turn.astype(int), prepend=0, append=0)
            for s, e in zip(np.flatnonzero(td == 1), np.flatnonzero(td == -1) - 1):
                s0 = max(0, s - 3)
                e0 = min(n - 1, e + 3)
                if not is_sup_f[s0 : e0 + 1].all():
                    s0, e0 = int(s), int(e)
                signed_deg = float(np.degrees(b_yaw_sm[e0, f_id] - b_yaw_sm[s0, f_id]))
                d_deg = abs(signed_deg)
                if d_deg < 110.0:
                    continue
                dur_t = max(float(t[e0] - t[s0]), 1e-4)
                dur_t_phys = max(float(t_phys[e0] - t_phys[s0]), 1e-4)
                disp_t = float(np.linalg.norm(be[e0, f_id, 1, :2] - be[s0, f_id, 1, :2]))
                t_mid = float(0.5 * (t_prog[s0] + t_prog[e0]))
                i_mid = int((s0 + e0) // 2)
                peak_dps = float(np.max(np.abs(b_omega_dps[s0 : e0 + 1, f_id])))
                mean_dps = d_deg / dur_t_phys
                mean_turn_kmh = float(spd_xy[s0 : e0 + 1].mean() * 3.6)

                # F3: Grounded-foot pre/post sampling (never read airborne swinging foot before step-down!)
                pre_grounded = np.flatnonzero((t >= t[s0] - 0.35) & (t <= t[s0] - 0.06) & active_mask & (sup_foot_all == f_id))
                post_grounded = np.flatnonzero((t >= t[e0] + 0.06) & (t <= t[e0] + 0.35) & active_mask & (sup_foot_all == f_id))
                pre_dir_idx = pre_grounded if len(pre_grounded) >= 2 else np.arange(s0, min(e0 + 1, s0 + 3))
                post_dir_idx = post_grounded if len(post_grounded) >= 2 else np.arange(max(s0, e0 - 2), e0 + 1)
                # Trajectory curvature can fall back to active_mask if skater stepped onto f_id immediately before turning
                pre_arc_idx = pre_grounded if len(pre_grounded) >= 3 else np.flatnonzero((t >= t[s0] - 0.35) & (t <= t[s0] - 0.06) & active_mask)
                post_arc_idx = post_grounded if len(post_grounded) >= 3 else np.flatnonzero((t >= t[e0] + 0.06) & (t <= t[e0] + 0.35) & active_mask)

                in_edge, in_fb, in_oi, lean_in, _ = _edge_context(pre_dir_idx, f_id)
                out_edge, out_fb, out_oi, lean_out, _ = _edge_context(post_dir_idx, f_id)
                k_in = float(np.median(kappa[pre_arc_idx])) if len(pre_arc_idx) >= 3 else 0.0
                k_out = float(np.median(kappa[post_arc_idx])) if len(post_arc_idx) >= 3 else 0.0
                # If pre_grounded was empty (step-into-turn), use arc fused lean for curve sign
                if len(pre_grounded) < 2 and len(pre_arc_idx) >= 3:
                    lean_in = float(np.median(fused_lean[pre_arc_idx]))
                if len(post_grounded) < 2 and len(post_arc_idx) >= 3:
                    lean_out = float(np.median(fused_lean[post_arc_idx]))
                # Refresh O/I with refined arc lean
                s_foot_f = 1.0 if f_id == 0 else -1.0
                if in_fb in ("F", "B"):
                    in_oi = "f" if abs(lean_in) < 5.0 else ("O" if (s_foot_f * (1.0 if in_fb == "F" else -1.0) * lean_in) > 0.0 else "I")
                    in_edge = f"{'L' if f_id == 0 else 'R'}{in_fb}{in_oi}"
                if out_fb in ("F", "B"):
                    out_oi = "f" if abs(lean_out) < 5.0 else ("O" if (s_foot_f * (1.0 if out_fb == "F" else -1.0) * lean_out) > 0.0 else "I")
                    out_edge = f"{'L' if f_id == 0 else 'R'}{out_fb}{out_oi}"

                fb_flip = (in_fb in ("F", "B")) and (out_fb in ("F", "B")) and (in_fb != out_fb)
                c_in = 1 if (lean_in >= 5.0 or k_in >= 0.05) else (-1 if (lean_in <= -5.0 or k_in <= -0.05) else 0)
                c_out = 1 if (lean_out >= 5.0 or k_out >= 0.05) else (-1 if (lean_out <= -5.0 or k_out <= -0.05) else 0)
                curve_chg = bool(c_in != 0 and c_out != 0 and c_in != c_out)
                # F1: True ISU edge change (O<->I): on F<->B turn, C-curve changes edge & S-curve preserves edge!
                if in_oi in ("O", "I") and out_oi in ("O", "I"):
                    edge_chg = bool(in_oi != out_oi)
                else:
                    edge_chg = bool(fb_flip and (not curve_chg) and c_in != 0 and c_out != 0)

                # F1 + F4: Geometric one-foot turn candidates
                is_low_exit_or_choreo = bool(
                    (post_spin_exit_mask[i_mid] and mean_turn_kmh < 6.5)
                    or (mean_turn_kmh < 4.5 and disp_t < 0.65 and d_deg >= 260.0)
                    or (t_mid < 3.0 and mean_turn_kmh < 5.0 and d_deg >= 260.0)
                )
                is_difficult_isu = False
                if is_low_exit_or_choreo:
                    kind = "multi_turn_or_pivot"
                    t_tier = "T3"
                elif d_deg >= 720.0 and peak_dps >= 650.0 and mean_dps >= 420.0 and mean_turn_kmh >= 5.0 and disp_t >= 0.75:
                    kind = "twizzle"
                    t_tier = "T2"
                    is_difficult_isu = True
                elif d_deg >= 300.0:
                    same_fb_loop = (in_fb in ("F", "B")) and (in_fb == out_fb)
                    same_nonflat_oi = (in_oi in ("O", "I")) and (in_oi == out_oi)
                    same_curve_rot = (c_in != 0) and (c_in == c_out) and ((np.sign(signed_deg) * c_in) > 0)
                    peak_k_loop = float(np.max(np.abs(kappa[s0 : e0 + 1]))) if e0 >= s0 else 0.0
                    min_v_loop = float(np.min(spd_xy[s0 : e0 + 1])) if e0 >= s0 else 0.0
                    edge_v_loop = max(float(spd_xy[s0]), float(spd_xy[e0]), 1e-3)
                    has_loop_cusp = (peak_k_loop >= 0.14) or (min_v_loop <= 0.92 * edge_v_loop)
                    if (
                        d_deg <= 520.0
                        and mean_turn_kmh >= 3.6
                        and disp_t >= 0.35
                        and same_fb_loop
                        and same_nonflat_oi
                        and same_curve_rot
                        and has_loop_cusp
                    ):
                        kind = "loop"
                        t_tier = "T2"
                        is_difficult_isu = True
                    elif mean_turn_kmh >= 4.2 and disp_t >= 0.40:
                        kind = "multi_turn_or_slow_twizzle"
                        t_tier = "T3"
                    else:
                        kind = "multi_turn_or_pivot"
                        t_tier = "T3"
                elif fb_flip and c_in != 0 and c_out != 0:
                    with_in = (np.sign(signed_deg) * c_in) > 0
                    if c_in == c_out:
                        # C-curve (edge changes O<->I): Three-turn vs Bracket
                        kind = "three_turn" if with_in else "bracket"
                        is_difficult_isu = (kind == "bracket")
                    else:
                        # S-curve (edge preserved O->O or I->I): Rocker vs Counter
                        kind = "rocker" if with_in else "counter"
                        is_difficult_isu = True
                    t_tier = "T2"
                elif fb_flip and c_in != 0:
                    with_in = (np.sign(signed_deg) * c_in) > 0
                    kind = "three_turn" if with_in else "bracket"
                    is_difficult_isu = (kind == "bracket")
                    t_tier = "T3"  # exit arc too flat/short to separate C-curve vs S-curve reliably
                else:
                    kind = "unclassified_turn"
                    t_tier = "T3"

                ev_dict = {
                    "frame": int(i_mid),
                    "t_prog_s": round(t_mid, 2),
                    "foot": "L" if f_id == 0 else "R",
                    "foot_mode": "one_foot",
                    "duration_s": round(dur_t, 2),
                    "turn_deg": round(d_deg, 0),
                    "direction": "CCW" if signed_deg > 0 else "CW",
                    "peak_dps": round(peak_dps, 0),
                    "mean_dps": round(mean_dps, 0),
                    "speed_kmh": round(mean_turn_kmh, 1),
                    "xy_m": [round(float(be[i_mid, f_id, 1, 0]), 2), round(float(be[i_mid, f_id, 1, 1]), 2)],
                    "entry_edge": in_edge,
                    "exit_edge": out_edge,
                    "kind": kind,
                    "is_difficult_isu": is_difficult_isu,
                    "edge_change_detected": edge_chg,
                    "curve_change_detected": curve_chg,
                    "tier": t_tier,
                }
                raw_turn_spans.append((s0, e0, f_id, ev_dict))

    # F2: Foot-change turns (Mohawk / Choctaw / flat step-turn) via L<->R support transfer + F<->B flip + pelvis turn
    one_foot_ts = [item[3]["t_prog_s"] for item in raw_turn_spans]
    foot_change_candidates: list[tuple[float, dict[str, Any]]] = []
    # Find support-foot transitions (L->R or R->L) outside spins & jumps
    sf_change_idx = np.flatnonzero(sup_foot_all[1:] != sup_foot_all[:-1]) + 1
    for k_sw in sf_change_idx:
        if not (active_mask[k_sw] and (not jump_guard_mask[k_sw]) and (not spin_guard_mask[k_sw])):
            continue
        t_sw = float(t[k_sw])
        t_sw_prog = t_sw - t0
        if t_sw_prog < 1.5 or t_sw_prog > total_dur_s - 1.2:
            continue
        if any(abs(ot - t_sw_prog) < 0.35 for ot in one_foot_ts):
            continue
        f_pre = int(sup_foot_all[k_sw - 1])
        f_post = int(sup_foot_all[k_sw])
        pre_fc = np.flatnonzero((t >= t_sw - 0.38) & (t <= t_sw - 0.10) & active_mask & (sup_foot_all == f_pre))
        post_fc = np.flatnonzero((t >= t_sw + 0.10) & (t <= t_sw + 0.38) & active_mask & (sup_foot_all == f_post))
        if len(pre_fc) < 3 or len(post_fc) < 3:
            continue
        dot_pre = float(np.median((b_fwd_xy_u[pre_fc, f_pre] * v_xy_u[pre_fc]).sum(axis=-1)))
        dot_post = float(np.median((b_fwd_xy_u[post_fc, f_post] * v_xy_u[post_fc]).sum(axis=-1)))
        # Must clearly flip forward <-> backward (excludes forward crossovers & regular strokes!)
        if abs(dot_pre) < 0.40 or abs(dot_post) < 0.40 or (dot_pre * dot_post) >= 0.0:
            continue
        w_fc = np.flatnonzero((t >= t_sw - 0.36) & (t <= t_sw + 0.36))
        if len(w_fc) < 5:
            continue
        d_hip_fc = float(np.degrees(hip_yaw_sm[w_fc[-1]] - hip_yaw_sm[w_fc[0]]))
        pk_hip_fc = float(np.max(np.abs(hip_omega_dps[w_fc])))
        spd_fc = float(spd_xy[w_fc].mean() * 3.6)
        if abs(d_hip_fc) < 95.0 or pk_hip_fc < 150.0 or spd_fc < 4.0:
            continue
        in_e_fc, _, in_oi_fc, lean_in_fc, _ = _edge_context(pre_fc, f_pre)
        out_e_fc, _, out_oi_fc, lean_out_fc, _ = _edge_context(post_fc, f_post)
        if in_oi_fc in ("O", "I") and out_oi_fc in ("O", "I"):
            if in_oi_fc == out_oi_fc:
                fc_kind = "mohawk"
                fc_edge_chg = False
                fc_diff = False
            else:
                fc_kind = "choctaw"
                fc_edge_chg = True
                fc_diff = True
            fc_tier = "T2"
        else:
            fc_kind = "step_turn_flat"
            fc_edge_chg = False
            fc_diff = False
            fc_tier = "T3"
        fc_curve_chg = bool(abs(lean_in_fc) >= 5.0 and abs(lean_out_fc) >= 5.0 and np.sign(lean_in_fc) != np.sign(lean_out_fc))
        fc_ev = {
            "frame": int(k_sw),
            "t_prog_s": round(t_sw_prog, 2),
            "foot": f"{'L' if f_pre == 0 else 'R'}→{'L' if f_post == 0 else 'R'}",
            "foot_mode": "foot_change",
            "duration_s": round(float(t[w_fc[-1]] - t[w_fc[0]]), 2),
            "turn_deg": round(abs(d_hip_fc), 0),
            "direction": "CCW" if d_hip_fc > 0 else "CW",
            "peak_dps": round(pk_hip_fc, 0),
            "mean_dps": round(abs(d_hip_fc) / max(float(t[w_fc[-1]] - t[w_fc[0]]), 1e-4), 0),
            "speed_kmh": round(spd_fc, 1),
            "xy_m": [round(float(com[k_sw, 0]), 2), round(float(com[k_sw, 1]), 2)],
            "entry_edge": in_e_fc,
            "exit_edge": out_e_fc,
            "kind": fc_kind,
            "is_difficult_isu": fc_diff,
            "edge_change_detected": fc_edge_chg,
            "curve_change_detected": fc_curve_chg,
            "tier": fc_tier,
        }
        foot_change_candidates.append((pk_hip_fc, fc_ev))

    # Deduplicate foot-change turns within 0.45s (keeping strongest pelvis yaw rate)
    foot_change_events: list[dict[str, Any]] = []
    for _, fc_ev in sorted(foot_change_candidates, key=lambda x: -x[0]):
        if all(abs(fc_ev["t_prog_s"] - kept["t_prog_s"]) >= 0.45 for kept in foot_change_events):
            foot_change_events.append(fc_ev)
    foot_change_events.sort(key=lambda x: x["t_prog_s"])

    # Combine all turns sorted chronologically
    one_foot_spans_sorted = sorted(raw_turn_spans, key=lambda x: x[3]["t_prog_s"])
    turn_events: list[dict[str, Any]] = sorted(
        [x[3] for x in one_foot_spans_sorted] + foot_change_events,
        key=lambda x: x["t_prog_s"],
    )

    for ev in turn_events:
        ii = int(ev["frame"])
        ev["in_registered_step_sequence"] = any(a["range"][0] <= t[ii] <= a["range"][1]
                                                 for a in events.get("step_sequences", []))
        ev["review_only"] = True
        ev["tier"] = "T3"
        reliable = not (leg_unknown[ii] or los_depth_degraded[ii])
        if ev["foot_mode"] == "one_foot":
            reliable = reliable and one_foot_any[ii]
        ev["is_difficult_candidate"] = bool(ev.pop("is_difficult_isu") and reliable)

    # One-foot turn candidate clusters (3+ consecutive difficult one-foot candidates on the same foot without putting the other foot down)
    difficult_1f_kinds = {"rocker", "counter", "bracket", "loop", "twizzle"}
    one_foot_clusters: list[dict[str, Any]] = []
    diff_1f_items = [item for item in one_foot_spans_sorted if item[3]["kind"] in difficult_1f_kinds
                     and item[3]["is_difficult_candidate"] and item[3]["in_registered_step_sequence"]]
    ci_cl = 0
    while ci_cl < len(diff_1f_items):
        chain_cl = [diff_1f_items[ci_cl]]
        while ci_cl + 1 < len(diff_1f_items):
            nxt_item = diff_1f_items[ci_cl + 1]
            prev_s0, prev_e0, prev_f, prev_ev = chain_cl[-1]
            nxt_s0, nxt_e0, nxt_f, nxt_ev = nxt_item
            gap_s = float(t[nxt_s0] - t[prev_e0])
            if nxt_f != prev_f or gap_s > 3.5 or gap_s < -0.1:
                break
            other_f = 1 - prev_f
            # Verify the free foot did not step down to take support between prev_e0 and nxt_s0
            if nxt_s0 > prev_e0 + 1:
                mid_sl = slice(prev_e0 + 1, nxt_s0)
                other_sup_s = float(dt_node[mid_sl][sup_foot_all[mid_sl] == other_f].sum())
                if other_sup_s >= 0.12 or spin_mask[mid_sl].any() or flight_mask[mid_sl].any():
                    break
            chain_cl.append(nxt_item)
            ci_cl += 1
        if len(chain_cl) >= 3 and len({item[3]["kind"] for item in chain_cl}) >= 3:
            s_first = chain_cl[0][0]
            e_last = chain_cl[-1][1]
            seq_labels = [f"{it[3]['entry_edge']} {it[3]['kind']}" for it in chain_cl]
            distinct_types = sorted({it[3]["kind"] for it in chain_cl})
            one_foot_clusters.append({
                "foot": "L" if chain_cl[0][2] == 0 else "R",
                "frame_range": [int(s_first), int(e_last)],
                "t_prog_range": [round(float(t_prog[s_first]), 2), round(float(t_prog[e_last]), 2)],
                "duration_s": round(float(t[e_last] - t[s_first]), 2),
                "count": len(chain_cl),
                "distinct_types": distinct_types,
                "sequence": seq_labels,
                "mean_kmh": round(float(spd_xy[s_first : e_last + 1].mean() * 3.6), 1),
            })
        ci_cl += 1

    turn_counts = {
        "twizzle": sum(1 for x in turn_events if x["kind"] == "twizzle"),
        "loop": sum(1 for x in turn_events if x["kind"] == "loop"),
        "rocker": sum(1 for x in turn_events if x["kind"] == "rocker"),
        "counter": sum(1 for x in turn_events if x["kind"] == "counter"),
        "bracket": sum(1 for x in turn_events if x["kind"] == "bracket"),
        "three_turn": sum(1 for x in turn_events if x["kind"] == "three_turn"),
        "choctaw": sum(1 for x in turn_events if x["kind"] == "choctaw"),
        "mohawk": sum(1 for x in turn_events if x["kind"] == "mohawk"),
        "step_turn_flat": sum(1 for x in turn_events if x["kind"] == "step_turn_flat"),
        "multi_turn_or_slow_twizzle": sum(1 for x in turn_events if x["kind"] == "multi_turn_or_slow_twizzle"),
        "multi_turn_or_pivot": sum(1 for x in turn_events if x["kind"] == "multi_turn_or_pivot"),
        "unclassified_turn": sum(1 for x in turn_events if x["kind"] == "unclassified_turn"),
    }
    difficult_turn_count = sum(1 for x in turn_events if x.get("is_difficult_candidate"))
    one_foot_turn_count = sum(1 for x in turn_events if x.get("foot_mode") == "one_foot")
    foot_change_turn_count = sum(1 for x in turn_events if x.get("foot_mode") == "foot_change")

    # ---- F5: Adaptive Density-Based Footwork-Zone & Spin-Buffer Aware Pacing ----
    # Prefer explicit step_sequences if registered; otherwise group non-pivot turns separated by <= 8.2s
    # without crossing any spin or scored jump, so full 28-42s StSq sequences are never split mid-sequence.
    scored_jump_mask = np.zeros(n, dtype=bool)
    for fl_s in events.get("flights", []):
        if _classify_flight(str(fl_s.get("name", ""))) == "scored_jump":
            scored_jump_mask |= (t >= float(fl_s["takeoff"][0]) - 0.15) & (t <= float(fl_s["landing"][1]) + 0.15)

    fw_turn_ts = np.array(
        [x["t_prog_s"] for x in turn_events if x["kind"] != "multi_turn_or_pivot"],
        dtype=np.float64,
    )
    best_fw_cnt, best_fw_ta, best_fw_tb = 0, 0.0, 0.0
    reg_stsq = list(events.get("step_sequences", []))
    if reg_stsq:
        st0 = max(0.0, float(reg_stsq[0]["range"][0]) - t0)
        st1 = min(total_dur_s, float(reg_stsq[0]["range"][1]) - t0)
        if st1 > st0 + 5.0:
            best_fw_ta, best_fw_tb = st0, st1
            best_fw_cnt = int(((fw_turn_ts >= st0) & (fw_turn_ts <= st1)).sum())
    elif len(fw_turn_ts) >= 6 and total_dur_s >= 35.0:
        clusters_fw: list[list[float]] = [[float(fw_turn_ts[0])]]
        for tv in fw_turn_ts[1:]:
            tv_f = float(tv)
            prev_f = clusters_fw[-1][-1]
            # Split if inter-turn gap > 8.2s OR a spin or scored jump occurred in between
            m_between = (t_prog >= prev_f) & (t_prog <= tv_f)
            if (tv_f - prev_f) <= 8.2 and (not spin_mask[m_between].any()) and (not scored_jump_mask[m_between].any()):
                clusters_fw[-1].append(tv_f)
            else:
                clusters_fw.append([tv_f])
        for cl_ts in clusters_fw:
            ta_c = max(0.0, cl_ts[0] - 0.6)
            tb_c = min(total_dur_s, cl_ts[-1] + 0.6)
            dur_c = tb_c - ta_c
            # If a huge cluster exceeds 46s, trim to its densest 38s sub-window
            if dur_c > 46.0:
                sub_best_n, sub_ta = 0, ta_c
                cl_arr = np.asarray(cl_ts, dtype=np.float64)
                for ta_s in np.arange(ta_c, tb_c - 38.0 + 0.5, 1.0):
                    cn_s = int(((cl_arr >= ta_s) & (cl_arr <= ta_s + 38.0)).sum())
                    if cn_s > sub_best_n:
                        sub_best_n, sub_ta = cn_s, float(ta_s)
                ta_c, tb_c = sub_ta, min(total_dur_s, sub_ta + 38.0)
                cnt_c = sub_best_n
            else:
                cnt_c = len(cl_ts)
            if cnt_c >= 6 and (tb_c - ta_c) >= 10.0 and cnt_c > best_fw_cnt:
                best_fw_cnt, best_fw_ta, best_fw_tb = cnt_c, ta_c, tb_c
    dense_fw_mask = (
        (t_prog >= best_fw_ta) & (t_prog <= best_fw_tb)
        if best_fw_cnt >= 6
        else np.zeros(n, dtype=bool)
    )

    def _masked_window_kmh(mask: np.ndarray, ta: float, tb_: float) -> tuple[float, float]:
        wm = mask & (t_prog >= ta) & (t_prog <= tb_)
        we = mask[:-1] & mask[1:] & (t_prog[:-1] >= ta) & (t_prog[1:] <= tb_)
        wt_phys = float(dt_arr[we].sum())
        wt_pts = float(dt_pts_node[wm].sum())
        wd = float(ds_all[we].sum())
        return (round(wd / max(wt_phys, 1e-6) * 3.6, 2) if wt_phys > 0.2 else 0.0, round(wt_pts, 2))

    excl_spin_io_mask = active_mask & (~spin_io_mask)
    open_ice_mask = active_mask & (~spin_io_mask) & (~dense_fw_mask)
    sio_1, sio_1_t = _masked_window_kmh(excl_spin_io_mask, 0.0, mid_t)
    sio_2, sio_2_t = _masked_window_kmh(excl_spin_io_mask, mid_t, total_dur_s + 0.01)
    oi_1, oi_1_t = _masked_window_kmh(open_ice_mask, 0.0, mid_t)
    oi_2, oi_2_t = _masked_window_kmh(open_ice_mask, mid_t, total_dur_s + 0.01)
    fw_zone_kmh, fw_zone_t = _masked_window_kmh(active_mask, best_fw_ta, best_fw_tb) if best_fw_cnt >= 6 else (0.0, 0.0)
    # S5: Compute cruising P75 on open_ice_mask (matching open_ice_halves_kmh so dense footwork never pulls P75 below open-ice mean)
    oi_h1 = open_ice_mask & (t_prog < mid_t)
    oi_h2 = open_ice_mask & (t_prog >= mid_t)
    p75_1 = round(float(np.percentile(spd_xy[oi_h1] * 3.6, 75)), 1) if oi_h1.any() else 0.0
    p75_2 = round(float(np.percentile(spd_xy[oi_h2] * 3.6, 75)), 1) if oi_h2.any() else 0.0

    # ---- Exact Turn Core Masks & E2/E3 Edgework Refinement ----
    one_foot_turn_core_mask = np.zeros(n, dtype=bool)
    turn_core_mask = np.zeros(n, dtype=bool)
    turn_wide_mask = np.zeros(n, dtype=bool)
    pad_1f_fr = max(int(round(0.06 / max(dt_med, 1e-6))), 2)
    for s_t, e_t, _, _ in one_foot_spans_sorted:
        one_foot_turn_core_mask[max(0, s_t - pad_1f_fr) : min(n, e_t + pad_1f_fr + 1)] = True
        turn_wide_mask |= (t >= t[s_t] - 0.35) & (t <= t[e_t] + 0.35)
    turn_core_mask |= one_foot_turn_core_mask
    for fc_ev in foot_change_events:
        t_fc_src = float(fc_ev["t_prog_s"]) + t0
        turn_core_mask |= (t >= t_fc_src - 0.14) & (t <= t_fc_src + 0.14)
        turn_wide_mask |= (t >= t_fc_src - 0.35) & (t <= t_fc_src + 0.35)

    # E2: Separate turn-transition frames from genuine shallow/flat gliding in four_edges_pct
    in_turn_unclass = moving_1f & (edge_code == 0) & (turn_core_mask | ((slip_deg >= 35.0) & turn_wide_mask))
    flat_unclass = moving_1f & (edge_code == 0) & (~in_turn_unclass)
    four_edges = {
        "FO": round(float(dt_node[moving_1f & (edge_code == 1)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "FI": round(float(dt_node[moving_1f & (edge_code == 2)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "BO": round(float(dt_node[moving_1f & (edge_code == 3)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "BI": round(float(dt_node[moving_1f & (edge_code == 4)].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "neutral_or_flat": round(float(dt_node[flat_unclass].sum() / max(m1_dt, 1e-6) * 100.0), 1),
        "in_turn_transition": round(float(dt_node[in_turn_unclass].sum() / max(m1_dt, 1e-6) * 100.0), 1),
    }
    m1_noturn = moving_1f & (~turn_core_mask)
    m1_nt_dt = float(dt_node[m1_noturn].sum())
    if m1_nt_dt > 0.2:
        non_turn_four_edges = {
            "FO": round(float(dt_node[m1_noturn & (edge_code == 1)].sum() / m1_nt_dt * 100.0), 1),
            "FI": round(float(dt_node[m1_noturn & (edge_code == 2)].sum() / m1_nt_dt * 100.0), 1),
            "BO": round(float(dt_node[m1_noturn & (edge_code == 3)].sum() / m1_nt_dt * 100.0), 1),
            "BI": round(float(dt_node[m1_noturn & (edge_code == 4)].sum() / m1_nt_dt * 100.0), 1),
            "neutral_or_flat": round(float(dt_node[m1_noturn & (edge_code == 0)].sum() / m1_nt_dt * 100.0), 1),
        }
    else:
        non_turn_four_edges = None

    # E3: Compute carving slip on non-turn single-foot gliding (and report honestly as T3)
    slip_eval_mask = m1_noturn if m1_noturn.any() else moving_1f
    slip_eval_dt = float(dt_node[slip_eval_mask].sum())
    carving_slip_p50 = round(float(np.median(slip_deg[slip_eval_mask])), 1) if slip_eval_mask.any() else None
    clean_carve_lt15 = round(
        float(dt_node[slip_eval_mask & (slip_deg < 15.0)].sum() / max(slip_eval_dt, 1e-6) * 100.0), 1
    )

    # ---- C1-C3: Geometric Crossover Ratio (T3) using exact turn_core_mask + blade-mid cross + same-F/B runs ----
    hip_lr_xy = joints[:, 1, :2] - joints[:, 2, :2]
    hip_u_xy = hip_lr_xy / np.maximum(np.linalg.norm(hip_lr_xy, axis=-1, keepdims=True), 1e-6)
    lat_sep_o = ((O_sk[:, 0, :2] - O_sk[:, 1, :2]) * hip_u_xy).sum(axis=-1)
    lat_sep_b = ((be[:, 0, 1, :2] - be[:, 1, 1, :2]) * hip_u_xy).sum(axis=-1)
    lat_sep_eff = np.minimum(lat_sep_o, lat_sep_b)
    free_z_low_sup = np.where(sup_foot_all == 0, z_low[:, 1], z_low[:, 0])

    spd_cr_min = np.where(dense_fw_mask, 4.0, 3.2)
    lean_cr_min = np.where(dense_fw_mask, 12.0, 9.0)
    crossed_pt = (
        glide_active
        & (~jump_guard_mask)
        & (~spin_guard_mask)
        & (~turn_core_mask)
        & (lat_sep_eff <= -0.035)
        & (spd_xy >= spd_cr_min)
        & (np.abs(fused_lean) >= lean_cr_min)
    )
    valid_cross: list[tuple[int, int, int, int]] = []  # (s, e, lean_sgn, fb_sgn)
    cd = np.diff(crossed_pt.astype(int), prepend=0, append=0)
    for s, e in zip(np.flatnonzero(cd == 1), np.flatnonzero(cd == -1) - 1):
        if float(t[e] - t[s]) < 0.08:
            continue
        # C2: During a real crossover cross-over/underpush, the crossing blade stays near the ice (rejects high-lifted/tucked free legs)
        if float(np.median(free_z_low_sup[s : e + 1])) > 0.16:
            continue
        w0 = max(0, int(np.searchsorted(t, t[s] - 0.50)))
        w1 = min(n - 1, int(np.searchsorted(t, t[e] + 0.50)))
        has_ft_swap = bool((sup_foot_all[w0 + 1 : w1 + 1] != sup_foot_all[w0:w1]).any()) if w1 > w0 else False
        lean_sgn = int(np.sign(np.median(fused_lean[s : e + 1])))
        fb_sgn = 1 if float(np.median(dot_bv[s : e + 1])) >= 0.0 else -1
        if has_ft_swap and lean_sgn != 0:
            valid_cross.append((int(s), int(e), lean_sgn, fb_sgn))

    crossover_mask = np.zeros(n, dtype=bool)
    core_cross_mask = np.zeros(n, dtype=bool)
    for s_c, e_c, _, _ in valid_cross:
        core_cross_mask[s_c : e_c + 1] = True
    multi_stroke_runs = 0
    ci = 0
    while ci < len(valid_cross):
        cj = ci
        # C3: Merge only same-direction (F/B) AND same-curve-sign strokes separated by <= 1.35 s
        while (
            cj + 1 < len(valid_cross)
            and (t[valid_cross[cj + 1][0]] - t[valid_cross[cj][1]]) <= 1.35
            and valid_cross[cj + 1][2] == valid_cross[ci][2]
            and valid_cross[cj + 1][3] == valid_cross[ci][3]
        ):
            cj += 1
        if cj > ci:
            multi_stroke_runs += 1
        s0 = max(0, int(np.searchsorted(t, t[valid_cross[ci][0]] - 0.22)))
        e0 = min(n - 1, int(np.searchsorted(t, t[valid_cross[cj][1]] + 0.22)))
        crossover_mask[s0 : e0 + 1] = True
        ci = cj + 1
    crossover_mask &= active_mask & (~flight_mask)
    core_cross_mask &= active_mask & (~flight_mask)
    crossover_pct = float(dt_node[crossover_mask].sum() / max(active_dur_s, 1e-6) * 100.0)
    core_cross_pct = float(dt_node[core_cross_mask].sum() / max(active_dur_s, 1e-6) * 100.0)
    crossover_strokes_count = len(valid_cross)
    forward_crossover_strokes = sum(1 for x in valid_cross if x[3] > 0)
    backward_crossover_strokes = sum(1 for x in valid_cross if x[3] < 0)
    crossover_mean_kmh = float(spd_xy[crossover_mask].mean() * 3.6) if crossover_mask.any() else None

    # ---- P1: Blade-Verified Propulsion Strokes (Debounced Foot Transfers + Same-Foot Power Surges) ----
    # 1) Debounce support-foot timeline (>= 0.18s contiguous dominance) for both stroke counting (A5) and jump setup (A6)
    raw_sup_runs: list[list[int]] = []
    rs_0 = 0
    for ri in range(1, n + 1):
        if ri == n or int(sup_foot_all[ri]) != int(sup_foot_all[rs_0]):
            raw_sup_runs.append([rs_0, ri - 1, int(sup_foot_all[rs_0])])
            rs_0 = ri
    deb_runs = [r[:] for r in raw_sup_runs]
    changed_deb = True
    while changed_deb and len(deb_runs) > 1:
        changed_deb = False
        nxt_runs: list[list[int]] = []
        idx_r = 0
        while idx_r < len(deb_runs):
            s_r, e_r, f_r = deb_runs[idx_r]
            dur_r = float(t[e_r] - t[s_r])
            has_elem_r = bool(flight_mask[s_r : e_r + 1].any() or spin_mask[s_r : e_r + 1].any())
            if dur_r < 0.22 and (not has_elem_r) and len(deb_runs) > 1:
                if nxt_runs:
                    nxt_runs[-1][1] = e_r
                    if idx_r + 1 < len(deb_runs) and deb_runs[idx_r + 1][2] == nxt_runs[-1][2]:
                        nxt_runs[-1][1] = deb_runs[idx_r + 1][1]
                        idx_r += 2
                        changed_deb = True
                        continue
                elif idx_r + 1 < len(deb_runs):
                    deb_runs[idx_r + 1][0] = s_r
                changed_deb = True
                idx_r += 1
                continue
            if nxt_runs and nxt_runs[-1][2] == f_r:
                nxt_runs[-1][1] = e_r
                changed_deb = True
            else:
                nxt_runs.append([s_r, e_r, f_r])
            idx_r += 1
        deb_runs = nxt_runs

    debounced_foot_switches_t: list[float] = [float(t[r[0]]) for r in deb_runs[1:]]
    valid_foot_stroke_indices: list[int] = []
    for rk_i in range(1, len(deb_runs)):
        prev_s, prev_e, _ = deb_runs[rk_i - 1]
        cur_s, cur_e, _ = deb_runs[rk_i]
        if not (speed_ok[cur_s] and active_mask[cur_s] and (not jump_guard_mask[cur_s]) and (not spin_guard_mask[cur_s]) and (not flight_mask[cur_s])):
            continue
        if float(spd_xy[cur_s]) < 1.40:
            continue
        if spin_mask[max(0, prev_e - 1) : min(n, cur_s + 2)].any() or flight_mask[max(0, prev_e - 1) : min(n, cur_s + 2)].any():
            continue
        prev_act_s = float(dt_node[prev_s : prev_e + 1][active_mask[prev_s : prev_e + 1] & (~flight_mask[prev_s : prev_e + 1])].sum())
        cur_act_s = float(dt_node[cur_s : cur_e + 1][active_mask[cur_s : cur_e + 1] & (~flight_mask[cur_s : cur_e + 1])].sum())
        if prev_act_s >= 0.22 and cur_act_s >= 0.22:
            valid_foot_stroke_indices.append(int(cur_s))

    # 2) High-power tangential acceleration surges (catches same-foot scooter/under-pushes and strong power strokes)
    a_tan = np.gradient(spd_xy, t_phys)
    spec_power = spd_xy * a_tan  # W/kg
    min_dist_frames = max(int(round(0.35 / dt_med)), 3)
    peaks, _ = find_peaks(a_tan, height=0.78, distance=min_dist_frames)
    accel_surge_indices: list[int] = []
    w_half_dv = int(round(0.25 / dt_med))
    w_half_sw = int(round(0.35 / dt_med))
    w_post_touch = max(int(round(0.12 / dt_med)), 2)
    for pk in peaks:
        if not active_mask[pk] or jump_guard_mask[pk] or spin_guard_mask[pk]:
            continue
        if not (a_tan[pk] >= 1.05 or (a_tan[pk] >= 0.78 and spec_power[pk] >= 4.2)):
            continue
        w0 = max(0, pk - w_half_dv)
        w1 = min(n - 1, pk + w_half_dv)
        if float(spd_xy[w1] - spd_xy[w0]) < 0.30 or float(spd_xy[w1]) < 1.8:
            continue
        ws0 = max(0, pk - w_half_sw)
        ws1 = min(n - 1, pk + w_half_sw)
        has_swap_pk = bool((sup_foot_all[ws0 + 1 : ws1 + 1] != sup_foot_all[ws0:ws1]).any()) if ws1 > ws0 else False
        free_pk = 1 - int(sup_foot_all[pk])
        wt1 = min(n, pk + w_post_touch)
        free_touch_push = bool(
            (not one_foot_turn_core_mask[pk])
            and (z_low[ws0:wt1, free_pk] <= 0.028).any()
            and (z_mid[ws0:wt1, free_pk] <= 0.045).any()
        )
        if has_swap_pk or free_touch_push:
            accel_surge_indices.append(int(pk))

    # Union of debounced active weight-transfer strokes and same-foot acceleration surges (>= 0.35 s apart)
    push_indices = list(valid_foot_stroke_indices)
    for pk in accel_surge_indices:
        if speed_ok[pk] and all(abs(float(t[pk] - t[sw_i])) >= 0.35 for sw_i in valid_foot_stroke_indices):
            push_indices.append(int(pk))
    push_indices.sort()
    pushes_count = len(push_indices)
    accel_surges_count = len(accel_surge_indices)
    crossover_pushes_count = sum(1 for pk in push_indices if crossover_mask[pk])
    pushes_per_100m = pushes_count / max(active_dist_m / 100.0, 1e-6)
    meters_per_push = active_dist_m / max(pushes_count, 1)

    # ---- P2: Strict Same-Foot Passive Free-Glide Deceleration (T3, strictly non-accelerating) ----
    push_near = np.zeros(n, dtype=bool)
    for pk in accel_surge_indices:
        push_near[max(0, pk - int(round(0.30 / dt_med))) : min(n, pk + int(round(0.32 / dt_med)))] = True
    sf_sw_frames = np.flatnonzero(sup_foot_all[1:] != sup_foot_all[:-1]) + 1
    sw_settle_fr = max(int(round(0.16 / dt_med)), 2)
    for sw_i in sf_sw_frames:
        push_near[max(0, sw_i - 2) : min(n, sw_i + sw_settle_fr)] = True
    decels: list[float] = []
    fg_total_dur_s = 0.0
    for f_id in (0, 1):
        fg_sf = (
            one_foot_any
            & (sup_foot_all == f_id)
            & (spd_xy >= 2.5)
            & (~push_near)
            & (~jump_guard_mask)
            & (~spin_io_mask)
            & (~turn_core_mask)
            & (~crossover_mask)
        )
        fg_d = np.diff(fg_sf.astype(int), prepend=0, append=0)
        for s, e in zip(np.flatnonzero(fg_d == 1), np.flatnonzero(fg_d == -1) - 1):
            dur_fg = float(t_phys[e] - t_phys[s])
            if dur_fg >= 0.70:
                seg_v = spd_xy[s : e + 1]
                slope = float(np.polyfit(t_phys[s : e + 1] - t_phys[s], seg_v, 1)[0])
                # Strictly exclude residual push/curve-exit net acceleration so deceleration is physically >= 0
                if -2.8 <= slope <= 0.0 and float(seg_v[-1] - seg_v[0]) <= 0.03:
                    decels.append(max(0.0, -slope))
                    fg_total_dur_s += dur_fg
    fg_segments_count = len(decels)
    free_glide_decel = float(np.median(decels)) if fg_segments_count >= 3 else None
    fg_iqr = [round(float(x), 2) for x in np.percentile(decels, [25, 75])] if fg_segments_count >= 3 else None

    # ---- P3: Clean Gliding Support Knee-Bend Pumping Range ----
    def _knee_flex_deg(hip_j: int, knee_j: int, ank_j: int) -> np.ndarray:
        v1 = joints[:, hip_j] - joints[:, knee_j]
        v2 = joints[:, ank_j] - joints[:, knee_j]
        cos_a = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-6)
        return 180.0 - np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    knee_flex_L = _knee_flex_deg(1, 4, 7)
    knee_flex_R = _knee_flex_deg(2, 5, 8)
    knee_sup = np.where(sup_foot_all == 0, knee_flex_L, knee_flex_R)
    knee_glide_mask = (
        glide_active
        & (~jump_guard_mask)
        & (~spin_guard_mask)
        & (np.minimum(joints[:, 4, 2], joints[:, 5, 2]) >= 0.18)
    )
    knee_eval_mask = knee_glide_mask if int(knee_glide_mask.sum()) >= 10 else glide_active
    knee_p10, knee_p90 = (
        (float(np.percentile(knee_sup[knee_eval_mask], 10)), float(np.percentile(knee_sup[knee_eval_mask], 90)))
        if knee_eval_mask.any()
        else (0.0, 0.0)
    )

    # ---- Jumps Analysis ----
    flights_raw = list(events.get("flights", []))
    flights_raw.sort(key=lambda fl: float(fl["takeoff"][0]))
    # Auto-group scored combinations: prioritize explicit `group` / `combo_group` metadata,
    # otherwise link consecutive scored jumps with landing->next takeoff <= 2.0 s (+1e-6 IEEE-754 tolerance) without intervening spins.
    combo_groups: list[str | None] = [None] * len(flights_raw)
    combo_pos: list[int] = [1] * len(flights_raw)
    combo_gap_prev_s: list[float | None] = [None] * len(flights_raw)
    k_c = 0
    while k_c < len(flights_raw):
        if _classify_flight(flights_raw[k_c]["name"]) != "scored_jump":
            k_c += 1
            continue
        chain = [k_c]
        grp_head = str(flights_raw[k_c].get("group") or flights_raw[k_c].get("combo_group") or "").strip()
        while chain[-1] + 1 < len(flights_raw):
            nxt = chain[-1] + 1
            if _classify_flight(flights_raw[nxt]["name"]) != "scored_jump":
                break
            grp_nxt = str(flights_raw[nxt].get("group") or flights_raw[nxt].get("combo_group") or "").strip()
            if grp_head and grp_nxt:
                if grp_head == grp_nxt:
                    chain.append(nxt)
                    continue
                break
            if (grp_head and not grp_nxt) or (grp_nxt and not grp_head):
                # If only one carries an explicit solo/combo group tag, still allow auto-link only if tag starts with combo prefix
                pass
            t_prev_end = float(flights_raw[chain[-1]]["landing"][1])
            t_nxt_start = float(flights_raw[nxt]["takeoff"][0])
            gap = t_nxt_start - t_prev_end
            m_inter = (t >= t_prev_end) & (t <= t_nxt_start)
            has_inter_spin = bool(spin_mask[m_inter].any()) if m_inter.any() else False
            if -1e-6 <= gap <= (2.0 + 1e-6) and (not has_inter_spin):
                chain.append(nxt)
            else:
                break
        if len(chain) >= 2:
            grp_name = str(
                flights_raw[chain[0]].get("group")
                or flights_raw[chain[0]].get("combo_group")
                or "+".join(str(flights_raw[c]["name"]) for c in chain)
            )
            for pos_i, c_idx in enumerate(chain):
                combo_groups[c_idx] = grp_name
                combo_pos[c_idx] = pos_i + 1
                if pos_i > 0:
                    prev_la_m = 0.5 * (float(flights_raw[chain[pos_i - 1]]["landing"][0]) + float(flights_raw[chain[pos_i - 1]]["landing"][1]))
                    cur_to_m = 0.5 * (float(flights_raw[c_idx]["takeoff"][0]) + float(flights_raw[c_idx]["takeoff"][1]))
                    combo_gap_prev_s[c_idx] = max(0.0, cur_to_m - prev_la_m)
        elif grp_head:
            combo_groups[k_c] = grp_head
        k_c = chain[-1] + 1

    # Track prior jump landings & spin exits so prep_telegraphing_time never spans across preceding elements
    prior_element_ends_t: list[float] = [float(sp_iv["source_range_s"][1]) for sp_iv in spin_intervals]
    # Lightly smoothed horizontal CoM speed (sigma=0.04s) for instantaneous pre-takeoff / single-blade landing flow (avoids post-landing push contamination)
    com_fast_xy = _smooth_phys(com[:, :2], 0.04)
    spd_fast_xy = _smooth_phys(np.linalg.norm(np.gradient(com_fast_xy, t_phys, axis=0), axis=-1), 0.04)

    jumps_out: list[dict[str, Any]] = []
    for idx_f, fl in enumerate(flights_raw):
        name = str(fl["name"])
        cat = _classify_flight(name)
        t0_a, t0_b = float(fl["takeoff"][0]), float(fl["takeoff"][1])
        t1_a, t1_b = float(fl["landing"][0]), float(fl["landing"][1])

        # A1: Sub-frame physical liftoff/touchdown crossing inside human-verified brackets (avoids 50fps argmin tie-down bias)
        t_to, to_subframe = _refine_flight_boundary_time(t, z_min, t0_a, t0_b, rising=True, z_thr=0.010)
        t_la, la_subframe = _refine_flight_boundary_time(t, z_min, t1_a, t1_b, rising=False, z_thr=0.010)
        t_to_phys = float(np.interp(t_to, t, t_phys))
        t_la_phys = float(np.interp(t_la, t, t_phys))
        T = t_la_phys - t_to_phys
        boundary_scenarios = {}
        for mm in (5, 10, 15, 20):
            a_to, ok_to = _refine_flight_boundary_time(t,z_min,t0_a,t0_b,rising=True,z_thr=mm/1000)
            a_la, ok_la = _refine_flight_boundary_time(t,z_min,t1_a,t1_b,rising=False,z_thr=mm/1000)
            boundary_scenarios[str(mm)] = round(a_la-a_to,4) if ok_to and ok_la else None
        near_flight = (t >= t0_a-.04) & (t <= t1_b+.04)
        review_reasons = [reason for reason,mask in (("image_step",stream_drops),
                          ("visibility",lower_inferred),("identity",suspect),("local_pose",review_mask))
                          if mask[near_flight].any()]
        if not (to_subframe and la_subframe):
            review_reasons.append("no_clear_crossing")
        if T <= 0.04:
            continue
        in_air = (t >= t_to + 0.004) & (t <= t_la - 0.004)
        if int(in_air.sum()) < 3:
            in_air = (t >= t0_b) & (t <= t1_a)
        if int(in_air.sum()) < 3:
            continue
        i_to = int(np.argmin(np.abs(t - t_to)))
        i_la = int(np.argmin(np.abs(t - t_la)))
        com_to = _interp_vec(t_to, t, com)
        com_la = _interp_vec(t_la, t, com)
        if combo_pos[idx_f] > 1 and jumps_out:
            prev_t_la_src = float(jumps_out[-1]["t_prog_landing_s"]) + t0
            combo_gap_prev_s[idx_f] = max(0.0, t_to - prev_t_la_src)

        # Ballistic fit on interior airborne CoM (strictly on physical elapsed clock t_phys!)
        t_air_phys_mean = float(t_phys[in_air].mean())
        t_rel_air = t_phys[in_air] - t_air_phys_mean
        com_air = com[in_air]
        ff = com_air - np.column_stack([np.zeros_like(t_rel_air), np.zeros_like(t_rel_air), -0.5 * GRAVITY_M_S2 * t_rel_air ** 2])
        A_b = np.column_stack([np.ones_like(t_rel_air), t_rel_air])
        coef_b, *_ = np.linalg.lstsq(A_b, ff, rcond=None)
        pred_b = A_b @ coef_b + np.column_stack([np.zeros_like(t_rel_air), np.zeros_like(t_rel_air), -0.5 * GRAVITY_M_S2 * t_rel_air ** 2])
        rms_mm = float(np.sqrt(np.mean(np.sum((com_air - pred_b) ** 2, axis=-1))) * 1000.0)

        # Fitted apex CoM rise above sub-frame takeoff/landing average CoM height
        z_apex_fit = float(coef_b[0, 2] + (coef_b[1, 2] ** 2) / (2.0 * GRAVITY_M_S2))
        h_com_rise_m = z_apex_fit - 0.5 * (float(com_to[2]) + float(com_la[2]))
        h_ballistic_m = 0.125 * GRAVITY_M_S2 * (T ** 2)
        dt_unc_base = max(dt_med, 0.5 * max(t0_b - t0_a, t1_b - t1_a))
        dt_unc = dt_med if (to_subframe and la_subframe) else dt_unc_base
        h_unc_cm = round((0.25 * GRAVITY_M_S2 * T * dt_unc) * 100.0 + rms_mm / 10.0, 1)
        blade_peak_cm = float(np.max(z_min[in_air]) * 100.0)

        # A6: Gate ballistic height/angle/G-force on ultra-short low hops where CoM does not follow a free-flight jump arc
        ballistic_valid = bool(cat == "scored_jump" or (T >= 0.20 and blade_peak_cm >= 5.0 and h_com_rise_m > 0.02))

        # Infer takeoff_foot / landing_foot early so landing-flow speed & pre-pick approach window are foot-aware
        raw_to_ft = fl.get("takeoff_foot")
        if raw_to_ft:
            takeoff_foot_resolved = "left" if str(raw_to_ft).lower().startswith("l") else "right"
        else:
            m_to_ft = (t >= t_to - 0.06) & (t <= t_to + 0.01)
            sl_to = np.flatnonzero(m_to_ft) if m_to_ft.any() else np.array([max(0, i_to - 1), i_to])
            takeoff_foot_resolved = "left" if float(np.min(z_low[sl_to, 0])) <= float(np.min(z_low[sl_to, 1])) else "right"
        raw_la_ft = fl.get("landing_foot")
        if raw_la_ft:
            land_foot_str = "left" if str(raw_la_ft).lower().startswith("l") else "right"
        else:
            m_la_ft = (t >= t_la - 0.01) & (t <= t_la + 0.08)
            sl_la = np.flatnonzero(m_la_ft) if m_la_ft.any() else np.array([i_la, min(n - 1, i_la + 1)])
            land_foot_str = "left" if float(np.median(z_low[sl_la, 0])) <= float(np.median(z_low[sl_la, 1])) else "right"
        land_f = 0 if land_foot_str.startswith("l") else 1
        prev_jump_la_t = (
            float(jumps_out[-1]["_fit_meta"]["t_la"])
            if (combo_pos[idx_f] > 1 and jumps_out)
            else float(t[0])
        )

        # Horizontal distance & takeoff elevation angle + A2/A3 camera-LOS & momentum-envelope uncertainty & tier
        d_vec = com_la[:2] - com_to[:2]
        dist_m = float(np.linalg.norm(d_vec))
        v_xy_air = float(np.linalg.norm(coef_b[1, :2]))
        v_air_kmh = v_xy_air * 3.6
        v_z_takeoff = float(coef_b[1, 2] + GRAVITY_M_S2 * (t_air_phys_mean - t_to_phys))
        takeoff_angle_deg = float(np.degrees(np.arctan2(max(v_z_takeoff, 0.0), max(v_xy_air, 1e-4))))

        # Entry & pure single-blade landing flow speeds (gated BEFORE free-foot touchdown/crossover push!)
        m_in = (t >= max(prev_jump_la_t + 0.05, t_to - 0.45)) & (t <= t_to - 0.12)
        if not m_in.any():
            m_in = (t >= t0_a - 0.45) & (t <= t0_a - 0.10)
        free_la_f = 1 - land_f
        cand_out = np.flatnonzero((t >= t_la + 0.05) & (t <= t_la + 0.32))
        out_keep: list[int] = []
        for ci_o in cand_out:
            if z_low[ci_o, free_la_f] < 0.022 or leg_unknown[ci_o] or not speed_ok[ci_o]:
                break
            out_keep.append(int(ci_o))
        # Always keep the continuous trajectory available. A window mean may
        # include a push or a foot switch and cannot replace a single-foot exit.
        approach_window = _round(float(spd_fast_xy[m_in].mean() * 3.6), 1) if m_in.any() else None
        landing_window = _round(float(spd_fast_xy[cand_out].mean() * 3.6), 1) if cand_out.size else None
        m_in &= speed_ok
        v_in_kmh = float(spd_fast_xy[m_in].mean() * 3.6) if m_in.sum() >= 3 else None
        if len(out_keep) >= 3:
            v_out_kmh: float | None = float(spd_fast_xy[out_keep].mean() * 3.6)
        else:
            v_out_kmh = None
        is_scored_jump = (cat == "scored_jump")
        exit_ratio = (
            (v_out_kmh / v_in_kmh * 100.0)
            if (is_scored_jump and v_in_kmh and v_out_kmh and v_in_kmh > 0.5)
            else None
        )

        dist_tier = "T1"
        takeoff_angle_tier = "T2"
        dist_unc_m = 0.12
        cam_dist_xy = 0.0
        cos_los = 0.0
        dist_los_extra: dict[str, Any] = {}
        dist_unc_basis = "假设起落时刻变化 10 ms 和尺度变化 3%，用于情景分析。"
        if camera_centers_m is not None:
            i_mid_fl = int(np.argmin(np.abs(t - 0.5 * (t_to + t_la))))
            cam_pos_fl = camera_centers_m[i_mid_fl]
            los_xy = 0.5 * (com_to[:2] + com_la[:2]) - cam_pos_fl[:2]
            cam_dist_xy = float(np.linalg.norm(los_xy))
            if cam_dist_xy > 1.0 and dist_m > 0.15:
                u_los_fl = los_xy / cam_dist_xy
                u_fl = d_vec / dist_m
                cos_los = float(np.clip(abs(np.dot(u_fl, u_los_fl)), 0.0, 1.0))
                fl_vs_los_deg = float(np.degrees(np.arccos(cos_los)))
                sigma_trans = float(np.sqrt((v_xy_air * min(dt_unc, 0.02) * 0.7) ** 2 + (0.03 * dist_m) ** 2 + 0.06 ** 2))
                cam_elev_tan = max(abs(float(cam_pos_fl[2])) / cam_dist_xy, 0.12)
                sigma_los = float(np.clip(0.0018 * cam_dist_xy / cam_elev_tan, 0.12, 0.60))
                dist_unc_m = round(float(np.sqrt((sigma_trans * np.sqrt(max(0.0, 1.0 - cos_los ** 2))) ** 2 + (sigma_los * cos_los) ** 2)), 2)
                dist_unc_m = max(dist_unc_m, 0.09)
                if cos_los >= 0.70 or dist_unc_m >= 0.20:
                    dist_tier = "T2"
                dist_los_extra = {
                    "flight_vs_los_deg": round(fl_vs_los_deg, 1),
                    "cam_distance_m": round(cam_dist_xy, 1),
                }
                dist_unc_basis = (
                    f"飞行方向与相机视线夹角 {round(fl_vs_los_deg, 1)}°（机距 {round(cam_dist_xy, 1)} m）："
                    f"合成计时、尺度与深度的经验量级 {dist_unc_m:.2f} m，仅作敏感性提示。"
                )
        los_depth_degraded_jump = bool(
            dist_unc_m >= 0.35
            or (camera_centers_m is not None and cam_dist_xy >= 42.0 and cos_los >= 0.45)
            or (
                ballistic_valid
                and is_scored_jump
                and (
                    takeoff_angle_deg >= 42.5
                    or (
                        v_in_kmh is not None
                        and v_out_kmh is not None
                        and (v_air_kmh < 0.78 * min(v_in_kmh, v_out_kmh) or v_air_kmh > 1.15 * max(v_in_kmh, v_out_kmh))
                    )
                )
            )
        )
        if los_depth_degraded_jump:
            dist_tier = "T3"
            takeoff_angle_tier = "T3"
            dist_unc_m = max(dist_unc_m, 0.38)
            dist_unc_basis += f" 远景/沿视线单目纵深对水平跨度敏感（空中水平均速 {round(v_air_kmh, 1)} km/h），降阶为 T3。"
        angle_unc_str = "对速度比、离冰时间与视线深度敏感" if ballistic_valid else "不适用"
        angle_unc_basis = (
            (
                f"在远景或沿视线的经验敏感性情景下，水平初速度分量存在透视压缩/拉伸敏感性，降阶为 T3。"
                if takeoff_angle_tier == "T3"
                else "依赖腾空段水平与竖直初速度比值，对绝对米制尺度不敏感。"
            )
            if ballistic_valid
            else "短促低幅衔接小跳不适用抛物线初速度仰角反演。"
        )

        # Pre-pick / pre-liftoff approach gliding foot & window (A1, also provides t_probe_end for A6 setup duration)
        parsed_jump = _parse_isu_jump(name)
        is_toe_jump = bool(parsed_jump is not None and parsed_jump[1].upper() in ("T", "F", "LZ"))
        m_pre_gl = (t >= max(prev_jump_la_t + 0.06, t_to - 0.44)) & (t <= t_to - 0.18)
        if int(m_pre_gl.sum()) < 3:
            m_pre_gl = (t >= t_to - 0.28) & (t <= t_to - 0.08)
        if m_pre_gl.any():
            glide_f = 0 if float(np.median(z_mid[m_pre_gl, 0])) <= float(np.median(z_mid[m_pre_gl, 1])) else 1
        else:
            glide_f = 0 if takeoff_foot_resolved.startswith("l") else 1
        pick_f = 1 - glide_f
        t_probe_end = t_to - 0.04
        if is_toe_jump:
            # Triple toe-pick vault contact lasts ~0.18-0.24s before liftoff; stop strictly before pick plant (<5.0 cm)
            cand_pk = np.flatnonzero((t >= max(prev_jump_la_t + 0.08, t_to - 0.36)) & (t <= t_to - 0.01))
            was_pick_up = False
            found_pick_plant = False
            for ci_p in cand_pk:
                if float(z_low[ci_p, pick_f]) > 0.050:
                    was_pick_up = True
                elif was_pick_up and float(z_low[ci_p, pick_f]) <= 0.045:
                    t_probe_end = min(float(t[ci_p]) - 0.02, t_to - 0.16)
                    found_pick_plant = True
                    break
            if not found_pick_plant:
                t_probe_end = min(t_probe_end, t_to - 0.23)
            t_probe_end = max(t_probe_end, prev_jump_la_t + 0.12)

        # A6: Pre-jump steady single-edge setup duration (bounded by turns, prior elements, crossovers, AND foot switches!)
        in_spin_hop = bool(cat != "scored_jump" and (spin_mask[i_to] or spin_mask[i_la]))
        if combo_pos[idx_f] > 1:
            prep_dur: float | None = None
            prep_extra: dict[str, Any] = {
                "applicable": False,
                "reason": "combo_subsequent_jump",
                "combo_position": combo_pos[idx_f],
                "combo_transition_s": _round(combo_gap_prev_s[idx_f], 2),
            }
            prep_unc_basis = f"连跳第 {combo_pos[idx_f]} 跳无独立助滑前奏；距前一跳落冰衔接 {_round(combo_gap_prev_s[idx_f], 2)} s。"
        elif in_spin_hop:
            prep_dur = None
            prep_extra = {"applicable": False, "reason": "in_spin_hop"}
            prep_unc_basis = "位于旋转内部的换足/衔接小跳，不适用跳跃长助滑时长口径。"
        else:
            t_setup_start = max(float(t[0]), t_to - 5.0)
            t_setup_cut = min(t_probe_end - 0.06, t_to - 0.22)
            prev_turns = [ev["t_prog_s"] + t0 for ev in turn_events if (ev["t_prog_s"] + t0) < t_to - 0.15]
            prev_elems = [te for te in prior_element_ends_t if te < t_to - 0.15]
            prev_swaps = [tsw for tsw in debounced_foot_switches_t if tsw < t_setup_cut]
            prev_cross = [float(t[e_c]) for _, e_c, _, _ in valid_cross if float(t[e_c]) < t_setup_cut]
            last_boundary = max([t_setup_start] + prev_turns + prev_elems + prev_swaps + prev_cross)
            prep_dur = float(max(0.0, min(t_to - last_boundary, 5.0)))
            prep_extra = {"applicable": True}
            prep_unc_basis = "自最近一次换足上刃、压步结束、单足转体或前序技术动作结束起算的起跳前连续单足稳态滑行时长。"

        # A1: Sub-frame interpolated in-air rotation & ±1 frame sensitivity
        hip_yaw_to = float(np.interp(t_to, t, hip_yaw))
        hip_yaw_la = float(np.interp(t_la, t, hip_yaw))
        sh_yaw_to = float(np.interp(t_to, t, sh_yaw))
        sh_yaw_la = float(np.interp(t_la, t, sh_yaw))
        air_rev_hip = abs(hip_yaw_la - hip_yaw_to) / (2.0 * np.pi)
        air_rev_sh = abs(sh_yaw_la - sh_yaw_to) / (2.0 * np.pi)
        t_to_in = min(t_to + dt_med, t_la)
        t_la_in = max(t_la - dt_med, t_to)
        t_to_out = max(t_to - dt_med, float(t[0]))
        t_la_out = min(t_la + dt_med, float(t[-1]))
        rev_lo = abs(float(np.interp(t_la_in, t, hip_yaw)) - float(np.interp(t_to_in, t, hip_yaw))) / (2.0 * np.pi)
        rev_hi = abs(float(np.interp(t_la_out, t, hip_yaw)) - float(np.interp(t_to_out, t, hip_yaw))) / (2.0 * np.pi)
        peak_rps = float(np.max(np.abs(omega_hip_rps[in_air])))
        mean_rps = air_rev_hip / max(T, 1e-6)
        nom_revs = _nominal_jump_revolutions(name)
        implied_on_ice = (nom_revs - air_rev_hip) if nom_revs is not None else None

        # B3 / A5: Moment of inertia compression (including [-0.14s, t_to] takeoff windup) & first-threshold time to tight air
        t_air_arr = t_phys[in_air]
        I_air = I_zz[in_air]
        i_min_rel = int(np.argmin(I_air))
        I_min = float(I_air[i_min_rel])
        I_to_val = float(np.interp(t_to, t, I_zz))
        I_start = max(I_to_val, float(I_air[0]))
        m_i_pre = (t >= max(prev_jump_la_t + 0.15, float(t[0]), t_to - 0.14)) & (t <= t_la - 0.004)
        I_pre_max = float(I_zz[m_i_pre].max()) if m_i_pre.any() else I_to_val
        I_comp = max(I_to_val, I_pre_max, float(I_air.max())) / max(I_min, 1e-5)
        t_imin_ms = float(max(0.0, (t_air_arr[i_min_rel] - t_to_phys) * 1000.0))
        if I_start > I_min * 1.15:
            I_thr = max(I_min + 0.20 * (I_start - I_min), 1.15 * I_min)
            hit_idx = np.flatnonzero(I_air <= I_thr)
            if len(hit_idx) > 0:
                k_hit = int(hit_idx[0])
                if k_hit == 0:
                    t_tight = float(t_air_arr[0])
                else:
                    ia_prev, ia_cur = float(I_air[k_hit - 1]), float(I_air[k_hit])
                    frac = (ia_prev - I_thr) / max(ia_prev - ia_cur, 1e-9)
                    t_tight = float(t_air_arr[k_hit - 1] + np.clip(frac, 0.0, 1.0) * (t_air_arr[k_hit] - t_air_arr[k_hit - 1]))
                t_tight_ms = float(max(0.0, (t_tight - t_to_phys) * 1000.0))
            else:
                t_tight_ms = t_imin_ms
        else:
            t_tight_ms = t_imin_ms

        # Air axis tilt (trunk vector vs vertical)
        trunk_air = joints[in_air, 9] - joints[in_air, 0]
        tilt_air = np.degrees(np.arccos(np.clip(trunk_air[:, 2] / np.maximum(np.linalg.norm(trunk_air, axis=-1), 1e-6), -1.0, 1.0)))

        # Takeoff X-factor (peak |hip_yaw - sh_yaw| in [-0.25s, 0.05s] around takeoff)
        m_xf = (t >= t_to - 0.25) & (t <= t_to + 0.05)
        xf_deg = float(np.max(np.abs(np.degrees((sh_yaw[m_xf] - hip_yaw[m_xf] + np.pi) % (2.0 * np.pi) - np.pi)))) if m_xf.any() else 0.0

        m_cush = (t >= t_la) & (t <= min(t[-1], t_la + 0.35))
        if ballistic_valid and m_cush.sum() >= 3:
            c_idx = np.flatnonzero(m_cush)
            com_z_cush = com[c_idx, 2]
            dz_cush_raw = float(com_la[2] - com_z_cush.min())
            kf_land = knee_flex_L if land_f == 0 else knee_flex_R
            kf_la = float(np.interp(t_la, t, kf_land))
            knee_cush_deg = float(max(0.0, kf_land[c_idx].max() - kf_la))
            if dz_cush_raw >= 0.035:
                v_z_land = float(np.sqrt(2.0 * GRAVITY_M_S2 * max(h_com_rise_m, 0.02)))
                equiv_g = float(1.0 + (v_z_land ** 2) / (2.0 * GRAVITY_M_S2 * dz_cush_raw))
            else:
                equiv_g = None
            dz_cush = max(dz_cush_raw, 0.0)
        else:
            dz_cush, equiv_g, knee_cush_deg = 0.0, None, None

        # Profile arrays (takeoff - 0.30s to landing + 0.40s) for visualization + T4 boundary probes
        m_prof = (t >= t_to - 0.30) & (t <= t_la + 0.40)
        p_idx = np.flatnonzero(m_prof)
        d_dir = d_vec / max(dist_m, 1e-6)
        s_horiz = (com[p_idx, :2] - com_to[:2]) @ d_dir
        t_prof_rel = t_phys[p_idx] - t_to_phys
        ballistic_z_prof = coef_b[0, 2] + coef_b[1, 2] * (t_phys[p_idx] - t_air_phys_mean) - 0.5 * GRAVITY_M_S2 * (t_phys[p_idx] - t_air_phys_mean) ** 2

        # A1: T4 Probe 1 — pre-pick / pre-liftoff approach edge roll in blade-local lateral coordinates
        # (s_foot * roll_toward_blade_left: outside +, inside -, invariant under forward/backward & 90 deg takeoff pivot!)
        z_min_glide = z_low[:, glide_f]
        cand_pr = np.flatnonzero((t >= max(prev_jump_la_t + 0.05, t_probe_end - 0.26)) & (t <= t_probe_end))
        if len(cand_pr) < 3:
            cand_pr = np.flatnonzero((t >= t_to - 0.26) & (t <= t_to - 0.04))
        # Take the last contiguous grounded approach run ending at t_probe_end
        pr_keep_rev: list[int] = []
        for ci in reversed(cand_pr):
            if float(z_min_glide[ci]) < 0.028:
                pr_keep_rev.append(int(ci))
            elif pr_keep_rev:
                break
        pr_keep = list(reversed(pr_keep_rev)) if pr_keep_rev else [int(ci) for ci in cand_pr]
        pr_idx = np.asarray(pr_keep, dtype=np.int64)
        bu_gl = O_sk[pr_idx, glide_f] - be[pr_idx, glide_f, 1]
        bu_gl_u = bu_gl / np.maximum(np.linalg.norm(bu_gl, axis=-1, keepdims=True), 1e-6)
        bf_gl = b_fwd_3d[pr_idx, glide_f]
        bf_gl_u = bf_gl / np.maximum(np.linalg.norm(bf_gl, axis=-1, keepdims=True), 1e-6)
        bf_xy_gl = bf_gl[:, :2]
        bf_xy_gl_u = bf_xy_gl / np.maximum(np.linalg.norm(bf_xy_gl, axis=-1, keepdims=True), 1e-6)
        b_left_gl = np.column_stack([-bf_xy_gl_u[:, 1], bf_xy_gl_u[:, 0], np.zeros(len(pr_idx))])
        bp_gl = bu_gl_u - (bu_gl_u * bf_gl_u).sum(-1, keepdims=True) * bf_gl_u
        bp_gl /= np.maximum(np.linalg.norm(bp_gl, axis=-1, keepdims=True), 1e-6)
        s_foot_gl = 1.0 if glide_f == 0 else -1.0
        raw_roll_gl = s_foot_gl * np.degrees(np.arctan2((bp_gl * b_left_gl).sum(-1), np.maximum(bp_gl[:, 2], 0.20)))
        edge_seq = [round(float(np.clip(x, -45.0, 45.0)), 1) for x in raw_roll_gl]
        s_dir_gl = 1.0 if float(np.median((bf_xy_gl_u * v_xy_u[pr_idx]).sum(axis=-1))) >= 0.0 else -1.0
        probe_phase_zh = "点冰撑跳前" if is_toe_jump else "离冰前"
        takeoff_probe = {
            "gliding_foot": "left" if glide_f == 0 else "right",
            "glide_direction": "forward" if s_dir_gl > 0.0 else "backward",
            "edge_sign_convention": "outside_positive_inside_negative",
            "t_rel_to_s": [round(float(t[ci] - t_to), 3) for ci in pr_idx],
            "signed_edge_deg": edge_seq,
            "boot_lean_deg": edge_seq,
            "last_sample_before_takeoff_ms": round((t_to-t[pr_idx[-1]])*1000),
            "note_zh": f"进跳{probe_phase_zh}刀身横滚，正为外刃，负为内刃。相对过阈时间见 t_rel_to_s。只分析已取样区间。",
        }
        # A1: T4 Probe 2 — centered on physical touchdown t_la + exact sub-frame blade angle at t_la
        la_sl = slice(max(0, i_la - 2), min(n, i_la + 4))
        v_exit_dir = vel_sm[min(n - 1, i_la + 6), :2]
        v_exit_u = v_exit_dir / max(float(np.linalg.norm(v_exit_dir)), 1e-6)
        ideal_yaw = float(np.arctan2(-v_exit_u[1], -v_exit_u[0]))
        rel_yaw_la = np.degrees((b_yaw[la_sl, land_f] - ideal_yaw + np.pi) % (2.0 * np.pi) - np.pi)
        b_yaw_at_td = float(np.interp(t_la, t, b_yaw[:, land_f]))
        td_yaw_deg = float(np.degrees((b_yaw_at_td - ideal_yaw + np.pi) % (2.0 * np.pi) - np.pi))
        landing_probe = {
            "t_rel_land_s": [round(float(x - t_la), 3) for x in t[la_sl]],
            "blade_vs_exit_axis_deg": [round(float(x), 1) for x in rel_yaw_la],
            "touchdown_blade_vs_exit_deg": round(td_yaw_deg, 1),
            "single_frame_quantization_deg": round(float(np.max(abs(np.diff(np.degrees(np.unwrap(np.radians(rel_yaw_la))))))),1),
            "reference_frame": min(n-1, i_la+6),
            "note_zh": "以 10 mm 过阈为零点，比较刀向与约六帧后质心速度反向。列出序列最大相邻帧角差，不作 q/< 周数裁判判定。",
        }

        prior_element_ends_t.append(float(t_la))

        neutral_single = _neutral_single_jump_code(name) if cat == "scored_jump" else name
        j_title_zh, j_title_en = _jump_element_titles([neutral_single]) if cat == "scored_jump" else (name, name)
        seek_frame = max(0, int(np.searchsorted(t, t_to - 0.55)))
        airborne_prof_mask = [1 if (t_to - 0.006 <= float(t[pi]) <= t_la + 0.006) else 0 for pi in p_idx]
        ballistic_air_prof = [
            round(float(bz), 3) if (am == 1 and ballistic_valid) else None
            for am, bz in zip(airborne_prof_mask, ballistic_z_prof)
        ]

        j_obj = {
            "id": f"jump_{idx_f + 1}_{re.sub(r'[^A-Za-z0-9]+', '', name).lower() or 'flight'}",
            "name": name,
            "neutral_code": neutral_single,
            "title_zh": j_title_zh,
            "title_en": j_title_en,
            "category": cat,
            "ballistic_valid": ballistic_valid,
            "combo_group": _neutral_jump_code(combo_groups[idx_f]) if (combo_groups[idx_f] and cat == "scored_jump") else combo_groups[idx_f],
            "combo_position": combo_pos[idx_f] if combo_groups[idx_f] else None,
            "seek_frame": seek_frame,
            "takeoff_frame": int(i_to),
            "landing_frame": int(i_la),
            "t_prog_takeoff_s": round(t_to - t0, 2),
            "t_prog_landing_s": round(t_la - t0, 2),
            "takeoff_xy_m": [round(float(com_to[0]), 2), round(float(com_to[1]), 2)],
            "landing_xy_m": [round(float(com_la[0]), 2), round(float(com_la[1]), 2)],
            "source_takeoff_bracket_s": [round(t0_a, 2), round(t0_b, 2)],
            "source_landing_bracket_s": [round(t1_a, 2), round(t1_b, 2)],
            "takeoff_foot": takeoff_foot_resolved,
            "landing_foot": land_foot_str,
            "ballistic_rms_mm": round(rms_mm, 1),
            "quality_flags": review_reasons,
            "contact_geometry": contact_geometry,
            "threshold_sensitivity_s": boundary_scenarios,
            "source_takeoff_s": round(t_to,6),
            "source_landing_s": round(t_la,6),
            "metrics": {
                "flight_time": _metric(
                    round(T, 3), "s", "T3" if review_reasons else "T2",
                    uncertainty=f"5 / 10 / 15 / 20 mm 过阈情景（秒）{list(boundary_scenarios.values())}",
                    definition="以模型刀刃及刀齿最低点上穿和下穿 10 mm 的时差估计腾空时长。未找到过阈时使用登记窗估计，并标记复查。",
                    inputs_priors="原片 50 fps 起落核验区间 + 最低钢刃高度 1.0 cm 过阈亚帧插值。",
                    uncertainty_basis=f"由 50 fps 采样间隔与核验区间宽度（{round((t0_b - t0_a) * 1000)}/{round((t1_b - t1_a) * 1000)} ms）决定。",
                    upgrade_path="用原片独立读点复核过阈区间及遮挡。",
                ),
                "com_height_rise": _metric(
                    round(h_com_rise_m * 100.0, 1) if ballistic_valid else None, "cm", "T2",
                    uncertainty="受起落窗、质量分布、重力先验和条件尺度影响" if ballistic_valid else "不适用弹道模型",
                    definition="24 质量段合成质心在抛物线最高点相对亚帧起落均值高度的垂直净抬升（不受空中蜷腿虚高干扰）。",
                    inputs_priors="全身 SMPL-X 24 段质量模型 + 空中重力抛物线拟合。",
                    uncertainty_basis=(
                        f"本跳质心抛物线 3D RMS = {round(rms_mm, 1)} mm，等高起落参照 1/8 gT² = {round(h_ballistic_m * 100, 1)} cm。"
                        if ballistic_valid
                        else f"短促低幅衔接小跳（冰刀离冰峰仅 {round(blade_peak_cm, 1)} cm，3D RMS = {round(rms_mm, 1)} mm），不输出弹道高度。"
                    ),
                    upgrade_path="比较多种质量分布和边界条件，另用已知尺度作验证。",
                    extra={"theoretical_gT2_cm": round(h_ballistic_m * 100.0, 1), "lowest_blade_peak_cm": round(blade_peak_cm, 1)},
                ),
                "horizontal_distance": _metric(
                    round(dist_m, 2), "m", dist_tier,
                    uncertainty=f"经验误差模型尺度 {dist_unc_m:.2f} m，未校准覆盖率",
                    definition="起跳时刻至落冰时刻质心冰面投影的直线跨越距离。",
                    inputs_priors="冻结冰场标定相机下的质心水平坐标 + 相机光心视线夹角投影误差模型。",
                    uncertainty_basis=dist_unc_basis,
                    upgrade_path="用独立标定和同步机位复核沿视线分量。",
                    extra=dist_los_extra,
                ),
                "takeoff_angle_deg": _metric(
                    round(takeoff_angle_deg, 1) if ballistic_valid else None, "deg", takeoff_angle_tier,
                    uncertainty=angle_unc_str,
                    definition="起跳瞬间质心初速度向量相对冰面水平面的仰角 arctan(vz0 / vxy0)。",
                    inputs_priors="空中重力抛物线初速度反演。",
                    uncertainty_basis=angle_unc_basis,
                    upgrade_path="高速帧率与横切/双机位视角可收窄水平初速度分量与仰角区间。",
                ),
                "entry_exit_speed": _metric(
                    round(exit_ratio, 1) if exit_ratio is not None else None, "%", "T3" if review_reasons or exit_ratio is None else "T2",
                    uncertainty=f"落冰后有效采样 {len(out_keep)} 帧" if exit_ratio is not None else "可用单足滑出样本不足或不适用",
                    definition="落冰后 0.05–0.32 s 滑出均速与起跳前 0.45–0.12 s 进速之比。浮刀低于 22 mm 或样本不可判读即中断。需连续至少 3 帧。样本不足时另列对应时间窗的质心均速，可能含换脚或蹬冰，仅供参考。",
                    inputs_priors="轻度平滑（σ=0.04 s）质心水平速度曲线 + 浮足触冰门控。",
                    uncertainty_basis=(
                        "同一尺度的比值削弱比例影响，取样窗、触冰识别及速度平滑仍会改变结果。"
                        if is_scored_jump
                        else f"非计分编排跳跃/衔接跳入（进速 {_round(v_in_kmh, 1)} → 出速 {_round(v_out_kmh, 1)} km/h），落冰常伴随跨步推进或入转制动，不适用多周跳落冰保持率。"
                    ),
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={"entry_kmh": _round(v_in_kmh, 1), "exit_kmh": _round(v_out_kmh, 1), "air_xy_kmh": round(v_air_kmh, 1),
                           "approach_window_kmh": approach_window, "landing_window_kmh": landing_window,
                           "exit_qualified_frames": len(out_keep), "applicable": is_scored_jump},
                ),
                "prep_telegraphing_time": _metric(
                    round(prep_dur, 2) if prep_dur is not None else None, "s", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if prep_dur is not None else "不适用",
                    definition="起跳前自最近一次换足上刃、压步结束、单足转体或前序技术动作结束至离冰的连续单足稳态滑行时长（连跳非首跳及旋转内小跳不适用）。",
                    inputs_priors="消抖单足支撑切换 + 几何压步区间 + 单足急转事件轴 + 前序动作边界。",
                    uncertainty_basis=prep_unc_basis,
                    upgrade_path="结合完整步法/上肢衔接语义标注可精确定义创意进入。",
                    extra=prep_extra,
                ),
                "peak_rotational_speed": _metric(
                    round(peak_rps, 2), "rev/s", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="腾空期内骨盆绕世界铅垂轴的峰值转体角速度（每秒圈数）。",
                    inputs_priors="C2 连续李群姿态样条 + 空中角动量守恒软约束。",
                    uncertainty_basis=f"空中平均转速 {round(mean_rps, 2)} rev/s；50 fps 下每帧跨度约 {round(peak_rps * 360 * dt_med, 0)}°。",
                    upgrade_path="100+ fps 高速视频可显著提升瞬时转速峰值分辨率。",
                    extra={"mean_rps": round(mean_rps, 2)},
                ),
                "inertia_compression_ratio": _metric(
                    round(I_comp, 2) if is_scored_jump else None, "×", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if is_scored_jump else "不适用",
                    definition="多周计分跳跃自起跳展臂蓄力窗口（离冰前 0.14 s）至腾空结束期间，绕铅垂轴最大与最小质量归一化比转动惯量 k_zz² = I_zz / M（单位 m²）之比；非计分编排跳不适用此收紧比。",
                    inputs_priors="24 质量段 SMPL-X 骨架与双冰鞋质量归一化比惯量模型（k_zz² = I_zz / M）。",
                    uncertainty_basis=(
                        "受手臂/腿部收紧姿态的单目深度误差及标准体段质量分数近似影响。"
                        if is_scored_jump
                        else f"非多周计分跳跃（空中惯量极值比 {round(I_comp, 2)}× 反映劈叉/展体造型张开而非转体收紧）。"
                    ),
                    upgrade_path="多视角深度约束可提升收紧肢体半径精度。",
                    extra={
                        "applicable": is_scored_jump,
                        "time_to_tight_air_ms": round(t_tight_ms, 0) if is_scored_jump else None,
                        "time_to_min_inertia_ms": round(t_imin_ms, 0) if is_scored_jump else None,
                        "min_Izz_m2": round(I_min, 4),
                        "raw_max_to_min_Izz_ratio": round(I_comp, 2),
                    },
                ),
                "air_axis_tilt": _metric(
                    round(float(np.mean(tilt_air)), 1), "deg", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="腾空期内躯干中轴（骨盆至胸廓）相对世界铅垂线的平均倾角。",
                    inputs_priors="3D 骨架骨盆与胸廓关节位置。",
                    uncertainty_basis=f"本跳空中最大轴倾角 {round(float(np.max(tilt_air)), 1)}°。",
                    upgrade_path="多机位同步标定可消除单目纵向俯仰残余误差。",
                    extra={"max_deg": round(float(np.max(tilt_air)), 1)},
                ),
                "air_revolutions": _metric(
                    round(air_rev_hip, 2), "rev", "T3",
                    uncertainty=f"[{round(rev_lo, 2)}, {round(rev_hi, 2)}] rev (±1 帧)",
                    definition="在登记起落窗口内按刀具过阈时刻计算骨盆净转圈数，边界无法定位时标记回退。",
                    inputs_priors="连续 3D 骨盆偏航角解卷绕 + 亚帧起落边界。",
                    uncertainty_basis=f"仅变动 ±1 帧（20 ms）即波动 {round((rev_hi - rev_lo) * 360, 0)}°；同段肩轴净转为 {round(air_rev_sh, 2)} 圈。",
                    upgrade_path="更高帧率有助于缩小时窗，仍需验证边界和刀向。",
                    extra={
                        "shoulder_rev": round(air_rev_sh, 2),
                        "pm1_frame_band": [round(rev_lo, 2), round(rev_hi, 2)],
                        "nominal_rev": nom_revs,
                        "implied_on_ice_rev": _round(implied_on_ice, 2),
                    },
                ),
                "takeoff_x_factor_deg": _metric(
                    round(xf_deg, 1), "deg", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="起跳前 0.25 s 内胸廓与骨盆水平偏航角的最大反拧差（蓄力扭转幅度）。",
                    inputs_priors="3D 骨架肩线与髋线水平偏航角差。",
                    uncertainty_basis="受单目侧视/背视下躯干扭转遮挡与衣料轮廓影响。",
                    upgrade_path="双机位视角可显著降低躯干扭转深度歧义。",
                ),
                "landing_equiv_g_force": _metric(
                    _round(equiv_g, 1), "G", "T3",
                    uncertainty="未校准绝对误差，参见模型与窗口假设" if equiv_g is not None else "不适用",
                    definition="由落冰竖直速度与落冰后 0.35 s 内质心下沉缓冲全行程估算的做功平均等效过载 1 + vz²/(2gΔz)，表征屈膝吸收全过程的平均载荷（非 <15 ms 冰刀触冰瞬时测力台冲击尖峰 5–9 G）。",
                    inputs_priors="重力落地速度 + 质心下沉行程与支撑膝屈曲缓冲角。",
                    uncertainty_basis=(
                        f"模型估计落冰质心缓冲行程 {round(dz_cush * 100, 1)} cm，支撑膝屈曲增量 {_round(knee_cush_deg, 1)}°；为全行程做功均值而非瞬时冲击尖峰。"
                        if ballistic_valid
                        else "短促低幅衔接小跳不适用落冰等效冲击过载估算。"
                    ),
                    upgrade_path="需结合穿戴式 IMU 或冰面力学传感器方可测得真实瞬时峰值冲力。",
                    extra={"com_cushion_cm": round(dz_cush * 100.0, 1), "knee_cushion_deg": _round(knee_cush_deg, 1)},
                ),
            },
            "profile": {
                "t_rel_s": [round(float(x), 3) for x in t_prof_rel],
                "s_horiz_m": [round(float(x), 3) for x in s_horiz],
                "com_z_m": [round(float(x), 3) for x in com[p_idx, 2]],
                "ballistic_z_m": [round(float(x), 3) for x in ballistic_z_prof],
                "airborne_mask": airborne_prof_mask,
                "ballistic_air_z_m": ballistic_air_prof,
                "blade_min_z_m": [round(float(x), 3) for x in z_min[p_idx]],
                "omega_hip_rps": [round(float(x), 2) for x in np.abs(omega_hip_rps[p_idx])],
                "I_zz_m2": [round(float(x), 4) for x in I_zz[p_idx]],
                "takeoff_blade_roll_probe": takeoff_probe,
                "landing_yaw_probe": landing_probe,
            },
        }
        j_obj["_fit_meta"] = {
            "t_to": float(t_to),
            "t_la": float(t_la),
            "t_to_phys": float(t_to_phys),
            "t_la_phys": float(t_la_phys),
            "t_air_phys_mean": float(t_air_phys_mean),
            "coef_b_z": [float(coef_b[0, 2]), float(coef_b[1, 2])],
            "com_to_xy": [float(com_to[0]), float(com_to[1])],
            "com_la_xy": [float(com_la[0]), float(com_la[1])],
        }
        jumps_out.append(j_obj)

    # Build technical `jump_elements` (strictly `scored_jump` only; combinations merged into one single element)
    cum_arc_m = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(com[:, :2], axis=0), axis=-1))]
    scored_jumps = [j for j in jumps_out if j["category"] == "scored_jump"]
    jump_elements: list[dict[str, Any]] = []
    je_cursor = 0
    while je_cursor < len(scored_jumps):
        head_j = scored_jumps[je_cursor]
        grp_tag = head_j.get("combo_group")
        parts_j = [head_j]
        if grp_tag:
            while je_cursor + len(parts_j) < len(scored_jumps) and scored_jumps[je_cursor + len(parts_j)].get("combo_group") == grp_tag:
                parts_j.append(scored_jumps[je_cursor + len(parts_j)])
        je_cursor += len(parts_j)

        part_codes = [str(p["neutral_code"]) for p in parts_j]
        je_code = "+".join(part_codes)
        je_title_zh, je_title_en = _jump_element_titles(part_codes)
        is_combo_el = len(parts_j) >= 2

        fm_first = parts_j[0]["_fit_meta"]
        fm_last = parts_j[-1]["_fit_meta"]
        t_el_to = float(fm_first["t_to"])
        t_el_la = float(fm_last["t_la"])
        t_el_to_phys = float(fm_first["t_to_phys"])

        el_p_idx = np.flatnonzero((t >= t_el_to - 0.30) & (t <= t_el_la + 0.40))
        s_arc_0 = float(np.interp(t_el_to, t, cum_arc_m))
        el_s_arc = cum_arc_m[el_p_idx] - s_arc_0
        el_t_rel = t_phys[el_p_idx] - t_el_to_phys
        el_ballistic_air: list[float | None] = [None] * len(el_p_idx)
        arches_meta: list[dict[str, Any]] = []
        for pj in parts_j:
            pfm = pj["_fit_meta"]
            p_to, p_la = float(pfm["t_to"]), float(pfm["t_la"])
            p_to_ph, p_la_ph = float(pfm["t_to_phys"]), float(pfm["t_la_phys"])
            p_mean_ph = float(pfm["t_air_phys_mean"])
            c0z, c1z = float(pfm["coef_b_z"][0]), float(pfm["coef_b_z"][1])
            for k_ep, pi in enumerate(el_p_idx):
                if p_to - 0.006 <= float(t[pi]) <= p_la + 0.006:
                    dt_ph = float(t_phys[pi]) - p_mean_ph
                    el_ballistic_air[k_ep] = round(c0z + c1z * dt_ph - 0.5 * GRAVITY_M_S2 * (dt_ph ** 2), 3)
            arches_meta.append({
                "code": pj["neutral_code"],
                "t_rel_start_s": round(p_to_ph - t_el_to_phys, 3),
                "t_rel_end_s": round(p_la_ph - t_el_to_phys, 3),
                "s_arc_start_m": round(float(np.interp(p_to, t, cum_arc_m)) - s_arc_0, 3),
                "s_arc_end_m": round(float(np.interp(p_la, t, cum_arc_m)) - s_arc_0, 3),
            })

        v_entry = parts_j[0]["metrics"]["entry_exit_speed"].get("entry_kmh")
        v_exit = parts_j[-1]["metrics"]["entry_exit_speed"].get("exit_kmh")
        v_trans: float | None = None
        trans_dur_s: float | None = None
        trans_glide_m: float | None = None
        if is_combo_el:
            p0_la = float(parts_j[0]["_fit_meta"]["t_la"])
            p1_to = float(parts_j[1]["_fit_meta"]["t_to"])
            trans_dur_s = round(max(0.0, p1_to - p0_la), 2)
            trans_glide_m = round(max(0.0, float(np.interp(p1_to, t, cum_arc_m) - np.interp(p0_la, t, cum_arc_m))), 2)
            m_tr = (t >= p0_la + 0.06) & (t <= p1_to - 0.06)
            if not m_tr.any():
                m_tr = (t >= p0_la) & (t <= p1_to)
            v_trans = round(float(spd_xy[m_tr].mean() * 3.6), 1) if m_tr.any() else None

        ret_el_pct = (
            round(float(v_exit) / float(v_entry) * 100.0, 1)
            if (v_entry is not None and v_exit is not None and float(v_entry) > 0.5)
            else None
        )
        end_to_end_m = round(
            float(np.hypot(fm_last["com_la_xy"][0] - fm_first["com_to_xy"][0], fm_last["com_la_xy"][1] - fm_first["com_to_xy"][1])),
            2,
        )
        tot_air_t = round(sum(float(p["metrics"]["flight_time"]["value"] or 0.0) for p in parts_j), 3)
        tot_air_d = round(sum(float(p["metrics"]["horizontal_distance"]["value"] or 0.0) for p in parts_j), 2)
        tot_arc_d = round(max(0.0, float(np.interp(t_el_la, t, cum_arc_m) - np.interp(t_el_to, t, cum_arc_m))), 2)

        jump_elements.append({
            "id": f"je_{len(jump_elements) + 1}_{re.sub(r'[^A-Za-z0-9]+', '', je_code).lower()}",
            "code": je_code,
            "title_zh": je_title_zh,
            "title_en": je_title_en,
            "is_combo": is_combo_el,
            "part_ids": [p["id"] for p in parts_j],
            "part_codes": part_codes,
            "seek_frame": int(parts_j[0]["seek_frame"]),
            "takeoff_frame": int(parts_j[0]["takeoff_frame"]),
            "landing_frame": int(parts_j[-1]["landing_frame"]),
            "t_prog_start_s": parts_j[0]["t_prog_takeoff_s"],
            "t_prog_end_s": parts_j[-1]["t_prog_landing_s"],
            "takeoff_xy_m": parts_j[0]["takeoff_xy_m"],
            "landing_xy_m": parts_j[-1]["landing_xy_m"],
            "total_air_time_s": tot_air_t,
            "total_air_distance_m": tot_air_d,
            "total_arc_distance_m": tot_arc_d,
            "end_to_end_span_m": end_to_end_m,
            "transition_duration_s": trans_dur_s,
            "transition_glide_distance_m": trans_glide_m,
            "speed_chain_kmh": {
                "entry_kmh": v_entry,
                "approach_window_kmh": parts_j[0]["metrics"]["entry_exit_speed"]["approach_window_kmh"],
                "landing_window_kmh": parts_j[-1]["metrics"]["entry_exit_speed"]["landing_window_kmh"],
                "transition_kmh": v_trans,
                "exit_kmh": v_exit,
                "retention_pct": ret_el_pct,
            },
            "combo_profile": {
                "t_rel_s": [round(float(x), 3) for x in el_t_rel],
                "s_arc_m": [round(float(x), 3) for x in el_s_arc],
                "com_z_m": [round(float(x), 3) for x in com[el_p_idx, 2]],
                "ballistic_air_z_m": el_ballistic_air,
                "blade_min_z_m": [round(float(x), 3) for x in z_min[el_p_idx]],
                "omega_hip_rps": [round(float(x), 2) for x in np.abs(omega_hip_rps[el_p_idx])],
                "I_zz_m2": [round(float(x), 4) for x in I_zz[el_p_idx]],
                "arches": arches_meta,
            },
        })

    for j_clean in jumps_out:
        j_clean.pop("_fit_meta", None)

    # ---- Spins Analysis ----
    standing_glide_mask = (~flight_mask) & (~spin_mask) & (spd_xy >= 1.0)
    standing_com_z_m = (
        float(np.percentile(com[standing_glide_mask, 2] - z_min[standing_glide_mask], 85))
        if int(standing_glide_mask.sum()) >= 20
        else (0.55 * stature + 0.07)
    )
    reg_holds = list(events.get("spin_holds", []))
    spins_out: list[dict[str, Any]] = []
    for sp_i, sp in enumerate(spin_intervals):
        a, b = float(sp["source_range_s"][0]), float(sp["source_range_s"][1])
        m_sp = (t >= a) & (t <= b)
        if int(m_sp.sum()) < 20:
            continue
        revs_sp = abs(float(hip_yaw[m_sp][-1] - hip_yaw[m_sp][0])) / (2.0 * np.pi)
        dur_sp = float(t[m_sp][-1] - t[m_sp][0])
        dur_sp_phys = float(t_phys[m_sp][-1] - t_phys[m_sp][0])
        shoulder_revs = abs(float(sh_yaw[m_sp][-1]-sh_yaw[m_sp][0]))/(2*np.pi)
        core_phases = hip_yaw[m_sp & (t >= a+.1) & (t <= b-.1)]
        inner_revs = abs(float(core_phases[-1]-core_phases[0]))/(2*np.pi) if len(core_phases) else 0.
        spin_risk = bool((leg_unknown[m_sp] | stream_drops[m_sp]).any())
        rps_sp = np.abs(omega_spin_rps[m_sp])
        sustained_1p2_revs = float(np.sum(rps_sp[rps_sp >= 1.2] * dt_phys_node[m_sp][rps_sp >= 1.2]))

        # Match registered spin_holds within this spin range; otherwise auto-segment
        matched = [
            h for h in reg_holds
            if float(h["range"][0]) >= a - 0.35 and float(h["range"][1]) <= b + 0.35
        ]
        if not matched:
            matched = _auto_segment_spin_holds(t, m_sp, joints, be, hip_yaw, stature_m=stature)
        holds_analyzed = [
            res for h in matched
            if (
                res := _analyze_spin_hold(
                    h,
                    t,
                    t0,
                    joints,
                    be,
                    hip_yaw,
                    omega_spin_rps,
                    camera_centers_m,
                    t_phys=t_phys,
                    spin_code=sp.get("code"),
                    com=com,
                    standing_com_z_m=standing_com_z_m,
                )
            ) is not None
        ]
        # Weighted steady-state centering across holds
        if holds_analyzed:
            w_dur = np.array([h["duration_s"] for h in holds_analyzed], dtype=np.float64)
            steady_p50 = float(np.sum(w_dur * np.array([h["centering_p50_cm"] for h in holds_analyzed])) / np.sum(w_dur))
            hold_rps_vals = [h["mean_rps"] for h in holds_analyzed if h["duration_s"] >= 0.8]
            if len(hold_rps_vals) >= 2:
                fwd_ratios = [
                    hold_rps_vals[j_h] / max(hold_rps_vals[i_h], 0.1)
                    for i_h in range(len(hold_rps_vals))
                    for j_h in range(i_h + 1, len(hold_rps_vals))
                ]
                accel_ratio = max(fwd_ratios)
                last_to_first_rps = hold_rps_vals[-1] / max(hold_rps_vals[0], 0.1)
            else:
                accel_ratio = 1.0
                last_to_first_rps = 1.0
            for hold in holds_analyzed:
                lo,hi=hold["frame_range"]
                if leg_unknown[lo:hi+1].any():
                    hold["centering_tier"]="T3"
                    hold["pose_review"]=True
            any_t3 = any(h["centering_tier"] == "T3" for h in holds_analyzed)
            trans_vals = [h["los_decomposition_cm"]["transverse_std_cm"] for h in holds_analyzed if h["los_decomposition_cm"]]
            los_vals = [h["los_decomposition_cm"]["los_std_cm"] for h in holds_analyzed if h["los_decomposition_cm"]]
            med_trans = float(np.median(trans_vals)) if trans_vals else None
            med_los = float(np.median(los_vals)) if los_vals else None
        else:
            steady_p50, accel_ratio, last_to_first_rps, any_t3, med_trans, med_los = None, 1.0, 1.0, True, None, None

        # Downsampled 10Hz spin profile for plotting: align each hold's B_rocker to its OWN steady_center_xy_m
        # so multi-hold/change-foot spins (CCoSp) never show artificial 60-140 cm cross-foot offsets on the bullseye.
        sp_idx = np.flatnonzero(m_sp)
        step_p = max(1, int(round(native_fps / 10.0)))
        sp_sub = sp_idx[::step_p]
        rk_l = 0.65 * be[sp_sub, 0, 2, :2] + 0.35 * be[sp_sub, 0, 1, :2]
        rk_r = 0.65 * be[sp_sub, 1, 2, :2] + 0.35 * be[sp_sub, 1, 1, :2]
        sup_xy_sp = np.where((z_low[sp_sub, 0] < z_low[sp_sub, 1])[:, None], rk_l, rk_r)
        sp_origin = np.median(sup_xy_sp, axis=0)
        holds_sum_revs = round(float(sum(h["revolutions"] for h in holds_analyzed)), 2)
        sp_hold_idx: list[int] = []
        sp_core_flag: list[int] = []
        sp_sup_foot_idx: list[int] = []
        sp_rel_xy_cm: list[list[float]] = []
        for k_s, i_s in enumerate(sp_sub):
            hi_match = -1
            core_match = 0
            for h_k, h_an in enumerate(holds_analyzed):
                fr_h = h_an["frame_range"]
                if fr_h[0] <= int(i_s) <= fr_h[1]:
                    hi_match = h_k
                    cfr_h = h_an["steady_core_frame_range"]
                    if cfr_h[0] <= int(i_s) <= cfr_h[1]:
                        core_match = 1
                    break
            if hi_match >= 0:
                h_matched = holds_analyzed[hi_match]
                f_s = 0 if h_matched["support_foot"] == "left" else 1
                pt_xy = rk_l[k_s] if f_s == 0 else rk_r[k_s]
                ref_ctr = h_matched["steady_center_xy_m"]
            else:
                f_s = 0 if float(z_low[i_s, 0]) < float(z_low[i_s, 1]) else 1
                pt_xy = rk_l[k_s] if f_s == 0 else rk_r[k_s]
                if holds_analyzed:
                    same_ft_holds = [
                        h_c for h_c in holds_analyzed if (0 if h_c["support_foot"] == "left" else 1) == f_s
                    ] or holds_analyzed
                    nearest_h = min(
                        same_ft_holds,
                        key=lambda h_c: min(abs(int(i_s) - h_c["frame_range"][0]), abs(int(i_s) - h_c["frame_range"][1])),
                    )
                    ref_ctr = nearest_h["steady_center_xy_m"]
                else:
                    ref_ctr = sp_origin
            sp_hold_idx.append(hi_match)
            sp_core_flag.append(core_match)
            sp_sup_foot_idx.append(int(f_s))
            sp_rel_xy_cm.append([
                round(float((pt_xy[0] - ref_ctr[0]) * 100.0), 1),
                round(float((pt_xy[1] - ref_ctr[1]) * 100.0), 1),
            ])

        spins_out.append({
            "id": f"spin_{sp_i + 1}",
            "name": sp["name"],
            "code": sp.get("code"),
            "title_zh": sp.get("title_zh", sp["name"]),
            "title_en": sp.get("title_en", sp["name"]),
            "frame_range": [int(sp_idx[0]), int(sp_idx[-1])],
            "t_prog_range": sp["t_prog_range"],
            "duration_s": round(dur_sp, 2),
            "center_xy_m": [round(float(sp_origin[0]), 2), round(float(sp_origin[1]), 2)],
            "metrics": {
                "total_revolutions": _metric(
                    round(revs_sp, 2), "rev", "T2" if spin_risk or abs(revs_sp-shoulder_revs)>.15 else "T1",
                    uncertainty=f"固定窗口髋肩净转差 {abs(revs_sp-shoulder_revs):.2f} 圈。两端各收 0.1 秒得 {inner_revs:.2f} 圈",
                    definition="整组登记时间窗首尾骨盆航向净转角的绝对值除以 360°。合格姿态的认定另需技术审查。",
                    inputs_priors="原片整数时间戳、登记窗口和重建骨盆航向展开。",
                    uncertainty_basis=f"各姿态累计 {holds_sum_revs} 圈，核心高速段累计 {sustained_1p2_revs:.2f} 圈。窗口变化为敏感性对照。",
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={
                        "holds_sum_revolutions": holds_sum_revs,
                        "sustained_gt1p2rps_revolutions": round(sustained_1p2_revs, 2),
                    },
                ),
                "mean_rps": _metric(
                    round(revs_sp / max(dur_sp_phys, 1e-6), 2), "rev/s", "T3" if spin_risk else "T2",
                    uncertainty="依赖计时窗口和髋肩相位。峰值用平滑后绝对转速 P98 与均速的较大值",
                    definition="旋转总圈数除以旋转持续时长（并附 98 分位峰值转速）。",
                    inputs_priors="均速用骨盆净转和原片时间。峰值用髋肩各半的展开相位，平滑 σ=0.14 秒。",
                    uncertainty_basis="圈数与角速度受姿态深度、相位解卷绕和时间步异常影响。",
                    upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                    extra={
                        "window_inner_revs": round(inner_revs,2),
                        "shoulder_revs": round(shoulder_revs,2),
                        "peak_rps": round(max(revs_sp / max(dur_sp_phys, 1e-6), float(np.percentile(rps_sp, 98))), 2),
                        "acceleration_ratio": round(accel_ratio, 2),
                        "last_to_first_rps_ratio": round(last_to_first_rps, 2),
                    },
                ),
                "steady_centering_p50": _metric(
                    _round(steady_p50, 1), "cm", "T3" if any_t3 else "T2",
                    uncertainty=f"横向 σ≈{_round(med_trans, 1)} cm / 视线轴 σ≈{_round(med_los, 1)} cm" if med_trans is not None else "视镜头景深而定",
                    definition="在各单姿态稳态段内，经速度门控裁切（首尾至少裁去 0.20 s，且当平滑冰面移速 > 0.45 m/s 时单端最多裁切 25% 以剔除入转减速与换姿滑移）后，支撑冰刀前掌旋转弧（B_rocker = 0.65·B_front + 0.35·B_mid）到各自稳态中心的中位半径加权均值。",
                    inputs_priors="支撑冰刀前掌旋转弧冰面坐标（0.65·B_front + 0.35·B_mid）+ 相机光心视线分解（若有）。",
                    uncertainty_basis="横向及视线方向 σ 是段内位置散布，含实际移动及反演误差。前掌点是固定刀身代理点。",
                    upgrade_path="结合独立同步视角与接触标注，核查视线漂移及支点位置。",
                    extra={"transverse_std_cm": _round(med_trans, 1), "los_std_cm": _round(med_los, 1)},
                ),
            },
            "holds": holds_analyzed,
            "profile": {
                "frame_idx": [int(i) for i in sp_sub],
                "t_rel_s": [round(float(t[i] - a), 2) for i in sp_sub],
                "rps": [round(float(abs(omega_spin_rps[i])), 2) for i in sp_sub],
                "blade_xy_rel_cm": sp_rel_xy_cm,
                "I_zz_m2": [round(float(I_zz[i]), 4) for i in sp_sub],
                "hold_index": sp_hold_idx,
                "is_steady_core": sp_core_flag,
                "support_foot_idx": sp_sup_foot_idx,
            },
        })

    # ---- 3D Spatial & Expression (S1-S3) ----
    # Kinesphere radius: mean distance of 5 distal landmarks (head 15, L/R wrist 20/21, L/R ankle 7/8) from CoM
    distal_ids = [15, 20, 21, 7, 8]
    distal_r = np.linalg.norm(joints[:, distal_ids, :] - com[:, None, :], axis=-1).mean(axis=-1)
    kin_p10 = float(np.percentile(distal_r, 10))
    kin_p90 = float(np.percentile(distal_r, 90))

    # S1: True upper-body independent wrist path in CHEST local frame R_chest^T (wrist - chest) + 0.08 s smoothing (T3)
    w_chest_L = np.einsum("nji,nj->ni", rot[:, 9], joints[:, 20] - joints[:, 9])
    w_chest_R = np.einsum("nji,nj->ni", rot[:, 9], joints[:, 21] - joints[:, 9])
    wrist_sig_s = 0.08
    w_sig_fr = max(wrist_sig_s / max(dt_med, 1e-6), 0.5)
    w_chest_L_sm = gaussian_filter1d(w_chest_L, sigma=w_sig_fr, axis=0)
    w_chest_R_sm = gaussian_filter1d(w_chest_R, sigma=w_sig_fr, axis=0)
    ds_wrist_local = (
        np.linalg.norm(np.diff(w_chest_L_sm, axis=0), axis=-1)
        + np.linalg.norm(np.diff(w_chest_R_sm, axis=0), axis=-1)
    )
    upper_indep_m = float(ds_wrist_local.sum())
    upper_indep_glide_m = float(ds_wrist_local[active_mask[:-1] & active_mask[1:] & (~flight_mask[:-1])].sum())
    upper_indep_spin_m = float(ds_wrist_local[spin_mask[:-1] & spin_mask[1:]].sum())

    # S2: Skate-height-corrected vertical CoM level distribution (deducts estimated skate sole+blade elevation)
    gnd_ank_dz = np.concatenate([
        joints[flat_on[:, 0] & (~flight_mask), 7, 2] - be[flat_on[:, 0] & (~flight_mask), 0, 1, 2],
        joints[flat_on[:, 1] & (~flight_mask), 8, 2] - be[flat_on[:, 1] & (~flight_mask), 1, 1, 2],
    ])
    if len(gnd_ank_dz) >= 15:
        h_skate_m = float(np.clip(float(np.median(gnd_ank_dz)) - 0.052 * stature, 0.0, 0.12))
    else:
        h_skate_m = 0.07 if "blade_endpoints_world_m" in packet else 0.0
    z_norm = (com[:, 2] - h_skate_m) / max(stature, 1.0)
    # B1: Require physical knee (< 14 cm) or pelvis (< 30 cm) proximity to the ice for ice_level_kneel_or_slide
    # so deep blade-supported Hydroblades / folded lunges remain in low_sit_or_lunge.
    min_knee_world_z = np.minimum(joints[:, 4, 2], joints[:, 5, 2])
    true_kneel_mask = (z_norm < 0.34) & ((min_knee_world_z < 0.14) | (joints[:, 0, 2] < 0.30))
    low_sit_lunge_mask = ((z_norm >= 0.34) & (z_norm < 0.46)) | ((z_norm < 0.34) & (~true_kneel_mask))
    tot_node_dt = float(dt_node.sum())
    vert_levels = {
        "airborne": round(float(dt_node[flight_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "upright_high": round(float(dt_node[(~flight_mask) & (z_norm >= 0.56)].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "athletic_knee_bend": round(float(dt_node[(~flight_mask) & (z_norm >= 0.46) & (z_norm < 0.56)].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "low_sit_or_lunge": round(float(dt_node[(~flight_mask) & low_sit_lunge_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
        "ice_level_kneel_or_slide": round(float(dt_node[(~flight_mask) & true_kneel_mask].sum() / max(tot_node_dt, 1e-6) * 100.0), 1),
    }
    ns_mask = ~spin_mask
    ns_dt = float(dt_node[ns_mask].sum())
    non_spin_vert_levels = {
        "airborne": round(float(dt_node[ns_mask & flight_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "upright_high": round(float(dt_node[ns_mask & (~flight_mask) & (z_norm >= 0.56)].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "athletic_knee_bend": round(float(dt_node[ns_mask & (~flight_mask) & (z_norm >= 0.46) & (z_norm < 0.56)].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "low_sit_or_lunge": round(float(dt_node[ns_mask & (~flight_mask) & low_sit_lunge_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
        "ice_level_kneel_or_slide": round(float(dt_node[ns_mask & (~flight_mask) & true_kneel_mask].sum() / max(ns_dt, 1e-6) * 100.0), 1),
    }

    # S3: Facing judges (all non-spin frames = gliding + choreography holds; plus separate gliding & stationary pose shares)
    facing_judges_pct: float | None = None
    facing_gliding_pct: float | None = None
    facing_poses_pct: float | None = None
    facing_away_pct: float | None = None
    if judges_side_y_sign in (-1, 1):
        sh_v = joints[:, 16, :2] - joints[:, 17, :2]
        # L_sh - R_sh points to skater's left; cross(left, Z_up) = (left_y, -left_x) points straight out of chest
        chest_fwd = np.column_stack([sh_v[:, 1], -sh_v[:, 0]])
        cn = np.linalg.norm(chest_fwd, axis=-1)
        valid_all_ns = (active_mask | stat_mask) & (cn > 0.12)
        if valid_all_ns.any():
            cos_j = (chest_fwd[valid_all_ns, 1] * float(judges_side_y_sign)) / cn[valid_all_ns]
            dt_ns_cf = dt_node[valid_all_ns]
            facing_judges_pct = round(float(dt_ns_cf[cos_j > 0.35].sum() / max(dt_ns_cf.sum(), 1e-6) * 100.0), 1)
            facing_away_pct = round(float(dt_ns_cf[cos_j < -0.35].sum() / max(dt_ns_cf.sum(), 1e-6) * 100.0), 1)
        valid_gl = active_mask & (cn > 0.12)
        if valid_gl.any():
            cos_gl = (chest_fwd[valid_gl, 1] * float(judges_side_y_sign)) / cn[valid_gl]
            facing_gliding_pct = round(float(dt_node[valid_gl][cos_gl > 0.35].sum() / max(dt_node[valid_gl].sum(), 1e-6) * 100.0), 1)
        valid_st = stat_mask & (cn > 0.12)
        if valid_st.any():
            cos_st = (chest_fwd[valid_st, 1] * float(judges_side_y_sign)) / cn[valid_st]
            facing_poses_pct = round(float(dt_node[valid_st][cos_st > 0.35].sum() / max(dt_node[valid_st].sum(), 1e-6) * 100.0), 1)

    # ---- Compact 10 Hz Timeline for Interactive 2D Rink & Multi-Track Chart ----
    step_tl = max(1, int(round(native_fps / max(timeline_hz, 1.0))))
    # Keep the last exposure and both sides of every quality transition, even
    # if a review interval is shorter than one compact timeline step.
    boundaries = np.flatnonzero(speed_ok[1:] != speed_ok[:-1])
    tl_idx = np.unique(np.r_[np.arange(0, n, step_tl), boundaries, boundaries + 1, n - 1])
    if not np.isfinite(spd_xy).all():
        raise ValueError("Speed must be finite on every exposure")
    phase_arr = np.zeros(n, dtype=np.int32)  # 0=active_glide, 1=spin, 2=stationary, 3=flight
    phase_arr[spin_mask] = 1
    phase_arr[stat_mask] = 2
    phase_arr[flight_mask] = 3

    sup_tri = np.full(n, 3, dtype=np.int32)  # 0=air, 1=clear_L, 2=clear_R, 3=transition, 4=sustained_both, 5=unverified_near_ice_2f
    sup_tri[flight_mask | (st_hmm == 0)] = 0
    sup_tri[clear_L] = 1
    sup_tri[clear_R] = 2
    sup_tri[sustained_both] = 4
    sup_tri[unverified_2f] = 5

    # Keep unknown/ambiguous samples out of the two single-foot colours.
    # A majority filter would turn short transitions into apparent continuous support.
    sup_tri[leg_unknown] = 6
    sup_disp_raw = np.where(sup_tri <= 2, sup_tri, 3)
    sup_disp_raw[leg_unknown | (~active_mask)] = 6
    tl_sup_disp = sup_disp_raw[tl_idx].tolist()

    timeline = {
        "hz": round(native_fps / step_tl, 2),
        "count": int(len(tl_idx)),
        "frame_idx": [int(x) for x in tl_idx],
        "t_prog_s": [round(float(x), 2) for x in t_prog[tl_idx]],
        "com_x_m": [round(float(x), 3) for x in com_sm[tl_idx, 0]],
        "com_y_m": [round(float(x), 3) for x in com_sm[tl_idx, 1]],
        "com_z_m": [round(float(x), 3) for x in com[tl_idx, 2]],
        "speed_kmh": [round(float(x * 3.6), 2) for x in spd_xy[tl_idx]],
        # Compatibility field used for statistics, never for display availability.
        "speed_valid": speed_ok[tl_idx].tolist(),
        "speed_review": (~speed_ok[tl_idx]).tolist(),
        "edge_valid": moving_1f[tl_idx].tolist(),
        "lower_body_inferred": lower_inferred[tl_idx].tolist(),
        "geometry_review": review_mask[tl_idx].tolist(),
        "phase": [int(x) for x in phase_arr[tl_idx]],
        "support_tri_state": [int(x) for x in sup_tri[tl_idx]],
        "support_display_state": tl_sup_disp,
        "signed_lean_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in lean_theory_deg[tl_idx]],
        "skate_roll_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in boot_lean_deg[tl_idx]],
        "body_lean_deg": [round(float(np.clip(x, -55.0, 55.0)), 1) for x in body_lean_deg[tl_idx]],
        "edge_code": [int(x) for x in edge_code[tl_idx]],
        "kinesphere_m": [round(float(x), 3) for x in distal_r[tl_idx]],
    }

    # Assemble overview metrics with explicit Tier & Method Cards
    overview = {
        "active_average_speed": _metric(
            round(active_avg_kmh, 2), "km/h", "T1",
            uncertainty=f"静止阈值从 0.60 改至 0.90 m/s 的变化 {active_avg_hi_kmh - active_avg_kmh:+.2f} km/h",
            definition="排除旋转段及明确原地静止/站立舞蹈段后，有效滑行距离除以有效滑行时长。",
            inputs_priors="原生 50 fps 质心水平平滑轨迹 + 旋转区间登记 + 原地速度规则（v < 0.60 m/s 持续 ≥ 0.50 s）。",
            uncertainty_basis=f"有效滑行 {round(active_dur_s, 1)} s / {round(active_dist_m, 1)} m；剔除旋转 {round(spin_dur_s, 1)} s 与原地 {round(stat_dur_s, 1)} s；全片均速为 {round(all_avg_kmh, 2)} km/h。",
            upgrade_path="结合独立场地尺度及同片分段复查。",
            extra={"all_programme_mean_kmh": round(all_avg_kmh, 2), "threshold_09mps_kmh": round(active_avg_hi_kmh, 2)},
        ),
        "peak_speed": _metric(
            _round(peak_kmh, 1), "km/h", "T1",
            uncertainty="平滑峰值对滤波尺度、时间异常排除窗口和米制比例敏感",
            definition="非旋转、非静止且可判读段内平滑质心水平速度的最大值。排除图像异常步及前后各 0.32 秒。",
            inputs_priors="质心位置 σ=0.08 s 滤波、速度 σ=0.14 s 滤波后的原生时钟导数。",
            uncertainty_basis=f"出现在节目第 {peak_t_prog:.2f} s。" if i_peak is not None else "没有可用的速度峰值样本。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
            extra={"t_prog_s": _round(peak_t_prog, 2), "frame": i_peak},
        ),
        "active_distance": _metric(
            round(active_dist_m, 1), "m", "T1",
            uncertainty="距离随假定冰场尺度变化，未独立核实绝对尺度",
            definition="排除旋转与原地段后，质心在冰面投影的累计有效滑行路径长度。",
            inputs_priors="冻结冰场标定坐标下的质心水平弧长积分。",
            uncertainty_basis=f"全片总路径（含旋转及原地微动）为 {round(total_dist_m, 1)} m。",
            upgrade_path="使用独立的场地测量检查条件尺度。",
            extra={"total_distance_m": round(total_dist_m, 1)},
        ),
        "ice_coverage_geometric": _metric(
            cov["sweep_r15_pct"], "%", "T1",
            uncertainty="口径透明（另附 r=2.0 m 与 2 m 网格）",
            definition="全片平滑质心轨迹按约 0.15 m 间距抽点，以 0.25 m 格心统计半径 1.5 m 的覆盖面积占圆角冰面比例。",
            inputs_priors=f"冰场几何 {rg['length']:.1f}×{rg['width']:.1f} m（圆角 {rg['corner_radius']:.1f} m，面积 {cov['ice_area_m2']} m²）。",
            uncertainty_basis=f"对照：r=2.0 m 扫掠 {cov['sweep_r20_pct']}%，2×2 m 网格触达 {cov['grid_2m_pct']}%，高速(≥18 km/h)扫掠 {cov['high_speed_sweep_r15_pct']}%；四象限时间极差 {cov['quadrant_max_minus_min_pp']} pp。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
            extra=cov,
        ),
        "high_speed_ratio": _metric(
            round(high_spd_pct, 1), "%", "T1",
            uncertainty="门槛附近的分类对尺度及速度滤波敏感",
            definition="有效滑行时间中，瞬时水平速度达到或超过 18 km/h（5.0 m/s）的时间占比。",
            inputs_priors="有效滑行段平滑质心水平速度序列。",
            uncertainty_basis="对单帧局部抖动不敏感，边界误差主要来自条件米制尺度。",
            upgrade_path="保留样本与阈值设置，复核假设敏感性。",
        ),
    }

    one_foot_mean_kmh = (
        float(spd_xy[one_foot_any].mean() * 3.6) if one_foot_any.any() else 0.0
    )
    lr_sum = tri_pct["clear_one_foot_left"] + tri_pct["clear_one_foot_right"]
    lr_balance = round(tri_pct["clear_one_foot_left"] / max(lr_sum, 1e-6) * 100.0, 1)

    for jump in jumps_out:
        if jump["quality_flags"]:
            for metric in jump["metrics"].values():
                if metric.get("tier") in ("T1","T2"):
                    metric["tier"] = "T3"
                    metric["quality_flags"] = jump["quality_flags"]
    return {
        "schema": SCHEMA_VERSION,
        "policy": {
            "single_programme_only": True,
            "accuracy_statement": "T1–T4 describe evidence and sensitivity, not calibrated probabilities.",
            "active_includes_flight": True,
            "cross_programme_comparison_allowed": False,
            "tier_definitions": TIER_DEFINITIONS,
        },
        "provenance": {
            "programme_id": programme_id,
            "parameter_sha256": parameter_sha256,
            "source_sha256": str(packet["source_sha256"]) if "source_sha256" in packet else "",
            "camera_sha256": str(packet["camera_sha256"]) if "camera_sha256" in packet else "",
            "has_camera_los": camera_centers_m is not None,
            "stream_drop_frames_count": int(stream_drops.sum()),
            "clock_policy": "native_integer_pts",
            "suspect_step_end_pts": pts[stream_drops].tolist(),
            "inferred_extra_time_s_not_applied": round(float(dt_pts @ (drop_mult[1:] - 1)), 6),
            "lower_body_inferred_count": int(lower_inferred.sum()),
            "identity_suspect_count": int(suspect.sum()),
            "geometry_review_count": int(review_mask.sum()),
            "peak_sample_count": int(peak_pool.sum()),
            "metric_scale_verified": False,
            "accuracy_accepted": False,
            "frames": n,
            "native_fps": round(native_fps, 2),
            "time_base": [int(tb[0]), int(tb[1])],
            "source_pts_range": [int(pts[0]), int(pts[-1])],
            "source_seconds_range": [round(float(t[0]), 3), round(float(t[-1]), 3)],
            "duration_s": round(total_dur_s, 2),
            "physical_kinematic_duration_s": round(total_phys_dur_s, 2),
            "stature_barefoot_m": round(stature, 4),
            "rink_geometry_m": {**rg, "ice_area_m2": cov["ice_area_m2"]},
        },
        "segmentation": {
            "total_duration_s": round(total_dur_s, 2),
            "spin_duration_s": round(spin_dur_s, 2),
            "stationary_duration_s": round(stat_dur_s, 2),
            "active_skating_duration_s": round(round(total_dur_s, 2) - round(spin_dur_s, 2) - round(stat_dur_s, 2), 2),
            "spin_intervals": spin_intervals,
            "stationary_intervals": stat_intervals,
            "stationary_rule": {
                "v_max_m_s": 0.60,
                "min_duration_s": 0.50,
                "merge_gap_s": 0.50,
                "merge_max_disp_m": 0.35,
            },
        },
        "overview": overview,
        "pacing_and_distribution": {
            "tier": "T1",
            "speed_histogram_kmh": speed_hist,
            "halves_profile": {
                "first_half": first_half,
                "second_half": second_half,
                "second_to_first_speed_ratio": round(
                    second_half["active_mean_kmh"] / max(first_half["active_mean_kmh"], 1e-6), 3
                ),
            },
            "open_ice_pacing": {
                "excl_spin_io_halves_kmh": [sio_1, sio_2],
                "excl_spin_io_ratio": round(sio_2 / max(sio_1, 1e-6), 3) if sio_1 > 0 else 0.0,
                "dense_footwork_window": (
                    {
                        "code": str(reg_stsq[0].get("code", "StSq")) if reg_stsq else "StSq",
                        "frame_range": [
                            int(np.searchsorted(t_prog, best_fw_ta)),
                            min(n - 1, int(np.searchsorted(t_prog, best_fw_tb))),
                        ],
                        "t_prog_range": [round(best_fw_ta, 1), round(best_fw_tb, 1)],
                        "turn_count": best_fw_cnt,
                        "active_mean_kmh": fw_zone_kmh,
                        "active_duration_s": fw_zone_t,
                    }
                    if best_fw_cnt >= 6
                    else None
                ),
                "open_ice_halves_kmh": [oi_1, oi_2],
                "open_ice_halves_duration_s": [oi_1_t, oi_2_t],
                "open_ice_second_to_first_ratio": round(oi_2 / max(oi_1, 1e-6), 3) if (oi_1 > 0 and oi_2 > 0) else None,
                "cruising_p75_halves_kmh": [p75_1, p75_2],
                "peak_halves_kmh": [first_half["peak_kmh"], second_half["peak_kmh"]],
            },
            "thirds_profile": thirds,
        },
        "jumps": jumps_out,
        "jump_elements": jump_elements,
        "spins": spins_out,
        "skating_quality": {
            "foot_support": _metric(
                one_foot_clear_total, "%", foot_support_tier,
                uncertainty=(
                    f"单足分类情景 [{one_foot_clear_total}%, {one_foot_upper_bound}%]（贴冰存疑 {unver_2f_pct}%；双刃平贴 10–50 mm 敏感 [{sens_2f['10mm']}%, {sens_2f['50mm']}%]）"
                ),
                definition="采用平刃四态分级：明确单足（单刃平贴且浮脚刀中≥3 cm / 任一刃端≥4.5 cm / 俯仰≥12°）/ 换足过渡带 / 双刀近冰存疑（双刃平贴但不满足共滑动力学）/ 稳态共滑双足（≥0.24 s 且双脚非刚体相对速度<1.9 m/s、ZMP比<2.4）。",
                inputs_priors="刚体双钢刃四站世界高度、刀身俯仰角、非刚体相对足速与动力学 ZMP 承重比。",
                uncertainty_basis=(
                    f"持续双足 {sust_2f_pct}%，双刀近冰存疑 {unver_2f_pct}%。两种单足情景均不含过渡状态。"
                ),
                upgrade_path="用同片独立接触读点、遮挡顺序和不同拟合版本对照。",
                extra={
                    "four_state_active_pct": four_state_pct,
                    "tri_state_active_pct": tri_pct,
                    "eligible_duration_s": round(ga_dt,3),
                    "excluded_unknown_frames": int(leg_unknown.sum()),
                    "one_foot_scenario_pct": [one_foot_clear_total, one_foot_upper_bound],
                    "threshold_sensitivity_two_foot_pct": sens_2f,
                    "left_share_of_clear_one_foot_pct": lr_balance,
                    "one_foot_mean_kmh": round(one_foot_mean_kmh, 1),
                    "longest_one_foot_glide": longest_1f_info,
                },
            ),
            "edgework": _metric(
                round(deep_gt20_pct, 1), "%", "T3",
                uncertainty=f"纯轨迹动力学 arctan(v²κ/g) · P95={round(lean_p95, 1)}°（≥25° 占 {round(deep_gt25_pct, 1)}%）",
                definition="有效单足滑行（>1.5 m/s）中，完全由质心冰面轨迹速度与曲率导出的向心等效倾角 |arctan(v²κ/g)| ≥ 20° 时间占比（0% 混入 3D 姿态或鞋刀滚转先验）。",
                inputs_priors="原生 50 fps 质心平滑冰面速度 v(t) 与水平轨迹曲率 κ(t)，与 3D 肢体/冰鞋倾角完全解耦。",
                uncertainty_basis=(
                    f"同源模型对照：与纯 3D 冰鞋滚转角相关 r={round(r_boot, 3)}（中位差 {round(mae_boot, 1)}°、>10° 符号一致率 {round(agree_boot_pct, 1)}%），"
                    f"与纯 3D 质心体倾相关 r={round(r_body, 3)}（中位差 {round(mae_body, 1)}°、上身相对冰鞋额外内倾中位数 {round(body_minus_boot_deg, 1)}°）；"
                    + (
                        f"四刃内外符号在视线退化段（|v_left·LOS|≥0.78，占 {round(los_unresolved_pct, 1)}%）不分配内外刃。"
                        if camera_centers_m is not None
                        else "四刃内外符号完全取自 3D 几何倾角。"
                    )
                ),
                upgrade_path="按平滑尺度和支撑样本选择复算，同时披露不能区分刃向的占比。",
                extra={
                    "decoupled_kinematic_vs_geometric": True,
                    "los_weighted_fusion": False,
                    "los_unresolved_pct": round(los_unresolved_pct, 1),
                    "physics_consistency": {
                        "corr_theory_vs_body_lean": round(r_body, 3),
                        "corr_theory_vs_boot_lean": round(r_boot, 3),
                        "deep_edge_gt10deg_sign_agreement_pct": round(agree_pct, 1),
                        "deep_edge_gt10deg_boot_sign_agreement_pct": round(agree_boot_pct, 1),
                        "median_abs_diff_deg": round(mae_body, 1),
                        "median_abs_diff_boot_deg": round(mae_boot, 1),
                        "body_minus_boot_lean_p50_deg": round(body_minus_boot_deg, 1),
                        **({"in_plane_los_lt08": in_plane_phys} if in_plane_phys else {}),
                    },
                    "deep_edge_gt20_pct": round(deep_gt20_pct, 1),
                    "deep_edge_gt25_pct": round(deep_gt25_pct, 1),
                    "lean_p95_deg": round(lean_p95, 1),
                    "skate_geometric_roll": _metric(
                        round(boot_deep_gt20_pct, 1), "%", skate_roll_tier,
                        uncertainty=(
                            f"与鞋刀倾角的中位绝对差 {round(mae_boot, 1)}°（P95={round(boot_lean_p95, 1)}° · >10° 符号一致率 {round(agree_boot_pct, 1)}% · 3D 体倾≥20° 为 {round(body_deep_gt20_pct, 1)}%）"
                        ),
                        definition="有效单足滑行（>1.5 m/s）中，纯 3D 支撑冰鞋/钢刃法向相对铅垂面的模型估计几何滚转角 |θ_boot| ≥ 20° 时间占比（0% 混入轨迹曲率向心倾角）。",
                        inputs_priors="刚体支撑冰鞋原点至钢刃中点轴（扣除刀身俯仰分量）在横切面内的模型估计 3D 滚转角。",
                        uncertainty_basis=(
                            f"与轨迹向心角相关 r={round(r_boot, 3)}（像面可见段 r={in_plane_phys['corr_theory_vs_boot_lean']}）；"
                            f"纯 3D 质心—冰刀体倾 ≥20° 占 {round(body_deep_gt20_pct, 1)}%（P95={round(body_lean_p95, 1)}°），上身相对冰鞋额外内倾中位数 {round(body_minus_boot_deg, 1)}°。"
                            if in_plane_phys
                            else f"与轨迹向心角相关 r={round(r_boot, 3)}；纯 3D 质心—冰刀体倾 ≥20° 占 {round(body_deep_gt20_pct, 1)}%（P95={round(body_lean_p95, 1)}°）。"
                        ),
                        upgrade_path="可结合已同步和标定的多视角足靴轮廓复核横滚。",
                        extra={
                            "boot_deep_edge_gt20_pct": round(boot_deep_gt20_pct, 1),
                            "boot_deep_edge_gt25_pct": round(boot_deep_gt25_pct, 1),
                            "boot_lean_p95_deg": round(boot_lean_p95, 1),
                            "body_deep_edge_gt20_pct": round(body_deep_gt20_pct, 1),
                            "body_lean_p95_deg": round(body_lean_p95, 1),
                            "body_minus_boot_lean_p50_deg": round(body_minus_boot_deg, 1),
                        },
                    ),
                    "forward_vs_backward_pct": {"forward": round(fwd_pct, 1), "backward": round(bwd_pct, 1)},
                    "curve_direction_pct": {"left_ccw": round(ccw_pct, 1), "right_cw": round(cw_pct, 1), "neutral_lt8deg": round(flat_curve_pct, 1)},
                    "four_edges_pct": four_edges,
                    "non_turn_four_edges_pct": non_turn_four_edges,
                    "carving_slip_p50_deg": carving_slip_p50,
                    "clean_carve_lt15deg_pct": clean_carve_lt15,
                    "carving_alignment_t3": _metric(
                        carving_slip_p50, "deg", "T3",
                        uncertainty=f"<15° 占比 {clean_carve_lt15}%（已剔除步法转体核心；含弯道质心—冰刀约 5°–7° 视差）",
                        definition="非转体单足滑行中，支撑冰刀纵轴与质心平滑水平速度方向的夹角中位数（探索性对齐探针，不等同于冰刀真实侧滑角）。",
                        inputs_priors="刚体支撑冰刀纵轴向量 + 质心平滑水平速度；已排除已检出步法转体核心窗。",
                        uncertainty_basis="弯道倾角变化时质心速度与支撑刃速度天然存在约 5°–7° 几何视差，且着冰刃自身速度受求解器无侧滑先验强约束，故定级 T3。",
                        upgrade_path="需近景高帧率冰痕/多视角足部追踪方可独立测量真实冰刃侧滑。",
                        extra={"clean_carve_lt15deg_pct": clean_carve_lt15},
                    ),
                },
            ),
            "efficiency": _metric(
                round(meters_per_push, 1) if pushes_count else None, "m/push", "T3",
                uncertainty="受换足和加速阈值、接触推断以及分段影响",
                definition="有效移动总距离除以推定推进事件数量。连续支撑换足与间隔至少 0.35 s 的额外加速峰并入计数。",
                inputs_priors="消抖左右支撑足切换（v≥5 km/h、每侧持续 ≥0.22 s）+ 平滑切向加速度/机械比功率脉冲（已排除旋转/跳跃缓冲与站立微动）。",
                uncertainty_basis=(
                    f"共检出 {pushes_count} 次推进蹬冰（{round(pushes_per_100m, 1)} 次/百米，压步区 {crossover_pushes_count} 次，其中强加速脉冲 {accel_surges_count} 次）；"
                    + (
                        f"筛选后的单足减速自由滑行减速(T3)中位 {round(free_glide_decel, 2)} m/s²（{fg_segments_count} 段）。"
                        if free_glide_decel is not None
                        else f"筛选后的单足减速自由滑行段不足（仅 {fg_segments_count} 段）。"
                    )
                ),
                upgrade_path="结合冰刀压力/高频足部近景可进一步量化每次换足蹬冰的法向冲量。",
                extra={
                    "pushes_count": pushes_count,
                    "accel_surges_count": accel_surges_count,
                    "foot_transfer_strokes_count": len(valid_foot_stroke_indices),
                    "crossover_pushes_count": crossover_pushes_count,
                    "open_stroke_pushes_count": pushes_count - crossover_pushes_count,
                    "pushes_per_100m": round(pushes_per_100m, 1),
                    "free_glide_decel_m_s2": _round(free_glide_decel, 2),
                    "free_glide_decel_t3": _metric(
                        _round(free_glide_decel, 2), "m/s²", "T3",
                        uncertainty=(
                            f"IQR [{fg_iqr[0]}, {fg_iqr[1]}] m/s²（{fg_segments_count} 段共 {round(fg_total_dur_s, 1)} s）"
                            if fg_iqr is not None
                            else f"干净无推单足长滑段不足 3 段（仅 {fg_segments_count} 段）"
                        ),
                        definition="严格按同一支撑足切分、且同时排除推冰、压步、步法转体及旋转/跳跃进出窗口后（单段 ≥0.70 s、滑速 ≥9 km/h）的自由滑行线性减速率中位数。",
                        inputs_priors="平滑质心速度线性斜率 + 同足连续单足掩码 + 全动作排除门控。",
                        uncertainty_basis="短节目高密编排下干净无推单足长滑样本有限，且单目短时速度抖动与深刃弧线阻力并存，故定级 T3。",
                        upgrade_path="在长直线滑行测试或长节目长展滑段配合多机位测速可收窄至 T2。",
                        extra={
                            "segments_count": fg_segments_count,
                            "iqr_m_s2": fg_iqr,
                            "total_sample_duration_s": round(fg_total_dur_s, 2),
                        },
                    ),
                    "knee_bend_p10_p90_deg": [round(knee_p10, 1), round(knee_p90, 1)],
                    "knee_action_range_deg": round(knee_p90 - knee_p10, 1),
                    "crossover_ratio_t3": _metric(
                        round(crossover_pct, 1), "%", "T3",
                        uncertainty=f"共检出 {crossover_strokes_count} 次几何压步（正 {forward_crossover_strokes} / 倒 {backward_crossover_strokes} · 同向连续串 {multi_stroke_runs} 组 · 核心交叉 {round(core_cross_pct, 1)}%）",
                        definition="基于 3D 几何腿交叉判据（弧线倾角≥9°、滑速≥11.5 km/h、鞋原点/钢刃中点横向负交叉、浮脚近身跨步且伴随换足，仅屏蔽真实检出步法候选核心，按同前/后向与同弧向拼接压步串）统计的压步时间占比。",
                        inputs_priors="3D 骨盆左右轴 + 双鞋原点/双钢刃中点横向交错 + 跨步距离与浮脚高度门控 + 同向成串(≤1.35 s, ±0.22 s)。",
                        uncertainty_basis="用真实步法核心掩码取代宽幅角速度模糊，找回高速正/倒压步串并减少前后向跨段误拼；步法区高速交叉步仍具语义过渡性，保持 T3。",
                        upgrade_path="结合冰刀内/外刃压步后推相位与步法区标注可升级为 T2。",
                        extra={
                            "crossover_strokes_count": crossover_strokes_count,
                            "forward_strokes_count": forward_crossover_strokes,
                            "backward_strokes_count": backward_crossover_strokes,
                            "multi_stroke_runs_count": multi_stroke_runs,
                            "core_crossing_pct": round(core_cross_pct, 1),
                            "mean_crossover_kmh": _round(crossover_mean_kmh, 1),
                        },
                    ),
                },
            ),
            "footwork_and_turns": _metric(
                len(turn_events), "turns", "T3",
                uncertainty=f"单足 {one_foot_turn_count} 次 + 换足 {foot_change_turn_count} 次（难度动作候选 {difficult_turn_count} 次 · 单足难度串 {len(one_foot_clusters)} 组）",
                definition="依据支撑、冰刀航向转动、入出方向和轨迹弧形推断的转体或换足候选。全片计数与接续步窗内候选分列。",
                inputs_priors="刚体支撑冰刀前后纵轴偏航角速度 + 接地入出刃向心/3D 融合倾角 + 轨迹曲率 (k_in, k_out) + 骨盆偏航。",
                uncertainty_basis="Twizzle 检测窗要求净角至少 720°，连续串筛选至少三种难度转体。完成质量、干净刃及规则计数需人工判断。",
                upgrade_path="结合多视角冰刀滚转角可将浅刃(<5°)换足/单足步法由 T3 提升至 T2。",
                extra={
                    "turns_per_active_minute": round(len(turn_events) / max(active_dur_s / 60.0, 1e-6), 1),
                    "one_foot_turn_count": one_foot_turn_count,
                    "foot_change_turn_count": foot_change_turn_count,
                    "difficult_candidate_count": difficult_turn_count,
                    "step_sequence_candidate_count": sum(e["is_difficult_candidate"] and e["in_registered_step_sequence"] for e in turn_events),
                    "one_foot_difficult_clusters": one_foot_clusters,
                    "classification_summary": turn_counts,
                    "events": turn_events,
                },
            ),
        },
        "spatial_and_3d_expression": {
            "vertical_levels": _metric(
                round(float(com[:, 2].max() - com[:, 2].min()), 2), "m", "T2",
                uncertainty="未校准绝对误差，参见模型与窗口假设",
                definition="全片质心高度总跨度及扣除冰鞋跟刃抬高后按裸足身高归一化（0.56 / 0.46 / 0.34）的五档垂直空间层次分布。",
                inputs_priors=f"24 质量段合成质心世界高度 z_CoM(t)、裸足身高与冰鞋抬高估计（h_skate≈{round(h_skate_m * 100, 1)} cm）。",
                uncertainty_basis=f"质心高度范围 [{round(float(com[:, 2].min()), 2)}, {round(float(com[:, 2].max()), 2)}] m；低姿档涵盖深刃压低、弓步滑行与蹲转。",
                upgrade_path="保留样本与阈值设置，复核假设敏感性。",
                extra={
                    "com_z_range_m": [round(float(com[:, 2].min()), 2), round(float(com[:, 2].max()), 2)],
                    "skate_elevation_m": round(h_skate_m, 3),
                    "levels_pct": vert_levels,
                    "non_spin_levels_pct": non_spin_vert_levels,
                },
            ),
            "kinesphere": _metric(
                round(float(distal_r.mean()), 3), "m", "T2",
                uncertainty="未校准绝对误差，参见模型与窗口假设",
                definition="头顶、双腕、双踝五个肢体末端相对质心的平均空间伸展半径（个人空间展幅），及 P90/P10 张合对比度。",
                inputs_priors="3D SMPL-X 骨架关节坐标。",
                uncertainty_basis=f"P10={round(kin_p10, 3)} m, P90={round(kin_p90, 3)} m，张合对比 {round(kin_p90 / max(kin_p10, 1e-4), 2)}×。",
                upgrade_path="多机位约束手臂远端深度可进一步提升精度。",
                extra={
                    "p10_m": round(kin_p10, 3),
                    "p90_m": round(kin_p90, 3),
                    "expansion_contrast_p90_p10": round(kin_p90 / max(kin_p10, 1e-4), 2),
                    "upper_body_independent_wrist_path_m": round(upper_indep_m, 1),
                },
            ),
            "upper_body_wrist_path_t3": _metric(
                round(upper_indep_m, 1), "m", "T3",
                uncertainty="未校准绝对误差，参见模型与窗口假设",
                definition="将双腕坐标转入胸廓局部旋转坐标系 R_chestᵀ(wrist − chest) 并经 σ=0.08 s 平滑后的累计运动弧长，剥离全身平移与旋转/转体公转。",
                inputs_priors="3D SMPL-X 胸廓局部旋转矩阵与双腕关节坐标 + σ=0.08 s 高斯去噪。",
                uncertainty_basis=f"其中非旋转滑行段 {round(upper_indep_glide_m, 1)} m、旋转段 {round(upper_indep_spin_m, 1)} m；受单目远端手臂景深抖动影响较大，故定级 T3。",
                upgrade_path="双视角同步追踪上肢手腕可显著抑制景深抖动并升至 T2。",
                extra={
                    "glide_m": round(upper_indep_glide_m, 1),
                    "spin_m": round(upper_indep_spin_m, 1),
                    "smoothing_sigma_s": wrist_sig_s,
                },
            ),
            "facing_judges_pct": (
                _metric(
                    facing_judges_pct, "%", "T2",
                    uncertainty="未校准绝对误差，参见模型与窗口假设",
                    definition="全片非旋转段（有效滑行与原地造型）中，胸廓正面法向量朝向裁判席一侧（余弦 > 0.35）的时间占比。",
                    inputs_priors="3D 双肩向量叉积正面法向 + 赛事登记裁判席长边符号。",
                    uncertainty_basis=(
                        f"裁判席位于 {'+Y' if judges_side_y_sign == 1 else '-Y'} 侧；滑行段面向 {facing_gliding_pct}%"
                        + (f"，原地造型面向 {facing_poses_pct}%" if facing_poses_pct is not None else "")
                        + (f"，背向 {facing_away_pct}%。" if facing_away_pct is not None else "。")
                    ),
                    upgrade_path="结合头部视线朝向估计可细化眼神互动指标。",
                    extra={
                        "judges_side_y_sign": int(judges_side_y_sign),
                        "gliding_facing_pct": facing_gliding_pct,
                        "stationary_poses_facing_pct": facing_poses_pct,
                        "facing_away_pct": facing_away_pct,
                    },
                )
                if facing_judges_pct is not None
                else None
            ),
        },
        "speed_series": {
            "m_s": np.round(spd_xy, 6).tolist(),
            "valid": speed_ok.tolist(),
            "valid_scope": "analytical_selection_only",
            "display": "continuous_all_exposures",
            "peak_pool": peak_pool.tolist(),
            "filter_sigma_s": [0.08, 0.14],
            "suspect_step_padding_s": 0.32,
        },
        "timeline": timeline,
    }


def _try_load_camera_info(
    camera_reg_path: Path | None,
    target_pts: np.ndarray,
    pelvis_world_m: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load calibrated camera centres (m) and camera-only multi-frame broadcast drop multipliers.

    Uses exact registered shot boundaries and background-calibrated camera rotation steps only
    (never circularly conditioning `dt` on reconstructed `pelvis_world_m` displacement).
    """
    _ = pelvis_world_m  # kept only for backward-compatible call signature; never used
    if camera_reg_path is None or not camera_reg_path.is_file():
        return None, None
    try:
        import sys

        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / "calibration").is_dir() and str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from calibration.program_tracking.body_tracking.programme_world_fit import calibration

        _, all_pts, shot_names, cam = calibration(camera_reg_path)
        scale = float(cam.info["metres_per_scene_unit"])
        idx = np.searchsorted(all_pts, target_pts)
        if np.any(idx >= len(all_pts)) or not np.array_equal(all_pts[idx], target_pts):
            return None, None
        if "centre" in cam.midpoint:
            centres = np.asarray(cam.midpoint["centre"], dtype=np.float64)[idx] * scale
        else:
            centres = np.asarray(cam.midpoint["values"], dtype=np.float64)[idx, 13:16] * scale

        # Extract exact per-exposure shot sequence when available on ProgrammeCamera or read_binding
        shot_seq: np.ndarray | None = None
        for attr in ("shot_ids", "shots", "shot_names"):
            val = getattr(cam, attr, None)
            if val is not None and len(val) == len(all_pts):
                shot_seq = np.asarray(val)[idx]
                break
        if shot_seq is None:
            try:
                from calibration.program_tracking.body_tracking.programme_world_fit import read_binding

                _, b_pts, b_offsets, b_names = read_binding(camera_reg_path)
                if len(b_pts) == len(all_pts):
                    shot_seq = np.repeat(b_names, np.diff(b_offsets))[idx]
            except Exception:
                shot_seq = None

        cam_drop_mult: np.ndarray | None = None
        if "rotation" in cam.midpoint and "fx" in cam.midpoint and len(target_pts) >= 5:
            R = np.asarray(cam.midpoint["rotation"], dtype=np.float64)[idx]
            fx = np.asarray(cam.midpoint["fx"], dtype=np.float64)[idx]
            dR = np.einsum("nij,njk->nik", R[:-1].transpose(0, 2, 1), R[1:])
            ang_rad = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
            pan_px = ang_rad * 0.5 * (fx[:-1] + fx[1:])
            dpts = np.diff(target_pts)
            dpts_med = int(np.median(dpts)) if len(dpts) else 256
            if shot_seq is not None:
                same_shot = (shot_seq[1:] == shot_seq[:-1]) & (dpts == dpts_med)
            else:
                dC = np.linalg.norm(np.diff(centres, axis=0), axis=-1)
                dfx = np.abs(np.diff(fx)) / np.maximum(np.minimum(fx[:-1], fx[1:]), 1.0)
                same_shot = (dC <= 0.25) & (np.degrees(ang_rad) <= 2.0) & (dfx <= 0.12) & (dpts == dpts_med)

            mult = np.ones(len(target_pts), dtype=np.int32)
            n_steps = len(pan_px)
            for k in range(n_steps):
                if not same_shot[k] or pan_px[k] < 11.0:
                    continue
                cut_adjacent = (k == 0) or (k == n_steps - 1) or (not same_shot[k - 1]) or (not same_shot[k + 1])
                nbr_c: list[float] = []
                for sgn in (-1, 1):
                    for step in (1, 2, 3, 4):
                        j = k + sgn * step
                        if 0 <= j < n_steps and same_shot[j]:
                            nbr_c.append(float(pan_px[j]))
                        else:
                            break
                if len(nbr_c) >= 3:
                    med_c = float(np.median(nbr_c))
                    ratio_c = pan_px[k] / max(med_c, 1e-6)
                    if med_c >= 3.5 and ratio_c >= 1.75 and (pan_px[k] - med_c) >= 6.0:
                        # Cap cut-adjacent steps at 2x so camera B-spline end-knot whip never exaggerates mult
                        max_m = 2 if cut_adjacent else 4
                        mult[k + 1] = int(np.clip(np.round(ratio_c), 2, max_m))
            if np.any(mult > 1):
                cam_drop_mult = mult
        return centres, cam_drop_mult
    except Exception:
        return None, None


def _try_load_camera_centers(camera_reg_path: Path | None, target_pts: np.ndarray) -> np.ndarray | None:
    """Optionally load calibrated per-exposure camera centres (in metres) aligned to `target_pts`."""
    centres, _ = _try_load_camera_info(camera_reg_path, target_pts, pelvis_world_m=None)
    return centres


def _try_load_stream_drops(bundle_npz: Path | None, target_pts: np.ndarray) -> np.ndarray | None:
    """Optionally load suspect broadcast step mask aligned to `target_pts`."""
    if bundle_npz is None or not bundle_npz.is_file():
        return None
    try:
        with np.load(bundle_npz, allow_pickle=False) as zb:
            if "stream_drop_mask" not in zb.files or "pts" not in zb.files:
                return None
            b_pts = np.asarray(zb["pts"], dtype=np.int64)
            b_drops = np.asarray(zb["stream_drop_mask"], dtype=bool)
        idx = np.searchsorted(b_pts, target_pts)
        if np.any(idx >= len(b_pts)) or not np.array_equal(b_pts[idx], target_pts):
            return None
        return b_drops[idx]
    except Exception:
        return None


def compute_report_from_files(
    motion_npz: Path,
    *,
    events_json: Path | None = None,
    camera_reg_json: Path | None = None,
    bundle_npz: Path | None = None,
    programme_id: str | None = None,
    rink_geometry_m: dict[str, float] | None = None,
    judges_side_y_sign: int | None = None,
) -> dict[str, Any]:
    """Load motion packet & optional event/camera/bundle files and build the analysis report."""
    motion_npz = Path(motion_npz).resolve()
    param_hash = sha256(motion_npz.read_bytes()).hexdigest()
    with np.load(motion_npz, allow_pickle=False) as z:
        packet = {k: z[k] for k in z.files}
    event_bytes = Path(events_json).read_bytes() if events_json is not None else None
    events = json.loads(event_bytes) if event_bytes is not None else {}
    if not isinstance(events, dict):
        raise ValueError("Expected a JSON object for event annotations")
    if event_bytes is not None and "source_sha256" in packet and not events.get("source_sha256"):
        raise ValueError("Missing annotation source_sha256")
    if camera_reg_json is not None or bundle_npz is not None:
        validate_inputs(packet, events, programme_id)
    target_pts = packet["pts"]
    for supplied in (camera_reg_json, bundle_npz):
        if supplied is not None and not Path(supplied).is_file():
            raise FileNotFoundError(supplied)
    if camera_reg_json is not None and "camera_sha256" in packet:
        binding = json.loads(Path(camera_reg_json).read_text(encoding="utf-8-sig"))
        if binding.get("camera", {}).get("sha256") != str(packet["camera_sha256"]):
            raise ValueError("Camera registration does not match the motion packet")
    cam_centers, cam_drop_mult = _try_load_camera_info(camera_reg_json, target_pts)
    if camera_reg_json is not None and cam_centers is None:
        raise ValueError("Supplied camera is unreadable or does not cover the motion PTS")
    stream_drops = _try_load_stream_drops(bundle_npz, target_pts)
    if bundle_npz is not None and stream_drops is None:
        raise ValueError("Supplied source bundle has missing or unaligned timing flags")
    if bundle_npz is not None and Path(bundle_npz).is_file():
        with np.load(bundle_npz, allow_pickle=False) as data:
            if "boots_offscreen_mask" in data:
                idx = np.searchsorted(data["pts"], target_pts)
                if np.any(idx >= len(data["pts"])) or not np.array_equal(data["pts"][idx], target_pts):
                    raise ValueError("Visibility observations do not cover the motion PTS")
                packet["source_lower_body_inferred"] = np.logical_or(
                    packet.get("source_lower_body_inferred", False), data["boots_offscreen_mask"][idx])
    if judges_side_y_sign is None and events.get("judges_side_y_sign") in (-1, 1):
        judges_side_y_sign = int(events["judges_side_y_sign"])
    report = build_programme_report(
        packet,
        events,
        programme_id=programme_id,
        parameter_sha256=param_hash,
        camera_centers_m=cam_centers,
        stream_drop_mask=stream_drops,
        stream_drop_mult=cam_drop_mult,
        rink_geometry_m=rink_geometry_m,
        judges_side_y_sign=judges_side_y_sign,
    )
    report["provenance"]["input_sha256"] = {
        key: sha256(Path(path).read_bytes()).hexdigest()
        for key, path in (("camera_registration", camera_reg_json),
                          ("source_observations", bundle_npz)) if path is not None
    }
    if event_bytes is not None:
        report["provenance"]["input_sha256"]["events"] = sha256(event_bytes).hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate single-programme 3D skating analysis report JSON (and optional preview HTML).")
    parser.add_argument("--motion", type=Path, required=True, help="Path to coupled_motion.npz / body_provisional_final*.npz")
    parser.add_argument("--events", type=Path, default=None, help="Optional body_events*.json")
    parser.add_argument("--camera-reg", type=Path, default=None, help="Optional camera registration JSON for spin LOS decomposition")
    parser.add_argument("--bundle", type=Path, default=None, help="Optional solver bundle NPZ (for stream_drop_mask physical clock)")
    parser.add_argument("--programme-id", type=str, default=None)
    parser.add_argument("--judges-side-y-sign", type=int, choices=[-1, 1], default=None, help="Event rink judges long-side Y sign (-1 or +1)")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-html", type=Path, default=None, help="Optional self-contained offline HTML preview")
    args = parser.parse_args(argv)

    report = compute_report_from_files(
        args.motion,
        events_json=args.events,
        camera_reg_json=args.camera_reg,
        bundle_npz=args.bundle,
        programme_id=args.programme_id,
        judges_side_y_sign=args.judges_side_y_sign,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")

    if args.out_html is not None:
        if __package__:
            from .programme_report_html import render_report_html
        else:
            from programme_report_html import render_report_html

        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_report_html(report), encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
