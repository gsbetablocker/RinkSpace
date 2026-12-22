"""Continuous-time coupled human body and dual rigid whole-skate trajectory solver.

Models both the articulated SMPL-X body (P(t), R_0..21(t)) and both left/right
whole skates (O_L(t), R_L(t)), (O_R(t), R_R(t)) — including explicit straight-blade
endpoints (B_tail(t), B_mid(t), B_front(t)) and toe-pick fulcrum B_pick(t) — as
clamped cubic Lie-group B-splines on the native source clock:
  1. Dual-endpoint straight-blade ice mechanics: unimodal signed blade heading from
     B_front_xy(t) - B_tail_xy(t), vertical pitch from z_front(t) - z_tail(t),
     full 3-station flat-rocker ice contact on normal glides, stationary toe-pick
     fulcrum mechanics on jump vaults, and C2 rotational jerk regularization.
  2. Continuous SI rink dynamics: 24-segment CoM acceleration, inverted-pendulum
     centripetal lean balance, stride-3 SI jerk, exact ballistic free-fall parabola,
     bounded internal pelvis/thorax flight acceleration, and angular momentum conservation.
  3. Full physiological joint envelopes across limbs, lumbar/thoracic spine, neck,
     collars, and head; stiff figure-skate boot shin-to-skate limits; sagittal knee
     hinges; full-span anatomical foot [toe_mid, big_toe, heel] 2D lock; and whole-shoe
     contour bounds.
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
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import diags, eye as speye
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from .absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots, greville_times
from .body_prior import SMPLX_MODEL
from .continuous_skate_mount import move_ankle_endpoints
from .programme_joint_limits import JOINTS as LIMIT_JOINTS, NAMES as LIMIT_NAMES, authored_bases
from .programme_motion_overlay import camera_nodes, optical
from .programme_seed import write_packet
from .programme_world_fit import calibration
from .programme_world_motion import align_quaternion_signs, evaluate_fk, make_quat

GRAVITY_M_S2 = 9.80665
DT_S = 0.02

DEFAULT_JOINT_ENVELOPES = {
    "knee": {
        "flex_degrees": [-5.0, 165.0],
        "flex_grid_degrees": [-5.0, 0.0, 60.0, 120.0, 165.0],
        "swing_axes_degrees": [[8.0, 6.0], [8.0, 6.0], [12.0, 9.0], [12.0, 9.0], [10.0, 8.0]],
        "scale_degrees": [7.0, 6.0],
    },
    "elbow": {
        "flex_degrees": [-18.0, 168.0],
        "flex_grid_degrees": [-18.0, 0.0, 90.0, 168.0],
        "swing_axes_degrees": [[45.0, 22.0], [45.0, 22.0], [45.0, 25.0], [38.0, 22.0]],
        "scale_degrees": [18.0, 18.0],
    },
    "hip": {
        "flex_degrees": [-75.0, 165.0],
        "flex_grid_degrees": [-75.0, 0.0, 90.0, 165.0],
        "swing_axes_degrees": [[65.0, 72.0], [72.0, 78.0], [78.0, 78.0], [68.0, 68.0]],
        "scale_degrees": [12.0, 10.0],
    },
    "ankle": {
        "flex_degrees": [-28.0, 38.0],
        "flex_grid_degrees": [-28.0, 0.0, 38.0],
        "swing_axes_degrees": [[6.5, 8.5], [7.5, 9.5], [6.5, 8.5]],
        "scale_degrees": [4.5, 3.2],
    },
    "wrist": {
        "flex_degrees": [-85.0, 85.0],
        "flex_grid_degrees": [-85.0, 0.0, 85.0],
        "swing_axes_degrees": [[55.0, 35.0], [65.0, 42.0], [55.0, 35.0]],
        "scale_degrees": [25.0, 25.0],
    },
}


def _t(arr, device="cuda", dtype=torch.float32):
    return torch.tensor(np.ascontiguousarray(arr), device=device, dtype=dtype)


def _idx(arr, device="cuda"):
    return torch.as_tensor(np.ascontiguousarray(arr), device=device, dtype=torch.long)


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x, w = a[..., :3], a[..., 3:]
    y, v = b[..., :3], b[..., 3:]
    return torch.cat((w * y + v * x + torch.linalg.cross(x, y, dim=-1), w * v - (x * y).sum(-1, keepdim=True)), dim=-1)


def qconj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def qexp(v: torch.Tensor) -> torch.Tensor:
    a = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((0.5 * torch.sinc(a / (2.0 * np.pi)) * v, torch.cos(0.5 * a)), dim=-1)


def qlog(q: torch.Tensor) -> torch.Tensor:
    q_pos = q * torch.where(q[..., 3:] >= 0.0, 1.0, -1.0)
    v = q_pos[..., :3]
    a = torch.linalg.vector_norm(v, dim=-1, keepdims=True) if hasattr(torch.linalg, "vector_norm_bad") else torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    scale = torch.where(a > 1e-7, 2.0 * torch.atan2(a, q_pos[..., 3:]) / a.clamp_min(1e-9), 2.0 * torch.ones_like(a))
    return v * scale


def qmatrix(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
            2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def mv(r: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (r @ x[..., None]).squeeze(-1)


def charbonnier(x: torch.Tensor, scale: float) -> torch.Tensor:
    return 2.0 * scale * scale * (torch.sqrt(1.0 + (x / scale).square()) - 1.0)


def mean_weighted(val: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w_exp = w.expand_as(val)
    return (val * w_exp).sum() / w_exp.sum().clamp_min(1.0)


def soft_box_hinge(x: torch.Tensor, lo_deg: float, hi_deg: float, scale_deg: float) -> torch.Tensor:
    lo = float(np.deg2rad(lo_deg))
    hi = float(np.deg2rad(hi_deg))
    sc = float(np.deg2rad(scale_deg))
    return ((x - x.clamp(lo, hi)) / sc).square()


def rot_to_quat_np(rot: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot.reshape(-1, 3, 3).copy()).as_quat().reshape(*rot.shape[:-2], 4)
    return align_quaternion_signs(q)


def forward_backward_hmm(cost: np.ndarray, change: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    n, k = cost.shape
    likelihood = np.exp(-np.clip(cost - cost.min(1, keepdims=True), 0.0, 40.0))
    eye = np.eye(k)
    trans = eye[None] * (1.0 - change[:, None, None]) + (1.0 - eye)[None] * (change[:, None, None] / (k - 1))
    trans[cuts] = trans[cuts] * 0.65 + (1.0 / k) * 0.35
    alpha = np.empty_like(likelihood)
    q = np.full(k, 1.0 / k)
    for i in range(n):
        v = (q @ trans[i]) * likelihood[i]
        s = v.sum()
        q = alpha[i] = v / s if s > 0 else np.full(k, 1.0 / k)
    q = np.ones(k)
    out = np.empty_like(alpha)
    for i in range(n - 1, -1, -1):
        v = alpha[i] * q
        s = v.sum()
        out[i] = v / s if s > 0 else alpha[i]
        q = trans[i] @ (q * likelihood[i])
        qs = q.sum()
        if qs > 0:
            q /= qs
    return out


def spline_basis_tensors(knots: np.ndarray, num_controls: int, query_times: np.ndarray, device="cuda"):
    dummy_p = np.zeros((num_controls, 3), dtype=np.float64)
    dummy_r = np.broadcast_to(np.eye(3), (num_controls, 1, 3, 3)).copy()
    curve = AbsoluteMotionCurve(knots, dummy_p, dummy_r)
    b_sparse = curve.basis_sparse(query_times)
    idx = np.clip(np.searchsorted(knots, query_times, side="right") - 4, 0, num_controls - 4)[:, None] + np.arange(4)
    selected = b_sparse[np.arange(len(query_times))[:, None], idx]
    w = selected.toarray() if hasattr(selected, "toarray") else np.asarray(selected)
    w = w.reshape(idx.shape)
    w_t = _t(w, device=device)
    beta_t = w_t.flip(-1).cumsum(-1).flip(-1)[:, 1:]
    return _idx(idx, device=device), w_t, beta_t


def eval_lie_spline(
    p_ctrl: torch.Tensor,
    q_ctrl: torch.Tensor,
    chart: torch.Tensor,
    dp: torch.Tensor,
    dw: torch.Tensor,
    idx: torch.Tensor,
    b_w: torch.Tensor,
    beta_w: torch.Tensor,
):
    p_sel = p_ctrl[idx] + dp[idx]
    pos = (p_sel * b_w.view(len(idx), 4, *([1] * (p_sel.ndim - 2)))).sum(dim=1)
    q_sel = qmul(q_ctrl[idx], qexp(dw[idx]))
    dq = qmul(qconj(q_sel[:, :-1]), q_sel[:, 1:])
    ch = chart[idx[:, :3]]
    dq = dq * torch.where((dq * ch).sum(-1, keepdim=True) >= 0.0, 1.0, -1.0)
    b_view = beta_w.view(len(idx), 3, *([1] * (dq.ndim - 2)))
    ex = qexp(qlog(dq) * b_view)
    quat_out = qmul(qmul(qmul(q_sel[:, 0], ex[:, 0]), ex[:, 1]), ex[:, 2])
    quat_out = quat_out / torch.linalg.vector_norm(quat_out, dim=-1, keepdim=True).clamp_min(1e-8)
    return pos, quat_out, qmatrix(quat_out)


def edge_chart_from_quat_controls(q_ctrl: np.ndarray) -> np.ndarray:
    r = Rotation.from_quat(q_ctrl.reshape(-1, 4)).as_matrix().reshape(*q_ctrl.shape[:-1], 3, 3)
    rel = r[:-1].swapaxes(-1, -2) @ r[1:]
    q = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_quat().reshape(*rel.shape[:-2], 4)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., 3:] < 0.0, -q, q)


def undistort_world_rays(cam, prog_indices: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = float(cam.info["metres_per_scene_unit"])
    C = cam.midpoint["centre"][prog_indices] * scale
    R_cam = cam.midpoint["rotation"][prog_indices]
    fx = cam.midpoint["fx"][prog_indices, None]
    fy = cam.midpoint["fy"][prog_indices, None]
    cx = cam.midpoint["cx"][prog_indices, None]
    cy = cam.midpoint["cy"][prog_indices, None]
    k1 = cam.midpoint["k1"][prog_indices, None]
    k2 = cam.midpoint["k2"][prog_indices, None]
    p1 = cam.midpoint["p1"][prog_indices, None]
    p2 = cam.midpoint["p2"][prog_indices, None]

    x0 = (uv[:, :, 0] - cx) / fx
    y0 = (uv[:, :, 1] - cy) / fy
    x, y = x0.copy(), y0.copy()
    for _ in range(5):
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * k2)
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x0 - dx) / rad
        y = (y0 - dy) / rad
    d_cam = np.stack([x, y, np.ones_like(x)], axis=-1)
    d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)
    d_world = np.einsum("nji,nkj->nki", R_cam, d_cam)
    return C, d_world


def point_to_segment_dist_xy(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=-1), 1e-8)
    t = np.clip(((p - a) * ab).sum(axis=-1) / denom, 0.0, 1.0)
    proj = a + t[..., None] * ab
    return np.linalg.norm(p - proj, axis=-1)


class CoupledBodySkateSolver:
    """GPU solver coupling continuous SMPL-X body splines with dual-endpoint rigid whole-skate splines."""

    def __init__(self, reg_path: Path, bundle_path: Path, device: str = "cuda", *, projection_test=None):
        self.device = device
        self.reg_path = Path(reg_path)
        self.record, all_pts, _, self.cam = calibration(self.reg_path)
        with np.load(bundle_path, allow_pickle=False) as z:
            self.bundle = {k: z[k] for k in z.files}

        b = self.bundle
        self.pts = b["pts"].astype(np.int64)
        self.times = b["times_s"].astype(np.float64)
        self.n = len(self.pts)
        self.prog_indices = b["frame_indices_in_programme"].astype(np.int32)
        np.testing.assert_array_equal(all_pts[self.prog_indices], self.pts)
        self.shots = b["shot_ids"]
        self.shot_cuts = np.r_[True, self.shots[1:] != self.shots[:-1]]
        self.stream_drops = b["stream_drop_mask"].astype(bool) if "stream_drop_mask" in b else np.zeros(self.n, dtype=bool)
        self.pts_gaps = np.r_[True, np.diff(self.pts) != 256]
        self.boots_offscreen = b["boots_offscreen_mask"].astype(bool) if "boots_offscreen_mask" in b else np.zeros(self.n, dtype=bool)
        self.standing_lock = b["standing_lock_mask"].astype(bool) if "standing_lock_mask" in b else np.zeros(self.n, dtype=bool)
        self.spin_zone = b["spin_zone_mask"].astype(bool) if "spin_zone_mask" in b else np.zeros(self.n, dtype=bool)
        self.fast_leg_mask = b["fast_leg_mask"].astype(bool) if "fast_leg_mask" in b else np.zeros(self.n, dtype=bool)
        self.spin_support_foot = b["spin_support_foot"].astype(np.int8) if "spin_support_foot" in b else np.full(self.n, -1, dtype=np.int8)
        self.spin_tomography = b["spin_tomography_mask"].astype(bool) if "spin_tomography_mask" in b else np.zeros(self.n, dtype=bool)
        sp_flex_np = b["spin_flex_mask"].astype(bool) if "spin_flex_mask" in b else self.spin_zone.copy()
        self.sit_fold_np = b["sit_fold_mask"].astype(bool) if "sit_fold_mask" in b else np.zeros(self.n, dtype=bool)
        self.lb_flex_np = b["layback_flex_mask"].astype(bool) if "layback_flex_mask" in b else np.zeros(self.n, dtype=bool)
        ovh_col_np = b["overhead_collar_mask"].astype(bool) if "overhead_collar_mask" in b else (b["grasp_mode"] == 2 if "grasp_mode" in b else np.zeros(self.n, dtype=bool))
        self.spin_flexibility_t = _t(sp_flex_np, device=device, dtype=torch.bool) if sp_flex_np.any() else None
        self.sit_spin_fold_t = _t(self.sit_fold_np, device=device, dtype=torch.bool) if self.sit_fold_np.any() else None
        self.layback_flex_t = _t(self.lb_flex_np, device=device, dtype=torch.bool) if self.lb_flex_np.any() else None
        self.overhead_collar_t = _t(ovh_col_np, device=device, dtype=torch.bool) if ovh_col_np.any() else None
        self.grasp_mode = b["grasp_mode"].astype(np.uint8) if "grasp_mode" in b else np.zeros(self.n, dtype=np.uint8)
        self.grasp_foot = b["grasp_foot"].astype(np.uint8) if "grasp_foot" in b else np.zeros(self.n, dtype=np.uint8)
        self.grasp_span_full = b["grasp_span_full_mask"].astype(bool) if "grasp_span_full_mask" in b else np.zeros(self.n, dtype=bool)
        st_diff_init = np.diff(self.standing_lock.astype(int), prepend=0, append=0)
        self.standing_spans = [
            (int(sa), int(sb))
            for sa, sb in zip(np.flatnonzero(st_diff_init == 1), np.flatnonzero(st_diff_init == -1) - 1)
            if sb >= sa + 2
        ]
        self.hand_support = b["hand_support_mask"].astype(bool) if "hand_support_mask" in b else np.zeros(self.n, dtype=bool)
        self.palm_support_np = b["palm_support_mask"].astype(np.float32) if "palm_support_mask" in b else np.zeros((self.n, 2), dtype=np.float32)
        self.palm_support_t = _t(self.palm_support_np, device=device) if np.any(self.palm_support_np > 0) else None
        self.px_per_m = b["px_per_m"].astype(np.float64) if "px_per_m" in b else np.full(self.n, 240.0, dtype=np.float64)
        self.scale = float(self.cam.info["metres_per_scene_unit"])

        cam_vals = self.cam.midpoint["values"][self.prog_indices]
        self.cam_nodes = camera_nodes(self.cam)
        self.readout_s = self.cam.readout_times(self.prog_indices)
        self.projection_test = None
        if projection_test is not None:
            # Diagnostic only. Add the same image-plane discrepancy at all sensor rows.
            # Keep the source measurements and the registered trajectory immutable.
            from .programme_trajectory_impact import read_offsets
            self.projection_test = read_offsets(projection_test, b, self.record)
            cam_vals = cam_vals.copy()
            cam_vals[:, 18:20] += self.projection_test
            for pose in self.cam_nodes:
                for axis, field in enumerate(("cx", "cy")):
                    pose[field] = pose[field].copy()
                    pose[field][self.prog_indices] += self.projection_test[:, axis]
        self.camera_t = _t(cam_vals, device=device)

        # Skeleton & 24-segment mass geometry
        self.rest = b["rest"].astype(np.float64)
        self.parents = b["parents"].astype(np.int32)
        parents22 = self.parents[:22].copy()
        parents22[0] = 0
        self.bone_t = _t(self.rest[:22] - self.rest[parents22], device=device)
        thigh_vec = self.rest[[4, 5]] - self.rest[[1, 2]]
        shank_vec = self.rest[[7, 8]] - self.rest[[4, 5]]
        thigh_len = np.linalg.norm(thigh_vec, axis=-1)
        shank_len = np.linalg.norm(shank_vec, axis=-1)
        self.thigh_axis_L_t = _t(thigh_vec[0] / thigh_len[0], device=device)
        self.thigh_axis_R_t = _t(thigh_vec[1] / thigh_len[1], device=device)
        self.shin_axis_L_t = _t(shank_vec[0] / shank_len[0], device=device)
        self.shin_axis_R_t = _t(shank_vec[1] / shank_len[1], device=device)
        arm_vec = self.rest[[18, 19]] - self.rest[[16, 17]]
        arm_len = np.linalg.norm(arm_vec, axis=-1)
        self.arm_axis_L_t = _t(arm_vec[0] / arm_len[0], device=device)
        self.arm_axis_R_t = _t(arm_vec[1] / arm_len[1], device=device)
        fa_vec = self.rest[[20, 21]] - self.rest[[18, 19]]
        fa_len = np.linalg.norm(fa_vec, axis=-1)
        self.forearm_axis_L_t = _t(fa_vec[0] / fa_len[0], device=device)
        self.forearm_axis_R_t = _t(fa_vec[1] / fa_len[1], device=device)
        self.max_leg_reach_t = _t(0.997 * (thigh_len + shank_len), device=device)
        self.min_leg_reach_t = _t(np.abs(thigh_len - shank_len) + 0.018, device=device)

        self._prepare_levels(device)

        self.mass_ids = b["mass_ids"].astype(np.int32)
        np.testing.assert_array_equal(self.mass_ids[-2:], [7, 8])
        self.mass_offsets_t = _t(b["mass_offsets"], device=device)
        self.mass_frac_t = _t(b["mass_fraction"], device=device)
        self.mass_inertia_t = _t(b["mass_inertia"], device=device)

        # Limb joint limit basis & stiff-boot ankle envelopes
        basis_np = authored_bases(self.rest)
        self.limit_joints_t = _idx(LIMIT_JOINTS, device=device)
        self.limit_basis_q_t = _t(Rotation.from_matrix(basis_np).as_quat(), device=device)
        self.envelopes = []
        for name in LIMIT_NAMES:
            cfg = DEFAULT_JOINT_ENVELOPES[name.rsplit("_", 1)[-1]]
            self.envelopes.append(
                tuple(_t(np.deg2rad(cfg[k]), device=device) for k in ("flex_degrees", "flex_grid_degrees", "swing_axes_degrees", "scale_degrees"))
            )

        self._prepare_skate_geometry(b, device)

        # 2D body keypoints with shot-local 5-frame median outlier check (preserving smooth fast kicks & flight/spin sweeps)
        pre_jump_zone = np.zeros(self.n, dtype=bool)
        for bracket in b["filmed_jump_brackets_s"]:
            t_take0, t_land1 = float(bracket[0, 0]), float(bracket[1, 1])
            if t_land1 >= self.times[0] and t_take0 <= self.times[-1]:
                pre_jump_zone |= (self.times >= t_take0 - 0.14) & (self.times <= t_land1 + 0.22)
        rapid_leg_zone = self.spin_zone | pre_jump_zone | self.fast_leg_mask

        nid = b["native_joint_ids"].astype(np.int32)
        self.obs_joint_ids_t = _idx(nid, device=device)
        buv = np.nan_to_num(b["body_uv"]).copy()
        body_w = np.where(np.isfinite(b["body_uv"]).all(-1) & (b["body_conf"] > 0.30), b["body_conf"], 0.0)
        for s_id in np.unique(self.shots):
            s_idx = np.flatnonzero(self.shots == s_id)
            if len(s_idx) < 7:
                continue
            for slot in range(13):
                val_local = np.flatnonzero(body_w[s_idx, slot] > 0)
                if len(val_local) >= 4:
                    interp_xy = np.column_stack([
                        np.interp(np.arange(len(s_idx)), val_local, buv[s_idx[val_local], slot, c])
                        for c in range(2)
                    ])
                    med_xy = np.column_stack([median_filter(interp_xy[:, c], size=5) for c in range(2)])
                    dev = np.linalg.norm(buv[s_idx, slot] - med_xy, axis=-1)
                    nb1 = 0.5 * (np.roll(interp_xy, 1, axis=0) + np.roll(interp_xy, -1, axis=0))
                    nb1[0], nb1[-1] = interp_xy[0], interp_xy[-1]
                    lin1 = np.linalg.norm(buv[s_idx, slot] - nb1, axis=-1)
                    has_nb = np.zeros(len(s_idx), dtype=bool)
                    has_nb[1:-1] = (body_w[s_idx[:-2], slot] > 0.25) & (body_w[s_idx[2:], slot] > 0.25)
                    smooth_sweep = (slot >= 9) & has_nb & (lin1 < 28.0)
                    max_dev = np.where(rapid_leg_zone[s_idx] | smooth_sweep, 185.0, 62.0)
                    body_w[s_idx[dev > max_dev], slot] *= 0.04
        # Balanced joint importance: isolated nose outside spins (0.35), live 50 Hz head orbit inside spins (0.95), responsive grasp arms
        joint_imp = np.array([0.35, 1.35, 1.35, 0.95, 0.95, 0.80, 0.80, 1.55, 1.55, 1.75, 1.75, 0.85, 0.85], dtype=np.float32)
        body_w_scaled = body_w * joint_imp[None, :]
        body_w_scaled[self.spin_zone, 0] *= (0.95 / 0.35)
        if np.any(self.grasp_mode > 0):
            body_w_scaled[self.grasp_mode > 0, 3:7] *= 1.65
        self.body_uv_t = _t(buv, device=device)
        self.body_w_t = _t(body_w_scaled, device=device)
        self.body_valid_np = body_w > 0.25
        self.body_uv_np = buv
        # Full-span 2D anatomical foot keypoints [toe_mid, big_toe, heel] inside rigid boots
        self.anat_foot_uv_np = np.nan_to_num(b["foot_kp_uv"]).astype(np.float64)
        self.anat_foot_conf_np = np.where(b["foot_kp_conf"] > 0.25, b["foot_kp_conf"], 0.0).astype(np.float64)
        foot_pt_imp = np.array([1.35, 0.95, 1.40], dtype=np.float32)
        self.anat_foot_uv_t = _t(self.anat_foot_uv_np, device=device)
        self.anat_foot_w_base_t = _t(self.anat_foot_conf_np * foot_pt_imp[None, None, :], device=device)
        self.anat_foot_w_t = self.anat_foot_w_base_t.clone()

        # Self-calibrated 2D ankle cuff height from upright [foot_mid -> ankle -> knee] proportions per skater/boot
        j_off = b["joint_offsets"].astype(np.float32).copy()
        y_cuffs = []
        for f_cal in (0, 1):
            fmid_uv = 0.5 * (self.anat_foot_uv_np[:, f_cal, 0] + self.anat_foot_uv_np[:, f_cal, 2])
            kn_uv, ak_uv = buv[:, 9 + f_cal], buv[:, 11 + f_cal]
            dv_fk = fmid_uv[:, 1] - kn_uv[:, 1]
            cal_ok = (
                (body_w[:, 9 + f_cal] > 0.55)
                & (body_w[:, 11 + f_cal] > 0.55)
                & (self.anat_foot_conf_np[:, f_cal, 0] > 0.45)
                & (self.anat_foot_conf_np[:, f_cal, 2] > 0.45)
                & (dv_fk > 55.0)
                & (np.abs(kn_uv[:, 0] - ak_uv[:, 0]) < 0.35 * np.maximum(ak_uv[:, 1] - kn_uv[:, 1], 1.0))
                & (~self.spin_zone)
                & (~self.boots_offscreen)
            )
            if int(cal_ok.sum()) >= 30:
                frac = (fmid_uv[cal_ok, 1] - ak_uv[cal_ok, 1]) / dv_fk[cal_ok]
                yf = 0.5 * float(self.anat_foot_local[f_cal, 0, 1] + self.anat_foot_local[f_cal, 2, 1])
                yk = float(np.linalg.norm(self.rest[4 + f_cal] - self.rest[7 + f_cal]))
                yc = float(np.clip(np.median(yf + frac * (yk - yf)), 0.014, 0.052))
            else:
                yc = float(np.clip(0.162 + float(self.blade_pts_local[f_cal, 1, 1]), 0.014, 0.052))
            y_cuffs.append(yc)
        j_off[:, 11] = np.array([0.012, y_cuffs[0], 0.006], dtype=np.float32)
        j_off[:, 12] = np.array([-0.008, y_cuffs[1], 0.006], dtype=np.float32)
        self.body_offsets_np = j_off
        self.body_offsets_t = _t(j_off, device=device)

        # Foreground silhouette
        with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
            shaped_v = sm["v_template"] + np.einsum("vck,k->vc", sm["shapedirs"][:, :, :10], b["betas"])
            weights_sm = sm["weights"]
        owner = weights_sm.argmax(axis=1)
        owner22 = np.where(owner >= 22, np.where(owner < 40, 20, 21), owner)
        surf_vids = np.linspace(0, len(shaped_v) - 1, 220).astype(int)
        self.surf_joints_t = _idx(owner22[surf_vids], device=device)
        self.surf_offsets_t = _t(shaped_v[surf_vids] - self.rest[owner22[surf_vids]], device=device)
        self.sil_roi_t = _t(b["sil_roi"], device=device)
        self.sil_dist_t = _t(b["sil_dist_px"], device=device)[:, None]
        self.sil_active_t = _t((b["sil_qual"] > 0.25) & (b["sil_roi"][:, 2] > 20.0), device=device)

        self._prepare_mask(b, device)

        # Optional zero-holdout direct pixel & grasp observations
        fb_obs = b["free_boot_obs"].astype(np.float32) if "free_boot_obs" in b else np.zeros((0, 5), dtype=np.float32)
        self.fb_idx_t = _idx(fb_obs[:, 0].astype(np.int64), device=device) if len(fb_obs) else None
        self.fb_foot_t = _idx(fb_obs[:, 1].astype(np.int64), device=device) if len(fb_obs) else None
        self.fb_uv_t = _t(fb_obs[:, 2:4], device=device) if len(fb_obs) else None
        self.fb_rad_t = _t(np.maximum(fb_obs[:, 4], 8.0), device=device) if len(fb_obs) else None

        st_obs = b["steel_seg_obs"].astype(np.float32) if "steel_seg_obs" in b else np.zeros((0, 6), dtype=np.float32)
        self.st_idx_t = _idx(st_obs[:, 0].astype(np.int64), device=device) if len(st_obs) else None
        self.st_foot_t = _idx(st_obs[:, 1].astype(np.int64), device=device) if len(st_obs) else None
        self.st_p0_t = _t(st_obs[:, 2:4], device=device) if len(st_obs) else None
        self.st_p1_t = _t(st_obs[:, 4:6], device=device) if len(st_obs) else None

        grasp_rows = np.flatnonzero(self.grasp_mode > 0)
        self.grasp_idx_t = _idx(grasp_rows, device=device) if len(grasp_rows) else None
        self.grasp_mode_sub_t = _idx(self.grasp_mode[grasp_rows], device=device) if len(grasp_rows) else None
        self.grasp_foot_sub_t = _idx(self.grasp_foot[grasp_rows], device=device) if len(grasp_rows) else None
        self.grasp_full_sub_t = _t(self.grasp_span_full[grasp_rows], device=device, dtype=torch.bool) if len(grasp_rows) else None

        # Jump airborne, landing toe-roll, and stationary toe-pick fulcrum windows
        self.flight_lock = np.zeros(self.n, dtype=bool)
        self.transition_unsure = np.zeros(self.n, dtype=bool)
        self.impulse_window = np.zeros(self.n, dtype=bool)
        self.jump_spin_zone = np.zeros(self.n, dtype=bool)
        self.jump_prior_relax = np.ones(self.n, dtype=np.float32)
        self.jump_heel_free = np.zeros((self.n, 2), dtype=np.float32)
        for bracket in b["filmed_jump_brackets_s"]:
            t_take0, t_take1 = float(bracket[0, 0]), float(bracket[0, 1])
            t_land0, t_land1 = float(bracket[1, 0]), float(bracket[1, 1])
            if t_land1 < self.times[0] or t_take0 > self.times[-1]:
                continue
            self.flight_lock |= (self.times > t_take1) & (self.times < t_land0)
            self.transition_unsure |= ((self.times >= t_take0 - 0.02) & (self.times <= t_take1 + 0.01))
            self.transition_unsure |= ((self.times >= t_land0 - 0.01) & (self.times <= t_land1 + 0.02))
            self.impulse_window |= ((self.times >= t_take0 - 0.06) & (self.times <= t_take1 + 0.04))
            self.impulse_window |= ((self.times >= t_land0 - 0.04) & (self.times <= t_land1 + 0.06))
            in_j_zone = (self.times >= t_take0 - 0.14) & (self.times <= t_land1 + 0.22)
            self.jump_spin_zone |= in_j_zone
            self.jump_prior_relax[in_j_zone] = 0.20
            liftoff_push = (self.times >= t_take0 - 0.04) & (self.times <= t_take1 + 0.02)
            toe_touch_roll = (self.times >= t_land0 - 0.01) & (self.times <= t_land0 + 0.06)
            self.jump_heel_free[liftoff_push | toe_touch_roll] = 1.0
        self.jump_prior_relax[self.flight_lock] = 0.50

        self.toe_pick_mask_np = np.zeros((self.n, 2), dtype=np.float32)
        if "toe_pick_brackets_s" in b:
            for row in b["toe_pick_brackets_s"]:
                f_id, ts0, ts1 = int(round(row[0])), float(row[1]), float(row[2])
                sel_tp = (self.times >= ts0) & (self.times <= ts1)
                self.toe_pick_mask_np[sel_tp, f_id] = 1.0
                self.jump_heel_free[sel_tp, f_id] = 1.0
        self.toe_pick_w_t = _t(self.toe_pick_mask_np, device=device)

        # Geometric kneeling / knee-slide detector (horizontal shin at ice level outside spins/jumps/hand-support/offscreen)
        kn_v_sm = np.zeros((self.n, 2), dtype=np.float64)
        ank_v_sm = np.full((self.n, 2), 1000.0, dtype=np.float64)
        for f_k in (0, 1):
            for s_id in np.unique(self.shots):
                sel_s = np.flatnonzero(self.shots == s_id)
                vk = np.flatnonzero(self.body_valid_np[sel_s, 9 + f_k])
                va = np.flatnonzero(self.body_valid_np[sel_s, 11 + f_k])
                if len(vk) >= 3:
                    kn_v_sm[sel_s, f_k] = median_filter(np.interp(np.arange(len(sel_s)), vk, buv[sel_s[vk], 9 + f_k, 1]), size=7)
                if len(va) >= 3:
                    ank_v_sm[sel_s, f_k] = median_filter(np.interp(np.arange(len(sel_s)), va, buv[sel_s[va], 11 + f_k, 1]), size=5)
        ice_v_ref = np.maximum(ank_v_sm[:, 0], ank_v_sm[:, 1])
        self.knee_down_np = np.zeros((self.n, 2), dtype=np.float32)
        valid_kd_zone = (~self.spin_zone) & (~self.boots_offscreen) & (~self.jump_spin_zone) & (~self.hand_support)
        for f_k in (0, 1):
            shin_dv_m = (ank_v_sm[:, f_k] - kn_v_sm[:, f_k]) / np.maximum(self.px_per_m, 120.0)
            near_ice_m = (ice_v_ref - kn_v_sm[:, f_k]) / np.maximum(self.px_per_m, 120.0)
            kd_raw = np.clip((0.075 - shin_dv_m) / 0.038, 0.0, 1.0) * np.clip((0.075 - near_ice_m) / 0.038, 0.0, 1.0) * valid_kd_zone
            kd_sm = gaussian_filter1d(median_filter(kd_raw, size=5), sigma=1.0).astype(np.float32)
            kd_sm[kd_sm < 0.02] = 0.0
            self.knee_down_np[:, f_k] = kd_sm
        if "knee_contact_mask" in b and np.any(b["knee_contact_mask"] > 0):
            self.knee_down_np = np.maximum(self.knee_down_np, b["knee_contact_mask"].astype(np.float32))
        self.knee_down_t = _t(self.knee_down_np, device=device)

        # GVHMR priors: keep natural upper-body prior intact everywhere; only relax lower limbs during jumps!
        self.prior_root_np = b["prior_root"].astype(np.float64)
        self.prior_local_np = b["prior_local"].astype(np.float64)
        self.prior_q21_t = _t(align_quaternion_signs(rot_to_quat_np(self.prior_local_np)), device=device)
        self.prior_root_q_t = _t(align_quaternion_signs(rot_to_quat_np(self.prior_root_np)[:, None])[:, 0], device=device)
        dq_prior = qmul(qconj(self.prior_q21_t[:-1]), self.prior_q21_t[1:])
        self.prior_omega21_t = qlog(dq_prior) / DT_S

        # Detect rare unphysical monocular front/back flips in GVHMR prior_root (>16 rad/s outside spins/jumps):
        dq_pr_root = Rotation.from_matrix(np.einsum("nij,nik->njk", self.prior_root_np[:-1], self.prior_root_np[1:])).as_rotvec()
        om_pr_root = np.r_[0.0, np.linalg.norm(dq_pr_root, axis=-1) / DT_S]
        om_pr_root[self.shot_cuts | self.stream_drops] = 0.0
        self.root_glitch_np = gaussian_filter1d(
            ((om_pr_root > 16.0) & (~self.spin_zone) & (~self.jump_spin_zone) & (~self.hand_support)).astype(np.float64), 3.0
        )

        sigma_deg = np.array([
            24.0, 24.0, 11.5,   # L_hip, R_hip, spine1
            26.0, 26.0, 11.5,   # L_knee, R_knee, spine2
            38.0, 38.0, 11.5,   # L_ankle, R_ankle, spine3 (barefoot GVHMR ankle relaxed so 2D foot+blade govern!)
            36.0, 36.0, 12.5,   # L_foot, R_foot, neck
            12.0, 12.0, 14.5,   # L_collar, R_collar, head
            18.0, 18.0, 20.0, 20.0, 22.0, 22.0,
        ], dtype=np.float32)
        inv_var_j = 1.0 / (np.deg2rad(sigma_deg) ** 2)
        w_pose = np.broadcast_to(inv_var_j[None, :], (self.n, 21)).copy()
        spin_leg_rel = np.where(self.spin_tomography, 0.78, 0.35)
        limb_relax = np.where(self.jump_spin_zone, self.jump_prior_relax, np.where(self.spin_zone, spin_leg_rel, 1.0))
        w_pose[:, [0, 1, 3, 4, 6, 7]] *= limb_relax[:, None]
        w_pose[self.spin_zone & (~self.spin_tomography), 15:21] *= 0.40
        w_pose[self.spin_tomography, 15:21] *= 0.85
        has_grasp = self.grasp_mode > 0
        if has_grasp.any():
            w_pose[has_grasp, 15:21] *= 0.18
            w_pose[has_grasp, 13:15] *= 0.35
        deep_spin_bend = self.sit_fold_np | self.lb_flex_np | has_grasp
        torso_boost = np.where(
            deep_spin_bend, 0.85, np.where(self.spin_tomography, 1.45, np.where(self.spin_zone, 1.05, 2.20))
        )[:, None]
        w_pose[:, [2, 5, 8, 11, 12, 13, 14]] *= torso_boost
        self.prior_inv_var_t = _t(w_pose, device=device)
        root_w_base = np.where(self.root_glitch_np > 0.08, 0.15, 1.0)
        spin_root_w = np.where(self.spin_tomography, 1.45, 0.50)
        root_w_np = np.where(self.jump_spin_zone, 0.35, np.where(self.spin_zone, spin_root_w, root_w_base)).astype(np.float32)
        self.prior_root_w_t = _t(root_w_np, device=device)
        self.flight_lock_t = _t(self.flight_lock, device=device, dtype=torch.bool)
        self.spin_zone_t = _t(self.spin_zone.astype(np.float32), device=device)
        self.standing_d2_w_t = _t(self.standing_lock[1:-1].astype(np.float32), device=device)

        # Per-joint angular-velocity prior weights: C2 continuous across camera cuts; relax (never sever!) on 1-frame stream drops!
        bad_step1 = self.pts_gaps
        drop_step1 = self.stream_drops[1:]
        vel_w_21 = np.ones((self.n - 1, 21), dtype=np.float32)
        j_rel_step = np.minimum(limb_relax[:-1], limb_relax[1:])
        vel_w_21[:, [0, 1, 3, 4, 6, 7, 15, 16, 17, 18, 19, 20]] *= j_rel_step[:, None]
        vel_w_21[:, [6, 7, 9, 10]] *= 0.18
        vel_w_21[drop_step1] *= 0.25
        vel_w_21[bad_step1[1:]] = 0.0
        self.prior_vel_w21_t = _t(vel_w_21, device=device)

        # 3D World Finite-difference masks: C2 continuous across camera cuts; scale by 0.25 (dt=2*DT_S) across stream drops so SO(3) never flips 180°!
        bad_d2 = bad_step1[1:-1] | bad_step1[2:]
        drop_d2 = self.stream_drops[1:-1] | self.stream_drops[2:]
        d2_step_scale = np.where(bad_d2, 0.0, np.where(drop_d2, 0.25, 1.0))
        bad_s3 = (
            bad_step1[1:-5] | bad_step1[2:-4] | bad_step1[3:-3]
            | bad_step1[4:-2] | bad_step1[5:-1] | bad_step1[6:]
        )
        drop_s3 = (
            self.stream_drops[1:-5] | self.stream_drops[2:-4] | self.stream_drops[3:-3]
            | self.stream_drops[4:-2] | self.stream_drops[5:-1] | self.stream_drops[6:]
        )
        s3_step_scale = np.where(bad_s3, 0.0, np.where(drop_s3, 0.35, 1.0))
        self.valid_d2_t = _t(d2_step_scale.astype(np.float32), device=device)

        grounded_acc = np.where((~self.flight_lock[1:-1]) & (~self.impulse_window[1:-1]), d2_step_scale, 0.0)
        self.grounded_acc_w_t = _t(grounded_acc.astype(np.float32), device=device)
        horiz_w = np.where(self.flight_lock[1:-1], 0.0, d2_step_scale * np.where(self.impulse_window[1:-1], 0.85, 1.0))
        self.horiz_acc_w_t = _t(horiz_w.astype(np.float32), device=device)
        self.impulse_d2_w_t = _t((self.impulse_window[1:-1].astype(np.float64) * d2_step_scale).astype(np.float32), device=device)

        imp3 = self.impulse_window[:-6] | self.impulse_window[2:-4] | self.impulse_window[4:-2] | self.impulse_window[6:]
        self.stride3_jerk_w_t = _t((s3_step_scale * np.where(imp3, 0.12, 1.0)).astype(np.float32), device=device)
        self.stride3_horiz_jerk_w_t = _t((s3_step_scale * np.where(imp3, 0.28, 1.0)).astype(np.float32), device=device)

        self.rot_d2_valid_np = d2_step_scale.astype(np.float32)
        bad_d3 = bad_step1[1:-2] | bad_step1[2:-1] | bad_step1[3:]
        drop_d3 = self.stream_drops[1:-2] | self.stream_drops[2:-1] | self.stream_drops[3:]
        d3_step_scale = np.where(bad_d3, 0.0, np.where(drop_d3, 0.125, 1.0))
        self.rot_d3_valid_t = _t(d3_step_scale.astype(np.float32), device=device)

        pelv_sc = np.where(self.jump_spin_zone[1:-1], 240.0, np.where(self.spin_zone[1:-1], 140.0, 22.0))
        body_sc = np.broadcast_to(np.full(22, 22.0, dtype=np.float64), (self.n - 2, 22)).copy()
        body_sc[:, 0] = pelv_sc
        body_sc[:, [3, 6, 9, 12, 13, 14, 15]] = np.where(self.spin_zone[1:-1, None], 22.0, 16.0)
        # In pelvis-local coordinates, spin holds are quasi-static (Pelvis Root j=0 carries the world spin!),
        # so local lower-limb accelerations in spin_zone stay tight (18 rad/s^2) to prevent within-spin leg thrashing!
        for j_leg in (1, 2, 4, 5):
            body_sc[:, j_leg] = np.where(self.jump_spin_zone[1:-1], 48.0, np.where(self.spin_zone[1:-1], 18.0, 20.0))
        for j_arm in (16, 17, 18, 19, 20, 21):
            body_sc[:, j_arm] = np.where(self.jump_spin_zone[1:-1], 48.0, np.where(self.spin_zone[1:-1], 32.0, 22.0))
        body_sc[:, [7, 8]] = np.where(self.jump_spin_zone[1:-1, None] | self.spin_zone[1:-1, None], 68.0, 62.0)
        self.body_alpha_inv_sc2_t = _t((self.rot_d2_valid_np[:, None] / (body_sc ** 2)).astype(np.float32), device=device)

        # Axis-separated skate local angular acceleration & jerk scales (exact v2 12.5/90.0 quadratic stability):
        sk_sc_pitch = np.where(self.jump_spin_zone[1:-1], 75.0, np.where(self.spin_zone[1:-1], 85.0, 62.0))
        sk_sc_yaw = np.where(self.jump_spin_zone[1:-1], 65.0, np.where(self.spin_zone[1:-1], 85.0, 12.5))
        sk_sc_roll = np.where(self.jump_spin_zone[1:-1], 65.0, np.where(self.spin_zone[1:-1], 85.0, 14.0))
        sk_sc_vec = np.stack([sk_sc_pitch, sk_sc_yaw, sk_sc_roll], axis=-1)[:, None, :]
        self.skate_alpha_w_t = _t((self.rot_d2_valid_np[:, None, None] / (sk_sc_vec ** 2)).astype(np.float32), device=device)

        sk_jrk_pitch = np.where(self.jump_spin_zone[1:-2], 360.0, np.where(self.spin_zone[1:-2], 380.0, 320.0))
        sk_jrk_yaw = np.where(self.jump_spin_zone[1:-2], 320.0, np.where(self.spin_zone[1:-2], 380.0, 90.0))
        sk_jrk_roll = np.where(self.jump_spin_zone[1:-2], 320.0, np.where(self.spin_zone[1:-2], 380.0, 100.0))
        sk_jrk_vec = np.stack([sk_jrk_pitch, sk_jrk_yaw, sk_jrk_roll], axis=-1)[:, None, :]
        self.skate_jerk_w_t = _t((d3_step_scale[:, None, None] / (sk_jrk_vec ** 2)).astype(np.float32), device=device)

        # Relative shin-to-skate (q_eff) angular velocity & acceleration weights: stops boot chatter without damping spins/twizzles
        d1_step_scale = np.where(bad_step1[1:], 0.0, np.where(drop_step1, 0.5, 1.0))
        imp_d1 = self.impulse_window[:-1] | self.impulse_window[1:]
        eff_vel_sc = np.stack([
            np.where(imp_d1, 18.0, 9.5),
            np.where(imp_d1, 7.5, 4.2),
            np.where(imp_d1, 8.0, 4.5),
        ], axis=-1)[:, None, :]
        self.eff_ank_vel_w_t = _t((d1_step_scale[:, None, None] / (eff_vel_sc ** 2)).astype(np.float32), device=device)
        eff_acc_sc = np.stack([
            np.where(self.jump_spin_zone[1:-1], 75.0, 38.0),
            np.where(self.jump_spin_zone[1:-1], 32.0, 18.0),
            np.where(self.jump_spin_zone[1:-1], 35.0, 20.0),
        ], axis=-1)[:, None, :]
        self.eff_ank_acc_w_t = _t((self.rot_d2_valid_np[:, None, None] / (eff_acc_sc ** 2)).astype(np.float32), device=device)

        t_lo, t_hi = self.times[0] - 0.03, self.times[-1] + 0.03
        spin_intervals = []
        if self.spin_zone.any():
            sp_diff = np.diff(self.spin_zone.astype(int), prepend=0, append=0)
            s_starts = np.flatnonzero(sp_diff == 1)
            s_ends = np.flatnonzero(sp_diff == -1) - 1
            spin_intervals = [(float(self.times[a]) - 0.15, float(self.times[b_i]) + 0.15) for a, b_i in zip(s_starts, s_ends)]

        def build_adaptive_breaks(coarse_dt: float, fine_dt: float) -> np.ndarray:
            pts_b = [t_lo]
            t_cur = t_lo
            while t_cur < t_hi - 1e-6:
                in_fast = False
                for br in b["filmed_jump_brackets_s"]:
                    if (float(br[0, 0]) - 0.22) <= t_cur <= (float(br[1, 1]) + 0.30):
                        in_fast = True
                        break
                if not in_fast:
                    for sa, sb in spin_intervals:
                        if sa <= t_cur <= sb:
                            in_fast = True
                            break
                step = fine_dt if in_fast else coarse_dt
                t_cur = min(t_hi, t_cur + step)
                if t_hi - t_cur < 0.5 * step:
                    t_cur = t_hi
                pts_b.append(t_cur)
            return np.unique(np.round(pts_b, 6))

        breaks_p = build_adaptive_breaks(0.065, 0.032)
        breaks_s = build_adaptive_breaks(0.048, 0.024)
        self.knots_p = clamped_cubic_knots(breaks_p)
        self.greville_p = greville_times(self.knots_p)
        self.mp = len(self.greville_p)

        self.knots = clamped_cubic_knots(breaks_s)
        self.greville = greville_times(self.knots)
        self.m = len(self.greville)

        mid_times = 0.5 * (self.times[:-1] + self.times[1:])
        self.idx_p_exp, self.b_p_exp, _ = spline_basis_tensors(self.knots_p, self.mp, self.times, device=device)
        self.idx_p_mid, self.b_p_mid, _ = spline_basis_tensors(self.knots_p, self.mp, mid_times, device=device)
        self.idx_exp, self.b_exp, self.beta_exp = spline_basis_tensors(self.knots, self.m, self.times, device=device)
        self.idx_mid, self.b_mid, self.beta_mid = spline_basis_tensors(self.knots, self.m, mid_times, device=device)

        self._init_monocular_foot_lift_cues()
        self._initialize_controls()

    def _prepare_levels(self, device):
        self.levels = []
        depth = np.zeros(22, dtype=int)
        for j in range(1, 22):
            depth[j] = depth[self.parents[j]] + 1
        order = np.argsort(depth, kind="stable")
        self.reorder_t = _idx(np.argsort(order), device=device)
        for lev in range(1, depth.max() + 1):
            ch = order[depth[order] == lev]
            par = order[depth[order] == lev - 1]
            self.levels.append((_idx(ch, device=device), _idx([int(np.where(par == self.parents[j])[0][0]) for j in ch], device=device)))

    def _prepare_skate_geometry(self, b, device):
        # Whole-skate geometry + Explicit 4-station blade endpoints [B_tail, B_mid, B_front, B_pick]
        self.mount_local = b["mount_local_m"].astype(np.float64)
        self.skate_mesh_local = b["skate_mesh_local_m"].astype(np.float64)
        self.skate_faces = b["skate_mesh_faces"].astype(np.int32)
        self.skate_parts = b["skate_mesh_parts"]
        self.anat_foot_local = b["anat_foot_local_m"].astype(np.float64)
        self.blade_pts_local = b["blade_pts_local_m"].astype(np.float64)
        self.blade_pts_local_t = _t(self.blade_pts_local, device=device)
        self.rocker_clear_np = b["blade_rocker_clear_m"].astype(np.float64)
        self.rocker_clear_t = _t(self.rocker_clear_np, device=device)

        steel_mask = np.isin(self.skate_parts, ("steel_runner", "toe_pick_head"))
        steel_vids = np.unique(self.skate_faces[steel_mask])
        upper_vids = np.unique(self.skate_faces[self.skate_parts == "upper"])
        rng = np.random.default_rng(20261206)
        dirs_3d = rng.normal(size=(3, 160))
        dirs_3d /= np.linalg.norm(dirs_3d, axis=0, keepdims=True)

        steel_pts, support_pts, collar_pts, coll_pts = [], [], [], []
        for f in range(2):
            v = self.skate_mesh_local[f]
            sv = v[steel_vids]
            steel_pts.append(sv[ConvexHull(sv).vertices])

            v_low = v[v[:, 1] <= -0.012]
            hull_ids = ConvexHull(v_low).vertices
            sel = np.unique(hull_ids[(v_low[hull_ids] @ dirs_3d).argmax(axis=0)])
            pick = sel[np.linspace(0, len(sel) - 1, 72).astype(int)] if len(sel) >= 72 else np.pad(sel, (0, 72 - len(sel)), mode="edge")
            support_pts.append(v_low[pick])

            uv_upper = v[upper_vids]
            collar_pts.append(uv_upper[uv_upper[:, 1] >= np.quantile(uv_upper[:, 1], 0.82)].mean(axis=0))

            coll_pts.append(np.vstack([
                self.mount_local[f],
                self.blade_pts_local[f],
                0.5 * (self.mount_local[f, 1] + self.mount_local[f, 2])[None],
            ]))

        max_steel = max(len(x) for x in steel_pts)
        steel_pad = np.stack([np.pad(x, ((0, max_steel - len(x)), (0, 0)), mode="edge") for x in steel_pts])
        self.steel_hull_t = _t(steel_pad, device=device)
        self.coll_local_t = _t(np.stack(coll_pts), device=device)
        boot_hull_np = np.concatenate([np.stack(collar_pts)[:, None], np.stack(support_pts)], axis=1)
        self.boot_hull_t = _t(boot_hull_np, device=device)
        self.shoe_proj_local = np.concatenate([
            np.stack(collar_pts)[:, None],
            self.anat_foot_local,
            np.stack(support_pts),
        ], axis=1)
        self.shoe_proj_local_t = _t(self.shoe_proj_local, device=device)

    def _prepare_mask(self, b, device):
        # 16-direction 2D whole-shoe lower support bounds + outward overlap directions & joint union
        angles16 = np.arange(16) * (np.pi / 8.0)
        dirs16 = np.stack([np.cos(angles16), np.sin(angles16)], axis=1).astype(np.float32)
        self.dirs16_t = _t(dirs16, device=device)
        c_uv = np.where(np.isfinite(b["contours_uv"]), b["contours_uv"], 0.0)
        u_uv = np.where(np.isfinite(b["union_uv"]), b["union_uv"], 0.0)
        self.ext_mask_t = _t((c_uv @ dirs16.T).max(axis=2), device=device)
        self.ext_union_t = _t((u_uv @ dirs16.T).max(axis=1), device=device)
        self.mask_mode_t = _idx(b["mask_mode"], device=device)
        self.mask_conf_t = _t(b["mask_conf"], device=device)
        u_val = b["union_valid"].astype(bool) if "union_valid" in b else np.isfinite(b["union_uv"]).all(axis=(1, 2))
        self.union_valid_t = _t(u_val.astype(np.float32), device=device)
        out_dir_np = b["mask_outward_dir"].astype(np.float32) if "mask_outward_dir" in b else np.zeros((self.n, 2, 2), dtype=np.float32)
        out_norm = np.linalg.norm(out_dir_np, axis=-1) > 0.5
        out_dot = np.einsum("nfd,kd->nfk", out_dir_np, dirs16)
        self.mask_is_outward_t = _t((out_norm[:, :, None] & (out_dot > 0.22)), device=device, dtype=torch.bool)

    def _mask_errors(self, shin_up, uv_support, *, inner=None):
        dot_up = torch.einsum("nfd,kd->nfk", shin_up.detach(), self.dirs16_t)
        dir_keep = torch.sigmoid((0.08 - dot_up) / 0.08)
        ext_pred = torch.einsum("nfvd,kd->nfvk", uv_support, self.dirs16_t).amax(dim=2)
        diff_own = ext_pred - self.ext_mask_t
        # A partially resolved sole can end anywhere between leather and steel.
        if inner is not None:
            diff_own = diff_own.clamp_max(0) + (inner - self.ext_mask_t).clamp_min(0)
        diff_uni = ext_pred - self.ext_union_t[:, None, :]
        mode = self.mask_mode_t[:, :, None]
        # When boots partially overlap (mode == 2), outward directions away from the other boot match `diff_own` two-sided!
        res_mode2 = torch.where(self.mask_is_outward_t, diff_own, diff_uni.clamp_min(0.0))
        res_mask = torch.zeros_like(diff_own)
        res_mask = torch.where(mode == 1, diff_own, res_mask)
        res_mask = torch.where(mode == 2, res_mode2, res_mask)
        res_mask = torch.where(mode == 3, diff_own.clamp_max(0.0), res_mask)
        return ext_pred, dir_keep, mode, res_mask

    def _init_monocular_foot_lift_cues(self):
        """Precompute monocular prior blade-lift & 2D ray-to-ice dual-foot span cues for both global and local solvers."""
        b = self.bundle
        body_dict = dict(
            rest=self.rest, parents=self.parents,
            mass_ids=self.mass_ids, mass_offsets=b["mass_offsets"], mass_fraction=b["mass_fraction"],
        )
        local55 = np.broadcast_to(np.eye(3), (self.n, 55, 3, 3)).copy()
        local55[:, 0] = self.prior_root_np
        local55[:, 1:22] = self.prior_local_np
        j_rel, r_rel, gear_rel, _ = evaluate_fk(np.zeros((self.n, 3)), local55, body_dict, self.mount_local)
        foot_mid_uv = 0.5 * (self.anat_foot_uv_np[:, :, 0] + self.anat_foot_uv_np[:, :, 2])
        foot_mid_ok = (self.anat_foot_conf_np[:, :, 0] > 0.30) & (self.anat_foot_conf_np[:, :, 2] > 0.30)
        shift = 0.0 if self.projection_test is None else self.projection_test[:, None]
        C_cam, d_body = undistort_world_rays(self.cam, self.prog_indices, np.nan_to_num(b["body_uv"]) - shift)
        _, d_foot = undistort_world_rays(self.cam, self.prog_indices, foot_mid_uv - shift)
        anat_mid_local = 0.5 * (self.anat_foot_local[:, 0] + self.anat_foot_local[:, 2])

        self.dz_pri_ank_np = np.stack([
            j_rel[:, 7, 2] - j_rel[:, 8, 2],
            j_rel[:, 8, 2] - j_rel[:, 7, 2],
        ], axis=-1)
        blade_z_rel_foot = gear_rel[:, :, 3:, 2].min(axis=2)
        self.dz_pri_blade_np = blade_z_rel_foot - blade_z_rel_foot.min(axis=1, keepdims=True)
        self.d_lr_pri_np = np.linalg.norm(j_rel[:, 7, :2] - j_rel[:, 8, :2], axis=-1)
        z_fm = (anat_mid_local[:, 1] - self.blade_pts_local[:, 1, 1]) + 0.003
        lam_fm = (z_fm[None, :] - C_cam[:, None, 2]) / np.minimum(d_foot[:, :, 2], -0.04)
        x_ice_fm = C_cam[:, None, :2] + lam_fm[:, :, None] * d_foot[:, :, :2]
        z_ak = np.array([
            float(self.body_offsets_np[0, 11, 1] - self.blade_pts_local[0, 1, 1]),
            float(self.body_offsets_np[0, 12, 1] - self.blade_pts_local[1, 1, 1]),
        ]) + 0.003
        lam_ak = (z_ak[None, :] - C_cam[:, None, 2]) / np.minimum(d_body[:, 11:13, 2], -0.04)
        x_ice_ak = C_cam[:, None, :2] + lam_ak[:, :, None] * d_body[:, 11:13, :2]
        use_fm = foot_mid_ok & (d_foot[:, :, 2] < -0.045) & (lam_fm > 3.0) & (lam_fm < 75.0)
        use_ak = self.body_valid_np[:, 11:13] & (d_body[:, 11:13, 2] < -0.045) & (lam_ak > 3.0) & (lam_ak < 75.0)
        x_ice_best = np.where(use_fm[:, :, None], x_ice_fm, x_ice_ak)
        both_ice_ok = (use_fm[:, 0] | use_ak[:, 0]) & (use_fm[:, 1] | use_ak[:, 1])
        self.d_lr_ice_np = np.where(both_ice_ok, np.linalg.norm(x_ice_best[:, 0] - x_ice_best[:, 1], axis=-1), 99.0)
        self._init_prior_cache = (j_rel, r_rel, gear_rel, foot_mid_uv, foot_mid_ok, C_cam, d_body, d_foot, anat_mid_local)

    def _proj_midpoint(self, xyz: torch.Tensor, sl=slice(None)) -> torch.Tensor:
        c = self.camera_t[sl]
        ray = torch.einsum("nij,nvj->nvi", c[:, 4:13].reshape(-1, 3, 3), xyz / self.scale - c[:, None, 13:16])
        z = ray[:, :, 2:].clamp_min(0.15 / self.scale)
        xy = ray[:, :, :2] / z
        x, y = xy.unbind(-1)
        r2 = x * x + y * y
        k1, k2, p1, p2 = c[:, 20:, None].unbind(1)
        rad = 1.0 + r2 * (k1 + r2 * k2)
        u = c[:, 16, None] * (x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)) + c[:, 18, None]
        v = c[:, 17, None] * (y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y) + c[:, 19, None]
        return torch.stack([u, v], dim=-1)

    def _fk_body(self, P: torch.Tensor, local_R: torch.Tensor):
        pos = [P[:, None]]
        rot = [local_R[:, :1]]
        for ch, par in self.levels:
            r = rot[-1][:, par]
            pos.append(pos[-1][:, par] + mv(r, self.bone_t[ch]))
            rot.append(r @ local_R[:, ch])
        return torch.cat(pos, dim=1)[:, self.reorder_t], torch.cat(rot, dim=1)[:, self.reorder_t]

    def _initialize_controls(self):
        b = self.bundle
        j_rel, r_rel, gear_rel, foot_mid_uv, foot_mid_ok, C_cam, d_body, d_foot, anat_mid_local = self._init_prior_cache

        blade_z_rel = gear_rel[:, :, 3:, 2].min(axis=(1, 2))
        knee_z_rel = j_rel[:, [4, 5], 2].min(axis=1) - 0.038
        has_kd_init = self.knee_down_np.max(axis=1) > 0.35
        pz_clip = np.where(has_kd_init, np.clip(-np.minimum(blade_z_rel, knee_z_rel), 0.30, 1.02), np.clip(-blade_z_rel, 0.58, 1.02))
        if self.hand_support.any():
            pz_clip[self.hand_support] = np.clip(b["pelvis_init_world_m"][self.hand_support, 2], 0.35, 1.15)
        pz_est = gaussian_filter1d(pz_clip, 2.5)

        nid = b["native_joint_ids"]
        marker_rel = j_rel[:, nid] + np.einsum("nkij,nkj->nki", r_rel[:, nid], self.body_offsets_np)
        foot_rel = j_rel[:, [7, 8]] + np.einsum("nfij,fj->nfi", r_rel[:, [7, 8]], anat_mid_local)

        px_obs = np.zeros((self.n, 2), dtype=np.float64)
        obs_ok = np.zeros(self.n, dtype=bool)
        steep_dz = np.zeros(self.n, dtype=np.float64)
        use_slots = [1, 2, 7, 8, 9, 10, 11, 12]
        p_init_xy = b["pelvis_init_world_m"][:, :2].astype(np.float64)
        cam_to_init = p_init_xy - C_cam[:, :2]
        u_cam_xy = cam_to_init / np.maximum(np.linalg.norm(cam_to_init, axis=-1, keepdims=True), 1e-4)
        init_in_rink = (np.abs(p_init_xy[:, 0]) < 30.0) & (np.abs(p_init_xy[:, 1]) < 15.5)
        for i in range(self.n):
            dz_cands = []
            for f in (0, 1):
                if foot_mid_ok[i, f]:
                    dz_cands.append(-float(d_foot[i, f, 2]))
            for sa in (11, 12):
                if b["body_conf"][i, sa] > 0.40 and np.isfinite(b["body_uv"][i, sa]).all():
                    dz_cands.append(-float(d_body[i, sa, 2]))
            steep_dz[i] = max(dz_cands) if dz_cands else 0.0

            if self.flight_lock[i]:
                continue
            if self.boots_offscreen[i] or self.spin_zone[i] or self.hand_support[i]:
                px_obs[i] = p_init_xy[i]
                obs_ok[i] = True
                continue
            ests = []
            valid_f = [f for f in (0, 1) if foot_mid_ok[i, f] and d_foot[i, f, 2] < -0.052]
            if len(valid_f) == 2 and self.standing_lock[i] and self.d_lr_ice_np[i] < 0.90:
                for f_v in valid_f:
                    z_foot_mid = float(anat_mid_local[f_v, 1] - self.blade_pts_local[f_v, 1, 1]) + 0.003
                    lam_f = (z_foot_mid - C_cam[i, 2]) / d_foot[i, f_v, 2]
                    if 3.5 < lam_f < 70.0:
                        xy_f = np.clip(C_cam[i, :2] + lam_f * d_foot[i, f_v, :2] - foot_rel[i, f_v, :2], [-29.8, -14.8], [29.8, 14.8])
                        ests.extend([xy_f, xy_f])
            elif valid_f:
                low_f = max(valid_f, key=lambda f: foot_mid_uv[i, f, 1])
                z_foot_mid = float(anat_mid_local[low_f, 1] - self.blade_pts_local[low_f, 1, 1]) + 0.003
                lam_f = (z_foot_mid - C_cam[i, 2]) / d_foot[i, low_f, 2]
                if 3.5 < lam_f < 70.0:
                    xy_f = np.clip(C_cam[i, :2] + lam_f * d_foot[i, low_f, :2] - foot_rel[i, low_f, :2], [-29.8, -14.8], [29.8, 14.8])
                    ests.extend([xy_f, xy_f, xy_f, xy_f])
            has_ice_ref = bool(ests) or any(
                b["body_conf"][i, sa] > 0.40 and np.isfinite(b["body_uv"][i, sa]).all() and d_body[i, sa, 2] < -0.052
                for sa in (11, 12)
            )
            for s in use_slots:
                min_dz = (-0.052 if s >= 11 else -0.140) if has_ice_ref else -0.065
                if b["body_conf"][i, s] > 0.40 and np.isfinite(b["body_uv"][i, s]).all() and d_body[i, s, 2] < min_dz:
                    z_target = pz_est[i] + marker_rel[i, s, 2]
                    lam = (z_target - C_cam[i, 2]) / d_body[i, s, 2]
                    if 3.5 < lam < 70.0:
                        xy_b = np.clip(C_cam[i, :2] + lam * d_body[i, s, :2] - marker_rel[i, s, :2], [-29.8, -14.8], [29.8, 14.8])
                        ests.extend([xy_b, xy_b] if s >= 11 else [xy_b])
            if ests:
                xy_med = np.median(np.asarray(ests), axis=0)
                if steep_dz[i] < 0.11 and init_in_rink[i]:
                    w_gr = float(np.clip((0.11 - steep_dz[i]) / 0.06, 0.0, 0.85))
                    rad_diff = float(np.dot(p_init_xy[i] - xy_med, u_cam_xy[i]))
                    xy_med = xy_med + w_gr * rad_diff * u_cam_xy[i]
                px_obs[i] = xy_med
                obs_ok[i] = True
            elif init_in_rink[i]:
                px_obs[i] = p_init_xy[i]
                obs_ok[i] = True

        good_i = np.flatnonzero(obs_ok)
        for c in range(2):
            px_obs[:, c] = median_filter(np.interp(np.arange(self.n), good_i, px_obs[good_i, c]), size=5)

        # Unify world XY anchor across any stationary hold (including across shot cuts into lower_body_crop close-ups!)
        for sa, sb in self.standing_spans:
            vis_st = np.arange(sa, sb + 1)[~self.boots_offscreen[sa : sb + 1]]
            ref_st = vis_st if len(vis_st) >= 2 else np.arange(sa, sb + 1)
            med_xy_st = np.median(px_obs[ref_st], axis=0)
            px_obs[sa : sb + 1] = med_xy_st
            p_init_xy[sa : sb + 1] = med_xy_st

        p_raw = np.column_stack([px_obs, pz_est])
        for bracket in b["filmed_jump_brackets_s"]:
            t0_j, t1_j = float(bracket[0, 1]), float(bracket[1, 0])
            if t1_j < self.times[0] or t0_j > self.times[-1]:
                continue
            i0 = max(0, int(np.searchsorted(self.times, t0_j)) - 1)
            i1 = min(self.n - 1, int(np.searchsorted(self.times, t1_j)) + 1)
            dur = self.times[i1] - self.times[i0]
            u = (self.times[i0 : i1 + 1] - self.times[i0]) / max(dur, 1e-4)
            p_raw[i0 : i1 + 1, :2] = (1.0 - u[:, None]) * p_raw[i0, :2] + u[:, None] * p_raw[i1, :2]
            dt_f = self.times[i0 : i1 + 1] - 0.5 * (self.times[i0] + self.times[i1])
            apex_add = 0.5 * GRAVITY_M_S2 * ((0.5 * dur) ** 2 - dt_f ** 2)
            p_raw[i0 : i1 + 1, 2] = (1.0 - u) * p_raw[i0, 2] + u * p_raw[i1, 2] + apex_add

        D2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(self.n - 2, self.n), format="csc") / (DT_S ** 2)
        D3 = diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(self.n - 3, self.n), format="csc") / (DT_S ** 3)
        bad_step1 = self.pts_gaps
        bad2 = bad_step1[1:-1] | bad_step1[2:]
        drop2 = self.stream_drops[1:-1] | self.stream_drops[2:]
        s2_init = np.where(bad2, 0.0, np.where(drop2, 0.25, 1.0))
        bad3 = bad_step1[1:-2] | bad_step1[2:-1] | bad_step1[3:]
        drop3 = self.stream_drops[1:-2] | self.stream_drops[2:-1] | self.stream_drops[3:]
        s3_init = np.where(bad3, 0.0, np.where(drop3, 0.125, 1.0))
        w_pos = 1.0 / (0.16 ** 2)
        # Keep horizontal constant-velocity (a_xy=0 -> strong weight!) in flight_lock, and physical continuity on impulse!
        w_acc = s2_init * np.where(self.flight_lock[1:-1], 1.0 / (1.5 ** 2), np.where(self.impulse_window[1:-1], 1.0 / (9.5 ** 2), 1.0 / (5.5 ** 2)))
        w_jrk = s3_init * np.where(self.impulse_window[:-3] | self.impulse_window[3:], 0.0, 1.0 / (24.0 ** 2))
        A_xy = speye(self.n, format="csc") * w_pos + D2.T @ diags(w_acc) @ D2 + D3.T @ diags(w_jrk) @ D3
        p_smooth = p_raw.copy()
        for c in range(2):
            p_smooth[:, c] = spsolve(A_xy, p_raw[:, c] * w_pos)

        p_ctrl = np.column_stack([np.interp(self.greville_p, self.times, p_smooth[:, c]) for c in range(3)])
        rot22_exp = np.concatenate([self.prior_root_np[:, None], self.prior_local_np], axis=1)
        rot22_exp[:, [7, 8]] = np.eye(3)
        q22_exp = align_quaternion_signs(rot_to_quat_np(rot22_exp))
        t_clamped = np.clip(self.greville, self.times[0], self.times[-1])
        q22_ctrl = np.empty((self.m, 22, 4), dtype=np.float64)
        for j in range(22):
            for c in range(4):
                q22_ctrl[:, j, c] = np.interp(t_clamped, self.times, q22_exp[:, j, c])
        q22_ctrl /= np.linalg.norm(q22_ctrl, axis=-1, keepdims=True)
        q22_ctrl = align_quaternion_signs(q22_ctrl)

        self.p_body_base = _t(p_ctrl, device=self.device)
        self.q_body_base = _t(q22_ctrl, device=self.device)
        self.chart_body = _t(edge_chart_from_quat_controls(q22_ctrl), device=self.device)

        # Stage 0: Fast 260-step large-basin 2D Body + Foot + Ice alignment WITH pure 1-DOF sagittal hip/knee flexion
        # (accurate depth on grazing cameras without yaw twist!) & chart-independent geodesic SO(3) root continuity!
        basis_init = authored_bases(self.rest)
        knee_axes_t = _t(basis_init[:2, :, 0], device=self.device)
        hip_axes_t = _t(basis_init[6:8, :, 0], device=self.device)

        dp0 = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
        dw0_root = torch.nn.Parameter(torch.zeros((self.m, 1, 3), device=self.device))
        dtheta_sag = torch.nn.Parameter(torch.zeros((self.m, 4), device=self.device))
        opt0 = torch.optim.Adam([
            {"params": [dp0, dw0_root], "lr": 0.055},
            {"params": [dtheta_sag], "lr": 0.030},
        ])
        non_jump_t = _t(((~self.flight_lock) & (~self.hand_support)).astype(np.float32), device=self.device)
        # Restrict Stage-0 dual-foot grounding strictly to explicit standing_lock or off-screen non-flight lower-body glides
        two_foot_ice_w_t = _t((
            (self.standing_lock | self.boots_offscreen)
            & (~self.flight_lock)
            & (~self.hand_support)
        ).astype(np.float32), device=self.device)
        air_d2_t = _t((self.flight_lock[1:-1] & (~bad2)).astype(np.float32), device=self.device)
        offscreen_w_t = _t((self.boots_offscreen | self.hand_support).astype(np.float32), device=self.device)
        p_init_xy_t = _t(p_init_xy, device=self.device)
        u_cam_xy_t = _t(u_cam_xy.astype(np.float32), device=self.device)
        grazing_rad_w_np = (
            (np.clip((0.105 - steep_dz) / 0.055, 0.0, 1.0) ** 2)
            * ((~self.boots_offscreen) & (~self.hand_support) & (~self.flight_lock) & init_in_rink)
        ).astype(np.float32)
        has_grazing_rad = bool((grazing_rad_w_np > 1e-4).any())
        grazing_rad_w_t = _t(grazing_rad_w_np, device=self.device)
        anat_local_t = _t(self.anat_foot_local, device=self.device)
        g_vec0 = _t([0.0, 0.0, -GRAVITY_M_S2], device=self.device)
        dt_ctrl_t = _t(np.maximum(np.diff(t_clamped), 0.018).astype(np.float32), device=self.device)[:, None]
        has_vis_feet = foot_mid_ok.any(axis=1) & (b["body_conf"][:, 11:13].max(axis=1) > 0.55) & (~(self.boots_offscreen | self.spin_zone | self.jump_spin_zone | self.standing_lock | self.hand_support))
        ctrl_sag_ok = np.interp(t_clamped, self.times, has_vis_feet.astype(np.float64)) > 0.5
        sag_gate_t = _t(ctrl_sag_ok.astype(np.float32), device=self.device)[:, None]
        t_mid_ctrl = 0.5 * (t_clamped[:-1] + t_clamped[1:])
        ctrl_fast = np.interp(t_mid_ctrl, self.times, (self.jump_spin_zone | self.spin_zone).astype(np.float64)) > 0.25
        ctrl_onscreen = np.interp(t_mid_ctrl, self.times, has_vis_feet.astype(np.float64)) > 0.5
        vel_sc_ctrl_t = _t(np.where(ctrl_fast, 30.0, 12.5).astype(np.float32), device=self.device)[:, None]
        geo_w_ctrl_t = _t(ctrl_onscreen.astype(np.float32), device=self.device)
        acc_sc_ctrl_t = _t(np.where(ctrl_fast[:-1] | ctrl_fast[1:], 260.0, 95.0).astype(np.float32), device=self.device)[:, None]
        ctrl_root_pri_w_t = _t(np.interp(t_clamped, self.times, np.where(self.root_glitch_np > 0.08, 0.08, 1.0)).astype(np.float32), device=self.device)

        for it0 in range(260):
            if it0 in (120, 200):
                for g in opt0.param_groups:
                    g["lr"] *= 0.45
            opt0.zero_grad()
            P_e = ((self.p_body_base + dp0)[self.idx_p_exp] * self.b_p_exp[:, :, None]).sum(dim=1)
            dw_f = torch.zeros((self.m, 22, 3), device=self.device)
            dw_f[:, 0:1] = dw0_root
            th_clamped = dtheta_sag.clamp(-0.45, 0.45) * sag_gate_t
            dw_f[:, 1:3] = th_clamped[:, 0:2, None] * hip_axes_t[None]
            dw_f[:, 4:6] = th_clamped[:, 2:4, None] * knee_axes_t[None]
            _, _, local_R_e = eval_lie_spline(
                torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                torch.zeros((self.m, 3), device=self.device), dw_f, self.idx_exp, self.b_exp, self.beta_exp,
            )
            J_e, R_e = self._fk_body(P_e, local_R_e)
            mk = J_e[:, self.obs_joint_ids_t] + mv(R_e[:, self.obs_joint_ids_t], self.body_offsets_t)
            uv_e = self._proj_midpoint(mk)
            ft_3d = J_e[:, [7, 8], None] + torch.einsum("nfij,fkj->nfki", R_e[:, [7, 8]], anat_local_t)
            uv_ft = self._proj_midpoint(ft_3d.flatten(1, 2)).reshape(self.n, 2, 3, 2)
            loss_2d = (
                mean_weighted(charbonnier((uv_e - self.body_uv_t) / 4.5, 12.0).sum(-1), self.body_w_t)
                + mean_weighted(charbonnier((uv_ft - self.anat_foot_uv_t) / 4.5, 12.0).sum(-1), self.anat_foot_w_t)
            )
            if self.boots_offscreen.any() or self.hand_support.any():
                loss_2d = loss_2d + mean_weighted(((P_e[:, :2] - p_init_xy_t) / 0.14).square().sum(-1), offscreen_w_t)
            if has_grazing_rad:
                rad_err0 = ((P_e[:, :2] - p_init_xy_t) * u_cam_xy_t).sum(dim=-1)
                loss_2d = loss_2d + mean_weighted((rad_err0 / 0.38).square(), grazing_rad_w_t) * 0.85
            h_e = J_e[:, [7, 8], 2:3] + torch.einsum("nfj,fsj->nfs", R_e[:, [7, 8], 2, :], self.steel_hull_t)
            z_kn_e = J_e[:, [4, 5], 2] - 0.036
            z_sup_e = torch.where(self.knee_down_t > 0.35, torch.minimum(h_e.amin(dim=-1), z_kn_e), h_e.amin(dim=-1))
            z_min_e = z_sup_e.amin(dim=-1)
            z_max_e = z_sup_e.amax(dim=-1)
            loss_z = (
                mean_weighted((z_min_e * 30.0).square(), non_jump_t)
                + mean_weighted((z_max_e * 24.0).square(), two_foot_ice_w_t) * 0.65
            )
            if self.palm_support_t is not None:
                loss_z = loss_z + mean_weighted(((J_e[:, [20, 21], 2] - 0.045) * 25.0).square(), self.palm_support_t)
            acc_p = (P_e[2:] - 2.0 * P_e[1:-1] + P_e[:-2]) / (DT_S ** 2)
            loss_air0 = mean_weighted(((acc_p - g_vec0) / 2.2).square().sum(-1), air_d2_t)
            q_root_ctrl = qmul(self.q_body_base[:, 0], qexp(dw0_root[:, 0]))
            dq_rc = qmul(qconj(q_root_ctrl[:-1]), q_root_ctrl[1:])
            dq_rc = torch.where(dq_rc[:, 3:4] < 0.0, -dq_rc, dq_rc)
            omega_rc = qlog(dq_rc) / dt_ctrl_t
            alpha_rc = (omega_rc[1:] - omega_rc[:-1]) / (0.5 * (dt_ctrl_t[1:] + dt_ctrl_t[:-1]))
            loss_root_geo = (
                ((omega_rc / vel_sc_ctrl_t).square().sum(-1) * geo_w_ctrl_t).mean() * 0.90
                + ((alpha_rc / acc_sc_ctrl_t).square().sum(-1) * torch.minimum(geo_w_ctrl_t[:-1], geo_w_ctrl_t[1:])).mean() * 0.35
            )
            loss_root_pri0 = ((dw0_root[:, 0].square().sum(-1) * ctrl_root_pri_w_t).mean() / (np.deg2rad(16.0) ** 2)) * 1.50
            loss_sag_pri0 = (th_clamped.square().mean() / (np.deg2rad(14.0) ** 2)) * 1.40
            loss_dyn = (
                mean_weighted((acc_p[:, :2] / 6.5).square().sum(-1), self.horiz_acc_w_t)
                + loss_air0
                + loss_root_pri0
                + loss_sag_pri0
                + loss_root_geo
                + dw0_root.diff(n=2, dim=0).square().mean() * 14.0
                + th_clamped.diff(n=2, dim=0).square().mean() * 14.0
            )
            (loss_2d + loss_z + loss_dyn).backward()
            opt0.step()

        with torch.no_grad():
            p_new = (self.p_body_base + dp0).cpu().numpy()
            dw_f = torch.zeros((self.m, 22, 3), device=self.device)
            dw_f[:, 0:1] = dw0_root
            th_clamped = dtheta_sag.clamp(-0.45, 0.45) * sag_gate_t
            dw_f[:, 1:3] = th_clamped[:, 0:2, None] * hip_axes_t[None]
            dw_f[:, 4:6] = th_clamped[:, 2:4, None] * knee_axes_t[None]
            q_new = qmul(self.q_body_base, qexp(dw_f)).cpu().numpy()
            q_new /= np.linalg.norm(q_new, axis=-1, keepdims=True)
            q_new = align_quaternion_signs(q_new)
            self.p_body_base = _t(p_new, device=self.device)
            self.q_body_base = _t(q_new, device=self.device)
            self.chart_body = _t(edge_chart_from_quat_controls(q_new), device=self.device)

            t_g = np.clip(self.greville, self.knots[3], self.knots[-4])
            idx_pg, b_pg, _ = spline_basis_tensors(self.knots_p, self.mp, np.clip(t_g, self.knots_p[3], self.knots_p[-4]), device=self.device)
            idx_g, b_g, beta_g = spline_basis_tensors(self.knots, self.m, t_g, device=self.device)
            P_g = (self.p_body_base[idx_pg] * b_pg[:, :, None]).sum(dim=1)
            _, _, local_R_g = eval_lie_spline(
                torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
                torch.zeros((self.m, 3), device=self.device), torch.zeros((self.m, 22, 3), device=self.device),
                idx_g, b_g, beta_g,
            )
            J_g, R_g = self._fk_body(P_g, local_R_g)
            s_ctrl = J_g[:, [7, 8]].cpu().numpy()
            r_sk_init = R_g[:, [7, 8]].cpu().numpy().copy()
            # Only level pitch toward horizontal on the lower grounded skate (< 0.18 m), never flattening a lifted free skate!
            z_ank_min = s_ctrl[:, :, 2].min(axis=1, keepdims=True)
            for f in range(2):
                b_chord = self.blade_pts_local[f, 2] - self.blade_pts_local[f, 0]
                b_chord /= np.linalg.norm(b_chord)
                w_chord = r_sk_init[:, f] @ b_chord
                horiz = w_chord.copy()
                horiz[:, 2] = 0.0
                hn = np.linalg.norm(horiz, axis=-1, keepdims=True)
                valid_h = (hn[:, 0] > 0.35) & (s_ctrl[:, f, 2] < z_ank_min[:, 0] + 0.025) & (s_ctrl[:, f, 2] < 0.18)
                horiz[valid_h] /= hn[valid_h]
                axis = np.cross(w_chord, horiz)
                ang = np.arcsin(np.clip(np.linalg.norm(axis, axis=-1), 0.0, 0.85))
                ax_n = np.linalg.norm(axis, axis=-1, keepdims=True)
                axis = np.where(ax_n > 1e-7, axis / np.maximum(ax_n, 1e-7), 0.0)
                corr = Rotation.from_rotvec(axis * (0.75 * ang[:, None])).as_matrix()
                r_sk_init[valid_h, f] = corr[valid_h] @ r_sk_init[valid_h, f]
            u_ctrl = align_quaternion_signs(rot_to_quat_np(r_sk_init))

            self.p_skate_base = _t(s_ctrl, device=self.device)
            self.q_skate_base = _t(u_ctrl, device=self.device)
            self.chart_skate = _t(edge_chart_from_quat_controls(u_ctrl), device=self.device)

        self._reset_parameters()
        n_proj = self.shoe_proj_local.shape[1]
        self.body_rs_corr = torch.zeros((self.n, 13, 2), device=self.device)
        self.shoe_rs_corr = torch.zeros((self.n, 2, n_proj, 2), device=self.device)
        self.contact_prob = _t(np.tile([0.02, 0.34, 0.34, 0.30], (self.n, 1)), device=self.device)
        self.heel_lift_gate = _t(self.jump_heel_free, device=self.device)
        self.toe_lift_gate = torch.zeros((self.n, 2), device=self.device)
        self.glide_sign_t = torch.zeros((self.n, 2), device=self.device)
        self.pivot_relax_t = torch.ones((self.n, 2), device=self.device)
        self.bits_t = _t([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], device=self.device)
        self.refresh_rolling_shutter()
        self.update_contact_phases()

    def _reset_parameters(self):
        self.dp_body = torch.nn.Parameter(torch.zeros((self.mp, 3), device=self.device))
        self.dw_body = torch.nn.Parameter(torch.zeros((self.m, 22, 3), device=self.device))
        self.dp_skate = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))
        self.dw_skate = torch.nn.Parameter(torch.zeros((self.m, 2, 3), device=self.device))

    def _fold_parameters(self):
        with torch.no_grad():
            p_b = (self.p_body_base + self.dp_body).cpu().numpy()
            q_b = qmul(self.q_body_base, qexp(self.dw_body)).cpu().numpy()
            q_b /= np.linalg.norm(q_b, axis=-1, keepdims=True)
            q_b = align_quaternion_signs(q_b)

            p_s = (self.p_skate_base + self.dp_skate).cpu().numpy()
            q_s = qmul(self.q_skate_base, qexp(self.dw_skate)).cpu().numpy()
            q_s /= np.linalg.norm(q_s, axis=-1, keepdims=True)
            q_s = align_quaternion_signs(q_s)

            self.p_body_base = _t(p_b, device=self.device)
            self.q_body_base = _t(q_b, device=self.device)
            self.chart_body = _t(edge_chart_from_quat_controls(q_b), device=self.device)
            self.p_skate_base = _t(p_s, device=self.device)
            self.q_skate_base = _t(q_s, device=self.device)
            self.chart_skate = _t(edge_chart_from_quat_controls(q_s), device=self.device)
        self._reset_parameters()

    def evaluate_at(self, idx_p: torch.Tensor, b_p: torch.Tensor, idx: torch.Tensor, b_w: torch.Tensor, beta_w: torch.Tensor):
        P = ((self.p_body_base + self.dp_body)[idx_p] * b_p[:, :, None]).sum(dim=1)
        _, local_q, local_R = eval_lie_spline(
            torch.zeros((self.m, 3), device=self.device), self.q_body_base, self.chart_body,
            torch.zeros((self.m, 3), device=self.device), self.dw_body, idx, b_w, beta_w,
        )
        J, R = self._fk_body(P, local_R)
        O_sk, q_sk, R_sk = eval_lie_spline(
            self.p_skate_base, self.q_skate_base, self.chart_skate,
            self.dp_skate, self.dw_skate, idx, b_w, beta_w,
        )
        if getattr(self, "tie_skate_to_fk_rigid", False):
            dP_rigid = ((self.p_body_base + self.dp_body - self.p_body_init_t)[idx_p] * b_p[:, :, None]).sum(dim=1)
            O_sk = O_sk.detach() + dP_rigid[:, None, :]
        blade_pts = O_sk[:, :, None] + torch.einsum("nfij,fkj->nfki", R_sk, self.blade_pts_local_t)
        heights = O_sk[:, :, 2:3] + torch.einsum("nfj,fsj->nfs", R_sk[:, :, 2, :], self.steel_hull_t)
        z_low, low_id = heights.min(dim=-1)

        body_seg = J + mv(R, self.mass_offsets_t[:22])
        skate_seg = O_sk + mv(R_sk, self.mass_offsets_t[22:])
        seg_centers = torch.cat([body_seg, skate_seg], dim=1)
        seg_rots = torch.cat([R, R_sk], dim=1)
        com = (seg_centers * self.mass_frac_t[None, :, None]).sum(dim=1)
        return dict(
            P=P, local_q=local_q, local_R=local_R, J=J, R=R,
            O_sk=O_sk, q_sk=q_sk, R_sk=R_sk,
            blade_pts=blade_pts,
            B_tail=blade_pts[:, :, 0], B_mid=blade_pts[:, :, 1],
            B_front=blade_pts[:, :, 2], B_pick=blade_pts[:, :, 3],
            z_low=z_low, low_id=low_id,
            seg_centers=seg_centers, seg_rots=seg_rots, com=com,
        )

    def refresh_rolling_shutter(self):
        nodes = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        ts_raw = self.times[:, None] + self.readout_s[:, None] * nodes[None, :]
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

    def update_contact_phases(self, *, warmstart_release: bool = False):
        """Symmetric 4-state HMM + 2D heel-lift gate + detached forward/backward glide polarity."""
        n_proj = self.shoe_proj_local.shape[1]
        with torch.no_grad():
            st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
            low = st["z_low"].cpu().numpy()
            com = st["com"].cpu().numpy()
            o_sk = st["O_sk"].cpu().numpy()
            r_sk = st["R_sk"].cpu().numpy()
            b_mid_np = st["B_mid"].cpu().numpy()
            j_hip_np = st["J"][:, [1, 2]].cpu().numpy()
            r_ank_fk = st["R"][:, [7, 8]].cpu().numpy()
            markers = st["J"][:, self.obs_joint_ids_t] + mv(st["R"][:, self.obs_joint_ids_t], self.body_offsets_t)
            uv_ank_pred = (self._proj_midpoint(markers) + self.body_rs_corr)[:, 11:13].cpu().numpy()

            # Compute detached forward/backward gliding polarity & detached turn-rate relaxation from smooth body/skate motion!
            glide_sign_np = np.zeros((self.n, 2), dtype=np.float32)
            pivot_rel_np = np.ones((self.n, 2), dtype=np.float32)
            for f in range(2):
                b_chord = self.blade_pts_local[f, 2] - self.blade_pts_local[f, 0]
                b_chord /= np.linalg.norm(b_chord)
                h_fk_xy = (r_ank_fk[:, f] @ b_chord)[:, :2]
                h_fk_sm = gaussian_filter1d(h_fk_xy, 2.2, axis=0)
                h_n = np.linalg.norm(h_fk_sm, axis=-1, keepdims=True).clip(1e-4)
                h_fk_u = h_fk_sm / h_n

                pos_sm = gaussian_filter1d(b_mid_np[:, f, :2], 1.8, axis=0)
                v_sm = np.gradient(pos_sm, DT_S, axis=0)
                sp_sm = np.linalg.norm(v_sm, axis=-1, keepdims=True)
                v_u = v_sm / np.maximum(sp_sm, 0.12)
                dot_fv = (h_fk_u * v_u).sum(axis=-1)
                glide_sign_np[:, f] = np.clip(dot_fv / 0.26, -1.0, 1.0)

                yaw_fk = np.unwrap(np.arctan2(h_fk_u[:, 1], h_fk_u[:, 0]))
                turn_r = np.abs(np.gradient(yaw_fk, DT_S))
                turn_r[self.shot_cuts | self.stream_drops] = 0.0
                pivot_rel_np[:, f] = 1.0 / (1.0 + (turn_r / 3.6) ** 4)
            self.glide_sign_t = _t(glide_sign_np, device=self.device)
            self.pivot_relax_t = _t(pivot_rel_np, device=self.device)

            r_flat = r_sk.copy()
            o_flat = o_sk.copy()
            for f in range(2):
                p_ice_local = self.blade_pts_local[f, :3].copy()
                p_ice_local[:, 1] -= self.rocker_clear_np[f, :3]
                b_chord = p_ice_local[2] - p_ice_local[0]
                b_chord /= np.linalg.norm(b_chord)
                w_c = r_flat[:, f] @ b_chord
                h_c = w_c.copy()
                h_c[:, 2] = 0.0
                hn = np.linalg.norm(h_c, axis=-1, keepdims=True)
                ok_h = hn[:, 0] > 0.25
                h_c[ok_h] /= hn[ok_h]
                ax = np.cross(w_c, h_c)
                ang = np.arcsin(np.clip(np.linalg.norm(ax, axis=-1), 0.0, 0.99))
                ax_n = np.linalg.norm(ax, axis=-1, keepdims=True)
                ax = np.where(ax_n > 1e-7, ax / np.maximum(ax_n, 1e-7), 0.0)
                r_flat[ok_h, f] = Rotation.from_rotvec(ax[ok_h] * ang[ok_h, None]).as_matrix() @ r_flat[ok_h, f]
                b_mid_w = o_flat[:, f] + r_flat[:, f] @ p_ice_local[1]
                o_flat[:, f, 2] -= b_mid_w[:, 2]
            anat_flat_w = o_flat[:, :, None] + np.einsum("nfij,fkj->nfki", r_flat, self.anat_foot_local)
            uv_anat_flat = self._proj_midpoint(_t(anat_flat_w, device=self.device).flatten(1, 2)).reshape(self.n, 2, 3, 2).cpu().numpy()
            ank_flat_w = o_flat + np.einsum("nfij,nfj->nfi", r_flat, self.body_offsets_np[:, 11:13])
            uv_ank_flat = self._proj_midpoint(_t(ank_flat_w, device=self.device)).cpu().numpy()

        vel_z = np.gradient(low, DT_S, axis=0)
        com_smooth = gaussian_filter1d(com, 2.5, axis=0)
        vel_com = np.gradient(com_smooth, DT_S, axis=0)
        speed_xy = np.linalg.norm(vel_com[:, :2], axis=-1)
        acc = np.gradient(vel_com, DT_S, axis=0)

        # Non-rigid inter-foot velocity (deducting rigid pelvis yaw omega_z x dr) & per-foot swing relative to CoM
        cut_or_drop = self.shot_cuts | self.stream_drops | self.pts_gaps
        cut_guard = cut_or_drop.copy()
        cut_guard[:-1] |= cut_or_drop[1:]
        cut_guard[1:] |= cut_or_drop[:-1]
        bL_sm = gaussian_filter1d(b_mid_np[:, 0, :2], 2.5, axis=0)
        bR_sm = gaussian_filter1d(b_mid_np[:, 1, :2], 2.5, axis=0)
        vL_xy = np.gradient(bL_sm, DT_S, axis=0)
        vR_xy = np.gradient(bR_sm, DT_S, axis=0)
        hip_lr = j_hip_np[:, 0, :2] - j_hip_np[:, 1, :2]
        hip_yaw = np.unwrap(np.arctan2(hip_lr[:, 1], hip_lr[:, 0]))
        om_z = gaussian_filter1d(np.gradient(hip_yaw, DT_S), 2.5)
        dr_lr = bL_sm - bR_sm
        v_rigid_diff = np.column_stack([-om_z * dr_lr[:, 1], om_z * dr_lr[:, 0]])
        v_nonrigid_raw = np.linalg.norm((vL_xy - vR_xy) - v_rigid_diff, axis=-1)
        v_nonrigid_raw[cut_guard] = 0.0
        v_nonrigid = gaussian_filter1d(v_nonrigid_raw, 2.5)
        v_com_xy = vel_com[:, :2]
        v_foot_vs_com = np.stack([
            np.linalg.norm(vL_xy - v_com_xy, axis=-1),
            np.linalg.norm(vR_xy - v_com_xy, axis=-1),
        ], axis=-1)
        v_foot_vs_com[cut_guard] = 0.0

        # Direct 2D lift evidence + perspective-compensated pairwise ankle lift (gated when boot sole sits on the ice)
        foot_ok = (self.anat_foot_conf_np[:, :, 0] > 0.35) & (self.anat_foot_conf_np[:, :, 2] > 0.35)
        dv_toe_up = np.where(foot_ok, uv_anat_flat[:, :, 0, 1] - self.anat_foot_uv_np[:, :, 0, 1], 0.0)
        dv_hl_up = np.where(foot_ok, uv_anat_flat[:, :, 2, 1] - self.anat_foot_uv_np[:, :, 2, 1], 0.0)
        both_ends_up = np.minimum(dv_toe_up, dv_hl_up)
        sole_on_ice_gate = np.where(foot_ok, np.clip((both_ends_up - 2.0) / 6.0, 0.15, 1.0), 1.0)

        ank_ok = self.body_valid_np[:, 11:13]
        dv_ank_up_raw = np.where(ank_ok, uv_ank_flat[:, :, 1] - self.body_uv_np[:, 11:13, 1], 0.0)
        dv_ank_up = dv_ank_up_raw * sole_on_ice_gate

        both_ank_ok = ank_ok[:, 0] & ank_ok[:, 1]
        pair_ank_up = np.zeros((self.n, 2), dtype=np.float64)
        pair_ank_up[both_ank_ok, 0] = np.maximum(
            0.0, dv_ank_up_raw[both_ank_ok, 0] - dv_ank_up_raw[both_ank_ok, 1] - 0.042 * self.px_per_m[both_ank_ok]
        ) * sole_on_ice_gate[both_ank_ok, 0]
        pair_ank_up[both_ank_ok, 1] = np.maximum(
            0.0, dv_ank_up_raw[both_ank_ok, 1] - dv_ank_up_raw[both_ank_ok, 0] - 0.042 * self.px_per_m[both_ank_ok]
        ) * sole_on_ice_gate[both_ank_ok, 1]
        pair_ank_up *= (1.0 - self.toe_pick_mask_np)

        lift_px = np.maximum(np.maximum(both_ends_up, dv_ank_up), 0.75 * pair_ank_up)
        lift_2d_pen = np.minimum(6.0, (np.maximum(0.0, lift_px - 6.5) / 5.5) ** 1.45)

        # Perspective-normalized symmetric 3-mode blade contact with side-view foreshortening & ankle-rise guards:
        s_px = np.clip(self.px_per_m[:, None], 180.0, 560.0)
        du_flat = np.abs(uv_anat_flat[:, :, 0, 0] - uv_anat_flat[:, :, 2, 0])
        side_lev = np.clip((du_flat - 0.075 * s_px) / (0.050 * s_px), 0.0, 1.0)
        ank_rise_gate = np.where(ank_ok, np.clip((dv_ank_up_raw - 0.018 * s_px) / (0.022 * s_px), 0.0, 1.0), 0.5)

        dv_obs_pitch = self.anat_foot_uv_np[:, :, 0, 1] - self.anat_foot_uv_np[:, :, 2, 1]
        dv_flat_pitch = uv_anat_flat[:, :, 0, 1] - uv_anat_flat[:, :, 2, 1]
        pitch_excess = np.where(foot_ok, dv_obs_pitch - dv_flat_pitch, 0.0)

        thr_hl = np.maximum(0.052 * s_px, 13.5)
        ramp_hl = np.maximum(0.025 * s_px, 6.0)
        heel_lift_2d = median_filter(np.clip((pitch_excess - thr_hl) / ramp_hl, 0.0, 1.0) * side_lev * ank_rise_gate, size=(3, 1))

        thr_tl = np.maximum(0.048 * s_px, 12.5)
        ramp_tl = np.maximum(0.022 * s_px, 5.5)
        toe_lift_2d = median_filter(np.clip((-pitch_excess - thr_tl) / ramp_tl, 0.0, 1.0) * side_lev, size=(3, 1))

        hl_w_scale = np.where((self.flight_lock | self.spin_zone)[:, None], 1.0, 0.30 + 0.70 * side_lev).astype(np.float32)
        w_ft_cur = self.anat_foot_w_base_t.clone()
        w_ft_cur[:, :, 2] = w_ft_cur[:, :, 2] * _t(hl_w_scale, device=self.device)
        self.anat_foot_w_t = w_ft_cur

        # Supporting spin foot rides spin rocker cleanly (never tiptoeing onto toe-pick or locking onto heel)
        for f_sp in (0, 1):
            sp_sup = self.spin_support_foot == f_sp
            heel_lift_2d[sp_sup, f_sp] = 0.0
            toe_lift_2d[sp_sup, f_sp] = 0.0

        heel_gate = np.maximum(self.jump_heel_free, heel_lift_2d)
        toe_gate = toe_lift_2d * (1.0 - heel_gate)
        self.heel_lift_gate = _t(heel_gate, device=self.device)
        self.toe_lift_gate = _t(toe_gate, device=self.device)

        z_com = np.clip(com_smooth[:, 2], 0.45, 1.35)
        p_zmp = com_smooth[:, :2] - (z_com[:, None] / GRAVITY_M_S2) * np.clip(acc[:, :2], -9.0, 9.0)
        d_zmp_L = np.linalg.norm(b_mid_np[:, 0, :2] - p_zmp, axis=-1)
        d_zmp_R = np.linalg.norm(b_mid_np[:, 1, :2] - p_zmp, axis=-1)
        d_zmp_both = point_to_segment_dist_xy(p_zmp, b_mid_np[:, 0, :2], b_mid_np[:, 1, :2])
        stance_span = np.linalg.norm(b_mid_np[:, 0, :2] - b_mid_np[:, 1, :2], axis=-1)
        zmp_both_rad = np.where(stance_span > 0.45, 0.30, 0.22)

        # True two-foot ZMP weight-sharing cue: p_zmp lies strictly between both blades and close to the L-R segment
        lr_vec = b_mid_np[:, 1, :2] - b_mid_np[:, 0, :2]
        lr_len2 = np.maximum((lr_vec ** 2).sum(-1), 1e-4)
        u_zmp = ((p_zmp - b_mid_np[:, 0, :2]) * lr_vec).sum(-1) / lr_len2
        zmp_centered = np.clip(1.0 - np.abs(u_zmp - 0.5) / 0.42, 0.0, 1.0)
        zmp_shared = (
            zmp_centered
            * np.clip((stance_span - 0.15) / 0.12, 0.0, 1.0)
            * np.clip(1.0 - d_zmp_both / 0.24, 0.0, 1.0)
        )

        # Pointed-toe free-leg elevation: for non-toepick/non-heel-glide frames, a real gliding blade has low B_mid too
        is_pivot_or_tip = (heel_gate > 0.35) | (toe_gate > 0.35) | (self.toe_pick_mask_np > 0.25)
        low_eff = np.where(is_pivot_or_tip, low, np.maximum(low, 0.75 * b_mid_np[:, :, 2]))

        # Perspective ray-to-ice lift cue (breaks monocular depth-height suction without penalizing wide two-foot glides)
        d_lr_pri = getattr(self, "d_lr_pri_np", None)
        d_lr_ice = getattr(self, "d_lr_ice_np", None)
        if d_lr_pri is not None and d_lr_ice is not None:
            ray_inflate = np.where(d_lr_ice < 20.0, np.clip((d_lr_ice - d_lr_pri - 0.36) / 0.30, 0.0, 1.5), 0.0)
            obs_ft_v = 0.5 * (self.anat_foot_uv_np[:, :, 0, 1] + self.anat_foot_uv_np[:, :, 2, 1])
            both_ft_ok = foot_ok[:, 0] & foot_ok[:, 1]
            dv_pair_up = np.zeros((self.n, 2), dtype=np.float64)
            dv_pair_up[both_ft_ok, 0] = np.maximum(0.0, obs_ft_v[both_ft_ok, 1] - obs_ft_v[both_ft_ok, 0])
            dv_pair_up[both_ft_ok, 1] = np.maximum(0.0, obs_ft_v[both_ft_ok, 0] - obs_ft_v[both_ft_ok, 1])
            ray_lift_pen = ray_inflate[:, None] * np.clip((dv_pair_up - 10.0) / 10.0, 0.0, 1.2) * 1.6
        else:
            ray_lift_pen = np.zeros((self.n, 2), dtype=np.float64)

        dz_pri_bl = getattr(self, "dz_pri_blade_np", None)
        if dz_pri_bl is not None:
            pri_lift_pen = (
                np.clip((dz_pri_bl - 0.045) / 0.055, 0.0, 1.5)
                * np.clip((speed_xy - 1.5) / 1.5, 0.0, 1.0)[:, None]
                * (~self.standing_lock)[:, None]
                * 1.15
            )
        else:
            pri_lift_pen = np.zeros((self.n, 2), dtype=np.float64)

        v_swing_excess = np.stack([
            np.maximum(0.0, v_foot_vs_com[:, 0] - v_foot_vs_com[:, 1] - 0.65),
            np.maximum(0.0, v_foot_vs_com[:, 1] - v_foot_vs_com[:, 0] - 0.65),
        ], axis=-1)
        swing_on_pen = (
            np.clip(v_swing_excess / 0.85, 0.0, 2.0)
            * np.clip((v_nonrigid - 1.35) / 0.65, 0.0, 1.0)[:, None]
            * np.clip((speed_xy - 1.5) / 1.2, 0.0, 1.0)[:, None]
            * (~self.standing_lock)[:, None]
            * 1.10
        )

        on_cost = (
            np.minimum(40.0, (np.abs(low_eff) / 0.018) ** 1.60)
            + 0.25 * np.minimum(np.abs(vel_z) / 0.65, 3.0)
            + lift_2d_pen
            + ray_lift_pen
            + pri_lift_pen
            + swing_on_pen
            + 6.5 * self.knee_down_np
        )
        # ZMP-shared co-gliding off_cost (removes one-way wide_two_foot suction ratchet while locking genuine co-gliding 2F)
        coglide_gate = np.clip(1.0 - (v_nonrigid - 1.60) / 0.90, 0.0, 1.0)[:, None]
        off_base = 0.28 + 0.72 * zmp_shared[:, None]
        if warmstart_release:
            # Break warm-start suction hysteresis on initial local-refine contact pass: do not let a previously
            # sucked flat low_eff=2mm keep both feet locked when 2D/prior cues only modestly favor single-foot lift.
            off_base = 0.08 + 0.62 * zmp_shared[:, None]
        off_cost = (
            off_base
            * np.clip(1.0 - np.maximum(low_eff, 0.0) / 0.022, 0.0, 1.0)
            * np.clip(1.0 - (lift_2d_pen + ray_lift_pen + pri_lift_pen * (0.85 if warmstart_release else 0.0) + swing_on_pen) / 1.20, 0.0, 1.0)
            * coglide_gate
            * (1.0 - self.knee_down_np)
        )
        w_geom = np.where(self.transition_unsure[:, None], 0.35, 0.95)
        moving_both_pen = 0.20 * np.clip((speed_xy - 2.0) / 2.2, 0.0, 1.0) * (1.0 - 0.80 * zmp_shared)
        scissor_both_pen = (
            1.40
            * np.clip((v_nonrigid - 1.90) / 1.00, 0.0, 3.0)
            * np.clip((speed_xy - 1.2) / 1.0, 0.0, 1.0)
            * (~self.standing_lock)
        )
        any_kd_np = np.max(self.knee_down_np, axis=1)
        any_palm_np = np.max(self.palm_support_np, axis=1) if self.palm_support_np.size else np.zeros(self.n, dtype=np.float32)
        any_body_sup_np = np.maximum(any_kd_np, any_palm_np)

        costs = []
        for s_idx, s_bits in enumerate(([0, 0], [1, 0], [0, 1], [1, 1])):
            on = np.asarray(s_bits, dtype=np.float64)
            c = (w_geom * (on_cost * on + off_cost * (1.0 - on))).sum(axis=1)
            if s_idx == 1:
                c += np.where(self.transition_unsure, 0.0, (1.0 - any_body_sup_np) * 1.5 * np.maximum(0.0, d_zmp_L - 0.34) / 0.20)
                c += 2.8 * self.toe_pick_mask_np[:, 1]
                c[self.spin_support_foot == 1] += 8.0
                c[self.standing_lock] += 3.5
                c[self.boots_offscreen & (~self.flight_lock) & (~self.hand_support)] += 2.8
            elif s_idx == 2:
                c += np.where(self.transition_unsure, 0.0, (1.0 - any_body_sup_np) * 1.5 * np.maximum(0.0, d_zmp_R - 0.34) / 0.20)
                c += 2.8 * self.toe_pick_mask_np[:, 0]
                c[self.spin_support_foot == 0] += 8.0
                c[self.standing_lock] += 3.5
                c[self.boots_offscreen & (~self.flight_lock) & (~self.hand_support)] += 2.8
            elif s_idx == 3:
                c += (
                    np.where(self.transition_unsure, 0.0, 1.5 * np.maximum(0.0, d_zmp_both - zmp_both_rad) / 0.20)
                    + moving_both_pen
                    + scissor_both_pen
                )
                c[self.spin_support_foot >= 0] += 7.5
            else:
                c[self.spin_support_foot >= 0] += 15.0
                c[self.boots_offscreen] += 20.0

            if np.any(on):
                c[self.flight_lock] += 40.0
                if self.hand_support.any():
                    c[self.hand_support] += 40.0
            else:
                ballistic_err = np.linalg.norm(acc - np.array([0.0, 0.0, -GRAVITY_M_S2]), axis=-1)
                true_hop = (low[:, 0] > 0.045) & (low[:, 1] > 0.045) & (acc[:, 2] < -6.5)
                base_air_pen = (1.0 - any_body_sup_np) * np.where(self.transition_unsure, 0.35 + 0.25 * ballistic_err, 6.5 + 0.70 * ballistic_err)
                c += np.where(self.flight_lock | self.hand_support, 0.0, np.where(true_hop, 0.30 * ballistic_err, base_air_pen))
            costs.append(c)

        change = np.where(self.transition_unsure, 0.38, 0.085)
        cp = forward_backward_hmm(np.stack(costs, axis=1), change, self.shot_cuts)
        cp[self.spin_support_foot == 0] = np.array([0.0, 1.0, 0.0, 0.0])
        cp[self.spin_support_foot == 1] = np.array([0.0, 0.0, 1.0, 0.0])
        cp[self.flight_lock] = np.array([1.0, 0.0, 0.0, 0.0])
        if self.hand_support.any():
            cp[self.hand_support] = np.array([1.0, 0.0, 0.0, 0.0])
        self.contact_prob = _t(cp, device=self.device)
        return cp

    def _anatomical_structure_loss(self, local_q: torch.Tensor) -> torch.Tensor:
        basis_q = self.limit_basis_q_t
        q = local_q[:, self.limit_joints_t]
        q = qmul(qmul(qconj(basis_q).expand_as(q), q), basis_q.expand_as(q))
        x, y, z, w = q.unbind(-1)
        length = (y.square() + z.square() + 1e-12).sqrt()
        proj = (w.square() + x.square() + 1e-12).sqrt()
        angle = 2.0 * torch.atan2(length, proj)
        sw = torch.stack([w * y - x * z, w * z + x * y], dim=-1) * (angle / (length * proj))[..., None]
        flex = torch.atan2(2.0 * w * x, w.square() - x.square())

        is_sp_flex = getattr(self, "spin_flexibility_t", None)
        is_tp_pl = getattr(self, "toepick_plantar_t", None)
        side_boot_ank = getattr(self, "side_boot_ank_t", None)
        vals = []
        for i, (lims, grid, axes, scale) in enumerate(self.envelopes):
            f = flex[:, i]
            j = torch.searchsorted(grid, f.contiguous()).clamp(1, len(grid) - 1)
            mix = ((f - grid[j - 1]) / (grid[j] - grid[j - 1])).clamp(0.0, 1.0)
            radii = axes[j - 1] + mix[:, None] * (axes[j] - axes[j - 1])
            if i in (6, 7) and side_boot_ank is not None:
                w_sb_i = side_boot_ank[:, i - 6].clamp(0.0, 1.0)
                radii_eff = radii + w_sb_i[:, None] * float(np.deg2rad(19.5))
            else:
                w_sb_i = None
                radii_eff = radii
            radius = (sw[:, i] / radii_eff).norm(dim=-1).clamp_min(1e-8)
            violation = sw[:, i] * (1.0 - 1.0 / radius).clamp_min(0.0)[:, None]
            if i in (6, 7) and is_tp_pl is not None:
                lo_pl = torch.where(is_tp_pl[:, i - 6], lims[0].new_tensor(float(np.deg2rad(-56.0))), lims[0])
                f_cl = torch.maximum(f, lo_pl).clamp_max(lims[1])
                term = ((f - f_cl) / scale[0]).square() + (violation / scale[1]).square().sum(-1)
            else:
                term = ((f - f.clamp(lims[0], lims[1])) / scale[0]).square() + (violation / scale[1]).square().sum(-1)
            if i in (4, 5) and is_sp_flex is not None:
                sw_sp_excess = (sw[:, i].norm(dim=-1) - float(np.deg2rad(145.0))).clamp_min(0.0)
                term_sp = (
                    ((f - f.clamp(float(np.deg2rad(-112.0)), float(np.deg2rad(178.0)))) / scale[0]).square()
                    + (sw_sp_excess / scale[1]).square()
                )
                term = torch.where(is_sp_flex, term_sp, term)
            if i in (0, 1):
                sw_norm = sw[:, i].norm(dim=-1)
                term = term + (sw[:, i] / np.deg2rad(3.2)).square().sum(-1) + (
                    (sw_norm - np.deg2rad(6.5)).clamp_min(0.0) / np.deg2rad(1.8)
                ).square() * 4.0 + ((f + np.deg2rad(0.5)).clamp_max(0.0) / np.deg2rad(1.5)).square() * 3.0
            elif i in (2, 3):
                sw_norm_e = sw[:, i].norm(dim=-1)
                term = term + ((f + np.deg2rad(2.0)).clamp_max(0.0) / np.deg2rad(2.2)).square() * 3.5 + (
                    (sw_norm_e - np.deg2rad(22.0)).clamp_min(0.0) / np.deg2rad(3.2)
                ).square() * 3.5
            elif i in (6, 7):
                if w_sb_i is not None:
                    sw_div = float(np.deg2rad(4.0)) + w_sb_i[:, None] * float(np.deg2rad(16.0))
                    term = term + (sw[:, i] / sw_div).square().sum(-1) * (1.35 * (1.0 - 0.75 * w_sb_i))
                else:
                    term = term + (sw[:, i] / np.deg2rad(4.0)).square().sum(-1) * 1.35
            vals.append(term)
        limb_loss = torch.stack(vals, dim=-1).sum(dim=-1).mean()

        # Exact bone-axis swing-twist limits on femoral shaft (hips 1, 2), tibial shaft (ankles 7, 8), and humeral shaft (shoulders 16, 17):
        def _bone_twist_rad(q_j: torch.Tensor, ax_u: torch.Tensor) -> torch.Tensor:
            q_c = torch.where(q_j[..., 3:4] < 0.0, -q_j, q_j)
            return 2.0 * torch.atan2((q_c[..., :3] * ax_u).sum(dim=-1), q_c[..., 3].clamp_min(1e-7))

        tau_hip_L = _bone_twist_rad(local_q[:, 1], self.thigh_axis_L_t)
        tau_hip_R = _bone_twist_rad(local_q[:, 2], self.thigh_axis_R_t)
        tau_ank_L = _bone_twist_rad(local_q[:, 7], self.shin_axis_L_t)
        tau_ank_R = _bone_twist_rad(local_q[:, 8], self.shin_axis_R_t)
        tau_sh_L = _bone_twist_rad(local_q[:, 16], self.arm_axis_L_t)
        tau_sh_R = _bone_twist_rad(local_q[:, 17], self.arm_axis_R_t)
        sh_ang_rad = qlog(local_q[:, [16, 17]]).norm(dim=-1)
        sh_pen = (
            soft_box_hinge(tau_sh_L, -82.0, 82.0, 3.8)
            + soft_box_hinge(tau_sh_R, -82.0, 82.0, 3.8)
            + soft_box_hinge(sh_ang_rad, -148.0, 148.0, 4.5).sum(dim=-1)
        ) * 2.2
        tau_fa_L = _bone_twist_rad(local_q[:, 18], self.forearm_axis_L_t)
        tau_fa_R = _bone_twist_rad(local_q[:, 19], self.forearm_axis_R_t)
        el_ang_rad = qlog(local_q[:, [18, 19]]).norm(dim=-1)
        fa_pen = (
            soft_box_hinge(tau_fa_L, -72.0, 72.0, 3.5)
            + soft_box_hinge(tau_fa_R, -72.0, 72.0, 3.5)
            + soft_box_hinge(el_ang_rad, -138.0, 138.0, 4.2).sum(dim=-1)
        ) * 2.2
        is_se = getattr(self, "spread_eagle_turnout_t", None)
        hl_pen = soft_box_hinge(tau_hip_L, -60.0, 26.0, 2.4)
        hr_pen = soft_box_hinge(tau_hip_R, -26.0, 60.0, 2.4)
        al_pen = soft_box_hinge(tau_ank_L, -13.0, 13.0, 2.0)
        ar_pen = soft_box_hinge(tau_ank_R, -13.0, 13.0, 2.0)
        if is_se is not None:
            hl_pen = torch.where(is_se, soft_box_hinge(tau_hip_L, -94.0, 26.0, 2.6), hl_pen)
            hr_pen = torch.where(is_se, soft_box_hinge(tau_hip_R, -26.0, 94.0, 2.6), hr_pen)
            al_pen = torch.where(is_se, soft_box_hinge(tau_ank_L, -23.0, 15.0, 2.2), al_pen)
            ar_pen = torch.where(is_se, soft_box_hinge(tau_ank_R, -15.0, 23.0, 2.2), ar_pen)
        if is_sp_flex is not None:
            hl_pen = torch.where(is_sp_flex, soft_box_hinge(tau_hip_L, -92.0, 58.0, 2.8), hl_pen)
            hr_pen = torch.where(is_sp_flex, soft_box_hinge(tau_hip_R, -58.0, 92.0, 2.8), hr_pen)
            al_pen = torch.where(is_sp_flex, soft_box_hinge(tau_ank_L, -18.0, 18.0, 2.2), al_pen)
            ar_pen = torch.where(is_sp_flex, soft_box_hinge(tau_ank_R, -18.0, 18.0, 2.2), ar_pen)
        if side_boot_ank is not None:
            al_pen = torch.where(side_boot_ank[:, 0] > 0.25, soft_box_hinge(tau_ank_L, -24.0, 22.0, 2.2), al_pen)
            ar_pen = torch.where(side_boot_ank[:, 1] > 0.25, soft_box_hinge(tau_ank_R, -22.0, 24.0, 2.2), ar_pen)
        axial_twist_loss = (hl_pen * 3.8 + hr_pen * 3.8 + al_pen * 4.2 + ar_pen * 4.2 + sh_pen + fa_pen).mean()
        limb_loss = limb_loss + axial_twist_loss

        # Explicit human physiological envelopes on lumbar/thoracic spine (3,6,9), neck (12), collars (13,14), and head (15):
        # - On ice: supports full elite figure-skating layback/Biellmann/sit flexibility while `sp_smooth_dist` forbids single-vertebra kinking!
        # - Airborne (`flight_lock`): enforces tight upright jump posture so head/neck/spine never arch backward in flight!
        is_air = self.flight_lock_t
        is_sit_fold = getattr(self, "sit_spin_fold_t", None)
        is_lb_flex = getattr(self, "layback_flex_t", None)
        rv_sp = qlog(local_q[:, [3, 6, 9]])
        sp_x_ice = soft_box_hinge(rv_sp[..., 0], -23.5, 28.0, 2.6)
        sp_y_ice = soft_box_hinge(rv_sp[..., 1], -12.5, 12.5, 2.4)
        sp_z_ice = soft_box_hinge(rv_sp[..., 2], -15.0, 15.0, 2.5)
        if is_sp_flex is not None:
            sp_x_ice = torch.where(is_sp_flex[:, None], soft_box_hinge(rv_sp[..., 0], -31.5, 30.0, 2.8), sp_x_ice)
            sp_y_ice = torch.where(is_sp_flex[:, None], soft_box_hinge(rv_sp[..., 1], -12.0, 12.0, 2.4), sp_y_ice)
            sp_z_ice = torch.where(is_sp_flex[:, None], soft_box_hinge(rv_sp[..., 2], -16.0, 16.0, 2.5), sp_z_ice)
        if is_sit_fold is not None:
            # Pancake/cannonball sit-spin folds primarily at lumbo-sacral sp1 (+70..80 deg) while thoracic sp2,sp3 stay flat/open
            sit_sp_x = torch.cat([
                soft_box_hinge(rv_sp[:, 0:1, 0], -20.0, 82.0, 3.0),
                soft_box_hinge(rv_sp[:, 1:, 0], -24.0, 26.0, 2.8),
            ], dim=1)
            sp_x_ice = torch.where(is_sit_fold[:, None], sit_sp_x, sp_x_ice)
            sp_z_ice = torch.where(is_sit_fold[:, None], soft_box_hinge(rv_sp[..., 2], -18.0, 18.0, 2.5), sp_z_ice)
        if is_lb_flex is not None:
            # Classic & sideways layback: lumbar sp1 arches (-46 deg X) and bends laterally (+-42 deg Z) into thoracic sp2,sp3
            lb_sp_x = torch.cat([
                soft_box_hinge(rv_sp[:, 0:1, 0], -46.0, 18.0, 3.0),
                soft_box_hinge(rv_sp[:, 1:, 0], -35.0, 18.0, 2.8),
            ], dim=1)
            lb_sp_z = torch.cat([
                soft_box_hinge(rv_sp[:, 0:1, 2], -42.0, 42.0, 3.0),
                soft_box_hinge(rv_sp[:, 1:, 2], -32.0, 32.0, 2.8),
            ], dim=1)
            sp_x_ice = torch.where(is_lb_flex[:, None], lb_sp_x, sp_x_ice)
            sp_z_ice = torch.where(is_lb_flex[:, None], lb_sp_z, sp_z_ice)
        sp_x_air = soft_box_hinge(rv_sp[..., 0], -14.5, 25.0, 2.4)
        sp_pen = (
            torch.where(is_air[:, None], sp_x_air, sp_x_ice)
            + torch.where(is_air[:, None], soft_box_hinge(rv_sp[..., 1], -12.5, 12.5, 2.4), sp_y_ice)
            + torch.where(is_air[:, None], soft_box_hinge(rv_sp[..., 2], -15.0, 15.0, 2.5), sp_z_ice)
        ).sum(dim=-1)
        sp_step_sc = _t(np.deg2rad([10.5, 6.0, 7.0]), device=local_q.device)[None, None, :]
        sp_smooth_std = (
            ((rv_sp[:, 1] - 0.5 * (rv_sp[:, 0] + rv_sp[:, 2])) / np.deg2rad(6.0)).square().sum(dim=-1)
            + ((rv_sp[:, 1:] - rv_sp[:, :-1]) / sp_step_sc).square().sum(dim=(-1, -2))
        )
        sp_smooth_dist = sp_smooth_std
        if is_sit_fold is not None:
            th_pair_sc = _t(np.deg2rad([22.0, 7.5, 10.0]), device=local_q.device)[None, :]
            sp_smooth_sit = ((rv_sp[:, 2] - rv_sp[:, 1]) / th_pair_sc).square().sum(dim=-1)
            sp_smooth_dist = torch.where(is_sit_fold, sp_smooth_sit, sp_smooth_dist)
        if is_lb_flex is not None:
            lb_th_sc = _t(np.deg2rad([16.0, 7.0, 14.0]), device=local_q.device)[None, :]
            lb_lum_sc = _t(np.deg2rad([28.0, 8.0, 22.0]), device=local_q.device)[None, :]
            sp_smooth_lb = (
                ((rv_sp[:, 2] - rv_sp[:, 1]) / lb_th_sc).square().sum(dim=-1)
                + ((rv_sp[:, 1] - rv_sp[:, 0]) / lb_lum_sc).square().sum(dim=-1) * 0.5
            )
            sp_smooth_dist = torch.where(is_lb_flex, sp_smooth_lb, sp_smooth_dist)

        rv_nk = qlog(local_q[:, 12])
        nk_x_ice = soft_box_hinge(rv_nk[:, 0], -32.0, 28.0, 3.2)
        if is_sp_flex is not None:
            nk_x_ice = torch.where(is_sp_flex, soft_box_hinge(rv_nk[:, 0], -38.0, 28.0, 3.4), nk_x_ice)
        nk_x = torch.where(is_air, soft_box_hinge(rv_nk[:, 0], -18.0, 24.0, 3.0), nk_x_ice)
        nk_pen = nk_x + soft_box_hinge(rv_nk[:, 1], -28.0, 28.0, 3.2) + soft_box_hinge(rv_nk[:, 2], -17.0, 17.0, 3.0)

        rv_hd = qlog(local_q[:, 15])
        hd_x = torch.where(is_air, soft_box_hinge(rv_hd[:, 0], -20.0, 25.0, 3.2), soft_box_hinge(rv_hd[:, 0], -34.0, 28.0, 3.4))
        hd_pen = hd_x + soft_box_hinge(rv_hd[:, 1], -34.0, 34.0, 3.5) + soft_box_hinge(rv_hd[:, 2], -18.0, 18.0, 3.2)

        rv_col = qlog(local_q[:, [13, 14]])
        col_pen_std = soft_box_hinge(rv_col, -16.0, 16.0, 3.0).sum(dim=(-1, -2))
        is_ovh_col = getattr(self, "overhead_collar_t", None)
        is_col_elev = is_sp_flex if is_ovh_col is None else (is_ovh_col if is_sp_flex is None else (is_sp_flex | is_ovh_col))
        if is_col_elev is not None:
            col_sp_L = (
                soft_box_hinge(rv_col[:, 0, :2], -24.0, 24.0, 3.2).sum(dim=-1)
                + soft_box_hinge(rv_col[:, 0, 2], -16.0, 38.0, 3.4)
            )
            col_sp_R = (
                soft_box_hinge(rv_col[:, 1, :2], -24.0, 24.0, 3.2).sum(dim=-1)
                + soft_box_hinge(rv_col[:, 1, 2], -38.0, 16.0, 3.4)
            )
            col_pen = torch.where(is_col_elev, col_sp_L + col_sp_R, col_pen_std)
        else:
            col_pen = col_pen_std

        q_nh = qmul(local_q[:, 12], local_q[:, 15])
        rv_nh = qlog(q_nh)
        nh_x_ice = soft_box_hinge(rv_nh[:, 0], -62.0, 48.0, 3.6)
        if is_sp_flex is not None:
            nh_x_ice = torch.where(is_sp_flex, soft_box_hinge(rv_nh[:, 0], -72.0, 48.0, 3.8), nh_x_ice)
        nh_x = torch.where(is_air, soft_box_hinge(rv_nh[:, 0], -29.0, 42.0, 3.2), nh_x_ice)
        nh_pen = nh_x + soft_box_hinge(rv_nh[:, 1], -56.0, 56.0, 4.0) + soft_box_hinge(rv_nh[:, 2], -26.0, 26.0, 3.2)

        q_trunk = qmul(local_q[:, 3], qmul(local_q[:, 6], local_q[:, 9]))
        rv_tr = qlog(q_trunk)
        tr_corkscrew_pen = soft_box_hinge(rv_tr[:, 1], -28.0, 28.0, 3.2) * 2.5

        q_trunk_hd = qmul(q_trunk, q_nh)
        rv_th = qlog(q_trunk_hd)
        th_x_ice = soft_box_hinge(rv_th[:, 0], -128.0, 92.0, 4.5)
        th_z_ice = soft_box_hinge(rv_th[:, 2], -44.0, 44.0, 4.0)
        if is_sp_flex is not None:
            th_x_ice = torch.where(is_sp_flex, soft_box_hinge(rv_th[:, 0], -148.0, 96.0, 4.8), th_x_ice)
        if is_sit_fold is not None:
            th_x_ice = torch.where(is_sit_fold, soft_box_hinge(rv_th[:, 0], -128.0, 118.0, 4.8), th_x_ice)
        if is_lb_flex is not None:
            th_z_ice = torch.where(is_lb_flex, soft_box_hinge(rv_th[:, 2], -94.0, 94.0, 4.5), th_z_ice)
        th_x = torch.where(is_air, soft_box_hinge(rv_th[:, 0], -44.0, 78.0, 4.0), th_x_ice)
        th_z = torch.where(is_air, soft_box_hinge(rv_th[:, 2], -44.0, 44.0, 4.0), th_z_ice)
        th_pen = th_x + soft_box_hinge(rv_th[:, 1], -62.0, 62.0, 4.0) + th_z + tr_corkscrew_pen

        spine_head_loss = (sp_pen + sp_smooth_dist + nk_pen + hd_pen + col_pen + nh_pen + th_pen).mean()
        return limb_loss + spine_head_loss

    def compute_loss(self, stage_cfg: dict) -> tuple[torch.Tensor, dict]:
        st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
        mid = self.evaluate_at(self.idx_p_mid, self.b_p_mid, self.idx_mid, self.b_mid, self.beta_mid)
        n_proj = self.shoe_proj_local.shape[1]

        # 1. Kinematic coupling between Body FK ankles and Explicit Skate Splines + Reach Barrier
        ank_fk_pos, ank_fk_R = st["J"][:, [7, 8]], st["R"][:, [7, 8]]
        err_exp_cm2 = ((ank_fk_pos - st["O_sk"]) * 100.0).square().sum(-1)
        err_mid_cm2 = ((mid["J"][:, [7, 8]] - mid["O_sk"]) * 100.0).square().sum(-1)
        couple_pos = (err_exp_cm2 + 4.5 * (err_exp_cm2 - 0.06).clamp_min(0.0)).mean() + (
            err_mid_cm2 + 4.5 * (err_mid_cm2 - 0.06).clamp_min(0.0)
        ).mean()
        hip_to_sk = torch.linalg.vector_norm(st["O_sk"] - st["J"][:, [1, 2]], dim=-1)
        hip_to_sk_mid = torch.linalg.vector_norm(mid["O_sk"] - mid["J"][:, [1, 2]], dim=-1)
        reach_pen = (
            ((hip_to_sk - self.max_leg_reach_t[None]).clamp_min(0.0) * 100.0).square().mean()
            + ((hip_to_sk_mid - self.max_leg_reach_t[None]).clamp_min(0.0) * 100.0).square().mean()
            + ((self.min_leg_reach_t[None] - hip_to_sk).clamp_min(0.0) * 100.0).square().mean()
        ) * 20.0
        couple_pos = couple_pos + reach_pen

        rel_R = torch.matmul(ank_fk_R.transpose(-1, -2), st["R_sk"])
        rel_R_mid = torch.matmul(mid["R"][:, [7, 8]].transpose(-1, -2), mid["R_sk"])
        couple_rot = (3.0 - rel_R.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() + (
            3.0 - rel_R_mid.diagonal(dim1=-2, dim2=-1).sum(-1)
        ).mean()

        # 2. 2D Body (isolated nose outside spins; live 50 Hz head-spine orbit inside spins!) + Full-Span Foot Lock
        c_scale = float(stage_cfg.get("charb_scale", 2.6))
        mk_rest = st["J"][:, self.obs_joint_ids_t[1:]] + mv(st["R"][:, self.obs_joint_ids_t[1:]], self.body_offsets_t[:, 1:])
        sp_live = self.spin_zone_t > 0.5
        r12_hd = torch.where(sp_live[:, None, None], st["R"][:, 12], st["R"][:, 12].detach())
        j15_hd = torch.where(sp_live[:, None], st["J"][:, 15], st["J"][:, 15].detach())
        r_head_iso = r12_hd @ st["local_R"][:, 15]
        mk_nose = (j15_hd + mv(r_head_iso, self.body_offsets_t[:, 0]))[:, None]
        markers = torch.cat([mk_nose, mk_rest], dim=1)
        uv_body = self._proj_midpoint(markers) + self.body_rs_corr
        loss_body2d = mean_weighted(charbonnier((uv_body - self.body_uv_t) / 3.8, c_scale).sum(-1), self.body_w_t)

        shoes_3d = st["O_sk"][:, :, None] + torch.einsum("nfij,fvj->nfvi", st["R_sk"], self.shoe_proj_local_t)
        uv_shoe = self._proj_midpoint(shoes_3d.flatten(1, 2)).reshape(self.n, 2, n_proj, 2) + self.shoe_rs_corr
        uv_collar = uv_shoe[:, :, 0]
        uv_anat_foot = uv_shoe[:, :, 1:4]
        uv_support = uv_shoe[:, :, 4:]

        loss_foot2d = mean_weighted(charbonnier((uv_anat_foot - self.anat_foot_uv_t) / 3.5, c_scale).sum(-1), self.anat_foot_w_t)

        knee_uv_pred, ank_uv_pred = uv_body[:, 9:11], uv_body[:, 11:13]
        shin_up = knee_uv_pred - ank_uv_pred
        shin_up = shin_up / torch.linalg.vector_norm(shin_up, dim=-1, keepdim=True).clamp_min(1.0)
        shin_perp = torch.stack([-shin_up[:, :, 1], shin_up[:, :, 0]], dim=-1).detach()
        collar_trans = ((uv_collar - self.body_uv_t[:, 11:13]) * shin_perp).sum(-1) / 4.5
        loss_collar = mean_weighted(charbonnier(collar_trans, 2.0), self.body_w_t[:, 11:13]) * 0.35

        # 3. Whole-Shoe 16-Direction Non-Upward Support Bounds + Outward Overlap Boundary & Joint 2-Boot Union!
        ext_pred, dir_keep, mode, res_mask = self._mask_errors(shin_up, uv_support)
        w_mask = self.mask_conf_t[:, :, None] * dir_keep * (mode > 0).float()
        loss_mask_indiv = mean_weighted(charbonnier(res_mask / 3.8, 2.5), w_mask)

        has_ov = ((self.mask_mode_t[:, 0] == 2) | (self.mask_mode_t[:, 1] == 2)).float() * self.union_valid_t
        joint_dir_keep = torch.minimum(dir_keep[:, 0], dir_keep[:, 1])
        diff_pair_uni = torch.maximum(ext_pred[:, 0], ext_pred[:, 1]) - self.ext_union_t
        loss_mask_union = mean_weighted(charbonnier(diff_pair_uni / 4.0, 2.5), has_ov[:, None] * joint_dir_keep)
        loss_mask = loss_mask_indiv + 0.45 * loss_mask_union

        # Optional zero-holdout direct pixel & grasp observations (free boot during spins, steel segments, catch/Biellmann grasp)
        loss_direct_obs = torch.zeros((), device=self.device)
        if self.fb_idx_t is not None:
            vamp_ctr = 0.65 * uv_anat_foot[self.fb_idx_t, self.fb_foot_t, 0] + 0.35 * uv_anat_foot[self.fb_idx_t, self.fb_foot_t, 2]
            fb_err = (vamp_ctr - self.fb_uv_t) / (self.fb_rad_t[:, None] * 0.35)
            loss_direct_obs = loss_direct_obs + charbonnier(fb_err, 2.2).sum(-1).mean() * 1.40
        if self.st_idx_t is not None:
            bt_s = st["B_tail"][self.st_idx_t, self.st_foot_t]
            bf_s = st["B_front"][self.st_idx_t, self.st_foot_t]
            bp_s = st["B_pick"][self.st_idx_t, self.st_foot_t]
            u_bl_3d = (bf_s - bt_s) / torch.linalg.vector_norm(bf_s - bt_s, dim=-1, keepdim=True).clamp_min(1e-4)
            bt_full = bt_s - 0.018 * u_bl_3d
            uv_bl = self._proj_midpoint(torch.stack([bt_full, bp_s], dim=1), sl=self.st_idx_t)
            a_bl, b_bl = uv_bl[:, 0], uv_bl[:, 1]
            ab_bl = b_bl - a_bl
            ab_len2 = ab_bl.square().sum(-1, keepdim=True).clamp_min(1.0)
            for p_obs in (self.st_p0_t, self.st_p1_t):
                t_proj = (((p_obs - a_bl) * ab_bl).sum(-1, keepdim=True) / ab_len2).clamp(0.0, 1.0)
                near_pt = a_bl + t_proj * ab_bl
                loss_direct_obs = loss_direct_obs + charbonnier((p_obs - near_pt) / 3.5, 2.2).sum(-1).mean() * 0.85
        if self.grasp_idx_t is not None:
            u_fL = _t((self.rest[20] - self.rest[18]) / max(np.linalg.norm(self.rest[20] - self.rest[18]), 1e-6) * 0.065, device=self.device)
            u_fR = _t((self.rest[21] - self.rest[19]) / max(np.linalg.norm(self.rest[21] - self.rest[19]), 1e-6) * 0.065, device=self.device)
            palm_L = st["J"][self.grasp_idx_t, 20] + mv(st["R"][self.grasp_idx_t, 20], u_fL[None])
            palm_R = st["J"][self.grasp_idx_t, 21] + mv(st["R"][self.grasp_idx_t, 21], u_fR[None])
            seg_a = st["B_tail"][self.grasp_idx_t, self.grasp_foot_sub_t]
            seg_b_rear = st["B_mid"][self.grasp_idx_t, self.grasp_foot_sub_t]
            seg_b_full = st["B_pick"][self.grasp_idx_t, self.grasp_foot_sub_t] + _t([0.0, 0.0, 0.035], device=self.device)[None, :]
            seg_b = torch.where(self.grasp_full_sub_t[:, None], seg_b_full, seg_b_rear) if self.grasp_full_sub_t is not None else seg_b_rear
            seg_ab = seg_b - seg_a
            seg_l2 = seg_ab.square().sum(-1, keepdim=True).clamp_min(1e-6)
            t_gL = (((palm_L - seg_a) * seg_ab).sum(-1, keepdim=True) / seg_l2).clamp(0.0, 1.0)
            t_gR = (((palm_R - seg_a) * seg_ab).sum(-1, keepdim=True) / seg_l2).clamp(0.0, 1.0)
            d_gL = torch.linalg.vector_norm(palm_L - (seg_a + t_gL * seg_ab), dim=-1)
            d_gR = torch.linalg.vector_norm(palm_R - (seg_a + t_gR * seg_ab), dim=-1)
            if self.grasp_full_sub_t is not None:
                boot_a = st["O_sk"][self.grasp_idx_t, self.grasp_foot_sub_t]
                boot_ab = seg_a - boot_a
                boot_l2 = boot_ab.square().sum(-1, keepdim=True).clamp_min(1e-6)
                tb_L = (((palm_L - boot_a) * boot_ab).sum(-1, keepdim=True) / boot_l2).clamp(0.0, 1.0)
                tb_R = (((palm_R - boot_a) * boot_ab).sum(-1, keepdim=True) / boot_l2).clamp(0.0, 1.0)
                db_L = torch.linalg.vector_norm(palm_L - (boot_a + tb_L * boot_ab), dim=-1)
                db_R = torch.linalg.vector_norm(palm_R - (boot_a + tb_R * boot_ab), dim=-1)
                d_gL = torch.where(self.grasp_full_sub_t, torch.minimum(d_gL, db_L), d_gL)
                d_gR = torch.where(self.grasp_full_sub_t, torch.minimum(d_gR, db_R), d_gR)
            err_near = ((torch.minimum(d_gL, d_gR) - 0.022).clamp_min(0.0) * 100.0 / 1.8).square()
            err_both = ((d_gL - 0.032).clamp_min(0.0) * 100.0 / 2.0).square() + ((d_gR - 0.032).clamp_min(0.0) * 100.0 / 2.0).square()
            loss_direct_obs = loss_direct_obs + torch.where(self.grasp_mode_sub_t == 2, err_both, err_near).mean() * 4.20
        loss_foot2d = loss_foot2d + loss_direct_obs

        surf_3d = st["J"][:, self.surf_joints_t] + mv(st["R"][:, self.surf_joints_t], self.surf_offsets_t)
        surf_uv = self._proj_midpoint(surf_3d)
        roi = self.sil_roi_t
        grid = 2.0 * (surf_uv - roi[:, None, :2] + 0.5) / roi[:, None, 2:3].clamp_min(1.0) - 1.0
        sampled_dist = F.grid_sample(self.sil_dist_t, grid[:, :, None], align_corners=False, padding_mode="border")[:, 0, :, 0]
        in_frame = (grid.abs() < 1.0).all(-1) & (surf_uv[:, :, 0] > 0) & (surf_uv[:, :, 0] < 1920) & (surf_uv[:, :, 1] > 0) & (surf_uv[:, :, 1] < 1080)
        loss_sil = mean_weighted(charbonnier(sampled_dist / 5.0, 1.8), in_frame.float() * self.sil_active_t[:, None])

        # 4. Symmetric 3-Mode Straight-Blade Ice Contact + Kneeling Support & Non-Holonomic Skating Physics!
        cp = self.contact_prob
        on_foot = cp @ self.bits_t
        # Suppress only the minority foot below 0.35 so soft L/R uncertainty never pins BOTH feet flat onto z=0,
        # while preserving full grounding weight on the majority foot (and on both feet when cp_both is high).
        is_majority = on_foot >= (on_foot.amax(dim=-1, keepdim=True) - 1e-6)
        on_minor_sharp = ((on_foot - 0.35) / 0.65).clamp(0.0, 1.0).pow(1.45)
        on_foot_eff = torch.where(is_majority, on_foot, on_minor_sharp)
        kd_w = self.knee_down_t
        any_kd = kd_w.amax(dim=-1)
        any_palm = self.palm_support_t.amax(dim=-1) if self.palm_support_t is not None else torch.zeros_like(any_kd)
        any_body_sup = torch.maximum(any_kd, any_palm)
        ground_w = on_foot_eff.pow(1.35) * (1.0 - kd_w)
        flat_frac = (1.0 - self.heel_lift_gate - self.toe_lift_gate).clamp_min(0.0)
        flat_w = ground_w * flat_frac
        tip_w = ground_w * self.heel_lift_gate
        heel_w = ground_w * self.toe_lift_gate

        mid_flat_w = torch.minimum(flat_w[:-1], flat_w[1:])
        mid_heel_w = torch.minimum(heel_w[:-1], heel_w[1:])
        mid_kd_w = torch.minimum(kd_w[:-1], kd_w[1:])

        z_boot_exp = (st["O_sk"][:, :, 2:3] + torch.einsum("nfj,fvj->nfv", st["R_sk"][:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
        z_boot_mid = (mid["O_sk"][:, :, 2:3] + torch.einsum("nfj,fvj->nfv", mid["R_sk"][:, :, 2, :], self.boot_hull_t)).amin(dim=-1)
        loss_ice_pen = (
            (-st["z_low"] * 100.0 - 0.08).clamp_min(0.0).square().mean()
            + (-mid["z_low"] * 100.0 - 0.08).clamp_min(0.0).square().mean()
            + ((-z_boot_exp * 100.0 - 0.15).clamp_min(0.0).square() * kd_w).mean()
            + ((-z_boot_mid * 100.0 - 0.15).clamp_min(0.0).square() * mid_kd_w).mean()
            + ((0.033 - st["J"][:, [4, 5], 2]).clamp_min(0.0) * 100.0).square().mean()
            + ((0.033 - mid["J"][:, [4, 5], 2]).clamp_min(0.0) * 100.0).square().mean()
        )

        z_gliding_exp_cm = (st["blade_pts"][:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0
        z_gliding_mid_cm = (mid["blade_pts"][:, :, :3, 2] - self.rocker_clear_t[None]) * 100.0
        dz_pitch_exp_cm = z_gliding_exp_cm[:, :, 2] - z_gliding_exp_cm[:, :, 0]
        dz_pitch_mid_cm = z_gliding_mid_cm[:, :, 2] - z_gliding_mid_cm[:, :, 0]
        # Allow gentle spin-rocker clearance (~6.5 mm) during fast on-ice spins while keeping glides razor-flat (3.0 mm)
        pitch_tol_exp = torch.where(self.spin_zone_t[:, None] > 0.5, 0.65, 0.30)
        pitch_tol_mid = torch.maximum(pitch_tol_exp[:-1], pitch_tol_exp[1:])

        loss_flat_blade = (
            mean_weighted((z_gliding_exp_cm / pitch_tol_exp[:, :, None]).square().mean(dim=-1) + 0.6 * (dz_pitch_exp_cm / pitch_tol_exp).square(), flat_w)
            + mean_weighted((z_gliding_mid_cm / pitch_tol_mid[:, :, None]).square().mean(dim=-1) + 0.6 * (dz_pitch_mid_cm / pitch_tol_mid).square(), mid_flat_w)
        )
        z_tip_cm = torch.minimum(st["B_front"][:, :, 2], st["B_pick"][:, :, 2]) * 100.0
        loss_tip_ground = mean_weighted((z_tip_cm / 0.35).square(), tip_w + 0.6 * self.toe_pick_w_t * (1.0 - kd_w))
        z_heel_exp_cm = (st["B_tail"][:, :, 2] - self.rocker_clear_t[None, :, 0]) * 100.0
        z_heel_mid_cm = (mid["B_tail"][:, :, 2] - self.rocker_clear_t[None, :, 0]) * 100.0
        loss_heel_ground = (
            mean_weighted((z_heel_exp_cm / 0.32).square(), heel_w)
            + mean_weighted((z_heel_mid_cm / 0.32).square(), mid_heel_w)
        )
        loss_knee_ground = (
            mean_weighted(((st["J"][:, [4, 5], 2] - 0.038) * 100.0 / 0.85).square(), kd_w.pow(1.5))
            + mean_weighted(((mid["J"][:, [4, 5], 2] - 0.038) * 100.0 / 0.85).square(), mid_kd_w.pow(1.5))
        )
        loss_ground = loss_flat_blade + loss_tip_ground + loss_heel_ground + loss_knee_ground
        if self.palm_support_t is not None:
            u_pL = _t((self.rest[20] - self.rest[18]) / max(np.linalg.norm(self.rest[20] - self.rest[18]), 1e-6) * 0.065, device=self.device)
            u_pR = _t((self.rest[21] - self.rest[19]) / max(np.linalg.norm(self.rest[21] - self.rest[19]), 1e-6) * 0.065, device=self.device)
            z_pL = st["J"][:, 20, 2] + (st["R"][:, 20, 2, :] * u_pL[None]).sum(-1)
            z_pR = st["J"][:, 21, 2] + (st["R"][:, 21, 2, :] * u_pR[None]).sum(-1)
            z_palms = torch.stack([z_pL, z_pR], dim=-1)
            loss_ground = loss_ground + mean_weighted(((z_palms - 0.025) * 100.0 / 1.4).square(), self.palm_support_t)

        v_pick = (st["B_pick"][2:] - st["B_pick"][:-2]) / (2.0 * DT_S)
        v_bmid = (st["B_mid"][2:] - st["B_mid"][:-2]) / (2.0 * DT_S)
        v_btail = (st["B_tail"][2:] - st["B_tail"][:-2]) / (2.0 * DT_S)
        v_knee = (st["J"][2:, [4, 5]] - st["J"][:-2, [4, 5]]) / (2.0 * DT_S)
        loss_toepick_pivot = mean_weighted(
            charbonnier(v_pick[:, :, :2] / 0.14, 1.8).sum(-1),
            self.toe_pick_w_t[1:-1] * (1.0 - kd_w[1:-1]) * self.valid_d2_t[:, None],
        )
        if self.standing_lock.any():
            loss_toepick_pivot = loss_toepick_pivot + mean_weighted(
                charbonnier(v_bmid[:, :, :2] / 0.10, 1.5).sum(-1),
                self.standing_d2_w_t[:, None] * ground_w[1:-1] * self.valid_d2_t[:, None],
            )
            # Cross-cut & multi-second stationary hold world-XY lock on grounded skates & kneeling knees
            span_lock_terms = []
            for sa, sb in self.standing_spans:
                sl_sp = slice(sa, sb + 1)
                gw_sp = ground_w[sl_sp].detach()
                kw_sp = kd_w[sl_sp].detach()
                for f_st in (0, 1):
                    w_bf = gw_sp[:, f_st]
                    if float(w_bf.sum()) > 1.5:
                        mean_b = (st["B_mid"][sl_sp, f_st, :2] * w_bf[:, None]).sum(dim=0, keepdim=True) / w_bf.sum()
                        span_lock_terms.append((((st["B_mid"][sl_sp, f_st, :2] - mean_b) / 0.024).square().sum(-1) * w_bf).mean())
                    w_kf = kw_sp[:, f_st]
                    if float(w_kf.sum()) > 1.5:
                        mean_k = (st["J"][sl_sp, 4 + f_st, :2] * w_kf[:, None]).sum(dim=0, keepdim=True) / w_kf.sum()
                        span_lock_terms.append((((st["J"][sl_sp, 4 + f_st, :2] - mean_k) / 0.024).square().sum(-1) * w_kf).mean())
                p_mean_st = st["P"][sl_sp, :2].mean(dim=0, keepdim=True)
                span_lock_terms.append(((st["P"][sl_sp, :2] - p_mean_st) / 0.055).square().sum(-1).mean() * 0.45)
            if span_lock_terms:
                loss_toepick_pivot = loss_toepick_pivot + sum(span_lock_terms) / len(span_lock_terms)

        loss_vz = (
            mean_weighted(charbonnier(v_bmid[:, :, 2] / 0.14, 1.5), flat_w[1:-1] * self.valid_d2_t[:, None])
            + 0.5 * mean_weighted(charbonnier(v_btail[:, :, 2] / 0.15, 1.5), heel_w[1:-1] * self.valid_d2_t[:, None])
            + 0.6 * mean_weighted(charbonnier(v_knee[:, :, 2] / 0.14, 1.5), kd_w[1:-1] * self.valid_d2_t[:, None])
        )

        # Bidirectional tangent carving with braking-deceleration relaxation (keeps fast deep-edge centripetal arcs tight!):
        chord_xy = st["B_front"][1:-1, :, :2] - st["B_tail"][1:-1, :, :2]
        chord_norm = torch.linalg.vector_norm(chord_xy, dim=-1)
        h_unit = chord_xy / chord_norm.clamp_min(0.05)[..., None]
        n_perp = torch.stack([-h_unit[:, :, 1], h_unit[:, :, 0]], dim=-1)

        v_xy = v_bmid[:, :, :2]
        speed_xy = torch.linalg.vector_norm(v_xy, dim=-1)
        v_perp = (v_xy * n_perp).sum(dim=-1)
        a_sk_xy = torch.linalg.vector_norm(
            (st["B_mid"][2:, :, :2] - 2.0 * st["B_mid"][1:-1, :, :2] + st["B_mid"][:-2, :, :2]) / (DT_S ** 2),
            dim=-1,
        )
        skid_relax = 1.0 / (1.0 + (a_sk_xy / 5.5).square())
        moving_mask = ((speed_xy - 0.85) / 0.65).clamp(0.0, 1.0)
        glide_w = (
            (flat_w[1:-1] + 0.85 * heel_w[1:-1])
            * self.pivot_relax_t[1:-1]
            * skid_relax
            * (1.0 - self.toe_pick_w_t[1:-1])
            * (1.0 - self.spin_zone_t[1:-1, None])
            * moving_mask
            * (chord_norm > 0.08).float()
            * self.valid_d2_t[:, None]
        )
        loss_glide = mean_weighted(
            charbonnier(v_perp / 0.11, 1.8),
            glide_w,
        )

        # 4c. Grounded CoM SI Acceleration, Inverted-Pendulum Lean Balance & Skate/Pelvis Jerk!
        com = st["com"]
        P_pos = st["P"]
        O_pos = st["O_sk"]
        acc_com = (com[2:] - 2.0 * com[1:-1] + com[:-2]) / (DT_S ** 2)
        acc_P = (P_pos[2:] - 2.0 * P_pos[1:-1] + P_pos[:-2]) / (DT_S ** 2)
        a_xy_norm = torch.linalg.vector_norm(acc_com[:, :2], dim=-1)
        a_P_xy_norm = torch.linalg.vector_norm(acc_P[:, :2], dim=-1)
        on_ice_any = (1.0 - cp[1:-1, 0] + any_body_sup[1:-1]).clamp(0.0, 1.0)
        gw_acc = self.grounded_acc_w_t * on_ice_any
        hw_acc = self.horiz_acc_w_t * on_ice_any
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
                self.impulse_d2_w_t,
            )
        )

        w_sup_bl = on_foot_eff[1:-1] * (1.0 - kd_w[1:-1])
        w_sup_kn = kd_w[1:-1]
        w_sup_sum = (w_sup_bl + w_sup_kn).sum(dim=-1, keepdim=True)
        c_sup_xy = (
            (st["B_mid"][1:-1, :, :2] * w_sup_bl[:, :, None]).sum(dim=1)
            + (st["J"][1:-1, [4, 5], :2] * w_sup_kn[:, :, None]).sum(dim=1)
        ) / w_sup_sum.clamp_min(0.10)
        z_com_mid = com[1:-1, 2].clamp_min(0.45)
        z_com_mid = torch.where(any_body_sup[1:-1] > 0.1, com[1:-1, 2].clamp_min(0.32), z_com_mid)
        a_lean_xy = GRAVITY_M_S2 * (com[1:-1, :2] - c_sup_xy) / z_com_mid[:, None]
        lean_w = gw_acc * (w_sup_sum[:, 0] > 0.55).float() * (1.0 - 0.65 * any_body_sup[1:-1])
        loss_balance = mean_weighted(charbonnier((acc_com[:, :2] - a_lean_xy) / 2.4, 1.6).sum(-1), lean_w)

        dt3 = 3.0 * DT_S
        jerk_com = (com[6:] - 3.0 * com[4:-2] + 3.0 * com[2:-4] - com[:-6]) / (dt3 ** 3)
        jerk_P = (P_pos[6:] - 3.0 * P_pos[4:-2] + 3.0 * P_pos[2:-4] - P_pos[:-6]) / (dt3 ** 3)
        jerk_sk = (O_pos[6:] - 3.0 * O_pos[4:-2] + 3.0 * O_pos[2:-4] - O_pos[:-6]) / (dt3 ** 3)
        # 1-frame skate positional acceleration & jerk smoothness (eliminates 2-frame lifted-skate wiggling!)
        acc_sk_1f = (O_pos[2:] - 2.0 * O_pos[1:-1] + O_pos[:-2]) / (DT_S ** 2)
        non_jump_d2 = self.valid_d2_t * _t((~(self.jump_spin_zone[1:-1] | self.spin_zone[1:-1])).astype(np.float32), device=self.device)
        loss_si_jerk = (
            mean_weighted((jerk_com[:, :2] / 19.0).square().sum(-1) + (jerk_P[:, :2] / 24.0).square().sum(-1), self.stride3_horiz_jerk_w_t)
            + mean_weighted((jerk_com[:, 2] / 22.0).square() + (jerk_P[:, 2] / 26.0).square(), self.stride3_jerk_w_t)
            + mean_weighted((jerk_sk / 48.0).square().sum((-1, -2)), self.stride3_jerk_w_t)
            + mean_weighted((acc_sk_1f / 11.5).square().sum((-1, -2)), non_jump_d2) * 0.55
        )

        # 4d. Airborne Free-Flight Exact Parabola + Internal Pelvis/Thorax Whip Prevention + Angular Momentum Conservation
        air_w = cp[:, 0].square() * (1.0 - any_body_sup).square()
        air_d2_w = air_w[1:-1] * self.valid_d2_t
        g_vec = _t([0.0, 0.0, -GRAVITY_M_S2], device=self.device)
        thorax = st["J"][:, 9]
        acc_thorax = (thorax[2:] - 2.0 * thorax[1:-1] + thorax[:-2]) / (DT_S ** 2)
        loss_flight_exp = mean_weighted(
            ((acc_com - g_vec) / 1.1).square().sum(-1)
            + ((acc_P - acc_com) / 7.5).square().sum(-1)
            + ((acc_thorax - acc_com) / 8.5).square().sum(-1),
            air_d2_w,
        )
        mid_acc_com = (0.5 * (com[:-1] + com[1:]) - mid["com"]) * (8.0 / (DT_S ** 2))
        air_mid_w = torch.minimum(air_w[:-1], air_w[1:])
        loss_flight_mid = mean_weighted(((mid_acc_com - g_vec) / 1.1).square().sum(-1), air_mid_w)

        cen, srot = st["seg_centers"], st["seg_rots"]
        rel_seg = torch.matmul(srot[2:], srot[:-2].transpose(-1, -2))
        skew = (rel_seg - rel_seg.transpose(-1, -2)) / (4.0 * DT_S)
        omega_seg = torch.stack([skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1)
        r_rel = cen[1:-1] - com[1:-1, None]
        v_seg = (cen[2:] - cen[:-2]) / (2.0 * DT_S)
        I_world = torch.matmul(torch.matmul(srot[1:-1], self.mass_inertia_t[None]), srot[1:-1].transpose(-1, -2))
        L_com = ((torch.linalg.cross(r_rel, v_seg, dim=-1) + mv(I_world, omega_seg)) * self.mass_frac_t[None, :, None]).sum(dim=1)
        dL_dt = (L_com[1:] - L_com[:-1]) / DT_S
        loss_ang_mom = mean_weighted(charbonnier(dL_dt / 0.45, 1.5).sum(-1), torch.minimum(air_d2_w[:-1], air_d2_w[1:]))

        # 5. 3D Dual-Skate Repulsive Clearance
        coll_w = st["O_sk"][:, :, None] + torch.einsum("nfij,fkj->nfki", st["R_sk"], self.coll_local_t)
        dist_lr = torch.cdist(coll_w[:, 0], coll_w[:, 1])
        loss_clearance = ((0.042 - dist_lr).clamp_min(0.0) * 100.0).square().mean()

        # 6. GVHMR Pose & Angular-Velocity Priors + 1-Frame Body/Skate Rotational Acceleration & Jerk Smoothness
        dq_prior_err = qmul(qconj(self.prior_q21_t), st["local_q"][:, 1:22])
        ang_err2_21 = qlog(dq_prior_err).square().sum(-1)
        dq_root_err = qmul(qconj(self.prior_root_q_t), st["local_q"][:, 0])
        ang_err2_root = qlog(dq_root_err).square().sum(-1) / (np.deg2rad(22.0) ** 2)
        loss_prior_pose = (ang_err2_21 * self.prior_inv_var_t).sum(-1).mean() * 0.11 + (ang_err2_root * self.prior_root_w_t).mean() * 0.28

        omega_body_1 = qlog(qmul(qconj(st["local_q"][:-1]), st["local_q"][1:])) / DT_S
        omega_skate_1 = qlog(qmul(qconj(st["q_sk"][:-1]), st["q_sk"][1:])) / DT_S

        vel_err2 = ((omega_body_1[:, 1:22] - self.prior_omega21_t) / 2.2).square().sum(-1)
        loss_prior_vel = ((vel_err2 * self.prior_vel_w21_t).sum(-1)).mean() * 0.11

        alpha_body_1 = (omega_body_1[1:] - omega_body_1[:-1]) / DT_S
        alpha_skate_1 = (omega_skate_1[1:] - omega_skate_1[:-1]) / DT_S
        jerk_skate_1 = (alpha_skate_1[1:] - alpha_skate_1[:-1]) / DT_S

        loss_rot_smooth = (
            (alpha_body_1.square().sum(-1) * self.body_alpha_inv_sc2_t).sum(-1).mean() * 0.065
            + (alpha_skate_1.square() * self.skate_alpha_w_t).sum((-1, -2)).mean() * 0.35
            + (jerk_skate_1.square() * self.skate_jerk_w_t).sum((-1, -2)).mean() * 0.22
        )

        # Enforce stiff-boot ankle limits directly on EFFECTIVE shin-to-skate quaternion + full spine/neck/head anatomy!
        q_loc = st["local_q"]
        q_shin_L = st["R"][:, 4]
        q_shin_R = st["R"][:, 5]
        rel_ank_L = torch.matmul(q_shin_L.transpose(-1, -2), st["R_sk"][:, 0])
        rel_ank_R = torch.matmul(q_shin_R.transpose(-1, -2), st["R_sk"][:, 1])
        # Convert effective shin-to-skate rotation matrix to quaternion via q_loc[:, 7/8] when coupled, or exact matrix->quat
        # Note: R[:, 4] = R_0 @ R_1 @ R_4; in SMPL-X local chain, R_4_world == qmatrix(q_0 * q_1 * q_4)!
        q_w_shin_L = qmul(qmul(q_loc[:, 0], q_loc[:, 1]), q_loc[:, 4])
        q_w_shin_R = qmul(qmul(q_loc[:, 0], q_loc[:, 2]), q_loc[:, 5])
        q_eff_L = qmul(qconj(q_w_shin_L), st["q_sk"][:, 0])
        q_eff_R = qmul(qconj(q_w_shin_R), st["q_sk"][:, 1])
        del rel_ank_L, rel_ank_R
        q_eff = torch.stack([q_eff_L, q_eff_R], dim=1)
        dq_eff = qmul(qconj(q_eff[:-1]), q_eff[1:])
        dq_eff = torch.where(dq_eff[..., 3:4] < 0.0, -dq_eff, dq_eff)
        omega_eff = qlog(dq_eff) / DT_S
        alpha_eff = (omega_eff[1:] - omega_eff[:-1]) / DT_S
        loss_rot_smooth = (
            loss_rot_smooth
            + (omega_eff.square() * self.eff_ank_vel_w_t).sum((-1, -2)).mean() * 0.12
            + (alpha_eff.square() * self.eff_ank_acc_w_t).sum((-1, -2)).mean() * 0.16
        )
        q_for_anat = q_loc.clone()
        q_for_anat[:, 7] = q_eff_L
        q_for_anat[:, 8] = q_eff_R
        loss_anatomy = self._anatomical_structure_loss(q_for_anat)

        terms = dict(
            couple_pos=couple_pos * stage_cfg["w_couple_pos"],
            couple_rot=couple_rot * stage_cfg["w_couple_rot"],
            body2d=loss_body2d * stage_cfg["w_body2d"],
            foot2d=loss_foot2d * stage_cfg["w_foot2d"],
            collar2d=loss_collar * stage_cfg["w_body2d"],
            mask_env=loss_mask * stage_cfg["w_mask"],
            sil=loss_sil * stage_cfg["w_sil"],
            ice_pen=loss_ice_pen * stage_cfg["w_ice_pen"],
            ground=loss_ground * stage_cfg["w_ground"],
            toepick=loss_toepick_pivot * stage_cfg["w_toepick"],
            vz=loss_vz * stage_cfg["w_vz"],
            glide=loss_glide * stage_cfg["w_glide"],
            com_acc=loss_com_acc * stage_cfg["w_com_dyn"],
            balance=loss_balance * stage_cfg["w_balance"],
            si_jerk=loss_si_jerk * stage_cfg["w_com_dyn"],
            flight=(loss_flight_exp + 0.70 * loss_flight_mid) * stage_cfg["w_flight"],
            ang_mom=loss_ang_mom * stage_cfg["w_ang_mom"],
            clearance=loss_clearance * stage_cfg["w_clearance"],
            prior_pose=loss_prior_pose * stage_cfg["w_prior_pose"],
            prior_vel=loss_prior_vel * stage_cfg["w_prior_vel"],
            rot_smooth=loss_rot_smooth * stage_cfg["w_rot_smooth"],
            anatomy=loss_anatomy * stage_cfg["w_anatomy"],
        )
        total = sum(terms.values())
        return total, {k: float(v.detach()) for k, v in terms.items()}

    def run(self, log_path: Path | None = None) -> dict:
        stages = [
            dict(
                name="stage1_human_and_flat_blade_trajectory",
                steps=260, lr=0.010, charb_scale=7.0,
                w_couple_pos=1.60, w_couple_rot=16.0,
                w_body2d=4.80, w_foot2d=5.20, w_mask=2.80, w_sil=0.35,
                w_ice_pen=30.0, w_ground=3.00, w_toepick=5.50, w_vz=1.60, w_glide=2.60,
                w_com_dyn=2.60, w_balance=1.50,
                w_flight=5.00, w_ang_mom=1.00, w_clearance=3.00,
                w_prior_pose=2.00, w_prior_vel=1.80, w_rot_smooth=2.20, w_anatomy=3.20,
            ),
            dict(
                name="stage2_tight_2d_skate_and_3f3t",
                steps=320, lr=0.0045, charb_scale=3.8,
                w_couple_pos=5.50, w_couple_rot=38.0,
                w_body2d=6.20, w_foot2d=6.80, w_mask=4.40, w_sil=0.40,
                w_ice_pen=40.0, w_ground=4.80, w_toepick=8.00, w_vz=2.40, w_glide=4.00,
                w_com_dyn=2.80, w_balance=1.60,
                w_flight=8.50, w_ang_mom=1.60, w_clearance=5.00,
                w_prior_pose=1.50, w_prior_vel=1.60, w_rot_smooth=2.50, w_anatomy=4.00,
            ),
            dict(
                name="stage3_exact_closure_and_blade_polish",
                steps=260, lr=0.002, charb_scale=2.6,
                w_couple_pos=20.0, w_couple_rot=75.0,
                w_body2d=6.20, w_foot2d=6.80, w_mask=4.40, w_sil=0.40,
                w_ice_pen=50.0, w_ground=6.20, w_toepick=9.00, w_vz=2.80, w_glide=4.40,
                w_com_dyn=3.00, w_balance=1.60,
                w_flight=11.0, w_ang_mom=2.00, w_clearance=6.00,
                w_prior_pose=1.35, w_prior_vel=1.50, w_rot_smooth=2.80, w_anatomy=4.50,
            ),
        ]

        t0 = time.perf_counter()
        history = []
        for s_idx, cfg in enumerate(stages):
            if s_idx > 0:
                self._fold_parameters()
                self.refresh_rolling_shutter()
                if s_idx == 1:
                    self._recheck_transient_2d_leg_swaps()
                self.update_contact_phases()
            params = [self.dp_body, self.dw_body, self.dp_skate, self.dw_skate]
            opt = torch.optim.Adam(params, lr=cfg["lr"])
            steps = cfg["steps"]
            best_loss = float("inf")
            best_state = None
            for it in range(steps + 1):
                if s_idx < 2 and it > 0 and it % 35 == 0 and it <= steps - 45:
                    self.update_contact_phases()
                opt.zero_grad()
                loss, parts = self.compute_loss(cfg)
                loss_val = float(loss.detach())
                if s_idx == 2 and it >= int(steps * 0.50) and loss_val < best_loss:
                    best_loss = loss_val
                    best_state = [p.detach().clone() for p in params]
                if it < steps:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 15.0)
                    opt.step()
                    if it in (int(steps * 0.55), int(steps * 0.82)):
                        for g in opt.param_groups:
                            g["lr"] *= 0.5
                if it % 40 == 0 or it == steps:
                    row = dict(
                        stage=cfg["name"], step=it, total=round(loss_val, 4),
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        top_terms={k: round(v, 3) for k, v in parts.items() if v >= 0.02},
                    )
                    history.append(row)
                    print(f"[{cfg['name']} {it:03d}/{steps}] loss={row['total']:.4f} ({row['elapsed_s']}s) {row['top_terms']}", flush=True)
                    if log_path is not None:
                        with log_path.open("a", encoding="utf8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if s_idx == 2 and best_state is not None:
                with torch.no_grad():
                    for p, b in zip(params, best_state):
                        p.copy_(b)

        self._fold_parameters()
        self.refresh_rolling_shutter()
        cp = self.update_contact_phases()
        return dict(history=history, contact_prob=cp, elapsed_s=round(time.perf_counter() - t0, 2))

    def _recheck_transient_2d_leg_swaps(self) -> None:
        """Un-swap short (<= 5-frame) transient 2D L/R lower-limb detector inversions outside spins
        where the smooth Stage-1 C2 3D trajectory unambiguously matches the flipped 2D ankle/foot pair.
        """
        with torch.no_grad():
            st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
            mk_rest = st["J"][:, self.obs_joint_ids_t[1:]] + mv(st["R"][:, self.obs_joint_ids_t[1:]], self.body_offsets_t[:, 1:])
            r_head_iso = st["R"][:, 12] @ st["local_R"][:, 15]
            mk_nose = (st["J"][:, 15] + mv(r_head_iso, self.body_offsets_t[:, 0]))[:, None]
            uv_pred = (self._proj_midpoint(torch.cat([mk_nose, mk_rest], dim=1)) + self.body_rs_corr).cpu().numpy()

        ok_ank = (
            (~self.spin_zone)
            & (~self.boots_offscreen)
            & self.body_valid_np[:, 11]
            & self.body_valid_np[:, 12]
            & (np.linalg.norm(self.body_uv_np[:, 11] - self.body_uv_np[:, 12], axis=-1) > 26.0)
            & (np.linalg.norm(uv_pred[:, 11] - uv_pred[:, 12], axis=-1) > 24.0)
        )
        d_same = np.linalg.norm(uv_pred[:, 11] - self.body_uv_np[:, 11], axis=-1) + np.linalg.norm(uv_pred[:, 12] - self.body_uv_np[:, 12], axis=-1)
        d_swap = np.linalg.norm(uv_pred[:, 11] - self.body_uv_np[:, 12], axis=-1) + np.linalg.norm(uv_pred[:, 12] - self.body_uv_np[:, 11], axis=-1)
        cand = np.flatnonzero(ok_ank & (d_swap + np.maximum(30.0, 0.14 * self.px_per_m) < d_same) & (d_swap < np.maximum(42.0, 0.22 * self.px_per_m)))
        if len(cand) == 0:
            return
        runs: list[list[int]] = [[int(cand[0]), int(cand[0])]]
        for idx_c in cand[1:]:
            if int(idx_c) <= runs[-1][1] + 2:
                runs[-1][1] = int(idx_c)
            else:
                runs.append([int(idx_c), int(idx_c)])
        short_swaps = []
        for ra, rb in runs:
            if (rb - ra + 1) <= 5:
                for gi in range(ra, rb + 1):
                    if ok_ank[gi] and (d_swap[gi] + 24.0 < d_same[gi]):
                        short_swaps.append(gi)
        if not short_swaps:
            return
        with torch.no_grad():
            for gi in short_swaps:
                for s_a, s_b in ((7, 8), (9, 10), (11, 12)):
                    self.body_uv_np[gi, [s_a, s_b]] = self.body_uv_np[gi, [s_b, s_a]]
                    self.body_valid_np[gi, [s_a, s_b]] = self.body_valid_np[gi, [s_b, s_a]]
                    self.body_uv_t[gi, [s_a, s_b]] = self.body_uv_t[gi, [s_b, s_a]]
                    self.body_w_t[gi, [s_a, s_b]] = self.body_w_t[gi, [s_b, s_a]]
                self.anat_foot_uv_np[gi, [0, 1]] = self.anat_foot_uv_np[gi, [1, 0]]
                self.anat_foot_conf_np[gi, [0, 1]] = self.anat_foot_conf_np[gi, [1, 0]]
                self.anat_foot_uv_t[gi, [0, 1]] = self.anat_foot_uv_t[gi, [1, 0]]
                self.anat_foot_w_base_t[gi, [0, 1]] = self.anat_foot_w_base_t[gi, [1, 0]]
                self.anat_foot_w_t[gi, [0, 1]] = self.anat_foot_w_t[gi, [1, 0]]
                self.ext_mask_t[gi, [0, 1]] = self.ext_mask_t[gi, [1, 0]]
                self.mask_mode_t[gi, [0, 1]] = self.mask_mode_t[gi, [1, 0]]
                self.mask_conf_t[gi, [0, 1]] = self.mask_conf_t[gi, [1, 0]]
        print(f"  [Post-Stage-1 C2 check] Un-swapped {len(short_swaps)} transient 2D L/R lower-limb frames.", flush=True)

    def export_motion(self, out_npz_path: Path, run_info: dict, *, crop_broadcast_clock: bool = False) -> dict:
        b = self.bundle
        with torch.no_grad():
            st = self.evaluate_at(self.idx_p_exp, self.b_p_exp, self.idx_exp, self.b_exp, self.beta_exp)
            P = st["P"].cpu().numpy().astype(np.float64)
            local_R22 = st["local_R"].cpu().numpy().astype(np.float64)
            J_fk = st["J"].cpu().numpy().astype(np.float64)
            O_sk = st["O_sk"].cpu().numpy().astype(np.float64)
            R_sk = st["R_sk"].cpu().numpy().astype(np.float64)
            blade_pts_w = st["blade_pts"].cpu().numpy().astype(np.float64)
            heel_gate_np = self.heel_lift_gate.cpu().numpy().astype(np.float32)
            toe_gate_np = self.toe_lift_gate.cpu().numpy().astype(np.float32)

        pre_gap_mm = float(np.max(np.linalg.norm(J_fk[:, [7, 8]] - O_sk, axis=-1)) * 1000.0)
        R_closed = local_R22.copy()
        legs = [1, 2, 4, 5, 7, 8]
        bones_leg = np.stack([
            self.rest[[1, 2]] - self.rest[0],
            self.rest[[4, 5]] - self.rest[[1, 2]],
            self.rest[[7, 8]] - self.rest[[4, 5]],
        ])
        basis_np = authored_bases(self.rest)
        knee_hinges = basis_np[:2, :, 0]
        move_ankle_endpoints(R_closed, legs, np.arange(self.n), O_sk - J_fk[:, [7, 8]], bones_leg, knee_hinges)

        body_dict = dict(
            rest=self.rest, parents=self.parents,
            mass_ids=self.mass_ids, mass_offsets=b["mass_offsets"], mass_fraction=b["mass_fraction"],
        )
        local55 = np.empty((self.n, 55, 3, 3), dtype=np.float64)
        local55[:, :22] = R_closed
        local55[:, 22:] = Rotation.from_quat(b["tail_local_quaternion"].reshape(-1, 4)).as_matrix().reshape(self.n, 33, 3, 3)
        _, glob_R, _, _ = evaluate_fk(P, local55, body_dict, self.mount_local)
        for f, (shin_j, ank_j) in enumerate(((4, 7), (5, 8))):
            local55[:, ank_j] = glob_R[:, shin_j].swapaxes(-1, -2) @ R_sk[:, f]
        pos_final, glob_final, _, com_final = evaluate_fk(P, local55, body_dict, self.mount_local)
        post_gap_mm = float(np.max(np.linalg.norm(pos_final[:, [7, 8]] - O_sk, axis=-1)) * 1000.0)
        post_rot_deg = float(np.degrees(np.max(np.linalg.norm(
            Rotation.from_matrix((glob_final[:, [7, 8]].swapaxes(-1, -2) @ R_sk).reshape(-1, 3, 3)).as_rotvec(), axis=-1
        ))))

        local_quat55 = make_quat(local55)

        # Project post-closure leg & ankle rotations local55[:, [1, 2, 4, 5, 7, 8]] back onto the Lie-spline controls
        # so saved body_rotation_controls & body_edge_reference_quaternion evaluate identically (< 0.1 deg) to local_quaternion!
        q_body_ctrl_np = self.q_body_base.detach().cpu().numpy().astype(np.float64).copy()
        q_legs_target_np = align_quaternion_signs(rot_to_quat_np(local55[:, legs]))
        t_clamped_exp = np.clip(self.greville, self.times[0], self.times[-1])
        q_legs_init = np.empty((self.m, len(legs), 4), dtype=np.float64)
        for lj in range(len(legs)):
            for c_q in range(4):
                q_legs_init[:, lj, c_q] = np.interp(t_clamped_exp, self.times, q_legs_target_np[:, lj, c_q])
        q_legs_init /= np.linalg.norm(q_legs_init, axis=-1, keepdims=True).clip(1e-8)
        q_legs_init = align_quaternion_signs(q_legs_init)
        chart_legs_init = edge_chart_from_quat_controls(q_legs_init)

        q_legs_base_t = _t(q_legs_init, device=self.device)
        ch_legs_t = _t(chart_legs_init, device=self.device)
        q_legs_tgt_t = _t(q_legs_target_np, device=self.device)
        p_zero_t = torch.zeros((self.m, 1), device=self.device)
        dp_zero_t = torch.zeros((self.m, 1), device=self.device)
        dw_fit = torch.nn.Parameter(torch.zeros((self.m, len(legs), 3), device=self.device))
        opt_fit = torch.optim.Adam([dw_fit], lr=0.045)
        for _ in range(55):
            opt_fit.zero_grad(set_to_none=True)
            _, q_ev, _ = eval_lie_spline(p_zero_t, q_legs_base_t, ch_legs_t, dp_zero_t, dw_fit, self.idx_exp, self.b_exp, self.beta_exp)
            err_rot = qlog(qmul(qconj(q_ev), q_legs_tgt_t))
            d2_dw = dw_fit[2:] - 2.0 * dw_fit[1:-1] + dw_fit[:-2]
            loss_fit = err_rot.square().mean() + 2e-4 * d2_dw.square().mean()
            loss_fit.backward()
            opt_fit.step()
        with torch.no_grad():
            q_legs_fitted = qmul(q_legs_base_t, qexp(dw_fit))
            q_legs_fitted = q_legs_fitted / torch.linalg.vector_norm(q_legs_fitted, dim=-1, keepdim=True).clamp_min(1e-8)
            q_body_ctrl_np[:, legs] = align_quaternion_signs(q_legs_fitted.cpu().numpy().astype(np.float64))
        chart_body_export_np = edge_chart_from_quat_controls(q_body_ctrl_np)

        body_rot_ctrl = Rotation.from_quat(q_body_ctrl_np.reshape(-1, 4)).as_matrix().reshape(self.m, 22, 3, 3)
        skate_rot_ctrl = Rotation.from_quat(self.q_skate_base.cpu().numpy().reshape(-1, 4)).as_matrix().reshape(self.m, 2, 3, 3)

        skate_fields = {
            k: b[k] for k in (
                "mount_local_m", "boot_shell_local_m", "skate_mesh_local_m", "skate_mesh_faces",
                "skate_mesh_parts", "skate_mesh_regions", "skate_upper_rings", "skate_dimensions_m",
                "skate_cavity_local_m", "skate_cavity_faces", "skate_edge_local_m",
                "blade_pts_local_m", "blade_rocker_clear_m", "anat_foot_local_m",
            ) if k in b
        }

        exp_sl = slice(None)
        if crop_broadcast_clock and "broadcast_clock_pts_range" in b:
            p_lo, p_hi = int(b["broadcast_clock_pts_range"][0]), int(b["broadcast_clock_pts_range"][1])
            keep_m = (self.pts >= p_lo) & (self.pts <= p_hi)
            if keep_m.any():
                k_idx = np.flatnonzero(keep_m)
                exp_sl = slice(int(k_idx[0]), int(k_idx[-1]) + 1)

        pts_exp = self.pts[exp_sl]
        P_exp = P[exp_sl]
        quat_exp = align_quaternion_signs(local_quat55[exp_sl])
        O_sk_exp = O_sk[exp_sl]
        R_sk_exp = R_sk[exp_sl]
        blade_exp = blade_pts_w[exp_sl]
        heel_exp = heel_gate_np[exp_sl]
        toe_exp = toe_gate_np[exp_sl]
        cp_exp = run_info["contact_prob"][exp_sl].astype(np.float32)

        write_packet(
            out_npz_path,
            pts=pts_exp,
            time_base=np.array([1, 12800], dtype=np.int32),
            pelvis_world_m=P_exp,
            local_quaternion=quat_exp,
            betas=b["betas"],
            rest=self.rest,
            parents=self.parents,
            stature_barefoot_m=b["stature_barefoot_m"],
            stature_parent_sha256=b["stature_parent_sha256"],
            stature_method=b["stature_method"],
            mass_ids=self.mass_ids,
            mass_offsets=b["mass_offsets"],
            mass_fraction=b["mass_fraction"],
            mass_inertia=b["mass_inertia"],
            relative_mass_per_skate=b["relative_mass_per_skate"],
            source_sha256=b["source_sha256"],
            camera_sha256=b["camera_sha256"],
            **({} if self.projection_test is None else dict(
                diagnostic_only=True, projection_test_offset_px=self.projection_test[exp_sl],
            )),
            skate_upper_binding=np.array("rigid_registered_ankle"),
            body_curve_knots_s=self.knots_p,
            curve_knots_s=self.knots,
            body_position_controls_m=self.p_body_base.cpu().numpy().astype(np.float64),
            body_rotation_controls=body_rot_ctrl.astype(np.float64),
            body_edge_reference_quaternion=chart_body_export_np.astype(np.float64),
            skate_position_controls_m=self.p_skate_base.cpu().numpy().astype(np.float64),
            skate_rotation_controls=skate_rot_ctrl.astype(np.float64),
            skate_edge_reference_quaternion=self.chart_skate.cpu().numpy().astype(np.float64),
            skate_world_origin_m=O_sk_exp,
            skate_world_rotation=R_sk_exp,
            blade_endpoints_world_m=blade_exp,
            heel_lift_gate=heel_exp,
            toe_lift_gate=toe_exp,
            contact_state_probabilities=cp_exp,
            contact_state_names=np.array(["airborne", "left_support", "right_support", "both_support"]),
            **skate_fields,
        )

        cp = cp_exp
        state_id = cp.argmax(axis=1)
        counts = {name: int((state_id == idx_s).sum()) for idx_s, name in enumerate(("airborne", "left_support", "right_support", "both_support"))}

        on_foot = cp[:, [1, 2]] + cp[:, 3:4]
        flat_mask = (on_foot > 0.75) & (heel_exp < 0.25) & (toe_exp < 0.25) & (~self.spin_zone[exp_sl, None])
        chord_vec = blade_exp[:, :, 2] - blade_exp[:, :, 0]
        chord_len = np.linalg.norm(chord_vec[:, :, :2], axis=-1).clip(1e-6)
        chord_dz_rel = chord_vec[:, :, 2] - (self.rocker_clear_np[None, :, 2] - self.rocker_clear_np[None, :, 0])
        pitch_deg = np.degrees(np.arctan2(chord_dz_rel, chord_len))
        flat_pitch_abs = np.abs(pitch_deg[flat_mask])
        flat_ztail_mm = np.abs(blade_exp[:, :, 0, 2][flat_mask]) * 1000.0
        flat_zfront_mm = np.abs(blade_exp[:, :, 2, 2][flat_mask]) * 1000.0

        jump_audits = []
        for j_name, bracket in zip(b["filmed_jump_names"], b["filmed_jump_brackets_s"]):
            t0_j, t1_j = float(bracket[0, 1]), float(bracket[1, 0])
            in_air = (self.times > t0_j) & (self.times < t1_j)
            if in_air.sum() >= 5:
                t_rel = self.times[in_air] - self.times[in_air].mean()
                com_air = com_final[in_air]
                free_fall = com_air - np.column_stack([np.zeros_like(t_rel), np.zeros_like(t_rel), -0.5 * GRAVITY_M_S2 * t_rel ** 2])
                design = np.column_stack([np.ones_like(t_rel), t_rel])
                coef, _, _, _ = np.linalg.lstsq(design, free_fall, rcond=None)
                pred = design @ coef + np.column_stack([np.zeros_like(t_rel), np.zeros_like(t_rel), -0.5 * GRAVITY_M_S2 * t_rel ** 2])
                rms_mm = float(np.sqrt(np.mean(np.sum((com_air - pred) ** 2, axis=-1))) * 1000.0)
                apex_m = float(com_air[:, 2].max() - 0.5 * (com_air[0, 2] + com_air[-1, 2]))
                jump_audits.append(dict(jump=str(j_name), frames=int(in_air.sum()), ballistic_com_rms_mm=round(rms_mm, 2), com_rise_m=round(apex_m, 3)))

        return dict(
            motion_npz=str(out_npz_path),
            motion_sha256=sha256(out_npz_path.read_bytes()).hexdigest(),
            frames=int(len(pts_exp)),
            pts_range=[int(pts_exp[0]), int(pts_exp[-1])],
            pre_closure_ankle_skate_gap_max_mm=round(pre_gap_mm, 2),
            post_closure_ankle_skate_gap_max_mm=round(post_gap_mm, 2),
            post_closure_ankle_rot_max_deg=round(post_rot_deg, 4),
            phase_frame_counts=counts,
            flat_glide_blade_pitch_deg_p50_p95=[
                round(float(np.median(flat_pitch_abs)), 2),
                round(float(np.percentile(flat_pitch_abs, 95)), 2),
            ],
            flat_glide_ztail_mm_p50_p95=[
                round(float(np.median(flat_ztail_mm)), 2),
                round(float(np.percentile(flat_ztail_mm, 95)), 2),
            ],
            flat_glide_zfront_mm_p50_p95=[
                round(float(np.median(flat_zfront_mm)), 2),
                round(float(np.percentile(flat_zfront_mm, 95)), 2),
            ],
            jump_ballistic_audits=jump_audits,
            elapsed_s=run_info["elapsed_s"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-broadcast-clock", action="store_true", help="Slice exported motion packet to broadcast_clock_pts_range")
    parser.add_argument("--projection-test", type=Path, help="Isolated image-plane sensitivity test packet")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "projection_test" if args.projection_test is not None else "coupled"
    log_path = args.output_dir / f"{stem}_fit_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    solver = CoupledBodySkateSolver(args.registration, args.bundle, projection_test=args.projection_test)
    run_info = solver.run(log_path=log_path)
    out_npz = args.output_dir / f"{stem}_motion.npz"
    summary = solver.export_motion(out_npz, run_info, crop_broadcast_clock=args.crop_broadcast_clock)
    (args.output_dir / f"{stem}_fit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
