"""Unit tests for single-programme 3D figure skating kinematics analytics."""
from __future__ import annotations

import json
import numpy as np
from scipy.spatial.transform import Rotation

from rinkspace.programme_analytics import (
    GRAVITY_M_S2,
    SCHEMA_VERSION,
    build_programme_report,
)
from rinkspace.programme_report_html import render_report_html


def _synthetic_programme() -> tuple[dict[str, np.ndarray], dict, np.ndarray]:
    """Build a physically exact 50 Hz synthetic programme for metric verification.

    Timeline (total 16.0 s, 801 frames @ 50 Hz):
      - [0.0, 2.0): Stationary opening hold at (-10, 0)
      - [2.0, 6.0): Straight active glide at v = 5.0 m/s (18.0 km/h) along +X
      - [6.0, 6.6]: Exact ballistic jump (T=0.60 s, vx=5.0 m/s -> D=3.0 m, H=44.13 cm, omega=5.0 rps -> 3.0 rev)
      - [6.6, 12.0): Curved CCW arc (R=6.0 m, v=5.0 m/s -> lean ~23.0 deg) on clear left foot -> LFO
      - [12.0, 16.0]: Spin at 2.0 rps (8.0 rev) with anisotropic LOS jitter along camera ray (+Y)
    """
    fps = 50.0
    dt = 1.0 / fps
    n = 801
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000  # 1/12800 timebase, t0 = 20.0 s
    t_src = pts / 12800.0

    # Minimal 22-joint rest skeleton (Z-up: hips at +-0.10 Y in local rest, feet at -0.90 Z)
    parents = np.array(
        [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
        dtype=np.int32,
    )
    rest = np.zeros((22, 3), dtype=np.float64)
    rest[1] = [0.0, 0.10, -0.05]   # L_hip
    rest[2] = [0.0, -0.10, -0.05]  # R_hip
    rest[4] = [0.0, 0.10, -0.48]   # L_knee
    rest[5] = [0.0, -0.10, -0.48]  # R_knee
    rest[7] = [0.0, 0.10, -0.88]   # L_ankle
    rest[8] = [0.0, -0.10, -0.88]  # R_ankle
    rest[9] = [0.0, 0.0, 0.42]     # thorax
    rest[15] = [0.0, 0.0, 0.68]    # head
    rest[16] = [0.0, 0.18, 0.45]   # L_shoulder
    rest[17] = [0.0, -0.18, 0.45]  # R_shoulder
    rest[20] = [0.0, 0.35, 0.15]   # L_wrist
    rest[21] = [0.0, -0.35, 0.15]  # R_wrist

    mass_ids = np.arange(22, dtype=np.int32)
    mass_offsets = np.zeros((22, 3), dtype=np.float64)
    mass_frac = np.zeros(22, dtype=np.float64)
    mass_frac[0] = 1.0  # put CoM exactly at pelvis for closed-form verification

    P = np.zeros((n, 3), dtype=np.float64)
    P[:, 2] = 0.90
    yaw = np.zeros(n, dtype=np.float64)
    roll = np.zeros(n, dtype=np.float64)
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)

    # 1. Stationary [0, 2.0)
    m_stat = t < 2.0
    P[m_stat, 0] = -10.0
    P[m_stat, 1] = 0.0
    cp[m_stat, 3] = 1.0

    # 2. Straight glide [2.0, 6.0): x from -10 to +10 at 5.0 m/s
    m_str = (t >= 2.0) & (t < 6.0)
    P[m_str, 0] = -10.0 + 5.0 * (t[m_str] - 2.0)
    P[m_str, 1] = 0.0
    cp[m_str, 1] = 1.0  # left support

    # 3. Ballistic jump [6.0, 6.6]: T=0.60 s, vx=5.0, H=0.5*g*(0.3)^2 = 0.4413 m
    m_air = (t >= 6.0) & (t <= 6.6)
    tau = t[m_air] - 6.0
    P[m_air, 0] = 10.0 + 5.0 * tau
    P[m_air, 1] = 0.0
    P[m_air, 2] = 0.90 + 0.5 * GRAVITY_M_S2 * (0.30 ** 2 - (tau - 0.30) ** 2)
    yaw[m_air] = 2.0 * np.pi * 5.0 * tau  # exact 5.0 rps -> 3.0 rev
    cp[m_air, 0] = 1.0

    # 4. CCW circular arc [6.6, 12.0): R=6.0 m, v=5.0 m/s -> omega_arc = 5/6 rad/s, center at (13.0, 6.0)
    m_arc = (t > 6.6) & (t < 12.0)
    dt_arc = t[m_arc] - 6.6
    R_arc = 6.0
    ang_arc = -0.5 * np.pi + (5.0 / R_arc) * dt_arc
    P[m_arc, 0] = 13.0 + R_arc * np.cos(ang_arc)
    P[m_arc, 1] = 6.0 + R_arc * np.sin(ang_arc)
    # Heading tangent to arc: ang_arc + pi/2
    yaw[m_arc] = (ang_arc + 0.5 * np.pi) + 6.0 * np.pi  # continuous with 3 rev jump
    lean_rad = np.arctan((5.0 ** 2) / (GRAVITY_M_S2 * R_arc))
    roll[m_arc] = lean_rad
    cp[m_arc, 1] = 1.0

    # 5. Spin [12.0, 16.0] at 2.0 rps (8.0 rev)
    m_sp = t >= 12.0
    end_x, end_y = float(P[m_arc, 0][-1]), float(P[m_arc, 1][-1])
    end_yaw = float(yaw[m_arc][-1])
    dt_sp = t[m_sp] - 12.0
    P[m_sp, 0] = end_x
    P[m_sp, 1] = end_y
    yaw[m_sp] = end_yaw + 2.0 * np.pi * 2.0 * dt_sp
    cp[m_sp, 1] = 1.0

    # Construct root quaternions & blade endpoints consistent with heading & lean
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    R_root = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_matrix()
    lq[:, 0] = Rotation.from_matrix(R_root).as_quat()

    # Place blades beneath pelvis; during arc shift left blade outward relative to CoM so body leans inward
    rng = np.random.default_rng(42)
    for i in range(n):
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        if m_arc[i]:
            # CoM leans inward (toward +left) by lean_rad => supporting left blade sits outward (-left) by 0.90*tan(lean)
            b_mid_L = np.array([P[i, 0], P[i, 1], 0.0]) - left * (0.90 * np.tan(roll[i]))
            b_mid_R = b_mid_L + np.array([0.0, 0.0, 0.20])
        elif m_air[i]:
            b_mid_L = np.array([P[i, 0], P[i, 1], P[i, 2] - 0.85])
            b_mid_R = np.array([P[i, 0], P[i, 1], P[i, 2] - 0.85])
        elif m_stat[i]:
            b_mid_L = np.array([P[i, 0], P[i, 1] + 0.12, 0.0])
            b_mid_R = np.array([P[i, 0], P[i, 1] - 0.12, 0.0])
        elif m_sp[i]:
            # Anisotropic camera LOS drift along Y (15 cm std) vs tight transverse X (2 cm std),
            # pivoting physically on the spin rocker (B_rocker = b_mid + 0.65 * 0.12 * fwd).
            jx = float(rng.normal(0.0, 0.02))
            jy = float(0.20 * np.sin(1.2 * (t[i] - 12.0)))
            b_rocker_L = np.array([end_x + jx, end_y + jy, 0.0])
            b_mid_L = b_rocker_L - (0.65 * 0.12) * fwd
            b_mid_R = np.array([end_x, end_y, 0.25])
        else:
            b_mid_L = np.array([P[i, 0], P[i, 1], 0.0])
            b_mid_R = np.array([P[i, 0], P[i, 1], 0.20])
        for f_i, bm in enumerate((b_mid_L, b_mid_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd

    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    packet = {
        "pts": pts,
        "time_base": np.array([1, 12800], dtype=np.int32),
        "pelvis_world_m": P,
        "local_quaternion": lq,
        "rest": rest,
        "parents": parents,
        "mass_ids": mass_ids,
        "mass_offsets": mass_offsets,
        "mass_fraction": mass_frac,
        "blade_endpoints_world_m": be,
        "skate_world_origin_m": O_sk,
        "contact_state_probabilities": cp,
        "stature_barefoot_m": np.array(1.60),
    }
    events = {
        "flights": [{
            "name": "3Lz",
            "takeoff": [float(t_src[300]), float(t_src[300])],
            "landing": [float(t_src[330]), float(t_src[330])],
            "takeoff_foot": "right",
            "landing_foot": "right",
        }],
        "rotations": [
            {"name": "3Lz", "kind": "jump", "range": [float(t_src[298]), float(t_src[332])]},
            {"name": "LSp", "kind": "spin", "range": [float(t_src[600]), float(t_src[800])]},
        ],
        "spin_holds": [
            {"name": "LSp_hold", "form": "layback", "support": "left", "range": [float(t_src[600]), float(t_src[800])]},
        ],
    }
    # Camera placed directly along -Y relative to spin center so LOS is purely Y and transverse is X
    cam_centers = np.tile(np.array([end_x, end_y - 25.0, 10.0]), (n, 1))
    return packet, events, cam_centers


def test_synthetic_programme_analytics_exact_physics() -> None:
    packet, events, cam_centers = _synthetic_programme()
    report = build_programme_report(
        packet,
        events,
        programme_id="synthetic_unit_test",
        camera_centers_m=cam_centers,
    )

    assert report["schema"] == SCHEMA_VERSION
    assert report["policy"]["single_programme_only"] is True
    assert report["policy"]["cross_programme_comparison_allowed"] is False

    # Stationary opening (2.0 s) & spin (4.0 s) must be excluded from active skating (~10.0 s at 18.0 km/h)
    seg = report["segmentation"]
    assert 1.7 <= seg["stationary_duration_s"] <= 2.3
    assert 3.8 <= seg["spin_duration_s"] <= 4.2
    active_kmh = report["overview"]["active_average_speed"]["value"]
    assert abs(active_kmh - 18.0) < 0.8

    # Jump physics: T=0.60 s, H=44.13 cm, D=3.00 m, omega=5.0 rps, air_rev=3.00
    assert len(report["jumps"]) == 1
    j = report["jumps"][0]
    assert j["category"] == "scored_jump"
    assert j["ballistic_rms_mm"] < 1.0
    assert abs(j["metrics"]["flight_time"]["value"] - 0.60) < 0.01
    assert abs(j["metrics"]["com_height_rise"]["value"] - 44.1) < 1.5
    assert abs(j["metrics"]["horizontal_distance"]["value"] - 3.00) < 0.05
    assert abs(j["metrics"]["peak_rotational_speed"]["value"] - 5.0) < 0.15
    assert abs(j["metrics"]["air_revolutions"]["value"] - 3.0) < 0.05
    assert j["metrics"]["air_revolutions"]["tier"] == "T3"

    # Spin physics: 8.0 rev at 2.0 rps, anisotropic LOS drift flagged as T3 with tight transverse axis
    assert len(report["spins"]) == 1
    sp = report["spins"][0]
    assert abs(sp["metrics"]["total_revolutions"]["value"] - 8.0) < 0.15
    assert abs(sp["metrics"]["mean_rps"]["value"] - 2.0) < 0.08
    hold = sp["holds"][0]
    assert hold["centering_tier"] == "T3"
    assert hold["los_decomposition_cm"]["transverse_std_cm"] < 4.0
    assert hold["los_decomposition_cm"]["los_std_cm"] > 10.0

    # Arc edgework: left foot forward CCW arc => LFO should dominate curved glide
    ew = report["skating_quality"]["edgework"]
    # Exclude near-axial windows even on a known arc. Never fill their sign from curvature.
    assert 30.0 < ew["four_edges_pct"]["FO"] < 40.0
    assert ew["four_edges_pct"]["neutral_or_flat"] > 60.0
    assert all(ew["four_edges_pct"][k] == 0 for k in ("FI", "BO", "BI"))
    assert ew["physics_consistency"]["deep_edge_gt10deg_sign_agreement_pct"] > 95.0

    # JSON serialization & offline HTML rendering
    dumped = json.dumps(report, ensure_ascii=False)
    assert len(dumped) > 2000
    html = render_report_html(report)
    assert "RinkSpace 单节目运动学报告" in html
    assert "synthetic_unit_test" in html
    assert "严格单节目独立分析" in html


def test_rbo_backward_edge_and_twizzle_detection() -> None:
    """Verify backward right outside edge (RBO) sign and traveling twizzle detection."""
    packet, _, _ = _synthetic_programme()
    n = len(packet["pts"])
    t = np.arange(n, dtype=np.float64) / 50.0
    # Overwrite with a pure CCW circular arc (R=6m, v=5m/s) skated BACKWARD on RIGHT foot (standard RBO landing arc)
    # Plus a 1.5-rev traveling twizzle around t in [8.0, 8.8]
    R_arc = 6.0
    ang = (5.0 / R_arc) * t
    P = np.column_stack([R_arc * np.cos(ang), R_arc * np.sin(ang), np.full(n, 0.90)])
    # Velocity direction is ang + pi/2; backward skating means blade forward points OPPOSITE (ang - pi/2)
    blade_yaw = ang - 0.5 * np.pi
    tw = (t >= 8.0) & (t <= 8.8)
    blade_yaw = blade_yaw.copy()
    blade_yaw[tw] += (t[tw] - 8.0) / 0.8 * (3.0 * np.pi)
    blade_yaw[t > 8.8] += 3.0 * np.pi

    lean_rad = np.arctan((5.0 ** 2) / (GRAVITY_M_S2 * R_arc))
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    for i in range(n):
        vx, vy = -np.sin(ang[i]), np.cos(ang[i])
        v_left = np.array([-vy, vx, 0.0])  # points inward toward center of CCW circle
        # Supporting right foot sits outward (-v_left) so CoM leans inward (+v_left)
        bm_R = np.array([P[i, 0], P[i, 1], 0.0]) - v_left * (0.90 * np.tan(lean_rad))
        bm_L = bm_R + np.array([0.0, 0.0, 0.25])
        fwd = np.array([np.cos(blade_yaw[i]), np.sin(blade_yaw[i]), 0.0])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd

    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 2] = 1.0  # right support
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), blade_yaw])).as_quat()

    packet.update(pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    report = build_programme_report(packet, {}, programme_id="synthetic_rbo_twizzle")
    ew = report["skating_quality"]["edgework"]
    # First 8.0s is backward CCW on right foot (RBO); after 1.5-rev twizzle, last 7.2s is forward CCW on right foot (RFI)
    assert 45.0 <= ew["forward_vs_backward_pct"]["backward"] <= 58.0
    assert ew["four_edges_pct"]["BO"] > 42.0
    assert ew["four_edges_pct"]["FI"] > 38.0
    fw = report["skating_quality"]["footwork_and_turns"]
    assert fw["classification_summary"]["twizzle"] == 0  # Only 540 degrees.
    assert fw["classification_summary"]["multi_turn_or_slow_twizzle"] >= 1
    # Increase the same travelling rotation to 2.5 turns.
    extra = np.clip((t - 8.0) / 0.8, 0, 1) * (2 * np.pi)
    spin = Rotation.from_euler("z", extra[:, None]).as_matrix()
    be[:] = be[:, :, 1:2] + np.einsum("nij,nfkj->nfki", spin, be - be[:, :, 1:2])
    lq[:, 0] = Rotation.from_euler("z", (blade_yaw + extra)[:, None]).as_quat()
    report = build_programme_report(packet, {}, programme_id="two_turn_threshold")
    assert report["skating_quality"]["footwork_and_turns"]["classification_summary"]["twizzle"] == 1


def test_pointed_toe_one_foot_and_suction_tier_demotion() -> None:
    """Verify pointed-toe lifted free leg counts as clear one-foot, while scissoring near-ice suction flags T3."""
    packet, _, _ = _synthetic_programme()
    n = len(packet["pts"])
    t = np.arange(n, dtype=np.float64) / 50.0
    P = np.column_stack([5.0 * t, np.zeros(n), np.full(n, 0.90)])
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    # Left foot flat on ice; Right foot has pointed toe (B_pick at z=5 mm, B_mid at 55 mm, B_tail at 105 mm -> pitch ~ -24 deg)
    for i in range(n):
        be[i, 0] = [
            [P[i, 0] - 0.12, 0.10, 0.002],
            [P[i, 0],        0.10, 0.001],
            [P[i, 0] + 0.12, 0.10, 0.002],
            [P[i, 0] + 0.13, 0.10, 0.003],
        ]
        be[i, 1] = [
            [P[i, 0] - 0.12, -0.15, 0.105],
            [P[i, 0],        -0.15, 0.055],
            [P[i, 0] + 0.12, -0.15, 0.008],
            [P[i, 0] + 0.13, -0.15, 0.005],
        ]
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0
    packet.update(pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    rep_clean = build_programme_report(packet, {}, programme_id="pointed_toe_test")
    fs_clean = rep_clean["skating_quality"]["foot_support"]
    assert fs_clean["tier"] == "T2"
    assert fs_clean["four_state_active_pct"]["clear_one_foot_left"] > 95.0
    assert fs_clean["four_state_active_pct"]["sustained_two_foot"] == 0.0

    # Now simulate legacy suction: BOTH blades crushed flat at z=1mm while scissoring at high v_nonrigid (>2.5 m/s)
    be_suc = be.copy()
    for i in range(n):
        swing_x = 0.28 * np.sin(2.0 * np.pi * 2.2 * t[i])  # peak v_nonrigid ~ 3.87 m/s
        be_suc[i, 1] = [
            [P[i, 0] + swing_x - 0.12, -0.15, 0.001],
            [P[i, 0] + swing_x,        -0.15, 0.001],
            [P[i, 0] + swing_x + 0.12, -0.15, 0.001],
            [P[i, 0] + swing_x + 0.13, -0.15, 0.001],
        ]
    O_suc = be_suc[:, :, 1, :].copy()
    O_suc[:, :, 2] += 0.15
    cp_suc = np.zeros((n, 4), dtype=np.float64)
    cp_suc[:, 3] = 1.0
    packet.update(blade_endpoints_world_m=be_suc, skate_world_origin_m=O_suc, contact_state_probabilities=cp_suc)
    rep_suc = build_programme_report(packet, {}, programme_id="suction_demote_test")
    fs_suc = rep_suc["skating_quality"]["foot_support"]
    assert fs_suc["tier"] == "T3"
    assert fs_suc["four_state_active_pct"]["unverified_near_ice_two_foot"] > 50.0
    assert fs_suc["four_state_active_pct"]["sustained_two_foot"] < 15.0


def test_slow_pivot_not_twizzle_and_geometric_crossover() -> None:
    """Verify slow in-place 400-deg pivot is NOT flagged as twizzle, and curved leg-crossing triggers crossover."""
    packet, _, _ = _synthetic_programme()
    n = len(packet["pts"])
    t = np.arange(n, dtype=np.float64) / 50.0
    # Part A: slow 420-deg pivot at v = 0.8 m/s (2.9 km/h) -> must NOT count as twizzle!
    P = np.column_stack([0.8 * t, np.zeros(n), np.full(n, 0.90)])
    yaw = np.zeros(n, dtype=np.float64)
    piv = (t >= 4.0) & (t <= 5.5)
    yaw[piv] = np.deg2rad(420.0) * (t[piv] - 4.0) / 1.5
    yaw[t > 5.5] = np.deg2rad(420.0)
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    for i in range(n):
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        bm_L = np.array([P[i, 0], P[i, 1], 0.0])
        bm_R = bm_L + np.array([0.0, 0.0, 0.20])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0
    packet.update(pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    rep_piv = build_programme_report(packet, {}, programme_id="slow_pivot_test")
    cs = rep_piv["skating_quality"]["footwork_and_turns"]["classification_summary"]
    assert cs["twizzle"] == 0
    assert cs["multi_turn_or_pivot"] >= 1

    # Part B: curved CCW arc at v=5m/s with periodic leg-crossing crossovers and L<->R foot swap
    R_arc = 7.0
    ang = (5.0 / R_arc) * t
    P2 = np.column_stack([R_arc * np.cos(ang), R_arc * np.sin(ang), np.full(n, 0.90)])
    yaw2 = ang + 0.5 * np.pi
    lq2 = np.zeros((n, 22, 4), dtype=np.float64)
    lq2[:, :, 3] = 1.0
    lq2[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw2])).as_quat()
    lean_rad = np.arctan((5.0 ** 2) / (GRAVITY_M_S2 * R_arc))
    be2 = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp2 = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        fwd = np.array([np.cos(yaw2[i]), np.sin(yaw2[i]), 0.0])
        left = np.array([-np.sin(yaw2[i]), np.cos(yaw2[i]), 0.0])
        phase = (t[i] % 1.0)
        # Crossed legs for phase in [0.40, 0.65] (R crosses inside L -> L sits on -left side of R => lat_sep < 0)
        lat = -0.10 if (0.40 <= phase <= 0.65) else 0.18
        sup_is_L = phase < 0.52
        base_sup = np.array([P2[i, 0], P2[i, 1], 0.0]) - left * (0.90 * np.tan(lean_rad))
        if sup_is_L:
            cp2[i, 1] = 1.0
            bm_L = base_sup
            bm_R = base_sup - lat * left + np.array([0.0, 0.0, 0.12])
        else:
            cp2[i, 2] = 1.0
            bm_R = base_sup
            bm_L = base_sup + lat * left + np.array([0.0, 0.0, 0.12])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be2[i, f_i, 0] = bm - 0.12 * fwd
            be2[i, f_i, 1] = bm
            be2[i, f_i, 2] = bm + 0.12 * fwd
            be2[i, f_i, 3] = bm + 0.13 * fwd
    O_sk2 = be2[:, :, 1, :].copy()
    O_sk2[:, :, 2] += 0.15
    packet.update(pelvis_world_m=P2, local_quaternion=lq2, blade_endpoints_world_m=be2, skate_world_origin_m=O_sk2, contact_state_probabilities=cp2)
    rep_cr = build_programme_report(packet, {}, programme_id="crossover_geom_test")
    cr_m = rep_cr["skating_quality"]["efficiency"]["crossover_ratio_t3"]
    assert cr_m["crossover_strokes_count"] >= 10
    assert cr_m["multi_stroke_runs_count"] >= 1
    assert cr_m["value"] > 40.0


def test_spin_centering_rocker_sweet_spot_and_velocity_trim() -> None:
    """Verify spin centering uses B_rocker (not B_mid) and trims fast entry/exit glide."""
    packet, _, _ = _synthetic_programme()
    n = 301  # 6.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) / 50.0
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_src = pts / 12800.0

    # Spin at 3.0 rps: [0.0, 0.9) fast entry glide at 1.2 m/s into (0, 0),
    # [0.9, 5.1] perfectly centered on B_rocker = (0, 0),
    # (5.1, 6.0] fast exit glide at 1.2 m/s out from (0, 0).
    yaw = 2.0 * np.pi * 3.0 * t
    rk_xy = np.zeros((n, 2), dtype=np.float64)
    m_in = t < 0.9
    m_out = t > 5.1
    rk_xy[m_in, 0] = -1.2 * (0.9 - t[m_in])
    rk_xy[m_out, 0] = 1.2 * (t[m_out] - 5.1)

    P = np.column_stack([rk_xy[:, 0], rk_xy[:, 1], np.full(n, 0.90)])
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    for i in range(n):
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        # Anchor B_rocker = 0.65 * B_front + 0.35 * B_mid exactly at rk_xy[i]
        # (so B_mid circles at radius 0.65 * 0.12 = 7.8 cm every revolution!)
        rk = np.array([rk_xy[i, 0], rk_xy[i, 1], 0.0])
        bm_L = rk - (0.65 * 0.12) * fwd
        bm_R = rk + np.array([0.0, 0.0, 0.30])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0

    pkt = dict(packet)
    pkt.update(
        pts=pts,
        pelvis_world_m=P,
        local_quaternion=lq,
        blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk,
        contact_state_probabilities=cp,
    )
    events = {
        "rotations": [{"name": "LSp", "kind": "spin", "range": [float(t_src[0]), float(t_src[-1])]}],
        "spin_holds": [{"name": "LSp_hold", "form": "layback", "support": "left", "range": [float(t_src[0]), float(t_src[-1])]}],
    }
    cam_centers = np.tile(np.array([0.0, -22.0, 1.6]), (n, 1))
    rep = build_programme_report(pkt, events, programme_id="rocker_centering_test", camera_centers_m=cam_centers)
    hold = rep["spins"][0]["holds"][0]
    # Pure B_rocker centering must be < 0.5 cm (B_mid would have been ~7.8 cm!)
    assert hold["centering_p50_cm"] < 0.5
    assert hold["centering_p90_cm"] < 1.0
    assert hold["centering_tier"] == "T2"
    # Velocity-gated trim should trim past the blind 0.20s edge into the steady core (~[0.9, 5.1])
    assert hold["steady_core_t_prog_range"][0] >= 0.75
    assert hold["steady_core_t_prog_range"][1] <= 5.25
    assert hold["steady_core_duration_s"] >= 3.0


def test_jump_analytics_subframe_los_edge_combo_tight_and_hop() -> None:
    """Verify A1-A6 jump upgrades: sub-frame crossing, gliding-foot edge lock, LOS tier, combo prep, tight-air, hop gate."""
    packet, _, _ = _synthetic_programme()
    n = 501  # 10.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) / 50.0
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_src = pts / 12800.0

    # Jump 1 (3F): [2.04, 2.58] s (T=0.54 s) flying along +X (transverse to camera at -Y => T1)
    #   Bracket deliberately padded wide [2.00, 2.06] -> [2.56, 2.62] (midpoints 2.03/2.59) to test A1 sub-frame refine!
    #   Before takeoff [1.75, 2.04]: gliding backward on LEFT inside edge (LBI, -18 deg); picking right foot plants at 2.00s leaning +20 deg!
    # Jump 2 (3T, combo 2nd jump): [3.34, 3.88] s (T=0.54 s) flying along +Y (straight along LOS from camera at -Y => T2!)
    #   Verify A4 combo_position=2 -> prep_telegraphing_time=None & combo_transition_s ~ 0.76 s!
    #   Verify A5 I_zz drops to tight plateau at +0.16s, with a tiny deeper ripple at +0.46s -> time_to_tight_air_ms < 220 ms!
    # Hop 3 (旋转换足小跳 inside spin [6.0, 9.5]): [7.0, 7.16] s with z_min <= 0.4 cm -> ballistic_valid=False, height=None!
    P = np.zeros((n, 3), dtype=np.float64)
    P[:, 2] = 0.90
    yaw = np.zeros(n, dtype=np.float64)
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    O_sk = np.zeros((n, 2, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)

    # Give non-zero arm/wrist mass so we can shape I_zz cleanly on Jump 2
    mass_frac = np.zeros(22, dtype=np.float64)
    mass_frac[0] = 0.70
    mass_frac[20] = 0.15
    mass_frac[21] = 0.15
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0

    # Build piecewise XY + Z trajectory
    x, y = np.zeros(n), np.zeros(n)
    for i in range(n):
        ti = t[i]
        if ti <= 2.90:
            x[i] = 4.0 * ti
            y[i] = 0.0
        elif ti <= 5.50:
            x[i] = 4.0 * 2.90
            y[i] = 4.0 * (ti - 2.90)
        else:
            x[i] = 4.0 * 2.90
            y[i] = 4.0 * (5.50 - 2.90)
    P[:, 0], P[:, 1] = x, y

    # Jump 1 (3F): exact flight [2.04, 2.58], T=0.54 s, H=0.125*g*0.54^2=35.75 cm
    m1 = (t >= 2.04) & (t <= 2.58)
    tau1 = t[m1] - 2.04
    P[m1, 2] = 0.90 + 0.5 * GRAVITY_M_S2 * (0.27 ** 2 - (tau1 - 0.27) ** 2)
    yaw[m1] = 2.0 * np.pi * 4.5 * tau1
    # Jump 2 (3T): exact flight [3.34, 3.88], T=0.54 s, H=35.75 cm
    m2 = (t >= 3.34) & (t <= 3.88)
    tau2 = t[m2] - 3.34
    P[m2, 2] = 0.90 + 0.5 * GRAVITY_M_S2 * (0.27 ** 2 - (tau2 - 0.27) ** 2)
    yaw[m2] = 2.0 * np.pi * 4.5 * tau2
    # Spin [6.0, 9.5]
    m_sp = (t >= 6.0) & (t <= 9.5)
    yaw[m_sp] = 2.0 * np.pi * 2.0 * (t[m_sp] - 6.0)
    # Before jump 1: skate BACKWARD along +X => blade forward points -X (yaw = pi)
    yaw[t < 2.04] = np.pi
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    # Shape Jump 2 arm abduction (joints 16/17 roll) so I_zz compresses fast by +0.16s and dips slightly lower at +0.46s
    for i in np.flatnonzero(m2):
        dt2 = t[i] - 3.34
        # Smoothly fold arms inward toward torso midline (y -> 0) by 0.16s, tiny extra dip at 0.46s
        fold = 0.50 * min(dt2 / 0.16, 1.0) + (0.08 * np.exp(-((dt2 - 0.46) / 0.03) ** 2))
        lq[i, 16] = Rotation.from_rotvec([-fold, 0.0, 0.0]).as_quat()
        lq[i, 17] = Rotation.from_rotvec([fold, 0.0, 0.0]).as_quat()

    # Place blades & boots
    for i in range(n):
        ti = t[i]
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        if m1[i] or m2[i]:
            z_b = max(0.0, P[i, 2] - 0.90)
            cp[i, 0] = 1.0
            bm_L = np.array([P[i, 0], P[i, 1], z_b])
            bm_R = np.array([P[i, 0], P[i, 1], z_b])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif 1.70 <= ti < 2.04:
            # Backward along +X: v_left is +Y. Left foot backward (s_foot=+1, s_dir=-1): leaning +Y (+18 deg) => LBI (-18 deg)!
            bm_L = np.array([P[i, 0], P[i, 1], 0.002])
            # Right picking foot hovers at 0.12 m until 2.00 s, then plants with opposite lean (-Y)
            if ti < 2.00:
                cp[i, 1] = 1.0
                bm_R = np.array([P[i, 0], P[i, 1] - 0.15, 0.12])
            else:
                cp[i, 2] = 1.0  # dominant foot switches to picking right foot!
                bm_L = np.array([P[i, 0], P[i, 1], 0.003 if ti < 2.02 else 0.06])
                bm_R = np.array([P[i, 0], P[i, 1], 0.001])
            lean_rad = np.radians(18.0)
            oL = bm_L + np.array([0.0, 0.15 * np.sin(lean_rad), 0.15 * np.cos(lean_rad)])
            oR = bm_R + np.array([0.0, -0.15 * np.sin(np.radians(22.0)), 0.15 * np.cos(np.radians(22.0))])
        elif 7.00 <= ti <= 7.16:
            # Low in-spin hop: z_min stays 0.003 m (3 mm), CoM dips slightly
            cp[i, 0] = 1.0
            P[i, 2] = 0.88 - 0.02 * np.sin(np.pi * (ti - 7.00) / 0.16)
            bm_L = np.array([P[i, 0], P[i, 1], 0.003])
            bm_R = np.array([P[i, 0], P[i, 1], 0.004])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        else:
            cp[i, 2] = 1.0
            bm_L = np.array([P[i, 0], P[i, 1], 0.15])
            bm_R = np.array([P[i, 0], P[i, 1], 0.001])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
        O_sk[i, 0], O_sk[i, 1] = oL, oR

    # Slight crouch before Jump 1 takeoff & after landing to ensure argmin bias would have distorted H without A1
    P[t < 2.02, 2] = 0.84
    P[(t > 2.58) & (t < 2.75), 2] = 0.84

    pkt = dict(packet)
    pkt.update(
        pts=pts,
        pelvis_world_m=P,
        local_quaternion=lq,
        mass_fraction=mass_frac,
        blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk,
        contact_state_probabilities=cp,
    )
    events = {
        "flights": [
            {
                "name": "3F",
                "takeoff": [float(t_src[0] + 2.00), float(t_src[0] + 2.06)],
                "landing": [float(t_src[0] + 2.56), float(t_src[0] + 2.62)],
                "takeoff_foot": "right",
                "landing_foot": "right",
            },
            {
                "name": "3T",
                "takeoff": [float(t_src[0] + 3.30), float(t_src[0] + 3.36)],
                "landing": [float(t_src[0] + 3.86), float(t_src[0] + 3.92)],
                "takeoff_foot": "left",
                "landing_foot": "right",
            },
            {
                "name": "旋转换足小跳",
                "takeoff": [float(t_src[0] + 7.00), float(t_src[0] + 7.02)],
                "landing": [float(t_src[0] + 7.14), float(t_src[0] + 7.16)],
                "takeoff_foot": "left",
                "landing_foot": "right",
            },
        ],
        "rotations": [
            {"name": "CCoSp", "kind": "spin", "range": [float(t_src[0] + 6.0), float(t_src[0] + 9.5)]},
        ],
        "spin_holds": [],
    }
    # Camera placed at (11.6, -15.0, 2.0): Jump 1 (+X) is nearly transverse (~78 deg -> T1), Jump 2 (+Y) is straight along LOS (0 deg -> T2)!
    cam_centers = np.tile(np.array([11.6, -15.0, 2.0]), (n, 1))
    rep = build_programme_report(pkt, events, programme_id="jump_a1_a6_unit_test", camera_centers_m=cam_centers)
    j1, j2, j3 = rep["jumps"]

    # A1: Sub-frame boundary crossing locks onto [2.04, 2.58] (T~0.54s, H~35.8cm), NOT inflated by crouched 2.02s/2.60s
    assert abs(j1["metrics"]["flight_time"]["value"] - 0.54) < 0.02
    assert abs(j1["metrics"]["com_height_rise"]["value"] - 35.8) < 2.5
    assert "touchdown_blade_vs_exit_deg" in j1["profile"]["landing_yaw_probe"]

    # A2: 3F takeoff probe locks onto gliding LEFT foot (-18 deg inside edge) without picking-foot +22 deg cliff!
    tp1 = j1["profile"]["takeoff_blade_roll_probe"]
    assert tp1["gliding_foot"] == "left"
    assert tp1["edge_sign_convention"] == "outside_positive_inside_negative"
    assert all(val < -10.0 for val in tp1["signed_edge_deg"])

    # A3: Transverse Jump 1 => T1; Along-LOS Jump 2 (0 deg) => T2 with larger uncertainty!
    assert j1["metrics"]["horizontal_distance"]["tier"] == "T1"
    assert j2["metrics"]["horizontal_distance"]["tier"] == "T2"
    assert j2["metrics"]["horizontal_distance"]["flight_vs_los_deg"] < 5.0

    # A4: Combo 2nd jump (3T) suppresses bogus 5.0s telegraphing and reports combo transition (~0.76 s)
    assert j2["combo_group"] == "3F+3T"
    assert j2["combo_position"] == 2
    assert j2["metrics"]["prep_telegraphing_time"]["value"] is None
    assert 0.65 <= j2["metrics"]["prep_telegraphing_time"]["combo_transition_s"] <= 0.85

    # A5: First-threshold tight-air time catches the 160 ms snap, NOT the 460 ms flat-bottom micro-dip!
    assert j2["metrics"]["inertia_compression_ratio"]["time_to_tight_air_ms"] < 210.0
    assert j2["metrics"]["inertia_compression_ratio"]["time_to_min_inertia_ms"] > 380.0

    # A6: Low in-spin hop gates ballistic height, angle, and G-force cleanly to None
    assert j3["ballistic_valid"] is False
    assert j3["metrics"]["com_height_rise"]["value"] is None
    assert j3["metrics"]["takeoff_angle_deg"]["value"] is None
    assert j3["metrics"]["landing_equiv_g_force"]["value"] is None
    assert j3["metrics"]["prep_telegraphing_time"]["value"] is None

    # HTML offline report renders cleanly with null ballistic/prep values
    html = render_report_html(rep)
    assert "连跳衔接" in html
    assert "外刃+ / 内刃−" in html


def test_footwork_isu_turns_mohawk_choctaw_clusters_and_crossover_filter() -> None:
    """Verify F1-F6: Rocker, Counter, Bracket, Three-turn, Choctaw, Mohawk, 1-foot clusters, and 1-frame crossover rejection."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 701  # 14.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    # Piecewise constant-speed (v = 4.0 m/s) smooth heading trajectory:
    #   [0.0, 2.0): CCW arc (k=+0.22), LFO -> at t=2.0 CCW 180° => LFO ROCKER -> [2.0, 4.0) CW arc (k=-0.22), LBO
    #   [2.0, 4.0): CW arc (k=-0.22), LBO -> at t=4.0 CCW 180° => LBO COUNTER -> [4.0, 6.0) CCW arc (k=+0.22), LFO
    #   [4.0, 6.0): CCW arc (k=+0.22), LFO -> at t=6.0 CW 180° => LFO BRACKET -> [6.0, 8.0) CCW arc (k=+0.22), LBI
    #   (Notice: 3 consecutive difficult turns on LEFT foot [2.0, 4.0, 6.0] => 1-foot difficult cluster of 3!)
    #   At t=8.0: step R->... wait, step LBI (CCW, k=+0.22) -> RFO (CW, k=-0.22) => CHOCTAW (I->O, B->F, L->R)!
    #   [8.0, 10.0): CW arc (k=-0.22), RFO -> at t=10.0 CW 180° => RFO THREE-TURN -> [10.0, 12.0) CW arc (k=-0.22), RBI
    #   At t=12.0: step RBI (CW, k=-0.22) -> LFI (CW, k=-0.22) => MOHAWK (I->I, B->F, R->L)!
    v = 4.0
    k_arr = np.zeros(n, dtype=np.float64)
    k_arr[t < 2.0] = +0.22
    k_arr[(t >= 2.0) & (t < 4.0)] = -0.22
    k_arr[(t >= 4.0) & (t < 8.0)] = +0.22
    k_arr[t >= 8.0] = -0.22

    # Integrate path heading & XY from curvature k_arr
    psi = np.cumsum(v * k_arr * dt)
    vx = v * np.cos(psi)
    vy = v * np.sin(psi)
    x = np.cumsum(vx * dt)
    y = np.cumsum(vy * dt)
    P = np.column_stack([x, y, np.full(n, 0.90)])

    # Smooth relative blade/body offset relative to velocity heading psi (0=forward, pi=backward):
    #   [0,2): 0; [2,4): +pi (CCW rocker); [4,6): +2pi (CCW counter); [6,8): +pi (CW bracket);
    #   [8,10): 0 (CCW/CW choctaw -> forward); [10,12): -pi (CW 3-turn); [12,14]: -2pi (CW mohawk -> forward)
    def smooth_step(tv: np.ndarray, tc: float, half_w: float = 0.14) -> np.ndarray:
        u = np.clip((tv - (tc - half_w)) / (2.0 * half_w), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    rel_yaw = (
        +np.pi * smooth_step(t, 2.0)   # CCW Rocker on L
        + np.pi * smooth_step(t, 4.0)  # CCW Counter on L
        - np.pi * smooth_step(t, 6.0)  # CW Bracket on L
        - np.pi * smooth_step(t, 8.0)  # CW Choctaw L->R (B->F)
        - np.pi * smooth_step(t, 10.0) # CW 3-Turn on R
        - np.pi * smooth_step(t, 12.0) # CW Mohawk R->L (B->F)
    )
    yaw = psi + rel_yaw

    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        ti = t[i]
        sup_is_L = (ti < 8.0) or (ti >= 12.0)
        cp[i, 1 if sup_is_L else 2] = 1.0
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        lean_rad = np.arctan((v ** 2 * k_arr[i]) / GRAVITY_M_S2)
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        sup_bm = np.array([P[i, 0], P[i, 1], 0.0]) - v_left * (0.90 * np.tan(lean_rad))
        # Put free foot cleanly lifted (+0.18 m) & laterally uncrossed (except a 1-frame glitch at i=550)
        lat_free = -0.10 if i == 550 else 0.16
        hip_left = np.array([-np.sin(yaw[i]), np.cos(yaw[i]), 0.0])
        if sup_is_L:
            bm_L = sup_bm
            bm_R = sup_bm - lat_free * hip_left + np.array([0.0, 0.0, 0.18])
        else:
            bm_R = sup_bm
            bm_L = sup_bm + lat_free * hip_left + np.array([0.0, 0.0, 0.18])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd

    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(
        pts=pts,
        pelvis_world_m=P,
        local_quaternion=lq,
        blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk,
        contact_state_probabilities=cp,
    )
    events = {"step_sequences": [{"range": [0., 1.e6]}]}
    rep = build_programme_report(pkt, events, programme_id="isu_footwork_unit_test")
    fw = rep["skating_quality"]["footwork_and_turns"]
    cs = fw["classification_summary"]
    evs = fw["events"]

    # F1: Strict 2x2 ISU one-foot turn separation (Rocker, Counter, Bracket, Three-turn) + corrected edge_change_detected!
    assert cs["rocker"] == 1
    assert cs["counter"] == 1
    assert cs["bracket"] == 1
    assert cs["three_turn"] == 1
    ev_by_kind = {e["kind"]: e for e in evs}
    assert ev_by_kind["rocker"]["edge_change_detected"] is False
    assert ev_by_kind["rocker"]["curve_change_detected"] is True
    assert ev_by_kind["counter"]["edge_change_detected"] is False
    assert ev_by_kind["counter"]["curve_change_detected"] is True
    assert ev_by_kind["bracket"]["edge_change_detected"] is True
    assert ev_by_kind["bracket"]["curve_change_detected"] is False
    assert ev_by_kind["three_turn"]["edge_change_detected"] is True

    # F2: Foot-change Choctaw (LBI->RFO) & Mohawk (RBI->LFI) detected cleanly!
    assert cs["choctaw"] == 1
    assert cs["mohawk"] == 1
    assert ev_by_kind["choctaw"]["foot"] == "L→R"
    assert ev_by_kind["choctaw"]["edge_change_detected"] is True
    assert ev_by_kind["choctaw"]["is_difficult_candidate"] is True
    assert ev_by_kind["mohawk"]["foot"] == "R→L"
    assert ev_by_kind["mohawk"]["edge_change_detected"] is False

    # One-foot difficult turn cluster of 3 on LEFT foot (Rocker -> Counter -> Bracket)
    clusters = fw["one_foot_difficult_clusters"]
    assert len(clusters) == 1
    assert clusters[0]["foot"] == "L"
    assert clusters[0]["count"] == 3
    assert set(clusters[0]["distinct_types"]) == {"rocker", "counter", "bracket"}

    # F6: Single-frame leg-cross glitch at i=550 rejected (< 0.08 s) -> 0 false crossovers!
    assert rep["skating_quality"]["efficiency"]["crossover_ratio_t3"]["crossover_strokes_count"] == 0

    # HTML renders the new ISU footwork & clusters panel cleanly
    html = render_report_html(rep)
    assert "单足难度转体组合" in html
    for label in ("内勾步", "外勾步", "转三", "乔克塔步", "Rocker", "Counter", "Three-turn", "Choctaw"):
        assert label in html
    assert "Rocker 内勾步" not in html
    assert all(a["start_pts"] <= a["source_pts"] < a["end_pts"] for a in fw["actions"])
    assert all(a["end_pts"] <= b["start_pts"] for a, b in zip(fw["actions"], fw["actions"][1:]))


def test_edgework_los_fusion_turn_split_and_t3_slip() -> None:
    """Verify E1 (LOS-aware lean fusion), E2 (in_turn_transition split), and E3 (T3 carving alignment)."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 401  # 8.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    # Constant CCW arc (v = 5.0 m/s, R = 5.3 m => lean_theory ~ +25.7 deg) curving across X
    v = 5.0
    k = 0.19
    psi = np.cumsum(np.full(n, v * k * dt)) - 0.5 * v * k * 8.0
    x = np.cumsum(v * np.cos(psi) * dt)
    y = np.cumsum(v * np.sin(psi) * dt)
    P = np.column_stack([x, y, np.full(n, 0.90)])

    # Add a single 180 deg 3-turn at t=5.5s so E2 in_turn_transition is exercised
    u = np.clip((t - 5.35) / 0.30, 0.0, 1.0)
    yaw = psi + np.pi * (u * u * (3.0 - 2.0 * u))
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0  # Left foot support throughout
    for i in range(n):
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        # Deliberately corrupt 3D body_lean to -10 deg (opposite sign!) simulating monocular depth flip
        sup_bm = np.array([P[i, 0], P[i, 1], 0.0]) - v_left * (0.90 * np.tan(np.radians(-10.0)))
        bm_R = sup_bm - 0.18 * v_left + np.array([0.0, 0.0, 0.18])
        for f_i, bm in enumerate((sup_bm, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)

    # P1-7: Without camera LOS, kinematic centripetal lean (+25.7 deg, T1) and 3D skate roll (0 deg, T3) are reported independently (0% blending)!
    rep_no_cam = build_programme_report(pkt, {}, programme_id="edge_e1_nocam")
    ed0 = rep_no_cam["skating_quality"]["edgework"]
    assert ed0["decoupled_kinematic_vs_geometric"] is True
    assert ed0["los_weighted_fusion"] is False
    assert ed0["tier"] == "T3"
    assert ed0["deep_edge_gt20_pct"] > 80.0  # pure trajectory arctan(v^2*k/g) ~ 25.7 deg
    assert ed0["skate_geometric_roll"]["boot_deep_edge_gt20_pct"] == 0.0  # pure 3D boot roll (vertical O_sk -> 0 deg!)
    assert ed0["four_edges_pct"]["FI"] > 60.0  # without LOS camera info, corrupted -10 deg 3D body lean flips O/I to FI

    # Place camera directly along -v_left so |v_left · LOS| ~ 1.0 (pure depth lean!) -> ambiguous depth must not be filled from curvature.
    cam_centers = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        cam_centers[i] = np.array([P[i, 0], P[i, 1], 2.0]) - 25.0 * v_left
    rep_cam = build_programme_report(pkt, {}, programme_id="edge_e1_cam", camera_centers_m=cam_centers)
    ed1 = rep_cam["skating_quality"]["edgework"]
    assert rep_cam["provenance"]["has_camera_los"] is True
    assert ed1["los_weighted_fusion"] is False
    assert ed1["los_unresolved_pct"] > 70.0
    assert ed1["deep_edge_gt20_pct"] > 80.0
    assert ed1["skate_geometric_roll"]["boot_deep_edge_gt20_pct"] == 0.0
    assert ed1["four_edges_pct"]["FO"] == 0.0
    assert ed1["four_edges_pct"]["neutral_or_flat"] > 70.0
    assert ed1["curve_direction_pct"]["left_ccw"] > 80.0
    assert "in_turn_transition" in ed1["four_edges_pct"]
    assert ed1["carving_alignment_t3"]["tier"] == "T3"


def test_crossovers_turn_core_backward_run_and_tucked_leg_filter() -> None:
    """Verify C1-C3: brief putdown yaw rate does not kill backward crossovers, tucked free leg rejected, F/B runs never merged."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 451  # 9.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    v = 5.2
    k = 0.18  # CCW arc, lean ~ +26.4 deg
    psi = np.cumsum(np.full(n, v * k * dt))
    x = np.cumsum(v * np.cos(psi) * dt)
    y = np.cumsum(v * np.sin(psi) * dt)
    P = np.column_stack([x, y, np.full(n, 0.90)])

    # [0, 3.8): backward CCW skating (yaw = psi + pi) with 2 backward crossovers at t=1.6..1.9 & t=2.6..2.9
    #   AND add a brief 220 deg/s blade-alignment wobble (+/-12 deg over 0.10 s) at t=1.65 & t=2.65 (would trigger old turn_near!)
    # [3.8, 9.0]: forward CCW skating (yaw = psi) with 1 real forward crossover at t=4.2..4.5 (within 1.3s of backward stroke 2 -> must NOT merge B+F!)
    #   AND 1 tucked-behind high free-foot glitch at t=6.5..6.8 (dxy=0.55m, z=0.30m, lat_sep=-0.09m -> must be REJECTED!)
    yaw_body = np.where(t < 3.8, psi + np.pi, psi)
    wobble = (
        np.radians(12.0) * np.sin(np.pi * np.clip((t - 1.60) / 0.14, 0.0, 1.0))
        + np.radians(12.0) * np.sin(np.pi * np.clip((t - 2.60) / 0.14, 0.0, 1.0))
    )
    yaw_blade = yaw_body + wobble
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw_body])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        ti = t[i]
        # Alternate support foot around each crossing
        if (1.75 <= ti < 2.25) or (2.75 <= ti < 3.25) or (4.35 <= ti < 4.95) or (6.65 <= ti < 7.15):
            sup_is_L = False
        else:
            sup_is_L = True
        cp[i, 1 if sup_is_L else 2] = 1.0
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        lean_rad = np.arctan((v ** 2 * k) / GRAVITY_M_S2)
        sup_bm = np.array([P[i, 0], P[i, 1], 0.0]) - v_left * (0.90 * np.tan(lean_rad))
        # Hip left axis: joint 1 (L hip) - joint 2 (R hip)
        # In SMPL-X rest pose, +X is skater's left when yaw=0 -> rotated by yaw_body: (cos, sin) or (-sin, cos)?
        # Let's align directly with rest joints by inspecting rest[1]-rest[2] later; wait: for rest pose hip_lr is along +X!
        fwd_b = np.array([np.cos(yaw_blade[i]), np.sin(yaw_blade[i]), 0.0])
        # Compute exact rotated hip_left direction from lq[i, 0]
        R0 = Rotation.from_quat(lq[i, 0]).as_matrix()
        hip_l_dir = R0 @ (packet["rest"][1] - packet["rest"][2])
        hip_l_dir[2] = 0.0
        hip_l_u = hip_l_dir / max(np.linalg.norm(hip_l_dir), 1e-6)

        in_cross_real = (1.55 <= ti <= 1.88) or (2.55 <= ti <= 2.88) or (4.20 <= ti <= 4.50)
        in_tucked = 6.50 <= ti <= 6.80
        if in_cross_real:
            # Real close leg-cross: L_blade - R_blade along hip_l_u is -0.14 m, close vertically & horizontally
            if sup_is_L:
                bm_L = sup_bm
                bm_R = sup_bm + 0.14 * hip_l_u + np.array([0.0, 0.0, 0.06])
            else:
                bm_R = sup_bm
                bm_L = sup_bm - 0.14 * hip_l_u + np.array([0.0, 0.0, 0.06])
        elif in_tucked:
            # False positive C10 pattern: free foot tucked 0.55 m behind & 0.30 m high with slight -0.09 m cross!
            if sup_is_L:
                bm_L = sup_bm
                bm_R = sup_bm + 0.09 * hip_l_u - 0.54 * fwd_b + np.array([0.0, 0.0, 0.30])
            else:
                bm_R = sup_bm
                bm_L = sup_bm - 0.09 * hip_l_u - 0.54 * fwd_b + np.array([0.0, 0.0, 0.30])
        else:
            if sup_is_L:
                bm_L = sup_bm
                bm_R = sup_bm - 0.18 * hip_l_u + np.array([0.0, 0.0, 0.16])
            else:
                bm_R = sup_bm
                bm_L = sup_bm + 0.18 * hip_l_u + np.array([0.0, 0.0, 0.16])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd_b
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd_b
            be[i, f_i, 3] = bm + 0.13 * fwd_b
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    rep = build_programme_report(pkt, {}, programme_id="crossover_c1_c3_unit_test")
    cr = rep["skating_quality"]["efficiency"]["crossover_ratio_t3"]
    assert cr["backward_strokes_count"] == 2
    assert cr["forward_strokes_count"] == 1
    assert cr["crossover_strokes_count"] == 3  # tucked-behind C10 glitch rejected!
    assert cr["multi_stroke_runs_count"] == 1  # only the 2 backward strokes merge; forward stroke stays separate!
    assert cr["core_crossing_pct"] < cr["value"]


def test_push_blade_verification_power_bonus_clean_decel_and_knee() -> None:
    """Verify P1 (spin-exit & airborne-1F rejection, scooter-push & high-speed power acceptance), P2 (T3 clean decel), P3 (kneeling excluded)."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 801  # 16.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_src0 = float(pts[0] / 12800.0)

    # Piecewise speed profile v(t):
    #   [0.0, 1.5): spin (v=0.2)
    #   [1.5, 2.2): spin exit ramp 0.2 -> 3.8 m/s (inside spin_guard -> MUST NOT count as push!)
    #   [2.2, 3.6): clean free glide #1 on L: 3.8 -> 3.38 m/s (decel = 0.30 m/s²)
    #   [3.6, 4.1): 1-foot airborne-free-leg fake rebound 3.38 -> 4.38 m/s (free foot at 0.30m, no swap -> MUST NOT count!)
    #   [4.1, 5.6): clean free glide #2 on L: 4.38 -> 3.93 m/s (decel = 0.30 m/s²)
    #   [5.6, 6.1): same-foot scooter push on L: 3.93 -> 4.73 m/s (R touches z=0.012m then lifts -> MUST count!)
    #   [6.1, 7.6): clean free glide #3 on L: 4.73 -> 4.28 m/s (decel = 0.30 m/s²)
    #   [7.6, 8.2): ramp to high speed via foot-swap stroke L->R: 4.28 -> 6.00 m/s (MUST count!)
    #   [8.2, 9.6): clean free glide #4 on R: 6.00 -> 5.58 m/s (decel = 0.30 m/s²)
    #   [9.6, 10.3): high-speed power push R->L: 5.58 -> 6.22 m/s (a_tan ~ 0.91 < 1.05, power ~ 5.4 W/kg -> MUST count!)
    #   [10.3, 13.0): glide on L with brief kneeling [11.5, 12.2] (pelvis drops -> knee bend ~135 deg, z_knee=0.08m -> excluded from P3!)
    #   [13.0, 16.0]: steady glide 5.8 -> 5.2 m/s
    v = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti < 1.5:
            v[i] = 0.2
        elif ti < 2.2:
            v[i] = 0.2 + (3.8 - 0.2) * (ti - 1.5) / 0.7
        elif ti < 3.6:
            v[i] = 3.8 - 0.30 * (ti - 2.2)
        elif ti < 4.1:
            v[i] = 3.38 + 1.00 * (ti - 3.6) / 0.5
        elif ti < 5.6:
            v[i] = 4.38 - 0.30 * (ti - 4.1)
        elif ti < 6.1:
            v[i] = 3.93 + 0.80 * (ti - 5.6) / 0.5
        elif ti < 7.6:
            v[i] = 4.73 - 0.30 * (ti - 6.1)
        elif ti < 8.2:
            v[i] = 4.28 + 1.72 * (ti - 7.6) / 0.6
        elif ti < 9.6:
            v[i] = 6.00 - 0.30 * (ti - 8.2)
        elif ti < 10.3:
            v[i] = 5.58 + 0.64 * (ti - 9.6) / 0.7
        elif ti < 13.0:
            v[i] = 6.22 - 0.15 * (ti - 10.3)
        else:
            v[i] = 5.815 - 0.20 * (ti - 13.0)

    x = np.cumsum(v * dt)
    P = np.column_stack([x, np.zeros(n), np.full(n, 0.90)])
    # Kneeling window [11.5, 12.2]: drop pelvis to 0.42 m and flex left knee 130 deg (around X axis)
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    kneel_m = (t >= 11.5) & (t <= 12.2)
    P[kneel_m, 2] = 0.42
    # Normal gliding support knee bend ~ 30 deg; kneeling ~ 130 deg
    lq[:, 4] = Rotation.from_rotvec(np.array([np.radians(30.0), 0.0, 0.0])).as_quat()
    lq[:, 5] = Rotation.from_rotvec(np.array([np.radians(30.0), 0.0, 0.0])).as_quat()
    lq[kneel_m, 4] = Rotation.from_rotvec(np.array([np.radians(130.0), 0.0, 0.0])).as_quat()
    lq[kneel_m, 5] = Rotation.from_rotvec(np.array([np.radians(130.0), 0.0, 0.0])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    fwd = np.array([1.0, 0.0, 0.0])
    for i, ti in enumerate(t):
        sup_is_L = not (7.9 <= ti < 9.95)
        cp[i, 1 if sup_is_L else 2] = 1.0
        bm_L = np.array([P[i, 0], +0.10, 0.002 if sup_is_L else 0.28])
        bm_R = np.array([P[i, 0], -0.10, 0.28 if sup_is_L else 0.002])
        # Scooter push [5.55, 5.95]: free right blade touches ice at z=0.012m then lifts!
        if 5.55 <= ti <= 5.95:
            bm_R[2] = 0.012
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    events = {"flights": [], "rotations": [{"name": "FCSp", "kind": "spin", "range": [t_src0 + 0.2, t_src0 + 1.5]}], "spin_holds": []}
    rep = build_programme_report(pkt, events, programme_id="push_p1_p3_unit_test")
    ef = rep["skating_quality"]["efficiency"]

    # P1: Exactly 3 valid pushes (scooter at 5.85s, stroke at 7.9s, high-speed power push at 9.95s); spin exit & 1F rebound rejected!
    assert ef["pushes_count"] == 3

    # P2: Strict same-foot clean free-glide decel (T3) recovers ~0.30 m/s² across >= 3 clean segments!
    fg = ef["free_glide_decel_t3"]
    assert fg["tier"] == "T3"
    assert fg["segments_count"] >= 3
    assert ef["free_glide_decel_m_s2"] is not None
    assert 0.15 <= ef["free_glide_decel_m_s2"] <= 0.40

    # P3: Kneeling window excluded from gliding support knee p90!
    assert ef["knee_bend_p10_p90_deg"][1] < 60.0

    # HTML renders all new T3 cards cleanly
    html = render_report_html(rep)
    assert "单足无推自由滑行减速" in html
    assert "几何压步时间占比" in html
    assert "冰刀—质心方向对齐角" in html


def test_try_load_camera_centers_prefers_centre_key(monkeypatch, tmp_path) -> None:
    """Verify L1: _try_load_camera_centers reads cam.midpoint['centre'] * scale cleanly."""
    from types import SimpleNamespace
    from rinkspace.programme_analytics import _try_load_camera_centers

    dummy_reg = tmp_path / "dummy_reg.json"
    dummy_reg.write_text("{}", encoding="utf-8")
    all_pts = np.array([100, 200, 300, 400], dtype=np.int64)
    centres_scene = np.array([[0.1, 0.2, 0.05], [0.2, 0.2, 0.05], [0.3, 0.2, 0.05], [0.4, 0.2, 0.05]], dtype=np.float64)
    fake_cam = SimpleNamespace(info={"metres_per_scene_unit": 60.0}, midpoint={"centre": centres_scene})

    import calibration.program_tracking.body_tracking.programme_world_fit as pwf
    monkeypatch.setattr(pwf, "calibration", lambda path: ({}, all_pts, ["s01"], fake_cam))

    out = _try_load_camera_centers(dummy_reg, np.array([200, 400], dtype=np.int64))
    assert out is not None
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[0], centres_scene[1] * 60.0)
    np.testing.assert_allclose(out[1], centres_scene[3] * 60.0)


def test_spatial_wrist_local_frame_skate_vert_judges_and_pacing_s1_s6() -> None:
    """Verify S1 (chest-frame wrist path), S2 (skate-elevated vert levels), S3 (facing judges incl poses), S4 (18 km/h sweep), S5 (open-ice P75), S6 (post-spin exit role)."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 601  # 12.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_src0 = float(pts[0] / 12800.0)
    stature = float(packet["stature_barefoot_m"])  # 1.56 m

    # [0.0, 1.5): opening hold facing -Y (yaw = pi so chest_fwd = -Y, wait: let's set yaw so R0*+Z = (0, -1, 0)!)
    # Check rest[16]-rest[17]: (+0.24, 0, 0) -> cross((+1,0,0), (0,0,1)) = (0, -1, 0) => yaw=0 ALREADY faces -Y!
    # [1.5, 5.0): spin at 3.0 rev/s (10.5 revolutions) with arms completely rigid in chest frame -> S1 wrist path MUST be ~0 m!
    # [5.0, 5.8): post-spin low-speed exit hold (v=0.2 m/s, starts immediately after spin -> S6 role == 'post_spin_exit_hold'!)
    # [5.8, 12.0]: steady 16.0 km/h (4.44 m/s < 18 km/h!) straight glide facing +Y (yaw=pi), CoM height = 0.54*stature + 0.075 (athletic_knee_bend after 7.5 cm skate deduction!)
    h_skate = 0.075
    # Barefoot pelvis rest z-offset above ankles in synthetic packet: rest[0,2]-rest[7,2]
    rest = packet["rest"]
    z_com_target = 0.54 * stature + h_skate
    # Estimate pelvis z so CoM lands at z_com_target (in synthetic packet com_z ~ pelvis_z)
    P = np.zeros((n, 3), dtype=np.float64)
    P[:, 2] = z_com_target
    yaw = np.zeros(n, dtype=np.float64)
    for i, ti in enumerate(t):
        if ti < 1.5:
            P[i, 0], P[i, 1] = 0.0, 0.0
            yaw[i] = -0.5 * np.pi  # facing -Y (in synthetic rest pose yaw=0 faces +X)
        elif ti < 4.5:
            P[i, 0], P[i, 1] = 0.0, 0.0
            yaw[i] = -0.5 * np.pi + 2.0 * np.pi * 3.0 * (ti - 1.5)  # 3 rev/s rigid spin (9.0 exact revs)
        elif ti < 5.5:
            P[i, 0], P[i, 1] = 0.1 * (ti - 4.5), 0.0
            yaw[i] = -0.5 * np.pi + 2.0 * np.pi * 9.0  # facing -Y
        else:
            P[i, 0] = 0.10 + (16.0 / 3.6) * (ti - 5.5)
            P[i, 1] = 0.0
            yaw[i] = +0.5 * np.pi  # facing +Y (away from -Y judges)

    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    # Place blades so grounded ankle_z - blade_z = 0.052*stature + h_skate -> S2 recovers exact h_skate!
    # In _evaluate_fk_mass, joints[i, 7, 2] = P[i, 2] + (rest[7, 2] - rest[0, 2])
    ank_z_world = P[:, 2] + float(rest[7, 2] - rest[0, 2])
    blade_z_target = ank_z_world - (0.052 * stature + h_skate)
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0
    for i in range(n):
        fwd = np.array([1.0, 0.0, 0.0])
        bm_L = np.array([P[i, 0], P[i, 1], float(blade_z_target[i])])
        bm_R = np.array([P[i, 0], P[i, 1] - 0.18, float(blade_z_target[i]) + 0.18])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    events = {"flights": [], "rotations": [{"name": "USp", "kind": "spin", "range": [t_src0 + 1.5, t_src0 + 4.5]}], "spin_holds": []}
    rep = build_programme_report(pkt, events, programme_id="s1_s6_unit_test", judges_side_y_sign=-1)

    # S1: Rigid 10.5-rev spin produces ~0 m local-frame wrist path (old world-frame bug gave >70 m!) and tier T3
    wp = rep["spatial_and_3d_expression"]["upper_body_wrist_path_t3"]
    assert wp["tier"] == "T3"
    assert wp["value"] < 0.2
    assert rep["spatial_and_3d_expression"]["kinesphere"]["upper_body_independent_wrist_path_m"] < 0.2

    # S2: Skate elevation (~7.5 cm) deducted -> z_norm ~ 0.54 lands in athletic_knee_bend, NOT falsely upright_high!
    vl = rep["spatial_and_3d_expression"]["vertical_levels"]
    assert abs(vl["skate_elevation_m"] - h_skate) < 0.015
    assert vl["levels_pct"]["athletic_knee_bend"] > 90.0
    assert vl["levels_pct"]["upright_high"] < 10.0

    # S3: Facing judges (-Y) includes stationary poses (~100% facing -Y) while gliding (+Y) faces away!
    fj = rep["spatial_and_3d_expression"]["facing_judges_pct"]
    assert fj is not None
    assert fj["stationary_poses_facing_pct"] > 90.0
    assert fj["gliding_facing_pct"] < 15.0
    assert fj["value"] > fj["gliding_facing_pct"]

    # S4: High-speed sweep unified at >=18 km/h -> 16 km/h glide has 0.0% high-speed sweep!
    cov = rep["overview"]["ice_coverage_geometric"]
    assert cov["high_speed_sweep_threshold_kmh"] == 18.0
    assert cov["high_speed_sweep_r15_pct"] == 0.0
    assert "quadrants_distance_pct" in cov and "quadrant_max_minus_min_pp" in cov

    # S5: Cruising P75 matches open-ice halves (never below open-ice mean)
    oip = rep["pacing_and_distribution"]["open_ice_pacing"]
    assert oip["cruising_p75_halves_kmh"][1] >= oip["open_ice_halves_kmh"][1] - 0.2

    # S6: Hold right after spin [5.0, 5.8] labeled post_spin_exit_hold, not mid_in_place_dance!
    roles = [iv["role"] for iv in rep["segmentation"]["stationary_intervals"]]
    assert "post_spin_exit_hold" in roles

    # HTML renders all S1-S6 additions cleanly
    html = render_report_html(rep)
    assert "上肢胸廓局部独立手腕路径" in html
    assert "胸廓朝向裁判席占比" in html
    assert "旋转退出停顿" in html
    assert "高速(≥18 km/h)覆盖" in html


def test_stream_drop_physical_clock_d1() -> None:
    """Verify D1: broadcast single-frame drops use physical dt (2x PTS step) for speed & jump ballistics."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 301  # 6.0 s PTS span
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_pts = pts / 12800.0

    # Inject 2 single-frame broadcast drops: one mid-glide (idx=80), one inside jump flight (idx=175)
    drops = np.zeros(n, dtype=bool)
    drops[80] = True
    drops[175] = True
    dt_phys = np.where(drops[1:], 2.0 * dt, dt)
    t_phys = np.r_[t_pts[0], t_pts[0] + np.cumsum(dt_phys)]

    # Constant 5.0 m/s forward glide on physical time t_phys, plus exact ballistic jump on [3.30..3.82]s PTS
    t_to_p = float(t_phys[165])  # pts index 165 -> t_pts = t_pts[0] + 3.30s
    t_la_p = float(t_phys[190])  # pts index 190 -> 25 PTS steps + 1 drop = 26 phys steps = 0.52s!
    T_true = t_la_p - t_to_p
    vz0 = 0.5 * GRAVITY_M_S2 * T_true

    x = 5.0 * (t_phys - t_phys[0])
    y = np.zeros(n, dtype=np.float64)
    z = np.full(n, 0.90, dtype=np.float64)
    in_j = (t_phys >= t_to_p) & (t_phys <= t_la_p)
    tau = t_phys[in_j] - t_to_p
    z[in_j] = 0.90 + vz0 * tau - 0.5 * GRAVITY_M_S2 * tau * tau
    P = np.column_stack([x, y, z])

    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        bz = max(0.0, float(z[i] - 0.90))
        cp[i, 0 if in_j[i] else 1] = 1.0
        for f_i, dy in enumerate((0.08, -0.08)):
            bm = np.array([x[i], dy, bz + (0.0 if f_i == 0 or in_j[i] else 0.16)])
            be[i, f_i, 0] = bm + np.array([-0.12, 0.0, 0.0])
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + np.array([0.12, 0.0, 0.0])
            be[i, f_i, 3] = bm + np.array([0.13, 0.0, 0.0])
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    events = {
        "flights": [{
            "name": "2A",
            "takeoff": [float(t_pts[164]), float(t_pts[167])],
            "landing": [float(t_pts[189]), float(t_pts[192])],
        }],
        "rotations": [],
        "spin_holds": [],
    }

    # Without stream_drop_mask: mid-flight drop corrupts parabola RMS (> 10 mm) and inflates glide speed spike!
    rep_nodrop = build_programme_report(pkt, events, programme_id="d1_no_drop")
    assert rep_nodrop["jumps"][0]["ballistic_rms_mm"] > 10.0
    assert rep_nodrop["overview"]["peak_speed"]["value"] > 18.8

    # Image anomalies exclude nearby peaks without altering PTS or concealing ballistic residuals.
    rep_drop = build_programme_report(pkt, events, programme_id="d1_with_drop", stream_drop_mask=drops)
    assert rep_drop["provenance"]["stream_drop_frames_count"] == 2
    assert rep_drop["jumps"][0]["ballistic_rms_mm"] == rep_nodrop["jumps"][0]["ballistic_rms_mm"]
    assert "image_step" in rep_drop["jumps"][0]["quality_flags"]
    assert rep_drop["jumps"][0]["metrics"]["flight_time"]["tier"] == "T3"
    assert rep_drop["jumps"][0]["metrics"]["flight_time"]["value"] == rep_nodrop["jumps"][0]["metrics"]["flight_time"]["value"]
    assert abs(rep_drop["overview"]["peak_speed"]["value"] - 18.0) < 0.6


def test_auto_spin_holds_folded_sit_vs_camel_d2() -> None:
    """Verify D2: folded/pancake sit spin (horizontal trunk + deeply bent knee) splits cleanly from camel."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 451  # 9.0 s @ 50 Hz
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t = pts / 12800.0
    t0 = float(t[0])

    # Single 9.0 s CCoSp with 3 holds on L/L/R:
    #   [0.0..2.8s] Camel (sup=L, straight knee ~0 deg, horizontal trunk pitch +75 deg, pelvis_z=0.90)
    #   [3.0..5.8s] Folded pancake sit (sup=L, skating knee flexed 90 deg, horizontal trunk pitch +85 deg, pelvis_z=0.62)
    #   [6.0..9.0s] Upright (sup=R, straight knee ~0 deg, upright trunk, pelvis_z=0.95)
    yaw = 2.0 * np.pi * 2.0 * (t - t0)
    P = np.zeros((n, 3), dtype=np.float64)
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)

    for i in range(n):
        ti = float(t[i] - t0)
        lq[i, 0] = Rotation.from_rotvec([0.0, 0.0, yaw[i]]).as_quat()
        if ti < 2.9:
            # Camel on L: straight leg, torso pitched forward 75 deg (spine joint 3/6/9 around +X or +Y)
            P[i] = [0.0, 0.0, 0.90]
            lq[i, 3] = Rotation.from_rotvec([np.radians(75.0), 0.0, 0.0]).as_quat()
            cp[i, 1] = 1.0
            zL, zR = 0.0, 0.85
        elif ti < 5.9:
            # Folded pancake sit on L: hip flexed -60 deg, knee flexed +95 deg (calf back), torso folded +85 deg!
            P[i] = [0.80, 0.0, 0.62]
            lq[i, 1] = Rotation.from_rotvec([np.radians(-60.0), 0.0, 0.0]).as_quat()
            lq[i, 4] = Rotation.from_rotvec([np.radians(95.0), 0.0, 0.0]).as_quat()
            lq[i, 3] = Rotation.from_rotvec([np.radians(85.0), 0.0, 0.0]).as_quat()
            cp[i, 1] = 1.0
            zL, zR = 0.0, 0.25
        else:
            # Upright on R: straight leg, upright torso
            P[i] = [0.85, 0.0, 0.95]
            cp[i, 2] = 1.0
            zL, zR = 0.40, 0.0
        for f_i, bz in enumerate((zL, zR)):
            fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
            # Spin pivots physically around B_rocker = 0.65*B_front + 0.35*B_mid = bm + 0.078*fwd
            bm = np.array([P[i, 0], P[i, 1], bz]) - 0.078 * fwd
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)
    events = {"flights": [], "rotations": [{"name": "CCoSp", "kind": "spin", "range": [t0, t0 + 9.0]}], "spin_holds": []}
    rep = build_programme_report(pkt, events, programme_id="d2_folded_sit_test")
    holds = rep["spins"][0]["holds"]
    forms = [h["form"] for h in holds]
    assert forms == ["camel_like", "sit_like", "upright_or_layback"], f"Expected 3 split holds, got {forms}"
    # Because camel (x=0) and sit (x=0.80) are cleanly split, each hold has tight centering (~0 cm, NOT 40 cm)!
    assert all(h["centering_p50_cm"] < 5.0 for h in holds)


def test_multiframe_drop_clock_d1b() -> None:
    """Verify D1b: integer stream_drop_mult (e.g. 3x = 60 ms double drop) removes fake velocity spike."""
    packet, _, _ = _synthetic_programme()
    dt = 0.02
    n = 201
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_pts = pts / 12800.0
    mult = np.ones(n, dtype=np.int32)
    mult[100] = 3  # 2 consecutive dropped frames => 60 ms physical step!
    dt_phys = dt * mult[1:]
    t_phys = np.r_[t_pts[0], t_pts[0] + np.cumsum(dt_phys)]

    x = 5.0 * (t_phys - t_phys[0])
    P = np.column_stack([x, np.zeros(n), np.full(n, 0.90)])
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    cp[:, 1] = 1.0
    for i in range(n):
        for f_i, (dy, bz) in enumerate(((0.08, 0.0), (-0.08, 0.18))):
            bm = np.array([x[i], dy, bz])
            be[i, f_i] = np.stack([bm + [-0.12, 0, 0], bm, bm + [0.12, 0, 0], bm + [0.13, 0, 0]])
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(pts=pts, pelvis_world_m=P, local_quaternion=lq, blade_endpoints_world_m=be, skate_world_origin_m=O_sk, contact_state_probabilities=cp)

    rep_2x_only = build_programme_report(pkt, {}, programme_id="d1b_2x", stream_drop_mask=(mult > 1))
    assert not rep_2x_only["speed_series"]["valid"][100]

    rep_3x = build_programme_report(pkt, {}, programme_id="d1b_3x", stream_drop_mult=mult)
    assert rep_3x["provenance"]["stream_drop_frames_count"] == 1
    assert abs(rep_3x["overview"]["peak_speed"]["value"] - 18.0) < 0.5
    # Master programme duration must remain strictly anchored to native PTS (4.00 s, NOT inflated to 4.04 s)
    assert rep_3x["provenance"]["duration_s"] == 4.00
    assert rep_3x["provenance"]["physical_kinematic_duration_s"] == 4.00
    assert rep_3x["provenance"]["inferred_extra_time_s_not_applied"] == .04
    assert rep_3x["speed_series"] == rep_2x_only["speed_series"]
    assert not any(rep_3x["speed_series"]["peak_pool"][84:116])
    seg3 = rep_3x["segmentation"]
    assert round(seg3["spin_duration_s"] + seg3["stationary_duration_s"] + seg3["active_skating_duration_s"], 2) == seg3["total_duration_s"]
    # a_tan differentiated on t_phys produces 0 false pushes on constant-speed glide across a 3x drop
    assert rep_3x["skating_quality"]["efficiency"]["pushes_count"] == 0


def test_p0_spin_hold_prose_source_left_landing_inference_and_noncircular_cam_drops(monkeypatch, tmp_path) -> None:
    """Verify P0 fixes: prose spin_holds['source'] stays registered, omitted landing_foot infers left, and camera drop detector ignores pelvis glitches."""
    from types import SimpleNamespace
    from rinkspace.programme_analytics import _try_load_camera_info

    packet, events, cam_centers = _synthetic_programme()
    pkt = dict(packet)
    be = pkt["blade_endpoints_world_m"].copy()
    # Make landing frames [330..336] land cleanly on LEFT foot (zL = 1 mm, zR = 350 mm) and omit takeoff_foot/landing_foot
    be[330:338, 0, :, 2] = 0.001
    be[330:338, 1, :, 2] = 0.350
    pkt["blade_endpoints_world_m"] = be

    ev = {
        "flights": [{
            "name": "分腿跳",
            "takeoff": events["flights"][0]["takeoff"],
            "landing": events["flights"][0]["landing"],
        }],
        "rotations": events["rotations"],
        "spin_holds": [{
            "range": events["spin_holds"][0]["range"],
            "support": "left",
            "form": "catch",
            "grasp": "both",
            "source": "双手在头顶抓住右鞋。",
        }],
    }
    rep = build_programme_report(pkt, ev, programme_id="p0_schema_and_foot_test", camera_centers_m=cam_centers)
    assert rep["jumps"][0]["landing_foot"] == "left"
    hold = rep["spins"][0]["holds"][0]
    assert hold["source"] == "registered"
    assert hold["evidence"] == "双手在头顶抓住右鞋。"
    assert hold["name"] == "catch_both"
    html = render_report_html(rep)
    assert 'h.source !== "auto_segmented" ? "登记" : "自动分段"' in html
    assert "双手在头顶抓住右鞋。" in html

    # Verify _try_load_camera_info never uses pelvis_world_m glitches to hallucinate drops, and caps cut-adjacent steps at 2x
    dummy_reg = tmp_path / "cam_reg.json"
    dummy_reg.write_text("{}", encoding="utf-8")
    n_c = 12
    all_pts = np.arange(n_c, dtype=np.int64) * 256
    # Steady 0.01 rad/step pan (fx=1000 => 10 px/step), EXCEPT step 4->5 has a 3x pan jump right before shot cut 5->6!
    angs = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.07, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85])
    rots = Rotation.from_rotvec(np.column_stack([np.zeros(n_c), np.zeros(n_c), angs])).as_matrix()
    centres = np.zeros((n_c, 3), dtype=np.float64)
    shots = np.array(["s01"] * 6 + ["s02"] * 6)
    fake_cam = SimpleNamespace(
        info={"metres_per_scene_unit": 1.0},
        shot_ids=shots,
        midpoint={"centre": centres, "rotation": rots, "fx": np.full(n_c, 1000.0)},
    )
    import calibration.program_tracking.body_tracking.programme_world_fit as pwf
    monkeypatch.setattr(pwf, "calibration", lambda path: ({}, all_pts, ["s01", "s02"], fake_cam))

    # Huge fake pelvis glitch at index 2->3 (steady camera!) must NOT trigger a drop; pre-cut 3x camera jump at 4->5 capped at 2x!
    pelvis_glitch = np.zeros((n_c, 3), dtype=np.float64)
    pelvis_glitch[3:, 0] = 5.0
    _, mult_out = _try_load_camera_info(dummy_reg, all_pts, pelvis_world_m=pelvis_glitch)
    assert mult_out is not None
    assert mult_out[3] == 1
    assert mult_out[5] == 2
    assert mult_out[6] == 1


def test_p1_combo_float_gap_strict_loop_forward_spin_accel_and_passive_decel() -> None:
    """Verify P1-5..P1-9: IEEE-754 1.60s combo & explicit group, strict ISU loop vs slow multi-turn, forward spin accel & isotropic LOS T3, choreo split leap exclusions, and non-negative decel."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 1001  # 20.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000  # t0 = 20.0 s
    t_src = pts / 12800.0

    # 1. Trajectory:
    #   [0.0, 5.0): straight glide along +X with 3F [0.40..0.96] -> 3T [2.56..3.10] (62.56 - 60.96 exact IEEE-754 1.6000000000000014s gap!)
    #   [5.0, 6.2): split leap `劈叉跳` [5.20..5.68] where arms/legs open wide in mid-air (I_zz increases -> must NOT report inertia_compression_ratio or entry_exit_speed!)
    #   [6.2, 10.5): CCW curved LFO arc (v=4.2 m/s, k=+0.22) with:
    #       - True 360-deg CCW LFO->LFO Loop at t=7.5s (same F, same O, 360 deg, speed dip -> kind == 'loop', is_difficult_isu=True!)
    #       - Flat 420-deg turn at t=9.5s on straight flat glide (LFf->LFf -> kind == 'multi_turn_or_slow_twizzle', is_difficult_isu=False!)
    #   [11.0, 14.0): Gently accelerating single-foot glide (3.0 -> 3.45 m/s, slope=+0.15 m/s^2 -> MUST be rejected from free_glide_decel!)
    #   [14.5, 19.8]: 3-hold LSp spin whose holds DECELERATE monotonically (3.0 -> 2.4 -> 1.8 rps) AND have isotropic 22 cm XY wander (los_std ~22 cm, aniso ~1.0 -> MUST demote to T3 and report acceleration_ratio < 1.0!)
    v_arr = np.full(n, 4.2, dtype=np.float64)
    # Dip speed slightly during the true loop around t=7.5s
    v_arr[(t >= 7.25) & (t <= 7.75)] = 3.4
    # Accelerating glide on [11.0, 14.0)
    m_acc_g = (t >= 11.0) & (t < 14.0)
    v_arr[m_acc_g] = 3.0 + 0.15 * (t[m_acc_g] - 11.0)
    v_arr[t >= 14.5] = 0.05

    k_arr = np.zeros(n, dtype=np.float64)
    k_arr[(t >= 6.2) & (t < 8.6)] = +0.24  # LFO curve for loop

    psi = np.cumsum(v_arr * k_arr * dt)
    x = np.cumsum(v_arr * np.cos(psi) * dt)
    y = np.cumsum(v_arr * np.sin(psi) * dt)
    z = np.full(n, 0.90, dtype=np.float64)

    for (ja, jb) in ((0.40, 0.96), (2.56, 3.10), (5.20, 5.68)):
        mj = (t >= ja) & (t <= jb)
        Tj = jb - ja
        tau = t[mj] - ja
        z[mj] = 0.90 + 0.5 * GRAVITY_M_S2 * (Tj * tau - tau * tau)

    def sstep(tv: np.ndarray, tc: float, hw: float = 0.22) -> np.ndarray:
        u = np.clip((tv - (tc - hw)) / (2.0 * hw), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    yaw = psi.copy()
    # 3F & 3T 3-rev rotations + 1-frame 0.35 rad jitter at t=0.68s to verify 0.03s smoothing suppresses spike
    for (ja, jb) in ((0.40, 0.96), (2.56, 3.10)):
        mj = (t >= ja) & (t <= jb)
        yaw[mj] = psi[mj] + 2.0 * np.pi * 3.0 * (t[mj] - ja) / (jb - ja)
        yaw[t > jb] += 2.0 * np.pi * 3.0
    yaw[int(round(0.68 / dt))] += 0.32  # single-frame jitter spike
    # True 360-deg CCW loop at t=7.5s (LFO -> LFO) + 420-deg flat turn at t=9.5s (LFf -> LFf)
    yaw += 2.0 * np.pi * sstep(t, 7.50, 0.24)
    yaw += np.deg2rad(420.0) * sstep(t, 9.50, 0.28)

    # Decelerating 3-hold spin on [14.5, 19.8]: 3.0 rps -> 2.4 rps -> 1.8 rps
    sp_idx = np.flatnonzero(t >= 14.5)
    for k_i, idx_i in enumerate(sp_idx):
        ti = t[idx_i] - 14.5
        rps_now = 3.0 if ti < 1.8 else (2.4 if ti < 3.5 else 1.8)
        if k_i > 0:
            yaw[idx_i] = yaw[idx_i - 1] + 2.0 * np.pi * rps_now * dt

    P = np.column_stack([x, y, z])
    mass_frac = np.zeros(22, dtype=np.float64)
    mass_frac[0] = 0.70
    mass_frac[20] = 0.15
    mass_frac[21] = 0.15
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()
    # Expand arms wide during split leap [5.20, 5.68] so I_max / I_min > 2.0
    for i in np.flatnonzero((t >= 5.20) & (t <= 5.68)):
        spread = 0.9 * np.sin(np.pi * (t[i] - 5.20) / 0.48)
        lq[i, 16] = Rotation.from_rotvec([+spread, 0.0, 0.0]).as_quat()
        lq[i, 17] = Rotation.from_rotvec([-spread, 0.0, 0.0]).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    O_sk = np.zeros((n, 2, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    sp_ctr = np.array([P[sp_idx[0], 0], P[sp_idx[0], 1]])
    for i in range(n):
        ti = t[i]
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        in_fl = (0.40 <= ti <= 0.96) or (2.56 <= ti <= 3.10) or (5.20 <= ti <= 5.68)
        if in_fl:
            cp[i, 0] = 1.0
            zb = max(0.0, P[i, 2] - 0.90)
            bm_L = np.array([P[i, 0], P[i, 1], zb])
            bm_R = np.array([P[i, 0], P[i, 1], zb])
        elif ti >= 14.5:
            cp[i, 1] = 1.0
            # Isotropic 22 cm std circular wander in both X and Y (aniso ~ 1.0, los_std ~ 22 cm >= 18 cm!)
            ang_w = 2.3 * (ti - 14.5)
            rk = np.array([sp_ctr[0] + 0.31 * np.cos(ang_w), sp_ctr[1] + 0.31 * np.sin(ang_w), 0.0])
            bm_L = rk - (0.65 * 0.12) * fwd
            bm_R = rk + np.array([0.0, 0.0, 0.30])
            P[i, :2] = rk[:2]
        else:
            cp[i, 1] = 1.0
            lean_r = np.arctan((v_arr[i] ** 2 * k_arr[i]) / GRAVITY_M_S2)
            bm_L = np.array([P[i, 0], P[i, 1], 0.0]) - v_left * (0.90 * np.tan(lean_r))
            bm_R = bm_L + np.array([0.0, 0.0, 0.22])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
        O_sk[i, 0] = bm_L + np.array([0.0, 0.0, 0.15])
        O_sk[i, 1] = bm_R + np.array([0.0, 0.0, 0.15])

    pkt = dict(packet)
    pkt.update(
        pts=pts + 40 * 12800,  # shift to 60.0s so 60.96 -> 62.56 reproduces exact IEEE-754 1.6000000000000014s!
        pelvis_world_m=P,
        local_quaternion=lq,
        mass_fraction=mass_frac,
        blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk,
        contact_state_probabilities=cp,
    )
    events = {
        "flights": [
            {"name": "3F", "takeoff": [60.38, 60.42], "landing": [60.94, 60.96], "takeoff_foot": "right", "landing_foot": "right"},
            {"name": "3T", "takeoff": [62.56, 62.58], "landing": [63.08, 63.12], "takeoff_foot": "left", "landing_foot": "right"},
            {"name": "劈叉跳", "takeoff": [65.18, 65.22], "landing": [65.66, 65.70], "takeoff_foot": "left", "landing_foot": "right"},
        ],
        "rotations": [
            {"name": "LSp", "kind": "spin", "range": [74.50, 79.80]},
        ],
        "spin_holds": [
            {"name": "LSp_1", "form": "layback", "support": "left", "range": [74.50, 76.25]},
            {"name": "LSp_2", "form": "catch", "support": "left", "range": [76.30, 77.95]},
            {"name": "LSp_3", "form": "biellmann", "support": "left", "range": [78.00, 79.80]},
        ],
    }
    cam_centers = np.tile(np.array([sp_ctr[0], sp_ctr[1] - 25.0, 2.0]), (n, 1))
    # Same-edge yaw and a speed dip without a lobe must not pass, even
    # when the camera sees the lean transversely.
    oblique = build_programme_report(pkt, events, programme_id="loop_depth", camera_centers_m=cam_centers)
    assert oblique["skating_quality"]["footwork_and_turns"]["classification_summary"]["loop"] == 0
    # Test the positive case with lean transverse to the viewing direction on the loop.
    mask = (t >= 6.0) & (t < 9.0)
    cam_centers[mask, :2] = P[mask, :2] + 25 * np.column_stack([np.cos(psi[mask]), np.sin(psi[mask])])
    no_lobe = build_programme_report(pkt, events, programme_id="curve_only", camera_centers_m=cam_centers)
    assert no_lobe["skating_quality"]["footwork_and_turns"]["classification_summary"]["loop"] == 0
    # Supply an actual closed path for the positive case, retaining the
    # original entrance/exit, timing and rotation.
    q = np.abs(t - 7.50) < .20
    phase = (t[q] - 7.50) * np.pi / .20
    angle = psi[np.argmin(abs(t - 7.50))]
    tangent = np.array([np.cos(angle), np.sin(angle), 0.])
    normal = np.array([-np.sin(angle), np.cos(angle), 0.])
    offset = (-.43 * np.sin(phase)[:, None] * tangent + .20 * (1 + np.cos(phase))[:, None] * normal)
    be[q, 0] += offset[:, None, :]
    O_sk[q, 0] += offset
    rep = build_programme_report(pkt, events, programme_id="p1_all_checks", camera_centers_m=cam_centers)

    # P1-5: 60.96 -> 62.56 IEEE-754 gap groups 3F+3T into combo and suppresses 3T prep telegraphing!
    j_3f, j_3t, j_split = rep["jumps"]
    assert j_3f["combo_group"] == "3F+3T" and j_3f["combo_position"] == 1
    assert j_3t["combo_group"] == "3F+3T" and j_3t["combo_position"] == 2
    assert j_3t["metrics"]["prep_telegraphing_time"]["value"] is None

    # P1-8c & P1-8d: 3F single-frame jitter smoothed (<6.8 rps), and split leap disables inertia_compression_ratio & entry_exit_speed!
    assert j_3f["metrics"]["peak_rotational_speed"]["value"] < 6.6
    assert j_split["category"] != "scored_jump"
    assert j_split["metrics"]["inertia_compression_ratio"]["value"] is None
    assert j_split["metrics"]["entry_exit_speed"]["value"] is None

    # P1-6: True LFO->LFO loop is 'loop' (is_difficult_isu=True), while flat 420-deg LFf->LFf turn is 'multi_turn_or_slow_twizzle' (False)!
    cs = rep["skating_quality"]["footwork_and_turns"]["classification_summary"]
    assert cs["loop"] == 1
    assert cs["multi_turn_or_slow_twizzle"] == 1

    # P1-8a & P1-8b: Decelerating 3-hold spin reports acceleration_ratio < 1.0 (not 1.67x!) and isotropic 22 cm LOS wander demotes to T3!
    sp = rep["spins"][0]
    assert sp["metrics"]["mean_rps"]["acceleration_ratio"] < 1.0
    assert sp["metrics"]["mean_rps"]["last_to_first_rps_ratio"] < 0.70
    assert sp["metrics"]["steady_centering_p50"]["tier"] == "T3"

    # P1-9b: Accelerating single-foot glide (+0.15 m/s^2) excluded from free-glide deceleration -> never negative!
    fg = rep["skating_quality"]["efficiency"]["free_glide_decel_t3"]
    assert fg["value"] is None or fg["value"] >= 0.0
    html = render_report_html(rep)
    assert "姿间顺时提速比" in html
    assert "模型鞋刀横滚占比" in html
    assert "实测 3D 鞋刀" not in html


def test_cli_programme_analytics(tmp_path) -> None:
    from rinkspace.cli import main as cli_main

    packet, events, _ = _synthetic_programme()
    npz_p = tmp_path / "motion.npz"
    np.savez(npz_p, **packet)
    ev_p = tmp_path / "events.json"
    ev_p.write_text(json.dumps(events, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "report_out"

    rc = cli_main([
        "programme-analytics",
        "--motion", str(npz_p),
        "--events", str(ev_p),
        "--programme-id", "cli_test_prog",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "analysis_report.json").is_file()
    assert (out_dir / "report.html").is_file()
    rep_doc = json.loads((out_dir / "analysis_report.json").read_text("utf-8"))
    assert rep_doc["provenance"]["programme_id"] == "cli_test_prog"


def test_auto_glide_windows(tmp_path) -> None:
    from calibration.program_tracking.body_tracking.refinement_inputs import build_auto_glide_windows

    packet, events, _ = _synthetic_programme()
    (tmp_path / "events.json").write_text(json.dumps(events), encoding="utf-8")
    times = packet["pts"].astype(np.float64) / 12800.0
    drops = np.zeros(len(times), dtype=bool)
    drops[120] = True
    wins = build_auto_glide_windows(
        times,
        drops,
        tmp_path,
        {
            "events_file": "events.json",
            "pad_s": 0.16,
            "min_window_s": 0.60,
            "stream_drop_pad_s": 0.30,
            "exclude_ranges_s": [[20.0, 22.0]],
        },
    )
    assert len(wins) >= 2
    # Every generated core_range_s +/- pad_s must strictly exclude the jump [26.0], spin [32..36], and stream drop [22.40]
    for w in wins:
        a, b = w["core_range_s"][0] - w["pad_s"], w["core_range_s"][1] + w["pad_s"]
        assert not (a <= 26.30 and b >= 26.00)
        assert not (a <= float(times[120]) + 0.10 and b >= float(times[120]) - 0.10)

    # Verify `lock_high_free_leg_above_m` protects elevated free-leg spirals/kicks from anti-suction windows
    pkt_high = dict(packet)
    be_high = packet["blade_endpoints_world_m"].copy()
    kick_mask = (times >= 28.80) & (times <= 29.20)
    be_high[kick_mask, 1, :, 2] = 0.28
    pkt_high["blade_endpoints_world_m"] = be_high
    wins_hl = build_auto_glide_windows(
        times,
        drops,
        tmp_path,
        {
            "events_file": "events.json",
            "pad_s": 0.16,
            "min_window_s": 0.60,
            "stream_drop_pad_s": 0.30,
            "lock_high_free_leg_above_m": 0.165,
            "high_free_leg_pad_s": 0.24,
        },
        base_pkt=pkt_high,
    )
    for w in wins_hl:
        a, b = w["core_range_s"][0] - w["pad_s"], w["core_range_s"][1] + w["pad_s"]
        assert not (a < 29.20 and b > 28.80)


def test_bilingual_jump_elements_combo_clipping_and_spin_postures() -> None:
    """Verify combo jump_elements merging, clipped airborne parabola, neutral titles, and posture-specific spin metrics."""
    packet, _, cam_centers = _synthetic_programme()
    t_src = packet["pts"] / 12800.0
    events = {
        "flights": [
            {
                "name": "3F!",
                "group": "3F!+3T<",
                "takeoff": [float(t_src[150]), float(t_src[150])],
                "landing": [float(t_src[175]), float(t_src[175])],
                "takeoff_foot": "right",
                "landing_foot": "right",
            },
            {
                "name": "3T<",
                "group": "3F!+3T<",
                "takeoff": [float(t_src[210]), float(t_src[210])],
                "landing": [float(t_src[235]), float(t_src[235])],
                "takeoff_foot": "left",
                "landing_foot": "right",
            },
            {
                "name": "飞燕旋转跳入",
                "takeoff": [float(t_src[580]), float(t_src[580])],
                "landing": [float(t_src[595]), float(t_src[595])],
                "takeoff_foot": "left",
                "landing_foot": "right",
            },
        ],
        "rotations": [
            {"name": "LSp4", "code": "LSp4", "kind": "spin", "range": [float(t_src[600]), float(t_src[800])]},
        ],
        "spin_holds": [
            {"name": "LSp_layback", "form": "layback", "support": "left", "range": [float(t_src[600]), float(t_src[700])]},
            {"name": "LSp_biellmann", "form": "catch", "variation": "biellmann", "grasp": "both", "support": "left", "range": [float(t_src[705]), float(t_src[800])]},
        ],
    }
    rep = build_programme_report(packet, events, programme_id="bilingual_ui_schema_test", camera_centers_m=cam_centers)
    # Non-scored spin entry hop excluded from jump_elements, and 3F!+3T< merged into neutral 3F+3T
    assert len(rep["jump_elements"]) == 1
    je = rep["jump_elements"][0]
    assert je["code"] == "3F+3T"
    assert je["is_combo"] is True
    assert je["part_codes"] == ["3F", "3T"]
    assert "3F+3T" in je["title_zh"] and "!" not in je["title_zh"] and "<" not in je["title_zh"]
    assert "Triple Flip" in je["title_en"]
    # Ballistic curve strictly clipped to airborne intervals (None before takeoff, during transition, and after landing)
    b_air = je["combo_profile"]["ballistic_air_z_m"]
    assert b_air[0] is None and b_air[-1] is None
    assert any(v is not None for v in b_air)
    # Neutral spin code & posture-specific bilingual descriptions (no "蹲角" on Layback/Biellmann!)
    sp = rep["spins"][0]
    assert sp["code"] == "LSp"
    assert sp["title_zh"] == "躬身旋转 · LSp"
    assert sp["title_en"] == "Layback Spin · LSp"
    assert sp["holds"][0]["label_zh"] == "躬身"
    assert sp["holds"][0]["label_en"] == "Layback"
    assert "后仰角" in sp["holds"][0]["posture_display_zh"] and "波动 ±" in sp["holds"][0]["posture_display_zh"]
    assert sp["holds"][1]["label_zh"] == "贝尔曼"
    assert sp["holds"][1]["label_en"] == "Biellmann"
    assert "双手过顶" in sp["holds"][1]["posture_display_zh"]
    assert len(sp["profile"]["hold_index"]) == len(sp["profile"]["blade_xy_rel_cm"])


def test_a1_a6_b1_b3_biomechanics_calibrations() -> None:
    """Verify A1-A6 & B1/B3 biomechanics fixes: pre-pick LBO roll, single-blade landing flow & far-LOS T3,
    per-hold CCoSp centering + upper-back arch + folded sit CoM, debounced foot-transfer strokes & setup cut, and B1 knee gate.
    """
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 751  # 15.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000
    t_src = pts / 12800.0

    # Populate spine2 (joint 6) & neck (joint 12) in rest skeleton so upper-back arch is physically exercised
    rest = packet["rest"].copy()
    rest[3] = [0.0, 0.0, 0.11]
    rest[6] = [0.0, 0.0, 0.24]
    rest[12] = [0.0, 0.0, 0.48]

    mass_frac = np.zeros(22, dtype=np.float64)
    mass_frac[0] = 0.70
    mass_frac[20] = 0.15
    mass_frac[21] = 0.15

    # Speed profile along +X:
    #   [0.0, 4.0): backward crossovers at 4.5 m/s (alternating L/R every 0.55 s until t=3.30 s, then steady LBO glide [3.30..4.50))
    #   [4.50, 5.06]: 3Lz flight (T=0.56 s), compressed horizontal speed 2.0 m/s along far-camera LOS -> D=1.12 m, angle ~ 54 deg -> T3!
    #   [5.06, 5.32): pure single-blade RBO landing glide at 2.8 m/s (10.1 km/h), then at t=5.34 s free L foot steps down & pushes to 5.2 m/s!
    #   [6.5, 8.0): deep blade-supported hydroblade/lunge (CoM low so z_norm < 0.34, BOTH knees at z >= 0.20 m -> low_sit_or_lunge, NOT kneel!)
    #   [9.0, 14.5]: CCoSp with Hold 1 = Folded Sit on Left at (x_sp, 0.0) [9.2..11.6], Hold 2 = Layback on Right at (x_sp + 0.95, 0.35) [11.9..14.4]!
    v_x = np.full(n, 4.5, dtype=np.float64)
    v_x[(t >= 4.50) & (t <= 5.06)] = 2.0
    v_x[(t > 5.06) & (t < 5.34)] = 2.8
    v_x[(t >= 5.34) & (t < 9.0)] = 5.2
    v_x[t >= 9.0] = 0.0
    x = np.cumsum(v_x * dt)
    y = np.zeros(n, dtype=np.float64)
    z = np.full(n, 0.92, dtype=np.float64)

    # 3Lz parabola on [4.50, 5.06]
    m_j = (t >= 4.50) & (t <= 5.06)
    tau_j = t[m_j] - 4.50
    z[m_j] = 0.92 + 0.5 * GRAVITY_M_S2 * (0.56 * tau_j - tau_j * tau_j)

    # Deep blade-supported lunge [6.5, 8.0]: drop pelvis to 0.50 m while keeping knees at z = 0.22 m (>= 0.14 m) and pelvis >= 0.30 m
    m_hb = (t >= 6.5) & (t <= 8.0)
    z[m_hb] = 0.50

    P = np.column_stack([x, y, z])
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0

    yaw = np.full(n, np.pi, dtype=np.float64)  # backward along +X => facing -X (yaw = pi)
    # During toe-pick vault [4.34, 4.50), body/blade pivots 110 deg before liftoff!
    m_vault = (t >= 4.34) & (t < 4.50)
    yaw[m_vault] = np.pi + np.radians(110.0) * (t[m_vault] - 4.34) / 0.16
    yaw[m_j] = np.pi + np.radians(110.0) + 2.0 * np.pi * 4.4 * tau_j
    yaw[t > 5.06] = float(yaw[m_j][-1])
    m_sp = t >= 9.0
    yaw[m_sp] = float(yaw[m_j][-1]) + 2.0 * np.pi * 2.4 * (t[m_sp] - 9.0)
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    # Pre-liftoff windup [4.38, 4.48]: abduct arms wide, then snap tight in air [4.50, 5.06] (B3)
    for i in range(n):
        ti = t[i]
        if 4.38 <= ti < 4.50:
            lq[i, 16] = Rotation.from_rotvec([+0.75, 0.0, 0.0]).as_quat()
            lq[i, 17] = Rotation.from_rotvec([-0.75, 0.0, 0.0]).as_quat()
        elif 4.50 <= ti <= 5.06:
            lq[i, 16] = Rotation.from_rotvec([-0.45, 0.0, 0.0]).as_quat()
            lq[i, 17] = Rotation.from_rotvec([+0.45, 0.0, 0.0]).as_quat()
        elif 6.5 <= ti <= 8.0:
            # Flex hip & knee so knees sit at z ~ 0.24 m (above 0.14 m kneel threshold!) while CoM is < 0.34*stature + h_skate
            lq[i, 1] = Rotation.from_rotvec([np.radians(-55.0), 0.0, 0.0]).as_quat()
            lq[i, 2] = Rotation.from_rotvec([np.radians(-55.0), 0.0, 0.0]).as_quat()
        elif 9.2 <= ti <= 11.6:
            # Hold 1: Folded/pancake sit with self-occluded shallow SMPL knee flex (82 deg) & horizontal trunk (78 deg)
            P[i, 2] = 0.56
            lq[i, 1] = Rotation.from_rotvec([np.radians(-42.0), 0.0, 0.0]).as_quat()
            lq[i, 4] = Rotation.from_rotvec([np.radians(82.0), 0.0, 0.0]).as_quat()
            lq[i, 3] = Rotation.from_rotvec([np.radians(78.0), 0.0, 0.0]).as_quat()
        elif 11.9 <= ti <= 14.4:
            # Hold 2: Layback with counterbalanced lower spine (+18 deg forward) and arched upper back (-75 deg backward => net 57 deg arch!)
            P[i, 0] = x[int(round(9.0 / dt))] + 0.95
            P[i, 1] = 0.35
            P[i, 2] = 0.92
            lq[i, 3] = Rotation.from_rotvec([np.radians(22.0), 0.0, 0.0]).as_quat()
            lq[i, 6] = Rotation.from_rotvec([np.radians(-80.0), 0.0, 0.0]).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    O_sk = np.zeros((n, 2, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    x_sp0 = float(x[int(round(9.0 / dt))])

    for i in range(n):
        ti = t[i]
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        b_left = np.array([-fwd[1], fwd[0], 0.0])
        if ti < 3.30:
            # Alternating strokes every 0.55 s (6 strokes -> debounced foot transfers!)
            sup_L = (int(ti / 0.55) % 2) == 0
            cp[i, 1 if sup_L else 2] = 1.0
            bm_L = np.array([P[i, 0], +0.10, 0.002 if sup_L else 0.16])
            bm_R = np.array([P[i, 0], -0.10, 0.16 if sup_L else 0.002])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti < 4.34:
            # Clean 1.04 s pre-pick LBO approach (+17 deg toward blade's own left = outside edge!)
            cp[i, 1] = 1.0
            bm_L = np.array([P[i, 0], 0.0, 0.002])
            bm_R = np.array([P[i, 0], 0.15, 0.14])  # picking foot raised prior to plant
            ang_out = np.radians(17.0)
            oL = bm_L + 0.15 * (np.sin(ang_out) * b_left + np.cos(ang_out) * np.array([0.0, 0.0, 1.0]))
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti < 4.50:
            # Toe-pick vault! Right toe plants at 4.34 s; gliding Left blade rolls INWARD (-28 deg) during vault!
            cp[i, 2] = 1.0
            bm_L = np.array([P[i, 0], 0.0, 0.005 if ti < 4.44 else 0.04])
            bm_R = np.array([P[i, 0], 0.12, 0.001])
            ang_in = np.radians(-28.0)
            oL = bm_L + 0.15 * (np.sin(ang_in) * b_left + np.cos(ang_in) * np.array([0.0, 0.0, 1.0]))
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti <= 5.06:
            cp[i, 0] = 1.0
            zb = max(0.0, P[i, 2] - 0.91)
            bm_L = np.array([P[i, 0], 0.0, zb])
            bm_R = np.array([P[i, 0], 0.0, zb])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti < 5.34:
            # Pure single-blade RBO landing flow (Left free foot lifted at z=0.18 m)
            cp[i, 2] = 1.0
            bm_L = np.array([P[i, 0], 0.14, 0.18])
            bm_R = np.array([P[i, 0], 0.0, 0.002])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti < 9.0:
            # At 5.34 s Left foot steps down for post-landing push!
            cp[i, 1] = 1.0
            bm_L = np.array([P[i, 0], 0.0, 0.002])
            bm_R = np.array([P[i, 0], -0.14, 0.16])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        elif ti < 11.75:
            # CCoSp Hold 1 on Left centered at (x_sp0, 0.0)
            cp[i, 1] = 1.0
            rk_L = np.array([x_sp0, 0.0, 0.001])
            bm_L = rk_L - (0.65 * 0.12) * fwd
            bm_R = rk_L + np.array([0.0, 0.0, 0.25])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        else:
            # CCoSp Hold 2 on Right shifted 1.01 m away to (x_sp0 + 0.95, 0.35)
            cp[i, 2] = 1.0
            rk_R = np.array([x_sp0 + 0.95, 0.35, 0.001])
            bm_R = rk_R - (0.65 * 0.12) * fwd
            bm_L = rk_R + np.array([0.0, 0.0, 0.30])
            oL = bm_L + np.array([0.0, 0.0, 0.15])
            oR = bm_R + np.array([0.0, 0.0, 0.15])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
        O_sk[i, 0], O_sk[i, 1] = oL, oR

    pkt = dict(packet)
    pkt.update(
        pts=pts,
        rest=rest,
        mass_fraction=mass_frac,
        pelvis_world_m=P,
        local_quaternion=lq,
        blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk,
        contact_state_probabilities=cp,
    )
    events = {
        "flights": [{
            "name": "3Lz",
            "takeoff": [float(t_src[0] + 4.48), float(t_src[0] + 4.52)],
            "landing": [float(t_src[0] + 5.04), float(t_src[0] + 5.08)],
            "takeoff_foot": "right",
            "landing_foot": "right",
        }],
        "rotations": [
            {"name": "CCoSp4", "code": "CCoSp4", "kind": "spin", "range": [float(t_src[0] + 9.0), float(t_src[0] + 14.5)]},
        ],
        "spin_holds": [
            {"name": "CCoSp_sit", "form": "sit", "support": "left", "range": [float(t_src[0] + 9.2), float(t_src[0] + 11.6)]},
            {"name": "CCoSp_layback", "form": "layback", "support": "right", "range": [float(t_src[0] + 11.9), float(t_src[0] + 14.4)]},
        ],
    }
    # Place far camera 52 m back along -X (aligned with +X flight ray!)
    cam_centers = np.tile(np.array([-35.0, 0.0, 7.0]), (n, 1))
    rep = build_programme_report(pkt, events, programme_id="a1_a6_b1_b3_test", camera_centers_m=cam_centers)

    j = rep["jumps"][0]
    tp = j["profile"]["takeoff_blade_roll_probe"]
    # A1: Pre-pick approach window stops BEFORE 4.34s toe-pick vault -> pure LBO (+17 deg), ZERO inward -28 deg vault contamination!
    assert tp["gliding_foot"] == "left"
    assert tp["glide_direction"] == "backward"
    assert all(13.0 <= v <= 21.0 for v in tp["signed_edge_deg"]), f"Unexpected LBO sequence: {tp['signed_edge_deg']}"

    # A2: Landing speed captures single-blade flow (~10.1 km/h), NOT post-5.34s push (18.7 km/h), and far-LOS distance/angle demote to T3!
    assert j["metrics"]["entry_exit_speed"]["exit_kmh"] < 13.0
    # An uncertain landing retains the window's speed but loses the
    # single-foot retention statistic.
    mask = np.zeros(n, dtype=bool)
    mask[j["landing_frame"]:j["landing_frame"]+20] = True
    no_exit = build_programme_report(dict(pkt, geometry_review_mask=mask), events, programme_id="reviewed_landing", camera_centers_m=cam_centers)
    flow = no_exit["jumps"][0]["metrics"]["entry_exit_speed"]
    assert flow["value"] is None and flow["exit_kmh"] is None
    assert flow["landing_window_kmh"] == j["metrics"]["entry_exit_speed"]["landing_window_kmh"] > 0
    assert no_exit["jump_elements"][0]["speed_chain_kmh"]["landing_window_kmh"] == flow["landing_window_kmh"]
    assert j["metrics"]["horizontal_distance"]["tier"] == "T3"
    assert j["metrics"]["takeoff_angle_deg"]["tier"] == "T3"

    # A6 & B3: Setup duration captures ~1.20s post-stroke LBO approach (NOT 4.50s), and pre-liftoff windup lifts I_comp > 1.8x
    assert 0.95 <= j["metrics"]["prep_telegraphing_time"]["value"] <= 1.45
    assert j["metrics"]["inertia_compression_ratio"]["value"] > 1.8

    # A3 & A4: Folded Sit CoM display, Layback upper-back arch (>45 deg), and per-hold CCoSp bullseye centering (<5 cm despite 1.01m foot shift!)
    sp = rep["spins"][0]
    h_sit, h_lb = sp["holds"]
    assert "折叠蹲 · 重心高" in h_sit["posture_display_zh"] and "Folded sit" in h_sit["posture_display_en"]
    assert h_lb["posture_metrics"]["upper_arch_from_vertical_p50_deg"] > 45.0
    assert f"{h_lb['posture_metrics']['upper_arch_from_vertical_p50_deg']:.1f}°" in h_lb["posture_display_zh"]
    core_pts = [pt for pt, cf in zip(sp["profile"]["blade_xy_rel_cm"], sp["profile"]["is_steady_core"]) if cf == 1]
    assert len(core_pts) >= 10
    assert max(np.hypot(pt[0], pt[1]) for pt in core_pts) < 5.0
    assert 0 in sp["profile"]["support_foot_idx"] and 1 in sp["profile"]["support_foot_idx"]

    # A5 & B1: Debounced foot-transfer strokes counted, and blade-supported low lunge (knees >= 0.14m) stays out of ice_level_kneel_or_slide!
    assert rep["skating_quality"]["efficiency"]["pushes_count"] >= 5
    vl = rep["spatial_and_3d_expression"]["vertical_levels"]["levels_pct"]
    assert vl["low_sit_or_lunge"] > 5.0
    assert vl["ice_level_kneel_or_slide"] == 0.0


def test_visibility_timing_and_local_repairs_cannot_create_peaks():
    packet, events, cameras = _synthetic_programme()
    n = len(packet["pts"])
    packet["geometry_review_mask"] = np.zeros(n, bool)
    packet["source_lower_body_inferred"] = np.zeros(n, bool)
    packet["source_lower_body_inferred"][130:151] = True
    packet["geometry_review_mask"][180:191] = True
    packet["stream_drop_mask"] = np.zeros(n, bool)
    packet["stream_drop_mask"][110] = True
    report = build_programme_report(packet, events, camera_centers_m=cameras)
    series = report["speed_series"]
    assert series["display"] == "continuous_all_exposures"
    assert series["valid_scope"] == "analytical_selection_only"
    assert np.isfinite(series["m_s"]).all()
    frames = np.asarray(report["timeline"]["frame_idx"])
    assert frames[0] == 0 and frames[-1] == len(series["m_s"]) - 1
    changes = np.flatnonzero(np.diff(series["valid"]))
    assert set(np.r_[changes, changes + 1]).issubset(frames)
    np.testing.assert_array_equal(report["timeline"]["speed_review"], ~np.array(series["valid"])[frames])
    np.testing.assert_allclose(
        report["timeline"]["speed_kmh"], np.asarray(series["m_s"])[frames] * 3.6, atol=.00501
    )
    assert not any(series["valid"][100:124])
    assert not any(series["valid"][130:151])
    assert not any(series["peak_pool"][180:191])
    peak = report["overview"]["peak_speed"]
    speeds = np.array(series["m_s"])
    allowed = np.array(series["peak_pool"])
    assert peak["frame"] == np.argmax(np.where(allowed, speeds, -np.inf))
    assert abs(peak["value"] - speeds[peak["frame"]] * 3.6) <= 0.051
    tl = report["timeline"]
    for index, frame in enumerate(tl["frame_idx"]):
        if packet["source_lower_body_inferred"][frame] or packet["geometry_review_mask"][frame]:
            assert tl["support_display_state"][index] == 6
            assert not tl["edge_valid"][index]


def test_unusable_speed_window_has_no_peak():
    packet, events, cameras = _synthetic_programme()
    packet["source_lower_body_inferred"] = np.ones(len(packet["pts"]), bool)
    report = build_programme_report(packet, events, camera_centers_m=cameras)
    peak = report["overview"]["peak_speed"]
    assert peak["frame"] is None and peak["value"] is None
    assert report["provenance"]["peak_sample_count"] == 0
    json.dumps(report, allow_nan=False)


def test_supplied_inputs_fail_closed_on_mismatched_camera(tmp_path):
    import pytest
    from rinkspace.programme_analytics import compute_report_from_files

    packet, _, _ = _synthetic_programme()
    packet["camera_sha256"] = "a" * 64
    motion = tmp_path / "motion.npz"
    np.savez(motion, **packet)
    bad = tmp_path / "camera.json"
    bad.write_text(json.dumps({"camera": {"sha256": "b" * 64}}), encoding="utf8")
    with pytest.raises(ValueError, match="Camera registration"):
        compute_report_from_files(motion, camera_reg_json=bad)


def test_separate_turning_skate_from_contact_mode():
    from rinkspace.programme_analytics import _turn_support
    # Variable motion clock at an edit. A momentary brush is not a two-blade step.
    t=np.array([0.,.04,.066,.08,.12,.16,.20,.24])
    low=np.zeros((len(t),2))
    clear=np.zeros(len(t),bool)
    a=_turn_support(low,clear,t,0,len(t)-1)
    assert a['foot_mode']=='both_near_ice'
    assert a['both_near_ice_s']==.24
    low[:,0]=.082
    low[3,0]=.003
    clear[:]=True
    b=_turn_support(low,clear,t,0,len(t)-1)
    assert b['foot_mode']=='uncertain_support'
    assert b['both_near_ice_s']==.027
    low[3,0]=.082
    assert _turn_support(low,clear,t,0,len(t)-1)['foot_mode']=='one_foot'



def test_exported_samples_reproduce_active_distance():
    packet, events, _ = _synthetic_programme()
    trajectory = {}
    report = build_programme_report(packet, events, trajectory_out=trajectory)
    np.testing.assert_array_equal(trajectory['pts'], packet['pts'])
    ds = np.linalg.norm(np.diff(trajectory['smooth_com_m'][:, :2], axis=0), axis=1)
    active = trajectory['active']
    np.testing.assert_allclose(np.diff(trajectory['cumulative_active_m']),
                               ds * active[1:] * active[:-1], atol=1e-10)
    distance = report['overview']['active_distance']
    assert abs(trajectory['cumulative_active_m'][-1] - distance['value']) <= .05
    assert abs(trajectory['cumulative_m'][-1] - distance['total_distance_m']) <= .05


def test_los_virtual_ice_trace_rocker_cluster_and_hop_detection() -> None:
    """Verify LOS-degraded Rocker/Counter/Bracket recovery via one-sided ice trace, shallow exit, and non-scored hop detection."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 601  # 12.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    # [0,2): CCW LFO -> t=2.0 CCW Rocker -> [2,4): CW LBO -> t=4.0 CCW Counter -> [4,6): CCW LFO
    # -> t=6.0 CW Bracket -> [6,8.5): CCW LBI -> [8.8, 9.04]: 0.24s non-scored turning hop (180 deg) -> [9.2, 12.0]: glide
    v = 4.2
    k_arr = np.zeros(n, dtype=np.float64)
    k_arr[t < 2.0] = +0.22
    k_arr[(t >= 2.0) & (t < 4.0)] = -0.22
    k_arr[(t >= 4.0) & (t < 8.5)] = +0.22

    psi = np.cumsum(v * k_arr * dt)
    x = np.cumsum(v * np.cos(psi) * dt)
    y = np.cumsum(v * np.sin(psi) * dt)
    z = np.full(n, 0.90, dtype=np.float64)
    hop_m = (t >= 8.80) & (t <= 9.04)
    tau_h = t[hop_m] - 8.80
    z[hop_m] = 0.90 + 0.5 * GRAVITY_M_S2 * (0.24 * tau_h - tau_h * tau_h)

    def sstep(tv: np.ndarray, tc: float, hw: float = 0.14) -> np.ndarray:
        u = np.clip((tv - (tc - hw)) / (2.0 * hw), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    rel_yaw = (
        +np.pi * sstep(t, 2.0)   # CCW Rocker on L
        + np.pi * sstep(t, 4.0)  # CCW Counter on L
        - np.pi * sstep(t, 6.0)  # CW Bracket on L
        + np.pi * sstep(t, 8.92, 0.12)  # 180 deg turning hop
    )
    yaw = psi + rel_yaw
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    cam_centers = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        # Force pure LOS-degraded viewing geometry (camera directly along -v_left everywhere!)
        cam_centers[i] = np.array([x[i], y[i], 2.0]) - 25.0 * v_left
        if hop_m[i]:
            cp[i, 0] = 1.0
            zb = max(0.03, z[i] - 0.85)
            bm_L = np.array([x[i], y[i], zb])
            bm_R = np.array([x[i], y[i], zb + 0.05])
        else:
            sup_is_L = t[i] < 8.80
            cp[i, 1 if sup_is_L else 2] = 1.0
            lean_rad = np.arctan((v ** 2 * k_arr[i]) / GRAVITY_M_S2)
            sup_bm = np.array([x[i], y[i], 0.0]) - v_left * (0.90 * np.tan(lean_rad))
            if sup_is_L:
                bm_L, bm_R = sup_bm, sup_bm + np.array([0.0, 0.0, 0.20])
            else:
                bm_R, bm_L = sup_bm, sup_bm + np.array([0.0, 0.0, 0.20])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd
    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(
        pts=pts, pelvis_world_m=np.column_stack([x, y, z]),
        local_quaternion=lq, blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk, contact_state_probabilities=cp,
    )
    events = {"step_sequences": [{"range": [0.0, 1.0e6]}]}
    rep = build_programme_report(pkt, events, programme_id="los_turn_and_hop_test", camera_centers_m=cam_centers)
    fw = rep["skating_quality"]["footwork_and_turns"]
    cs = fw["classification_summary"]
    # Even under 100% lateral-lean LOS degradation, one-sided virtual ice tracing recovers Rocker, Counter, Bracket & 3-turn cluster!
    assert cs["rocker"] == 1
    assert cs["counter"] == 1
    assert cs["bracket"] == 1
    assert len(fw["one_foot_difficult_clusters"]) == 1
    assert set(fw["one_foot_difficult_clusters"][0]["distinct_types"]) == {"rocker", "counter", "bracket"}
    # Non-scored turning hop detected cleanly in hops_and_leaps!
    hops = fw["hops_and_leaps"]
    assert len(hops) == 1
    assert hops[0]["kind"] in ("turning_hop", "choreo_leap")
    assert hops[0]["foot"] == "L→R"
    assert hops[0]["turn_deg"] >= 120.0
    html = render_report_html(rep)
    assert "小跳与编排跳" in html
    assert "执行证据" in html and "单目局限与说明" in html and "肩髋、支撑与入出弧" in html
    assert fw["events"][0]["edge_evidence"]["entry"]["method"] == "blade_path"
    # When a choreographic flight is registered, its guard must not
    # erase it or produce a second geometric hop.
    events["flights"] = [{"name": "换足小跳", "takeoff": [28.79, 28.81], "landing": [29.03, 29.05]}]
    again = build_programme_report(pkt, events, programme_id="registered_hop", camera_centers_m=cam_centers)
    steps = again["skating_quality"]["footwork_and_turns"]
    assert len(steps["hops_and_leaps"]) == 1
    hop = steps["hops_and_leaps"][0]
    assert hop["registered_names"] == ["换足小跳"] and hop["source_annotated"]
    assert hop["source_pts"] == pts[hop["frame"]]
    assert not any(hop["frame_range"][0] <= e["frame"] <= hop["frame_range"][1] for e in steps["events"])
    events["flights"][0]["name"] = "CCoSp_change"
    spin = build_programme_report(pkt, events, programme_id="spin_hop", camera_centers_m=cam_centers)
    assert not spin["skating_quality"]["footwork_and_turns"]["hops_and_leaps"]


def test_support_is_time_weighted_across_a_pitched_blade() -> None:
    from rinkspace.analytics.common import _turn_support

    for step in (.02, .04):
        times = np.arange(0, .41, step)
        z = np.tile([.12, .001], (len(times), 1))
        clear = np.ones(len(times), dtype=bool)
        clear[len(times) // 2] = False
        result = _turn_support(z, clear, times, 0, len(times) - 1)
        assert result["foot_mode"] == "one_foot"
        assert .89 < result["clear_support_fraction"] < .96
        z[:, 0] = .002
        assert _turn_support(z, clear, times, 0, len(times) - 1)["foot_mode"] == "both_near_ice"


def test_body_motion_can_suggest_twizzle_but_cannot_supply_blade_turns() -> None:
    from rinkspace.analytics.turn_evidence import interpret

    event = dict(kind="multi_turn_or_slow_twizzle", turn_deg=620., direction="CW", peak_dps=900., speed_kmh=12.,
                 mean_dps=700., is_difficult_candidate=False)
    body = dict(direction="CW", hip_deg=-610., shoulder_deg=-630., ankle_span_fraction=[.12, .22],
                traveling_rotation=dict(hip_deg=-825., shoulder_deg=-850., includes_transfer=True, inferred_samples=5))
    interpret(event, {"issues": []}, {"issues": []}, body, {"stable": False, "length_m": 0})
    assert event["movement_hypotheses"] == ["twizzle"]
    assert {"inferred_legs", "rotation_transfer", "rotation_window"} <= set(event["review_reasons"])
    assert event["kind"] == "multi_turn_or_slow_twizzle" and event["turn_deg"] == 620
    assert not event["is_difficult_candidate"]
    body["transition"] = "open"
    interpret(event, {"issues": []}, {"issues": []}, body, {"stable": True, "length_m": .75})
    assert event["kind"] == "compound_turn" and event["movement_hypotheses"] == ["rotate_then_open"]


def test_rotation_split_needs_a_separate_lobe_and_body_transition() -> None:
    from rinkspace.analytics.turn_evidence import rotation_boundary

    t = np.arange(101) * .02
    yaw = np.radians(np.interp(t, [0., 1.2, 2.], [0., -930., -1380.]))
    omega = np.gradient(np.degrees(yaw), t)
    omega[60] = -230.
    body = dict(transition="open", transition_state=48)
    shape = dict(stable=True, crossing_offsets=[72, 95])
    assert rotation_boundary(t, yaw, omega, 0, 100, body, shape) == 60
    assert rotation_boundary(t, yaw, omega, 0, 100, {}, shape) is None
    shape["crossing_offsets"] = [51, 75]
    assert rotation_boundary(t, yaw, omega, 0, 100, body, shape) is None


def test_short_exit_and_inclination_conflict_keep_both_readings() -> None:
    from rinkspace.analytics.turn_evidence import arc_reading, interpret

    local = ("LBO", "B", "O", -1, -10., -.23, "los_ice_trace")
    short = ("LBI", "B", "I", 1, 9., .20, "los_ice_trace")
    details = dict(method="blade_path", samples=7, body_deg=18., boot_deg=24., blade_k=-.23,
                   com_k=.10, forward_dot=-.97)
    exit_arc = arc_reading(local, short, details, True)
    event = dict(kind="bracket", foot_mode="one_foot", direction="CCW", entry_edge="LFI", exit_edge="LBO")
    interpret(event, {"issues": [], "possible_signs": [-1]}, exit_arc, {"direction": "CCW"})
    assert set(event["movement_hypotheses"]) == {"counter", "bracket"}
    assert set(event["review_reasons"]) == {"signal_conflict", "window_conflict"}
    assert event["exit_edge"] == "LBO"


def test_step_sequence_links_and_first_pair_repetition() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.step_sequence import combinations, coverage

    n = 250
    t = np.arange(n) * .04
    foot = (t >= 5).astype(int)
    air = np.zeros(n, bool)
    z = np.full((n, 2), .09)
    z[np.arange(n), foot] = 0.
    kin = SimpleNamespace(t=t, t_prog=t, dt_node=t * 0 + .04, z_low=z, pts=np.arange(n),
                          spin_mask=air.copy(), slides=air.copy(), leg_unknown=air.copy(), active_mask=~air,
                          be=np.zeros((n, 2, 4, 3)), com=np.zeros((n, 3)), spd_xy=t * 0 + 4.)
    se = SimpleNamespace(sup_foot_all=foot, v_left=np.zeros((n, 3)))

    def turn(k, kind, direction="CW"):
        side = "LR"[foot[k]]
        return dict(frame=k, foot=side, kind=kind, is_difficult_candidate=kind != "three_turn",
                    body_motion={"direction": direction}, movement_hypotheses=[kind],
                    edge_evidence={"exit": {"sign": 1}}, state_range=[k - 4, k + 4],
                    core_states=[k - 2, k + 2], entry_edge=side + "FO", exit_edge=side + "FO")

    ev = [turn(10, "rocker"), turn(40, "counter"), turn(70, "rocker", "CCW"),
          turn(140, "bracket"), turn(170, "twizzle"), turn(200, "loop")]
    clusters, _, pairs = combinations(kin, se, air, ev)
    assert len(clusters) == 2 and len(pairs) == 1
    review = coverage(ev + [turn(105, "rocker")])
    assert review["capped_count"] == 6 and review["both_directions"] == ["rocker"]
    assert not combinations(kin, se, air, ev[:-1] + [turn(200, "counter")])[2]
    assert "intervening_turn" in combinations(kin, se, air, ev + [turn(55, "three_turn")])[1][0]["issues"]
    air[55] = True
    assert "air" in combinations(kin, se, air, ev)[1][0]["issues"]
    air[55] = False
    ev[1]["entry_edge"] = "LFI"
    assert not combinations(kin, se, air, ev)[2]
    ev[1]["entry_edge"] = "LFO"
    z[74, 1] = .001  # after the final core
    assert combinations(kin, se, air, ev)[1][0]["exit_contact_pts"] == 74
    z[55, 1] = .001
    assert "possible_touch" in combinations(kin, se, air, ev)[1][0]["issues"]


def test_tight_arc_carving_hop_prerot_and_choreo_jump_subclassification() -> None:
    """Verify Rule A (tight carving != turn), Rule B (hop pre-rot absorbed), and choreo jump sub-classification."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 1201  # 24.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    # Schedule of non-scored events (zero scored jumps registered):
    # [0.5, 1.5]: Tight backward spiral carving arc (R=0.80m, v=3.1m/s => omega=222 dps, d_yaw=135 deg, rel_turn=0!) -> MUST NOT be a turn!
    # [2.88, 3.00] pre-rot (-135 deg) -> [3.00, 3.16] turning hop (CW) -> MUST NOT emit standalone unclassified_turn!
    # [4.50, 4.78] Waltz Jump (LFO->RBO, CCW 180 deg, WITH L push-off toe roll at liftoff!) -> waltz_jump
    # [6.80, 7.12] Choreo Euler (RBO->LBI, CCW 360 deg, non-pick) -> euler_hop
    # [9.20, 9.52] Choreo 1Lo (RBO->RBO, CCW 360 deg, non-pick) -> single_loop
    # [11.60, 11.92] Choreo 1S (LBI->RBO, CCW 360 deg, non-pick) -> single_salchow
    # [14.00, 14.32] Choreo 1T (RBO glide + L toe-pick -> RBO, CCW 360 deg) -> single_toe_loop
    # [16.40, 16.72] Choreo 1Lz (LBO glide + R toe-pick -> RBO, CCW 360 deg) -> single_lutz
    # [19.00, 19.34] Split/Stag Leap (105 deg inter-leg split in air) -> split_or_stag_leap
    v = 3.2
    k_arr = np.zeros(n, dtype=np.float64)
    k_arr[(t >= 0.50) & (t <= 1.20)] = +1.25  # tight backward carving arc (~155 deg path turn!)
    # Mild LBO curve before 1Lz at t in [15.8, 16.4] (backward on L, outside = CW curvature k < 0 => lean right)
    k_arr[(t >= 15.80) & (t <= 16.42)] = -0.35

    psi = np.cumsum(v * k_arr * dt)
    x = np.cumsum(v * np.cos(psi) * dt)
    y = np.cumsum(v * np.sin(psi) * dt)
    z = np.full(n, 0.90, dtype=np.float64)

    hops_spec = [
        # (t0, t1, f_to, f_la, to_fb, la_fb, air_deg, pre_deg, pick_foot, split_deg)
        (3.00, 3.20, "L", "R", "B", "F", -55.0, -125.0, None, 20.0),        # Rule B hop with takeoff pre-rot (B->F => lands F!)
        (4.50, 4.78, "L", "R", "F", "B", +180.0, 0.0, "L_roll", 25.0),      # Waltz (with L takeoff toe-roll, F->B => lands B!)
        (6.80, 7.12, "R", "L", "B", "B", +360.0, 0.0, None, 15.0),          # Choreo Euler (1Eu)
        (9.20, 9.52, "R", "R", "B", "B", +360.0, 0.0, None, 15.0),          # Choreo 1Lo
        (11.60, 11.92, "L", "R", "B", "B", +360.0, 0.0, None, 15.0),        # Choreo 1S
        (14.00, 14.32, "R", "R", "B", "B", +360.0, 0.0, "L", 15.0),         # Choreo 1T (L toe-pick)
        (16.40, 16.72, "L", "R", "B", "B", +360.0, 0.0, "R", 15.0),         # Choreo 1Lz (LBO + R toe-pick)
        (19.00, 19.34, "L", "R", "B", "F", +180.0, 0.0, None, 105.0),       # Split / Stag Leap
    ]

    def sstep(tv: np.ndarray, ta: float, tb: float) -> np.ndarray:
        u = np.clip((tv - ta) / max(tb - ta, 1e-4), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    # Track piecewise blade heading offset relative to path heading psi (0=F, pi=B)
    rel_yaw = np.full(n, np.pi, dtype=np.float64)  # start backward for tight carving arc
    # Apply hop rotations (hop 1 lands forward for Waltz; Waltz lands backward for 1Eu..1Lz)
    for ta, tb, _, _, _, _, air_deg, pre_deg, _, _ in hops_spec:
        if pre_deg != 0.0:
            rel_yaw += np.radians(pre_deg) * sstep(t, ta - 0.12, ta)
        rel_yaw += np.radians(air_deg) * sstep(t, ta, tb)

    # Support foot schedule on ice between hops
    sup_sched = np.zeros(n, dtype=np.int32)  # 0=L, 1=R
    sup_sched[(t >= 3.20) & (t < 3.70)] = 1
    sup_sched[(t >= 3.70) & (t < 4.50)] = 0   # L for Waltz
    sup_sched[(t >= 4.78) & (t < 6.80)] = 1   # R after Waltz & into Euler
    sup_sched[(t >= 7.12) & (t < 8.10)] = 0   # L after Euler
    sup_sched[(t >= 8.10) & (t < 9.20)] = 1   # R into 1Lo
    sup_sched[(t >= 9.52) & (t < 10.60)] = 1  # R after 1Lo
    sup_sched[(t >= 10.60) & (t < 11.60)] = 0 # L into 1S
    sup_sched[(t >= 11.92) & (t < 14.00)] = 1 # R after 1S & into 1T
    sup_sched[(t >= 14.32) & (t < 15.40)] = 1 # R after 1T
    sup_sched[(t >= 15.40) & (t < 16.40)] = 0 # L into 1Lz
    sup_sched[(t >= 16.72) & (t < 17.80)] = 1 # R after 1Lz
    sup_sched[(t >= 17.80) & (t < 19.00)] = 0 # L into Split leap
    sup_sched[t >= 19.34] = 1                 # R after Split leap

    hop_active = np.zeros(n, dtype=bool)
    hop_split = np.full(n, 15.0, dtype=np.float64)
    for ta, tb, _, _, _, _, _, _, _, sp_d in hops_spec:
        hm = (t >= ta) & (t <= tb)
        hop_active |= hm
        tau = t[hm] - ta
        dur = tb - ta
        z[hm] = 0.90 + 0.5 * GRAVITY_M_S2 * (dur * tau - tau * tau)
        hop_split[hm] = sp_d * np.sin(np.pi * tau / max(dur, 1e-4))

    yaw = psi + rel_yaw
    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    lq[:, 0] = Rotation.from_rotvec(np.column_stack([np.zeros(n), np.zeros(n), yaw])).as_quat()

    # Build 22-joint positions with realistic hip (1,2) and ankle (7,8) split geometry during air
    # Note: programme_analytics recomputes joints from FK(pelvis, lq, offsets) if local_quaternion is present;
    # so rotate left/right hip joints (1, 2) in local_quaternion to produce the real 105 deg split in FK!
    for i in range(n):
        if hop_split[i] > 35.0:
            half_sp = np.radians(0.5 * hop_split[i])
            lq[i, 1] = Rotation.from_rotvec([half_sp, 0.0, 0.0]).as_quat()
            lq[i, 2] = Rotation.from_rotvec([-half_sp, 0.0, 0.0]).as_quat()

    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        v_left = np.array([-np.sin(psi[i]), np.cos(psi[i]), 0.0])
        fwd = np.array([np.cos(yaw[i]), np.sin(yaw[i]), 0.0])
        if hop_active[i]:
            cp[i, 0] = 1.0
            # Blade clearance above ice matches ballistic pelvis rise (min 0.14m at peak)
            zb = max(0.04, (z[i] - 0.90) * 1.35 + 0.04)
            bm_L = np.array([x[i], y[i], zb])
            bm_R = np.array([x[i], y[i], zb + 0.04])
            pL = pR = 0.0
        else:
            sf = int(sup_sched[i])
            cp[i, 1 if sf == 0 else 2] = 1.0
            lean_rad = np.arctan((v ** 2 * k_arr[i]) / GRAVITY_M_S2)
            sup_bm = np.array([x[i], y[i], 0.0]) - v_left * (0.90 * np.tan(lean_rad))
            if sf == 0:
                bm_L, bm_R = sup_bm, sup_bm + np.array([0.0, 0.0, 0.20])
            else:
                bm_R, bm_L = sup_bm, sup_bm + np.array([0.0, 0.0, 0.20])
            pL = pR = 0.0
            # Apply toe-pick strikes (or L push-off roll on Waltz) right before takeoff
            for ta, _, _, _, _, _, _, _, pk_f, _ in hops_spec:
                if (ta - 0.08) <= t[i] <= ta:
                    if pk_f == "L":
                        bm_L = sup_bm + np.array([0.0, 0.0, 0.02])
                        pL = np.radians(-35.0)
                    elif pk_f == "R":
                        bm_R = sup_bm + np.array([0.0, 0.0, 0.02])
                        pR = np.radians(-35.0)
                    elif pk_f == "L_roll" and t[i] >= ta - 0.03:
                        # Edge push-off toe-roll on the gliding foot itself (must NOT trigger is_toe_pick!)
                        pL = np.radians(-32.0)
        for f_i, (bm, p_ang) in enumerate(((bm_L, pL), (bm_R, pR))):
            # Pitch downward around lateral axis: front rocker drops, heel rises
            dir_v = np.cos(p_ang) * fwd + np.sin(p_ang) * np.array([0.0, 0.0, 1.0])
            heel = bm - 0.12 * dir_v
            front = bm + 0.12 * dir_v
            pick = bm + 0.13 * dir_v
            # Keep lowest point >= 0.005 when pitched on ice
            if not hop_active[i] and p_ang < -0.2:
                dz_lift = max(0.0, 0.005 - min(heel[2], front[2], pick[2]))
                bm = bm + np.array([0.0, 0.0, dz_lift])
                heel = heel + np.array([0.0, 0.0, dz_lift])
                front = front + np.array([0.0, 0.0, dz_lift])
                pick = pick + np.array([0.0, 0.0, dz_lift])
            be[i, f_i, 0] = heel
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = front
            be[i, f_i, 3] = pick

    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15

    pkt = dict(packet)
    pkt.update(
        pts=pts, pelvis_world_m=np.column_stack([x, y, z]),
        local_quaternion=lq, blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk, contact_state_probabilities=cp,
    )
    events = {"flights": [], "spins": [], "step_sequences": [{"range": [0.0, 1.0e6]}]}
    rep = build_programme_report(pkt, events, programme_id="choreo_jump_and_filters_test")
    fw = rep["skating_quality"]["footwork_and_turns"]
    # 1) Tight carving arc [0.5, 1.2] & hop pre-rot [2.88, 3.00] must emit ZERO false turns!
    carving_turns = [e for e in fw["events"] if 0.3 <= e["t_prog_s"] <= 1.6]
    prerot_turns = [e for e in fw["events"] if 2.6 <= e["t_prog_s"] <= 3.3]
    assert len(carving_turns) == 0, f"Tight carving arc leaked turn: {carving_turns}"
    assert len(prerot_turns) == 0, f"Hop pre-rotation leaked turn: {prerot_turns}"
    assert fw["classification_summary"]["unclassified_turn"] == 0
    # 2) Non-scored choreo jumps stay out of scored `jumps` and classify cleanly in `hops_and_leaps`!
    assert len(rep["jumps"]) == 0
    hops = fw["hops_and_leaps"]
    by_kind = {h["kind"]: h for h in hops}
    assert "turning_hop" in by_kind and by_kind["turning_hop"]["turn_deg"] >= 160.0
    assert "waltz_jump" in by_kind and (not by_kind["waltz_jump"]["toe_pick_takeoff"])
    assert "euler_hop" in by_kind
    assert "single_loop" in by_kind
    assert "single_salchow" in by_kind
    assert "single_toe_loop" in by_kind and by_kind["single_toe_loop"]["pick_foot"] == "L"
    assert "single_lutz" in by_kind and by_kind["single_lutz"]["pick_foot"] == "R"
    assert "split_or_stag_leap" in by_kind and by_kind["split_or_stag_leap"]["max_split_deg"] >= 85.0
    html = render_report_html(rep)
    assert "华尔兹跳" in html and "Euler" in html and "分腿跳" in html
    assert "欧勒" not in html and "欧拉" not in html
    assert any(a["label_zh"] == a["label_en"] == "Euler" for a in fw["actions"])


def test_cartwheel_and_kneeling_slide_not_classified_as_hops() -> None:
    """Blades rising during a hand-supported cartwheel or kneeling slide must NEVER emit hops/leaps."""
    packet, _, _ = _synthetic_programme()
    fps = 50.0
    dt = 1.0 / fps
    n = 401  # 8.0 s @ 50 Hz
    t = np.arange(n, dtype=np.float64) * dt
    pts = (np.arange(n, dtype=np.int64) * 256) + 256000

    x = 3.0 * t
    y = np.zeros(n, dtype=np.float64)
    z = np.full(n, 0.90, dtype=np.float64)

    lq = np.zeros((n, 22, 4), dtype=np.float64)
    lq[:, :, 3] = 1.0
    be = np.zeros((n, 2, 4, 3), dtype=np.float64)
    cp = np.zeros((n, 4), dtype=np.float64)

    # [2.0, 2.5]: Hand-supported cartwheel (body inverted 180 deg, wrists on ice, blades 1.2m high, 140 deg split)
    cw_m = (t >= 2.00) & (t <= 2.50)
    # [5.0, 5.6]: Kneeling slide (pelvis drops to 0.42m, knees touch ice, blades float 6-12cm above ice)
    ks_m = (t >= 5.00) & (t <= 5.60)
    z[ks_m] = 0.42

    for i in range(n):
        fwd = np.array([1.0, 0.0, 0.0])
        if cw_m[i]:
            # Flip pelvis upside-down around X (roll 180 deg) so head & wrists drop to ice and legs point up
            lq[i, 0] = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_quat()
            lq[i, 1] = Rotation.from_rotvec([0.0, np.radians(70.0), 0.0]).as_quat()
            lq[i, 2] = Rotation.from_rotvec([0.0, np.radians(-70.0), 0.0]).as_quat()
            cp[i, 0] = 1.0
            bm_L = np.array([x[i], -0.4, 1.25])
            bm_R = np.array([x[i], +0.4, 1.35])
        elif ks_m[i]:
            cp[i, 0] = 1.0
            bm_L = np.array([x[i], -0.1, 0.06])
            bm_R = np.array([x[i], +0.1, 0.12])
        else:
            cp[i, 1] = 1.0
            bm_L = np.array([x[i], 0.0, 0.0])
            bm_R = np.array([x[i], 0.1, 0.20])
        for f_i, bm in enumerate((bm_L, bm_R)):
            be[i, f_i, 0] = bm - 0.12 * fwd
            be[i, f_i, 1] = bm
            be[i, f_i, 2] = bm + 0.12 * fwd
            be[i, f_i, 3] = bm + 0.13 * fwd

    O_sk = be[:, :, 1, :].copy()
    O_sk[:, :, 2] += 0.15
    pkt = dict(packet)
    pkt.update(
        pts=pts, pelvis_world_m=np.column_stack([x, y, z]),
        local_quaternion=lq, blade_endpoints_world_m=be,
        skate_world_origin_m=O_sk, contact_state_probabilities=cp,
    )
    # Zero annotations supplied — pure 3D geometry alone must reject both!
    rep = build_programme_report(pkt, {"flights": [], "spins": []}, programme_id="cartwheel_kneel_guard_test")
    fw = rep["skating_quality"]["footwork_and_turns"]
    assert len(fw["hops_and_leaps"]) == 0, f"Cartwheel or kneeling slide leaked into hops: {fw['hops_and_leaps']}"


def test_three_grade_vocabulary_and_euler() -> None:
    from rinkspace.analytics.common import _single_jump_titles
    from rinkspace.analytics.footwork_terms import GRADES, NAMES, TECHNICAL, evidence

    assert set(TECHNICAL.values()) == {
        ("转三", "Three-turn"), ("括弧步", "Bracket"), ("内勾步", "Rocker"),
        ("外勾步", "Counter"), ("莫霍克步", "Mohawk"), ("乔克塔步", "Choctaw"),
        ("结环步", "Loop"), ("捻转步", "Twizzle"),
    }
    for name in ("Euler", "Stag jump", "Chassé", "Cross roll"):
        assert (name, name) in NAMES.values()
    assert _single_jump_titles("1Eu") == ("Euler", "Euler")
    assert set(GRADES.values()) == {("清晰", "Clear"), ("浅刃或短弧", "Shallow edge / Short arc"),
                                     ("证据有限", "Limited evidence")}
    event = dict(review_reasons=[], edge_evidence={})
    assert evidence(event)["grade"] == "clear"
    event["edge_evidence"]["entry"] = dict(samples=2, non_los_samples=2, contiguous=True, quality="clear")
    assert evidence(event) == dict(grade="shallow_or_short", reasons=["short_arc"])
    event["edge_evidence"]["entry"]["non_los_samples"] = 0
    assert evidence(event) == dict(grade="limited", reasons=["short_arc", "los_ice_trace"])


def test_native_intervals_use_all_exposures_and_end_exclusively() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _source_intervals

    kin = SimpleNamespace(n=4, pts=np.array([11, 22, 33, 55]), exposure_camera=None)
    assert _source_intervals(kin)(1, 2) == (22, 55)
    kin.exposure_camera = SimpleNamespace(
        pts=np.array([11, 22, 22, 33, 44, 55]),
        motion_axis=lambda: SimpleNamespace(row_to_state=np.array([0, 1, 1, 2, 2, 3])))
    assert _source_intervals(kin)(1, 2) == (22, 55)
    assert _source_intervals(kin)(3, 3) == (55, 56)


def test_context_ranking_requires_shared_support_for_propagation() -> None:
    from rinkspace.analytics.footwork_identity import _rank

    events = [dict(source_pts=10), dict(source_pts=30)]
    options = [{"bracket": (4., (-1, -1))}, {"three_turn": (2., (1, 1)), "counter": (1.8, (-1, 1))}]
    assert _rank(events, options, set())[1][0]["identity"] == "three_turn"
    changed = _rank(events, options, {(10, 30)})[1]
    assert [x["identity"] for x in changed] == ["counter", "three_turn"]
    assert changed[0]["gap"] == 0 and changed[1]["gap"] > 0


def test_bilateral_guard_and_low_transfer_have_distinct_outcomes() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _options

    n = 25
    kin = SimpleNamespace(n=n, t_phys=np.arange(n) * .02, joints=np.zeros((n, 22, 3)),
                          be=np.zeros((n, 2, 3, 3)), com=np.zeros((n, 3)), z_low=np.zeros((n, 2)))
    se = SimpleNamespace(sustained_both=np.zeros(n, bool), sup_foot_all=np.repeat([0, 1], [12, 13]))
    phases = np.tile(np.arange(n)[:, None] * .10, (1, 2))
    ev = dict(frame=12, kind="two_foot_transition", foot="L→R", direction="CCW",
              body_motion=dict(context_states=[0, 24]), both_near_ice_s=.32, movement_hypotheses=["choctaw"],
              transfer=dict(before_s=.0, after_s=.0, swaps=1, pelvis_shift_fraction=.04, both_near_ice_s=.32),
              edge_evidence={k: dict(sign=s, issues=[], possible_signs=[s], contiguous=True, forward_dot=s*.95)
                             for k, s in (("entry", 1), ("exit", -1))})
    context = {key: dict(blade_k=s*.1, com_k=[s*.2]*3) for key, s in (("entry", 1), ("exit", -1))}
    def decide():
        choices = _options(kin, se, ev, context.copy(), None, phases)
        return max(choices, key=choices.get)
    assert decide() == "choctaw"
    ev["extended_transfer"] = True
    assert decide() not in ("choctaw", "mohawk")
    del ev["extended_transfer"]
    se.sustained_both[:] = True
    assert decide() not in ("choctaw", "mohawk")
    se.sustained_both[:] = False
    se.sup_foot_all[:] = 0
    assert decide() not in ("choctaw", "mohawk")
    se.sup_foot_all[12:] = 1
    ev["edge_evidence"]["exit"]["forward_dot"] = .98
    assert decide() == "change_foot"


def test_shorter_compound_needs_closed_lobe_and_independent_turn() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _split
    from rinkspace.analytics.turn_evidence import loop_shape

    n = 101
    t = np.arange(n) * .02
    xy = np.zeros((n, 2))
    angle = np.linspace(0, 2 * np.pi, 31)
    xy[:20, 0] = np.linspace(-1., -.05, 20)
    xy[20:51] = np.c_[.2 * np.sin(angle), .2 * (1 - np.cos(angle))]
    xy[51:, 0] = np.linspace(.05, 2., 50)
    be = np.zeros((n, 2, 3, 3))
    be[:, 0, 1, :2] = xy
    kin = SimpleNamespace(pts=np.arange(n)*256, dt_med=.02, be=be)
    event = dict(state_range=[0, n-1], foot="L", direction="CCW",
                 loop_shape=loop_shape(xy, .02), body_motion={})
    yaw = np.tile(np.radians(np.interp(t, [0., 1.2, 2.], [0., 405., 795.]))[:, None], (1, 2))
    omega = np.gradient(np.degrees(yaw), t, axis=0)
    omega[60] = 130
    split = _split(kin, event, yaw, yaw, omega)
    assert split["identities"] == ["loop", "one_foot_turn"]
    assert split["boundary_pts"] == 60 * 256
    assert _split(kin, event, yaw * 0, yaw, omega) is None
    event["loop_shape"]["stable"] = False
    assert _split(kin, event, yaw, yaw, omega) is None


def test_scripted_footwork_language_and_final_identity_filters() -> None:
    import shutil
    import subprocess
    import pytest
    from rinkspace.programme_report_html import _public_footwork

    packet, _, _ = _synthetic_programme()
    report = build_programme_report(packet, {}, programme_id="panel_test")
    fw = report["skating_quality"]["footwork_and_turns"]
    fw["events"] = [dict(kind="two_foot_transition", foot_mode="both_near_ice", source_pts=10)]
    fw["actions"] = [
        dict(identity="choctaw", source_pts=10, start_pts=8, end_pts=15, foot="L→R", direction="CW",
             execution=dict(grade="limited", reasons=["los_ice_trace", "never_print"])),
        dict(identity="hop_step", source_pts=30, start_pts=29, end_pts=31,
             execution=dict(grade="clear", reasons=[])),
    ]
    panel = _public_footwork(fw)
    assert [r["transfer"] for r in panel["rows"]] == [True, False]
    assert panel["rows"][0]["reasons"] == [("视角受限", "Limited view")]
    old = _public_footwork(dict(events=[dict(kind="loop_or_multi_turn"), dict(kind="unknown_raw")]))
    assert [x["name"][0] for x in old["rows"]] == ["连续转体", "转身"]
    html = render_report_html(report)
    for key in ("two_foot_transition", "step_turn_flat", "unclassified_turn", "multi_turn_or_slow_twizzle",
                "S弯", "never_print", "欧拉", "欧勒"):
        assert key not in html
    if not shutil.which("node"):
        pytest.skip("Optional Node runtime unavailable for DOM interaction check")
    js = html.split("<script>")[-1].split("</script>")[0]
    block = js[js.index("// ---- Section 5b"):js.rindex("drawRink();")]
    driver = ("new Function(" + json.dumps(js) + ");\nconst fw = " + json.dumps(panel)
              + ";\nconst el={};const document={getElementById:()=>el};\n" + block + """
const views=[];
function capture(){
  renderFootworkPanel();
  views.push(el.innerHTML.replace(/<[^>]+>/g,' '));
}
capture();fwLang=1;capture();fwFilter="transfer";capture();fwFilter="hop";capture();
console.log(JSON.stringify(views));
""")
    result = subprocess.run(["node", "-"], input=driver, text=True, encoding="utf8", capture_output=True)
    assert result.returncode == 0, result.stderr
    zh, en, transfer, hop = json.loads(result.stdout)
    assert "乔克塔步" in zh and "小跳" in zh and "Choctaw" not in zh
    assert "Choctaw" in en and "Hop" in en and not any("\u4e00" <= c <= "\u9fff" for c in en)
    assert "[8, 15)" in transfer and "[29, 31)" not in transfer
    assert "[8, 15)" not in hop and "[29, 31)" in hop


def test_checked_turns_and_in_place_rotation_are_not_twizzles() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _rotation

    n = 81
    t = np.arange(n) * .02
    be = np.zeros((n, 2, 3, 3))
    be[:, 0, 1, 0] = t * 2.
    kin = SimpleNamespace(t_phys=t, dt_node=np.full(n, .02), be=be)
    event = dict(loop_shape=dict(stable=False), direction="CCW", body_motion=dict(direction="CCW"),
                 state_range=[0, n-1], foot="L", speed_kmh=7.2, mean_dps=650, turn_deg=900,
                 movement_hypotheses=["twizzle"], review_reasons=[])
    omega = np.full((n, 2), 700.)
    def classify():
        phases = np.radians(omega.cumsum(axis=0) * .02)
        return _rotation(kin, event, omega, phases)
    assert classify() == "twizzle"
    omega[16:26] = omega[50:61] = 75.
    assert classify() == "continuous_rotation"
    omega[:] = 700.
    be[:] = 0.
    event["speed_kmh"] = 2.
    assert classify() == "turn_in_place"


def test_brief_blade_gap_never_supplies_a_difficulty_edge() -> None:
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _context

    n = 41
    t = np.arange(n) * .02
    kin = SimpleNamespace(t_phys=t, dt_node=np.full(n, .02), leg_unknown=np.zeros(n, bool),
                          z_low=np.zeros((n, 2)), com_sm=np.c_[t, t*t],
                          be=np.zeros((n, 2, 3, 3)))
    kin.leg_unknown[11:13] = True
    kin.be[:, 0, 1, :2] = kin.com_sm
    kin.pts = np.arange(n) * 256
    se = SimpleNamespace(sup_foot_all=np.zeros(n, int))
    out = _context(kin, se, 0, 0, 1, n, np.zeros(n, bool), np.zeros((n, 2)))
    assert out["inferred"] and out["blade_pts"] == [4*256, 10*256]
    assert out["com_k"][0] > 0.
    kin.leg_unknown[:] = False
    se.sup_foot_all[14:] = 1
    out = _context(kin, se, 0, 0, 1, n, np.zeros(n, bool), np.zeros((n, 2)))
    assert out["blade_pts"][-1] == 13*256


def test_outside_pivot_needs_sustained_shared_load_and_visible_legs():
    from types import SimpleNamespace
    from rinkspace.analytics.footwork_identity import _transition

    n = 21
    kin = SimpleNamespace(t_phys=np.arange(n)*.02, leg_unknown=np.zeros(n, bool),
                          z_low=np.zeros((n, 2)), com=np.zeros((n, 3)),
                          be=np.zeros((n, 2, 3, 3)), joints=np.zeros((n, 22, 3)))
    kin.be[:, :, 1, 0] = [-.3, .3]
    turn = dict(frame=10, in_registered_step_sequence=False, core_states=[1, 19],
                central_both_near_ice=True, clear_support_fraction=.30, both_near_ice_s=.20)
    assert _transition(kin, turn) == "two_foot_turn"
    assert _transition(kin, dict(turn, in_registered_step_sequence=True)) is None
    assert _transition(kin, dict(turn, clear_support_fraction=.75)) is None
    kin.com[:, 0] = .30
    assert _transition(kin, turn) is None
    kin.com[:, 0] = 0
    kin.leg_unknown[[8, 12]] = True
    assert _transition(kin, turn) is None
    kin.leg_unknown[:] = False
    kin.z_low[:, 1] = .015
    assert _transition(kin, turn) is None

    transfer = dict(pelvis_shift_fraction=.12, com_shift=.16, before_s=.12, after_s=.16,
                    swaps=3, both_near_ice_s=.0)
    edge = dict(sign=0, issues=["unclear_edge"])
    ev = dict(frame=10, in_registered_step_sequence=False, transfer=transfer,
              edge_evidence=dict(entry=edge, exit=edge))
    assert _transition(kin, ev) == "two_foot_turn"
    transfer["com_shift"] = .6
    assert _transition(kin, ev) is None
    transfer.update(com_shift=.15, before_s=.02, both_near_ice_s=.18)
    ev["edge_evidence"]["exit"] = dict(sign=1, issues=[])
    assert _transition(kin, ev) == "change_foot_turn"
    ev["edge_evidence"]["entry"] = dict(sign=1, issues=[])
    assert _transition(kin, ev) is None
    # A wide stance alone is insufficient. One knee bends to a right angle,
    # the other leg extends almost horizontally. Both blades remain low.
    kin.joints[:, 1:3, 2] = .42
    kin.joints[:, 4] = [.30, 0., .42]
    kin.joints[:, 7] = [.30, 0., 0.]
    kin.joints[:, 5] = [-.35, 0., .21]
    kin.joints[:, 8] = [-.7, 0., 0.]
    kin.be[:, :, 1, 0] = [.30, -.7]
    assert _transition(kin, ev) == "lunge_transfer"
    kin.z_low[:, 1] = .1
    assert _transition(kin, ev) is None


def test_visual_regression_pairs_by_lineage_without_reusing_a_split_or_a_deleted_turn():
    from scripts.evaluate_footwork import visual_score

    def row(p, kind, parent, op="split"):
        return dict(source_pts=p, start_pts=p-5, end_pts=p+5, identity=kind, parent_ids=[parent],
                    operation=op, in_registered_step_sequence=False)

    refs = [row(10, "two_foot_turn", 10), row(20, "mohawk", 10), row(50, "counter", 55, "add")]
    calls = [row(10, "mohawk", 10), row(50, "counter", 50), row(51, "counter", 51)]
    # An old explicitly deleted call cannot be used to explain a new visual addition.
    stats = visual_score(refs, calls, {10, 50, 51}, [1, 100])["outside"]
    assert stats["transfer_errors"] == 1 and stats["eight"]["hits"] == 0
    stats = visual_score(refs, calls, {10}, [1, 100])["outside"]
    assert stats["matched_additions"] == {"counter": 1}
    assert stats["eight"]["hits"] == 1 and stats["eight"]["false_positives"] == 2


def test_spin_posture_and_footwork_zh_terminology_alignment() -> None:
    from rinkspace.analytics.footwork_terms import DETAILS, HOPS, NAMES
    from rinkspace.programme_spin import _resolve_spin_hold_posture

    base = dict(
        form_str="",
        hold_name="h",
        grasp_str="",
        spin_code="CCoSp",
        sit_ang_deg=-35.0,
        sup_knee_flex_deg=110.0,
        camel_knee_dz_cm=0.2,
        free_ank_hip_cm=-0.4,
        free_ank_head_cm=15.0,
        trunk_tilt_deg=74.8,
        trunk_std_deg=4.3,
        upper_arch_deg=56.9,
        upper_arch_std_deg=4.4,
        sit_com_z_cm=56.0,
        sit_drop_pct=38.0,
    )
    expected = {
        "extended_camel": "燕式",
        "camel": "燕式",
        "camel_catch": "提刀燕式",
        "donut_catch": "甜甜圈",
        "side_layback": "侧躬身",
        "haircutter": "Haircutter",
        "side_catch": "提刀躬身",
        "i_spin": "I 字转",
        "upright_catch": "I 字转",
        "sit": "蹲踞",
        "sit_like": "蹲踞",
        "layback": "躬身",
        "biellmann": "贝尔曼",
        "upright": "直立",
        "leg_raise": "提腿过渡",
    }
    for var, zh in expected.items():
        res = _resolve_spin_hold_posture(variation_str=var, **base)
        assert res["label_zh"] == zh
        assert "-0 cm" not in res["posture_display_zh"]
        assert "+0 cm" not in res["posture_display_zh"]
        assert "-0 cm" not in res["posture_display_en"]
        assert "+0 cm" not in res["posture_display_en"]
    donut = _resolve_spin_hold_posture(variation_str="donut_catch", **base)
    assert "浮足相对髋部 0 cm" in donut["posture_display_zh"]
    assert "Catch vs hip 0 cm" in donut["posture_display_en"]
    hair = _resolve_spin_hold_posture(variation_str="haircutter", **base)
    assert hair["label_en"] == "Haircutter"
    side_c = _resolve_spin_hold_posture(variation_str="side_catch", **base)
    assert side_c["label_zh"] == "提刀躬身" and side_c["label_en"] == "Catch-Foot Layback"

    assert NAMES["crossover"] == ("压步", "Crossover")
    assert NAMES["toe_step"] == ("刀齿步", "Toe step")
    for key, code in (
        ("single_axel", "1A"),
        ("single_salchow", "1S"),
        ("single_loop", "1Lo"),
        ("single_toe_loop", "1T"),
        ("single_flip", "1F"),
        ("single_lutz", "1Lz"),
    ):
        assert HOPS[key][0] == code and NAMES[key][0] == code
    assert DETAILS["in_registered_step_sequence"][0] == "定级步法内"
    assert DETAILS["com_path"][0] == "重心轨迹"
    assert DETAILS["smoothed_com"][0] == "平滑重心轨迹"
    assert all("质心" not in zh for zh, _ in DETAILS.values())
