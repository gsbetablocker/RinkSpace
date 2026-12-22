"""Unit tests for the four v6 exposure pipeline robustness fixes & QA gates."""
import numpy as np
import pytest

from calibration.program_tracking.body_tracking.exposure_boot_masks import boot_luminance_shift
from calibration.program_tracking.body_tracking.exposure_body_fit import _align_secondary_associations
from calibration.program_tracking.body_tracking.programme_clearance import compute_repair_perturbation
from rinkspace.exposure_camera import ExposureCamera


def test_boot_luminance_shift_preserves_bright_and_adapts_dim():
    # Bright Chongqing-like broadcast: L80 P75 >= 240 -> exact 0.0 shift
    L_bright = np.zeros((100, 2, 6), dtype=np.float32)
    L_bright[:, :, 1] = 245.0
    mode = np.ones((100, 2), dtype=np.int32)
    iou = np.full((100, 2), 0.75, dtype=np.float32)
    assert boot_luminance_shift(L_bright, mode, iou) == 0.0

    # Dimmer Ankara-like broadcast: L80 P75 ~ 195 -> shift = -45.0
    L_dim = np.zeros((100, 2, 6), dtype=np.float32)
    L_dim[:, :, 1] = 195.0
    assert boot_luminance_shift(L_dim, mode, iou) == pytest.approx(-45.0)

    # Very dark masks clamped to -55.0 so dark costumes/boards stay rejected
    L_dark = np.zeros((100, 2, 6), dtype=np.float32)
    L_dark[:, :, 1] = 110.0
    assert boot_luminance_shift(L_dark, mode, iou) == pytest.approx(-55.0)


def test_align_secondary_associations_handles_agreed_and_disagreed_swaps():
    assoc = np.tile(np.arange(23, dtype=np.int64), (3, 1))
    # Row 0: no swap -> identity
    # Row 1: ankles (15, 16) swapped, secondary agrees with primary's swapped ordering -> swap secondary too
    assoc[1, 15], assoc[1, 16] = 16, 15
    # Row 2: ankles (15, 16) swapped, secondary is already in true (opposite) ordering -> keep identity
    assoc[2, 15], assoc[2, 16] = 16, 15

    prim = np.zeros((3, 17, 3), dtype=np.float32)
    sec = np.zeros((3, 17, 3), dtype=np.float32)
    prim[:, :, 2] = 0.9
    sec[:, :, 2] = 0.9
    # Row 1: primary and secondary put 15 near (100, 500) and 16 near (200, 500)
    prim[1, 15, :2] = [100.0, 500.0]
    prim[1, 16, :2] = [200.0, 500.0]
    sec[1, 15, :2] = [102.0, 499.0]
    sec[1, 16, :2] = [198.0, 501.0]
    # Row 2: primary put 15 at 100 and 16 at 200, secondary put 15 at 200 and 16 at 100
    prim[2, 15, :2] = [100.0, 500.0]
    prim[2, 16, :2] = [200.0, 500.0]
    sec[2, 15, :2] = [201.0, 500.0]
    sec[2, 16, :2] = [99.0, 500.0]

    mapped_y = _align_secondary_associations(assoc, prim, sec)
    assert mapped_y[0, 15] == 15 and mapped_y[0, 16] == 16
    assert mapped_y[1, 15] == 16 and mapped_y[1, 16] == 15
    assert mapped_y[2, 15] == 15 and mapped_y[2, 16] == 16


def test_clearance_repair_perturbation_gate():
    q0 = np.tile([0.0, 0.0, 0.0, 1.0], (10, 22, 1))
    q1 = q0.copy()
    # Rotate one joint by 30 deg about X
    ang = np.deg2rad(30.0)
    q1[4, 7] = [np.sin(ang / 2.0), 0.0, 0.0, np.cos(ang / 2.0)]
    p0 = np.zeros((10, 3))
    p1 = p0.copy()
    p1[4, 2] = 0.005

    pert = compute_repair_perturbation(
        {"local_quaternion": q0, "pelvis_world_m": p0},
        {"local_quaternion": q1, "pelvis_world_m": p1},
        max_joint_deg_limit=15.0,
    )
    assert pert["modified_frames"] == 1
    assert pert["max_joint_deg"] == pytest.approx(30.0, abs=1e-2)
    assert pert["max_pelvis_shift_mm"] == pytest.approx(5.0, abs=1e-2)
    assert pert["within_perturbation_limit"] is False


def test_exposure_qa_gate_catches_inverted_spin_and_high_error():
    pytest.importorskip("pytorch3d")
    from calibration.program_tracking.body_tracking.exposure_ptz_pipeline import evaluate_exposure_qa_gate

    n = 10
    c = np.zeros((n, 16))
    c[:, 6] = 1500.0
    track = ExposureCamera(
        frame=np.arange(n),
        pts=np.arange(n) * 256,
        time_base=np.array([1, 12800]),
        exposure_frame=np.arange(n),
        shot=np.full(n, "s01"),
        weight=np.ones(n),
        c=c,
        motion_rate=np.array([50, 1]),
        motion_tick=np.arange(n, dtype=np.int64),
        delay_ms=np.zeros(n, dtype=np.int64),
    )
    rest = np.zeros((22, 3))
    rest[7] = [-0.1, 0.0, -0.8]
    rest[8] = [0.1, 0.0, -0.8]
    parents = np.zeros(22, dtype=int)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (n, 22, 1))
    # Pitch left ankle down by -50 deg about local Y (since blade runs along +X -> nose dips into -Z)
    ang = np.deg2rad(50.0)
    q[:, 7] = [0.0, np.sin(ang / 2.0), 0.0, np.cos(ang / 2.0)]
    edge = np.zeros((2, 2, 4, 3))
    edge[:, :, :, 0] = np.linspace(-0.1, 0.1, 4)[None, None, :]
    edge[:, :, :, 2] = -0.10
    mesh = np.zeros((2, 4, 3))
    mesh[:, :, 0] = np.linspace(-0.1, 0.1, 4)[None, :]
    mesh[:, :, 2] = -0.10
    pkt = dict(
        motion_state_ns=track.motion_axis().time_ns,
        pelvis_world_m=np.tile([0.0, 0.0, 0.90], (n, 1)),
        local_quaternion=q,
        rest=rest,
        parents=parents,
        mount_local_m=np.zeros((2, 6, 3)),
        mass_ids=np.array([0]),
        mass_offsets=np.zeros((1, 3)),
        mass_fraction=np.array([1.0]),
        skate_edge_local_m=edge,
        skate_mesh_local_m=mesh,
        event_kind=np.full(n, "spin"),
        element=np.full(n, "CCoSp4"),
    )
    obs = np.ones((n, 17, 3))
    err = np.full((n, 17), 50.0)
    score = dict(obs=obs, error=err, associated_error=err)
    rep = {"repair_perturbation": {"modified_frames": 5, "max_joint_deg": 45.0}}

    qa = evaluate_exposure_qa_gate(track, pkt, score, repair_report=rep)
    assert qa["passed"] is False
    assert any("spin grounded pitch" in f for f in qa["failures"])
    assert any("raw fmed>40px" in f for f in qa["failures"])
    assert any("clearance repair max_joint_deg" in f for f in qa["failures"])

    # Clean flat blade + low reprojection + small clearance perturbation -> PASSED
    q_clean = np.tile([0.0, 0.0, 0.0, 1.0], (n, 22, 1))
    pkt_clean = dict(pkt, local_quaternion=q_clean)
    score_clean = dict(obs=obs, error=np.full((n, 17), 5.0), associated_error=np.full((n, 17), 5.0))
    rep_clean = {"repair_perturbation": {"modified_frames": 1, "max_joint_deg": 4.2}}
    qa_clean = evaluate_exposure_qa_gate(track, pkt_clean, score_clean, repair_report=rep_clean)
    assert qa_clean["passed"] is True
    assert qa_clean["failures"] == []


def test_resolve_boot_attire_mode_and_action_config_guards():
    pytest.importorskip("pytorch3d")
    from calibration.program_tracking.body_tracking.exposure_ptz_pipeline import _resolve_boot_attire_mode

    assert _resolve_boot_attire_mode({}) == "half_covered_tights"
    assert _resolve_boot_attire_mode({"footwear_appearance": {"coverage": "exposed_white_cuff"}}) == "bare_boot"
    assert _resolve_boot_attire_mode({"footwear_appearance": {"coverage": "over_boot_tights"}}) == "half_covered_tights"
    assert _resolve_boot_attire_mode({
        "boot_attire_mode": "half_covered_tights",
        "footwear_appearance": {"coverage": "exposed_white_cuff"},
    }) == "half_covered_tights"
