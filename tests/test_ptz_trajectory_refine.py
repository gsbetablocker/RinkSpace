"""Unit tests for quarter-knot PTZ trajectory refinement and sweep readout support."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rinkspace.session import ptz_bundle as bundle, ptz_trajectory_refine as trf


def test_detect_cadence_shocks_isolates_frame_drop_jumps_from_smooth_pan():
    n_frames = 20
    # 12 consensus background features per interval moving smoothly at 12 px/step,
    # except interval 9 which has a 2x frame-drop step of 25 px.
    idx = np.repeat(np.arange(n_frames - 1), 12)
    step = np.where(idx == 9, 25.0, 12.0)
    pairs = np.zeros((len(idx), 7), dtype=float)
    pairs[:, 2] = step
    pairs[:, 6] = 1.0

    shocks = trf.detect_cadence_shocks(n_frames, idx, pairs)
    assert shocks.shape == (n_frames - 1,)
    assert shocks[9]
    assert int(shocks.sum()) == 1


def test_balanced_material_weights_prevents_dense_print_group_domination():
    paths = {
        "ice_line": dict(label="ice_line:main", layer="ice"),
        "ad_stroke_a": dict(label="ad_panel:stroke_a", layer="advertisement"),
        "ad_stroke_b": dict(label="ad_panel:stroke_b", layer="advertisement"),
    }
    f = SimpleNamespace(paths=paths)
    # Frame 0 has 1 ice row and 40 advertisement rows from the same panel group, plus 1 fixed row.
    sub_a = dict(
        frame=np.zeros(42, dtype=int),
        path=np.array([0] + [1] * 20 + [2] * 20 + [0], dtype=int),
        weight=np.ones(42, dtype=float),
        fixed=np.arange(42) == 41,
    )
    sub_disp = np.zeros(42, dtype=bool)
    w = trf.balanced_material_weights(sub_a, sub_disp, f, 2)
    # 42 rows + 1 extra component for the single fixed point = 43 scalar equations.
    assert len(w) == 43
    ice_total = w[0] + w[41]
    ad_total = float(w[1:41].sum())
    np.testing.assert_allclose(ice_total, ad_total, rtol=1e-6)
    assert float(w[:42].sum()) <= 2.5 + 1e-9


def test_knot_support_mask_protects_rolling_shutter_boundaries():
    n_frames = 30
    time = np.arange(n_frames) * 0.02
    rig = np.zeros(43, dtype=float)
    rig[37] = 0.016  # 16 ms readout
    b_base = SimpleNamespace(
        ctrl=np.zeros((4 * (n_frames - 1) + 5, 3), dtype=float),
        first=-0.01,
        dt=0.005,
        rig=rig,
        time=time,
    )
    live = np.zeros(n_frames, dtype=bool)
    live[10:21] = True

    mask = trf.knot_support_mask(b_base, live, full_shot=False)
    knot_times = b_base.first + np.arange(len(b_base.ctrl)) * b_base.dt
    gap = 2.0 * b_base.dt + abs(rig[37]) * 0.5
    for kt, movable in zip(knot_times, mask):
        if movable:
            assert np.min(np.abs(time[~live] - kt)) > gap

    full_mask = trf.knot_support_mask(b_base, live, full_shot=True)
    assert full_mask.all()


def test_candidate_windows_skips_settled_shots_and_expands_tracking_excursions(monkeypatch):
    n_frames = 80
    monkeypatch.setattr(trf.mr, "flow_summary", lambda f, cam, idx, pairs: (np.full(n_frames - 1, 0.35), np.full(n_frames - 1, 25)))
    monkeypatch.setattr(trf, "house_centers", lambda f: np.zeros(1, dtype=bool))

    base_metrics = dict(
        angular_px=np.r_[np.full(n_frames - 1, 0.35), np.nan],
        no_range=np.zeros(n_frames, dtype=int),
        two_angular_px=np.r_[np.full(n_frames - 2, 0.55), np.nan, np.nan],
        local_mm=np.full(n_frames, 6.0),
    )
    a = dict(
        frame=np.repeat(np.arange(n_frames), 10),
        path=np.zeros(n_frames * 10, dtype=int),
        keep=np.ones(n_frames * 10, dtype=bool),
    )
    z = dict(err=np.full(n_frames * 10, 0.5))
    shocks = np.zeros(n_frames - 1, dtype=bool)

    # Settled shot returns zero windows.
    assert trf.candidate_windows(n_frames, base_metrics, None, a, z, None, np.empty(0, int), np.empty((0, 7)), shocks) == []

    # Inject a localized fast-pan lag burst around frames 35..38.
    lag_metrics = dict(base_metrics, angular_px=base_metrics["angular_px"].copy())
    lag_metrics["angular_px"][35:39] = [1.8, 2.4, 2.1, 1.6]
    wins = trf.candidate_windows(n_frames, lag_metrics, None, a, z, None, np.empty(0, int), np.empty((0, 7)), shocks)
    assert len(wins) == 1
    assert wins[0][35:40].all()
    assert not wins[0][0] and not wins[0][-1]


def test_calibrated_support_unlocks_readout_mode_without_observable_head(monkeypatch, tmp_path):
    np.savez(tmp_path / "s01_seed.npz", zoom_conditioned=False)
    monkeypatch.setattr(bundle, "wide_support", lambda b: False)
    monkeypatch.setattr(bundle, "sweep_timing", lambda b: (11.2, 0.02**2))
    monkeypatch.setattr(bundle, "observable_head", lambda g: False)

    fake_b = SimpleNamespace(
        k="s01",
        w={"out": tmp_path},
        a={"broad_panel": np.ones(16, dtype=bool)},
        has_columns=False,
        c=SimpleNamespace(rig=np.zeros(43, dtype=float)),
    )
    fake_group = [fake_b, fake_b, fake_b]
    assert bundle.calibrated_support(fake_group) == "readout"

    monkeypatch.setattr(bundle, "observable_head", lambda g: True)
    assert bundle.calibrated_support(fake_group) == "sweep"
