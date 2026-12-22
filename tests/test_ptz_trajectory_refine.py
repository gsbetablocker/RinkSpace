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


def test_balanced_material_weights_preserves_sparse_vertical_ad_edges_against_dense_horizontal_rails():
    paths = {
        "ad_top": dict(label="ad_panel:top_edge", layer="advertisement"),
        "ad_bot": dict(label="ad_panel:bottom_edge", layer="advertisement"),
        "ad_vert": dict(label="ad_panel:right_vertical", layer="advertisement"),
    }
    f = SimpleNamespace(paths=paths)
    # 50 horizontal top/bottom points (normal=[0,1]) and 4 vertical border points (normal=[1,0]) on the same ad group.
    normals = np.vstack([np.tile([0.0, 1.0], (50, 1)), np.tile([1.0, 0.0], (4, 1))])
    sub_a = dict(
        frame=np.zeros(54, dtype=int),
        path=np.array([0] * 25 + [1] * 25 + [2] * 4, dtype=int),
        weight=np.ones(54, dtype=float),
        normal=normals,
        fixed=np.zeros(54, dtype=bool),
    )
    w = trf.balanced_material_weights(sub_a, np.zeros(54, dtype=bool), f, 1)
    assert len(w) == 54
    np.testing.assert_allclose(float(w[:50].sum()), 1.0, rtol=1e-6)
    np.testing.assert_allclose(float(w[50:].sum()), 1.0, rtol=1e-6)


def test_candidate_windows_bridges_low_horizontal_support_pan_blind_zone(monkeypatch):
    n_frames = 100
    monkeypatch.setattr(trf.mr, "flow_summary", lambda f, cam, idx, pairs: (np.full(n_frames - 1, 0.40), np.full(n_frames - 1, 20)))
    monkeypatch.setattr(trf, "house_centers", lambda f: np.zeros(2, dtype=bool))
    paths = {
        "board_top": dict(label="board.top", layer="board"),
        "ad_vert": dict(label="ad_panel:vert", layer="advertisement"),
    }
    f = SimpleNamespace(paths=paths)

    # Every frame has 12 horizontal rail points (normal=[0, 1]).
    # Vertical ad points (normal=[1, 0]) exist before frame 30 and after frame 70, with a 6 px pan offset at frames 71..74,
    # while frames 30..70 have 0 horizontal-constraining observations (motion-blurred blind pan).
    frames_list, paths_list, norms_list, errs_list = [], [], [], []
    for fi in range(n_frames):
        frames_list.append(np.full(12, fi, dtype=int))
        paths_list.append(np.zeros(12, dtype=int))
        norms_list.append(np.tile([0.0, 1.0], (12, 1)))
        errs_list.append(np.full(12, 0.5))
        if fi < 30 or fi > 70:
            frames_list.append(np.full(12, fi, dtype=int))
            paths_list.append(np.ones(12, dtype=int))
            norms_list.append(np.tile([1.0, 0.0], (12, 1)))
            errs_list.append(np.full(12, 6.5 if 71 <= fi <= 74 else 0.5))

    a = dict(
        frame=np.concatenate(frames_list),
        path=np.concatenate(paths_list),
        normal=np.vstack(norms_list),
        fixed=np.zeros(sum(len(x) for x in frames_list), dtype=bool),
        keep=np.ones(sum(len(x) for x in frames_list), dtype=bool),
    )
    z = dict(err=np.concatenate(errs_list))
    base_metrics = dict(
        angular_px=np.r_[np.full(n_frames - 1, 0.40), np.nan],
        no_range=np.zeros(n_frames, dtype=int),
        two_angular_px=np.r_[np.full(n_frames - 2, 0.60), np.nan, np.nan],
        local_mm=np.full(n_frames, 5.0),
    )
    wins = trf.candidate_windows(n_frames, base_metrics, None, a, z, f, np.empty(0, int), np.empty((0, 7)), np.zeros(n_frames - 1, bool))
    assert len(wins) == 1
    # Window must bridge backward across the entire 30..70 horizontal blind zone into the pre-pan anchor (<25).
    assert wins[0][22:78].all()


def test_supplement_ransac_and_thinning():
    from rinkspace.review import ptz_supplement as supp

    uv = np.c_[np.linspace(100.0, 500.0, 81), np.full(81, 300.0)]
    kept = supp._thin_stations(uv, 15.0)
    assert len(kept) >= 25
    assert np.all(np.diff(uv[kept, 0]) >= 15.0 - 1e-6)

    param = np.linspace(100.0, 700.0, 20)
    offsets = 12.0 + 0.01 * param
    offsets[[3, 11, 17]] += 35.0
    inl = supp._ransac_smooth_offsets(param, offsets, max_inlier_px=1.5, min_inliers=8, min_span=150.0, deg=1)
    assert int(inl.sum()) == 17
    assert not inl[[3, 11, 17]].any()


def test_telephoto_reference_k1_scale_within_bvls_bounds():
    from rinkspace.session import ptz_bundle as bundle
    from rinkspace.session.ptz_resection import lens_domain

    f_ref = 12302.3
    k1_scale = max(1.0, (f_ref / 2400.0) ** 2)
    rig = np.zeros(43, dtype=float)
    rig[0], rig[4], rig[8], rig[11], rig[12] = 1.0, 1.0, 1.0, 1.0, 1.0
    rig[24] = f_ref
    rig[26:28] = [956.0, 532.0]
    rig[38] = np.log(8114.2)

    units = bundle.head_scales(60.0).copy()
    units[9:11] = [0.095 * k1_scale, 0.105 * k1_scale]
    units[23:25] = [1.0e-4, 1.0e-4]
    units[25] = 0.065 * k1_scale
    units[26] = 1.0e-4

    # Within BVLS box |state| <= 2.0, must express ~2.5% telephoto pincushion (k1(6640) > 1.1) and smooth wide falloff
    trial = np.zeros(len(units), dtype=float)
    trial[[9, 10, 25]] = [1.10, 0.90, 0.52]
    assert np.all(np.abs(trial) <= 2.0)
    test_rig = bundle.mount(rig, units * trial)
    z_6640 = np.log(6640.0 / f_ref)
    h_6640 = max(rig[38] - np.log(6640.0), 0.0) ** 2
    k1_6640 = test_rig[31] + test_rig[32] * z_6640 + test_rig[39] * h_6640
    assert k1_6640 > 1.1
    assert abs(test_rig[33]) < 1.0e-3 and abs(test_rig[34]) < 1.0e-3 and abs(test_rig[40]) < 1.0e-3
    margins = lens_domain(test_rig, np.geomspace(2000.0, 18500.0, 64))[0]
    assert float(margins.min()) >= 0.38


def test_distinct_lane_edges_keep_independent_material_votes():
    paths = {
        "lane1_e0": dict(label="ice.lane1:edge0", layer="ice"),
        "lane1_e2": dict(label="ice.lane1:edge2", layer="ice"),
        "r1_out": dict(label="ice.R1:outer", layer="ice"),
        "r1_in": dict(label="ice.R1:inner", layer="ice"),
    }
    f = SimpleNamespace(paths=paths)
    # 50 points on lane1:edge0, 8 points on lane1:edge2, and 30+10 points on R1 concentric rings.
    sub_a = dict(
        frame=np.zeros(98, dtype=int),
        path=np.array([0] * 50 + [1] * 8 + [2] * 30 + [3] * 10, dtype=int),
        weight=np.ones(98, dtype=float),
        normal=np.tile([0.0, 1.0], (98, 1)),
        fixed=np.zeros(98, dtype=bool),
    )
    w = trf.balanced_material_weights(sub_a, np.zeros(98, dtype=bool), f, 1)
    # lane1:edge0, lane1:edge2, and R1 (outer+inner) must each get identical group vote before the 2.5 frame cap.
    np.testing.assert_allclose(float(w[:50].sum()), float(w[50:58].sum()), rtol=1e-6)
    np.testing.assert_allclose(float(w[50:58].sum()), float(w[58:].sum()), rtol=1e-6)


def test_masked_ncc_2d_map_recovers_2d_shift_under_partial_occlusion():
    import cv2
    from rinkspace.review import ptz_supplement as supp

    syn = np.zeros((160, 220), dtype=np.float32)
    cv2.rectangle(syn, (70, 55), (90, 105), 1.0, -1)
    cv2.rectangle(syn, (115, 65), (150, 85), 1.0, -1)
    syn = cv2.GaussianBlur(syn, (5, 5), 1.2)

    true_dx, true_dy = 7, -5
    max_dx, max_dy = 16, 14
    cy0, cy1, cx0, cx1 = 30, 130, 35, 185
    obs_tile = syn[cy0 - true_dy : cy1 - true_dy, cx0 - true_dx : cx1 - true_dx].copy()
    vm = np.ones_like(obs_tile, dtype=bool)
    vm[:, :45] = False  # occlude 30% of the tile
    obs_tile[~vm] = 50.0  # arbitrary occluder values must be ignored

    syn_sub = syn[cy0 - max_dy : cy1 + max_dy, cx0 - max_dx : cx1 + max_dx]
    ncc_map = supp._masked_ncc_2d_map(syn_sub, obs_tile, vm)
    assert ncc_map is not None
    iy, ix = np.unravel_index(int(np.argmax(ncc_map)), ncc_map.shape)
    dys = np.arange(-max_dy, max_dy + 1)
    dxs = np.arange(-max_dx, max_dx + 1)
    assert int(dxs[ix]) == true_dx
    assert int(dys[iy]) == true_dy
    assert float(ncc_map[iy, ix]) > 0.99


def test_ransac_smooth_offsets_rejects_steep_crossing_slope():
    from rinkspace.review import ptz_supplement as supp

    t = np.linspace(0.0, 140.0, 12)
    # Steep transverse crossing feature (0.55 px normal offset per 1 px chord) must be rejected.
    steep = 0.55 * t - 35.0
    assert not supp._ransac_smooth_offsets(t, steep, max_inlier_px=2.6, min_inliers=6, min_span=95.0, deg=1).any()
    # Genuine parallel/mildly-tilted line offset (-14 px shift with 0.04 slope) must be accepted.
    gentle = 0.04 * t - 14.0
    inl = supp._ransac_smooth_offsets(t, gentle, max_inlier_px=2.6, min_inliers=6, min_span=95.0, deg=1)
    assert inl.all()


def test_near_wall_ground_markings_receive_parallax_priority():
    paths = {
        "board_top": dict(label="board.top", layer="board"),
        "far_ice": dict(label="ice.lane3:edge0", layer="ice"),
        "near_ice": dict(label="ice.lane1:edge2", layer="ice"),
    }

    def _at(key, s):
        ang = 2.0 * np.pi * np.asarray(s, dtype=float)
        # Rectangular-like rink wall around X in [-30, 30]/60, Y in [-15, 15]/60
        xyz = np.c_[0.5 * np.cos(ang), 0.25 * np.sin(ang), np.full(len(ang), 1.02 / 60.0)]
        tan = np.c_[-0.5 * np.sin(ang), 0.25 * np.cos(ang), np.zeros(len(ang))]
        return xyz, tan

    def _exact(key, s):
        s = np.asarray(s, dtype=float)
        if key == "near_ice":
            return np.c_[np.full(len(s), 10.0 / 60.0), np.full(len(s), -12.9 / 60.0), np.zeros(len(s))]
        if key == "far_ice":
            return np.c_[np.full(len(s), 10.0 / 60.0), np.full(len(s), 5.6 / 60.0), np.zeros(len(s))]
        return _at(key, s)[0]

    f = SimpleNamespace(paths=paths, keys=list(paths.keys()), period=1.0, at=_at, exact=_exact)
    rig = np.zeros(43, dtype=float)
    rig[15:18] = np.array([0.6, -15.5, 1.62]) / 60.0
    cam = SimpleNamespace(rig=rig)
    sub_a = dict(
        frame=np.zeros(20, dtype=int),
        path=np.array([1] * 10 + [2] * 10, dtype=int),
        station=np.full(20, 0.25, dtype=float),
        weight=np.ones(20, dtype=float),
        normal=np.tile([0.0, 1.0], (20, 1)),
        fixed=np.zeros(20, dtype=bool),
    )
    w = trf.balanced_material_weights(sub_a, np.zeros(20, dtype=bool), f, 1, cam=cam, metres=60.0)
    np.testing.assert_allclose(float(w[10:].sum()) / float(w[:10].sum()), 3.5, rtol=1e-5)



