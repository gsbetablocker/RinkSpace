"""The source clock and the load carried by a particular skate are both significant."""

from types import SimpleNamespace

import numpy as np

from calibration.program_tracking.body_tracking import exposure_programme_refinement as ref
from calibration.program_tracking.body_tracking import programme_world_motion as wm


def test_reacquired_support_is_local_and_clock_bound(monkeypatch):
    from calibration.program_tracking.body_tracking import programme_joint_support as support

    ticks = np.arange(5, dtype=np.int64) * 40000000
    track = SimpleNamespace(motion_axis=lambda: SimpleNamespace(time_ns=ticks))
    provenance = dict(source_sha256="s", camera_sha256="c", assembly_sha256="a")
    packet = dict(**provenance, motion_state_ns=ticks, air=np.zeros(5, bool),
                  local_quaternion=np.tile([1., 0., 0., 0.], (5, 22, 1)),
                  pelvis_world_m=np.zeros((5, 3)), fitted_support=np.zeros((5, 2)),
                  stance_local_rate_rad_s=np.ones((5, 6, 3)), stance_ik_curve_ns=ticks)
    change = dict(**provenance, motion_ns=ticks, live=np.arange(5) == 2,
                  support=np.full((5, 2), .7))
    candidate = dict(local_quaternion=np.tile([.8, .6, 0., 0.], (5, 22, 1)),
                     pelvis_world_m=np.ones((5, 3)))
    monkeypatch.setattr(support, "reconstruct", lambda *args: candidate)
    monkeypatch.setattr(support.assembly, "refresh_shin_flex", lambda p: p)
    result = support.reacquire_support(track, packet, change)
    for field in ("local_quaternion", "pelvis_world_m", "fitted_support", "stance_local_rate_rad_s"):
        np.testing.assert_array_equal(result[field][~change["live"]], packet[field][~change["live"]])
    np.testing.assert_array_equal(result["local_quaternion"][2, 7], [.8, .6, 0., 0.])
    unchanged = np.setdiff1d(np.arange(22), [1, 2, 4, 5, 7, 8])
    np.testing.assert_array_equal(result["local_quaternion"][:, unchanged],
                                  packet["local_quaternion"][:, unchanged])
    np.testing.assert_array_equal(result["stance_local_rate_rad_s"][2], 0.)
    assert "stance_ik_curve_ns" not in result and "stance_ik_curve_ns" in packet
    with np.testing.assert_raises(ValueError):
        support.reacquire_support(track, packet, dict(change, camera_sha256="other"))
    with np.testing.assert_raises(AssertionError):
        support.reacquire_support(track, packet, dict(change, motion_ns=ticks + 1))
    with np.testing.assert_raises(ValueError):
        support.reacquire_support(track, dict(packet, air=change["live"]), change)
    single = np.c_[change["live"], np.zeros(5,bool)]
    partial = support.reacquire_support(track, packet, dict(change, foot_live=single))
    np.testing.assert_array_equal(partial["local_quaternion"][:, 8], packet["local_quaternion"][:, 8])
    np.testing.assert_array_equal(partial["stance_local_rate_rad_s"][:, 1::2], 1.)
    with np.testing.assert_raises(ValueError):
        support.reacquire_support(track, packet, dict(change, foot_live=single, root_delta=np.ones((5,3))))


def test_grasp_carries_wrist_in_boot_frame_with_independent_elbow(monkeypatch):
    from scipy.spatial.transform import Rotation

    knots = np.arange(9) * 2500000 + 1400000000000
    first = dict(contact_curve_ns=knots, motion_state_ns=knots[::4],
                 camera_sha256="cam", source_sha256="film", shoe_anchor_local_m=np.zeros((2,3)),
                 shoe_mount_basis=np.tile(np.eye(3), (2,1,1)))
    second = first.copy()
    pos = np.zeros((7,22,3))
    pos[:,20,0] = .15
    rr = np.tile(np.eye(3), (7,22,1,1))
    change = Rotation.from_rotvec([0.,0.,np.pi/2]).as_matrix()

    def motion(track, packet):
        def evaluate(times):
            np.testing.assert_allclose(times, knots[1:8]/1.e9, rtol=0, atol=1.e-9)
            x, r = pos.copy(), rr.copy()
            if packet is second:
                r[:,8] = change
                x[:,8,2] = .02
            return dict(joints=x, rotations=r)
        return evaluate

    monkeypatch.setattr(wm.ProgrammeMotion, "from_exposures", staticmethod(motion))
    monkeypatch.setattr(ref, "mounted_wrist_correction",
                        lambda *args, **kw: (args[-1], kw["wrist_delta"], kw["elbow_swivel"]))
    span = (knots[1],knots[-2])
    curve = [[knots[2],0.], [knots[4],.3], [knots[6],0.]]
    d, w, swivel = ref.carry_grasp(None, first, second, "L","R", span, curve)
    np.testing.assert_allclose(d[1:-1] @ change.T, np.tile([-.15,.15,.02], (7,1)))
    np.testing.assert_allclose(w[1:-1,2], np.pi/2)
    np.testing.assert_array_equal(d[[0,-1]],0.)
    np.testing.assert_array_equal(swivel[[0,1,2,4,6,7,8]], [0,0,0,.3,0,0,0])
    with np.testing.assert_raises(ValueError):
        ref.carry_grasp(None, first, second, "L","R", span, curve[::-1])
    with np.testing.assert_raises(AssertionError):
        ref.carry_grasp(None, first, dict(second, source_sha256="other"), "L","R", span)


def test_whole_boot_checker_recovers_along_blade_shift():
    from calibration.program_tracking.body_tracking.programme_source_steel import match_boot_sections

    images = np.full((13,132,144,3), 176, np.uint8)
    images[:,32:67,51:76] = 245
    images[:,55:78,47:101] = 253
    images[:,78:81,48:103] = 79
    images[:,78:89,53:57] = 94
    images[:,78:89,92:95] = 106
    images[:,89:92,44:103] = 75
    # The transverse ridge discrepancy remains exactly zero as the
    # entire boot moves towards the toe along the line of the blade.
    images[-1] = np.roll(images[-1],12,axis=1)
    states = np.arange(len(images))*20
    view = np.tile([0.,1.,0.], (len(images),1))
    shift, distance = match_boot_sections(images, view, states, states%2, states>=0)
    np.testing.assert_allclose(shift[-1,0,:2], [12.,0.], atol=.6)
    assert shift[-1,0,2] > shift[-1,0,4]
    np.testing.assert_array_equal(distance, 0.)


def test_score_boot_sections_separates_plate_from_steel_and_rejects_crossing():
    from calibration.program_tracking.body_tracking.programme_source_steel import score_boot_sections

    shape = dict(source="film", camera="lens")
    fit = np.tile([11., 4., .8, .15, .2, .1], (3, 4, 1))
    registration = dict(**shape, parameter="prior", center=np.full((3,2), 100.),
                        spacing=np.array([125., 125., 8.]), fit=fit, near=np.zeros((3,2)),
                        transform=np.tile(np.eye(2), (3,1,1)), view=np.tile([0.,1.,0.], (3,1)))
    # At one pixel per mm the first ridge comes from the sole. The
    # second exposure has an additional but lower-contrast steel return.
    ridges = np.tile([[-29.,0.,.73,.3], [4.,0.,.01,.3]], (3,1,1))
    ridges[1:,1,2] = .60
    sections = dict(**shape, parent="prior", hypotheses=ridges, scale=np.full(3,1000.),
                    uv=np.tile([[0.,0.],[40.,0.]], (3,1,1)), vertical=np.ones(3),
                    normal=np.tile([0.,1.], (3,2,1)))
    shank = (np.full(3,-11.), np.ones(3,bool), np.tile([1.,0.], (3,1)))
    result = score_boot_sections(registration, sections, *shank, image_size=(320,240))
    np.testing.assert_array_equal(result["plate"], [True,False,False])
    np.testing.assert_array_equal(result["wt"] > 0, [True,True,False])
    np.testing.assert_array_equal(result["wy"] > 0, [False,True,False])
    np.testing.assert_allclose(result["tangent"][:,0], 11.)
    np.testing.assert_allclose(result["delta"][1], 4.)
    with np.testing.assert_raises(ValueError):
        score_boot_sections(registration, dict(sections,parent="other"), *shank, image_size=(320,240))


def test_oriented_steel_preserves_both_polarities_and_unreadable_stations():
    from calibration.program_tracking.body_tracking.programme_source_steel import layered_web

    # One shoe is over white ice and the other over a dark logo. The broad
    # edge of the sole is stronger than either web.
    x = np.arange(-132, 133, 2)
    a = np.full((3, 19, len(x)), 162.)
    a[:, :, x < -31] = 244.
    a[0, :, abs(x - 14) <= 4] = 90.
    a[1, :, abs(x + 10) <= 4] = 240.
    a[1, 7] = 128.
    a[2] = 128.
    p = layered_web(a)
    # Test the measured peaks used in fitting. The grid seeds also include
    # the broad plate prior and can sit off-centre within the search band.
    pol = p["hypotheses"][:2, :, 2].argmax(1)
    np.testing.assert_array_equal(pol, [1, 0])
    np.testing.assert_allclose(p["peak_mm"][:2, :, 0][[0, 1], pol], [14., -10.], atol=2.)
    assert p["response"][1, 0, 7] == 0.
    assert np.max(p["response"][2]) == 0.
    assert np.isfinite(p["peak_mm"]).all()
    with np.testing.assert_raises(ValueError):
        layered_web(a[:, :, :-1])
    with np.testing.assert_raises(ValueError):
        layered_web(a, web_mm=np.nan)


def test_rolling_support_preserves_knots_and_resolves_only_observable_slip():
    sub = 32
    t = np.arange(3 * sub + 1) / sub
    lateral = 0.004 * np.sin(t * np.pi) ** 2
    displacement = np.diff(np.column_stack([0.1 * t, lateral]), axis=0)
    normal = np.tile([0., 0.8], (len(displacement), 1))
    delta = ref.rolling_offsets(displacement, normal, sub)
    np.testing.assert_array_equal(delta[::sub], 0.)
    np.testing.assert_allclose(delta[:, 0], 0., atol=1.e-12)
    assert np.max(np.abs(lateral + delta[:, 1])) < 0.00015
    # A constant offset between measured endpoints cannot be removed by interpolation.
    constant = np.tile([.003, .001], (len(displacement), 1))
    np.testing.assert_allclose(ref.rolling_offsets(constant, normal, sub), 0., atol=1.e-12)
    with np.testing.assert_raises(ValueError):
        ref.rolling_offsets(displacement, normal * 0., sub)
    with np.testing.assert_raises(ValueError):
        ref.rolling_offsets(displacement[1:], normal[1:], sub)


def test_detail_locks_holds_double_support_and_air_on_action_clock():
    heights = np.tile([0.0003, 0.09], (35, 1))
    heights[11] = [0.002, 0.001]
    heights[24:] = heights[24:, ::-1]
    air = np.arange(35) == 6
    hold = np.arange(35) == 20
    dt = np.full(34, 0.04)
    dt[19] = 0.09
    stance, active, movement = ref.support_detail_masks(heights, air, hold, dt)
    assert active[20] == active[21] == active[22] == 0
    assert active[19] > 0
    assert movement[6] == movement[11] == movement[20] == 0
    assert movement[2] == movement[-1] == 1
    assert stance[0] == 0 and stance[11] == 1 and stance[26] == 1
    with np.testing.assert_raises(ValueError):
        ref.support_detail_masks(heights, air, hold, dt * 0)


def test_mixed_camera_overlap_protects_both_knots_and_fades_in_time():
    time = np.cumsum([0, 90, 50, 30, 10, 30, 50, 90]) * 1_000_000
    profile = dict(min_step_ns=25_000_000, pad_ns=30_000_000, fade_ns=100_000_000)
    a = ref.overlap_scale(time, **profile)
    np.testing.assert_allclose(a, [1, 0.5, 0, 0, 0, 0, 0.5, 1])
    np.testing.assert_array_equal(ref.overlap_scale(time[:4], **profile), np.ones(4))
    with np.testing.assert_raises(ValueError):
        ref.overlap_scale(time[::-1], **profile)


def test_hand_passage_binds_source_times_and_changes_only_the_requested_chain():
    import pytest

    pytest.importorskip("pytorch3d")
    axis = SimpleNamespace(sample_rows=np.arange(5), row_to_state=np.arange(5))
    track = SimpleNamespace(
        frame=np.arange(10, 15),
        motion_axis=lambda: axis,
        weight=np.ones(5),
        rows_at=lambda p: np.array([p // 40]),
    )
    q = np.zeros((5, 55, 4))
    q[..., 3] = 1.0
    entry = dict(
        hand="R",
        pts_range=[0, 160],
        frame_range=[10, 14],
        center_after_first=[2],
        radius_states=[2],
        local_rotation_rad=[[[0, 0.1, 0], [0, 0, 0.2]]],
    )
    result = ref.hand_passages(track, dict(local_quaternion=q), [entry])["local_quaternion"]
    np.testing.assert_array_equal(np.where(np.any(q != result, axis=(0, 2)))[0], [19, 21])
    np.testing.assert_allclose(result[[0, 4]], q[[0, 4]])
    np.testing.assert_allclose(result[2, 21, 2], np.sin(0.1))
    with np.testing.assert_raises(ValueError):
        ref.hand_passages(track, dict(local_quaternion=q), [dict(entry, frame_range=[11, 14])])


def test_detail_ankle_pivot_and_local_rotation():
    import pytest

    torch = pytest.importorskip("torch")
    parents = torch.tensor([0, 0, 0, 1, 2, 3, 4, 5])
    path = torch.eye(9)
    for k, p in enumerate(parents, 1):
        path[k] += path[p]
    bones = torch.tensor([[0.0, -0.1, -0.3]] * 8)
    R = torch.eye(3).repeat(2, 9, 1, 1)
    R[:, 1] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pivot = torch.tensor([0, 1])
    anchors = torch.tensor([[2.0, 1.0, 0.13], [5.0, 4.0, 0.14]])
    J, U = ref.detail_fk(R, parents, bones, path[1:, 1:], pivot, anchors)
    torch.testing.assert_close(J[torch.arange(2), 7 + pivot], anchors)
    torch.testing.assert_close(R[:, parents] @ U[:, 1:], R[:, 1:])
    torch.testing.assert_close(J[:, 1:] - J[:, parents], (R[:, parents] @ bones[..., None]).squeeze(-1))


def test_review_stream_rejects_a_missing_requested_pts(monkeypatch):
    import pytest
    from contextlib import nullcontext
    from fractions import Fraction

    av = pytest.importorskip("av")
    from rinkspace import frame_cache
    from calibration.program_tracking.body_tracking.exposure_body_review import source_sequence

    source = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 1000))]))
    monkeypatch.setattr(av, "open", lambda path: nullcontext(source))
    monkeypatch.setattr(frame_cache, "iter_video_frames", lambda *a, **k: ((n, n) for n in (100, 167)))
    with pytest.raises(ValueError, match="133"):
        list(source_sequence("clip", [100, 133, 167], [1, 1000]))
    assert list(source_sequence("clip", [100, 167], [1, 1000])) == [100, 167]
    with pytest.raises(ValueError, match="time base"):
        list(source_sequence("clip", [100], [1, 25]))


def test_motion_excludes_cut_and_distinguishes_blade_sideways_from_forward(monkeypatch):
    class Motion:
        times = np.arange(6) * 0.04
        motion_axis = SimpleNamespace(time_ns=np.arange(6) * 40_000_000)

        def __call__(self, at):
            j = np.zeros((len(at), 9, 3))
            j[:, 7, 0] = 6.0 * at
            j[:, 7, 1] = 0.125 * at
            j[:, 8, 2] = 0.25
            r = np.broadcast_to(np.eye(3), (len(at), 9, 3, 3))
            return {"joints": j, "rotations": r}

    track = SimpleNamespace(
        frame=np.arange(6), pts=np.arange(6) * 33, shot=np.array(list("aaabbb")), motion_rate=(25, 1)
    )
    monkeypatch.setattr(wm.ProgrammeMotion, "from_exposures", lambda *args: Motion())
    monkeypatch.setattr(ref.ef, "primary", lambda t: np.arange(len(t.frame)))
    local = np.tile(np.array([[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]), (2, 1, 1))
    packet = dict(
        shoe_mount_basis=np.stack([np.eye(3)] * 2),
        skate_edge_local_m=np.stack([local] * 2, axis=1),
        skate_mesh_local_m=local,
        skate_mesh_faces=np.array([[0, 1, 2]]),
        skate_mesh_parts=np.array(["steel_runner"]),
    )
    d = ref.blade_motion(track, packet)
    np.testing.assert_array_equal(d["eligible"][:, 0], [True, True, False, True, True])
    assert not d["eligible"][:, 1].any()
    np.testing.assert_allclose(d["side_sum_mm"][:, 0], 5.0)
    assert ref.blade_summary(d)["n"] == 4
    assert ref.blade_summary(d)["side_mm"]["median"] == 5.0
    # The sensor cadence can differ from source presentations. A real
    # 40 ms hole in a 50 Hz take must not become a gliding interval.
    track.motion_rate = (50, 1)
    Motion.motion_axis.time_ns = np.array([0, 20, 60, 80, 100, 120]) * 1_000_000
    Motion.times = Motion.motion_axis.time_ns * 1.0e-9
    d = ref.blade_motion(track, packet)
    np.testing.assert_array_equal(d["eligible"][:, 0], [True, False, False, True, True])
    assert ref.blade_summary(d)["side_mm"]["median"] == 2.5


def test_transfer_uses_motion_rows_and_protects_other_foot_and_cuts():
    f = np.array([15, 16, 18, 19, 20, 22])
    pair = np.array([True, True, False, True, True])
    h = np.zeros((len(f), 2))
    h[1, 0] = 0.025
    locked = np.zeros_like(h, bool)
    locked[0, 1] = True
    plan = dict(windows=[[15, 18, "LR"]], rolling=[[16, 16, "L"]], release=[[16, 16, "R"]])
    active, roll, release = ref.transfer_masks(f, pair, h, locked, plan)
    assert active.sum() == 5 and not active[0, 1]
    assert roll.sum() == release.sum() == 1 and roll[1, 0] and release[1, 1]
    for change in (dict(windows=[[15, 20, "LR"]]), dict(rolling=[]), dict(rolling=[[16, 16, "R"]]),
                   dict(release=[[15, 15, "R"]]), dict(capture_m=0.02)):
        with np.testing.assert_raises(ValueError):
            ref.transfer_masks(f, pair, h, locked, dict(plan, **change))


def test_glide_offsets_reduce_measured_slip_only_on_loaded_knots(monkeypatch):
    class Motion:
        times = np.arange(10) * 0.04

        def __call__(self, at):
            j = np.zeros((len(at), 9, 3))
            j[:, 4:6, 0] = 0.25
            j[:, 7:9, 2] = -0.65
            return dict(joints=j, rotations=np.broadcast_to(np.eye(3), (len(at), 9, 3, 3)))

    h = np.zeros((10, 2))
    h[:, 1] = 40.0
    pair = np.ones(9, bool)
    pair[5] = False
    side = np.zeros((9, 2))
    side[1:3, 0] = [4.0, -4.0]
    side[5] = side[7] = 100.0
    live = np.ones_like(side, bool)
    locked = np.zeros_like(h, bool)
    locked[7:9] = True
    monkeypatch.setattr(wm.ProgrammeMotion, "from_exposures", lambda *args: Motion())
    monkeypatch.setattr(ref, "blade_motion", lambda *a, **kw: dict(
        height_mm=h, pair=pair, side_mm=side, eligible=live))
    packet = dict(shoe_mount_basis=np.array([np.eye(3)] * 2))
    d = ref.glide_offsets(None, packet, live, locked)
    assert not np.any(d[:, 1]) and not np.any(d[:, :, [0, 2]])
    assert not np.any(d[5:]) and not np.any(d[0])
    assert np.max(np.abs(side[1:3, 0] + 1000 * np.diff(d[1:4, 0, 1]))) < 2.0
    assert np.max(np.abs(d)) <= 0.006


def test_glide_velocity_solves_interior_crossing_without_rotating_blade_or_touching_cut(monkeypatch):
    class Motion:
        times = np.arange(6) * 0.04
        motion_axis = SimpleNamespace(time_ns=np.arange(6) * 40_000_000)

        def __call__(self, at):
            j = np.zeros((len(at), 9, 3))
            j[:, 1, 2] = 0.8
            j[:, 4, 2] = 0.4
            j[:, 7, 0] = 5 * at
            j[:, 8, 2] = 0.3
            j[:, [1, 4], 0] = 5 * at[:, None]
            j[:, 7, 1] = 0.001 * np.sin(np.pi * at / 0.04)
            r = np.broadcast_to(np.eye(3), (len(at), 9, 3, 3))
            return {"joints": j, "rotations": r}

    monkeypatch.setattr(wm.ProgrammeMotion, "from_exposures", lambda *args: Motion())
    monkeypatch.setattr(ref.ef, "primary", lambda t: np.arange(len(t.frame)))
    track = SimpleNamespace(
        frame=np.arange(6), pts=np.arange(6) * 33, shot=np.array(list("aaabbb")), motion_rate=(25, 1)
    )
    rails = np.stack([np.array([[-0.11, 0.0, 0.0], [0.0, 0.0, 0.0], [0.12, 0.0, 0.0]])] * 2)
    packet = dict(
        shoe_mount_basis=np.stack([np.eye(3)] * 2),
        skate_edge_local_m=np.stack([rails, rails], axis=1),
        skate_mesh_local_m=rails,
        skate_mesh_faces=np.array([[0, 1, 2]]),
        skate_mesh_parts=np.array(["steel_runner"]),
    )
    ok = ref.blade_motion(track, packet)["eligible"]
    rates = ref.glide_tangents(track, packet, ok)["stance_local_rate_rad_s"]
    np.testing.assert_allclose(rates[[0, 2, 3, 5]], 0)
    np.testing.assert_allclose(rates[:, 1::2], 0)
    np.testing.assert_allclose(rates[:, ::2].sum(1), 0, atol=1.0e-14)
    assert rates[1, 0, 0] > 0
    assert "stance_local_rate_rad_s" not in packet
    assert ref.glide_tangents(track, packet, np.zeros_like(ok)) is packet
    # A reviewed double contact may relax the opposite-foot condition only.
    reviewed = ref.glide_tangents(track, packet, np.zeros_like(ok), reviewed=np.ones_like(ok))
    np.testing.assert_allclose(reviewed["stance_local_rate_rad_s"], rates)
    with np.testing.assert_raises(ValueError):
        ref.glide_tangents(track, packet, ok, reviewed=ok[:-1])


def test_arc_constraints_remain_attached_to_primary_frame_on_switch():
    ground, arc, cue, protected = ref.arc_constraints(
        np.array([20, 21, 23, 22, 24]),
        dict(runs=[[20, 21, "L"], [21, 22, "R"]], smooth=[[20, 22]], focus=[[23, 23]], protected=[[24, 24]]),
    )
    np.testing.assert_array_equal(ground, [[1, 0], [1, 1], [0, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(arc, [1, 1, 0, 1, 0])
    np.testing.assert_array_equal(cue, [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(protected, [0, 0, 0, 0, 1])
    with np.testing.assert_raises(ValueError):
        ref.arc_constraints(np.array([1, 2]), dict(runs=[[2, 1, "LR"]]))


def test_gear_gap_tracks_a_rotated_pair_including_overlap():
    from scipy.spatial.transform import Rotation

    box = np.indices((2, 2, 2)).reshape(3, -1).T * 0.01
    rot = Rotation.from_rotvec([0.24, -0.32, 0.70]).as_matrix()
    gear = np.stack([np.stack([box, box + [d, 0, 0]]) @ rot.T for d in [0.012, 0.009]])
    normal, sep = ref.separating_axes(gear)
    np.testing.assert_allclose(sep, [0.002, -0.001], atol=1.0e-7)
    np.testing.assert_allclose(normal @ rot[:, 0], 1.0, atol=1.0e-5)


def test_reassign_only_identified_profile_and_original_pts():
    obj = object.__new__(ref.ExposurePass)
    obj.t = SimpleNamespace(frame=np.array([50, 51, 51]), pts=np.array([17, 28, 29]))
    obj.cfg = {
        "reviewed_material": [dict(frame=51, pts=28, sources=["profile"], x_range=[120, 185], foot="L")]
    }
    feet = np.ones(4, dtype=int)
    uv = np.array([[140, 10], [140, 10], [196, 10], [176, 10]])
    rows = np.array([0, 1, 1, 2])
    obj.review_points(rows, uv, feet, "material")
    np.testing.assert_array_equal(feet, 1)
    obj.review_points(rows, uv, feet, "profile")
    np.testing.assert_array_equal(feet, [1, 0, 1, 1])


def test_reviewed_material_assignment_changes_whole_strip_or_rejects_stale_decision():
    track = SimpleNamespace(frame=np.array([11, 12]), pts=np.array([389, 422]))
    rows = np.array([0, 0, 0, 1])
    feet = np.array([0, 0, 1, 0])
    recs = [dict(source="profile", frame=11, pts=389, raw=x, foot=y) for x, y in ("LR", "RL")]
    ref.apply_boot_associations(track, rows, feet, "profile", recs)
    np.testing.assert_array_equal(feet, [1, 1, 0, 0])
    with np.testing.assert_raises(ValueError):
        ref.apply_boot_associations(track, rows, feet, "profile", [dict(recs[0], pts=388)])
    with np.testing.assert_raises(ValueError):
        ref.apply_boot_associations(track, rows, feet, "profile", [recs[0], recs[0]])


def test_collar_uses_near_lip_at_matching_longitudinal_station():
    v = np.zeros((7, 6, 3))
    v[:, :, 0] = np.array([0.0, 0.03, 0.05, 0.064, 0.068, 0.073, 0.099])[:, None]
    v[:, 3, 1] = 0.033
    v[:, 4, 1] = -0.033
    v[[0, -1], :, 2] = -0.035
    origin = np.array([0.070, -0.006, 0.130])
    basis = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    local = (v.reshape(-1, 3) - origin) @ basis.T
    for sign, corner in ((1.0, 3), (-1.0, 4)):
        view = basis @ np.array([1.0, sign, 0.0])
        idx = ref.visible_rim_vertex(local, basis, origin, 6, 0.23, view)
        assert idx == 6 * 3 + corner
    with np.testing.assert_raises(ValueError):
        ref.visible_rim_vertex(local, basis, origin, 1, 0.23, view)


def test_fractional_crossing_shift_preserves_loaded_height_and_endpoints():
    times = np.array([0.0, 0.04, 0.08, 0.12, 0.20, 0.24, 0.28, 0.32, 0.36])
    n = len(times)
    J = np.zeros((n, 9, 3))
    J[:, 1:3, 2] = 0.67
    J[:, 4:6, 2] = 0.36
    J[:, 4:6, 0] = 0.13
    J[:, 7:9, 2] = [0.08, 0.12]
    boot = np.broadcast_to(np.eye(3), (n, 2, 3, 3))
    height = np.broadcast_to([0.00006, 0.04], (n, 2))
    rays = np.broadcast_to([0.0, 1.0, 0.0], (n, 2, 3))
    indices = np.array([3.5, 4.25])
    G = np.array([[0.0, 1.0, 0.0], [0.8, 0.6, 0.0]])
    target = np.array([12.0, 7.0])
    shift = ref.clearance_shift(times, J, boot, height, rays, indices, G, target)
    np.testing.assert_array_equal(shift[[0, -1]], 0.0)
    np.testing.assert_array_equal(shift[:, 0, 2], 0.0)
    assert np.linalg.norm(shift[:, 0]) < np.linalg.norm(shift[:, 1])
    sep = shift[:, 1] - shift[:, 0]
    d = np.stack([np.interp(indices, np.arange(n), v) for v in sep.T], axis=1)
    assert np.all((d * G).sum(1) >= target - 1.0e-5)
    with np.testing.assert_raises(ValueError):
        ref.clearance_shift(times, J, boot, height, rays, indices, G, target, bound_mm=1.0)


def test_edge_loss_respects_nonuniform_clock_and_release():
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch3d")
    from calibration.program_tracking.body_tracking.exposure_action_refiner import reviewed_edge_motion

    dt = torch.tensor([0.04, 0.04, 0.08, 0.04, 0.04, 0.04], dtype=torch.float64)
    t = torch.cat([dt.new_zeros(1), dt.cumsum(0)])
    center = t.new_zeros((len(t), 2, 3))
    center[:, :, 0] = -t[:, None] * 4.0
    boot = torch.eye(3, dtype=t.dtype).expand(len(t), 2, 3, 3)
    com = center[:, 0].clone()
    on = torch.ones_like(center[:, :, 0])
    on[:, 1] = 0.0
    pair = torch.ones_like(dt)

    def loss(x):
        return reviewed_edge_motion(x, boot, com, dt, pair, on)

    assert loss(center) < 1.0e-14
    center[3, 1, 1] += 0.10
    assert loss(center) < 1.0e-14
    center[3, 0, 1] += 0.02
    center.requires_grad_()
    cost = loss(center)
    assert cost > 10.0
    cost.backward()
    assert torch.isfinite(center.grad).all()
    pair[2:4] = 0.0
    assert loss(center) < 1.0e-14


def test_rotation_costs_detect_composed_twist_and_remain_finite_at_half_turn():
    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch3d")
    from scipy.spatial.transform import Rotation
    from calibration.program_tracking.body_tracking.exposure_action_refiner import (
        trunk_rotation_loss,
        arm_rotation_loss,
    )

    R = np.broadcast_to(np.eye(3), (3, 22, 3, 3)).copy()
    R[1, [3, 6, 9]] = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    R[2, 20] = np.diag([-1.0, 1.0, -1.0])
    R[2, 21] = Rotation.from_euler("x", 179.8, degrees=True).as_matrix()
    x = torch.tensor(R, requires_grad=True)
    a, b = trunk_rotation_loss(x), arm_rotation_loss(x)
    assert a[0] == b[0] == 0 and a[1] > 1 and b[2] > 1
    (a + b).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_spin_reversals_split_nearby_holds_without_inventing_a_turn():
    import pytest

    pytest.importorskip("torch")
    from calibration.program_tracking.body_tracking.spin_tomography import signed_spin_groups

    times = np.arange(80) * 0.04
    holds = [({}, [1, 2, 3]), ({}, [7, 8]), ({"spin_sign": -1}, [10, 11]), ({"spin_sign": -1}, [64, 65])]
    groups = signed_spin_groups(holds, times, 1)
    assert [(s, len(items)) for s, items in groups] == [(1.0, 2), (-1.0, 1), (-1.0, 1)]
    with np.testing.assert_raises(ValueError):
        signed_spin_groups(holds + [(dict(spin_sign=1), [65, 66])], times, 1)


def test_motion_render_selects_one_actual_image_and_keeps_a_cut_gap():
    from calibration.program_tracking.body_tracking.exposure_body_review import motion_output_schedule

    axis = SimpleNamespace(
        sample_rows=np.array([0, 2, 3, 4]),
        row_to_state=np.array([0, 0, 2, 1, 3]),
        time_ns=np.array([9000, 9040, 9080, 9200], dtype=np.int64) * 1_000_000,
    )
    track = SimpleNamespace(
        frame=np.arange(21, 26), weight=np.ones(5), time_base=(1, 1000), motion_axis=lambda: axis
    )
    order, ticks = motion_output_schedule(track)
    assert order == {21: 0, 24: 1, 23: 2, 25: 3}
    assert ticks == [0, 40, 80, 200]
    axis.time_ns[2] += 1
    with np.testing.assert_raises(ValueError):
        motion_output_schedule(track)
    axis.time_ns[2] -= 1
    track.frame[3] = track.frame[2]
    with np.testing.assert_raises(ValueError):
        motion_output_schedule(track)


def test_correct_reviewed_wrist_on_repeats_without_swapping_elbows_or_feet():
    t = SimpleNamespace(
        frame=np.arange(6), pts=np.arange(6) * 33, exposure_frame=np.array([0, 1, 2, 2, 4, 5])
    )
    owner = np.tile(np.arange(23), (6, 1))
    correction = dict(joint="wrist", frame=2, pts=66)
    fixed = ref.crossed_arm_ownership(t, owner, [correction], [0, 5])
    np.testing.assert_array_equal(fixed[2:4, 9:11], [[10, 9], [10, 9]])
    np.testing.assert_array_equal(np.where(fixed != owner)[0], [2, 2, 3, 3])
    with np.testing.assert_raises(ValueError):
        ref.crossed_arm_ownership(t, owner, [dict(correction, pts=67)], [0, 5])
    with np.testing.assert_raises(ValueError):
        ref.crossed_arm_ownership(t, owner, [correction, dict(correction, frame=3, pts=99)], [0, 5])


def test_reviewed_duplicate_wrist_keeps_both_raw_slots_and_repeated_pts():
    t = SimpleNamespace(frame=np.arange(4), pts=np.arange(4)*33, exposure_frame=np.array([0, 1, 1, 3]))
    owner = np.tile(np.arange(23), (4, 1))
    a = dict(hand="L", frame=1, pts=33)
    result = ref.duplicate_wrists(t, owner, [a])
    np.testing.assert_array_equal(np.where(result != owner)[0], [1, 2])
    np.testing.assert_array_equal(result[1:3, 9:11], [[9, 9], [9, 9]])
    for invalid in ([dict(a, pts=34)], [a, dict(a, frame=2, pts=66)]):
        with np.testing.assert_raises(ValueError):
            ref.duplicate_wrists(t, owner, invalid)


def test_independent_edge_masks_cover_two_loaded_blades_but_exclude_pivots_releases_and_cuts():
    kin = dict(height_mm=np.zeros((5, 2)), mid_height_mm=np.zeros((4, 2)),
               motion_ns=np.arange(5) * 40000000, pair=np.array([True, True, True, False]),
               turn_deg=np.zeros((4, 2, 3)), delta_mm=np.full((4, 2, 3), 130.))
    mask = np.ones((5, 2), bool)
    release = np.zeros_like(mask)
    release[2, 0] = True
    kin["turn_deg"][1, 1, 2] = 30.
    expected = [[1, 1], [0, 0], [0, 1], [0, 0]]
    np.testing.assert_array_equal(ref.travelling_edges(kin, mask, release), expected)
    kin["mid_height_mm"][2, 1] = 12.
    assert not ref.travelling_edges(kin, mask, release)[2].any()


def test_short_flight_preserves_contact_brackets_and_rejects_different_clock(monkeypatch):
    monkeypatch.setattr(ref.ef, "primary", lambda track: np.arange(4))
    clock = np.arange(4) * 40000000
    t = SimpleNamespace(pts=np.arange(4)*40, frame=np.arange(4), shot=np.ones(4))
    q = np.tile([0., 0., 0., 1.], (4, 55, 1))
    z = dict(motion_state_ns=clock, local_quaternion=q, pelvis_world_m=np.zeros((4, 3)),
             air=np.zeros(4), event_kind=np.array(["glide"]*4, dtype="U10"), fitted_support=np.ones((4, 2)))
    c = dict(frames=t.frame, pts=t.pts, motion_ns=clock, air=np.array([False, True, True, False]),
             rows=np.arange(4), root_m=np.zeros((4, 3)), bones=np.array([1, 4, 7]), quats=q[:, [1, 4, 7]])
    out = ref.apply_short_flight(t, z, c)
    np.testing.assert_array_equal(out["fitted_support"][:, 0], [1., 0., 0., 1.])
    np.testing.assert_array_equal(out["event_kind"], ["glide", "flight", "flight", "glide"])
    assert not z["air"].any()
    for bad in (dict(c, pts=t.pts+1), dict(c, air=~c["air"])):
        with np.testing.assert_raises(ValueError):
            ref.apply_short_flight(t, z, bad)


def test_replayed_arm_transfer_retains_legs_and_rejects_an_unrelated_take():
    q = np.zeros((4, 55, 4))
    q[:, :, 3] = 1
    packet = dict(
        local_quaternion=q, contact_curve_old=np.zeros(3), motion_state_ns=np.arange(4, dtype=np.int64)
    )
    arm = np.tile([0.6, 0.0, 0.0, 0.8], (4, 6, 1))
    updates = dict(
        transfer_parent_sha256="original", arm_quaternion=arm, contact_curve_joints=np.arange(16, 22)
    )
    out = ref.restore_transfer(packet, updates, "original")
    np.testing.assert_array_equal(out["local_quaternion"][:, 16:22], arm)
    np.testing.assert_array_equal(out["local_quaternion"][:, :16], q[:, :16])
    np.testing.assert_array_equal(out["local_quaternion"][:, 22:], q[:, 22:])
    assert "contact_curve_old" not in out
    with np.testing.assert_raises(ValueError):
        ref.restore_transfer(packet, updates, "other")
    with np.testing.assert_raises(ValueError):
        ref.restore_transfer(packet, dict(updates, motion_state_ns=np.zeros(4)), "original")
    with np.testing.assert_raises(AssertionError):
        ref.verify_motion_samples(out, dict(out, motion_state_ns=np.arange(4) + 1))
