from types import SimpleNamespace

import numpy as np
import pytest

from calibration.program_tracking.body_tracking import exposure_action_trial as trial


def samples():
    return dict(frame=np.arange(21, 33), pts=101+np.arange(12)*40,
                motion_index=np.array([0,1,2,3,4,5,5,6,7,8,9,10]))


def span(i, j):
    return dict(frame_range=[21+i,21+j], pts_range=[101+40*i,101+40*j])


def test_hip_reach_uses_both_unordered_runner_ends_at_arbitrary_depth():
    cam = np.zeros(16)
    cam[:3] = [0.,0.,2.]
    cam[3] = np.pi
    cam[6:9] = [1000.,0.,0.]
    cam[9:11] = [960.,540.]
    hip = np.array([0.,0.,1.])
    ends = np.array([[-.06,0.,-.08],[.12,0.,-.09]])
    # A ray through [0.6, 0, -0.8] has perpendicular distance .6
    # from the hip. The longer leg-to-end reach is .4 + .15.
    uv = np.array([[1710.,540.],[960.,540.]])
    a,b = trial.runner_reach(cam,hip,.4,ends,uv)
    assert a == pytest.approx(50.)
    assert 0. < b < a
    np.testing.assert_allclose(trial.runner_reach(cam,hip,.4,ends,uv[::-1]),[a,b])
    assert trial.runner_reach(cam,hip,.5,ends,uv)[0] < 0.


def test_shared_clock_is_not_a_second_unknown():
    y = samples()
    live = trial.window_ids(y, dict(windows=[span(1,7)]), 11)
    np.testing.assert_array_equal(live, [-1,0,0,0,0,0,0,-1,-1,-1,-1])
    with pytest.raises(ValueError, match="separate"):
        trial.window_ids(y, dict(windows=[span(0,5),span(6,11)]), 11)


def test_native_clock_binds_observations_and_both_window_ends():
    y = samples()
    y.update(rows=np.arange(12), time_base=np.array([1,1000]), shot=np.array([1]*6+[2]*6),
             motion_ns=np.arange(11)[y["motion_index"]]*40_000_000)
    axis = SimpleNamespace(sample_rows=np.arange(11,-1,-1), row_to_state=y["motion_index"],
                           time_ns=np.arange(11)*40_000_000)
    track = SimpleNamespace(**{k:y[k] for k in ("frame","pts","time_base","shot")},
                            motion_axis=lambda:axis)
    rows, ids = trial.aligned(track, y)
    np.testing.assert_array_equal(rows,y["rows"])
    np.testing.assert_array_equal(ids,y["motion_index"])
    with pytest.raises(AssertionError):
        trial.aligned(track,dict(y,pts=y["pts"]+1))
    with pytest.raises(ValueError,match="native"):
        trial.interval(y,dict(span(1,9),pts_range=[141,462]))
    with pytest.raises(ValueError,match="native"):
        trial.interval(y,span(1,13))


@pytest.mark.parametrize("index", [[0,1,2,4,5,6],[0,1,2,3,4,11],[-1,0,1,2,3,4]])
def test_gap_or_invalid_state_cannot_enter_window(index):
    y = samples()
    y["motion_index"][:6] = index
    with pytest.raises(ValueError):
        trial.window_ids(y,dict(windows=[span(0,5)]),11)


def curve(t, value):
    a = np.full((len(t),6,4),value,dtype=float)
    return dict(motion_state_ns=np.array([0,10,20,30,40]),
                stance_ik_curve_ns=np.array(t),stance_ik_curve_delta=a,
                stance_ik_curve_rate=-a)


def test_splice_retains_knots_and_derivatives_outside_trial():
    old = curve([0,1,10,14,20,30,38,40],1)
    new = curve([0,3,10,19,20,21,27,30,35,40],2)
    out = trial.restore_intervals(old,new,np.array([False,True,True,False]))
    np.testing.assert_array_equal(out["stance_ik_curve_ns"],[0,1,10,19,20,21,27,30,38,40])
    want = np.array([1,1,1,2,2,2,2,1,1,1])
    np.testing.assert_array_equal(out["stance_ik_curve_delta"][:,0,0],want)
    np.testing.assert_array_equal(out["stance_ik_curve_rate"][:,0,0],-want)
    with pytest.raises(ValueError):
        trial.restore_intervals(old,new,np.array([False,True]))
    with pytest.raises(ValueError):
        trial.restore_intervals(old,curve([0,10,30,40],2),np.ones(4,bool))


def test_contact_endpoints_hide_a_gap_and_a_reversing_skid():
    class Motion:
        times = np.array([0., .04])
        packet = dict(skate_mesh_parts=np.array(["steel_runner", "upper"]),
                      skate_mesh_faces=np.array([[0, 1, 2], [3, 4, 5]]),
                      skate_mesh_local_m=np.zeros((2, 6, 3)), shoe_mount_basis=np.eye(3))

        def __call__(self, times):
            pose = np.zeros((len(times), 9, 3))
            wave = np.sin(times*np.pi/.04)
            pose[:, 7, 2] = wave*.015
            pose[:, 8, 1] = wave*.004
            return dict(joints=pose, rotations=np.broadcast_to(np.eye(3), (len(times), 9, 3, 3)))

    motion = Motion()
    motion.packet["skate_mesh_local_m"][:, 3:, 2] = -.1
    report = trial.material_intervals(motion, np.array([0]), 40)
    np.testing.assert_allclose(report[0, :, :3], [[0., 15., 0.], [8., 0., 0.]], atol=1.e-9)
    with pytest.raises(ValueError):
        trial.material_intervals(motion, np.array([0]), 0)
