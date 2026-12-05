import numpy as np
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.continuous_skate_mount import (
    ContinuousSkateMount, _swing, _unit, body_fit_rotation_branches,
)


def test_filmed_world_pose_keeps_native_exposures_with_metric_subframe_shift():
    from types import SimpleNamespace
    from calibration.program_tracking.body_tracking.mounted_checkpoint import with_filmed_pose

    class Reference:
        pass

    def identity(times):
        return np.broadcast_to([0.,0.,0.,1.],(len(times),55,4)).copy()

    sec=np.arange(4)*.02
    ref=Reference()
    ref.seed=SimpleNamespace(rot=identity)
    ref.body=SimpleNamespace(parents=np.arange(22)-1)
    ref.binding=SimpleNamespace(ratio=1.3)
    model=SimpleNamespace(pts=12800+np.arange(4)*256,time_base=(1,12800),start=1.,end=1.06,ref=ref)
    body=identity(sec)[:,:22]
    root=np.column_stack((sec,sec*0,sec*2))
    old=with_filmed_pose(model,sec,body,root,world_axes=True)
    changes=np.zeros((13,3))
    changes[6]=[-.001,.002,.0004]
    new=with_filmed_pose(model,sec,body,root,world_axes=True,root_subframe_shift_m=changes)
    np.testing.assert_array_equal(new.ref.at(sec)['P'],old.ref.at(sec)['P'])
    observed=new.ref.at(.03)
    previous=old.ref.at(.03)
    np.testing.assert_allclose(observed['P'][0]-previous['P'][0],changes[6]/1.3,atol=1e-12)
    for key in ('Q','local_R','hand_local_R','skate_relative_R'):
        np.testing.assert_array_equal(observed[key],previous[key])
    changes[4,1]=.01
    with np.testing.assert_raises_regex(ValueError,'preserve every native exposure'):
        with_filmed_pose(model,sec,body,root,world_axes=True,root_subframe_shift_m=changes)


def test_swing_reaches_opposite_and_nearly_opposite_target_directions():
    a = _unit(np.array([[1., 0., 0.], [1., 2., 3.], [0., 1., 0.], [0., 0., 1.]]))
    b = -a.copy()
    b[2, 0] = 1.e-15
    b[3] = [0., .4, .6]
    b = _unit(b)
    rotation = _swing(a, b)
    np.testing.assert_allclose((rotation @ a[..., None])[..., 0], b, atol=2.e-14)
    np.testing.assert_allclose(rotation.swapaxes(-1, -2) @ rotation, np.broadcast_to(np.eye(3), rotation.shape), atol=1.e-14)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1.e-14)
    np.testing.assert_allclose(_swing(a, a), np.broadcast_to(np.eye(3), rotation.shape), atol=1.e-14)
    np.testing.assert_allclose(_swing(a[0], b[0]) @ a[0], b[0], atol=1.e-14)


def test_absolute_root_derivatives_include_pelvis_only_mount():
    from types import SimpleNamespace
    from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, clamped_cubic_knots
    from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference

    seconds = np.array([0., .5, 1.])
    rotations = np.broadcast_to(np.eye(3), (4, 22, 3, 3)).copy()
    rotations[:, 4:6] = Rotation.from_rotvec([.8, 0., 0.]).as_matrix()
    curve = AbsoluteMotionCurve(clamped_cubic_knots([0., 1.]), np.zeros((4, 3)), rotations)
    reference = absolute_reference(SimpleNamespace(hand_curves=None, parent=SimpleNamespace()), curve)
    times = np.array([.17, .39, .63, .84])
    for order in (1, 2):
        np.testing.assert_array_equal(reference.root_derivative(times, order), 0.)

    packet = dict(
        csk_seconds=seconds,
        csk_bones=np.array([[[.09, 0., 0.], [-.09, 0., 0.]],
                           [[0., -.39, 0.], [0., -.39, 0.]],
                           [[0., -.36, 0.], [0., -.36, 0.]]]),
        csk_mount=np.broadcast_to(np.eye(3), (2, 3, 3)), csk_anchor=np.zeros((2, 3)),
        csk_ratio=np.array(1.3), csk_affected=np.zeros((3, 2)),
        csk_pole=np.broadcast_to([1., 0., 0.], (3, 2, 3)),
        csk_sample_times=np.broadcast_to(seconds[:, None], (3, 2)),
        csk_origin=np.zeros((3, 2, 3)), csk_rotation=np.broadcast_to(np.eye(3), (3, 2, 3, 3)),
    )
    mount = ContinuousSkateMount(packet)
    reference.continuous_skate_mount = mount
    for order in (1, 2):
        np.testing.assert_array_equal(reference.root_derivative(times, order), 0.)
    mount.set_pelvis_offset(seconds, [[0., 0., 0.], [.008, -.01, .005], [0., 0., 0.]])
    assert not mount.jump_curves
    step = 1.e-4
    before, center, after = (reference.at(times + offset)['P'] for offset in (-step, 0., step))
    numerical = {1: (after-before)/(2*step), 2: (after-2*center+before)/step**2}
    for order in (1, 2):
        assert np.linalg.norm(numerical[order]) > .01
        np.testing.assert_allclose(reference.root_derivative(times, order), numerical[order], atol=2.e-8)

    # A solved absolute trajectory owns the intervals between native samples.
    # Both the compact skate query and the full articulated replay must agree.
    packet['csk_solved_root_m']=np.column_stack((seconds,2*seconds,seconds*0))
    quaternion=np.zeros((3,22,4))
    quaternion[...,3]=1.
    quaternion[:,4]=Rotation.from_rotvec(np.column_stack((seconds,0*seconds,0*seconds))).as_quat()
    packet['csk_solved_local_quaternion']=quaternion
    mount=ContinuousSkateMount(packet)
    reference.continuous_skate_mount=mount
    full=reference.at(times)
    compact=mount.apply(times,dict(rotations=np.empty((len(times),7,3,3))),list(range(1,7)))
    expected=np.column_stack((times,2*times,0*times))/1.3
    np.testing.assert_allclose(full['P'],expected)
    np.testing.assert_allclose(compact['P'],expected)
    np.testing.assert_allclose(compact['local_R'],full['local_R'][:,[0,1,3,4,6,7]])
    np.testing.assert_allclose(reference.root_derivative(times,1),np.broadcast_to([1.,2.,0.],expected.shape)/1.3)
    np.testing.assert_allclose(reference.root_derivative(times,2),0.,atol=1e-12)

    # An existing angular correction can use its own sub-exposure clock.
    # The fit must compose on that motion without replacing its controls.
    old_times = np.array([0., .23, .5, .735, 1.])
    old_angles = np.zeros((len(old_times), 22, 3))
    old_angles[:, 4, 0] = .22
    packet.update(csk_whole_body_seconds=old_times, csk_whole_body_angles=old_angles,
                  csk_whole_body_shift_m=np.zeros((len(old_times), 3)),
                  csk_whole_body_angle_intervals=[[.23, .735]])
    reference.continuous_skate_mount = ContinuousSkateMount(packet)
    original = reference.at(times)
    fit_angles = np.zeros((2, len(seconds), 22, 3))
    fit_angles[0, :, 4, 1] = -.19
    fit_angles[1, :, 4, 2] = .09
    shift = np.zeros((2, len(seconds), 3))
    shift[0, :, 2] = seconds**2
    shift[1, :, 2] = seconds*.12
    packet.update(csk_body_fit_seconds=seconds, csk_body_fit_angles=fit_angles,
                  csk_body_fit_shifts_m=shift)
    mount = ContinuousSkateMount(packet)
    reference.continuous_skate_mount = mount
    changed = reference.at(times)
    expected_knee = (original['local_R'][:, 3] @ Rotation.from_rotvec([0., -.19, 0.]).as_matrix()
                     @ Rotation.from_rotvec([0., 0., .09]).as_matrix())
    np.testing.assert_allclose(changed['local_R'][:, 3], expected_knee, atol=1.e-14)
    np.testing.assert_allclose(mount.solved_state(times, compact=True)['local_R'][:, 2], expected_knee, atol=1.e-14)
    np.testing.assert_allclose(changed['P'] - original['P'], mount.body_fit_displacement(times, 0))
    numerical = (reference.at(times + step)['P'] - reference.at(times - step)['P']) / (2*step)
    np.testing.assert_allclose(reference.root_derivative(times, 1), numerical, atol=1.e-8)

    original_native = reference.at(seconds)
    between = np.zeros((4 * (len(seconds) - 1) + 1, 3))
    between[2] = [.002, -.001, .003]
    packet["csk_body_subframe_shift_m"] = between
    reference.continuous_skate_mount = ContinuousSkateMount(packet)
    np.testing.assert_array_equal(reference.at(seconds)["P"], original_native["P"])
    midpoint = seconds[:2].mean()
    base_midpoint = mount.solved_state([midpoint])
    adjusted = reference.at(np.array([midpoint]))
    np.testing.assert_allclose(adjusted["P"] - base_midpoint["P"], between[[2]] / 1.3, atol=1e-14)
    np.testing.assert_array_equal(adjusted["local_R"], base_midpoint["local_R"])
    velocity = (reference.at(times + step)["P"] - reference.at(times - step)["P"]) / (2*step)
    np.testing.assert_allclose(reference.root_derivative(times, 1), velocity, atol=1e-8)

    fit_angles[0, :, 8, 0] = [np.pi-.06, -np.pi+.06, -np.pi+.18]
    old_branch = ContinuousSkateMount(packet)
    branches = body_fit_rotation_branches(fit_angles)
    assert np.argwhere(branches).tolist() == [[0, 8]]
    packet['csk_body_fit_rotation_branches'] = branches
    continuous = ContinuousSkateMount(packet)
    np.testing.assert_allclose(continuous.solved_state(seconds)['rotations'],
                               old_branch.solved_state(seconds)['rotations'], atol=1e-14)
    sample = np.linspace(0., .5, 51)
    rotation = continuous.solved_state(sample)['rotations'][:, 8]
    arc = Rotation.from_matrix(rotation[:-1].swapaxes(-1, -2) @ rotation[1:]).magnitude()
    assert arc.max() < .004

    # A scoped layer preserves the old pose and its derivatives, including
    # between the native exposures on either side of the fitted action.
    clock = np.linspace(0., 1., 11)
    inherited_angles = np.zeros((1, len(clock), 22, 3))
    inherited_angles[0, :, 4, 0] = .25 * clock
    inherited_shift = np.zeros((1, len(clock), 3))
    inherited_shift[0, :, 2] = .03 * clock**2
    packet.pop('csk_body_fit_rotation_branches')
    packet.update(csk_body_fit_seconds=clock, csk_body_fit_angles=inherited_angles,
                  csk_body_fit_shifts_m=inherited_shift)
    inherited = ContinuousSkateMount(packet)
    angles = np.concatenate((inherited_angles, np.zeros_like(inherited_angles)))
    shift = np.concatenate((inherited_shift, np.zeros_like(inherited_shift)))
    angles[1, 4:7, 7, 1] = [.06, .11, .05]
    shift[1, 4:7, 2] = [.002, .004, .002]
    packet.update(csk_body_fit_angles=angles, csk_body_fit_shifts_m=shift,
                  csk_body_fit_local_layers=np.array([False, True]))
    scoped = ContinuousSkateMount(packet)
    outside = np.array([.025, .124, .29, .30, .70, .72, .94])
    for key in ('P', 'rotations'):
        np.testing.assert_allclose(scoped.solved_state(outside)[key], inherited.solved_state(outside)[key], atol=1.e-14)
    for order in (0, 1, 2):
        np.testing.assert_allclose(scoped.body_fit_displacement(outside, order),
                                   inherited.body_fit_displacement(outside, order), atol=1.e-13)
    np.testing.assert_allclose(scoped.solved_state(clock[[5]])['P'] - inherited.solved_state(clock[[5]])['P'],
                               [[0., 0., .004/1.3]], atol=1.e-14)



def test_pelvis_refinement_preserves_world_skates_in_full_and_compact_queries():
    mount = ContinuousSkateMount.__new__(ContinuousSkateMount)
    mount.ratio = 1.3
    mount.jump_curves = []
    mount.bones = np.array([
        [[.09, 0, 0], [-.09, 0, 0]],
        [[0, -.39, 0], [0, -.39, 0]],
        [[0, -.36, 0], [0, -.36, 0]],
    ])
    mount.set_pelvis_offset([0., .1, .2], [[0., 0., 0.], [.008, -.01, .005], [0., 0., 0.]])
    times = np.array([-.01, 0., .045, .1, .145, .2, .22])
    root = np.zeros((len(times), 3))
    full = np.broadcast_to(np.eye(3), (len(times), 22, 3, 3)).copy()
    full[:, 0] = Rotation.from_rotvec([.2, .3, -.1]).as_matrix()
    full[:, 4:6] = Rotation.from_rotvec([[.8, 0., 0.], [.67, 0., 0.]]).as_matrix()
    full[:, 7:9] = Rotation.from_rotvec([-.21, .19, .22]).as_matrix()
    ids = [0, 1, 2, 4, 5, 7, 8]
    compact = full[:, ids].copy()

    def ankles(p, r):
        q = r[:, :1]
        h = q @ r[:, 1:3]
        k = h @ r[:, 3:5]
        offsets = sum((a @ v[..., None])[..., 0] for a, v in zip((q, h, k), mount.bones))
        return (p[:, None] + offsets) * mount.ratio, k @ r[:, 5:7]

    original_position, original_rotation = ankles(root, compact)
    narrow_p = root.copy()
    mount.apply_pelvis_offset(times, root, full, ids[1:])
    mount.apply_pelvis_offset(times, narrow_p, compact, list(range(1, 7)))
    np.testing.assert_allclose(full[:, ids], compact, atol=1.e-13)
    np.testing.assert_array_equal(root, narrow_p)
    np.testing.assert_allclose(ankles(narrow_p, compact)[0], original_position, atol=1.e-12)
    np.testing.assert_allclose(ankles(narrow_p, compact)[1], original_rotation, atol=1.e-12)
    np.testing.assert_array_equal(root[[0, 1, -2, -1]], 0.)
    np.testing.assert_allclose(mount.jump_position_derivative(times[2:5], 1),
                               mount.pelvis_offset(times[2:5], 1) / mount.ratio)


def test_endpoint_twist_preserves_ankle_rotation_and_leg_endpoints_between_frames():
    mount = ContinuousSkateMount.__new__(ContinuousSkateMount)
    mount.sec = np.array([0., .02, .04, .06, .08])
    mount.bones = np.array([[[.1, 0., 0.], [-.1, 0., 0.]],
                            [[0., -.40, 0.], [0., -.40, 0.]],
                            [[0., -.37, 0.], [0., -.37, 0.]]])
    twist = np.zeros((5, 2, 2))
    twist[1:4] = [[.4, -.2], [-.3, .12]]
    mount.set_endpoint_twist(twist)
    clock = np.arange(0., .081, .005)
    rotations = np.broadcast_to(np.eye(3), (len(clock), 7, 3, 3)).copy()
    rotations[:, 3:5] = Rotation.from_rotvec([[.6, 0., .12], [.75, 0., -.07]]).as_matrix()
    changed = rotations.copy()
    mount.apply_endpoint_twist(clock, changed, list(range(1, 7)))

    def endpoints(r):
        thigh = r[:, 1:3]
        shin = thigh@r[:, 3:5]
        return ((thigh@mount.bones[1, :, :, None])[...,0],
                (shin@mount.bones[2, :, :, None])[...,0], shin@r[:, 5:7])

    assert not np.allclose(rotations, changed)
    for original, fitted in zip(endpoints(rotations), endpoints(changed), strict=True):
        np.testing.assert_allclose(original, fitted, atol=2e-14)
