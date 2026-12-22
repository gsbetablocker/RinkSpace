import numpy as np
import pytest

from calibration.program_tracking.body_tracking.action_prior import model_windows
from calibration.program_tracking.body_tracking.exposure_body_fit import (
    ProgrammeMotion,
    primary,
    sensor_to_rect,
    timed_difference,
    torch_optical,
)
from rinkspace.exposure_camera import ExposureCamera
from rinkspace.rink_optics import project_optical


def test_minimum_height_includes_interpolated_leather():
    from calibration.program_tracking.body_tracking.exposure_body_fit import minima
    # A deliberately inverted upper crosses below a fixed sole between samples.
    model = dict(skate_mesh_local_m=np.zeros((2,4,3)),
                 skate_mesh_faces=np.array([[0,1,2]]),skate_mesh_parts=np.array(['upper']),
                 skate_upper_coefficients=np.zeros((2,2,2)),
                 skate_upper_basis_local_m=np.zeros((2,2,3,3)))
    model['skate_upper_coefficients'][1,0,1] = 1.
    model['skate_upper_basis_local_m'][0,1,2,2] = -.02
    state = {'joints':np.zeros((1,9,3)), 'rotations':np.broadcast_to(np.eye(3),(1,9,3,3))}
    pts, ids = minima(model,state,sample_index=np.array([.5]))
    np.testing.assert_allclose(pts[0,:,2],[-.01,0.])
    assert ids[0,0] == 2
    with pytest.raises(ValueError,match='fractional'):
        minima(model,state)


def test_rectification_with_skew():
    q = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1550.0,
            -0.2,
            0.03,
            943.0,
            550.0,
            0.005,
            -0.0003,
            0.0002,
            0.014,
            0.007,
        ]
    )
    xyz = np.array([[1.2, 1.0, 3.0], [-1.1, 0.5, 2.5], [0.0, -0.13, 2.0]])
    uv = project_optical(q, xyz)
    rect, _, _, K = sensor_to_rect(q, uv)
    np.testing.assert_allclose(rect, xyz[:, :2] / xyz[:, 2:] * K[0, 0] + K[:2, 2], atol=1.0e-7)


def test_differentiable_optical_projection():
    torch = pytest.importorskip("torch")
    from scipy.spatial.transform import Rotation

    q = np.array(
        [
            0.5,
            0.6,
            0.3,
            0.07,
            0.1,
            0.3,
            1550.0,
            -0.2,
            0.03,
            943.0,
            550.0,
            0.005,
            -0.0003,
            0.0002,
            0.014,
            0.007,
        ]
    )
    xyz = np.array([[1.2, 1.0, 3.0], [-1.1, 0.5, 2.5], [0.0, -0.13, 2.0]])
    R = Rotation.from_rotvec(q[3:6]).as_matrix()
    points = torch.tensor(xyz[None], requires_grad=True)
    uv = torch_optical(torch.tensor(q[None]), torch.tensor(R[None]), points)
    np.testing.assert_allclose(uv.detach().numpy()[0], project_optical(q, xyz), atol=1.0e-7)
    uv.sum().backward()
    assert torch.isfinite(points.grad).all()


def test_action_window_split_and_duplicates():
    legacy = np.arange(9) * 512
    assert np.array_equal(model_windows(dict(source_pts=legacy))[0], np.arange(9))
    pts = np.array([50, 84, 117, 117, 150, 184])
    ns = np.array([0, 40, 80, 14, 54, 94], dtype=np.int64) * 1_000_000
    data = dict(source_pts=pts, motion_ns=ns, shot=np.repeat(["one", "two"], 3))
    assert [w.tolist() for w in model_windows(data)] == [[0, 1, 2], [3, 4, 5]]
    ns[4] = ns[3]
    with pytest.raises(ValueError):
        model_windows(data)
    with pytest.raises(ValueError):
        model_windows(dict(source_pts=pts))


def test_acceleration_at_a_retimed_cut():
    t = np.array([0.1, 0.14, 0.18, 0.286, 0.326, 0.352])
    np.testing.assert_allclose(timed_difference(t) @ (3 * t * t + 2 * t + 1), 6.0, atol=1.0e-10)
    with pytest.raises(ValueError):
        timed_difference(t[::-1])


def test_motion_ik_preserves_source_observations():
    c = np.zeros((4, 16))
    c[:, 6] = 1000.0
    cam = ExposureCamera(
        frame=np.arange(4),
        pts=np.array([10, 43, 76, 110]),
        time_base=np.array([1, 1000]),
        exposure_frame=np.arange(4),
        shot=np.array(["a", "a", "b", "b"]),
        weight=np.ones(4),
        c=c,
        motion_rate=np.array([25, 1]),
        motion_tick=np.arange(5, 9, dtype=np.int64),
        delay_ms=np.array([0, 0, 66, 66], dtype=np.int64),
    )
    axis = cam.motion_axis()
    assert primary(cam).tolist() == [0, 2, 1, 3]
    knots = axis.time_ns
    clock = np.sort(np.r_[knots, (knots[1] + knots[2]) // 2])
    delta = np.zeros((5, 6, 4))
    delta[2, 0, 0] = 0.02
    z = dict(
        motion_state_ns=knots,
        local_quaternion=np.tile([0.0, 0.0, 0.0, 1.0], (4, 9, 1)),
        pelvis_world_m=np.zeros((4, 3)),
        stance_ik_curve_ns=clock,
        stance_ik_curve_delta=delta,
        stance_ik_curve_rate=np.zeros_like(delta),
    )
    motion = ProgrammeMotion.from_exposures(cam, z)
    np.testing.assert_allclose(motion.rot(motion.times), z["local_quaternion"], atol=1.0e-12)
    assert motion.rot(clock[2] / 1e9)[1, 0] == pytest.approx(0.02)
    delta[1, 0, 0] = 0.01
    with pytest.raises(ValueError, match="supported leg"):
        ProgrammeMotion.from_exposures(cam, z)


def test_exposed_lower_interval_and_ankara_compatibility():
    torch = pytest.importorskip("torch")
    from calibration.program_tracking.body_tracking.coupled_body_skate_fit import CoupledBodySkateSolver
    from calibration.program_tracking.body_tracking.coupled_local_refiner import ExposureLocalRefiner

    # Each boot spans x=4 (leather) to x=6 (steel). Exercise visible,
    # occluded, missing, and pair-only observations on the same camera.
    fit = object.__new__(ExposureLocalRefiner)
    fit.n = 4
    xy = np.zeros((4, 2, 1, 2))
    xy[:, :, 0, 0] = np.array([[5, 7], [3, 3], [6, 7], [3, 4]])
    fit._prepare_mask(dict(
        contours_uv=xy, union_uv=xy.reshape(4, 2, 2),
        mask_mode=np.array([[1, 1], [1, 0], [3, 3], [2, 2]]),
        mask_conf=np.ones((4, 2)),
        mask_outward_dir=np.tile([[1, 0], [-1, 0]], (4, 1, 1)),
    ), "cpu")
    uv = torch.tensor(np.tile([6., 0.], (4, 2, 1, 1)), dtype=torch.float32, requires_grad=True)
    up = torch.zeros((4, 2, 2))
    _, _, _, legacy = CoupledBodySkateSolver._mask_errors(fit, up, uv)
    np.testing.assert_allclose(legacy[:, :, 0].detach(), [[1, -1], [3, 0], [0, -1], [3, 2]])
    inner = (uv * (2 / 3) @ fit.dirs16_t.T).amax(2)
    _, _, _, error = fit._mask_errors(up, uv, inner=inner)
    np.testing.assert_allclose(error[:, :, 0].detach(), [[0, -1], [1, 0], [0, -1], [1, 2]])
    error.square().sum().backward()
    assert torch.isfinite(uv.grad).all()


def test_spline_on_retimed_exposures():
    pytest.importorskip("torch")
    from calibration.program_tracking.body_tracking.absolute_motion_curve import clamped_cubic_knots, greville_times
    from calibration.program_tracking.body_tracking.coupled_body_skate_fit import spline_basis_tensors

    t = np.array([1100., 1100.040, 1100.146, 1100.186, 1100.192])
    knots = clamped_cubic_knots(t)
    idx, w, _ = spline_basis_tensors(knots, len(knots)-4, t, "cpu")
    values = greville_times(knots) - t[0]
    np.testing.assert_allclose((values[idx.numpy()] * w.numpy()).sum(1), t-t[0], atol=1e-7)



def test_coupled_subframes_follow_variable_clock_and_ankle_pose():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch3d.transforms")
    from scipy.interpolate import CubicHermiteSpline
    from scipy.spatial.transform import Rotation
    from calibration.program_tracking.body_tracking.exposure_body_fit import subframe_lower_body

    t = np.array([0., .04, .08, .186, .226, .266])
    parent = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5])
    joints = np.random.default_rng(12).normal(size=(9, 3)) * .1
    U = np.tile(np.eye(3), (len(t), 9, 1, 1))
    U[:, 7] = Rotation.from_rotvec(t[:, None] * [2.1, .7, -.2]).as_matrix()
    root = np.stack((2*t, -3*t, 1.-t*t), axis=1)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float64)
    i = np.arange(len(t)-1)
    frac = np.linspace(.25, .75, len(i))
    query = t[i] + frac*np.diff(t)
    sample = np.tile([[.1, -.08, .02], [-.15, .03, .04]], (2, 1, 1))
    z, _, _, _ = subframe_lower_body(
        tensor(root), tensor(U), tensor(np.diff(t)), torch.as_tensor(i), tensor(frac),
        parent, tensor(joints), tensor(np.tile(np.eye(3), (2, 1, 1))),
        tensor(np.zeros((2, 3))), tensor(sample))
    q = Rotation.from_matrix(U[:, 7]).as_quat()
    dq = np.gradient(q, t, axis=0, edge_order=2)
    dq -= q*(dq*q).sum(1, keepdims=True)
    R = Rotation.from_quat(CubicHermiteSpline(t, q, dq)(query)).as_matrix()
    bottom = (sample[0] @ R.transpose(0, 2, 1))[..., 2].min(1)
    np.testing.assert_allclose(z[:, 0], 1-query**2+joints[7, 2]-joints[0, 2]+bottom, atol=1e-9)
    from calibration.program_tracking.body_tracking.programme_world_motion import stance_quaternion_rate
    rates = np.zeros((len(t),6,3))
    rates[1:-1,4] = [[1.2,-.5,.35],[-1.7,.7,.42],[.2,.19,.3],[-1.,.3,.6]]
    w = tensor(rates).requires_grad_(True)
    raw = np.tile([0.,0.,0.,1.],(len(t),9,1))
    raw[:,7] = q
    cfg = dict(pts=np.rint(t*1000.).astype(np.int64),time_base=np.array([1,1000]),
               local_quaternion=raw,pelvis_world_m=root,stance_local_rate_rad_s=rates)
    motion = ProgrammeMotion(cfg)
    np.testing.assert_allclose(motion.rot(t),raw,atol=1.e-9)
    test = Rotation.from_quat(motion.rot(query)[:,7]).as_matrix()
    zc,_,Rs,_ = subframe_lower_body(
        tensor(root),tensor(U),tensor(np.diff(t)),torch.as_tensor(i),tensor(frac),
        parent,tensor(joints),tensor(np.tile(np.eye(3),(2,1,1))),
        tensor(np.zeros((2,3))),tensor(sample),leg_rate=w)
    np.testing.assert_allclose(Rs[:,0].detach(),test,atol=2.e-10)
    assert (zc-z).abs().max()>.0001
    zc[:,0].sum().backward()
    assert torch.isfinite(w.grad).all() and w.grad.abs().max()>0.
    np.testing.assert_allclose(stance_quaternion_rate(raw,rates),
                               -stance_quaternion_rate(-raw,rates),atol=1.e-14)
    rates[0,1,0]=.13
    with pytest.raises(ValueError,match="tangent"):
        ProgrammeMotion(cfg)




def test_moving_upper_and_digit_segments_follow_same_time():
    """A closed translating shell gives exact distances inside and outside."""
    torch = pytest.importorskip("torch")
    from scipy.spatial import ConvexHull
    from calibration.program_tracking.body_tracking.programme_grasp import (
        flex_surface_distance, segment_hits_mesh,
    )

    v = np.stack(np.meshgrid(*[[-.02, .02]] * 3), -1).reshape(-1, 3)
    tri = v[ConvexHull(v).simplices]
    offsets = np.array([[.01, .02, -.03], [.04, -.03, .02]])
    faces = torch.from_numpy(tri[None] + offsets[:, None, None])
    rng = np.random.default_rng(101)
    sample = rng.uniform(-.03, .03, (2, 512, 3))
    sample[:, :3] = [[0, 0, 0], [.01, 0, 0], [.02, .02, .012]]
    points = torch.from_numpy(sample + offsets[:, None])
    signed = flex_surface_distance(points, faces)
    delta = np.abs(sample) - .02
    reference = (np.linalg.norm(np.maximum(delta, 0), axis=2) +
                 np.minimum(delta.max(2), 0))
    np.testing.assert_allclose(signed.numpy(), np.clip(reference, -.012, .012), atol=1.e-12)
    a = torch.tensor(offsets[:, None])
    b = a + torch.tensor([[[.06, .05, 0.]], [[0., 0., .005]]], dtype=faces.dtype)
    assert segment_hits_mesh(a, b, faces).tolist() == [[True], [False]]
    for i in range(2):
        assert segment_hits_mesh(a[i:i+1], b[i:i+1], faces[i]).item() == (i == 0)
    with pytest.raises(ValueError):
        segment_hits_mesh(a, b, faces[:1])


def test_shin_collar_deformation_keeps_rigid_plate_fixed():
    from scipy.spatial.transform import Rotation
    from calibration.program_tracking.body_tracking.programme_skate_assembly import (
        exposed_boot_vertices, refresh_shin_flex,
    )
    from calibration.program_tracking.body_tracking.programme_clearance import mesh_samples

    rest = np.zeros((12, 3))
    rest[4:6, 2] = .37
    q = np.zeros((3, 12, 4))
    q[..., 3] = 1
    q[:, 7] = Rotation.from_euler("y", [[0.], [25.], [-56.]], degrees=True).as_quat()
    basis = np.zeros((2, 2, 3, 3))
    basis[:, 0, :, 0] = .041
    seq = dict(skate_upper_motion_source='exposure_shin_relative_collar_flex_v1',
               motion_state_ns=np.array([0, 14, 40])*1_000_000, rest=rest,
               local_quaternion=q, skate_shin_slope=np.zeros((2, 2)),
               skate_mesh_local_m=np.zeros((2, 6, 3)),
               shoe_mount_basis=np.tile(np.eye(3), (2, 1, 1)),
               skate_upper_basis_local_m=basis, skate_mesh_faces=np.arange(6).reshape(2, 3),
               skate_mesh_parts=np.array(['upper', 'front_mount_plate']))
    packet = refresh_shin_flex(seq)
    coef = packet['skate_upper_coefficients']
    np.testing.assert_allclose(coef[:, 0, 0], [0., -np.tan(np.deg2rad(25)), .65], atol=1.e-7)
    v = exposed_boot_vertices(packet, np.arange(3))
    assert not np.any(v[..., 3:, :]) and not np.any(v[:, 1])
    np.testing.assert_allclose(v[:, 0, 0, 0], coef[:, 0, 0]*.041, atol=1.e-8)
    mesh = mesh_samples(packet, np.array([.5, 1., 1.5]))[0][0]
    np.testing.assert_allclose(mesh[0], v[:2, 0].mean(0))
    np.testing.assert_allclose(mesh[2], v[1:, 0].mean(0))
    np.testing.assert_allclose(exposed_boot_vertices(packet, [.5, 1., 1.5])[:, 0], mesh)
    with pytest.raises(ValueError, match='timeline'):
        exposed_boot_vertices(packet, np.array([-.01]))
    with pytest.raises(ValueError):
        refresh_shin_flex(dict(seq, motion_state_ns=np.arange(4)))


def test_registered_shin_test_uses_own_boot_and_real_segment():
    from calibration.program_tracking.body_tracking.programme_clearance import registered_leg_hits

    tri = np.array([[-.05, -.1, .1], [.05, -.1, .1], [0., .1, .1]])
    faces = np.arange(3)[None]
    J = np.zeros((3, 12, 3))
    J[:, 4:6, 2] = .31
    J[2, 4, 2] = .08
    p = J[:, 7:9]
    R = np.tile(np.eye(3), (3, 2, 1, 1))
    v = np.stack([tri, tri + [.15, 0., 0.], tri])
    hits = registered_leg_hits(J, p, R, [(v, faces), (tri+[.14, 0., 0.], faces)])
    assert list(hits) == [(7, -1)]
    np.testing.assert_array_equal(hits[(7, -1)], [0])


def test_hand_stations_follow_wrist_and_distal_axis():
    from calibration.program_tracking.body_tracking.programme_grasp import hand_stations
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(25)
    rest = rng.normal(size=(55,3))*.055
    obj = np.tile(rest,(3,1,1))
    rot = Rotation.random(3,random_state=rng).as_matrix()
    pure = hand_stations(obj, np.tile(np.eye(3),(3,55,1,1)), rest)
    carried = hand_stations(obj@rot.transpose(0,2,1)+.32, np.repeat(rot[:,None],55,axis=1),rest)
    np.testing.assert_allclose(carried,pure@rot[:,None].transpose(0,1,3,2)+.32,atol=1.e-13)
    for h in range(2):
        np.testing.assert_array_equal(pure[:,h,0],obj[:,20+h])
        for k,digit in enumerate([4,0,1,3,2]):
            f = 25+15*h+3*digit
            np.testing.assert_array_equal(pure[:,h,1+4*k:4+4*k],obj[:,f:f+3])
        length = np.linalg.norm(pure[:,h,4::4]-pure[:,h,3::4],axis=2)
        np.testing.assert_allclose(length,np.tile([.015,.014,.016,.014,.012],(3,1)))


def test_hand_guides_and_samples_use_retimed_states():
    pytest.importorskip('pytorch3d.transforms')
    from calibration.program_tracking.body_tracking.programme_grasp import gesture_tracks
    from calibration.program_tracking.body_tracking.programme_world_surface_review import interval_ticks
    cam = ExposureCamera(frame=np.arange(4),pts=np.array([10,43,76,110]),
             time_base=np.array([1,1000]),exposure_frame=np.arange(4),shot=np.array(list("aabb")),
             weight=np.ones(4), c=np.tile(np.r_[np.zeros(6),1000.,np.zeros(9)],(4,1)),
             motion_rate=np.array([25,1]),motion_tick=np.arange(5,9,dtype=np.int64),
             delay_ms=np.array([0,0,66,66],dtype=np.int64))
    packet = dict(motion_state_ns=cam.motion_axis().time_ns, rest=np.zeros((55,3)))
    i = np.arange(3)
    m = interval_ticks(packet,i,.5)
    np.testing.assert_array_equal(m-packet['motion_state_ns'][i],[7000000,13000000,7000000])
    for j,f in [(3,.25),(0,1.),(-1,.4)]:
        with pytest.raises(ValueError):
            interval_ticks(packet,np.array([j]),f)
    ref = lambda pts,dx: dict(pts=pts,wrist_mm=[dx,100,0],elbow_mm=[300,180,-10],
                           forward=[0,0,-1],dorsal=[1,0,0])
    cfg = dict(gesture_paths=[dict(hand='L',reference=0,approach_pts=[10,110],
               pts_range=[76,43],guides=[ref(76,140),ref(43,150)],fingers='spread')])
    entry = gesture_tracks(cam,packet,cfg)[0]
    np.testing.assert_array_equal(entry['ramp'],[0,1,1,0])
    np.testing.assert_allclose(entry['T'][:,0],[.14,.14,.15,.15])
    np.testing.assert_allclose(np.linalg.det(entry['R']),1.)
    cfg['gesture_paths'][0]['guides'][0]['frame'] = 1
    with pytest.raises(ValueError,match='Mismatched source frame'):
        gesture_tracks(cam,packet,cfg)
    cfg['gesture_paths'][0]['guides'][0]['frame'] = 2
    cfg['gesture_paths'][0]['guides'].reverse()
    with pytest.raises(ValueError,match='monotone'):
        gesture_tracks(cam,packet,cfg)


def test_cubic_hand_path_includes_full_chain_and_gradients():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch3d.transforms")
    from scipy.interpolate import CubicHermiteSpline
    from scipy.spatial.transform import Rotation
    from calibration.program_tracking.body_tracking.exposure_body_fit import subframe_skeleton

    t = np.array([0.,.04,.08,.094,.12,.134,.174,.280,.32])
    root = np.column_stack([t**2,-t,2*t+.2])
    parent = np.r_[-1,np.zeros(21,dtype=int)]
    parent[18],parent[20] = 16,18
    rest = np.random.default_rng(17).normal(size=(22,3))*.11
    u = np.tile(np.eye(3),(len(t),22,1,1))
    i = np.arange(len(t)-1)
    x = np.linspace(.2,.8,len(i))
    query = t[i]+x*np.diff(t)
    P = np.column_stack([query**2,-query,2*query+.2])
    R = np.tile(np.eye(3),(len(i),1,1))
    for a,k in enumerate((0,16,18,20)):
        if a:
            P += R@(rest[k]-rest[parent[k]])
        v = (t[:,None]+a*.05)*[1.5,3.4,10.1]
        q = Rotation.from_rotvec(v).as_quat()
        u[:,k] = Rotation.from_quat(q).as_matrix()
        dq = np.gradient(q,t,axis=0,edge_order=2)
        dq -= q*(dq*q).sum(1,keepdims=True)
        R = R@Rotation.from_quat(CubicHermiteSpline(t,q,dq)(query)).as_matrix()
    mat = torch.tensor(u,requires_grad=True)
    j,r = subframe_skeleton(torch.tensor(root),mat,torch.tensor(np.diff(t)),torch.tensor(i),
                              torch.tensor(x),parent,torch.tensor(rest))
    np.testing.assert_allclose(j[:,20].detach(),P,atol=2.e-12)
    np.testing.assert_allclose(r[:,20].detach(),R,atol=2.e-12)
    (j[:,20].square().sum()+r[:,20,0,2].sum()).backward()
    assert torch.isfinite(mat.grad).all()
    assert all(float(mat.grad[:,k].norm())>0 for k in (0,16,18,20))



def test_layered_interval_witnesses_register_on_solve_grid():
    from types import SimpleNamespace
    torch = pytest.importorskip('torch')
    from calibration.program_tracking.body_tracking.programme_world_contacts import LayeredContact
    from calibration.program_tracking.body_tracking.programme_world_surface_review import interval_ticks
    t = np.cumsum([123000,14000,26000,14000,40000,106000,40000,40000],dtype=np.int64)
    packet = dict(camera_sha256='cam',motion_state_ns=t)
    idx = lambda x:torch.as_tensor(x,dtype=torch.long)
    owner = SimpleNamespace(N=8,n=6,ids=np.arange(1,7),tensor=torch.as_tensor,index=idx,z=packet)
    planes = LayeredContact.__new__(LayeredContact)
    planes.interval_ids = idx([2,4])
    planes.interval_pair,planes.interval_ice = idx([0]),idx([1])
    planes.interval_witness = {}
    def probe(interval,portion):
        states = np.asarray(interval)
        n = len(states)
        return dict(parameter_sha256='test',camera_sha256='cam',state=states,
            motion_ns=interval_ticks(packet,states,portion),interval_fraction=portion,
            bones=np.tile([20,4],(n,1)),groups=np.tile([8,1],(n,1)),
            local=np.zeros((n,2,3)),normal=np.tile([1.,0.,0.],(n,1)),
            depth=np.full(n,.005),winding=np.ones(n))
    for sample in [probe([3],0.),probe([2,4,6],.5),probe([0,1,2],.25)]:
        planes.bind_witnesses(owner,sample,'test')
    # New ids absent from the endpoint broad phase must preserve the
    # previous mapping, including the first sub-frame witness list.
    assert planes.witness[0].tolist() == [2]
    assert planes.interval_ids.tolist() == [0,1,2,3,4]
    assert planes.interval_pair.tolist()==[2]
    assert planes.interval_ice.tolist()==[4]
    assert planes.interval_witness[.5][0].tolist()==[1,3]
    assert planes.interval_witness[.25][0].tolist()==[0,1]
    J = torch.zeros((5,22,3),dtype=torch.float64)
    J[1,20,0] = -.007
    J.requires_grad_()
    R = torch.eye(3,dtype=J.dtype).expand(5,22,3,3)
    cost = planes.witness_loss(J,R,3,planes.interval_witness[.5])
    cost.backward()
    assert torch.isfinite(cost) and cost>0
    assert J.grad[1,20,0]<0 and J.grad[1,4,0]>0
    assert J.grad[0].abs().max()==0 and J.grad[3].abs().max()==0
    sample['motion_ns'][0]+=1
    with pytest.raises(ValueError,match='motion clock'):
        planes.bind_witnesses(owner,sample,'test')



def test_blade_turn_rate_respects_mount_spin_and_timing():
    torch = pytest.importorskip('torch')
    pytest.importorskip('pytorch3d.transforms')
    from calibration.program_tracking.body_tracking.exposure_action_refiner import (
        blade_turn_loss, material_angular_rate)
    from scipy.spatial.transform import Rotation
    dt = torch.tensor([.04,.04,.014,.026,.014,.106,.04],dtype=torch.float64)
    angles = np.r_[0.,np.cumsum(dt.numpy())]*21.
    mount = Rotation.from_rotvec([[1.15,.26,.12],[.01,-.8,-1.65]]).as_matrix()
    def track(heading):
        r = Rotation.from_euler('z',heading).as_matrix()
        return torch.tensor(r[:,None]@mount,requires_grad=True)
    sampled = track(angles)
    w,speed = material_angular_rate(sampled,dt)
    np.testing.assert_allclose(speed.detach(),21.,atol=1.e-12)
    np.testing.assert_allclose(w[:,:,2].detach(),21.,atol=1.e-12)
    np.testing.assert_allclose(w[:,:,:2].detach(),0.,atol=1.e-12)
    use = torch.ones_like(dt)
    free = torch.zeros(len(angles))
    base = blade_turn_loss(sampled,dt,use,free)
    assert float(base.detach())<1.e-12
    changed = angles.copy()
    changed[3]-=.91
    torn = track(changed)
    bad = blade_turn_loss(torn,dt,use,free)
    assert float(bad.detach())>20
    bad.backward()
    assert torch.isfinite(torn.grad).all()
    use[2:4]=0
    assert float(blade_turn_loss(torn,dt,use,free).detach())<1.e-12
    # The gradient is defined even for a stationary foot and two
    # precisely opposing rates.
    rest = track(np.zeros_like(angles))
    blade_turn_loss(rest,dt,use,free).backward()
    assert torch.isfinite(rest.grad).all()


def test_finite_clearance_at_parallel_approach():
    torch = pytest.importorskip('torch')
    pytest.importorskip('pytorch3d.transforms')
    from calibration.program_tracking.body_tracking.exposure_action_refiner import brace_clearance
    # Axis directions become parallel when a gloved hand sweeps behind a shin.
    # Side may invert but the clearance at this approach stays 70 mm.
    for off in (-1.e-6,0.,1.e-6):
        points=torch.tensor([[0.,0.,0.],[0.,.35,0.],
                             [-.07,-.08,0.],[-.07,.14,off]],requires_grad=True,dtype=torch.float64)
        dist=brace_clearance(*points,1.)
        np.testing.assert_allclose(dist.detach(),.07,atol=2.e-10)
        dist.backward()
        assert torch.isfinite(points.grad).all()
        assert points.grad.abs().max()<=1.00001
    # Collinear but disjoint segments are outside one another.
    p=torch.tensor([[0.,0.,0.],[0.,.35,0.],[0.,.50,0.],[0.,.60,0.]])
    np.testing.assert_allclose(brace_clearance(*p,1.),.15,atol=2.e-7)
    # Preserve orientation and full amplitude for transverse crossings.
    p=torch.tensor([[0.,0.,0.],[0.,.35,0.],[.07,.15,.11],[.07,.15,-.13]])
    gap = brace_clearance(*p,1.)
    np.testing.assert_allclose([float(gap),float(brace_clearance(*p,-1.))],[.07,-.07],atol=3.e-8)



def test_bank_supported_by_steel_and_not_sole():
    from calibration.program_tracking.body_tracking.exposure_body_fit import contact_minima
    from scipy.spatial.transform import Rotation
    # Rigid boot frame origin at ankle, 48 mm half-width. At 52 deg the
    # rim touches first; frontal blade and toe heights must stay distinct.
    sample=np.array([[0,0,-.130],[.2,0,-.123],[.08,-.002,-.130],[.08,.002,-.123],
                     [0,-.048,-.09],[.2,-.048,-.09],[.08,.048,-.09],[0,.048,-.08]])
    packet=dict(skate_mesh_local_m=np.stack([sample,sample]),
                shoe_mount_basis=np.tile(np.eye(3),(2,1,1)),
                shoe_anchor_local_m=np.array([[.05,-.016,.130],[.05,.012,.130]]),
                skate_mesh_faces=np.array([[0,2,3],[1,2,3],[4,5,6],[5,6,7]]),
                skate_mesh_parts=np.array(['steel_runner','toe_pick_head','outsole','heel_block']))
    j=np.zeros((3,9,3))
    j[...,2]=.130
    R=np.tile(np.eye(3),(3,9,1,1))
    R[1,7:9]=Rotation.from_euler('x',[[52.],[-52.]],degrees=True).as_matrix()
    R[2,7:9]=Rotation.from_euler('y',38.,degrees=True).as_matrix()
    a=contact_minima(packet,dict(joints=j,rotations=R))
    np.testing.assert_allclose(a['steel_lowest'][0,:,2],0.,atol=1.e-12)
    assert np.all(a['boot_lowest'][1,:,2]<a['steel_lowest'][1,:,2]-.009)
    np.testing.assert_array_equal(a['steel_vertex'][2],[1,1])
    torch=pytest.importorskip('torch')
    pytest.importorskip('pytorch3d.transforms')
    from calibration.program_tracking.body_tracking.exposure_action_refiner import bearing_samples, bearing_heights
    A=torch.tensor(R[:,7:9],requires_grad=True)
    steel,sole=bearing_samples(packet)
    zs,zb=bearing_heights(torch.tensor(j[:,7:9]),A,torch.tensor(packet['shoe_anchor_local_m']),
                          torch.tensor(steel),torch.tensor(sole))
    for k,current in [('steel',zs),('boot',zb)]:
        np.testing.assert_allclose(current.detach(),a[k+'_lowest'][...,2],atol=1.e-12)
    (zs.square()+zb.square()).sum().backward()
    assert torch.isfinite(A.grad).all()



def test_registered_steel_web_from_ankle_coordinates():
    from calibration.program_tracking.body_tracking.programme_source_steel import registered_web
    from scipy.spatial.transform import Rotation

    basis = Rotation.from_euler("z", [[.61], [-.43]]).as_matrix()
    anchor = np.array([[.07, .01, .10], [.07, -.01, .10]])
    arc = np.array([[0., 0., .01], [.1, 0., 0.], [.2, 0., .01]])
    rails = arc[None] + np.array([[0., -.002, 0.], [0., .002, 0.]])[:, None]
    steel = np.vstack((rails.reshape(-1, 3), rails.reshape(-1, 3)+[0., 0., .018]))
    packet = dict(shoe_mount_basis=basis, shoe_anchor_local_m=anchor,
                  skate_mesh_local_m=(steel-anchor[:, None]) @ basis.swapaxes(1, 2),
                  skate_edge_local_m=(rails[None]-anchor[:, None, None]) @ basis[:, None].swapaxes(-1, -2),
                  skate_mesh_faces=np.arange(12).reshape(-1, 3),
                  skate_mesh_parts=np.repeat('steel_runner', 4))
    mid, width, height = registered_web(packet, np.array([0., .5, 1.]))
    np.testing.assert_allclose(mid, arc+[0., 0., .009], atol=1.e-12)
    assert width == pytest.approx(.004)
    assert height == pytest.approx(.018)
    packet["skate_mesh_local_m"][0, 6:, 2] += .002
    with pytest.raises(ValueError, match="inconsistent"):
        registered_web(packet, [.5])



def test_between_exposure_clearance_preserves_capture_and_mount():
    from calibration.program_tracking.body_tracking.exposure_body_fit import (
        between_exposure_clearance, minima,
    )
    from test_exposure_camera import timed

    cam = timed()
    axis = cam.motion_axis()
    t = axis.seconds
    rest = np.zeros((9, 3))
    rest[[1, 4, 7], 0] = .08
    rest[[2, 5, 8], 0] = -.08
    rest[[4, 5], 1:] = [.09, -.36]
    rest[[7, 8], 2] = -.72
    z = dict(motion_state_ns=axis.time_ns,
             pelvis_world_m=np.c_[t*0., t*0., [.88, .82, .82, .88]],
             rest=rest, parents=np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5]),
             local_quaternion=np.tile([0., 0., 0., 1.], (len(t), 9, 1)),
             mount_local_m=np.zeros((2, 6, 3)), skate_mesh_local_m=np.tile([0., 0., -.1], (2, 1, 1)),
             mass_ids=np.array([0]), mass_offsets=np.zeros((1, 3)), mass_fraction=np.ones(1))
    old = ProgrammeMotion.from_exposures(cam, z)
    mid = np.array([(t[1]+t[2])*.5])
    assert minima(z, old(mid))[0][:, :, 2].max() < -.001
    repaired = between_exposure_clearance(cam, z, sub=16)
    new = ProgrammeMotion.from_exposures(cam, repaired)
    np.testing.assert_allclose(new(t)['joints'], old(t)['joints'], atol=1.e-10)
    np.testing.assert_allclose(new(mid)['rotations'][:, 7:9], old(mid)['rotations'][:, 7:9], atol=1.e-10)
    np.testing.assert_allclose(new(mid)['joints'][:, 0], old(mid)['joints'][:, 0], atol=1.e-10)
    np.testing.assert_allclose(minima(z, new(mid))[0][:, :, 2], 0., atol=1.e-8)
    with pytest.raises(ValueError, match="uncorrected"):
        between_exposure_clearance(cam, repaired)



def test_free_boot_source_reread_preserves_stance_and_hardware():
    pytest.importorskip("pytorch3d.transforms")
    from calibration.program_tracking.body_tracking.exposure_body_fit import refine_free_boot

    frames = np.arange(11)
    cam = np.zeros((11, 16))
    cam[:, 6] = 1600.
    clock = ExposureCamera(
        frame=frames, pts=frames * 40, time_base=np.array([1, 1000]),
        exposure_frame=frames, shot=np.repeat("test", len(frames)), weight=np.ones(11),
        c=cam, motion_rate=np.array([25, 1]), motion_tick=frames.astype(np.int64),
        delay_ms=np.zeros(11, dtype=np.int64),
    )
    rest = np.zeros((15, 3))
    rest[[1, 4, 7], 0] = .08
    rest[[2, 5, 8], 0] = -.08
    rest[4:6, 2] = -.36
    rest[7:9, 2] = -.72
    rest[[3, 6, 9, 12], 2] = [.1, .2, .3, .43]
    upper = np.array([[x, y, z] for x in (-.055, 0., .06, .14)
                      for y,z in [(-.04,-.08),(.04,-.08),(.04,0.),(.04,.08),(-.04,.08),(-.04,0.)]])
    steel = np.array([[-.08, 0., -.14], [.15, 0., -.14], [.17, 0., -.12]])
    packet = dict(
        motion_state_ns=clock.motion_axis().time_ns, rest=rest,
        parents=np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9]),
        pelvis_world_m=np.tile([0.,0.,4.], (11,1)),
        local_quaternion=np.tile([0.,0.,0.,1.],(11,15,1)),
        mount_local_m=np.zeros((2,6,3)), mass_ids=np.array([0]),
        mass_offsets=np.zeros((1,3)), mass_fraction=np.ones(1),
        shoe_mount_basis=np.tile(np.eye(3),(2,1,1)),
        skate_mesh_local_m=np.tile(np.vstack((upper,steel)),(2,1,1)),
        skate_mesh_faces=np.arange(27).reshape(-1,3),
        skate_mesh_parts=np.array(["upper"]*8+["toe_pick_head"]),
        skate_lip_index=2, skate_upper_rings=4, skate_shin_slope=np.zeros((2,2)),
        skate_upper_motion_source="exposure_shin_relative_collar_flex_v1",
        skate_upper_basis_local_m=np.zeros((2,2,24,3)),
        skate_edge_local_m=np.tile(steel[:2],(2,2,1,1)),
    )
    marks = [dict(foot="R", shot="test", frame=5, pts=200, region="tail", uv=[-54.,0.], weight=1.)]
    new = refine_free_boot(clock, packet, marks, steps=30, pelvis_fit=True)
    def state(z):
        mo = ProgrammeMotion.from_exposures(clock,z)
        return mo(mo.times)
    a,b = state(packet),state(new)
    np.testing.assert_allclose(a["joints"][:,[4,7]], b["joints"][:,[4,7]], atol=1e-10)
    np.testing.assert_allclose(a["rotations"][:,7], b["rotations"][:,7], atol=1e-10)
    np.testing.assert_array_equal(packet["skate_edge_local_m"], new["skate_edge_local_m"])
    def residual(z):
        tail = z["joints"][5,8]+z["rotations"][5,8] @ steel[0]
        return abs(1600*tail[0]/tail[2]+54.)
    assert residual(b) < residual(a)
    with pytest.raises(ValueError, match="source exposure"):
        refine_free_boot(clock, packet, [dict(marks[0],frame=4)])


def test_ground_track_clips_before_projection_without_changing_fit():
    from types import SimpleNamespace
    from calibration.program_tracking.body_tracking.exposure_body_review import _ground_track

    camera = SimpleNamespace(c=np.zeros((1, 16)))
    camera.c[0, :3] = [0., 0., 1.]
    camera.c[0, 3] = np.pi/2
    camera.c[0, 6] = 80.
    camera.c[0, 9:11] = [100., 70.]
    times = np.array([.02, .04, .08, .12])
    path = np.array([[0., -1., .7], [0., 0., .7], [0., 3., .7], [.25, 4., .7]])
    pose = dict(com=path.copy())
    raw = np.zeros((160, 200, 3), np.uint8)
    result, marks = _ground_track(raw, camera, 0, times, path, pose, 3, 1.)
    assert result.any() and not raw.any()
    np.testing.assert_array_equal(path, pose["com"])
    expected = project_optical(camera.c[0], np.array([[.25, 4., 0.], [.25, 4., .7]]))
    np.testing.assert_array_equal(marks, expected.round().astype(np.int32))



def test_grip_sign_uses_closed_volume_but_distance_uses_open_leather():
    """An oblique ray from the outside can escape through the open sole."""
    torch = pytest.importorskip("torch")
    from calibration.program_tracking.body_tracking.skate_binding import upper_topology
    from calibration.program_tracking.body_tracking.programme_grasp import (
        flex_surface_distance, upper_sign_faces,
    )

    # Three rings and a separate tongue. The open collar covers the first span.
    faces, _ = upper_topology(4, 1)
    closed = upper_sign_faces(faces, 4)
    assert closed.max() == 23
    vertices = np.array([[x, y, z] for x in [0., .04, .08, .12] for y, z in
                         [(-.03, 0.), (.03, 0.), (.03, .04), (.02, .065),
                          (-.02, .065), (-.03, .04)]])
    vertices = np.vstack([vertices, vertices[[10, 9, 21, 22]]])
    open_mesh = torch.tensor(vertices[faces][None])
    volume = torch.tensor(vertices[closed][None])
    pts = torch.tensor([[[.04, -.06, .005], [.04, -.028, .005],
                         [.02, .0, -.001], [.02, .0, .066]]], dtype=torch.float64)
    raw = flex_surface_distance(pts, open_mesh)
    assert raw[0, 0] < 0.
    accurate = flex_surface_distance(pts, open_mesh, sign_faces=volume)
    np.testing.assert_allclose(accurate, [[.012, -.002, .012, .012]], atol=1.e-12)
    with pytest.raises(ValueError):
        upper_sign_faces(faces[1:], 4)
    with pytest.raises(ValueError):
        flex_surface_distance(pts, open_mesh, sign_faces=volume[0])



def test_grounded_seed_selects_the_same_exposures_for_all_anatomical_masks():
    torch = pytest.importorskip("torch")
    from calibration.program_tracking.body_tracking.coupled_local_refiner import CoupledLocalRefiner
    solver = object.__new__(CoupledLocalRefiner)
    kept = torch.tensor([2, 5, 8])
    fields = ("flight_lock_t", "spin_flexibility_t", "sit_spin_fold_t", "spread_eagle_turnout_t",
              "overhead_collar_t", "layback_flex_t", "toepick_plantar_t", "side_boot_ank_t")
    for name in fields:
        values = torch.arange(10)
        if name in ("toepick_plantar_t", "side_boot_ank_t"):
            values = torch.stack([values, values + 1], dim=1)
        setattr(solver, name, values)
    solver.sit_spin_fold_t = None
    local = solver._anatomy_window(kept)
    assert local.sit_spin_fold_t is None
    for name in fields:
        original = getattr(solver, name)
        if original is not None:
            assert original.shape[0] == 10
            assert torch.equal(getattr(local, name), original[kept])
    local.toepick_plantar_t = torch.zeros((3, 2))
    assert solver.toepick_plantar_t.shape == (10, 2)
