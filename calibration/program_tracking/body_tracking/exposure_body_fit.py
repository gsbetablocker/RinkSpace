"""Body and rigid skates on a frozen layered exposure camera.

Keep measurements in sensor coordinates and solve dynamics on the sorted,
distinct capture times. The source clock always indexes the video.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import median_filter, gaussian_filter1d
from rinkspace.exposure_camera import ExposureCamera
from .rebuild_prepare import digest, load
from .programme_world_motion import shaped_body, make_quat, ProgrammeMotion, evaluate_fk


def frozen_camera(binding):
    binding = Path(binding)
    lock = json.loads(binding.read_text("utf8"))
    base = binding.parent
    for key, hashed in [
        ("registration", "registration_sha256"),
        ("timeline", "sha256"),
        ("basis", "basis_sha256"),
    ]:
        if digest(base / lock[key]) != lock[hashed]:
            raise ValueError("Frozen binding changed: " + key)
    reg = json.loads((base / lock["registration"]).read_text("utf8"))
    if (
        any(
            reg[k] != lock[k] for k in ("status", "source_sha256", "scene_sha256", "sha256", "motion_clock")
        )
        or lock["status"] != "frozen"
    ):
        raise ValueError("Inconsistent camera freeze")
    track = ExposureCamera.load(base / lock["timeline"])
    expected_rate = reg.get("motion_clock", {}).get("motion_rate", [25, 1])
    if not np.array_equal(track.motion_rate, expected_rate):
        raise ValueError(f"Expected {expected_rate} motion_rate, got {track.motion_rate.tolist()}")
    return reg, track


def sensor_to_rect(q, uv):
    import cv2

    fx = q[6]
    fy = fx * (1 + q[14])
    focal = np.sqrt(fx * fy)
    K = np.array([[fx, 0, q[9]], [0, fy, q[10]], [0, 0, 1.0]])
    P = K.copy()
    P[0, 0] = P[1, 1] = focal
    d = q[[7, 8, 12, 13, 11]]
    points = np.array(uv, dtype=float)
    points[:, 0] -= fx * q[15] * (points[:, 1] - q[10]) / fy
    uv0 = cv2.undistortPointsIter(points[:, None], K, d, None, P, (3, 20, 1.0e-10))[:, 0]
    return uv0, K, d, P


def prepare_prior(track, frames, pix, path):
    """One rectified crop per *shot* exposure. The fit also sees all repeats."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    cv2.setNumThreads(1)
    axis = track.motion_axis()
    rows = np.sort(axis.sample_rows)
    idx = track.frame - track.frame.min()
    np.testing.assert_array_equal(pix["pts"][idx], track.pts)
    np.testing.assert_array_equal(pix["frame"][idx], track.frame)
    boxes = pix["boxes"]
    obs = pix["whole"][:, :17]
    rgb = np.empty((len(rows), 256, 256, 3), np.uint8)
    kps = np.zeros((len(rows), 17, 3), np.float32)
    roi = np.zeros((len(rows), 3), np.float32)
    intr = np.zeros((len(rows), 3, 3))

    def prep(j):
        r = rows[j]
        u = idx[r]
        q = track.c[r]
        x, y, X, Y = boxes[u]
        xy, K, d, P = sensor_to_rect(
            q, np.r_[[[x, y], [x, Y], [X, y], [X, Y]], np.nan_to_num(obs[u, :, :2])]
        )
        valid = np.isfinite(obs[u]).all(1) & (obs[u, :, 2] > 0.22)
        kps[j, valid, :2] = xy[4:][valid]
        kps[j, valid, 2] = obs[u, valid, 2]
        intr[j] = P
        mi = xy[:4].min(0)
        ma = xy[:4].max(0)
        side = 1.2 * (ma - mi).max()
        cen = (mi + ma) * 0.5
        roi[j] = [*cen, side]
        A = np.eye(3)
        A[:2, :2] *= 255.0 / side
        A[:2, 2] = 127.5 - cen * 255.0 / side
        a, b = cv2.initUndistortRectifyMap(K, d, None, A @ P, (256, 256), cv2.CV_32FC1)
        a += q[15] / (1 + q[14]) * (b - q[10])
        small = cv2.remap(frames[u], a, b, cv2.INTER_LINEAR)
        rgb[j] = small[:, :, ::-1]

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(prep, range(len(rows))))
    np.savez(
        path,
        rgb_crop256=rgb,
        source_pts=track.pts[rows],
        time_base=track.time_base,
        motion_ns=track.motion_ns[rows],
        shot=track.shot[rows],
        layer_row=rows,
        camera_sha256=pix["camera_sha256"],
        rect_coco17=kps,
        bbox_rect_xys=roi,
        K_rect=intr,
        R_w2c=Rotation.from_rotvec(track.c[rows, 3:6]).as_matrix(),
    )


def subject_rig(initial, height, length, ankle):
    """Rebuild bilateral metric skate solids, skin and joint regressors for this subject."""
    from .coupled_seed_inputs import shape_at_stature
    from .coupled_bundle_builder import auto_skate_geom_from_smplx, build_whole_skate_from_rig
    from .body_prior import SMPLX_MODEL, GVHMR_ROOT
    import torch

    beta = shape_at_stature(initial, height)
    body = shaped_body(beta)
    with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
        V = sm["v_template"] + sm["shapedirs"][:, :, :10] @ beta
        W = sm["weights"].copy()
    g = auto_skate_geom_from_smplx(beta, body["rest"])
    body.update(betas=beta, stature_m=height, auto_length_m=g["sole_length_mm"] / 1000)
    g.update(
        sole_length_mm=length * 1000,
        front_mount_height_mm=55.0,
        rear_mount_height_mm=55.0,
        heel_block_height_mm=25.0,
    )
    rig = build_whole_skate_from_rig(beta, body["rest"], g)
    # Seat all material nodes and both mesh and contact samples identically.
    delta = rig["shoe_anchor_local_m"] - ankle
    trans = np.einsum("fij,fj->fi", rig["shoe_mount_basis"], delta)
    for key in (
        "skate_mesh_local_m",
        "mount_local_m",
        "boot_shell_local_m",
        "skate_edge_local_m",
        "blade_pts_local_m",
        "skate_cavity_local_m",
    ):
        v = rig[key]
        v += trans.reshape((2,) + (1,) * (v.ndim - 2) + (3,))
    rig["shoe_anchor_local_m"] = np.repeat(np.array(ankle)[None], 2, axis=0)
    body.update(**rig)
    root = GVHMR_ROOT / "hmr4d/utils/body_model"
    # Precontract the neutral COCO17 skinning regressor. No pose-dependent
    # corrective blend shapes in this fast reprojection residual.
    reg = torch.load(root / "smpl_coco17_J_regressor.pt", map_location="cpu", weights_only=True)
    transfer = torch.load(root / "smplx2smpl_sparse.pt", map_location="cpu", weights_only=True).coalesce()
    ids = transfer.indices().numpy()
    A = np.zeros((17, len(V)))
    for k in range(17):
        np.add.at(A[k], ids[1], reg.numpy()[k, ids[0]] * transfer.values().numpy())
    for j in range(54, 21, -1):
        W[:, body["parents"][j]] += W[:, j]
    W = W[:, :22]
    coeff = A @ W
    offset = np.einsum("ov,vj,vk->ojk", A, W, V, optimize=True) - coeff[:, :, None] * body["rest"][:22]
    body.update(coco_weight=coeff, coco_offset=offset)
    return body


def support_frame(track, spec):
    """Return two action state indices for a source annotation."""
    axis = track.motion_axis()
    if len(spec['pts_range']) != 2:
        raise ValueError('Expected an inclusive pair of source marks')
    dest = []
    for index, pts in enumerate(spec['pts_range']):
        if not isinstance(pts, (int, np.integer)):
            raise ValueError('Source marks require integer PTS')
        rows = track.rows_at(pts)
        r = rows[np.argmax(track.weight[rows])]
        if 'frame_range' in spec and int(track.frame[r]) != spec['frame_range'][index]:
            raise ValueError('Mismatched source frame and PTS')
        dest.append(int(axis.row_to_state[r]))
    if dest[1] < dest[0]:
        raise ValueError('Specify a non-reversed interval on the motion clock')
    return dest


def primary(track):
    """Choose only the pose initializer by layer visibility; preserve both views in fitting."""
    a = track.motion_axis()
    rr = a.sample_rows
    best = rr[np.argsort(-track.weight[rr], kind="stable")]
    _, idx = np.unique(a.row_to_state[best], return_index=True)
    return best[idx]


def seed_rotations(track, prior):
    r = primary(track)
    rr = prior["layer_row"]
    np.testing.assert_array_equal(prior["motion_ns"], track.motion_ns[rr])
    np.testing.assert_array_equal(prior["pts"], track.pts[rr])
    j = np.searchsorted(rr, r)
    np.testing.assert_array_equal(rr[j], r)
    R = Rotation.from_rotvec(track.c[r, 3:6]).as_matrix()
    rot = np.tile(np.eye(3), (len(r), 55, 1, 1))
    rot[:, 0] = R.transpose(0, 2, 1) @ Rotation.from_rotvec(prior["global_orient"][j]).as_matrix()
    rot[:, 1:22] = (
        Rotation.from_rotvec(prior["body_pose"][j].reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    )
    rot[:, 10:12] = np.eye(3)
    return rot


def coco_xyz(body, J, R):
    return np.einsum("oj,njd->nod", body["coco_weight"], J[:, :22], optimize=True) + np.einsum(
        "ojk,njdk->nod", body["coco_offset"], R[:, :22], optimize=True
    )


def timed_difference(t):
    from scipy.sparse import diags

    h = np.diff(t)
    if len(t) < 3 or not np.all(h > 0):
        raise ValueError("Expected sorted distinct motion states")
    return diags(
        [2 / (h[:-1] * (h[:-1] + h[1:])), -2 / (h[1:] * h[:-1]), 2 / (h[1:] * (h[:-1] + h[1:]))],
        [0, 1, 2],
        shape=(len(t) - 2, len(t)),
        format="csr",
    )


def starter(track, body, rot, pix, air):
    """Solve camera-space translation, then a smooth world root from ice and perspective."""
    from scipy.sparse import block_diag, eye, kron, diags
    from scipy.sparse.linalg import spsolve

    sel = primary(track)
    n = len(sel)
    T = track.motion_axis().seconds
    q = track.c[sel]
    C = q[:, :3]
    R = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
    J, B, sk, com = evaluate_fk(np.zeros((n, 3)), rot, body, body["mount_local_m"])
    coco = coco_xyz(body, J, B)
    uv = pix["whole"][track.frame[sel] - track.frame.min(), :17]
    weight = np.nan_to_num(uv[:, :, 2]) ** 2
    weight[:, :5] *= 0.42
    # Metric pose and measured image rays constrain the range. Close-ups
    # without the legs are smoothed from the next visible full-body posture.
    rays = []
    for cam, u in zip(q, uv):
        pts, _, _, P = sensor_to_rect(cam, np.nan_to_num(u[:, :2]))
        rays.append((pts - P[:2, 2]) / P[0, 0])
    ray = np.asarray(rays)
    Y = coco @ R.transpose(0, 2, 1)
    b = ray * Y[:, :, 2:] - Y[:, :, :2]
    norm = weight.sum(1).clip(1.0e-5)

    def mean(x):
        return (x * weight[:, :, None]).sum(1) / norm[:, None]

    for _ in range(4):
        x0 = mean(ray)
        b0 = mean(b)
        x = ray - x0[:, None]
        den = np.sum(x**2 * weight[:, :, None], axis=(1, 2))
        dep = -np.sum(x * (b - b0[:, None]) * weight[:, :, None], axis=(1, 2)) / den.clip(1.0e-9)
        res = b - b0[:, None] + x * dep[:, None, None]
        weight /= np.sqrt(1.0 + np.sum(res**2, 2) / 0.105**2)
        norm = weight.sum(1).clip(1.0e-5)
    base = C + np.einsum("nij,ni->nj", R[:, :2], b0)
    ray = np.einsum("nij,ni->nj", R, np.c_[x0, np.ones(n)])
    low = (
        J[:, [7, 8], 2] + np.einsum("nfi,fvi->nfv", B[:, [7, 8], 2], body["skate_mesh_local_m"]).min(2)
    ).min(1)
    ground = (-low - base[:, 2]) / np.where(abs(ray[:, 2]) > 0.001, ray[:, 2], -0.001)
    use = (
        (ground > 2)
        & (ground < 76)
        & (air < 0.5)
        & (np.abs(ray[:, 2]) > 0.065)
        & (np.max(uv[:, 15:17, 2], axis=1) > 0.42)
    )
    depth = np.where(use, ground, dep)
    valid = (depth > 1) & (depth < 80) & (norm > 1.0)
    if valid.sum() < 2:
        raise ValueError("No valid whole-body initializations")
    depth = np.interp(T, T[valid], depth[valid])
    sm = median_filter(depth, 9, mode="nearest")
    depth = np.where(abs(depth - sm) > np.maximum(1.0, sm * 0.085), sm, depth)
    target = base + depth[:, None] * ray
    # Use normal blocks along the measured rays, with free depth for ambiguous views.
    unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    Q = unit[:, :, None] * unit[:, None]
    scale = (depth / q[:, 6] * 5).clip(0.014, 0.07)
    Mat = (np.eye(3) - Q) / scale[:, None, None] ** 2 + Q / np.where(use, 0.35, 1.1)[:, None, None] ** 2
    D = kron(timed_difference(T), eye(3), format="csr")
    prior = (D.T @ D) / 9**2
    root = target
    for _ in range(6):
        z = 1 / np.where((air > 0.2) | (np.max(weight[:, 15:], axis=1) < 0.08), 5.0, 0.052) ** 2
        delta = root[:, 2] + low
        z /= np.sqrt(1 + (delta / 0.14) ** 2)
        M = Mat / np.sqrt(1.0 + ((root - target) ** 2).sum(1) / 0.6**2)[:, None, None]
        rhs = (M @ target[:, :, None])[:, :, 0]
        M[:, 2, 2] += z
        rhs[:, 2] -= z * low
        root = spsolve(block_diag(M, format="csr") + prior, rhs.ravel()).reshape(n, 3)
    return root, unit, low, dep, ground


def initialize(track, obs, prior, events, local, height):
    np.testing.assert_array_equal(track.motion_axis().time_ns, events["motion_ms"] * 1_000_000)
    np.testing.assert_array_equal(
        track.motion_axis().time_ns[local["motion_state"]], local["motion_state_ns"]
    )
    beta = np.median(prior["betas"], axis=0)
    b = subject_rig(beta, height, float(local["sole_length_m"]), local["ankle_local"])
    rot = seed_rotations(track, prior)
    root, ray, low, dep, ground = starter(track, b, rot, obs, events["air"])
    b.update(
        motion_state_ns=track.motion_axis().time_ns,
        local_quaternion=make_quat(rot),
        pelvis_world_m=root,
        initial_depth=dep,
        ice_depth=ground,
        ray=ray,
    )
    return b


def torch_optical(q, R, xyz):
    """Full native q16 projection in floating point with exact torch derivatives."""
    import torch

    p = (xyz - q[:, None, :3]) @ R.transpose(1, 2)
    x, y = (p[:, :, :2] / p[:, :, 2:].clamp(min=0.15)).unbind(-1)
    C = q.unsqueeze(1)
    r = x * x + y * y
    m = 1 + r * (C[:, :, 7] + r * (C[:, :, 8] + C[:, :, 11] * r))
    u = x * m + 2 * C[:, :, 12] * x * y + C[:, :, 13] * (r + 2 * x * x)
    v = y * m + C[:, :, 12] * (r + 2 * y * y) + 2 * C[:, :, 13] * x * y
    return torch.stack((u + C[:, :, 15] * v, (1 + C[:, :, 14]) * v), -1) * C[:, :, 6:7] + C[:, :, 9:11]


def sample_cut(local, axis):
    rows = np.flatnonzero(~local["repeated"].astype(bool))
    ii = local["motion_state"][rows]
    np.testing.assert_array_equal(axis.time_ns[ii], local["motion_state_ns"][rows])
    return ii, rows


def subframe_skeleton(pos, U, dt, full_idx, sub_time, p, rest, *, joint_count=22, leg_rate=None):
    """Position and orientation on the same cubic FK used in the viewer."""
    import torch

    # Same normalized cubic Hermite rotations and variable dt as ProgrammeMotion.
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix

    if not 9<=joint_count<=U.shape[1]:
        raise ValueError('A subframe requires the full lower body')
    quat = matrix_to_quaternion(U[:, :joint_count])
    signs = torch.where((quat[:-1] * quat[1:]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    quat = torch.cat((quat[:1], quat[1:] * signs.cumprod(dim=0)), dim=0)

    def cubic(x, angular=False):
        tail = (-1,) + (1,) * (x.ndim - 1)
        dx = x.diff(dim=0) / dt.view(tail)
        alpha = (dt[1:] / (dt[:-1] + dt[1:])).view(tail)
        dx = torch.cat(
            (dx[:1] + (dx[:1] - dx[1:2]) * (1 - alpha[:1]),
             dx[:-1] * alpha + dx[1:] * (1 - alpha),
             dx[-1:] + (dx[-1:] - dx[-2:-1]) * alpha[-1:]),
            dim=0,
        )
        if angular:
            dx = dx - x * (x * dx).sum(-1, keepdim=True)
            if leg_rate is not None:
                # Same qdot as stance_quaternion_rate, scalar first here.
                bones = [1,2,4,5,7,8]
                q = x[:,bones]
                w,xyz = q[:,:,:1],q[:,:,1:]
                extra = torch.cat((-(xyz*leg_rate).sum(-1,keepdim=True),
                                   w*leg_rate+torch.linalg.cross(xyz,leg_rate)),dim=-1)
                add = torch.zeros_like(x)
                add[:,bones] = .5*extra
                dx = dx+add
        a = sub_time.view(tail)
        step = dt[full_idx].view(tail)
        return (
            x[full_idx] * (1 + 2 * a) * (1 - a) ** 2
            + x[full_idx + 1] * (3 - 2 * a) * a**2
            + step * a * (1 - a) * ((1 - a) * dx[full_idx] - a * dx[full_idx + 1])
        )

    joint = quaternion_to_matrix(cubic(quat, True))
    rot = [joint[:, 0]]
    pts = [cubic(pos)]
    for k in range(1,joint_count):
        root = p[k]
        pts.append(pts[root] + rot[root] @ (rest[k] - rest[root]))
        rot.append(rot[root] @ joint[:, k])
    return torch.stack(pts, 1),torch.stack(rot,1)


def subframe_lower_body(pos, U, dt, full_idx, sub_time, p, rest, shoe, anchor, samples,
                        *, joint_count=9, leg_rate=None):
    """FK at arbitrary interval fractions, shared by the initial and local solves."""
    pts,rot = subframe_skeleton(pos,U,dt,full_idx,sub_time,p,rest,
                                joint_count=joint_count,leg_rate=leg_rate)
    ankle = pts[:,7:9]
    A = rot[:,7:9]
    br = A @ shoe
    H = ankle - (br @ anchor[:, :, None]).squeeze(-1)
    z = ankle[:, :, 2] + (samples @ A[:, :, 2, :, None]).squeeze(-1).amin(2)
    return z, pts, br, H


def _align_secondary_associations(associations: np.ndarray, primary_obs: np.ndarray, secondary_obs: np.ndarray) -> np.ndarray:
    """Align COCO-17 bilateral slots of a secondary detector with primary re-associations.

    For each row/pair swapped in `associations`, applies the same swap to the
    secondary detector when the secondary detector agrees with the primary's raw
    left/right ordering, and leaves identity when the secondary detector was not
    swapped (avoiding opposing forces on back-facing spins and crossovers).
    """
    n_rows = len(associations)
    mapped_y = np.broadcast_to(np.arange(17, dtype=np.int64), (n_rows, 17)).copy()
    pairs = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
    for a, b in pairs:
        swapped = (associations[:, a] == b) & (associations[:, b] == a)
        if not np.any(swapped):
            continue
        idx = np.flatnonzero(swapped)
        pa, pb = primary_obs[idx, a, :2], primary_obs[idx, b, :2]
        ya, yb = secondary_obs[idx, a, :2], secondary_obs[idx, b, :2]
        valid = (
            np.isfinite(pa).all(1)
            & np.isfinite(pb).all(1)
            & np.isfinite(ya).all(1)
            & np.isfinite(yb).all(1)
            & (primary_obs[idx, a, 2] > 0.05)
            & (primary_obs[idx, b, 2] > 0.05)
            & (secondary_obs[idx, a, 2] > 0.05)
            & (secondary_obs[idx, b, 2] > 0.05)
        )
        d_same = np.linalg.norm(ya - pa, axis=1) + np.linalg.norm(yb - pb, axis=1)
        d_opp = np.linalg.norm(ya - pb, axis=1) + np.linalg.norm(yb - pa, axis=1)
        apply_swap = idx[valid & (d_same < d_opp)]
        if len(apply_swap):
            mapped_y[apply_swap, a] = b
            mapped_y[apply_swap, b] = a
    return mapped_y


def world_fit(
    track, body, pix, events, local, *, steps=300, device="cuda", cut_weight=1.0,
    layers=None, reopt=False, blade_reads=None, grips=None, associations=None,
    solid_contact=False, pose_precision=None, material_reads=None, body_image_weight=1.,
    blade_turn_weight=0., steel_support=False, check_convergence=True
):
    """Joint image and physical fit with variable step lengths in motion order."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import quat_matrices

    torch.set_grad_enabled(True)
    tensor = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    index = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.long, device=device)
    arr = lambda x: x.detach().cpu().double().numpy()
    axis = track.motion_axis()
    n = len(axis.time_ns)
    np.testing.assert_array_equal(axis.time_ns, body["motion_state_ns"])
    np.testing.assert_array_equal(pix["pts"][track.frame - track.frame.min()], track.pts)
    row = index(axis.row_to_state)
    fi = track.frame - track.frame.min()
    q = tensor(track.c)
    R = tensor(Rotation.from_rotvec(track.c[:, 3:6]).as_matrix())
    dt = tensor(np.diff(axis.seconds))
    mid = (dt[1:] + dt[:-1]) * 0.5

    def speed(a):
        return a.diff(dim=0) / dt.reshape((-1,) + (1,) * (a.ndim - 1))

    def accel(a):
        return speed(a).diff(dim=0) / mid.reshape((-1,) + (1,) * (a.ndim - 1))

    def rob(x):
        return 2 * ((1 + x.square()).sqrt() - 1)

    def sm(x):
        return (x * x).sum()

    cm = track.weight.copy()
    # Original layer mixture and independent pose readout are kept distinct.
    raw = pix["whole"][fi, :23].copy()
    if layers is not None:
        np.testing.assert_array_equal(layers["pts"], track.pts)
        raw = layers["whole"][:, :23].copy()
    elif np.any(cm < 1):
        cm[cm < 0.5] *= 0.05
    raw = np.nan_to_num(raw)
    obs = tensor(raw[:, :, :2])
    boxes = pix["boxes"][fi]
    scale = np.max(boxes[:, 2:] - boxes[:, :2], axis=1).clip(125, 1400)
    confidence = raw[:, :, 2].clip(0, 1)
    weight = confidence**2 * cm[:, None]
    weight[:, :5] *= 0.40
    weight[:, 17:] *= 0.68
    weight[:, 11:13] *= 0.62
    sigma = tensor(np.sqrt((scale * 0.014) ** 2 + 2.0**2))[:, None, None]
    W = tensor(weight)[:, :, None]
    # Preserve the second detector as a low-weight image measurement.
    yolo = np.nan_to_num(pix["raw"][fi])
    Wy = tensor(0.11 * yolo[:, :, 2] ** 2 * cm[:, None])[:, :, None]
    Y = tensor(yolo[:, :, :2])
    P0 = tensor(body["pelvis_world_m"])
    L0 = tensor(quat_matrices(body["local_quaternion"])[:, :22])
    if pose_precision is not None:
        # Optional angular prior for reconstructed, occluded chains. The
        # supplied precision has one entry per state and optimized joint.
        if (np.shape(pose_precision) != (n, 22) or not np.isfinite(pose_precision).all()
                or np.any(pose_precision < 0)):
            raise ValueError("Invalid joint prior precision")
        angular_prior = tensor(pose_precision)
    p = body["parents"][:22]
    rest = tensor(body["rest"][:22])
    rays = tensor(body["ray"])
    massid = index(body["mass_ids"])
    mfrac = tensor(body["mass_fraction"])
    mshift = tensor(body["mass_offsets"])
    shoe = tensor(body["shoe_mount_basis"])
    anchor = tensor(body["shoe_anchor_local_m"])
    mapped = None
    mapped_y = None
    if associations is not None:
        associations = np.asarray(associations)
        if (associations.shape != (len(track.frame), 23) or associations.dtype.kind not in "iu"
                or np.any(associations < 0) or np.any(associations >= 23)):
            raise ValueError("Expected source-layer landmark associations")
        mapped = index(associations)
        mapped_y = index(_align_secondary_associations(associations, raw[:, :17], yolo[:, :17]))
    if material_reads:
        from .programme_filmed_boot_fit import read_filmed_material, filmed_material, filmed_parameters
        spec = json.loads(str(body['assembly_registration_json']))
        mr, mf, marks = read_filmed_material(track, material_reads)
        mr, mf = index(mr), index(mf)
        mi = row[mr]
        # End-on pairs measure transverse width during assembly fitting.
        # They are not two individually localizable point landmarks.
        material_xyz = tensor(filmed_material(filmed_parameters(spec), spec['upper_rise_mm']*.001)[:10])
        material_uv = tensor(marks[:, :10, :2])
        material_w = tensor(marks[:, :10, 2])
        material_sigma = tensor([.005,.006,.006,.006,.008,.012,.008,.008,.008,.008])
        resolution = q[mr,6] / (P0[mi]-q[mr,:3]).norm(dim=1).clamp_min(.5)
        material_sd = (1.5**2+(resolution[:,None]*material_sigma)**2).sqrt()
    if blade_reads is not None:
        # Store the physical stations, sensor normals and UV independently of
        # the seed used for a ridge search. Never penalize tangential motion.
        brd = blade_reads
        for key in ("source_sha256", "camera_sha256"):
            if str(brd[key]) != str(body[key]):
                raise ValueError("Blade evidence does not match this exposure source")
        br_rows = np.asarray(brd["row"])
        if (br_rows.dtype.kind not in "iu" or np.any(br_rows < 0)
                or np.any(br_rows >= len(track.frame)) or not np.isin(brd["foot"], [0, 1]).all()):
            raise ValueError("Invalid mounted blade rows")
        np.testing.assert_array_equal(track.pts[br_rows], brd["pts"])
        np.testing.assert_array_equal(track.motion_ns[br_rows], brd["motion_ns"])
        pick = np.flatnonzero(np.max(brd["weight"], axis=1) > 0)
        br_layer = index(br_rows[pick])
        br_state = row[br_layer]
        br_foot = index(brd["foot"][pick])
        br_position = tensor(brd["position"][pick] if brd["position"].ndim == 3 else brd["position"])
        br_normal = tensor(brd["normal"][pick])
        br_uv = tensor(brd["uv"][pick])
        br_weight = tensor(brd["weight"][pick])
        br_sigma = tensor(np.clip(.31 * brd["width"][pick], 1.25, 3.8))
        if not (torch.isfinite(br_weight).all() and torch.isfinite(br_uv).all()
                and torch.isfinite(br_normal).all() and torch.isfinite(br_sigma).all()
                and torch.isfinite(br_position).all() and (br_weight >= 0).all()):
            raise ValueError("Invalid blade readouts")
    if grips is not None:
        # Rows are state, wrist side, skate side, maximum wrist-to-runner
        # reach in metres, confidence. Fingers remain unobserved.
        g = np.asarray(grips, float)
        if (g.ndim != 2 or g.shape[1] != 5 or not np.isfinite(g).all()
                or not np.isin(g[:, 1:3], [0, 1]).all() or np.any(g[:, 0] < 0)
                or np.any(g[:, 0] >= n) or np.any(g[:, 0] != np.floor(g[:, 0]))
                or np.any(g[:, 3:] <= 0)):
            raise ValueError("Invalid grip associations")
        gi, gw, gf = index(g[:, :3]).T
        reach, strength = tensor(g[:, 3:]).T
        steel_line = tensor(body["skate_edge_local_m"].mean(1)[:, ::4])
    length = float(local["sole_length_m"])
    boot = np.array(
        [[0.90 * length, -0.022, 0.083], [0.90 * length, 0.023, 0.083], [0.06 * length, 0.0, 0.113]]
    )
    boot = np.stack([boot, boot * [1.0, -1.0, 1.0]])
    boot_local = (tensor(boot) - anchor[:, None]) @ shoe.transpose(1, 2)
    edge = body["skate_edge_local_m"][:, :, ::3].reshape(2, -1, 3)
    tp = body["skate_mesh_local_m"][
        :, np.unique(body["skate_mesh_faces"][body["skate_mesh_parts"] == "toe_pick_head"])
    ]
    samples = tensor(np.concatenate([edge, tp, body["boot_shell_local_m"]], axis=1))
    flex = 'skate_upper_coefficients' in body
    if flex:
        from .programme_skate_assembly import upper_motion_fields
        upper_motion_fields(body, n)
        face = body['skate_mesh_faces']
        upper_ids = np.unique(face[body['skate_mesh_parts']=='upper'])
        upper_v = tensor(body['skate_mesh_local_m'][:,upper_ids]) @ shoe
        upper_d = tensor(body['skate_upper_basis_local_m']) @ shoe[:,None]
        shin_rest = tensor(body['skate_shin_slope'])
        lip = int(body['skate_lip_index'])
        def cuff_terms(joints, basis, height, stage):
            # Test the anatomical ray against the real moving lip and walls.
            # The tongue and the cavity share the two shin-driven modes.
            direction = ((joints[:,4:6]-joints[:,7:9])[:,:,None] @ basis).squeeze(2)
            slope = direction[:,:,:2]/direction[:,:,2:].clamp_min(.09)
            delta = slope-shin_rest
            coeff = delta.clamp(-.65,.65)
            upper = upper_v + torch.einsum('nfk,fkvj->nfvj',coeff,upper_d)
            rim = upper[:,:,3:6*lip+4:6]
            gaps = rim[:,:,:,:2]-rim[:,:,:,2:]*slope[:,:,None]
            opposite = upper[:,:,4:6*lip+5:6]
            other = slope[:,:,None,1]*opposite[...,2]-opposite[...,1]
            edge_gap = torch.stack([-gaps[:,:,0,0],gaps[:,:,-1,0],
                                    gaps[:,:,1:-1,1].amin(2),other[:,:,1:-1].amin(2)],dim=-1)
            barrier = sm((edge_gap-.008).clamp_max(0)/[.0035,.0016,.00075][stage])
            barrier += .45*sm((edge_gap-.016).clamp_max(0)/.008)
            barrier += .5*sm((delta[...,1].abs()-.27).clamp_min(0)/.086)
            barrier += .5*sm((delta[...,0]+.78).clamp_max(0)/.14)
            upper_z = joints[:,7:9,2] + (upper @ basis[:,:,2,:,None]).squeeze(-1).amin(2)
            return torch.minimum(height,upper_z),barrier
    if solid_contact:
        # Minimum height is a linear functional, hence is attained on the
        # convex hull. Retain all possible rigid shell, pick and runner contacts.
        from scipy.spatial import ConvexHull
        mesh = body["skate_mesh_local_m"]
        if flex:
            mesh = mesh[:,np.unique(face[body['skate_mesh_parts']!='upper'])]
        ids3 = np.unique(np.concatenate([ConvexHull(v).vertices for v in mesh]))
        samples = tensor(mesh[:, ids3])
    cw = tensor(body["coco_weight"])
    co = tensor(body["coco_offset"])
    left_right = tensor(np.c_[events["left"], events["right"]])
    air = tensor(events["air"])
    conf = tensor(events["confidence"])
    primary_air = tensor(events["source"] == "primary_flight")
    kneeling = tensor(events["kind"] == "knee_slide")
    from scipy.ndimage import maximum_filter1d as _max_filt1d
    med_dt = float(np.median(np.diff(axis.seconds))) if n > 1 else 0.04
    knee_win = max(7, int(round(0.30 / max(med_dt, 1.0e-3))))
    if knee_win % 2 == 0:
        knee_win += 1
    knee_slide_pad = _max_filt1d((events["kind"] == "knee_slide").astype(float), size=knee_win)
    wrist_clear_mask = tensor(1.0 - knee_slide_pad)
    if steel_support:
        from .exposure_action_refiner import bearing_heights, bearing_samples
        runner, outsole = map(tensor, bearing_samples(body))
        # The outer leather may touch on entry to or exit from a knee slide.
        normal_ice = wrist_clear_mask
        def bearing_cost(joints, basis, ground, ordinary, stage):
            blade, sole_z = bearing_heights(joints[:,7:9],basis,anchor,runner,outsole)
            sigma = [.005, .0021, .00086][stage]
            shoe_gap = ((sole_z-.003).clamp_max(0.)/sigma).square().sum(1)
            on_edge = (blade.amin(1)/sigma).square()
            return (ordinary*(shoe_gap+ground*on_edge)).sum()
    close = tensor(events["kind"] == "close")
    spin = tensor(np.char.find(events["element"].astype(str), "Sp") >= 0)
    phase = tensor(np.isfinite(body.get("turn_phase", np.full(n, np.nan))))
    if blade_turn_weight:
        from .exposure_action_refiner import blade_turn_loss
        rapid = torch.maximum(primary_air, torch.maximum(spin,phase))
    hold = tensor(events["kind"] == "catch_upright") * tensor(
        np.clip(
            (axis.seconds - axis.seconds[np.argmax(events["kind"] == "catch_upright")]) / 0.46, 0.0, 1.0
        )
    )
    camel = tensor(np.isin(events["kind"], ["camel", "catch_camel", "side_camel"]))
    catch = tensor(events["kind"] == "catch_camel")
    flight_mask = tensor(events["kind"] == "flight")
    free_foot = index(np.argmax(np.c_[events["right"], events["left"]], 1))
    ids = index(np.arange(n))
    rest_rotation = L0[:, 0]
    support = left_right * (conf[:, None] ** 2)
    ci, raw_i = sample_cut(local, axis)
    cut = index(ci)
    goal = tensor(local["ankle"][raw_i])
    knee = tensor(local["knee"][raw_i])
    target_R = tensor(local["shoe_R"][raw_i])
    obs_R = target_R @ shoe[1].T
    target_t = tensor(local["shoe_t"][raw_i])
    if reopt:
        # Gradual changes of the support boot and crossed legs also between samples.
        sit = tensor(events["kind"] == "sit")
        cross_sit = sit * left_right[:, 0]
        major = tensor(
            ((events["kind"] == "land") | (events["kind"] == "toe_pick")) & (events["confidence"] > 0.68)
        )
        catch_head = tensor(events["kind"] == "biellmann")
        # Approximate the boot, mounting posts and runner with overlapping spheres.
        shell = np.array(
            [
                [0.034, 0.19, 0.047],
                [0.066, 0.194, 0.047],
                [0.041, 0.128, 0.052],
                [0.09, 0.145, 0.048],
                [0.041, 0.091, 0.049],
                [0.094, 0.094, 0.052],
                [0.136, 0.093, 0.052],
                [0.18, 0.086, 0.049],
                [0.206, 0.080, 0.039],
                [0.118, 0.122, 0.041],
                [0.011, 0.019, 0.026],
                [0.055, 0.02, 0.029],
                [0.100, 0.02, 0.025],
                [0.144, 0.02, 0.025],
                [0.186, 0.02, 0.026],
                [0.226, 0.024, 0.029],
            ]
        )
        shell[:, :2] *= length / 0.232
        shell_local = tensor(np.c_[shell[:, 0], np.zeros(len(shell)), shell[:, 1]])
        radii = tensor(shell[:, 2])
        line_t = tensor(np.linspace(0, 1, 9))[None, None, :, None]
        bones = index([4, 5, 7, 8, 18, 19, 20, 21])
        parent_bones = index(p[[4, 5, 7, 8, 18, 19, 20, 21]])
        other = index([3, 2])
        # Screen intervals conservatively before the more expensive pair test.
        from .programme_world_motion import ProgrammeMotion

        motion = ProgrammeMotion.from_exposures(track, body)
        base = motion(motion.times)["joints"]
        near = np.linalg.norm(base[:, 7] - base[:, 8], axis=1) < 0.55
        pair = index(np.flatnonzero(near[:-1] | near[1:]))

        def penalty(J, br, H):
            shell = H[:, :, None] + shell_local @ br.transpose(-1, -2)
            diff = shell[:, 0, :, None] - shell[:, 1, None, :]
            gap = diff.norm(dim=-1) - radii[None, None, :] - radii[None, :, None]
            shoe = sm(gap.amin((1, 2)).clamp(max=0) / 0.0032)
            seg = J[:, bones[:4], None] * line_t + J[:, parent_bones[:4], None] * (1 - line_t)
            shin = shell[:, :, None] - seg[:, other, :, None]
            boot = (shin.norm(dim=-1) - radii).amin((2, 3))
            return shoe + sm((boot - 0.018).clamp(max=0) / 0.006)

        sub_time = tensor(np.repeat([0.5, 0.25, 0.75], n - 1))
        full_idx = index(np.tile(np.arange(n - 1), 3))
        selected_pair = index(
            np.hstack([np.flatnonzero(near[:-1] | near[1:]) + k * (n - 1) for k in range(3)])
        )

        def middle(pos, U):
            return subframe_lower_body(pos, U, dt, full_idx, sub_time, p, rest, shoe, anchor, samples)

    flight_reference = None
    if "flight_leg_reference" in body:
        flight_reference = tensor(body["flight_leg_reference"])
        flight_weight = tensor(body["flight_leg_weight"])
        leg_index = index([1, 2, 4, 5, 7, 8])
    vars_ = torch.zeros((n, 23, 3), device=device, requires_grad=True)

    # Scale depth and local rotational increments independently for LBFGS.
    def fk():
        delta = vars_[:, 0]
        pos = P0 + 0.044 * delta + 0.21 * (delta * rays).sum(1, keepdim=True) * rays
        D = axis_angle_to_matrix(0.12 * vars_[:, 1:])
        local_R = L0 @ D
        RR = [local_R[:, 0]]
        J = [pos]
        for j in range(1, 22):
            a = p[j]
            J.append(J[a] + RR[a] @ (rest[j] - rest[a]))
            RR.append(RR[a] @ local_R[:, j])
        J = torch.stack(J, 1)
        RR = torch.stack(RR, 1)
        coco = cw @ J + torch.einsum("ojk,njdk->nod", co, RR)
        ankle = J[:, 7:9]
        A = RR[:, 7:9]
        boot_R = A @ shoe
        foot = ankle[:, :, None] + boot_local @ A.transpose(-1, -2)
        sole = ankle[:, :, None] + samples @ A.transpose(-1, -2)
        heel = ankle - (boot_R @ anchor[:, :, None]).squeeze(-1)
        com = (
            mfrac[None, :, None] * (J[:, massid] + (RR[:, massid] @ mshift[:, :, None]).squeeze(-1))
        ).sum(1)
        return pos, J, RR, local_R, coco, boot_R, foot, sole, heel, com

    logs = []

    def loss(stage):
        pos, J, RR, U, coco, br, foot, sole, heel, com = fk()
        nodes = torch.cat((coco, foot.flatten(1, 2)), 1)
        u = torch_optical(q, R, nodes[row])
        assigned = u if mapped is None else torch.gather(u, 1, mapped[..., None].expand(-1, -1, 2))
        assigned_y = u[:, :17] if mapped_y is None else torch.gather(u[:, :17], 1, mapped_y[..., None].expand(-1, -1, 2))
        image = (W * rob((assigned - obs) / sigma)).sum() + (Wy * rob((assigned_y - Y) / (sigma * 1.2))).sum()
        if reopt:

            def robust(v):
                return 4.0 * torch.log1p(v.square() / 4.0)

            image = (W * robust((assigned - obs) / sigma)).sum() + (
                Wy * robust((assigned_y - Y) / (sigma * 1.2))
            ).sum()
        image = image * body_image_weight
        if material_reads:
            evidence = heel[mi,mf,None] + material_xyz @ br[mi,mf].transpose(1,2)
            offset = torch_optical(q[mr],R[mr],evidence)-material_uv
            d2 = offset.square().sum(2)/material_sd.square()
            image += (4.*material_w*torch.log1p(d2/4.)).sum()
        if blade_reads is not None:
            world = heel[br_state, br_foot, None] + br_position @ br[br_state, br_foot].transpose(1, 2)
            sensor = torch_optical(q[br_layer], R[br_layer], world)
            d = ((sensor - br_uv) * br_normal).sum(-1) / br_sigma
            image += (br_weight * torch.log1p(d.square() / 4.) * 2.).sum()
        z = sole[:, :, :, 2].amin(2)
        if flex:
            z, collar_cost = cuff_terms(J,br,z,stage)
        floor = z.amin(1)
        # Glides, jumps and deep knee slides use different support constraints.
        grounded = (1 - air) * (1 - kneeling) * (1 - 0.90 * close)
        sk = grounded[:, None] * support
        scale0 = [0.028, 0.009, 0.003][stage]
        contact = (sk * rob(z / (scale0 + 0.008))).sum()
        if steel_support:
            contact += bearing_cost(J,br,grounded,normal_ice,stage)
        if flex:
            contact += collar_cost
        if grips is not None:
            edge_points = J[gi, 7 + gf, None] + steel_line[gf] @ RR[gi, 7 + gf].transpose(1, 2)
            dist = (J[gi, 20 + gw, None] - edge_points).norm(dim=-1).amin(1)
            contact += (strength * ((dist - reach).clamp(min=0) / [.048, .025, .014][stage]).square()).sum()
        contact += (grounded * rob(floor / scale0)).sum()
        if solid_contact:
            floor_sigma = [.005, .002, .00094][stage]
            contact += (grounded * rob(floor / floor_sigma)).sum()
            contact += sm((z + .00018).clamp(max=0) / (.60 * floor_sigma))
            contact += (kneeling * rob((J[:, 4:6, 2].amin(1) - .049) / .008)).sum()
        contact += sm(z.clamp(max=0) / scale0)
        contact += sm((J[:, 4:6, 2] - 0.038).clamp(max=0) / 0.012)
        contact += (kneeling * rob((torch.minimum(floor, J[:, 4:6, 2].amin(1) - 0.046)) / 0.014)).sum()
        contact += sm((J[:, 18:22, 2] + 0.006).clamp(max=0) / 0.02)
        contact += sm((J[:, 15, 2] - 0.16).clamp(max=0) / 0.035)
        contact += sm((J[:, 0, 2] - (0.265 - 0.090 * kneeling)).clamp(max=0) / 0.035)
        # These inequalities are conditional on visually classified poses.
        clearance = J[ids, free_foot + 7, 2]
        contact += sm(camel * (pos[:, 2] - 0.775).clamp(max=0) / 0.045)
        contact += sm(camel * (clearance - 0.735).clamp(max=0) / 0.060)
        contact += sm(hold * (clearance - 1.22).clamp(max=0) / 0.085)
        contact += sm(catch * (J[:, 15, 2] - 0.62).clamp(max=0) / 0.06)
        contact += sm(hold * (J[:, 15, 2] - 1.09).clamp(max=0) / 0.08)
        contact += sm(flight_mask * (z.amin(1) - 0.02).clamp(max=0) / 0.012)
        # Flight follows the centre of mass, including knot-to-knot elapsed time.
        grav = tensor([0.0, 0.0, 9.80665])
        bal = accel(com)
        flight = primary_air[1:-1]
        dynamics = (rob(bal / 10.0).sum(1) * (1.0 - flight)).sum()
        dynamics += (rob((bal + grav) / [6.0, 2.5, 1.2][stage]).sum(1) * flight).sum()
        dynamics += 0.20 * rob(accel(pos) / 13.0).sum()
        dynamics += 0.12 * rob(accel(J[:, [4, 5, 7, 8, 15, 20, 21]]) / 33.0).sum()
        dynamics += 0.22 * rob((speed(com) / 10.0)).sum()
        if solid_contact:
            # Reduce isolated switches of range on low-angle views. Changes of
            # force at takeoff and impact are allowed on either side of flight.
            regular = (1 - air).unfold(0, 4, 1).amin(1)
            jerk = bal.diff(dim=0) / ((mid[1:] + mid[:-1]) * .5)[:, None]
            dynamics += .35 * (regular[:, None] * rob(jerk / 84.)).sum()
        # Penalize transverse slip along the blade. Toe picks and spins rotate about contact.
        center = heel + br[:, :, :, 0] * (length * 0.42)
        both = torch.minimum(sk[1:], sk[:-1])
        side = br[1:, :, :2, 1] + br[:-1, :, :2, 1]
        side = side / side.norm(dim=2, keepdim=True).clamp(min=0.1)
        glide = (
            rob((speed(center)[:, :, :2] * side).sum(2) / 0.64) * both * (1 - 0.78 * spin[1:, None])
        ).sum()
        glide += 0.08 * (rob((br[:, :, 2, 0]) / 0.15) * sk).sum()
        spin_sup = spin[:, None] * sk
        glide += (
            spin_sup
            * (
                ((0.87 - br[:, :, 2, 2]).clamp_min(0.0) / 0.04).square()
                + ((br[:, :, 2, 0] + 0.052) / 0.14).square()
            )
        ).sum()
        # Avoid large changes of anatomical joint and ankle mount orientation.
        joint = 0.19 * sm(vars_[:, 2:] / 2.4) + 0.08 * sm(vars_[:, 1] / 3.8)
        if pose_precision is not None:
            joint += (angular_prior * (.12 * vars_[:, 1:]).square().sum(2)).sum()
        joint += sm(vars_[:, [11, 12]] / 0.5)
        bend = U[:, 7:9]
        joint += 0.5 * sm(bend[:, :, :, 0][:, :, 1:] / 0.31)
        joint += sm((bend[:, :, 1, 1] - 0.55).clamp(max=0) / 0.15)
        omega = U[:-1].transpose(-1, -2) @ U[1:]
        rate = (omega - omega.transpose(-1, -2)) * 0.5 / dt[:, None, None, None]
        joint += 0.025 * rob(rate.diff(dim=0) / mid[:, None, None, None] / 105.0).sum()
        joint += 0.008 * rob(speed(U) / 10.0).sum()
        if blade_turn_weight:
            joint += blade_turn_weight * blade_turn_loss(br, dt, torch.ones_like(dt), rapid)
            # Penalize a free foot disappearing and returning in one
            # exposure. Keep rapid jumps and continuous turns possible.
            rel_acc = accel(J[:,7:9]-pos[:,None]).norm(dim=-1)
            limit = 63.+57.*rapid[1:-1,None]
            joint += blade_turn_weight * .45 * sm((rel_acc-limit).clamp_min(0.)/29.)
        joint += (phase * (U[:, 0] - rest_rotation).square().sum((1, 2)) / 0.44**2).sum()
        joint += 0.03 * (phase[1:] * speed(U[:, 1:]).square().sum((1, 2, 3)) / 7.0**2).sum()
        joint += 0.045 * rob(accel(J - pos[:, None]) / 75.0).sum()
        joint += 0.10 * sm((speed(J[:, 7:9]).norm(dim=-1) - 13.0).clamp(min=0) / 1.3)
        joint += 0.10 * sm((speed(J[:, 20:22]).norm(dim=-1) - 19.0).clamp(min=0) / 1.5)

        # Soft knee and skate separation at the same physical time.
        def under(d, r):
            return sm((d.norm(dim=-1) - r).clamp(max=0) / 0.017)

        sep = under(J[:, 4] - J[:, 5], 0.082)
        line = heel[:, :, None] + br[:, :, None, :, 0] * tensor([0.03, 0.105, 0.187])[None, None, :, None]
        line = line + br[:, :, None, :, 2] * 0.119
        sep += under(line[:, 0, :, None] - line[:, 1, None, :], 0.087)
        # Independently measured short-view shin, arc and toe patch observations.
        cutfit = rob((J[cut, 8] - goal) / 0.012).sum() + rob((J[cut, 5] - knee) / 0.039).sum()
        cutfit += rob((RR[cut, 8] - obs_R) / 0.070).sum() + rob((heel[cut, 1] - target_t) / 0.013).sum()
        if reopt:
            # Raise the free boot at occlusions and preserve the identified landing foot.
            contact += sm(hold * (clearance - 1.38).clamp(max=0) / 0.04)
            contact += sm(cross_sit * (z[:, 1] - 0.117).clamp(max=0) / 0.029)
            contact += sm(catch_head * (J[:, 8, 2] - 1.33).clamp(max=0) / 0.078)
            contact += sm((major[:, None] * left_right * z) / 0.004)
            contact += sm(wrist_clear_mask[:, None] * (J[:, 20:22, 2] - 0.076).clamp(max=0) / 0.015)
            contact += sm((sk * z).clamp(-0.04, 0.04) / 0.005)
            joint += 0.22 * sm((speed(U[:, :10]).norm(dim=(-1, -2)) - 17).clamp(min=0) / 2.0)
            joint += 0.12 * sm(
                (accel(J[:, [4, 5, 7, 8, 15, 20, 21]] - pos[:, None]).norm(dim=-1) - 105).clamp(min=0)
                / 25.0
            )
            joint += 0.12 * sm((speed(J[:, 7:9]).norm(dim=-1) - 9.0).clamp(min=0) / 1.1)
            # Wrist follows the other boot when held. Allow for the length of the hand.
            joint += sm(hold * ((J[:, 21] - J[:, 7]).norm(dim=-1) - 0.243).clamp(min=0) / 0.036)
            joint += sm(cross_sit * ((J[:, 20] - J[:, 8]).norm(dim=-1) - 0.24).clamp(min=0) / 0.045)
            # Non-neighbouring bone separation as a soft margin, evaluated densely afterwards.
            seg = J[:, bones, None] * line_t + J[:, parent_bones, None] * (1 - line_t)
            for x, y in [
                ([2, 2, 2, 2, 0, 0, 0, 0], [4, 5, 6, 7, 4, 5, 6, 7]),
                ([2, 6, 1, 1], [3, 7, 6, 7]),
            ]:
                diff = seg[:, x, :, None] - seg[:, y, None, :]
                sep += sm((diff.norm(dim=-1).amin((2, 3)) - 0.052).clamp(max=0) / 0.012)
            sep += penalty(J[pair], br[pair], heel[pair])
            zm, jm, bm, hm = middle(pos, U)
            if flex:
                zm, sub_cost = cuff_terms(jm,bm,zm,stage)
                contact += .25*sub_cost
            sep += penalty(jm[selected_pair], bm[selected_pair], hm[selected_pair])
            contact += sm((zm + 0.0004).clamp(max=0) / [0.006, 0.0025, 0.0011][stage])
            contact += sm((z + 0.0001).clamp(max=0) / [0.006, 0.0025, 0.0011][stage])
            contact += 0.08 * (both[full_idx] * rob(zm / 0.004)).sum()
            if solid_contact:
                ground_pair = torch.minimum(grounded[1:], grounded[:-1])
                if steel_support:
                    ordinary = torch.minimum(normal_ice[1:],normal_ice[:-1])
                    contact += .12*bearing_cost(jm,bm,ground_pair[full_idx],ordinary[full_idx],stage)
                gap = zm.amin(1)
                contact += .45 * (ground_pair[full_idx] * rob(gap / (1.6 * floor_sigma))).sum()
                contact += sm((gap + .00012).clamp(max=0) / (.55 * floor_sigma))
        if flight_reference is not None:
            # A short, observed crossed-leg hold in the rotating pelvis frame.
            relative = (J[:, 7] - J[:, 8])[:, None] @ RR[:, 0]
            delta = U[:, leg_index] - flight_reference
            joint += (flight_weight * (delta**2).sum((1, 2, 3)) / 0.24**2).sum()
            joint += sm((relative[:, 0, 2] - 0.061).clamp(max=0) * flight_weight / 0.011)
            joint += sm((relative[:, 0, 0] + 0.041).clamp(min=0) * flight_weight / 0.016)
            joint += 0.5 * sm((speed(relative).norm(dim=-1) - 2.0).clamp(min=0) / 0.6)
        terms = torch.stack((image, contact, dynamics, glide, joint, sep, cutfit * cut_weight * 2.5))
        return terms.sum() / n, terms

    stage_summary = []
    for stage, frac in enumerate((0.34, 0.34, 0.32)):
        with torch.no_grad():
            stage_init, _ = loss(stage)
            stage_init_val = float(stage_init.detach())
        if not np.isfinite(stage_init_val):
            raise RuntimeError(f"world_fit stage {stage} started with non-finite loss")
        best_val = stage_init_val
        best_vars = vars_.detach().clone()

        def _run_lbfgs(max_it: int, max_ev: int):
            nonlocal best_val, best_vars
            optimizer = torch.optim.LBFGS(
                [vars_],
                max_iter=max(1, max_it),
                max_eval=max(1, max_ev),
                history_size=18,
                tolerance_grad=1.0e-9,
                tolerance_change=1.0e-11,
                line_search_fn="strong_wolfe",
            )

            def closure():
                nonlocal best_val, best_vars
                optimizer.zero_grad()
                value, cost = loss(stage)
                val_f = float(value.detach())
                if np.isfinite(val_f) and torch.isfinite(vars_).all() and val_f < best_val:
                    best_val = val_f
                    best_vars = vars_.detach().clone()
                if torch.isfinite(value):
                    value.backward()
                if len(logs) % 50 == 0:
                    print(stage, len(logs), val_f, np.round(arr(cost) / n, 4), flush=True)
                logs.append(value.detach())
                return value

            optimizer.step(closure)
            with torch.no_grad():
                cur_val = float(loss(stage)[0].detach())
            if (not np.isfinite(cur_val)) or (not torch.isfinite(vars_).all()) or cur_val > best_val:
                with torch.no_grad():
                    vars_.data.copy_(best_vars)

        stage_iters = max(1, int(steps * frac))
        _run_lbfgs(stage_iters, steps)

        # If strong-Wolfe L-BFGS stalled immediately on a stiff barrier (e.g. 50 Hz solid_contact),
        # perform a bounded monotonic Adam warm-recovery and retry L-BFGS.
        if best_val >= stage_init_val - 1.0e-5 and steps >= 10:
            adam = torch.optim.Adam([vars_], lr=0.025)
            for _ in range(min(40, max(10, stage_iters // 2))):
                adam.zero_grad()
                value, _ = loss(stage)
                val_f = float(value.detach())
                if not np.isfinite(val_f):
                    with torch.no_grad():
                        vars_.data.copy_(best_vars)
                    break
                if val_f < best_val:
                    best_val = val_f
                    best_vars = vars_.detach().clone()
                value.backward()
                torch.nn.utils.clip_grad_norm_([vars_], 50.0)
                adam.step()
            with torch.no_grad():
                vars_.data.copy_(best_vars)
            _run_lbfgs(max(1, stage_iters // 2), max(1, steps // 2))

        with torch.no_grad():
            stage_end_val = float(loss(stage)[0].detach())
        stage_summary.append(dict(stage=stage, init=stage_init_val, best=best_val, end=stage_end_val))
        if check_convergence and ((not np.isfinite(stage_end_val)) or stage_end_val > stage_init_val * 1.02 + 1.0e-5):
            raise RuntimeError(
                f"world_fit stage {stage} diverged: init={stage_init_val:.4f}, best={best_val:.4f}, end={stage_end_val:.4f}"
            )
    with torch.no_grad():
        pos, J, RR, U, coco, br, foot, sole, heel, com = fk()
        params = quat_matrices(body["local_quaternion"])
        params[:, :22] = arr(U)
        output = dict(
            body,
            pelvis_world_m=arr(pos),
            local_quaternion=make_quat(params),
            initial_pelvis_m=body["pelvis_world_m"],
            initial_rotations=body["local_quaternion"],
            optimization_loss=arr(torch.stack(logs)),
            stage_loss_summary_json=np.asarray(json.dumps(stage_summary)),
            image_state_ns=axis.time_ns,
            fitted_support=arr(support),
            air=events["air"],
            event_kind=events["kind"],
        )
    if associations is not None:
        output["key_association"] = associations
    if flex:
        from .programme_skate_assembly import refresh_shin_flex
        output = refresh_shin_flex(output)
    return output


def minima(packet, state, *, sample_index=None):
    """Left, right minimum Z over the actual mesh and the corresponding vertices."""
    R = state["rotations"][:, 7:9]
    J = state["joints"][:, 7:9]
    mesh = packet["skate_mesh_local_m"]
    if "skate_upper_coefficients" in packet:
        from .programme_skate_assembly import exposed_boot_vertices
        if sample_index is None:
            if len(J) != len(packet["skate_upper_coefficients"]):
                raise ValueError("Need fractional motion indices to sample a moving cuff")
            sample_index = np.arange(len(J))
        mesh = exposed_boot_vertices(packet,sample_index)
        z = np.einsum("nfi,nfvi->nfv",R[:,:,2],mesh)
        sel = z.argmin(2)
        pts = mesh[np.arange(len(J))[:,None],np.arange(2),sel]
        return J + np.einsum("nfij,nfj->nfi",R,pts), sel
    z = J[:, :, 2, None] + np.einsum("nfi,fvi->nfv", R[:, :, 2], mesh)
    sel = z.argmin(2)
    ij = np.arange(2)[None, :]
    pt = J + np.einsum("nfij,nfj->nfi", R, mesh[ij, sel])
    return pt, sel


def contact_minima(packet,state):
    """Exact contact vertices for steel, tooth and shell at all native states.

    The lowest rim of a banked boot is a clearance reading, never a substitute
    for the working edge. Index each component in the original mesh.
    """
    from .programme_skate_assembly import exposed_boot_vertices
    faces = packet['skate_mesh_faces']
    parts = packet['skate_mesh_parts']
    blade = np.isin(parts,['steel_runner','toe_pick_head'])
    idx = [np.unique(faces[mask]) for mask in (blade,~blade)]
    if not all(map(len,idx)):
        raise ValueError('The assembly must contain steel and a shell')
    j = state['joints'][:,7:9]
    rot = state['rotations'][:,7:9]
    if 'skate_upper_coefficients' in packet and len(j)!=len(packet['skate_upper_coefficients']):
        raise ValueError('Require one upper shape per body state')
    result = {}
    for key in ('steel','boot'):
        result[key+'_lowest'] = np.empty_like(j)
        result[key+'_vertex'] = np.empty(j.shape[:2],dtype=np.int64)
    for a in range(0,len(j),256):
        r = slice(a,min(a+256,len(j)))
        ids = np.arange(r.start,r.stop)
        mesh = exposed_boot_vertices(packet,ids)
        v = np.broadcast_to(mesh,(len(ids),*mesh.shape[-3:]))
        z = np.einsum('nfi,nfvi->nfv',rot[r,:,2],v)
        for key,sub in zip(('steel','boot'),idx):
            sel = sub[z[...,sub].argmin(2)]
            pt = v[np.arange(len(ids))[:,None],np.arange(2),sel]
            result[key+'_lowest'][r] = j[r]+np.einsum('nfij,nfj->nfi',rot[r],pt)
            result[key+'_vertex'][r] = sel
    return result


def assess(track, packet, pix, events, layers=None):
    """Reprojection, boot clearance and time derivatives at every action state."""
    from rinkspace.rink_optics import project_optical

    motion = ProgrammeMotion.from_exposures(track, packet)
    axis = motion.motion_axis
    t = motion.times
    state = motion(t)
    J, R = state["joints"], state["rotations"]
    materials = contact_minima(packet,state)
    steel,boot = materials['steel_lowest'],materials['boot_lowest']
    use_steel = steel[...,2] <= boot[...,2]
    floor = np.where(use_steel[...,None],steel,boot)
    idx = np.where(use_steel,materials['steel_vertex'],materials['boot_vertex'])
    c = coco_xyz(packet, J, R)
    primary_row = primary(track)
    basis = R[:, 7:9] @ packet["shoe_mount_basis"]
    T = J[:, 7:9] - np.einsum("nfij,fj->nfi", basis, packet["shoe_anchor_local_m"])
    pix0 = pix["whole"][track.frame - track.frame[0]] if layers is None else layers["whole"]
    use = pix0[:, :17, 2] > 0.45
    points = np.concatenate([c, J[:, [4, 5, 7, 8]], floor], 1)
    prediction = np.stack([project_optical(q, points[i]) for i, q in zip(axis.row_to_state, track.c)])
    delta = np.linalg.norm(prediction[:, :17] - pix0[:, :17, :2], axis=2)
    # Keep unmodified detector slots in 'error' for a like-for-like
    # comparison with previous releases. Associated errors are additional.
    mapped = np.asarray(packet.get('key_association',np.tile(np.arange(17),(len(delta),1))))[:,:17]
    corrected = prediction[np.arange(len(delta))[:,None],mapped]
    registered = np.linalg.norm(corrected-pix0[:,:17,:2],axis=2)
    u = delta.copy()
    u[~use] = np.nan
    frame_error = np.full(len(u), np.nan)
    ok = np.isfinite(u).any(1)
    frame_error[ok] = np.nanmedian(u[ok], axis=1)
    dt = np.diff(t)
    speed = np.linalg.norm(np.diff(state["com"], axis=0) / dt[:, None], axis=1)
    a = timed_difference(t) @ state["com"]
    print(
        "error", np.nanpercentile(u, [50, 90, 95, 99]), "frame", np.nanpercentile(frame_error, [50, 95, 99])
    )
    print("floor mm", np.percentile(floor[:, :, 2].min(1) * 1000, [0, 5, 25, 50, 75, 95, 100]))
    print(
        "speed",
        np.percentile(speed, [50, 90, 95, 99, 100]),
        "acc",
        np.percentile(np.linalg.norm(a, axis=1), [50, 90, 95, 99, 100]),
    )
    for s in np.unique(track.shot):
        ii = track.shot == s
        ix = axis.row_to_state[ii]
        print(
            s,
            np.round(np.nanpercentile(frame_error[ii], [50, 95]), 2),
            np.round(np.percentile(J[ix, 0, 2], [0, 50, 100]), 3),
            np.round(np.percentile(floor[ix, :, 2].min(1) * 1000, [0, 50, 95]), 1),
        )
    return dict(
        motion_ns=axis.time_ns,
        frame=track.frame[primary_row],
        pts=track.pts[primary_row],
        layer_frame=track.frame,
        layer_pts=track.pts,
        layer_shot=track.shot,
        layer_state=axis.row_to_state,
        joint=J,
        rotation=R,
        shoe_R=basis,
        shoe_t=T,
        com=state["com"],
        speed=speed,
        com_a=a,
        lowest=floor,
        vertex=idx,
        obs=pix0[:, :17],
        prediction=prediction,
        error=delta,
        key_association=mapped,
        associated_error=registered,
        frame_error=frame_error,
        **materials,
    )


def refine_free_boot(
    track, packet, records, *, extension=False, pelvis_fit=False, keep_knee=False,
    padding=5, steps=210, device="cpu"
):
    """Refit one raised boot over a continuous interval using source-space marks.

    The supporting knee, shin and blade stay fixed at each knot. Read the
    centre of the opening, toe cap, runner tail and front of the runner in
    pixels. Missing features need no entry. Call per free-leg interval, then
    recompute the between-exposure clearance curve and check it. A pelvis
    update also adjusts the stance thigh and compensates in the spine.
    Use keep_knee to preserve observed extension when testing depth branches.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import quat_matrices, with_local_quaternions
    from .programme_skate_assembly import refresh_shin_flex

    if not records or padding < 2:
        raise ValueError("Expected material readings and two or more neighbours")
    side = records[0]["foot"]
    if side not in ("L", "R") or any(r["foot"] != side for r in records):
        raise ValueError("Use a single free leg")
    leg = "LR".index(side)
    motion = ProgrammeMotion.from_exposures(track, packet)
    rows, slots, measured, weight = [], [], [], []
    for r in records:
        sel = track.rows_at(int(r["pts"]))
        sel = sel[(track.shot[sel] == r["shot"]) & (track.frame[sel] == r["frame"])]
        if len(sel) != 1:
            raise ValueError("Ambiguous or missing source exposure")
        rows.append(int(sel[0]))
        slots.append(("cuff", "toe", "tail", "front").index(r["region"]))
        measured.append(r["uv"])
        weight.append(float(r["weight"]))
    if not np.isfinite(measured).all() or not np.isfinite(weight).all() or min(weight) <= 0:
        raise ValueError("Invalid free-boot mark")
    if np.shape(measured) != (len(rows), 2):
        raise ValueError("Expected a pixel pair at each free-boot mark")
    states = motion.motion_axis.row_to_state[rows]
    ii = np.arange(states.min() - padding, states.max() + padding + 1)
    if ii[0] < 0 or ii[-1] >= len(motion.times):
        raise ValueError("Missing neighbours in the requested interval")

    def f(a):
        return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float64)

    hip, knee, ankle = chain = [1 + leg, 4 + leg, 7 + leg]
    original = motion(motion.times[ii])
    base = f(original["rotations"][:, 0])
    origin = f(original["joints"][:, hip])
    knee0 = f(original["joints"][:, knee])
    ankle0 = f(original["joints"][:, ankle])
    offsets = f(np.diff(packet["rest"][chain], axis=0))
    q0 = packet["local_quaternion"]
    reference = f(quat_matrices(q0[ii][:, chain]))
    taper = f(np.minimum(1.0, np.minimum(ii - ii[0], ii[-1] - ii) / padding))[:, None, None]
    dt = f(np.diff(motion.times[ii]))
    c = f(track.c[rows])
    view = f(Rotation.from_rotvec(track.c[rows, 3:6]).as_matrix())
    obs = f(measured)
    weight = f(weight) * f(track.weight[rows])
    point = torch.as_tensor(slots, device=device)
    index = torch.as_tensor(states - ii[0], device=device, dtype=torch.long)

    mount = f(packet["shoe_mount_basis"][leg])
    upper = np.unique(packet["skate_mesh_faces"][packet["skate_mesh_parts"] == "upper"])
    skin = f(packet["skate_mesh_local_m"][leg, upper])
    modes = f(packet["skate_upper_basis_local_m"][leg])
    slope0 = f(packet["skate_shin_slope"][leg])
    lip = int(packet["skate_lip_index"])
    n = int(packet["skate_upper_rings"])
    edge = f(packet["skate_edge_local_m"][leg].mean(0))
    tooth = packet["skate_mesh_parts"] == "toe_pick_head"
    steel = torch.cat(
        (edge, f(packet["skate_mesh_local_m"][leg, np.unique(packet["skate_mesh_faces"][tooth])]))
    )
    std = f([[0.22, 0.28, 0.23], [0.23, 0.12, 0.095], [0.29, 0.24, 0.23]])
    if keep_knee:
        std[1] = 0.
    x = torch.zeros((len(ii), 3, 3), device=device, dtype=torch.float64, requires_grad=True)

    pelvis0 = f(original["joints"][:, 0])
    support, stance_knee = 2 - leg, 5 - leg
    rest = f(packet["rest"])
    R1 = f(original["rotations"][:, support])
    R4 = f(original["rotations"][:, stance_knee])
    knee_fixed = f(original["joints"][:, stance_knee])
    spine = f(original["rotations"][:, 3])
    top = f(original["joints"][:, 12])
    low_back = f(original["joints"][:, 3])
    reach = top - low_back

    # Allow the pelvis to turn about the stance knee. Keep the supporting
    # tibia and shoe fixed in world space. A compensating bend in the spine
    # keeps the previous upper-body image alignment.
    def pivot():
        if not pelvis_fit:
            return base, origin, pelvis0, {}, 0.0
        w = param * taper
        rot = axis_angle_to_matrix(w * factors)
        root, thigh, chest = rot.unbind(dim=1)
        pelvis = root @ base
        stance = thigh @ R1
        a = knee_fixed - stance @ (rest[stance_knee] - rest[support])
        pos = a - pelvis @ (rest[support] - rest[0])
        h = pos + pelvis @ (rest[hip] - rest[0])
        p3 = pos + pelvis @ (rest[3] - rest[0])
        head = p3 + (chest @ reach[:, :, None]).squeeze(-1)
        joints = {
            0: pelvis,
            support: pelvis.transpose(1, 2) @ stance,
            stance_knee: stance.transpose(1, 2) @ R4,
            3: pelvis.transpose(1, 2) @ chest @ spine,
        }
        for bone, before in upper_joints.items():
            joints[bone] = rotated_back @ chest.transpose(1, 2) @ before
        offset = pos - pelvis0
        reg = 0.45 * param.square().sum() + ((head - top) / 0.005).square().sum()
        reg += 0.72 * (offset / 0.036).square().sum()
        reg += 1.5 * ((offset.diff(dim=0) / dt[:, None]).diff(dim=0) / 0.22).square().sum()
        reg += 0.56 * (w.diff(dim=0) / 0.56).square().sum()
        reg += 0.54 * (w.diff(dim=0, n=2) / 0.37).square().sum()
        return pelvis, h, pos, joints, reg

    variables = [x]
    if pelvis_fit:
        param = torch.zeros_like(x, requires_grad=True)
        variables.append(param)
        factors = f([[0.095, 0.095, 0.165], [0.11, 0.11, 0.11], [0.13, 0.13, 0.10]])
        rotated_back = f(original["rotations"][:, 9]).transpose(1, 2)
        upper_joints = {i: f(original["rotations"][:, i]) for i in (12, 13, 14)}

    def evaluate():
        hips, pivot_pt, pos, joints, reg = pivot()
        local = reference @ axis_angle_to_matrix(x * taper * std)
        femur = hips @ local[:, 0]
        shin = femur @ local[:, 1]
        boot = shin @ local[:, 2]
        a = pivot_pt + femur @ offsets[0]
        b = a + shin @ offsets[1]
        ray = ((a - b)[:, None] @ boot @ mount).squeeze(1)
        slope = ray[:, :2] / ray[:, 2:].clamp_min(0.12)
        bend = slope - slope0
        v = skin + torch.einsum("ni,ivj->nvj", bend.clamp(-0.65, 0.65), modes)
        rim = v[:, 3 : 6 * lip + 4 : 6]
        opening = 0.5 * (rim[:, 0] + rim[:, -1])
        tip = v[:, 6 * (n - 2) : 6 * (n - 1)].mean(1)
        pts = torch.stack((opening, tip, edge[0].expand_as(a), edge[-1].expand_as(a)), 1)
        xyz = b[:, None] + pts @ boot.transpose(1, 2)
        uv = torch_optical(c, view, xyz[index, point, None])[:, 0]
        wall = rim @ mount
        rear = wall[:, :, :2] - wall[:, :, 2:] * slope[:, None]
        inner = v[:, 4 : 6 * lip + 5 : 6] @ mount
        other = slope[:, 1, None] * inner[:, :, 2] - inner[:, :, 1]
        gaps = torch.stack(
            (-rear[:, 0, 0], rear[:, -1, 0], rear[:, 1:-1, 1].amin(1), other[:, 1:-1].amin(1)), 1
        )
        low = b[:, 2] + (steel @ boot[:, 2, :, None]).squeeze(-1).amin(1)
        return local, uv, a, b, gaps, bend, low, pivot_pt, pos, joints, reg

    opt = torch.optim.LBFGS(variables, max_iter=steps, history_size=24, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        local, uv, a, b, gaps, bend, low, pivot_pt, pos, joints, reg = evaluate()
        loss = (weight * 8.0 * (torch.sqrt(1.0 + ((uv - obs) / 10.0).square().sum(1)) - 1.0)).sum()
        loss += 0.11 * x.square().sum()
        loss += 0.18 * ((a - knee0) / 0.055).square().sum() + 0.04 * ((b - ankle0) / 0.10).square().sum()
        vel = local.diff(dim=0) / dt[:, None, None, None]
        loss += 0.024 * (vel / 6.0).square().sum() + 0.31 * (vel.diff(dim=0) / 4.0).square().sum()
        loss += 0.6 * (((b - a).diff(dim=0) / dt[:, None]).diff(dim=0) / 2.0).square().sum()
        loss += ((gaps - 0.008).clamp_max(0) / 0.001).square().sum()
        loss += 0.5 * ((bend[:, 1].abs() - 0.3).clamp_min(0) / 0.09).square().sum()
        loss += 0.45 * ((bend[:, 0] + 0.78).clamp_max(0) / 0.14).square().sum()
        loss += ((low - 0.004).clamp_max(0) / 0.0008).square().sum()
        if extension:
            # A stretched free leg sweeps in azimuth during a spin. Its
            # height above ice should not jump when it crosses the stance.
            u = (b - pivot_pt)[:, :2]
            az = torch.atan2(u[:-1, 0] * u[1:, 1] - u[:-1, 1] * u[1:, 0], (u[:-1] * u[1:]).sum(1))
            lift = torch.stack((a[:, 2], b[:, 2]), 1).diff(dim=0) / dt[:, None]
            loss += ((az / dt).diff() / 2.2).square().sum()
            loss += 0.5 * (lift / 1.3).square().sum() + (lift.diff(dim=0) / 0.56).square().sum()
            bend_leg = (a - pivot_pt) / offsets[0].norm() - (b - a) / offsets[1].norm()
            loss += 0.55 * (bend_leg / 0.21).square().sum()
        loss += reg
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        val = evaluate()
        local = val[0].cpu().numpy()
    q = q0.copy()
    for i, k in enumerate(chain):
        q[ii[1:-1], k] = make_quat(local[1:-1, i])
    root = packet["pelvis_world_m"].copy()
    if pelvis_fit:
        root[ii[1:-1]] = val[8].cpu().numpy()[1:-1]
        for bone, rot in val[9].items():
            q[ii[1:-1], bone] = make_quat(rot[1:-1].cpu().numpy())
    clean = {k: v for k, v in packet.items() if not k.startswith("stance_ik_curve_")}
    return refresh_shin_flex(with_local_quaternions(clean, q, pelvis_world_m=root))


def free_boot_depth_branch(track, packet, reference, records, *, seed_frames, yaw_rad,
                           blend_frames, steps=300):
    """Try a different hip yaw while preserving the observed knee extension.

    Use the previous solution on both ends, especially where the free foot
    just passed the stance blade. Return a candidate for re-seating and
    clearance review, with no changes to the stance leg or upper body.
    """
    from .programme_world_motion import quat_matrices, with_local_quaternions
    from .programme_skate_assembly import refresh_shin_flex

    for key in ("motion_state_ns", "rest", "shoe_mount_basis", "skate_mesh_local_m"):
        if not np.array_equal(packet[key], reference[key]):
            raise ValueError("Incompatible motion or skate geometry")
    side = "LR".index(records[0]["foot"])
    hip = 1 + side
    frames = track.frame[primary(track)]
    sel = np.flatnonzero((frames >= seed_frames[0]) & (frames <= seed_frames[1]))
    a, b, c, d = blend_frames
    if len(sel) < 3 or not (a < b <= c < d) or not np.isfinite(yaw_rad):
        raise ValueError("Invalid free-leg depth window")
    old = reference["local_quaternion"].copy()
    rot = quat_matrices(old[sel])
    angle = yaw_rad * np.sin(np.linspace(0, np.pi, len(sel)))**2
    world = Rotation.from_rotvec(np.c_[np.zeros((len(sel), 2)), angle]).as_matrix()
    delta = rot[:, 0].transpose(0, 2, 1) @ world @ rot[:, 0]
    old[sel, hip] = make_quat(delta @ rot[:, hip])
    seed = with_local_quaternions(reference, old)
    result = refine_free_boot(track, seed, records, keep_knee=True, steps=steps)

    q = packet["local_quaternion"].copy()
    chain = [hip, hip + 3, hip + 6]
    x = np.minimum((frames-a)/(b-a), (d-frames)/(d-c)).clip(0., 1.)
    weight = (x*x*(3.-2.*x))[:, None, None]
    target = result["local_quaternion"][:, chain]
    dot = (target*q[:, chain]).sum(-1, keepdims=True)
    mixed = (1.-weight)*q[:, chain] + weight*target*np.where(dot < 0, -1, 1)
    mixed /= np.linalg.norm(mixed, axis=2, keepdims=True)
    q[np.ix_(x > 0, chain)] = mixed[x > 0]
    clean = {k:v for k,v in packet.items() if not k.startswith("stance_ik_curve_")}
    return refresh_shin_flex(with_local_quaternions(clean, q))


def refine_flight_chest(track, packet, observations, spans, *, device='cuda', steps=160,
                        wrist_guides=()):
    """Refit torso and arms through short reversals, without retiming the flight.

    Spans index the first and last states to refine. Use the hip frame as a
    reference for *changes* of shoulder azimuth. Preserve the measured pixels
    and the original lower body, including its subframe contact curve.
    Optional source-space wrist readings are in physical left/right order,
    independent of detector slot permutations.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_world_motion import quat_matrices, with_local_quaternions

    def f(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    motion = ProgrammeMotion.from_exposures(track,packet)
    result = packet['local_quaternion'].copy()
    rest = f(packet['rest'][:22])
    weights = f(packet['coco_weight'])
    offset = f(packet['coco_offset'])
    guides = []
    for guide in wrist_guides:
        match = track.rows_at(int(guide["pts"]))
        match = match[(track.frame[match] == guide["frame"]) & (track.shot[match] == guide["shot"])]
        if (len(match) != 1 or guide["side"] not in ("L", "R")
                or np.shape(guide["uv"]) != (2,) or not np.isfinite(guide["uv"]).all()):
            raise ValueError("Unbound wrist guide")
        row = int(match[0])
        guides.append((row, 20 + "LR".index(guide["side"]), guide["uv"]))
    for start,stop in spans:
        if not (4<=start<stop<len(motion.times)-4):
            raise ValueError('Flight needs four neighbouring samples on each side')
        ii = np.arange(start-4, stop+5)
        rows = np.flatnonzero(np.isin(motion.motion_axis.row_to_state,ii))
        local_rows = {r: i for i, r in enumerate(rows)}
        manual = [(local_rows[r], k, uv) for r, k, uv in guides if r in local_rows]
        if manual:
            rs, ks, xy = zip(*manual)
            gi = torch.as_tensor(rs, device=device)
            joints = torch.as_tensor(ks, device=device)
            target = f(xy)
        state = torch.as_tensor(motion.motion_axis.row_to_state[rows]-ii[0],device=device,dtype=torch.long)
        c = f(track.c[rows])
        view = f(Rotation.from_rotvec(track.c[rows,3:6]).as_matrix())
        pix = observations['whole'][track.frame[rows]-track.frame.min(),:17]
        obs = f(np.nan_to_num(pix[:,:,:2]))
        w = f(np.nan_to_num(pix[:,:,2]).clip(0,1)**2*track.weight[rows,None])
        assoc = torch.as_tensor(packet['key_association'][rows,:17],device=device,dtype=torch.long)
        U = f(quat_matrices(result[ii,:22]))
        root = f(packet['pelvis_world_m'][ii])
        dt = f(np.diff(motion.times[ii]))
        targets = np.array([3,6,9,12,13,14,15,16,17,18,19])
        taper = f(np.minimum(1., np.minimum(ii-ii[0],ii[-1]-ii)/3.))[:,None,None]
        x = torch.zeros((len(ii),len(targets),3),device=device,requires_grad=True)
        angular_sd = f([.12,.12,.17,.17,.13,.13,.15,.24,.24,.22,.22])[None,:,None]

        def forward():
            delta = x*angular_sd*taper
            local = U.clone()
            local[:,targets] = U[:,targets] @ axis_angle_to_matrix(delta)
            J,R = [root],[U[:,0]]
            for j in range(1,22):
                p = packet['parents'][j]
                J.append(J[p]+R[p]@(rest[j]-rest[p]))
                R.append(R[p]@local[:,j])
            return torch.stack(J,1),torch.stack(R,1),local,delta

        def rate(u):
            a,b = u[:-1,:2],u[1:,:2]
            return torch.atan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(-1))/dt

        opt = torch.optim.LBFGS([x], max_iter=steps, history_size=18,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            j,r,local,delta = forward()
            marks = weights @ j + torch.einsum('ojk,njdk->nod',offset,r)
            uv = torch_optical(c,view,marks[state])
            residual = torch.gather(uv,1,assoc[:,:,None].expand(-1,-1,2))-obs
            image = (w*4.*torch.log1p(residual.square().sum(-1)/196.)).sum()
            if manual:
                wrist = j[state[gi],joints][:,None]
                err = torch_optical(c[gi],view[gi],wrist)[:,0]-target
                image = image + 5.*(err/10.).square().sum()
            shoulder = rate(j[:,16]-j[:,17])
            hip = rate(j[:,1]-j[:,2])
            twist = shoulder-hip
            turn = (twist/6.).square().sum()+(twist.diff()/6.).square().sum()
            # Smooth the upper limbs in the co-rotating pelvis frame.
            hands = (j[:,16:22]-root[:,None]) @ r[:,0]
            speed = hands.diff(dim=0)/dt[:,None,None]
            loss = image+.47*x.square().sum()+turn+(speed.diff(dim=0)/2.6).square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            u = forward()[2].double().cpu().numpy()
            for bone in targets:
                result[ii,bone] = make_quat(u[:,bone])
    return with_local_quaternions(packet,result)


def rotations_z(angle):
    return Rotation.from_euler("z", angle).as_matrix()


def smooth_basis(M, axis=0):
    u, _, v = np.linalg.svd(M)
    u[..., 2] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def rotation_seed(track, body, spans, turns):
    """Estimate angular phase before smoothing a pose in its co-rotating frame.

    Spans are programme observations. Each can supply independent unwrapped
    head bearings or a bounded angular speed range for a local periodogram.
    """
    from .programme_world_motion import quat_matrices
    from scipy.interpolate import PchipInterpolator

    p = body["pelvis_world_m"].copy()
    v = quat_matrices(body["local_quaternion"])
    j, R, _, _ = evaluate_fk(p, v, body, body["mount_local_m"])
    axis = track.motion_axis()
    frames = track.frame[primary(track)]
    heading = np.arctan2(R[:, 0, 1, 0], R[:, 0, 0, 0])
    head_angle = np.arctan2(j[:, 15, 1] - p[:, 1], j[:, 15, 0] - p[:, 0])
    phase = np.full(len(frames), np.nan)
    for sp in spans:
        i = np.flatnonzero((frames >= sp["start"]) & (frames <= sp["end"]))
        t = axis.seconds[i]
        if len(i) < 3:
            raise ValueError("Insufficient frames in observed turn")
        if "bearing" in sp:
            ref = np.array(sp["bearing"])
            knots = np.interp(ref[:, 0], frames[i], t)
            phi = PchipInterpolator(knots, np.radians(ref[:, 1]))(t)
            source = np.flatnonzero((frames >= sp["source"][0]) & (frames <= sp["source"][1]))
            basis = head_angle[source]
        elif "flight" in sp:
            knots, angle = turns[sp["flight"]]
            phi = np.interp(t, knots, angle)
            source = i
            basis = heading[i]
        else:
            vel = np.deg2rad(np.arange(*sp["omega"], 0.25)) / 0.04
            w = t[:, None] - t[None, :]
            G = np.exp(-0.5 * (w / sp.get("width", 0.27)) ** 2)
            wave = np.exp(1j * (heading[i, None] + (t[0] - t[:, None]) * vel[None]))
            fit = G @ wave
            ix = np.argmax(np.abs(fit), 1)
            phi = np.angle(fit[np.arange(len(i)), ix]) + (t - t[0]) * vel[ix]
            phi = gaussian_filter1d(np.unwrap(phi), 1.1, mode="nearest")
            source = i
            basis = heading[i]
        raw = v[source].copy()
        raw[:, 0] = rotations_z(-basis) @ raw[:, 0]
        score = np.ones(len(source))
        if "free" in sp:
            free = 7 + sp["free"]
            score = np.where(j[source, free, 2] >= sp["min_z"], 1.0, 0.01)
        if "source" in sp:
            A = np.broadcast_to(np.nanmedian(raw, 0), (len(i), *raw.shape[1:]))
        else:
            radius = sp.get("smooth", 0.13)
            weight = score[None] * np.exp(-0.5 * ((t[:, None] - t[None, :]) / radius) ** 2)
            A = ((weight / weight.sum(1, keepdims=True)) @ raw.reshape(len(raw), -1)).reshape(
                len(i), 55, 3, 3
            )
        aligned = smooth_basis(A)
        aligned[:, 0] = rotations_z(phi) @ aligned[:, 0]
        v[i] = aligned
        phase[i] = phi
        if "pivot" in sp:
            # A foot path in rink coordinates, provided by the clip's own measurements.
            tmp = evaluate_fk(np.zeros((len(i), 3)), v[i], body, body["mount_local_m"])
            ankle = tmp[0][:, sp["pivot_ankle"]]
            bp = np.array(sp["pivot"])
            center = np.stack([np.interp(t, np.interp(bp[:, 0], frames[i], t), x) for x in bp[:, 1:].T], 1)
            p[i] = center - ankle
    # Remove isolated 180 degree reversals of a joint between adjacent observations.
    for _ in range(2):
        mid = smooth_basis(v[2:] + v[:-2])
        bad = (np.linalg.norm(v[1:-1] - mid, axis=(-2, -1)) > 1.28) & (
            np.linalg.norm(v[2:] - v[:-2], axis=(-2, -1)) < 1.4
        )
        v[1:-1][bad] = mid[bad]
    return dict(body, pelvis_world_m=p, local_quaternion=make_quat(v), turn_phase=phase)


def fit_boot_lining(packet, *, profile_sole=False):
    """Estimate the unobserved soft foot inside each rigid boot.

    The neutral regressed ankle is not the circumcentre of the sole. Fit a
    lateral seat and plantar pitch from the subject's neutral sole to the
    existing inner rings. Below the ankle the suede and the foot move together.
    Blend back to normal skinning above the instep. Never move joints, mass,
    blades or observed surfaces of the shoe in this operation.
    """
    from .body_prior import SMPLX_MODEL

    with np.load(SMPLX_MODEL) as sm:
        neutral = sm["v_template"] + sm["shapedirs"][:, :, :10] @ packet["betas"]
        W = sm["weights"]
    ids = []
    corrected = []
    mix = []
    metrics = []
    side = []
    for f in (0, 1):
        n = int(packet["skate_upper_rings"])
        basis = packet["shoe_mount_basis"][f]
        anchor = packet["shoe_anchor_local_m"][f]
        rings = packet["skate_cavity_local_m"][f, : 6 * n].reshape(n, 6, 3) @ basis + anchor
        knots = rings[:, 0, 0]
        x = (neutral - packet["rest"][7 + f]) @ basis + anchor
        use = np.isin(W.argmax(1), [4 + f, 7 + f, 10 + f]) & (x[:, 2] < rings[:, 3, 2].max() + 0.04)
        local = x[use].copy()
        bare = local.copy()
        mask = local[:, 2] < anchor[2] - 0.025
        plantar = local[mask]
        lo, hi = np.percentile(plantar[:, 0], [0.2, 99.8])
        rear = plantar[plantar[:, 0] < lo + 0.33 * (hi - lo)]
        front = plantar[plantar[:, 0] > lo + 0.58 * (hi - lo)]

        def centre(y):
            return np.mean(np.percentile(y, [1, 99]))

        xshift = 0.5 * (knots[0] + knots[-1] - lo - hi)
        u = np.clip(
            (local[:, 0] - np.mean(rear[:, 0])) / (np.mean(front[:, 0]) - np.mean(rear[:, 0])), 0, 1
        )
        lateral = np.array([centre(part[:, 1]) for part in (rear, front)])
        sole = np.array([np.percentile(part[:, 2], 1) for part in (rear, front)])
        local[:, 0] = np.clip(local[:, 0] + xshift, knots[0] + 0.001, knots[-1] - 0.001)
        local[:, 1] -= lateral[0] + u * (lateral[1] - lateral[0])

        def height(k):
            return np.interp(local[:, 0], knots, rings[:, k, 2])

        def width(k):
            return np.interp(local[:, 0], knots, rings[:, k, 1])

        low, middle, high = height(1), height(2), height(3)
        if profile_sole:
            # The anatomical mount already carries the pitch of the last.
            # Measure remaining plantar clearance at each vertex against
            # the inclined footbed before computing either band percentile.
            dz = local[mask, 2] - low[mask]
            rear_gap = np.percentile(dz[plantar[:, 0] < lo + .33 * (hi - lo)], 1.)
            front_gap = np.percentile(dz[plantar[:, 0] > lo + .58 * (hi - lo)], 1.)
            local[:, 2] += .0015 - ((1. - u) * rear_gap + u * front_gap)
        else:
            local[:, 2] += low + 0.0015 - (sole[0] + u * (sole[1] - sole[0]))
        local[:, 2] = np.clip(local[:, 2], low + 0.001, high - 0.001)
        z = local[:, 2]
        w = np.where(
            z < middle,
            width(1) + (width(2) - width(1)) * (z - low) / (middle - low),
            width(2) + (width(3) - width(2)) * (z - middle) / (high - middle),
        )
        local[:, 1] = np.clip(local[:, 1], -w + 0.001, w - 0.001)
        weight = np.clip((rings[:, 3, 2].max() + 0.034 - bare[:, 2]) / 0.112, 0, 1)
        weight = weight**2 * (3.0 - 2.0 * weight)
        ids.extend(np.flatnonzero(use))
        corrected.extend((local - anchor) @ basis.T)
        mix.extend(weight)
        side.extend(np.full(len(weight), f))
        metrics.append(
            [xshift, *lateral, *np.percentile(np.linalg.norm(local - bare, axis=1) * weight, [50, 95, 100])]
        )
    return dict(
        packet,
        lining_vertex=np.asarray(ids),
        lining_local_m=np.asarray(corrected),
        lining_side=np.asarray(side, dtype=np.asarray(packet["lining_side"]).dtype
                               if profile_sole and "lining_side" in packet else None),
        lining_mix=np.asarray(mix),
        lining_fit_m=np.array(metrics),
    )


def floor_adjustment(track, packet, *, threshold=0.00075, radius_s=0.102, sub=8):
    """Smooth lower-bound correction from both full shoe solids, in SI time.

    A nonnegative envelope on neighbouring knots avoids a root impulse at
    an isolated extremum. Recompute the independent dense audit afterwards.
    """
    if "stance_ik_curve_ns" in packet or "pelvis_velocity_offset_m_s" in packet:
        raise ValueError("Seat the root before solving for between-frame contacts")
    motion = ProgrammeMotion.from_exposures(track, packet)
    t = motion.times
    sample = (t[:-1, None] + np.diff(t)[:, None] * (np.arange(sub) / sub)).ravel()
    sample = np.r_[sample, t[-1]]
    z = []
    for start in range(0, len(sample), 640):
        state = motion(sample[start : start + 640])
        ix = (start+np.arange(len(state['joints'])))/sub
        z.append(minima(packet, state, sample_index=ix)[0][:, :, 2].min(1))
    excess = -np.concatenate(z) - threshold
    offset = np.zeros_like(t)
    for j in np.flatnonzero(excess > 0):
        dist = (t - sample[j]) / radius_s
        bump = np.maximum(1.0 - dist**2, 0.0) ** 2
        offset = np.maximum(offset, excess[j] * bump / max(0.5, np.max(bump)))
    # Do not introduce a sharp corner where neighbouring supports overlap.
    from scipy.ndimage import gaussian_filter1d

    offset = np.maximum(offset, gaussian_filter1d(offset, 0.82))
    root = packet["pelvis_world_m"].copy()
    root[:, 2] += offset
    return dict(packet, pelvis_world_m=root, clearance_shift_m=offset)


def between_exposure_clearance(track, packet, *, sub=12, margin_m=.00012, intervals=None):
    """Lift a dipping skate by two-link IK without translating the skater.

    Keep all measured poses, both blade attitudes and the pelvis unchanged.
    Apply only after seating the exposure knots. The caller must independently
    recheck collisions and minimum height (reach can be limited).
    """
    from .continuous_skate_mount import move_ankle_endpoints
    from .programme_world_motion import quat_matrices
    from scipy.interpolate import PchipInterpolator

    if sub < 2 or margin_m < 0 or 'stance_ik_curve_ns' in packet:
        raise ValueError("Expected an uncorrected trajectory and subframe samples")
    motion = ProgrammeMotion.from_exposures(track, packet)
    ns = motion.motion_axis.time_ns
    d = np.diff(ns)[:, None] * np.arange(sub) // sub
    if intervals is None:
        clock = np.r_[(ns[:-1, None] + d).ravel(), ns[-1]]
        native = np.arange(0,len(clock),sub)
    else:
        intervals = np.asarray(intervals)
        if intervals.shape != (len(ns)-1,) or intervals.dtype.kind != "b":
            raise ValueError("Expected a selection of native motion intervals")
        clock = np.sort(np.r_[ns,(ns[:-1,None]+d)[intervals,1:].ravel()])
        native = np.searchsorted(clock,ns)
    interior = np.ones(len(clock),bool)
    interior[native] = False
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Subframe spacing below one nanosecond")
    legs = np.array([1, 2, 4, 5, 7, 8])
    bones = (packet['rest'][legs] - packet['rest'][packet['parents'][legs]]).reshape(3, 2, 3)
    delta = np.zeros((len(clock), 6, 4))
    times = clock * 1.e-9
    for start in range(0, len(clock), 720):
        x = times[start:start+720]
        ix = np.interp(x,motion.times,np.arange(len(motion.times)))
        z = minima(packet, motion(x), sample_index=ix)[0][..., 2]
        ids = np.flatnonzero((z.min(1) < -margin_m) & interior[start:start+len(z)])
        if not len(ids):
            continue
        raw = motion.rot(x[ids])
        rot = quat_matrices(raw)
        offset = np.zeros((len(ids), 2, 3))
        offset[..., 2] = np.maximum(0., -z[ids])
        move_ankle_endpoints(rot, legs, np.arange(len(ids)), offset, bones)
        original = raw[:, legs]
        target = make_quat(rot[:, legs])
        scale = np.linalg.norm(original, axis=-1, keepdims=True)
        target *= np.where((target*original).sum(-1, keepdims=True) < 0., -scale, scale)
        delta[start+ids] = target-original
    change = np.flatnonzero(np.any(delta, axis=(1, 2)))
    if not len(change):
        return packet
    keep = np.unique(np.r_[native,
                           np.clip(change[:, None] + np.arange(-2, 3), 0, len(clock)-1).ravel()])
    delta = delta[keep]
    rate = PchipInterpolator(times[keep], delta)(times[keep], 1)
    rate[[0, -1]] = 0.
    return dict(packet, stance_ik_curve_ns=clock[keep], stance_ik_curve_delta=delta,
                stance_ik_curve_rate=rate)


def lift_blended_boot(reference, q, blended):
    """Enforce ice clearance after local rotation blending, without lifting the torso."""
    legs = [1, 2, 4, 5, 7, 8]
    # Interpolation of two clear rotations can put a toe through the
    # ice. Transport the knee plane to lift only this boot, not the root.
    if len(blended):
        from .continuous_skate_mount import move_ankle_endpoints
        from .programme_world_motion import quat_matrices
        u = quat_matrices(q[blended])
        j, r, _, _ = evaluate_fk(reference["pelvis_world_m"][blended], u,
                                  reference, reference["mount_local_m"])
        low = minima(reference, {"rotations": r, "joints": j})[0][:, :, 2]
        shift = np.zeros((len(j), 2, 3))
        shift[..., 2] = np.maximum(0., -.00025 - low)
        bones = (reference["rest"][legs] -
                 reference["rest"][reference["parents"][legs]]).reshape(3, 2, 3)
        move_ankle_endpoints(u, np.asarray(legs), np.arange(len(j)), shift, bones)
        q[blended[:, None], legs] = make_quat(u[:, legs])


def feasible_lower_body(track, reference, proposed, *, sub=8, passes=6, radius_s=.12, strict=None):
    """Line search the measured leg update inside the original collision-free take.

    Report the accepted fraction on both sides of every contact interval. Use
    the same continuous pose and solid-mesh queries as the independent replay.
    An optional stricter review can supply additional offending interval IDs.
    """
    from . import programme_clearance as clearance
    from .programme_world_motion import align_quaternion_signs

    axis = track.motion_axis()
    for z in (reference, proposed):
        np.testing.assert_array_equal(z["motion_state_ns"], axis.time_ns)
    for key in ("rest", "skate_mesh_local_m", "skate_mesh_faces", "pelvis_world_m"):
        np.testing.assert_array_equal(reference[key], proposed[key])
    if "skate_upper_coefficients" in proposed:
        raise ValueError("This line search expects rigid footwear")
    if sub < 1 or passes < 1 or radius_s <= 0:
        raise ValueError("Invalid clearance sampling")
    t = axis.seconds
    times = np.r_[(t[:-1, None] + np.diff(t)[:, None] * np.arange(sub)/sub).ravel(), t[-1]]
    mesh = clearance.mesh_samples(reference, [0])
    a, b = (z["local_quaternion"] for z in (reference, proposed))
    legs = [1, 2, 4, 5, 7, 8]
    source = a[:, legs]
    target = b[:, legs] * np.where((source * b[:, legs]).sum(-1, keepdims=True) < 0, -1., 1.)
    factor = np.ones(len(t))

    def limit(ids, step):
        for i in np.unique(ids):
            lo, hi = t[max(0, i-2)], t[min(len(t)-1, i+3)]
            s = np.maximum(np.maximum(lo-t, t-hi), 0.) / radius_s
            rise = np.minimum(s, 1.)**2 * (3. - 2. * np.minimum(s, 1.))
            np.minimum(factor, step + (1.-step)*rise, out=factor)

    if strict is not None:
        limit(np.asarray(strict, int), 0.)
    for k in range(passes + 1):
        q = b.copy()
        y = source + (target-source)*factor[:, None, None]
        q[:, legs] = y / np.linalg.norm(y, axis=-1, keepdims=True)
        lift_blended_boot(reference, q, np.flatnonzero((factor > 0) & (factor < 1)))
        packet = dict(proposed, local_quaternion=align_quaternion_signs(q))
        motion = ProgrammeMotion.from_exposures(track, packet)
        bad = []
        for start in range(0, len(times), 800):
            first = max(0, start-1)
            s = motion(times[first:start+800])
            j = s["joints"]
            p, r = j[:, 7:9], s["rotations"][:, 7:9]
            hits = list(clearance.hardware_hits(j, p, r, mesh).values())
            hits.extend(clearance.crossing_intervals(j[:, :22], 1, .00015).values())
            hits.append(clearance.footwear_hits(p, r, mesh))
            # Large interpolated ice penetrations indicate an implausible swing.
            low = minima(reference, s)[0][:, :, 2].min(1)
            hits.append(np.flatnonzero(low < -.003))
            for found in hits:
                if len(found):
                    bad.extend((first + np.asarray(found, dtype=int)) // sub)
        if not bad or k == passes:
            packet["leg_update_fraction"] = factor
            packet["clearance_pending_states"] = np.unique(np.asarray(bad, dtype=int))
            return packet
        limit(bad, 0. if k == passes-1 else .5**(k+1))



def seat_support(track, packet, reference, *, eligible, sub=16):
    """Recover the previous support clearance if a straight leg hits its reach.

    At a fully extended knee IK clamps the requested endpoint. Recover only
    excess height by translating the entire chain, without stretching the leg
    or changing the component transform of the boot. Preserve flight times and
    run the continuous floor check again on the retimed motion.
    """
    for z in (packet, reference):
        np.testing.assert_array_equal(track.motion_axis().time_ns, z["motion_state_ns"])
    def lowest(z):
        pose = ProgrammeMotion.from_exposures(track, z)
        return minima(z, pose(pose.times))[0][..., 2].min(1)

    root = packet["pelvis_world_m"].copy()
    root[:, 2] -= packet["clearance_shift_m"]
    raw = dict(packet, pelvis_world_m=root)
    baseline = lowest(reference)
    target = np.maximum(baseline, 0.)
    excess = np.clip(lowest(raw) - target, 0., .014)
    active = eligible & (baseline < .012)
    # Stay on the high side of the low-pass correction locally to avoid
    # injecting a penetration or moving an already seated support point.
    lift = np.where(active, excess, 0.)
    root[:, 2] -= np.minimum(lift, gaussian_filter1d(lift, .45))
    seated = floor_adjustment(track, raw, threshold=.00048, sub=sub)
    seated["support_reach_shift_m"] = root[:, 2] - reference["pelvis_world_m"][:, 2]
    return seated



def constrain_leg_changes(track, reference, proposed, *, grasp, radius_s=.14):
    """Trust region around an existing continuous take for a material-only pass.

    A grasp couples hand and skate. With the hands fixed, preserve that chain
    exactly. Elsewhere limit large depth changes and isolated switches between
    legs. Weight both sides of a short-lived change on the physical clock.
    """
    from .programme_world_motion import align_quaternion_signs

    times = track.motion_axis().seconds
    def joints(packet):
        model = ProgrammeMotion.from_exposures(track, packet)
        state = model(times)
        return state["joints"][:, 7:9], state["skates"]
    a, gear_a = joints(reference)
    b, gear_b = joints(proposed)
    delta = b-a
    size = np.linalg.norm(delta, axis=-1)
    movement = np.linalg.norm(gear_b-gear_a, axis=-1).max(2)
    speed = np.linalg.norm(np.diff(delta, axis=0), axis=-1)/np.diff(times)[:, None]
    jerk = np.maximum(np.pad(speed, ((1, 0), (0, 0))), np.pad(speed, ((0, 1), (0, 0))))
    ratio = np.maximum.reduce((size/.11, movement/.15, jerk/2.6))
    weight = np.minimum(1., 1./np.maximum(1., ratio)**2)
    weight[np.asarray(grasp, bool)] = 0.
    for i, side in zip(*np.where(weight < 1.)):
        w = np.clip(1.-np.abs(times-times[i])/radius_s, 0., 1.)
        weight[:, side] = np.minimum(weight[:, side], 1.-(1.-weight[i, side])*w*w*(3-2*w))
    q = proposed["local_quaternion"].copy()
    for foot in range(2):
        ids = np.array([1, 4, 7]) + foot
        left = reference["local_quaternion"][:, ids]
        right = q[:, ids]
        sign = np.where((left*right).sum(-1, keepdims=True)<0., -1., 1.)
        blend = left + (right*sign-left)*weight[:, foot, None, None]
        q[:, ids] = blend / np.linalg.norm(blend, axis=-1, keepdims=True)
    lift_blended_boot(reference, q, np.flatnonzero(((weight>0) & (weight<1)).any(1)))
    return dict(proposed, local_quaternion=align_quaternion_signs(q), material_trust=weight)


def attach_skate_mass(packet, relative_mass=0.02):
    """Bind the programme's rigid hulls in the native ankle frames, once."""
    from .segment_mass_proxy import tetraVolumeProperties

    ids = np.asarray(packet["mass_ids"])
    frac = np.asarray(packet["mass_fraction"])[:22].copy()
    if len(ids) not in (22, 24) or not np.array_equal(ids[:22], np.arange(22)):
        raise ValueError("Expected native anatomical mass order")
    if len(ids) == 24 and not np.array_equal(ids[22:], [7, 8]):
        raise ValueError("Unknown equipment mass binding")
    if not np.isfinite(relative_mass) or relative_mass <= 0:
        raise ValueError("Need an assumed mass fraction per skate relative to the body")
    parts = [tetraVolumeProperties(x) for x in packet["skate_mesh_local_m"]]
    mass = np.r_[frac / frac.sum(), relative_mass, relative_mass]
    return dict(packet, mass_ids=np.r_[ids[:22], 7, 8], mass_fraction=mass/mass.sum(),
                mass_offsets=np.concatenate([packet["mass_offsets"][:22], [x[1] for x in parts]]),
                mass_inertia=np.concatenate([packet["mass_inertia"][:22], [x[2] for x in parts]]),
                relative_mass_per_skate=np.asarray(relative_mass),
                skate_relative_mass_assumed=np.asarray(relative_mass))


def exposure_report(track, packet, events, rink, parameter_sha256, *, inferred=None, suspect=None,
                    trajectory_out=None):
    """Run the same programme analytics with motion derivatives and source-time lookups."""
    from rinkspace.programme_analytics import build_programme_report

    motion = ProgrammeMotion.from_exposures(track, packet)
    state = motion(motion.times)
    origin = state["joints"][:, 7:9]
    basis = state["rotations"][:, 7:9]
    bundle = dict(packet, skate_world_origin_m=origin, skate_world_rotation=basis,
                  blade_endpoints_world_m=origin[:, :, None] + packet["blade_pts_local_m"] @ basis.swapaxes(-1, -2),
                  stature_barefoot_m=packet["stature_m"])
    if "shoe_mount_basis" in packet:
        bundle['mounted_blade_world_basis'] = basis @ packet['shoe_mount_basis']
    if inferred is not None:
        bundle["source_lower_body_inferred"] = inferred
    if suspect is not None:
        bundle["source_identity_suspect"] = suspect
    report = build_programme_report(bundle, events, parameter_sha256=parameter_sha256,
                                    exposure_camera=track, rink_geometry_m=rink, trajectory_out=trajectory_out)
    report["provenance"]["relative_skate_mass_per_foot"] = float(packet.get("skate_relative_mass_assumed", 0.))
    return report


def source_associations(track, cfg, layered):
    """Apply source-reviewed leg labels without deleting a sensor response.

    An observation in one anatomical slot can be another observation of
    the support leg, especially for a vertical split. The tests below
    depend only on the image, known action and native PTS, not the fitted
    body. Return both the COCO/foot lookup and the independent mask swap.
    """
    for key in ('frame', 'pts', 'shot'):
        np.testing.assert_array_equal(layered[key],getattr(track,key))
    points = layered['whole'][:, :23]
    box = layered['boxes']
    h = np.maximum(1.,box[:,3]-box[:,1])
    mapping = np.tile(np.arange(23,dtype=np.int16),(len(points),1))
    masks = np.zeros(len(points),dtype=bool)
    for entry in cfg.get('source_identities',[]):
        a,b = entry['pts_range']
        if not isinstance(a, int) or not isinstance(b, int):
            raise ValueError('Use integer PTS for leg identity review')
        within = (track.pts>=a)&(track.pts<=b)
        if not np.array_equal(np.unique(track.frame[within])[[0,-1]],entry['frame_range']):
            raise ValueError('Foot observation from a different take')
        if entry['operation']=='swap':
            if entry.get('mask'):
                masks[within] = True
            for l,r in entry['pairs']:
                mapping[within,l],mapping[within,r] = r,l
        elif entry['operation']=='duplicate_stance':
            stance = 'LR'.index(entry['support'])
            for start,n in ((13,1),(15,1),(17,3)):
                if start==13 and 'knee_min_fraction' not in entry:
                    continue
                level = entry['knee_min_fraction'] if start==13 else entry['foot_min_fraction']
                for offset in range(n):
                    other = start+n*(1-stance)+offset
                    side = start+n*stance+offset
                    free,ground = points[:,other],points[:,side]
                    y = (free[:,1]-box[:,1])/h
                    distance = np.linalg.norm(free[:,:2]-ground[:,:2],axis=1)/h
                    same = (y>=level)&((distance<=entry['neighbour_fraction'])|
                                         ((ground[:,2]<.15)&(y>=level+.08)))
                    mapping[within&same,other] = side
        else:
            raise ValueError(entry['operation'])
    return mapping,masks



def extension_shape(base, reach_m, stature_m, stature_sigma_m=.022, *, rims=None, strength=0.):
    """Profile a single shaped subject against a photographed ankle span.

    The ankle-to-ankle chain length is a bound, not the stature. Changing
    leg/torso proportions can reconcile a held split with the same height.
    Retain the gross foot envelope, since the filmed hardware is fixed.
    """
    from scipy.optimize import least_squares
    from .body_prior import SMPLX_MODEL

    with np.load(SMPLX_MODEL) as src:
        B = src['v_template']
        D = src['shapedirs'][:, :, :10]
        A = src['J_regressor']
        owner = src['weights'].argmax(1)
    j0 = A@B
    jd = (A@D.reshape(len(B),-1)).reshape(-1,3,10)
    def measure(beta):
        v = B+D@beta
        j = j0+jd@beta
        def chain(ids):
            return np.linalg.norm(np.diff(j[ids],axis=0),axis=1).sum()
        shoe = [np.ptp(v[np.isin(owner,[7+i,10+i])], axis=0) for i in range(2)]
        return np.array([np.ptp(v[:,1]),chain([7,4,1,2,5,8]),chain([7,4,1]),
                         chain([7,4]),chain([16,18,20]),chain([0,3,6,9,12,15]),
                         chain([16,17]),chain([1,2]),*np.mean(shoe,axis=0)[[2,0]]])
    metrics = measure(base)
    ref = np.r_[stature_m,reach_m,metrics[2:]]
    sigma = np.array([stature_sigma_m,.005,1.,1.,.024,.020,.010,.007,.0027,.004])
    if not np.isfinite(ref).all() or not np.all(sigma>0):
        raise ValueError('Invalid body prior')
    if rims is not None:
        profile = np.linalg.cholesky(rims['H']*strength).T
    def residual(beta):
        r = np.r_[(measure(beta)-ref)/sigma, (beta-base)/1.08]
        return np.r_[r,profile@(beta-rims['beta'])] if rims is not None else r
    optimum = least_squares(residual,np.array(base,float),ftol=1.e-9)
    return optimum.x,measure(optimum.x),metrics


def rebind_shape(track, base, beta, stature, *, upper=None, assembly_file=None,
                 assembly_sha256=None):
    """Rebuild all shape-dependent components and reseed using solid contact.

    The hardware remains physically unchanged. The ankle, cavity and fitted
    skin can change. Cache keys must distinguish the anatomical binding.
    """
    from hashlib import sha256
    from .programme_filmed_boot_fit import register_anatomical_mount
    from .programme_world_motion import evaluate_fk, quat_matrices, make_quat
    old = ProgrammeMotion.from_exposures(track,base)
    data = subject_rig(beta,float(stature),float(base['skate_dimensions_m'][0]),
                       base['shoe_anchor_local_m'][0])
    geometry = json.loads(str(base['assembly_registration_json']))
    if upper is not None:
        if set(upper)-{'upper_rise_mm','cuff_rear_mm','cuff_front_mm','cuff_width_mm'}:
            raise ValueError('Re-profiling the cuff must leave the platform and blade fixed')
        if not assembly_file or not assembly_sha256:
            raise ValueError('Missing updated hardware registration')
        geometry.update(upper)
    new = register_anatomical_mount(dict(base,**data),geometry)
    if upper is not None:
        new['assembly_sha256'] = np.asarray(assembly_sha256)
        new['assembly_file'] = np.asarray(assembly_file)
        new['parent_assembly_sha256'] = base['assembly_sha256']
    unbind = lambda q: (q['skate_mesh_local_m']@q['shoe_mount_basis'] + q['shoe_anchor_local_m'][:,None])
    fixed = np.unique(base['skate_mesh_faces'][base['skate_mesh_parts']!='upper']) if upper else slice(None)
    np.testing.assert_allclose(unbind(new)[:,fixed],unbind(base)[:,fixed],rtol=0.,atol=1.e-6)
    np.testing.assert_array_equal(new['skate_mesh_faces'],base['skate_mesh_faces'])
    if any(k.startswith(('contact_curve_','stance_ik_curve_')) for k in new):
        raise ValueError('Rebind before sub-exposure interpolation corrections')
    state = old(old.times)
    J0,R0 = state['joints'],state['rotations']
    local = quat_matrices(base['local_quaternion'])
    P0 = base['pelvis_world_m']
    world = R0[:,7:9] @ base['shoe_mount_basis']
    local[:,7:9] = R0[:,4:6].transpose(0,1,3,2) @ world @ new['shoe_mount_basis'].transpose(0,2,1)
    J,_,_,_ = evaluate_fk(P0,local,new,new['mount_local_m'])
    old_h = minima(base,state)[0][:,:,2]
    weight = np.exp(-(old_h-old_h.min(1,keepdims=True))/.025)
    weight /= weight.sum(1,keepdims=True)
    ankle = J0[:,7:9]+(world@(new['shoe_anchor_local_m']-base['shoe_anchor_local_m'])[...,None])[...,0]
    shift = ((ankle-J[:,7:9])*weight[...,None]).sum(1)
    shift[:,:2] *= np.exp(-np.maximum(old_h.min(1,keepdims=True),0)/.055)
    shift[:,2] = old_h.min(1)-(old_h+J[:,7:9,2]-ankle[...,2]).min(1)
    shift[:,2] *= np.exp(-np.maximum(old_h.min(1),0)/.070)
    bind = sha256(str(new['assembly_sha256']).encode('ascii')+
                  b''.join(new[k].tobytes() for k in ('rest','shoe_mount_basis','shoe_anchor_local_m')))
    new.update(local_quaternion=make_quat(local), pelvis_world_m=P0+shift,
               binding_sha256=np.asarray(bind.hexdigest()), prior_betas=base['betas'],
               stature_prior_m=base.get('stature_prior_m',base['stature_m']))
    return new


def shape_rim_equations(track,packet,data,*,pose_scale=1.,max_per_sector=2):
    """Profile shape from visible silhouettes while allowing camera-relative poses.

    Linearise exact rest-joint, bone-length and LBS shape changes. The
    nuisance pose derivatives use the dominant segment for each short edge.
    They serve only to marginalise pose errors in a single update. The
    resulting candidates must be registered and refitted on the full movie.
    """
    from .programme_filmed_boot_fit import projection_normal_jacobian, rim_schur
    from .body_prior import SMPLX_MODEL
    mo = ProgrammeMotion.from_exposures(track,packet)
    for name in ('camera_sha256','source_sha256','assembly_sha256'):
        if str(packet[name])!=str(data[name]):
            raise ValueError('Incompatible rim and subject source')
    state = mo(mo.times)
    J,R = state['joints'],state['rotations']
    n = data['normal']
    area = np.floor(np.arctan2(n[:,1],n[:,0])*2.54).astype(int)+8
    region = np.where(data['group']<6,data['group'],10+data['joint'])
    key = (data['row']*50+region)*17+area
    q = data['quality']*np.sqrt(np.minimum(data['length_px']/2.,1.))
    chosen = np.flatnonzero(q>.23)
    order = chosen[np.lexsort((-q[chosen],key[chosen]))]
    x = np.arange(len(order))
    rank = x-np.maximum.accumulate(x*np.r_[True,np.diff(key[order])!=0])
    a = np.sort(order[rank<max_per_sector])
    row = data['row'][a]
    st = mo.motion_axis.row_to_state[row]
    for name in ('frame','pts','shot'):
        np.testing.assert_array_equal(getattr(track,name)[row],data[name][a])
    np.testing.assert_array_equal(mo.motion_axis.time_ns[st],data['motion_ns'][a])
    j = data['joint'][a]
    local = data['local_m'][a]
    xyz = J[st,j]+(R[st,j] @ local[:,:,None])[:,:,0]
    normal = n[a]
    deriv = projection_normal_jacobian(track.c[row],xyz,normal)
    with np.load(SMPLX_MODEL) as model:
        D = model['shapedirs'][:,:,:10].astype(float)
        reg = model['J_regressor']
        skin = model['weights'].astype(float)
    dj = (reg @ D.reshape(len(D),-1)).reshape(-1,3,10)
    dJ = np.zeros((*J.shape,10))
    ancestry = np.eye(len(dj))
    for i in range(1,len(dj)):
        parent = packet['parents'][i]
        ancestry[i] += ancestry[parent]
        dJ[:,i] = dJ[:,parent]+R[:,parent]@(dj[i]-dj[parent])
    # Offset for each rigidly attached vertex in the material frame, plus
    # exact LBS derivative of every visible skin contribution at fixed pose.
    A = np.einsum('nj,njk->nk',deriv,dJ[st,j])
    nbody = len(D)
    v0,v1 = data['v0'][a],data['v1'][a]
    frac = data['fraction'][a]
    k = np.flatnonzero((v0<nbody)&(v1<nbody))
    A[k] = 0.
    for vid,w in ((v0,1.-frac),(v1,frac)):
        vi,part = np.nonzero(skin[vid[k]]>.0001)
        for l in range(0,len(vi),32768):
            c = slice(l,l+32768)
            r = k[vi[c]]
            bone = part[c]
            f = st[r]
            vx = vid[r]
            step = dJ[f,bone]+R[f,bone]@(D[vx]-dj[bone])
            dot = np.einsum('ni,nij->nj',deriv[r],step)
            np.add.at(A,r,(w[r]*skin[vx,bone])[:,None]*dot)
    # Pose nuisance variables include root translation, rotations at major
    # joints including the left and right ankles.
    joints = np.array([0,1,2,4,5,7,8,9,12,15,16,17,18,19,20,21])
    limits = np.array([.05,.06,.06,.06,.06,.07,.07,.06,.05,.06,
                       .08,.08,.09,.09,.12,.12])
    B = np.zeros((len(a),3+3*len(joints)),np.float32)
    B[:,:3] = deriv*np.array([.058,.058,.020])
    for m,node in enumerate(joints):
        use = np.flatnonzero(ancestry[j,node]>0)
        B[use,3+3*m:6+3*m] = np.cross(xyz[use]-J[st[use],node],deriv[use])*limits[m]
    confidence = q[a]**1.5*track.weight[row]
    # A garment or a tilted head should not determine long-bone proportions.
    importance = np.ones(len(j))
    importance[j<=2] *= .14
    importance[j==15] *= .28
    importance[j>=20] *= .18
    boot = np.isin(j,[7,8])
    importance[boot] *= .65
    w = confidence*importance
    target = data['offset_px'][a]
    sigma = np.where(boot,2.3,3.7)
    change,nuisance,residual,H = rim_schur(A,pose_scale*B,row,target,sigma,w,iters=4)
    return dict(H=H,change=change,beta=packet['betas']+change,
                n=np.asarray(len(a)),rows=np.asarray(len(np.unique(row))),
                data_px=np.percentile(np.abs(target),[50,95]),
                prediction_px=np.percentile(np.abs(target-A@change),[50,95]),
                profiled_px=np.percentile(np.abs(residual),[50,95]),
                pose_scale=np.asarray(pose_scale),parameter_sha256=data['parameter_sha256'])



def same_subject_rig(path):
    """Bind a registered subject's shape, masses and ankle-local hardware only.

    No world state, trajectory, joint rotations, contacts, or event times of the
    reference programme enter a new camera-space reconstruction.
    """
    with np.load(path, allow_pickle=False) as previous:
        height = float(previous['stature_barefoot_m'])
        length = float(previous['skate_dimensions_m'][0])
        rig = subject_rig(previous['betas'], height, length, np.array([.04, 0, .15]))
        np.testing.assert_allclose(rig['rest'], previous['rest'], atol=.0003)
        names = ('betas', 'rest', 'parents', 'mass_ids', 'mass_fraction', 'mass_offsets',
                 'mass_inertia', 'relative_mass_per_skate', 'mount_local_m', 'skate_mesh_local_m',
                 'skate_mesh_faces', 'skate_mesh_parts', 'skate_mesh_regions', 'boot_shell_local_m',
                 'skate_edge_local_m', 'skate_dimensions_m', 'blade_pts_local_m',
                 'skate_cavity_local_m', 'skate_cavity_faces', 'skate_upper_rings')
        rig.update({k: previous[k] for k in names if k in previous})
        if 'shoe_mount_basis' in previous and 'shoe_anchor_local_m' in previous:
            rig['shoe_mount_basis'] = previous['shoe_mount_basis']
            rig['shoe_anchor_local_m'] = previous['shoe_anchor_local_m']
        else:
            # Legacy skates store all vertices directly in ankle coordinates.
            # Recover the reference axes for the glide and detector proxy;
            # keep the steel, mounts and other physical vertices unchanged.
            bases, anchors = [], []
            for edge, shell in zip(rig['skate_edge_local_m'], rig['boot_shell_local_m']):
                lateral = (edge[0]-edge[1]).mean(0)
                lateral /= np.linalg.norm(lateral)
                chord = edge.mean(0)[-1]-edge.mean(0)[0]
                up = np.cross(chord, lateral)
                if up[1] < 0:
                    up, lateral = -up, -lateral
                up /= np.linalg.norm(up)
                forward = np.cross(lateral, up)
                basis = np.stack([forward, lateral, up], axis=1)
                line = edge.reshape(-1, 3) @ basis
                heel = (shell @ basis)[:, 0].min()
                anchors.append([-heel, -line[:, 1].mean(), -line[:, 2].min()])
                bases.append(basis)
            rig['shoe_mount_basis'] = np.array(bases)
            rig['shoe_anchor_local_m'] = np.array(anchors)
        rig['skate_relative_mass_assumed'] = np.mean(rig['relative_mass_per_skate'])
        rig['subject_parameter_sha256'] = np.array(digest(path))
    return rig

