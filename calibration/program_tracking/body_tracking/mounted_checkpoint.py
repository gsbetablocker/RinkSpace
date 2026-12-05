"""A restartable mounted trajectory with exact parent interpolation and additive controls."""

from copy import copy
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

from rinkspace.io import sha256
from .continuous_skate_mount import ContinuousSkateMount
from .mounted_programme_motion import MountedProgrammeMotion
from .programme_world_motion import ProgrammeMotion, local_correction_spline, quat_matrices

SCHEMA = "rinkspace.mounted-programme-checkpoint.v1"
FEET = (1, 2, 4, 5, 7, 8)
CONTROL_FIELDS = ("seconds", "affected", "pole", "sample_times", "origin", "rotation")


def _encoded_metadata(doc):
    return np.array(json.dumps(doc, allow_nan=False, sort_keys=True))


def _identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path)}


def _asset(identity):
    path = Path(identity["path"])
    if sha256(path) != identity["sha256"]:
        raise ValueError(f"Mounted checkpoint dependency changed: {path}")
    return path


def _range(model, clock):
    clock = np.asarray(clock, dtype=float)
    if (clock.ndim != 1 or len(clock) < 3 or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0) or clock[0] < -1.e-9
            or clock[-1] > model.end-model.start+1.e-9):
        raise ValueError("Mounted correction clock is outside the source trajectory")
    return clock


def _copy_with_reference(model):
    composed = copy(model)
    # Native SkateReference forwards missing attributes to its parent. Install
    # the entire instance state before any attribute lookup on its shallow copy.
    composed.ref = object.__new__(type(model.ref))
    composed.ref.__dict__.update(model.ref.__dict__)
    return composed


def add_body_layer(model, seconds, angles, shift_m):
    """Apply local joints and metric root offsets after the base pose and shoe layers."""
    sec = _range(model, seconds)
    angles = np.asarray(angles, dtype=float)
    shift_m = np.asarray(shift_m, dtype=float)
    if (angles.shape != (len(sec),22,3) or shift_m.shape != (len(sec),3)
            or not np.isfinite(angles).all() or not np.isfinite(shift_m).all()):
        raise ValueError("Invalid mounted body correction")
    moving = angles.any(axis=(1,2)) | shift_m.any(axis=1)
    if not moving.any():
        return model
    if moving[0] or moving[-1]:
        raise ValueError("A mounted body correction needs fixed boundary knots")
    angle_curve = local_correction_spline(sec, angles, moving) if angles.any() else None
    shift_curve = (local_correction_spline(sec, shift_m/model.ref.binding.ratio, moving)
                   if shift_m.any() else None)
    parent = model.ref.at

    def at(elapsed):
        t = np.atleast_1d(elapsed)
        state = parent(t)
        use = (t>sec[0]) & (t<sec[-1])
        if use.any():
            if angle_curve is not None:
                rv = angle_curve(t[use])
                q = Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(len(rv),22,3,3)
                state["Q"][use] = state["Q"][use] @ q[:,0]
                state["local_R"][use] = state["local_R"][use] @ q[:,1:]
            if shift_curve is not None:
                state["P"][use] += shift_curve(t[use])
        return state

    composed = _copy_with_reference(model)
    composed.ref.at = at
    return composed


def add_foot_layer(model, controls, *, filmed_boundaries=False):
    """Apply actual world shoe targets by the existing reachable mounted leg solve."""
    sec = _range(model, controls["seconds"])
    affected = np.asarray(controls["affected"], dtype=float)
    if (affected.shape != (len(sec),2) or not np.isfinite(affected).all()
            or ((affected < 0.) | (affected > 1.)).any()):
        raise ValueError("Invalid mounted foot weights")
    if filmed_boundaries:
        np.testing.assert_allclose(sec[[0,-1]], [0., model.end-model.start], rtol=0., atol=1.e-9)
    elif affected[[0,-1]].any():
        raise ValueError("A local foot correction needs fixed boundary knots")
    if not affected.any():
        return model
    parent_mount = model.ref.continuous_skate_mount
    binding = model.ref.binding
    rotation, translation, _ = binding.parameters()
    anchor = -np.einsum("fji,fj->fi", rotation, translation)
    # Targets from the source fitter are solver-unit world coordinates. The
    # IK below works in rink metres. Keep the native relative shoe curve live.
    layer = {f"csk_{name}": np.asarray(controls[name]) for name in CONTROL_FIELDS}
    layer["csk_origin"] = layer["csk_origin"]*binding.ratio
    layer.update(csk_bones=parent_mount.bones, csk_mount=rotation,
                 csk_anchor=anchor*binding.ratio, csk_ratio=binding.ratio)
    mount = ContinuousSkateMount(layer)
    parent = model.ref.at

    def at(elapsed):
        t = np.atleast_1d(elapsed)
        state = parent(t)
        use = np.any(np.stack([np.interp(t, sec, w, left=0., right=0.) for w in affected.T]), axis=0)
        if use.any():
            local = np.concatenate((state["Q"][use,None], state["local_R"][use]), axis=1)
            rel = state.get("skate_relative_R")
            updated = mount.apply(t[use], {"P": state["P"][use], "rotations":local},
                                  FEET, skate_relative_R=None if rel is None else rel[use])
            state["local_R"][use] = updated["local_R"]
        return state

    composed = _copy_with_reference(model)
    composed.ref.at = at
    return composed


def with_filmed_pose(model, seconds, local_q, root_m, *, world_axes=False, root_subframe_shift_m=None):
    """Evaluate a full source-clock body fit with the world rig's mounted ankles and hand pose."""
    from scipy.interpolate import CubicSpline

    sec = _range(model, seconds)
    native = model.pts.astype(float) * model.time_base[0] / model.time_base[1]
    if not hasattr(model.ref, 'seed') or not np.allclose(sec, native-native[0], rtol=0, atol=1e-9):
        raise ValueError('A full filmed pose requires every native exposure of the world rig')
    q, p = np.asarray(local_q), np.asarray(root_m)
    if q.shape != (len(sec),22,4) or p.shape != (len(sec),3) or not np.isfinite(p).all():
        raise ValueError('Invalid full body curve')
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., rtol=0., atol=2e-6)
    if ((q[1:]*q[:-1]).sum(-1)<0).any():
        raise ValueError('Discontinuous quaternion signs in full body curve')
    rot = CubicSpline(sec, q, axis=0)
    xyz = CubicSpline(sec, p/model.ref.binding.ratio, axis=0)
    subframe = None
    if root_subframe_shift_m is not None:
        from .subframe_translation import SubframeTranslation
        subframe=SubframeTranslation(sec,root_subframe_shift_m)
    seed = model.ref.seed
    parents = model.ref.body.parents[1:22]

    def at(elapsed):
        t = np.clip(np.atleast_1d(elapsed), sec[0], sec[-1])
        body = quat_matrices(rot(t))
        if world_axes:
            local = body[:,parents].swapaxes(-1,-2) @ body[:,1:]
        else:
            local = body[:,1:]
        extra = quat_matrices(seed.rot(np.clip(t+native[0], native[0], native[-1]))[:,22:])
        position=xyz(t)
        if subframe is not None:
            position+=subframe(t)/model.ref.binding.ratio
        return dict(P=position, Q=body[:,0], local_R=local, face_local_R=extra[:,:3],
                    hand_local_R=extra[:,3:].reshape(-1,2,15,3,3),
                    skate_relative_R=np.broadcast_to(np.eye(3),(len(t),2,3,3)))

    composed = _copy_with_reference(model)
    composed.ref.at = at
    return composed


def add_mount_layer(model, T_FB_m):
    """Reseat a rigid shoe on its anatomical foot while retaining its filmed world curve."""
    from .continuous_physics import ContinuousMassGeometry
    from .programme_held_pose import place_leg
    from .skate_physics import fk_state

    transforms = np.asarray(T_FB_m, dtype=float)
    if transforms.shape != (2, 4, 4) or not np.isfinite(transforms).all():
        raise ValueError("Expected two finite anatomical shoe transforms")
    rotation = transforms[:, :3, :3]
    np.testing.assert_allclose(transforms[:, 3], [[0, 0, 0, 1]] * 2, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation,
                               np.broadcast_to(np.eye(3), rotation.shape), rtol=0., atol=1.e-8)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., rtol=0., atol=1.e-8)
    if not hasattr(model.ref, "seed") or model.ref.binding.x[:12].any():
        raise ValueError("A mount reseat needs a consolidated world-body mount")
    reference = copy(model.ref)
    binding = copy(reference.binding)
    reference.binding = binding
    binding.reference = reference
    translation = transforms[:, :3, 3] / binding.ratio
    changed = np.flatnonzero((rotation != binding.R0).any(axis=(1, 2)) |
                             (translation != binding.t0).any(axis=1))
    if not len(changed):
        return model
    binding.R0 = rotation.copy()
    binding.t0 = translation.copy()
    body = model.ref.body
    bones = (body.J-body.J[0])*body.scale
    leg_packet = dict(model.ref.seed.packet, rest=bones)

    def at(elapsed):
        state = model.ref.at(elapsed)
        count = len(elapsed)
        fk = fk_state(model.ref, state, np.zeros((count, 69)))
        extra = np.broadcast_to(model.ref.body.default, (count, 33, 3, 3)).copy()
        if "hand_local_R" in state:
            extra[:, 3:] = state["hand_local_R"].reshape(count, 30, 3, 3)
        if "face_local_R" in state:
            extra[:, :3] = state["face_local_R"]
        local = np.concatenate((state["Q"][:, None], state["local_R"], extra), axis=1)
        relative = state.get("skate_relative_R")
        for side in changed:
            shoe = rotation[side] if relative is None else rotation[side] @ relative[:, side]
            ankle = -(shoe.swapaxes(-1, -2) @ translation[side])
            target = fk["O"][:, side] + (fk["R"][:, side] @ ankle[..., None])[..., 0]
            ankle_rotation = fk["R"][:, side] @ shoe.swapaxes(-1, -2)
            place_leg(leg_packet, state["P"], local, int(side), target,
                      ankle_rotation, fk["native_world"][:, side+4])
        state["local_R"] = local[:, 1:22]
        return state

    reference.at = at
    composed = copy(model)
    composed.ref = reference
    composed.mass = ContinuousMassGeometry(reference)
    return composed


def capture_world(model, lens, programme, parent_files):
    """Persist the actual parent world curve and every pre-existing native foot layer."""
    ref = model.ref
    if "at" in vars(ref):
        raise ValueError("Encode additional mounted pose functions as checkpoint layers")
    binding = ref.binding
    transform = np.broadcast_to(np.eye(4), (2,4,4)).copy()
    transform[:,:3,:3] = binding.R0
    transform[:,:3,3] = binding.t0
    axes = (ref.continuous_skate_mount, *ref.foot_refinements)
    meta = dict(schema=SCHEMA, kind="world-mounted", programme=programme, lens=_identity(lens),
                compact=str(ref.compact_root), source_folder=str(model.folder),
                source_sha256=str(ref.p["source_sha256"]),
                camera_sha256=str(ref.p["camera_sha256"]),
                parent_files=[_identity(path) for path in parent_files],
                dimensions=asdict(binding.base_parameters), upper_height_log=binding.fixed_upper_height_log,
                foot_count=len(axes), full_mount_state=True, layers=[])
    packet = {f"seed.{key}": value for key,value in ref.seed.packet.items()}
    packet.update(binding_transform=transform, binding_upper=binding.rigid_upper_shape, binding_x=binding.x,
                  contact=model.contact,
                  jump_contacts=np.asarray(model.jump_contacts,dtype=float).reshape(-1,6),
                  pts=model.pts, time_base=np.asarray(model.time_base))
    for i,mount in enumerate(axes):
        for key,value in mount.controls.items():
            packet[f"foot.{i}.{key[4:]}"] = value
    packet["metadata"] = _encoded_metadata(meta)
    return packet


def capture_native(model, prepared, evidence, parameter, modes, programme):
    """Reference the unchanged native absolute curves and all native rig parameters."""
    meta = dict(schema=SCHEMA, kind="native-mounted", programme=programme, prepared=str(Path(prepared).resolve()),
                evidence=_identity(evidence), parameter=_identity(parameter), modes=_identity(modes),
                source_sha256=model.ref.source_document["source_sha256"],
                camera_sha256=model.camera_info["state_sha256"], layers=[])
    return dict(metadata=_encoded_metadata(meta), pts=model.pts, time_base=np.asarray(model.time_base))


def append(packet, kind, **values):
    meta = json.loads(str(packet["metadata"]))
    i = len(meta["layers"])
    fields = {"body": ("seconds", "angles", "shift_m"), "foot": CONTROL_FIELDS, "filmed_foot": CONTROL_FIELDS,
              "mount": ("T_FB_m",), "filmed_pose": ("seconds", "local_q", "root_m"),
              "filmed_world_pose": ("seconds", "world_q", "root_m")}[kind]
    if kind=="filmed_world_pose" and "root_subframe_shift_m" in values:
        fields=(*fields,"root_subframe_shift_m")
    if set(values) != set(fields):
        raise ValueError(f"Unexpected fields for mounted {kind} controls")
    meta["layers"].append(kind)
    return dict(packet, **{f"layer.{i}.{key}": value for key,value in values.items()},
                metadata=_encoded_metadata(meta))


def open_packet(packet, *, programme=None):
    meta = json.loads(str(packet["metadata"]))
    if meta["schema"] != SCHEMA or (programme is not None and meta["programme"] != programme):
        raise ValueError("Wrong mounted checkpoint schema or programme")
    if meta["kind"] == "native-mounted":
        model = MountedProgrammeMotion(Path(meta["prepared"]), _asset(meta["evidence"]),
                                       _asset(meta["parameter"]), _asset(meta["modes"]))
        source = model.ref.source_document["source_sha256"]
        camera_hash = model.camera_info["state_sha256"]
    elif meta["kind"] == "world-mounted":
        from .programme_world_fit import calibration

        seed = ProgrammeMotion({k[5:]: a for k,a in packet.items() if k.startswith("seed.")})
        record, pts, _, camera = calibration(_asset(meta["lens"]))
        np.testing.assert_array_equal(pts, seed.packet["pts"])
        controls = [{key: packet[f"foot.{i}.{key}"] for key in CONTROL_FIELDS}
                    for i in range(meta["foot_count"])]
        rig = dict(T_FB_m=packet["binding_transform"], dimensions=meta["dimensions"],
                   rigid_upper_shape_m=packet["binding_upper"], upper_height_log=meta["upper_height_log"],
                   foot_targets=controls[0], foot_refinements=tuple(controls[1:]))
        model = MountedProgrammeMotion.from_world_seed(
            seed, compact_root=meta["compact"], camera=camera, contact=packet["contact"],
            source_folder=meta["source_folder"], rig=rig, jump_contacts=packet["jump_contacts"])
        if meta.get("full_mount_state"):
            mounts = []
            for i in range(meta["foot_count"]):
                prefix = f"foot.{i}."
                controls = {f"csk_{key[len(prefix):]}": value for key,value in packet.items()
                            if key.startswith(prefix)}
                mounts.append(ContinuousSkateMount(controls))
            model.ref.continuous_skate_mount, *foot_layers = mounts
            model.ref.foot_refinements = tuple(foot_layers)
            if not np.array_equal(model.ref.binding.x, packet["binding_x"]):
                model.ref.binding.x = packet["binding_x"].copy()
                model._initialize(model.ref, camera, model.camera_info, model.folder,
                                  packet["contact"], packet["jump_contacts"])
        source = record["source"]["sha256"]
        camera_hash = record["camera"]["sha256"]
        if source != str(seed.packet["source_sha256"]) or camera_hash != str(seed.packet["camera_sha256"]):
            raise ValueError("Saved mounted seed refers to a different source recording")
    else:
        raise ValueError("Unsupported mounted parent representation")
    np.testing.assert_array_equal(model.pts, packet["pts"])
    np.testing.assert_array_equal(model.time_base, packet["time_base"])
    if source != meta["source_sha256"] or camera_hash != meta["camera_sha256"]:
        raise ValueError("Mounted checkpoint source or camera changed")
    for i,kind in enumerate(meta["layers"]):
        prefix = f"layer.{i}."
        values = {k[len(prefix):]: v for k,v in packet.items() if k.startswith(prefix)}
        if kind == "body":
            model = add_body_layer(model, **values)
        elif kind in ("foot", "filmed_foot"):
            model = add_foot_layer(model, values, filmed_boundaries=kind=="filmed_foot")
        elif kind == "mount":
            model = add_mount_layer(model, **values)
        elif kind == "filmed_pose":
            model = with_filmed_pose(model, **values)
        elif kind == "filmed_world_pose":
            model = with_filmed_pose(model, values["seconds"], values["world_q"], values["root_m"],
                                     world_axes=True,root_subframe_shift_m=values.get("root_subframe_shift_m"))
        else:
            raise ValueError(f"Unsupported mounted checkpoint layer: {kind}")
    return model


def load_checkpoint(path, *, programme=None):
    with np.load(path, allow_pickle=False) as f:
        packet = dict(f)
    return packet, open_packet(packet, programme=programme)


def save_checkpoint(path, packet):
    """Publish a complete NPZ with one atomic, no-overwrite operation."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:
        pending = Path(f.name)
    try:
        np.savez_compressed(pending, **packet)
        if os.name == "nt":
            pending.rename(path)
        else:
            os.link(pending,path)
    finally:
        pending.unlink(missing_ok=True)
    return path

