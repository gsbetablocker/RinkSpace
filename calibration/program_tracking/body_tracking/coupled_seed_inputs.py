"""Build v4 initial conditions from a programme's own per-shot SMPL-X seed fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, Slerp

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL, _upstream_runtime
from .programme_seed import write_packet
from .programme_seed_fit import native_rotations, refine
from .programme_world_fit import calibration
from .programme_world_motion import evaluate_fk, make_quat, read_events, shaped_body, world_root
from .programme_world_player import equipment
from .programme_world_stability import system_mass


COCO = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
NATIVE = np.array([15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def shape_at_stature(betas, target):
    """Find the smallest change in shared shape coefficients at unit model scale."""
    with np.load(SMPLX_MODEL) as sm:
        y = sm["v_template"][:, 1].astype(float)
        basis = sm["shapedirs"][:, 1, :10].astype(float)
    base = np.asarray(betas, dtype=float)

    def derivative(b):
        vertices = y + basis @ b
        return basis[vertices.argmax()] - basis[vertices.argmin()]

    equality = dict(type="eq", fun=lambda b: np.ptp(y + basis @ b) - target, jac=derivative)
    fit = minimize(lambda b: 0.5 * np.sum((b - base) ** 2), base, jac=lambda b: b - base,
                   constraints=equality, method="SLSQP", options={"ftol": 1.e-11})
    if not fit.success or abs(equality["fun"](fit.x)) > 1.e-6:
        raise ValueError(f"Unable to fit the specified stature: {fit.message}")
    return fit.x.astype(np.float32)


def subject_shape(events_path, stature, initial):
    """Bind a previous shape for the same subject without reading any pose or root history."""
    reference = stature.get("shape_reference")
    if not reference:
        return shape_at_stature(initial, float(stature["metres"]))
    path = (events_path.parent / reference["path"]).resolve()
    if _sha256(path) != reference["sha256"]:
        raise ValueError("Changed subject reference")
    with np.load(path, allow_pickle=False) as z:
        shared = z["betas"].astype(np.float32)
        height = float(z["stature_barefoot_m"])
    if shared.shape != (10,) or not np.all(np.isfinite(shared)) or not np.isclose(
        height, float(stature["metres"]), rtol=0, atol=1.e-5
    ):
        raise ValueError("Invalid subject reference or inconsistent stature")
    return shared


def pack_seed(registration: Path, source: Path, output: Path, events: Path | None = None):
    record, pts, shots, cam = calibration(registration)
    registration_sha = _sha256(registration)
    source_sha = record["source"]["sha256"]
    camera_sha = record["camera"]["sha256"]
    flights = read_events(events, source_sha) if events else []
    stature = json.loads(events.read_bytes()).get("stature_prior") if events else None
    if stature:
        with np.load(source / f"{shots[0]}_smplx_skates.npz") as first:
            if str(first["source_sha256"]) != source_sha or str(first["camera_sha256"]) != camera_sha:
                raise ValueError("Body shape seed belongs to another registration")
            shared = subject_shape(events, stature, first["betas"])
        fitted = output.parent / "stature_seed"
        fitted.mkdir(parents=True, exist_ok=True)
        refine(source, cam, pts, cam.shot_ids, shots, record, [], False, False,
               shared_betas=shared, destination=fitted, log_directory=fitted)
    torch = _upstream_runtime()
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17

    model = SmplxLiteCoco17().cpu().eval()
    n = len(pts)
    pelvis = np.empty((n, 3))
    local = np.empty((n, 55, 3, 3))
    marker_offsets = np.empty((n, len(NATIVE), 3), dtype=np.float32)
    raw = np.empty((n, 17, 3), dtype=np.float32)
    prior_root = np.empty((n, 3, 3))
    prior_body = np.empty((n, 21, 3, 3))
    valid = np.zeros(n, dtype=bool)
    seed_paths, seed_hashes = [], []
    shape = None
    for shot in shots:
        rows = np.flatnonzero(cam.shot_ids == shot)
        clock = pts[rows]
        path = fitted / f"{shot}.npz" if stature else source / f"{shot}_smplx_skates.npz"
        pixels_path = source / f"{shot}_pixels.npz"
        folder = source / shot
        with np.load(path) as seed, np.load(pixels_path) as pixels:
            np.testing.assert_array_equal(seed["pts"], clock)
            np.testing.assert_array_equal(pixels["pts"], clock)
            np.testing.assert_array_equal(seed["time_base"], [1, 12800])
            if (str(seed["source_sha256"]) != source_sha or str(seed["camera_sha256"]) != camera_sha
                    or str(pixels["registration_sha256"]) != registration_sha):
                raise ValueError(f"Source or frozen camera differs in {shot}")
            np.testing.assert_array_equal(seed["raw_coco17"], pixels["raw"])
            if shape is None:
                betas = seed["betas"]
                shape = shaped_body(betas)
                mount = seed["mount_local_m"]
                system_mass(shape, mount)
            np.testing.assert_array_equal(seed["betas"], betas)
            np.testing.assert_array_equal(seed["mount_local_m"], mount)
            raw[rows] = pixels["raw"]
            pose = seed["body_pose"].reshape(-1, 63)
            orient = seed["global_orient_incam"]
            trans = seed["transl_incam"]
            camera_r = cam.midpoint["rotation"][rows]
            np.testing.assert_allclose(seed["camera_rotation"], camera_r, atol=1e-6)
            local[rows, 0] = camera_r.transpose(0, 2, 1) @ Rotation.from_rotvec(orient).as_matrix()
            local[rows, 1:22] = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
            local[rows, 22:] = Rotation.from_rotvec(seed["other_default_pose"].reshape(33, 3)).as_matrix()
            pelvis[rows] = seed["joint55_world_conditional_m"][:, 0]
            joints, global_r, _, _ = evaluate_fk(pelvis[rows], local[rows], shape, mount)
            # Match the actual COCO vertex regressor to each rotating anatomical joint.
            with torch.inference_mode():
                coco_cam = model(*(torch.from_numpy(v).float() for v in (pose, betas, orient, trans))).numpy()
            coco_world = seed["camera_centre_m"][:, None] + np.einsum("nji,nkj->nki", camera_r, coco_cam[:, COCO])
            marker_offsets[rows] = np.einsum("nkji,nkj->nki", global_r[:, NATIVE], coco_world - joints[:, NATIVE])

        with np.load(folder / "camera_prior.npz") as prior, np.load(folder / "gvhmr_input.npz") as prep:
            pp = prior["source_pts"]
            np.testing.assert_array_equal(pp, clock[::2])
            np.testing.assert_array_equal(prep["source_pts"], pp)
            np.testing.assert_allclose(prior["R_w2c"], camera_r[::2], atol=1e-6)
            r = prior["R_w2c"].transpose(0, 2, 1) @ Rotation.from_rotvec(prior["global_orient"]).as_matrix()
            prior_root[rows] = Slerp(pp, Rotation.from_matrix(r))(np.clip(clock, pp[0], pp[-1])).as_matrix()
            body = native_rotations(pp, prior["body_pose"], clock)
            prior_body[rows] = Rotation.from_rotvec(body.reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
            usable = (prep["crop_valid_fraction"] > .5) & ~prep["bbox_inferred"]
            valid[rows] = np.interp(clock, pp, usable.astype(float)) > .5
        seed_paths.append(str(path))
        seed_hashes.append(_sha256(path))

    _, _, gear, com = evaluate_fk(pelvis, local, shape, mount)
    rays = pelvis - cam.midpoint["centre"] * cam.info["metres_per_scene_unit"]
    sigma = 3.2 * np.linalg.norm(rays, axis=1) / cam.midpoint["fx"]
    visible = ((raw[:, 15:17, 2] > .4) & (raw[:, 15:17, 1] < 1077)).any(axis=1)
    pelvis = world_root(pelvis, rays, sigma, gear, com, pts / 12800., flights, visible)
    with np.load(SMPLX_MODEL) as sm:
        skin = sm["v_template"] + sm["shapedirs"][:, :, :10] @ betas
        height = np.ptp(skin[:, 1])
    # Raw missing detections keep their UV and receive zero weight.
    conf = np.where(np.isfinite(raw).all(axis=-1), raw[:, :, 2], 0.)
    if not all(np.isfinite(a).all() for a in (pelvis, local, prior_root, prior_body, marker_offsets)):
        raise ValueError("Nonfinite source-bound seed")
    output.parent.mkdir(parents=True, exist_ok=True)
    from .coupled_bundle_builder import auto_skate_geom_from_smplx, build_whole_skate_from_rig
    auto_geom = auto_skate_geom_from_smplx(betas, shape["rest"])
    skate_full = build_whole_skate_from_rig(betas, shape["rest"], auto_geom)
    use_full_skate = np.allclose(mount, skate_full["mount_local_m"], atol=1e-4)
    skate_extra = (
        {
            k: skate_full[k]
            for k in (
                "boot_shell_local_m", "skate_mesh_local_m", "skate_mesh_faces",
                "skate_mesh_parts", "skate_mesh_regions", "skate_upper_rings",
                "skate_dimensions_m", "skate_cavity_local_m", "skate_cavity_faces",
                "skate_edge_local_m",
            )
        }
        if use_full_skate
        else {"boot_shell_local_m": equipment(mount)[:, :14]}
    )
    write_packet(output, pts=pts, time_base=[1, 12800], source_sha256=source_sha, camera_sha256=camera_sha,
                 registration_sha256=registration_sha, seed_paths=seed_paths, seed_sha256=seed_hashes,
                 betas=betas, **shape, mount_local_m=mount, **skate_extra,
                 stature_barefoot_m=height,
                 stature_method=("same_subject_frozen_smplx_shape" if stature and "shape_reference" in stature
                                 else "shaped_smplx_metric_with_external_working_stature" if stature
                                 else "uncalibrated_programme_GVHMR_median_betas"),
                 stature_parent_sha256=_sha256(events) if stature else seed_hashes[0],
                 pelvis_world_m=pelvis, local_quaternion=make_quat(local),
                 native_joint_ids=NATIVE, body_uv=raw[:, COCO, :2], body_confidence=conf[:, COCO],
                 joint_offsets=marker_offsets, source_face_uv=raw[:, 1:5, :2], source_face_confidence=conf[:, 1:5],
                 crop_valid=valid, prior_root=prior_root, prior=prior_body)
    print(f"Saved {len(pts)} native exposures, {len(shots)} shots, model stature {height:.3f} m: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--events", type=Path)
    args = parser.parse_args()
    pack_seed(args.registration.resolve(), args.source.resolve(), args.output.resolve(),
              args.events.resolve() if args.events else None)
