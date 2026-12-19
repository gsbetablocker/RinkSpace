"""Render native 1080p50 whole-shoe OpenGL reprojection video and export 3D viewer bundle."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[3] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import av
import cv2
import numpy as np

from .action_clip_input import _official_frames, _sha256
from .body_prior import SMPLX_MODEL
from .body_review_overlay import MaterialRaster, draw_native_overlay
from .face_state import player_face_fields
from .programme_motion_overlay import camera_nodes, optical, runner_material
from .programme_seed import write_packet
from .programme_skate_assembly import deform_ankle_local, upper_motion_fields
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices
from .programme_world_player import dump, equipment, programme_name, setup_scene

TB = Fraction(1, 12800)
SOURCE_SIZE = (1920, 1080)


def _local_rotations_from_global(rotations: np.ndarray, parents: np.ndarray) -> np.ndarray:
    local = np.empty_like(rotations)
    local[:, 0] = rotations[:, 0]
    for j in range(1, rotations.shape[1]):
        p = parents[j]
        local[:, j] = rotations[:, p].swapaxes(-1, -2) @ rotations[:, j]
    return local


def ensure_compact_smplx(folder: Path, betas: np.ndarray, rest: np.ndarray):
    """Prepare compact_smplx.npz for viewer3d / mesh skinning without requiring upstream GVHMR venv if cached."""
    target = folder / "compact_smplx.npz"
    if target.is_file():
        return target
    from .pelvis_footwear_geometry import plantar_patch_indices
    with np.load(SMPLX_MODEL, allow_pickle=False) as z:
        v_template = z["v_template"].astype(np.float32)
        shapedirs = z["shapedirs"][:, :, :10].astype(np.float32)
        posedirs = z["posedirs"].astype(np.float32)
        lbs_weights = z["weights"].astype(np.float32)
        parents = z["kintree_table"][0].astype(np.int64)
        j_reg = z["J_regressor"].astype(np.float32)
        vs = v_template + np.einsum("vck,k->vc", shapedirs, betas)
        indices, _ = plantar_patch_indices(vs, rest[:22], lbs_weights)
        centres = np.array([vs[i].mean(0) for i in indices], dtype=np.float32).reshape(2, 2, 3)
        J_template = j_reg @ v_template
        J_shapedirs = np.einsum("jv,vck->jck", j_reg, shapedirs)
        # Standard SMPL-X default finger/face rotvecs (33*3 = 99 zeros in neutral rest)
        other_default_pose = np.zeros(99, dtype=np.float32)
        # Standard COCO17 regressor vertices on SMPL-X (fallback if upstream SmplxLiteCoco17 not in current venv)
        try:
            from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17
            coco = SmplxLiteCoco17().cpu().eval()
            write_packet(
                target,
                rest_patch_centroids=centres,
                rest_patch_height=centres[:, :, 1] - vs[:, 1].min(),
                **{
                    k: getattr(coco, k).detach().cpu().numpy()
                    for k in (
                        "v_template", "shapedirs", "posedirs", "lbs_weights", "parents",
                        "other_default_pose", "J_template", "J_shapedirs", "smplx2coco17_interestd",
                    )
                },
            )
            return target
        except Exception:
            pass
    raise RuntimeError("Run compact_smplx setup once via body_cuda python or copy existing compact_smplx.npz")


class WholeShoeProjector:
    """Row-timed rolling-shutter projector of complete SMPL-X skin + complete whole skates."""

    def __init__(self, motion: ProgrammeMotion, cam, frame_indices: np.ndarray, local_rows: np.ndarray | None = None):
        import torch
        self.motion = motion
        self.cam = cam
        self.indices = frame_indices
        self.local_rows = np.arange(len(frame_indices), dtype=np.int64) if local_rows is None else np.asarray(local_rows, dtype=np.int64)
        p = motion.packet
        with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
            self.faces = sm["f"].astype(np.int32)
            shaped = sm["v_template"] + sm["shapedirs"][:, :, :10] @ p["betas"]
            self.shaped = torch.as_tensor(shaped, dtype=torch.float32, device="cuda")
            self.posedirs = torch.as_tensor(sm["posedirs"], dtype=torch.float32, device="cuda").reshape(len(shaped) * 3, -1)
            self.weights = torch.as_tensor(sm["weights"], dtype=torch.float32, device="cuda")
            self.rest_t = torch.as_tensor(p["rest"], dtype=torch.float32, device="cuda")
        self.parents = p["parents"]
        self.mount = p["mount_local_m"]
        self.skate_mesh = p["skate_mesh_local_m"]
        self.skate_faces = p["skate_mesh_faces"]
        self.skate_parts = p["skate_mesh_parts"]
        self.upper_ids = np.unique(self.skate_faces[self.skate_parts == "upper"])
        self.upper_motion = upper_motion_fields(p, len(p["pts"]))
        self.runner = runner_material(self.skate_mesh, self.skate_faces, self.skate_parts)
        self.raster = MaterialRaster(
            self.faces, len(shaped), self.skate_faces, self.skate_parts, self.skate_mesh.shape[1],
            separate_materials=False,
        )
        self.gear_end = 67 + 2 * self.skate_mesh.shape[1]
        self.rail_end = self.gear_end + 2 * self.runner.shape[1]
        self.cam_nodes = camera_nodes(cam)
        self.scale = float(cam.info["metres_per_scene_unit"])

    def _world_points(self, state: dict, t_query: np.ndarray | None = None) -> np.ndarray:
        import torch
        joints, rot = state["joints"], state["rotations"]
        ankle, ankle_r = joints[:, [7, 8]], rot[:, [7, 8]]
        nodes = state["skates"].reshape(len(joints), 12, 3)
        gear_pair = ankle[:, :, None] + np.einsum("nfij,fkj->nfki", ankle_r, self.skate_mesh)
        if self.upper_motion and t_query is not None:
            coeffs_all = self.upper_motion["skate_upper_coefficients"]
            basis_all = self.upper_motion["skate_upper_basis_local_m"]
            t_grid = self.motion.times
            for foot in (0, 1):
                alpha = np.column_stack([
                    np.interp(t_query, t_grid, coeffs_all[:, foot, k])
                    for k in range(coeffs_all.shape[2])
                ])
                up_def = deform_ankle_local(self.skate_mesh[foot, self.upper_ids], basis_all[foot], alpha)
                gear_pair[:, foot, self.upper_ids] = ankle[:, foot, None] + np.einsum("nij,nvj->nvi", ankle_r[:, foot], up_def)
        gear = gear_pair.reshape(len(joints), -1, 3)
        rail = (ankle[:, :, None] + np.einsum("nfij,fkj->nfki", ankle_r, self.runner)).reshape(len(joints), -1, 3)

        local = _local_rotations_from_global(rot, self.parents)
        with torch.no_grad():
            pose_feat = (torch.as_tensor(local[:, 1:], dtype=torch.float32, device="cuda") - torch.eye(3, device="cuda")).reshape(len(joints), -1)
            v = self.shaped[None] + (pose_feat @ self.posedirs.T).view(len(joints), -1, 3)
            r_t = torch.as_tensor(rot, dtype=torch.float32, device="cuda")
            j_t = torch.as_tensor(joints, dtype=torch.float32, device="cuda")
            t_t = j_t - (r_t @ self.rest_t[:, :, None]).squeeze(-1)
            skin_r = torch.einsum("vj,njab->nvab", self.weights, r_t)
            skin_t = torch.einsum("vj,nja->nva", self.weights, t_t)
            skin = ((skin_r @ v[..., None]).squeeze(-1) + skin_t).cpu().numpy()
        return np.concatenate((joints, nodes, gear, rail, skin), axis=1)

    def iter_frames(self, batch_size: int = 32):
        for start in range(0, len(self.local_rows), batch_size):
            stop = min(start + batch_size, len(self.local_rows))
            local_rows = self.local_rows[start:stop]
            cam_rows = self.indices[local_rows]
            t = self.motion.times[local_rows]
            shutter = self.cam.readout_times(cam_rows)
            samples = []
            for offset, pose in zip((-0.5, 0.0, 0.5), self.cam_nodes):
                t_query = np.clip(t + offset * shutter, self.motion.times[0], self.motion.times[-1])
                xyz = self._world_points(self.motion(t_query), t_query=t_query)
                uv = optical(xyz, pose, cam_rows, self.scale)
                depth = np.einsum("nj,nvj->nv", pose["rotation"][cam_rows, 2], xyz - self.scale * pose["centre"][cam_rows, None])
                samples.append(np.dstack((uv, depth)))
            a, m, b = samples
            uvz = m.copy()
            for _ in range(3):
                row = (2.0 * uvz[:, :, 1:2] / 1079.0 - 1.0).clip(-1.0, 1.0)
                uvz = m + 0.5 * row * (b - a) + 0.5 * (row ** 2) * (b + a - 2.0 * m)
            for row in uvz:
                joints_uv = row[:55, :2]
                nodes_uv = row[55:67, :2].reshape(2, 6, 2)
                mesh_uvz = row[67 : self.gear_end].reshape(2, -1, 3)
                rail_uv = row[self.gear_end : self.rail_end, :2].reshape(2, -1, 2)
                skin_uvz = row[self.rail_end :]
                mask = self.raster.render(skin_uvz, mesh_uvz)
                yield joints_uv, nodes_uv, mesh_uvz[:, :, :2], rail_uv, mask


class NativeH264Writer:
    def __init__(self, stack: ExitStack, path: Path, size=SOURCE_SIZE, preserve_pts: bool = True):
        self.preserve_pts = preserve_pts
        opts = {"video_track_timescale": str(TB.denominator)} if preserve_pts else {}
        self.container = stack.enter_context(av.open(str(path), "w", options=opts))
        self.stream = self.container.add_stream("libx264", rate=50)
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = "yuv420p"
        if preserve_pts:
            self.stream.time_base = self.stream.codec_context.time_base = TB
        self.stream.codec_context.thread_count = 6
        self.stream.options = {"crf": "16", "preset": "veryfast", "bf": "0"}
        self.frame_idx = 0

    def add_bgr(self, bgr: np.ndarray, pts: int):
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        if self.preserve_pts:
            frame.time_base = TB
            frame.pts = int(pts)
        else:
            frame.pts = self.frame_idx
        self.frame_idx += 1
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)

    def close(self):
        for pkt in self.stream.encode():
            self.container.mux(pkt)


def _crop_window(img_bgr: np.ndarray, center_xy: np.ndarray, box_w: float, out_wh: tuple[int, int]) -> np.ndarray:
    w_out, h_out = out_wh
    box_h = box_w * (h_out / w_out)
    x0 = center_xy[0] - 0.5 * box_w
    y0 = center_xy[1] - 0.5 * box_h
    scale = w_out / box_w
    m = np.array([[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]], dtype=np.float32)
    return cv2.warpAffine(img_bgr, m, out_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 22, 24))


def render_videos(
    reg_path: Path,
    motion_path: Path,
    out_dir: Path,
    span_label: str,
    include_zoom: bool = True,
    time_range_s: tuple[float, float] | None = None,
) -> dict:
    from .programme_trajectory_impact import require_trial_clearance

    require_trial_clearance(reg_path, motion_path)
    record, all_pts, _, cam = calibration(reg_path)
    motion = ProgrammeMotion(motion_path)
    all_motion_pts = motion.packet["pts"]
    indices = np.searchsorted(all_pts, all_motion_pts)
    np.testing.assert_array_equal(all_pts[indices], all_motion_pts)
    if time_range_s is not None:
        local_rows = np.flatnonzero(
            (motion.times >= float(time_range_s[0]) - 1e-4) & (motion.times <= float(time_range_s[1]) + 1e-4)
        )
    else:
        local_rows = np.arange(len(all_motion_pts), dtype=np.int64)
    pts = all_motion_pts[local_rows]
    shots = cam.shot_ids[indices[local_rows]]

    source_video = Path(record["source"]["path"])
    raw_frames = _official_frames(source_video, pts)
    projector = WholeShoeProjector(motion, cam, indices, local_rows=local_rows)

    native_mp4 = out_dir / f"{span_label}_whole_shoe_1080p50.mp4"
    zoom_mp4 = out_dir / f"{span_label}_foot_body_zoom_50fps.mp4"
    parents = motion.packet["parents"]
    time_base = motion.packet["time_base"]
    cp_all = motion.packet.get("contact_state_probabilities")
    cp = cp_all[local_rows] if cp_all is not None else None
    phase_names = ("AIR", "L_GLIDE", "R_GLIDE", "2_FOOT")

    prev_foot_c = None
    prev_foot_w = None
    prev_body_c = None
    prev_body_w = None

    with ExitStack() as stack:
        w_native = NativeH264Writer(stack, native_mp4, SOURCE_SIZE, preserve_pts=True)
        w_zoom = NativeH264Writer(stack, zoom_mp4, (1920, 720), preserve_pts=False) if include_zoom else None

        for i, ((stamp, raw_bgr), geom) in enumerate(zip(raw_frames, projector.iter_frames(), strict=True)):
            if stamp != pts[i]:
                raise ValueError(f"PTS mismatch: {stamp} vs {pts[i]}")
            joints_uv, nodes_uv, mesh_uv, rail_uv, mask = geom
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            overlay_rgb = draw_native_overlay(raw_rgb, mask, joints_uv, nodes_uv, rail_uv, parents, int(pts[i]), time_base)
            overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
            w_native.add_bgr(overlay_bgr, int(pts[i]))
            if not include_zoom:
                continue

            # Build 3-panel inspection frame (640x720 each): [Raw Foot Zoom | Whole-Shoe 3D Foot Zoom | Full Body 3D]
            foot_pts = np.vstack([mesh_uv.reshape(-1, 2), joints_uv[[7, 8, 4, 5]]])
            lo_f, hi_f = foot_pts.min(axis=0), foot_pts.max(axis=0)
            c_f = 0.5 * (lo_f + hi_f)
            span_f = max(140.0, float(np.max(hi_f - lo_f)) * 1.45)
            if prev_foot_c is not None and shots[i] == shots[i - 1]:
                c_f = 0.60 * prev_foot_c + 0.40 * c_f
                span_f = 0.70 * prev_foot_w + 0.30 * span_f
            prev_foot_c, prev_foot_w = c_f, span_f

            body_pts = np.vstack([joints_uv[:22], mesh_uv.reshape(-1, 2)])
            lo_b, hi_b = body_pts.min(axis=0), body_pts.max(axis=0)
            c_b = 0.5 * (lo_b + hi_b)
            span_b = max(320.0, float(max(hi_b[0] - lo_b[0], (hi_b[1] - lo_b[1]) * (640.0 / 720.0))) * 1.30)
            if prev_body_c is not None and shots[i] == shots[i - 1]:
                c_b = 0.65 * prev_body_c + 0.35 * c_b
                span_b = 0.75 * prev_body_w + 0.25 * span_b
            prev_body_c, prev_body_w = c_b, span_b

            tile_raw = _crop_window(raw_bgr, c_f, span_f, (640, 720))
            tile_fit = _crop_window(overlay_bgr, c_f, span_f, (640, 720))
            tile_body = _crop_window(overlay_bgr, c_b, span_b, (640, 720))
            panel = np.hstack([tile_raw, tile_fit, tile_body])

            sec = float(pts[i]) / 12800.0
            ph_str = ""
            if cp is not None:
                sid = int(cp[i].argmax())
                ph_str = f"  |  {phase_names[sid]} ({cp[i, sid]:.2f})"
            header = f"{shots[i].upper()}  #{i:04d}  PTS {int(pts[i])}  ({sec:06.3f}s){ph_str}"
            cv2.rectangle(panel, (0, 0), (1920, 36), (18, 22, 26), -1)
            cv2.putText(panel, header, (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 245, 250), 2, cv2.LINE_AA)
            cv2.putText(panel, "Raw Foot Crop", (660 - 640, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 220, 225), 1, cv2.LINE_AA)
            cv2.putText(panel, "Whole-Shoe 3D Reprojection", (660, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, "Full Body + Dual Skates", (1300, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 235, 185), 1, cv2.LINE_AA)
            w_zoom.add_bgr(panel, int(pts[i]))

        w_native.close()
        if w_zoom is not None:
            w_zoom.close()

    # Validate native 1080p50 PTS & time_base
    with av.open(str(native_mp4)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == SOURCE_SIZE
        assert stream.time_base == TB
        decoded_pts = [f.pts for f in container.decode(stream)]
    np.testing.assert_array_equal(decoded_pts, pts)
    return dict(
        native_1080p50_mp4=str(native_mp4),
        native_sha256=_sha256(native_mp4),
        zoom_compare_mp4=str(zoom_mp4) if include_zoom else None,
        frames=len(decoded_pts),
    )


def _span_navigation(record, pts, time_base, current_player, event_path=None):
    """Load events from the source programme independently of the shared rink mesh."""
    clock = list(map(int, time_base))
    if event_path is not None:
        data = json.loads(Path(event_path).read_text(encoding="utf-8-sig"))
        if (data.get("programme_id") != record["programme_id"]
                or data.get("source_sha256") != record["source"]["sha256"]
                or data.get("source_time_base") != clock):
            raise ValueError("Navigation programme, source or time base mismatch")
        events = []
        for event in data.get("flights", []):
            events.append(dict(label=event["name"], start_pts=event["takeoff_pts"][0],
                               end_pts=event["landing_pts"][-1]))
        for event in data.get("rotations", []):
            start, end = (Fraction(str(s)) / Fraction(*clock) for s in event["range"])
            if start.denominator != 1 or end.denominator != 1:
                raise ValueError("Rotation times must be exact source ticks")
            events.append(dict(label=event["name"], start_pts=int(start), end_pts=int(end)))
    else:
        # A geometry cache may legitimately be from another athlete. Never
        # borrow their jump list. Only use this programme's verified cache.
        nav = current_player / "navigation.json"
        packet = current_player / "player_motion.npz"
        if not nav.is_file() or not packet.is_file():
            return []
        with np.load(packet, allow_pickle=False) as cached:
            if str(cached.get("source_sha256", "")) != record["source"]["sha256"]:
                return []
        data = json.loads(nav.read_text(encoding="utf-8-sig"))
        if data.get("time_base") != clock:
            return []
        events = data.get("events", [])
    stamps = set(map(int, pts))
    selected = []
    for event in events:
        start, end = event["start_pts"], event["end_pts"]
        if start > end:
            raise ValueError("Invalid event order")
        if pts[0] <= start and end <= pts[-1]:
            if start not in stamps or end not in stamps:
                raise ValueError("Navigation outside native exposures")
            selected.append(event)
    return sorted(selected, key=lambda event: event["start_pts"])


def export_span_player(reg_path: Path, motion_path: Path, out_dir: Path, span_label: str, *, event_path: Path | None = None) -> dict:
    """Export standalone viewer3d bundle + START_<SPAN>_3D.cmd and verify headless playback."""
    from .programme_trajectory_impact import require_trial_clearance

    require_trial_clearance(reg_path, motion_path)
    from rinkspace.viewer3d.data import ResultCatalog, programme_body_presentation
    from .rebuild_body_geometry import CompactBody

    repo = reg_path.resolve().parents[4]
    record, all_pts, _, cam = calibration(reg_path)
    motion = ProgrammeMotion(motion_path)
    packet = motion.packet
    pts = packet["pts"]
    rows = np.searchsorted(all_pts, pts)
    np.testing.assert_array_equal(all_pts[rows], pts)

    folder = out_dir / "player"
    folder.mkdir(parents=True, exist_ok=True)
    from rinkspace.storage import configured_data_root
    prog_root = Path(configured_data_root(repo)) / "events" / record["event_id"] / "programmes"
    cache_cands = [prog_root / record["programme_id"] / "current_body" / "player"] + sorted(prog_root.glob("*/current_body/player"))
    scene_files = ("review_scene.json", "review_scene.npz", "camera_snapshot.npz")
    copied = False
    for cache in cache_cands:
        if all((cache / k).is_file() for k in scene_files):
            baked = json.loads((cache / "review_scene.json").read_text("utf8"))
            if baked.get("geometry_value_sha256") == record["geometry_binding"]["value_sha256"]:
                shutil.copyfile(cache / "review_scene.json", folder / "review_scene.json")
                shutil.copyfile(cache / "review_scene.npz", folder / "review_scene.npz")
                with np.load(cache / "camera_snapshot.npz", allow_pickle=False) as z:
                    write_packet(folder / "camera_snapshot.npz", board=z["board"], camera_sha256=record["camera"]["sha256"])
                copied = True
                break
    if not copied:
        setup_scene(folder, record)
    ensure_compact_smplx(folder, packet["betas"], packet["rest"])

    scale = float(cam.info["metres_per_scene_unit"])
    state = motion(motion.times)
    joints, rotations = state["joints"], state["rotations"]
    local = _local_rotations_from_global(rotations, packet["parents"])
    p, q = joints[:, 0], rotations[:, 0]
    hand = local[:, 25:].reshape(len(p), 2, 15, 3, 3)
    face = player_face_fields(packet, local)

    body = CompactBody(folder / "compact_smplx.npz", packet["betas"], 1.0)
    co, compact_joints = [], []
    for a in range(0, len(pts), 48):
        sl = slice(a, a + 48)
        extra = dict(face_local_R=face["face_local_R_mid"][sl]) if face else {}
        coco, bones, _ = body.forward_rotations(local[sl, 1:22], hand_local_R=hand[sl], **extra)
        projected = p[sl, None] + np.einsum("nij,nkj->nki", q[sl], bones)
        np.testing.assert_allclose(projected, joints[sl, :22], rtol=0, atol=3e-5)
        compact_joints.extend(projected)
        co.extend(p[sl, None] + np.einsum("nij,nkj->nki", q[sl], coco))

    ankle, ankle_r = joints[:, [7, 8]], rotations[:, [7, 8]]
    gear = ankle[:, :, None] + np.einsum("nfij,fkj->nfki", ankle_r, equipment(packet))
    ground = p.copy()
    ground[:, 2] = 0.0

    fit_hash = _sha256(motion_path)
    identity_suspect = np.asarray(packet.get("source_identity_suspect", np.zeros(len(pts))), bool)
    # Absence of visibility evidence is distinct from verified visibility.
    lower_inferred = np.asarray(packet.get("source_lower_body_inferred", np.ones(len(pts))), bool)
    if lower_inferred.shape != pts.shape or identity_suspect.shape != pts.shape:
        raise ValueError("Quality flags must align to source exposures")
    write_packet(
        folder / "input.npz",
        pts=pts,
        time_base=packet["time_base"],
        shared_betas=packet["betas"],
        body_scale=1.0,
        metres_per_scene_unit=scale,
        source_identity_suspect=identity_suspect,
    )

    attached = {
        k: packet[k]
        for k in (
            "skate_mesh_local_m", "skate_mesh_faces", "skate_mesh_parts",
            "skate_mesh_regions", "skate_cavity_local_m", "skate_cavity_faces", "skate_edge_local_m",
        )
        if k in packet
    }
    shape_motion = upper_motion_fields(packet, len(pts))
    attached.update(
        shape_motion,
        skate_upper_binding=packet.get(
            "skate_upper_binding",
            "saved_coefficients" if shape_motion else "rigid_registered_ankle",
        ),
    )
    result = folder / "player_motion.npz"
    write_packet(
        result,
        **attached,
        **face,
        pts=pts,
        P_world_mid=p,
        Q_world_mid=q,
        G_world_mid=ground,
        local_R_mid=local[:, 1:22],
        hand_local_R_mid=hand,
        hand_pose_origin="保留原节目手部姿态",
        native22_world_mid=np.asarray(compact_joints),
        COCO_world_mid=np.asarray(co),
        gear_world_mid=gear,
        boot_world_mid=gear[:, :, :14],
        blade_world_mid=gear[:, :, 14:],
        skate_ankle_rotation=ankle_r.astype(np.float32),
        skate_ankle_origin=ankle.astype(np.float32),
        com_world_mid=state["com"],
        blade_material_world_mid=state["skates"][:, :, 3:],
        source_lower_body_inferred=lower_inferred,
        source_identity_suspect=identity_suspect,
        visibility_metadata_present="source_lower_body_inferred" in packet,
        identity_metadata_present="source_identity_suspect" in packet,
        source_visibility_unknown=packet.get("source_visibility_unknown", np.full(len(pts), "source_lower_body_inferred" not in packet)),
        source_identity_unknown=packet.get("source_identity_unknown", np.full(len(pts), "source_identity_suspect" not in packet)),
        source_geometry_repaired=packet.get("source_geometry_repaired", np.zeros(len(pts), bool)),
        geometry_review_mask=packet.get("geometry_review_mask", np.zeros(len(pts), bool)),
        window_mask=np.ones(len(pts), dtype=bool),
        body_length_ratio=1.0,
        metres_per_scene_unit=scale,
        solver_metres_per_scene_unit=scale,
        parameter_sha256=fit_hash,
        source_sha256=record["source"]["sha256"],
        camera_sha256=record["camera"]["sha256"],
    )

    shots = cam.shot_ids[rows]
    boundaries = np.flatnonzero(shots[1:] != shots[:-1]) + 1
    cuts = [dict(previous_pts=int(pts[i - 1]), pts=int(pts[i]), label=str(shots[i])) for i in boundaries]
    nav_events = _span_navigation(
        record, pts, packet["time_base"],
        prog_root / record["programme_id"] / "current_body" / "player", event_path,
    )
    dump(
        folder / "navigation.json",
        dict(schema="rinkspace.viewer-source-navigation.v1", cuts=cuts, events=nav_events, time_base=list(map(int, packet["time_base"]))),
    )

    athlete = programme_name(reg_path, record)
    key = f"{record['programme_id']}_{span_label}_coupled_whole_skate"
    title = f"{athlete} · {span_label.upper()} 连续人体与整鞋双刀"
    presentation = programme_body_presentation()
    presentation["initial_visible"].update(com=True, trajectory=True)
    presentation["initial_boot_opacity"] = 1.0
    variant = dict(
        id=key, kind="fullbody", label=title, result=str(result), parameter=str(motion_path),
        parameter_sha256=fit_hash, result_sha256=_sha256(result),
        required_saved_diagnostics=["com_world_mid", "blade_material_world_mid"],
    )
    config = folder / "viewer3d.json"
    dump(
        config,
        dict(
            **presentation,
            source_run=str(folder),
            shot=key,
            session_id=key,
            event=record["event_id"],
            programme=record["programme_id"],
            scene_label=record["geometry_binding"]["version_id"],
            body_scope_label=title,
            model_asset=str(SMPLX_MODEL),
            source_identity_field="source_identity_suspect",
            source_video=record["source"]["path"],
            source_navigation=str(folder / "navigation.json"),
            display_metres_per_scene_unit=scale,
            default_variant=key,
            variants=[variant],
            initial_source_pts=int(pts[0]),
        ),
    )

    launcher = repo / "launchers/START_3D_RESULTS.ps1"
    cmd = out_dir / f"START_{span_label.upper()}_3D.cmd"
    lines = [
        "@echo off",
        "setlocal",
        f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{launcher}" -Config "%~dp0player\\viewer3d.json" -Fresh %*',
        "exit /b %errorlevel%",
    ]
    cmd.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf8"))

    catalog = ResultCatalog(repo, config=config)
    np.testing.assert_array_equal(catalog.pts, pts)
    checked = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher), "-Config", str(config), "-Fresh", "-Check"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
    )
    values = [line for line in checked.stdout.splitlines() if line.startswith("{")]
    if checked.returncode or not values:
        raise RuntimeError("Headless 3D playback check failed:\n" + checked.stdout[-2500:])
    replay = json.loads(values[-1])
    return dict(launcher=str(cmd), config=str(config), headless_replay=replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--span-label", type=str, default="s02_s08")
    parser.add_argument("--time-range-s", type=float, nargs=2, default=None, metavar=("T0", "T1"))
    parser.add_argument("--prepare-compact-only", action="store_true")
    parser.add_argument("--events", type=Path, help="Source-bound programme events for 3D navigation")
    parser.add_argument("--player-only", action="store_true")
    parser.add_argument("--native-video-only", action="store_true")
    parser.add_argument("--video-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_range = tuple(args.time_range_s) if args.time_range_s is not None else None
    if args.prepare_compact_only:
        with np.load(args.motion, allow_pickle=False) as z:
            (args.output_dir / "player").mkdir(parents=True, exist_ok=True)
            p = ensure_compact_smplx(args.output_dir / "player", z["betas"], z["rest"])
        print(json.dumps({"compact_smplx": str(p)}, ensure_ascii=False))
        return

    if args.player_only:
        player_info = export_span_player(args.registration, args.motion, args.output_dir, args.span_label, event_path=args.events)
        print(json.dumps(dict(player=player_info), ensure_ascii=False, indent=2), flush=True)
        return

    if args.native_video_only:
        vid_info = render_videos(args.registration, args.motion, args.output_dir, args.span_label, include_zoom=False, time_range_s=t_range)
        print(json.dumps(dict(videos=vid_info), ensure_ascii=False, indent=2), flush=True)
        return

    if args.video_only:
        vid_info = render_videos(args.registration, args.motion, args.output_dir, args.span_label, include_zoom=True, time_range_s=t_range)
        print(json.dumps(dict(videos=vid_info), ensure_ascii=False, indent=2), flush=True)
        return

    vid_info = render_videos(args.registration, args.motion, args.output_dir, args.span_label, time_range_s=t_range)
    player_info = export_span_player(args.registration, args.motion, args.output_dir, args.span_label, event_path=args.events)
    report = dict(videos=vid_info, player=player_info)
    (args.output_dir / "review_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
