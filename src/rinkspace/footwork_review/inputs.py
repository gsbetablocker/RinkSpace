"""Shared read-only loader for a pinned programme and its native clock."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from rinkspace.programme_analytics import _try_load_camera_info
from rinkspace.exposure_camera import ExposureCamera


def read(path):
    return json.loads(Path(path).read_bytes())


def load_motion(case):
    paths = {k: Path(v) for k, v in case["paths"].items()}
    for key, path in paths.items():
        if path.suffix not in {".npz", ".json"} or sha256(path.read_bytes()).hexdigest() != case["sha256"][key]:
            raise ValueError(f"Unexpected input {path}")
    old = read(paths["baseline"])
    p = old["provenance"]
    events = read(paths["annotation"])
    with np.load(paths["motion"], allow_pickle=False) as arrays:
        packet = {k: arrays[k] for k in arrays.files}
    digest = case["sha256"]["motion"]
    if digest != p["parameter_sha256"] or case["sha256"]["camera"] != p["camera_sha256"]:
        raise ValueError("Motion or camera differs from reference")
    if "registration" in paths:
        # The reviewed packet already includes off-screen leg labels. Recover
        # drop flags from the recorded native clock without opening the bundle.
        pts = packet["pts"]
        centres, mult = _try_load_camera_info(paths["registration"], pts)
        if centres is None:
            raise ValueError(f"Missing camera calibration {case['slug']}")
        options = dict(programme_id=p["programme_id"],
            camera_centers_m=centres, stream_drop_mult=mult,
            stream_drop_mask=np.isin(pts, p["suspect_step_end_pts"]),
        )
    else:
        from calibration.program_tracking.body_tracking.exposure_body_fit import ProgrammeMotion, primary

        full = ExposureCamera.load(paths["camera"])
        a, b = p["source_pts_range"]
        keep = (full.pts >= a) & (full.pts <= b)
        track = ExposureCamera(**{k: v if k in ("time_base", "motion_rate") else v[keep]
                                  for k, v in vars(full).items()})
        states = np.isin(full.motion_axis().time_ns, track.motion_axis().time_ns)
        np.testing.assert_array_equal(packet["motion_state_ns"][states], track.motion_axis().time_ns)
        part = {k: v[states] if v.ndim and len(v) == len(states) else
                v[keep] if v.ndim and len(v) == len(keep) else v for k, v in packet.items()}
        inferred = None
        if "inferred_through_frame" in case:
            inferred = track.frame[primary(track)] <= case["inferred_through_frame"]
        # Evaluate before cropping. The tangent constraints and boundary
        # conditions belong to the entire fitted motion.
        motion = ProgrammeMotion.from_exposures(full, packet)
        state = motion(motion.times[states])
        origin = state["joints"][:, 7:9]
        basis = state["rotations"][:, 7:9]
        part.update(skate_world_origin_m=origin, skate_world_rotation=basis,
                    blade_endpoints_world_m=origin[:, :, None] + part["blade_pts_local_m"] @ basis.swapaxes(-1, -2),
                    stature_barefoot_m=part["stature_m"], mounted_blade_world_basis=basis @ part["shoe_mount_basis"])
        if inferred is not None:
            part["source_lower_body_inferred"] = inferred
        packet, options = part, dict(exposure_camera=track)
    return old, packet, events, options
