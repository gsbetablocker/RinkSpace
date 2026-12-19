"""Conditional trajectory sensitivity to source-supported projection discrepancies.

The frozen reconstruction and its complete observation bundle stay unchanged.
A diagnostic re-solve adds a known image-plane term to the forward model and
uses its inverse for the initial rays. Discrepancies on surrounding surfaces
only define test amplitudes. They are not observations of the skater in 3-D.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import maximum_filter1d

from .action_clip_input import _sha256
from .programme_seed import write_packet
from .programme_world_motion import ProgrammeMotion


def read_offsets(path, bundle, record):
    """Refuse to mix measurements, cameras or native exposure clocks."""
    with np.load(path, allow_pickle=False) as a:
        for name in ("camera", "source"):
            key = name + "_sha256"
            if not str(a[key]) == str(bundle[key]) == record[name]["sha256"]:
                raise ValueError(f"Projection test {name} mismatch")
        for key in ("pts", "time_base", "shot_ids"):
            if not np.array_equal(a[key], bundle[key]):
                raise ValueError("Projection test clock or shot mismatch")
        uv = a["offset"].astype(float)
        if uv.shape != (len(bundle["pts"]), 2) or not np.isfinite(uv).all():
            raise ValueError("Invalid projection test offset")
        return uv


def local_displacement(xy, residual, centre):
    """Estimate the coherent part of background motion at the subject's image position.

    Affine coefficients are fitted on the local image plane only. An isolated
    cluster or a bad extrapolation must not be taken as a camera measurement.
    """
    if len(xy) < 12 or not np.isfinite(centre).all():
        return None
    x = np.column_stack(((xy - centre) / 600.0, np.ones(len(xy))))
    if np.linalg.matrix_rank(x) != 3:
        return None
    base = 1.0 / (1.0 + np.sum(x[:, :2] ** 2, axis=1))
    w = base
    for _ in range(5):
        beta = np.linalg.lstsq(x * np.sqrt(w[:, None]), residual * np.sqrt(w[:, None]), rcond=None)[0]
        r = np.linalg.norm(x @ beta - residual, axis=1)
        scale = max(0.45, float(np.median(r)) * 1.7)
        w = base / (1.0 + (r / scale) ** 2)
    leverage = np.linalg.pinv((x.T * w) @ x)[-1, -1]
    if leverage > 0.5:
        return None
    return beta[-1], float(np.median(r)), float(leverage)


def drift(velocity, lag, *, pin_start=True, pin_end=True):
    """Short-time integration regularized toward zero. No integration across cuts or gaps."""
    if not np.isfinite(velocity).all() or not np.isfinite(lag) or lag <= 0:
        raise ValueError("Missing motion or invalid integration scale")
    n = len(velocity) + 1
    if n < 2:
        return np.zeros((n, 2))
    ab = np.zeros((3, n))
    ab[1] = 2 + lag**-2
    ab[1, [0, -1]] -= 1
    ab[0, 1:] = ab[2, :-1] = -1
    rhs = np.zeros((n, 2))
    rhs[:-1] -= velocity
    rhs[1:] += velocity
    if pin_start:
        ab[0, 1] = 0
        rhs[0] = 0
    if pin_end:
        ab[2, -2] = 0
        rhs[-1] = 0
    return solve_banded((1, 1), ab, rhs)


def form_motion(registration, poses, cases, output):
    """Make the two diagnostic fields on the native clock from the saved source tracks."""
    from rinkspace.session import ptz_motion_recovery as recovery
    from rinkspace.review.ptz_comparison import replace_camera
    from rinkspace.review.ptz_inputs import read

    record = read(registration)
    source = Path(record["origin"]["path"])
    root = source.parents[1]
    if (
        _sha256(source) != record["camera"]["sha256"]
        or _sha256(root / "summary.json") != record["origin"]["summary_sha256"]
    ):
        raise ValueError("The frozen PTZ parent differs")
    spec = read(cases)
    if (
        spec["camera_sha256"] != _sha256(Path(record["camera"]["path"]))
        or spec["source_sha256"] != record["source"]["sha256"]
    ):
        raise ValueError("Invalid test inputs")
    scope = read(registration.with_name("rebuild_scope.json"))
    program = recovery.ptz_reconstruct.prepare(
        registration.with_name("ptz_reconstruct.json").resolve(), root.parents[1].name, None
    )
    program.update(source_ice=True, calibrate_head=True, marking_depth_mm=0.0)
    field = recovery.field(program)
    field.core.motion_projection_threads = 1
    if program["field"] != record["geometry_binding"]["value_sha256"]:
        raise ValueError("Unexpected field for diagnostic motion")
    pts, names, logs = [], [], []
    with np.load(source) as z:
        for shot in scope["required_shot_ids"]:
            pts.extend(z[shot + "_pts"])
            names.extend([shot] * len(z[shot + "_pts"]))
    pts, names = np.asarray(pts), np.asarray(names)
    tag = np.full(len(pts), "", dtype="U64")
    test = np.zeros((2, len(pts), 2))
    raw = np.full((len(pts), 2), np.nan)
    spread = np.full(len(pts), np.nan)
    count = np.zeros(len(pts), int)
    output.mkdir(exist_ok=True, parents=True)
    for case in spec["windows"]:
        shot = case["shot"]
        rows = np.flatnonzero(names == shot)
        ix = np.flatnonzero((pts[rows] >= case["start"]) & (pts[rows] <= case["end"]))
        group = rows[ix]
        if (
            not len(ix)
            or np.any(tag[group] != "")
            or pts[group[0]] != case["start"]
            or pts[group[-1]] != case["end"]
        ):
            raise ValueError(f"Invalid or overlapping interval in {shot}")
        tag[group] = case["id"]
        mode = case["type"]
        if mode == "motion":
            src = root / "evidence" / shot
            cam_path = root / "solution" / (shot + ".npz")
            report = read(src / "verified.json")
            if (
                _sha256(cam_path) != report["summary"]["camera"]
                or _sha256(src / "tracks.npz") != report["tracks"]
            ):
                raise ValueError("Unverified source or tracks")
            cam = replace_camera(cam_path)
            np.testing.assert_array_equal(pts[rows], cam.pts)
            with np.load(src / "tracks.npz") as tracks, np.load(poses / (shot + "_pixels.npz")) as px:
                np.testing.assert_array_equal(tracks["pts"], cam.pts)
                np.testing.assert_array_equal(px["pts"], cam.pts)
                if str(px["registration_sha256"]) != _sha256(registration):
                    raise ValueError("Unexpected subject track")
                idx, uv = recovery.consensus(tracks)
                hips = px["raw"][:, 11:13]
                boxes = px["boxes"]
                centre = np.where(
                    (hips[:, :, 2].min(1) > 0.3)[:, None],
                    hips[:, :, :2].mean(1),
                    0.5 * (boxes[:, :2] + boxes[:, 2:4]),
                )
            take = np.isin(idx, ix[:-1])
            idx, uv = idx[take], uv[take]
            error, _, good = recovery.nav.flow_error(field, cam, idx, uv)
            for i in ix[:-1]:
                take = (idx == i) & good
                fit = local_displacement(uv[take, :2], -error[take], centre[i])
                if fit is not None:
                    raw[rows[i]], spread[rows[i]], _ = fit
                    count[rows[i]] = take.sum()
            # A missing correspondence breaks the chain. An end at a real cut remains free.
            ok = np.flatnonzero(count[group[:-1]] >= 12)
            for run in np.split(ok, np.where(np.diff(ok) != 1)[0] + 1):
                if not len(run):
                    continue
                span = group[run[0] : run[-1] + 2]
                for j, lag in enumerate(spec["lag_frames"]):
                    test[j, span] = drift(
                        raw[span[:-1]], lag, pin_start=span[0] != rows[0], pin_end=span[-1] != rows[-1]
                    )
        elif mode == "position":
            with np.load(cases.parent / case["file"]) as z:
                np.testing.assert_array_equal(z["pts"], pts[group])
                if _sha256(cases.parent / case["file"]) != case["sha256"]:
                    raise ValueError("Position evidence changed")
                test[:, group] = z["offset"]
                count[group] = z["support"]
        else:
            raise ValueError("Unknown spatial evidence type")
        logs.append(
            dict(
                case,
                accepted=int(np.sum(count[group] > 0)),
                peak_px=np.linalg.norm(test[:, group], axis=2).max(axis=1).tolist(),
            )
        )
    for j, name in enumerate(("short", "long")):
        write_packet(
            output / (name + ".npz"),
            pts=pts,
            shot_ids=names,
            time_base=[1, 12800],
            tag=tag,
            offset=test[j],
            input_step=raw,
            spread=spread,
            support=count,
            source_sha256=record["source"]["sha256"],
            camera_sha256=record["camera"]["sha256"],
        )
    (output / "cases.json").write_text(json.dumps(logs, indent=2), encoding="utf8")
    print(json.dumps(logs), flush=True)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_packet(path, source, destination):
    """Export ankle-derived playback coordinates and retain the original soft coupling error."""
    from .programme_clearance import recompute_skates

    with np.load(path, allow_pickle=False) as z:
        packet = dict(z)
    if bool(packet.get("diagnostic_only", False)):
        raise ValueError("Cannot publish a projection test")
    for key in ("pts", "time_base", "source_sha256", "camera_sha256"):
        np.testing.assert_array_equal(packet[key], source[key])
    out = recompute_skates(packet)
    gap = np.linalg.norm(out["skate_world_origin_m"] - packet["skate_world_origin_m"], axis=-1)
    out.update(unclosed_ankle_gap_m=gap, source_motion_sha256=_sha256(path))
    write_packet(destination, **out)
    return float(gap.max())


def require_trial_clearance(registration, motion):
    """Guard review export for frozen PTZ trials. Geometry alone cannot establish limb identity."""
    record = json.loads(Path(registration).read_bytes())
    if record.get("schema") != "rinkspace.frozen_ptz_programme.v1":
        return
    motion = Path(motion).resolve()
    report_path = motion.parent / "impact" / "clearance.json"
    if not report_path.is_file():
        raise ValueError("Missing frozen trial clearance report. Run the clearance stage first.")
    report = json.loads(report_path.read_bytes())
    if report.get("parameter_sha256") != _sha256(motion):
        raise ValueError("Clearance report does not match this motion")
    native = report.get("native", {})
    if report.get("passed") is not True or native.get("hits") != {}:
        raise ValueError("Rejected frozen trial: unresolved physical intersections or ice penetration")
    with np.load(motion, allow_pickle=False) as z:
        if bool(z.get("diagnostic_only", False)):
            raise ValueError("Cannot export a diagnostic projection test")
        for field in ("source", "camera"):
            if str(z[field + "_sha256"]) != record[field]["sha256"]:
                raise ValueError("Frozen trial " + field + " mismatch")
        n = len(z["pts"])
    sub = report.get("subdivisions", 0)
    if (
        n < 2
        or not isinstance(sub, int)
        or sub < 4
        or report.get("frames") != n
        or native.get("n") != (n - 1) * sub + 1
    ):
        raise ValueError("Incomplete frozen trial clearance sweep")


def hardware(packet):
    """Material vertices for both blade edges, steel runner and toe pick."""
    faces = packet["skate_mesh_faces"]
    part = packet["skate_mesh_parts"]
    vertices = packet["skate_mesh_local_m"]
    subsets = [np.unique(faces[part == label]) for label in ("steel_runner", "toe_pick_head")]
    if any(len(s) == 0 for s in subsets):
        raise ValueError("Missing steel or toe pick")
    edges = packet["skate_edge_local_m"].reshape(2, -1, 3)
    return np.concatenate([edges, *(vertices[:, s] for s in subsets)], axis=1)


def evaluate(path, bundle, *, expected_probe=None, sub=4):
    """Evaluate the actual playback chain, including native sub-exposures."""
    motion = ProgrammeMotion(path)
    z = motion.packet
    for key in ("pts", "time_base", "camera_sha256", "source_sha256", "rest", "betas"):
        np.testing.assert_array_equal(z[key], bundle[key])
    if (expected_probe is not None) != bool(z.get("diagnostic_only", False)):
        raise ValueError("Wrong replay type")
    if expected_probe is not None:
        np.testing.assert_array_equal(z["projection_test_offset_px"], expected_probe)
    if not np.all(np.diff(motion.times) > 0) or sub < 1:
        raise ValueError("Invalid clock")
    t = motion.times
    times = np.r_[
        t[:-1, None].ravel().repeat(sub) + (np.diff(t)[:, None] * np.arange(sub) / sub).ravel(), t[-1]
    ]
    material = hardware(z)
    reference = z["blade_pts_local_m"][:, 1]
    states = []
    for start in range(0, len(times), 640):
        query = times[start : start + 640]
        state = motion(query)
        pos = state["joints"][:, [7, 8]]
        rot = state["rotations"][:, [7, 8]]
        height = np.einsum("nfi,fvi->nfv", rot[:, :, 2, :], material).min(2) + pos[:, :, 2]
        centre = np.einsum("nfij,fj->nfi", rot, reference) + pos
        states.append((state["joints"][:, 0], state["com"], centre, height, motion.xyz(query, 1)))
    pelvis, com, foot, height, velocity = [np.concatenate(x) for x in zip(*states)]
    cp = z["contact_state_probabilities"]
    if not all(np.isfinite(arr).all() for arr in (pelvis, com, foot, height, velocity, cp)):
        raise ValueError("Nonfinite playback")
    return dict(
        pelvis=pelvis,
        com=com,
        foot=foot,
        height=height,
        velocity=velocity,
        probability=cp,
        times=times,
        sub=sub,
        clock=t,
    )


def quantile(values, q=95):
    x = np.asarray(values)
    x = x[np.isfinite(x)]
    return round(float(np.percentile(x, q)), 5) if len(x) else None


def streak(mask, minimum=3):
    """Number of observations in uninterrupted runs meeting the required length."""
    ix = np.flatnonzero(mask)
    return sum(len(g) for g in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1) if len(g) >= minimum)


def visible_feet(b):
    kp = np.sum(np.asarray(b["foot_kp_conf"]) > 0.30, axis=2) >= 2
    mask = np.asarray(b["mask_valid"], bool)
    return (kp | mask) & ~b["boots_offscreen_mask"][:, None]


def speed_breaks(state):
    """Change of neighbouring native secant velocities in metres per second."""
    t = state["clock"]
    x = state["pelvis"][:: state["sub"]]
    v = np.diff(x, axis=0) / np.diff(t)[:, None]
    return np.r_[np.nan, np.linalg.norm(np.diff(v, axis=0), axis=1), np.nan]


def fixed_height_displacement(cam, points_m, offset):
    """Linearized single-point horizontal motion at constant height, without any pose prior.

    This quantifies ray depth sensitivity in metres. It must not substitute
    for displacement after a full coupled re-fit. The native projector takes
    solver units, whereas the replay is in metric export units.
    """
    rows = np.flatnonzero(np.any(offset != 0, axis=1))
    result = np.zeros((*points_m.shape[:-1], 2), dtype=float)
    if not len(rows):
        return result
    ratio = float(cam.info["length_export_ratio"])
    _, j = cam.with_jacobian(points_m[rows] / ratio, rows)
    horizontal = j[..., :2] / ratio
    usable = (np.linalg.cond(horizontal) < 1e4) & np.isfinite(horizontal).all(axis=(-1, -2))
    rhs = np.broadcast_to(-offset[rows, None, :], horizontal.shape[:-1])
    delta = np.full_like(rhs, np.nan, dtype=float)
    delta[usable] = np.linalg.solve(horizontal[usable], rhs[usable, :, None])[..., 0]
    result[rows] = delta
    return result


def compare(before, after, exposure, visible, offset):
    sub = before["sub"]
    base = np.flatnonzero(exposure)
    active = np.r_[exposure[:-1].repeat(sub), exposure[-1]]
    eligible = visible & exposure[:, None]
    old = before["height"][::sub]
    new = after["height"][::sub]
    cp = before["probability"]
    cq = after["probability"]
    old_near = np.abs(old) <= 0.010
    new_near = np.abs(new) <= 0.010
    ambiguous = ((old_near & (new >= 0.025)) | (new_near & (old >= 0.025))) & eligible
    switch = (cp.argmax(1) != cq.argmax(1)) & exposure & np.any(visible, axis=1)
    confident = switch & (cp.max(1) >= 0.8) & (cq.max(1) >= 0.8)
    dp = np.linalg.norm(after["pelvis"] - before["pelvis"], axis=-1)
    dc = np.linalg.norm(after["com"] - before["com"], axis=-1)
    df = np.linalg.norm(after["foot"] - before["foot"], axis=-1)
    dv = np.linalg.norm(after["velocity"] - before["velocity"], axis=-1)
    delta_height = np.abs(new - old) * 1000
    return dict(
        frames=len(base),
        visible_foot_frames=int(eligible.sum()),
        peak_input_px=quantile(np.linalg.norm(offset[base], axis=1), 100),
        pelvis_p50_mm=quantile(dp[active] * 1000, 50),
        pelvis_p95_mm=quantile(dp[active] * 1000),
        pelvis_max_mm=quantile(dp[active] * 1000, 100),
        com_p95_mm=quantile(dc[active] * 1000),
        speed_delta_p95_m_s=quantile(dv[active]),
        foot_p95_mm=quantile(df[::sub][eligible] * 1000),
        blade_gap_delta_p95_mm=quantile(delta_height[eligible]),
        blade_gap_delta_max_mm=quantile(delta_height[eligible], 100),
        support_switch_frames=int(switch.sum()),
        strong_switch_frames=int(confident.sum()),
        sustained_switch_frames=streak(confident),
        near_to_lift_foot_frames=int(ambiguous.sum()),
        sustained_near_to_lift=sum(streak(v) for v in ambiguous.T),
        speed_break_before_p95=quantile(speed_breaks(before)[base]),
        speed_break_after_p95=quantile(speed_breaks(after)[base]),
        min_steel_before_mm=quantile(before["height"][active] * 1000, 0),
        min_steel_after_mm=quantile(after["height"][active] * 1000, 0),
    )


def audit(registration, bundle, directory):
    """Paired full refits, plus contemporaneous controls outside the affected neighbourhoods."""
    from .programme_world_fit import calibration
    from .programme_motion_overlay import project_material

    record, pts, _, cam = calibration(registration)
    with np.load(bundle, allow_pickle=False) as z:
        b = dict(z)
    np.testing.assert_array_equal(pts, b["pts"])
    np.testing.assert_array_equal(b["shot_ids"], cam.shot_ids)
    root = directory / "impact"
    base = directory / "replay_motion.npz"
    before = evaluate(base, b)
    visibility = visible_feet(b)
    field = np.asarray(b["shot_ids"])
    t = before["clock"]
    sub = before["sub"]
    xy = before["pelvis"][::sub]
    cp = before["probability"]
    z = before["height"][::sub] * 1000.0
    low = before["height"].min(1) * 1000.0
    off_ice = ~np.any(visibility, axis=1)
    support = cp[:, 1:3] + cp[:, 3:4]
    stance = (support >= 0.8) & visibility
    blade_up = (z > 25) & stance
    motion = ProgrammeMotion(base)
    observed = (b["body_conf"] > 0.30) & np.isfinite(b["body_uv"]).all(-1)
    ids = b["native_joint_ids"]

    def markers(state):
        return state["joints"][:, ids] + np.einsum(
            "nfij,nfj->nfi", state["rotations"][:, ids], b["joint_offsets"]
        )

    body = project_material(cam, motion, np.arange(len(pts)), markers)[:, :, :2]
    fit = np.linalg.norm(body - b["body_uv"], axis=-1)
    cuts = np.flatnonzero(field[1:] != field[:-1]) + 1
    table(
        root / "cuts.csv",
        [
            dict(
                first=str(field[i - 1]),
                second=str(field[i]),
                pts=int(pts[i]),
                dt_s=float(t[i] - t[i - 1]),
                displacement_mm=float(np.linalg.norm(xy[i] - xy[i - 1]) * 1000),
                velocity_break_m_s=quantile(speed_breaks(before)[i - 1 : i + 1], 100),
                hidden=bool(off_ice[i - 1] or off_ice[i]),
            )
            for i in cuts
        ],
    )
    summary = dict(
        frames=len(pts),
        samples=len(low),
        clock=b["time_base"].tolist(),
        source=record["source"]["sha256"],
        camera=record["camera"]["sha256"],
        motion=_sha256(base),
        bundle=_sha256(bundle),
        first_pts=int(pts[0]),
        last_pts=int(pts[-1]),
        cuts=len(cuts),
        body_markers=int(observed.sum()),
        body_p50_px=quantile(fit[observed], 50),
        body_p95_px=quantile(fit[observed]),
        ankle_p50_px=quantile(fit[:, -2:][observed[:, -2:]], 50),
        ankle_p95_px=quantile(fit[:, -2:][observed[:, -2:]]),
        hidden_both=int(off_ice.sum()),
        visible_foot_frames=int(visibility.sum()),
        both_outside=int(b["boots_offscreen_mask"].sum()),
        confident_support=int(stance.sum()),
        support_lift_gt25=int(blade_up.sum()),
        supported_gap_abs_p95_mm=quantile(abs(z[stance])),
        steel_low_mm=quantile(low, 0),
        below_3mm_samples=int(np.sum(low < -3)),
        below_10mm_frames=int(np.sum(low[::sub] < -10)),
        below_10mm_between=int(np.sum((low < -10) & (np.arange(len(low)) % sub != 0))),
        velocity_break_p95=quantile(speed_breaks(before)),
        cut_velocity_break_p95=quantile(
            np.maximum(speed_breaks(before)[cuts], speed_breaks(before)[cuts - 1])
        ),
    )
    diff, outputs = [], {}
    for kind in ("short", "long"):
        spec = root / (kind + ".npz")
        dx = read_offsets(spec, b, record)
        with np.load(spec) as raw:
            names = raw["tag"]
        model = root / kind / "projection_test_motion.npz"
        after = evaluate(model, b, expected_probe=dx)
        anchored = fixed_height_displacement(
            cam, np.concatenate([xy[:, None], before["foot"][::sub]], axis=1), dx
        )
        dist_mm = np.linalg.norm(anchored, axis=-1) * 1000
        outputs[kind + "_fixed_z_xy_m"] = anchored
        summary[kind] = dict(input=_sha256(spec), motion=_sha256(model))
        # Leave one second on both sides of each test for the spline and regularizers.
        quiet = ~maximum_filter1d(names != "", size=101)
        for label in [*np.unique(names[names != ""]), "unaffected"]:
            used = quiet if label == "unaffected" else names == label
            start, stop = np.flatnonzero(used)[[0, -1]]
            diff.append(
                dict(
                    case=label,
                    test=kind,
                    shot=field[start] if label != "unaffected" else "",
                    first_pts=int(pts[start]),
                    last_pts=int(pts[stop]),
                    fixed_z_pelvis_p50_mm=quantile(dist_mm[used, 0], 50),
                    fixed_z_pelvis_p95_mm=quantile(dist_mm[used, 0]),
                    fixed_z_support_p95_mm=quantile(dist_mm[:, 1:][stance & used[:, None]]),
                    **compare(before, after, used, visibility, dx),
                )
            )
        outputs[kind + "_pelvis"] = after["pelvis"][::sub]
        outputs[kind + "_height_mm"] = after["height"][::sub] * 1000
        outputs[kind + "_states"] = after["probability"]
        outputs[kind + "_velocity"] = after["velocity"][::sub]
    table(root / "impact.csv", diff)
    write_packet(
        root / "measures.npz",
        pts=pts,
        shot=field,
        cases=names,
        pelvis=xy,
        body_error=fit,
        body_valid=observed,
        visible=visibility,
        blade_height_mm=z,
        probability=cp,
        velocity=before["velocity"][::sub],
        speed_break=speed_breaks(before),
        **outputs,
    )
    (root / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, allow_nan=False), flush=True)


def collision_material(path, checks):
    """Recheck intersecting shoe pairs restricted first to hard parts and then to steel."""
    from .programme_clearance import footwear_hits, mesh_samples

    if _sha256(path) != checks["parameter_sha256"]:
        raise ValueError("Stale clearance report")
    motion = ProgrammeMotion(path)
    z = motion.packet
    both = np.unique(checks["native"]["hits"].get("both", []))
    parts = z["skate_mesh_parts"]
    subsets = {"hard": parts != "upper", "steel": np.isin(parts, ["steel_runner", "toe_pick_head"])}
    hits = {name: [] for name in subsets}
    for start in range(0, len(both), 512):
        ix = both[start : start + 512]
        query = np.interp(ix, np.arange(len(motion.times)), motion.times)
        state = motion(query)
        pos = state["joints"][:, [7, 8]]
        rot = state["rotations"][:, [7, 8]]
        meshes = mesh_samples(z, ix)
        for name, keep in subsets.items():
            selected = []
            for vertices, faces in meshes:
                # Compact indices for the separation test and its broad-phase hull.
                used, indices = np.unique(faces[keep], return_inverse=True)
                selected.append((vertices[..., used, :], indices.reshape(-1, 3)))
            rows = footwear_hits(pos, rot, selected)
            hits[name].extend(ix[rows].tolist())
    return dict(
        parameter_sha256=checks["parameter_sha256"],
        subdivisions=checks["subdivisions"],
        footwear=both.tolist(),
        **hits,
    )


def common_ankle_errors(registration, directory):
    """Find free-leg collapses that survive both projection re-solves.

    Match the absolute vertical separation of the ankles, so neither a uniform
    2D offset nor a left/right label swap can account for this statistic.
    Require an on-screen high-confidence detection and separated foot masks.
    """
    from .programme_motion_overlay import project_material
    from .programme_world_fit import calibration

    record, pts, _, cam = calibration(registration)
    root = directory / "impact"
    data = directory / "inputs"
    with np.load(data / "bundle.npz") as z:
        b = dict(z)
    np.testing.assert_array_equal(pts, b["pts"])
    raw = np.empty((len(pts), 2, 3))
    for shot in np.unique(b["shot_ids"]):
        idx = b["shot_ids"] == shot
        with np.load(data / "pose" / (shot + "_pixels.npz")) as p:
            np.testing.assert_array_equal(p["pts"], pts[idx])
            if str(p["registration_sha256"]) != _sha256(registration):
                raise ValueError("Ankle measurements use another source")
            raw[idx] = p["raw"][:, 15:17]
    mask_y = np.median(b["contours_uv"][:, :, :, 1], axis=2)
    raw_gap = np.abs(raw[:, 0, 1] - raw[:, 1, 1])
    mask_gap = np.abs(mask_y[:, 0] - mask_y[:, 1])
    # A whole-body detector can put both ankles on the standing leg.
    # Keep its original reading separate from the ankle observations used
    # by the solver. Foot segmentation uses leg prompts, so it is a visual
    # cross-check on these cues, not independent ground truth.
    gap_obs = np.abs(b["body_uv"][:, -2, 1] - b["body_uv"][:, -1, 1])
    masks = ~b["boots_offscreen_mask"] & b["mask_valid"].all(1) & (mask_gap >= 120)
    direct = masks & (raw[:, :, 2].min(1) >= 0.7) & (raw_gap >= 150) & (np.abs(raw_gap - mask_gap) <= 75)
    eligible = (
        masks & (b["body_conf"][:, -2:].min(1) >= 0.7) & (gap_obs >= 150) & (np.abs(gap_obs - mask_gap) <= 75)
    )
    fields = dict(raw_gap=raw_gap, observed_gap=gap_obs, mask_gap=mask_gap, eligible=eligible, direct=direct)
    summary = dict(eligible=int(eligible.sum()), raw_agreement=int(direct.sum()))
    common = eligible.copy()
    np.testing.assert_array_equal(b["native_joint_ids"][-2:], [7, 8])

    def markers(state):
        return state["joints"][:, [7, 8]] + np.einsum(
            "nfij,nfj->nfi", state["rotations"][:, [7, 8]], b["joint_offsets"][:, -2:]
        )

    report = json.loads((root / "metrics.json").read_bytes())
    for name in ("base", "short", "long"):
        model = (
            directory / "replay_motion.npz" if name == "base" else root / name / "projection_test_motion.npz"
        )
        expected = report["motion"] if name == "base" else report[name]["motion"]
        if _sha256(model) != expected or report["camera"] != record["camera"]["sha256"]:
            raise ValueError("Stale comparison")
        motion = ProgrammeMotion(model)
        pixels = project_material(cam, motion, np.arange(len(pts)), markers)
        gap = np.abs(pixels[:, 0, 1] - pixels[:, 1, 1])
        collapsed = eligible & (gap < 0.5 * gap_obs)
        common &= collapsed
        fields[name + "_gap"] = gap
        summary[name] = int(collapsed.sum())
    summary["common"] = int(common.sum())
    summary["common_raw_gap_below_50"] = int((common & (raw_gap < 50)).sum())
    summary["sustained"] = sum(streak(common & (b["shot_ids"] == s)) for s in np.unique(b["shot_ids"]))
    summary["spin"] = int((common & b["spin_zone_mask"]).sum())
    write_packet(root / "ankles.npz", pts=pts, shot=b["shot_ids"], common=common, **fields)
    (root / "ankles.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profiles", "bind", "clearance", "materials", "compare", "ankles"))
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    reg = args.registration.resolve()
    run = args.run.resolve()
    bundle = run / "inputs" / "bundle.npz"
    impact = run / "impact"
    if args.stage == "profiles":
        form_motion(reg, run / "inputs" / "pose", impact / "spec.json", impact)
    elif args.stage == "bind":
        record = json.loads(reg.read_bytes())
        with np.load(bundle) as b:
            if str(b["camera_sha256"]) != _sha256(Path(record["camera"]["path"])):
                raise ValueError("Frozen camera changed")
            delta = replay_packet(run / "coupled_motion.npz", b, run / "replay_motion.npz")
        print(f"Maximum ankle closure discrepancy in solver export {delta * 1000:.3f} mm", flush=True)
    elif args.stage == "clearance":
        from .programme_clearance import verify_clearance

        checks = verify_clearance(run / "replay_motion.npz", subdivisions=4)
        impact.mkdir(exist_ok=True)
        (impact / "clearance.json").write_text(json.dumps(checks, indent=1), encoding="utf8")
        print(checks["native"]["n"], {k: len(v) for k, v in checks["native"]["hits"].items()})
        if not checks["passed"]:
            raise SystemExit(1)
    elif args.stage == "ankles":
        common_ankle_errors(reg, run)
    elif args.stage == "materials":
        data = collision_material(
            run / "replay_motion.npz", json.loads((impact / "clearance.json").read_bytes())
        )
        (impact / "materials.json").write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        print({key: len(data[key]) for key in ("footwear", "hard", "steel")})
    else:
        audit(reg, bundle, run)


if __name__ == "__main__":
    main()
