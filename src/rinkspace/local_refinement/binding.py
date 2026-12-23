"""Side-effect-free registration and camera adapters. No solver/review imports."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from rinkspace.exposure_camera import ExposureCamera
from rinkspace.io import sha256
from rinkspace.storage import AssetStore
from .contracts import check_clock, require, stamp_ns

LAYERED = "rinkspace.layered_programme_motion.v1"
NATIVE = "rinkspace.body-working-replay.v1"
LOCK = "rinkspace.frozen_exposure_camera.v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def source_window(pts, base, bounds, pad="0"):
    """Closed source-time interval. No floating point nearest-neighbour snaps."""
    lo, hi = map(lambda v: Fraction(str(v)), bounds)
    margin = Fraction(str(pad))
    require(lo <= hi and margin >= 0, "invalid time range")
    return [int(p) for p in pts if lo - margin <= int(p) * Fraction(*base) <= hi + margin]


def _integer_axis(values):
    require(
        values.ndim == 1
        and values.dtype.kind in "iu"
        and len(values) > 1
        and np.all(values[1:] > values[:-1]),
        "non-increasing integer clock",
    )
    return [int(k) for k in values]


def _layers(camera, lock, packet, doc):
    track = ExposureCamera.load(camera)
    axis = track.motion_axis()
    reg = lock["motion_clock"]
    rate = list(map(int, track.motion_rate))
    require(reg["motion_rate"] == rate and all(k > 0 for k in rate), "wrong rate")
    if "clock" in doc:
        for key in ("motion_rate", "delay_ms", "state_count"):
            require(doc["clock"][key] == reg[key], "registration clock mismatch")
    require(all(k != "pts" and not k.endswith("_pts") for k in packet.files), "mixed packet clock")
    times = _integer_axis(packet["motion_state_ns"])
    require(np.array_equal(axis.time_ns, times), "camera state mismatch")
    require(len(times) == reg["state_count"], "missing states")
    sample = set(map(int, axis.sample_rows))
    rows, seen, first = [], set(), set()
    prior = None
    for i, state in enumerate(axis.row_to_state):
        k, frame, pts, shot = int(state), int(track.frame[i]), int(track.pts[i]), str(track.shot[i])
        tick, delay = int(track.motion_tick[i]), int(track.delay_ms[i])
        require(prior is None or pts >= prior, "nonmonotone source PTS")
        prior = pts
        require(
            delay == reg["delay_ms"][shot] and stamp_ns(tick, rate, delay) == times[k],
            "camera delay or tick mismatch",
        )
        key = (pts, shot, frame)
        require(key not in seen, "duplicate optical layer")
        seen.add(key)
        rep = int(track.exposure_frame[i])
        primary = k not in first and i in sample
        if primary:
            first.add(k)
        rows.append(
            dict(
                frame=frame,
                pts=pts,
                shot=shot,
                k=k,
                weight=float(track.weight[i]),
                rep=rep,
                primary=primary,
                repeat=i not in sample,
                tick=tick,
                delay=delay,
            )
        )
    return times, rows, list(map(int, track.time_base)), rate


def _native(camera, packet, doc, bundle):
    require("motion_state_ns" not in packet and "pts" in packet, "mixed or missing PTS")
    points = _integer_axis(packet["pts"])
    base = list(map(int, packet["time_base"]))
    require(
        base == doc["source_time_base"]
        and [points[0], points[-1]] == doc["source_pts"]
        and len(points) == doc["frames"]
        and min(base) > 0,
        "native registration range",
    )
    with np.load(camera, allow_pickle=False) as optical:
        require(list(optical["native_time_base"]) == base, "native camera time base")
        ids = {}
        for shot in optical["shot_ids"]:
            for pt in optical[str(shot) + "_pts"]:
                require(int(pt) not in ids, "ambiguous camera shot")
                ids[int(pt)] = str(shot)
    index = {pt: n for n, pt in enumerate(sorted(ids))}
    require(set(points) <= ids.keys(), "missing camera PTS")
    mask = set()
    if bundle:
        with np.load(bundle, allow_pickle=False) as data:
            bp = _integer_axis(data["pts"])
            require(list(data["time_base"]) == base and set(points) <= set(bp), "bundle PTS mismatch")
            for key in ("camera_sha256", "source_sha256"):
                require(str(data[key]) == str(packet[key]), "bundle hash mismatch: " + key)
            require(len(data["stream_drop_mask"]) == len(bp), "stream drop mask shape")
            mask = {t for t, drop in zip(bp, data["stream_drop_mask"], strict=True) if drop}
            if "shot_ids" in data:
                require(
                    all(ids.get(t) == str(s) for t, s in zip(bp, data["shot_ids"], strict=True)),
                    "bundle shot mismatch",
                )
            if "frame_indices_in_programme" in data:
                index = dict(zip(bp, map(int, data["frame_indices_in_programme"]), strict=True))
    times = [round(pt * Fraction(*base) * 10**9) for pt in points]
    step = Counter(b - a for a, b in zip(points, points[1:])).most_common(1)[0][0]
    rate = 1 / (step * Fraction(*base))
    rows = [
        dict(frame=index[p], pts=p, shot=ids[p], k=k, weight=1.0, primary=True, repeat=False, rep=index[p])
        for k, p in enumerate(points)
    ]
    return times, rows, base, [rate.numerator, rate.denominator], mask, len(ids)


def _clock(times, rows, adapter, nominal, recipe, mask, conflicts):
    primary = {row["k"]: row for row in rows if row["primary"]}
    require(len(primary) == len(times), "missing primary")
    for i, row in enumerate(rows):
        k, pts, shot = row["k"], row["pts"], row["shot"]
        stamp = dict(
            row_id=f"row.{i}",
            frame=row["frame"],
            pts=pts,
            shot_id=shot,
            exposure_id=f"{shot}.{row['rep']}",
            state_id=k,
            motion_ns=times[k],
        )
        dt, tag = None, "last"
        drop_ids = (["recipe"] if pts in recipe else []) + (["bundle"] if pts in mask else [])
        if k + 1 < len(times):
            dt = times[k + 1] - times[k]
            cut = primary[k]["shot"] != primary[k + 1]["shot"]
            gap = abs(dt - nominal) > 1
            tag = (
                "cut_gap"
                if gap and cut
                else (
                    "cut"
                    if cut
                    else (
                        "gap"
                        if gap
                        else "unresolved" if pts in conflicts else "drop" if drop_ids else "regular"
                    )
                )
            )
        extra = dict(tick=row["tick"], delay_ms=row["delay"]) if "tick" in row else {}
        yield dict(
            adapter=adapter,
            stamp=stamp,
            layer_id=f"{shot}.{row['frame']}",
            layer_weight=row["weight"],
            representative_frame=row["rep"],
            is_repeat=row["repeat"],
            primary=row["primary"],
            axis_source="registered_tick" if extra else "native_pts",
            next_interval=tag,
            dt_to_next_ns=dt,
            drop_source_ids=drop_ids,
            drop_multiplier=recipe.get(pts, 1) if pts not in conflicts else 1,
            **extra,
        )


def inspect_binding(path):
    """A registration or an explicit descriptor naming registration, roots, packet and bundle."""
    path = Path(path).resolve()
    raw = read(path)
    config = {} if raw.get("schema") in (LAYERED, NATIVE, LOCK) else raw
    registration = (path.parent / config["registration"]).resolve() if config else path
    doc = read(registration)
    schema = doc["schema"]
    require(schema in (LAYERED, NATIVE, LOCK), "unsupported registration")
    repo = (
        Path(config["repo"]).resolve()
        if "repo" in config
        else next(
            (p for p in registration.parents if (p / "configs/storage.json").is_file()), registration.parent
        )
    )
    store = AssetStore(repo, data_root=config.get("data"))
    inputs, warnings, blocks = {}, [], []

    def record(file, expected=None, role="input"):
        file = Path(file).resolve()
        actual = sha256(file)
        inputs[str(file)] = actual
        if expected is not None and actual != expected:
            if role in ("recipe", "camera", "binding"):
                blocks.append(dict(role=role, path=str(file), expected=expected, actual=actual))
            else:
                raise ValueError(f"{role} hash conflict: {file.name}")
        return file

    record(path)
    record(registration)
    if schema == NATIVE:
        parent = record(doc["runtime_parameters"], doc["sha256"], "parent")
        lockfile = record(doc["camera_registration"])
        lock = read(lockfile)
        camera = record(lock["camera"]["path"], doc["camera_sha256"], "camera")
        if lock["camera"]["sha256"] != doc["camera_sha256"]:
            blocks.append(
                dict(
                    role="camera",
                    path=str(lockfile),
                    expected=doc["camera_sha256"],
                    actual=lock["camera"]["sha256"],
                )
            )
    else:
        if schema == LAYERED:
            ref = doc["artifacts"][0]
            parent = record(store.data / ref["path"], ref["sha256"], "parent")
            lockfile = record(registration.parent / doc["camera_lock"], doc["camera_lock_sha256"], "binding")
        else:
            parent = record(path.parent / config["packet"], config["packet_sha256"], "parent")
            lockfile = registration
        lock = read(lockfile)
        require(lock["schema"] == LOCK, "camera lock format")
        camera = record(lockfile.parent / lock["timeline"], lock["sha256"], "camera")
        for key in ("registration", "basis", "controls"):
            if key in lock:
                record(lockfile.parent / lock[key], lock[key + "_sha256"], "binding")
        if doc.get("camera_sha256", lock["sha256"]) != lock["sha256"]:
            blocks.append(
                dict(role="camera", path=str(lockfile), expected=doc["camera_sha256"], actual=lock["sha256"])
            )
        if "actions" in doc:
            record(registration.parent / doc["actions"], doc["actions_sha256"], "recipe")
        recipe_ref = doc.get("solver", {}).get("recipe")
        if isinstance(recipe_ref, dict) and "path" in recipe_ref:
            file = store.data / recipe_ref["path"]
            if file.is_file():
                record(file, recipe_ref["sha256"], "recipe")
            else:
                warnings.append("recipe unavailable: " + str(file))
    for optional in config.get("optional", []):
        if not (path.parent / optional).exists():
            warnings.append("historical evidence missing: " + str(optional))
    recipe, mask, extra = {}, set(), {}
    with np.load(parent, allow_pickle=False) as packet:
        expected_camera = doc.get("camera_sha256") or lock["sha256"]
        if str(packet["camera_sha256"]) != expected_camera:
            blocks.append(dict(role="camera", actual=str(packet["camera_sha256"]), expected=expected_camera))
        require(
            str(packet["source_sha256"])
            == (doc["source"]["sha256"] if schema == NATIVE else lock["source_sha256"]),
            "wrong source identity",
        )
        if schema == NATIVE:
            adapter = "native_pts"
            spec = record(doc["local_refinement_spec"], doc["local_refinement_spec_sha256"], "recipe")
            spec_data = read(spec)
            require(spec_data["time_base"] == doc["source_time_base"], "recipe time base")
            for item in spec_data.get("stream_drop_pts", []):
                pt, mult = item["pts"], item["mult"]
                require(
                    type(pt) is int and type(mult) is int and mult > 1 and pt not in recipe,
                    "invalid stream_drop_pts",
                )
                recipe[pt] = mult
            bundle = record(path.parent / config["bundle"]) if config.get("bundle") else None
            if not bundle:
                warnings.append("no bundle to confirm drop evidence")
            times, rows, base, rate, mask, count = _native(camera, packet, doc, bundle)
            extra["camera_rows"] = count
            require(set(recipe) <= {r["pts"] for r in rows}, "drop outside native clock")
        else:
            adapter = "layered_exposure"
            times, rows, base, rate = _layers(camera, lock, packet, doc)
            if "pts" in doc:
                require(
                    doc["time_base"] == base and doc["pts"] == [rows[0]["pts"], rows[-1]["pts"]],
                    "registered source clock",
                )
        require(len(packet["local_quaternion"]) == len(times) == len(packet["pelvis_world_m"]), "pose count")
    conflicts = set(recipe) ^ mask
    if conflicts:
        warnings.append("unresolved stream_drop_pts; preserve source PTS, no double compensation")
    if parent.is_relative_to(store.data.resolve()):
        extra["data_path"] = parent.relative_to(store.data.resolve()).as_posix()
    binding = dict(
        adapter=adapter,
        parent=str(parent),
        parent_sha256=inputs[str(parent)],
        packet_axis="pts" if schema == NATIVE else "motion_state_ns",
        inputs=inputs,
        camera=str(camera),
        warnings=warnings,
        conflicts=blocks,
        replay_allowed=not blocks
        and not conflicts
        and not any("recipe unavailable" in w or "no bundle" in w for w in warnings),
        time_base=base,
        nominal_rate=rate,
        first_pts=rows[0]["pts"],
        last_pts=rows[-1]["pts"],
        drop_evidence=dict(
            recipe=sorted(recipe),
            bundle=sorted(mask),
            unresolved=sorted(conflicts),
            multipliers={str(k): v for k, v in recipe.items()},
        ),
        **extra,
    )
    clock = list(_clock(times, rows, adapter, Fraction(10**9 * rate[1], rate[0]), recipe, mask, conflicts))
    check_clock(clock, binding)
    samples = [r for r in clock if not r["is_repeat"]]
    binding["counts"] = dict(
        presentations=len({r["frame"] for r in rows}),
        layers=len(rows),
        independent_exposures=len(samples),
        states=len(times),
        intervals=len(times) - 1,
        within_shot_pairs=len(samples) - len({r["shot"] for r in rows}),
    )
    if config.get("lineage"):
        from .lineage import attach

        attach(binding, config["lineage"], Path(config["data"]))
    return binding, clock
