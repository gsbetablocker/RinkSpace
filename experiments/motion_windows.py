"""Read-only paired samples from published skeletons and registered rigid skates."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LENGTH = 100
CASES = {"both_05": 5, "both_10": 10, "both_15": 15, "both_20": 20, "both_30": 30,
         "left_15": 15, "right_15": 15, "future_10": 10}
PRIMARY = "both_15"
LEG_DIM = 19  # knee, ankle, foot, skate origin, two skate axes, and absolute height


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def starts(excluded, shot):
    """Same global stride grid as the preliminary count. Test windows never overlap."""
    first = np.arange(0, len(shot) - LENGTH + 1, 10)
    valid = ~np.lib.stride_tricks.sliding_window_view(excluded, LENGTH)[first].any(1)
    valid &= shot[first] == shot[first + LENGTH - 1]
    return first[valid]


@dataclass
class Programme:
    meta: dict
    start: np.ndarray
    state: np.ndarray
    root: np.ndarray
    basis: np.ndarray
    shoe: np.ndarray
    pts: np.ndarray
    shot: np.ndarray
    element: np.ndarray

    @property
    def test(self):
        return self.start % LENGTH == 0


def local(vec, basis):
    return np.einsum("ntsi,ntij->ntsj", vec, basis)


def world(vec, basis):
    return np.einsum("ntsj,ntij->ntsi", vec, basis)


def features(points, origin, rotation):
    """Pelvis frame per exposure. No COM, global body fit controls, or contact channels."""
    p = points[:, :1]
    x = points[:, 1] - points[:, 2]
    x[:, 2] = 0
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    z = np.zeros_like(x)
    z[:, 2] = 1
    R = np.stack([x, np.cross(z, x), z], axis=-1)
    # Local state uses no temporal differences involving legs. Only backward root
    # differences are allowed so that the prediction prefix is also causal.
    body = (points[:, :22] - p) @ R
    dp = np.diff(p, axis=0, prepend=p[:1]) @ R
    turn = np.diff(x, axis=0, prepend=x[:1])[:, None] @ R
    upper = body[:, [1, 2, 3, 6, 9, *range(12, 22)]]
    state = [dp[:, 0] * 10, turn[:, 0] * 4, p[:, 0, 2:3], 2 * upper.reshape(len(p), -1)]
    for side in range(2):
        axes = np.einsum("nki,nkj->nij", R, rotation[:, side, :, :2])
        state.extend([body[:, [4+side, 7+side, 10+side]].reshape(len(p), 9),
                      ((origin - p) @ R)[:, side], axes.reshape(len(p), 6),
                      origin[:, side, 2:3]])
    return np.concatenate(state, axis=1).astype("f4"), R


def load_programmes(cohort: Path, dist: Path):
    catalog = read(dist / "data/catalog.json")
    seen = set()
    for relative, expected in read(cohort)["registrations"].items():
        reg = cohort.parent / relative
        j = read(reg)
        packet = reg.with_suffix(".npz")
        require(j["sha256"] == expected == sha(packet) and not j["withdrawn"], str(packet))
        rows = [r for r in catalog if r["version"] == expected[:12]]
        require(len(rows) == 1, "Missing or ambiguous website version " + expected)
        row = rows[0]
        ref = dist / row["manifest"]
        m = read(ref)
        require(m["parameter_sha256"] == expected and
                m["replay"]["sha256"] == j["clearance_revision"]["web_sha256"], str(ref))
        name = row["athlete_name"]
        require(name not in seen, "Repeated skater " + name)
        seen.add(name)
        spec = m["analysis"]
        data = ref.parent / spec["path"]
        require(sha(data) == spec["sha256"] and spec["points"][:22] == m["joints"][:22]
                and spec["points"][7:9] == ["left_ankle", "right_ankle"], str(data))
        points = np.fromfile(data, dtype="<f4").reshape(spec["shape"])[:, :22].astype("f8")
        with np.load(packet, allow_pickle=False) as n:
            pts = n["pts"]
            c = m["clock"]
            require(len(pts) == j["frames"] == c["frames"] == len(points)
                    and pts.dtype.kind in "iu" and n["time_base"].tolist() == c["time_base"] == j["source_time_base"]
                    and j["source_pts"] == [c["first_pts"], c["last_pts"]]
                    and pts[-1] == c["last_pts"] and c["step_pts"] * c["time_base"][0] * 50 == c["time_base"][1]
                    and np.array_equal(pts, c["first_pts"] + c["step_pts"] * np.arange(len(pts)))
                    and str(n["source_sha256"]) == j["source"]["sha256"], "Source clock or identity mismatch")
            root = n["pelvis_world_m"]
            require(np.allclose(points[:, 0], root, atol=2e-6, rtol=0), "Web skeleton mismatch")
            points[:, 0] = root
            shoe = n["skate_world_origin_m"]
            state, basis = features(points, shoe, n["skate_world_rotation"])
            require(np.isfinite(state).all() and np.allclose(np.linalg.det(basis), 1), "Invalid pose")
            reasons = {key: n[key].astype(bool) for key in (
                "geometry_review_mask", "source_lower_body_inferred", "source_identity_suspect",
                "source_visibility_unknown", "source_boot_bundle_offscreen", "source_baseline_blades_outside")}
        for key in ("suspect_time_step", "source_repair_original_missing", "valid"):
            flags = np.full(len(pts), -1, dtype=int)
            for lo, hi, value in m["flags"][key]:
                flags[lo:hi] = value
            require(np.min(flags) >= 0, "Incomplete " + key)
            reasons[key if key != "valid" else "invalid"] = flags != int(key == "valid")
        bad = np.logical_or.reduce(list(reasons.values()))
        shot = np.full(len(pts), -1, dtype=int)
        for i, (lo, hi, _) in enumerate(m["shots"]):
            require((shot[lo:hi] == -1).all(), "Overlapping shots")
            shot[lo:hi] = i
        require(shot.min() >= 0, "Incomplete shot clock")
        element = np.full(len(pts), "", dtype="<U64")
        for e in m["elements"]:
            element[e["frame"]:e["end_frame"]] = e["label"]
        st = starts(bad, shot)
        meta = dict(programme=j["programme_id"], athlete=name, label=row["athlete"]["zh"],
                    registration=relative, sha256=expected, manifest_sha256=sha(ref),
                    source_sha256=j["source"]["sha256"], analysis_sha256=spec["sha256"], clock=c,
                    counts={k: int(v.sum()) for k, v in reasons.items()},
                    excluded_frames=int(bad.sum()), train_candidates=len(st), test_windows=int((st % LENGTH == 0).sum()),
                    shots=[row[2] for row in m["shots"]])
        require(meta["test_windows"] > 0, "Missing test windows")
        yield Programme(meta, st, state, root, basis, shoe, pts, shot, element)


def interval(case):
    length = CASES[case]
    start = LENGTH - length if case.startswith("future") else (LENGTH - length) // 2
    return start, start + length


def bridge(y, lo, hi):
    """Only the two nearest samples on each visible side determine the bridge."""
    a = y[:, lo-1:lo]
    da = a - y[:, lo-2:lo-1]
    frames = np.arange(1, hi-lo+1)[None, :, None, None]
    if hi == LENGTH:
        return a + frames * da
    b = y[:, hi:hi+1]
    db = y[:, hi+1:hi+2] - b
    d = hi-lo+1
    t = frames / d
    return a + t**2 * (3-2*t) * (b-a) + d*t*(1-t)*((1-t)*da-t*db)


def states(p):
    ix = p.start[:, None] + np.arange(LENGTH)
    full = p.state[ix]
    full[:, 0, :6] = 0  # no boundary difference across shots
    return full


def sample(p, case):
    """Precompute only visible conditioning and separate, metric targets for this gap."""
    lo, hi = interval(case)
    future = hi == LENGTH
    n = len(p.start)
    ix = p.start[:, None] + np.arange(LENGTH)
    y, root, R = p.shoe[ix], p.root[ix, None], p.basis[ix]
    axes = R[:, lo:hi]
    pivot = root[:, lo:hi]
    if future:
        axes = np.broadcast_to(R[:, lo-1:lo], axes.shape)
        pivot = bridge(root, lo, hi)
    base = bridge(y, lo, hi)
    # Second geometric comparator interpolates in the moving pelvis frame.
    carrier = pivot + world(bridge(local(y-root, R), lo, hi), axes)
    change = local(carrier-base, axes)
    t = np.arange(1, hi-lo+1) / (hi-lo+int(not future))
    scale = (0.35*t if future else 0.18*((hi-lo)/20)**2 * 4*t*(1-t))
    phase = np.broadcast_to(np.stack([t, 1-t, np.full_like(t, (hi-lo)/20),
                                      np.full_like(t, future)], -1), (n, hi-lo, 4))
    aux = np.concatenate([local(base-pivot, axes).reshape(n, hi-lo, 6),
                          change.reshape(n, hi-lo, 6) * 3, phase], axis=2)
    return dict(base=base, axes=axes, delta=change, cue=aux,
                target=local(y[:, lo:hi]-base, axes), scale=scale)
