"""Evaluate all PTZ alternatives on identical direct measurements and clocks."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from ..session.ptz_direction import read_shot
from ..session.ptz_experiment import save_arrays
from .ptz_audit import save_json
from .ptz_compare import motion
from .ptz_direction_report import flow_x, track_errors
from .ptz_geometry import residuals
from .ptz_inputs import digest, require, read
from .ptz_pixels import model_samples
from .ptz_profiles import valid
from .ptz_quality_replay import changes, trial
from .ptz_revision_page import large_losses, load_file
from .ptz_signals import finite, intervals

NAMES = ("registered", "baseline", "edges", "expanded", "guarded")


def tracks(a):
    ix = np.flatnonzero(a["accepted"])
    return dict(pts=a["pts"], row=ix, kind=np.ones(len(ix), np.int8),
                **{k:a[k][ix] for k in ("path", "frame", "uv", "xyz", "normal")})


def project(shot, cam, a):
    if not len(a["frame"]):
        return np.empty(0)
    q = cam.project(shot.native, a["frame"], a["xyz"])
    require(not q["status"].any(), "lost anchor")
    diff = a["uv"]-q["uv"]
    error = np.sum(a["normal"]*diff, axis=1)
    if "fixed" in a:
        error = np.where(a["fixed"], np.linalg.norm(diff, axis=1), error)
    return error


def cameras(job, shot):
    item, dest, _ = job
    c = shot.c
    control = read(dest/"guarded.json")
    path = dest/"expanded.npz" if control["extra"] else item[1]/"edges.npz"
    require(Path(control["control"]) == path and digest(path) == control["control_sha256"], "control mismatch")
    cams = [c]+[trial(c, p) for p in (item[0][3]/"revised.npz", item[1]/"edges.npz",
                                      path, dest/"guarded.npz")]
    require(all(np.array_equal(cam.rig, c.rig) for cam in cams), "fixed rig")
    return cams


def replay_key(job):
    return dict(code=digest(Path(__file__)), upstream=job[2]["comparison"],
                fit=digest(job[1]/"guarded.json"))


def evaluate(job):
    item, dest, _ = job
    key = replay_key(job)
    shot, e = read_shot(item)
    cams = cameras(job, shot)
    if valid(dest, "replay", key):
        return "cached"
    z = load_file(item[1]/"comparison.npz")
    a = load_file(item[1]/"tracks.npz")
    b = tracks(load_file(dest/"border.npz"))
    require(np.array_equal(shot.idx, e["row"]) and np.array_equal(shot.idx, z["row"])
            and np.array_equal(e["path"], shot.a["path"])
            and z["names"].tolist()[:3] == list(NAMES[:3])
            and all(np.array_equal(t["pts"], shot.c.pts) for t in (z, e, a, b)), "guard replay mismatch")
    values = dict(shot.a, row=shot.idx, uv=e["uv"], keep=np.ones(shot.n, bool))
    metrics = {}
    for k in ("errors", "anchor_err", "speed", "acc", "invalid", "midpoint", "flow", "track", "relative"):
        metrics[k] = list(np.moveaxis(z[k][..., :3], -1, 0))
    for j in (3, 4):
        cam = cams[j]
        if j == 3 and np.array_equal(cam.ctrl, cams[2].ctrl):
            for chunks in metrics.values():
                chunks.append(chunks[2])
            continue
        model = model_samples(cam, shot.f)
        speed, acc = motion(shot, cam)
        new, delta = track_errors(shot, cam, a)
        r = residuals(shot.f, values, cam, init=values["s"])
        result = dict(errors=r["err"], anchor_err=project(shot, cam, values), track=new,
                      relative=delta, speed=speed, acc=acc, flow=flow_x(shot, cam),
                      invalid=model["invalid"], midpoint=model["midpoint_px"])
        for k, v in result.items():
            metrics[k].append(v)
    metrics["border"] = [-project(shot, c, b) for c in cams]
    arrays = {k:np.stack(v, axis=-1) for k, v in metrics.items()}
    for name in ("errors", "anchor_err", "track", "border", "relative", "flow"):
        require(np.isfinite(arrays[name]).all(), "lost evidence "+name)
    require(np.isfinite(arrays["midpoint"][:-1]).all(), "missing intermediate camera")
    save_arrays(dest/"replay.npz", pts=e["pts"], names=NAMES, row=e["row"], **arrays)
    save_json(dest/"replay.json", dict(key=key, sha256=digest(dest/"replay.npz")))
    return shot.n


def compare(w, sample, errors, anchored, labels, reference, candidate):
    """Preserve the prior stage's two criteria; also detect already-large absolute misses."""
    name = NAMES[candidate]
    if reference is None:
        prev = np.zeros(len(anchored))
    else:
        prev = anchored[:, reference]
    values = np.stack([anchored[:, 0], prev, anchored[:, candidate]], axis=1)
    for hit in large_losses(dict(sample, anchor_err=values), labels, 1, 2):
        yield dict(rule="absolute" if reference is None else "spike", start=hit["pts"], end=hit["pts"],
                   pts=hit["pts"], pid=hit["pid"], label=hit["label"], exposures=1, row=hit["row"],
                   before=hit["reference"] if reference is not None else None, after=hit["revised"],
                   peak=hit["median_delta"], rows=hit["rows"], flagged=hit["flagged"])
    if reference is None:
        return
    ii = sample["kind"] == 1
    fr, path, uv = (sample[k][ii] for k in ("frame", "path", "uv"))
    both = abs(errors[ii][:, [reference, candidate]])
    for run in changes(fr, path, uv, both, labels, sample["pts"], w, name):
        at = (path == run["pid"]) & (fr == np.searchsorted(sample["pts"], run["pts"]))
        delta = np.diff(both[at], axis=1).ravel()
        j = np.argsort(delta)[len(delta)//2]
        yield dict(rule="run", **{k:run[k] for k in ("start", "end", "pts", "pid", "label", "exposures")},
                   row=int(sample["row"][ii][at][j]), before=finite(np.median(both[at, 0])),
                   after=finite(np.median(both[at, 1])), peak=run["peak_px"], rows=int(at.sum()),
                   flagged=int((delta >= 4).sum()))


def motion_alerts(pts, speed, midpoint, ref, j):
    # speed is a median of regional medians from at least three image regions.
    for values, title, first, need in ((speed, "motion", 1., 3), (speed, "motion_jump", 3., 1),
                                       (midpoint, "midpoint", 1., 1)):
        loss = values[:, j]-values[:, ref]
        for seq in intervals(np.where(loss >= first, loss, np.nan), (first, need, 1)):
            k = seq[np.argmax(loss[seq])]
            yield dict(rule=title, start=int(pts[seq[0]]), end=int(pts[seq[-1]]),
                       pts=int(pts[k]), exposures=len(seq), before=finite(values[k, ref]),
                       after=finite(values[k, j]), peak=finite(loss[k]))


def alerts(w, labels, e, a, b, r):
    batches = [("track", a, r["track"], r["track"]), ("border", b, r["border"], r["border"])]
    board = np.array([label[2] == "board" for label in labels])[e["path"]] & (e["kind"] == 1)
    for name, mask in (("supported", e["kind"] == 1), ("repaired", e["kind"] >= 3),
                       ("fixed", e["kind"] == 2), ("near_board", board & e["near"]),
                       ("far_board", board & ~e["near"])):
        take = {k:e[k][mask] for k in ("row", "frame", "path", "uv")}
        take.update(kind=np.ones(mask.sum(), np.int8), pts=e["pts"])
        batches.append((name, take, r["errors"][mask], r["anchor_err"][mask]))
    # A segment ending at the crop can cross the boundary between two
    # readers. Keep joint checks distinguishable from the historic counts.
    if len(b["frame"]):
        both = {k:np.r_[a[k], b[k]] for k in ("row", "frame", "path", "uv", "kind")}
        both["pts"] = e["pts"]
        joined = np.vstack([r["track"], r["border"]])
        batches.append(("joint", both, joined, joined))
    for j, candidate in enumerate(NAMES):
        for ref in [None, *range(min(j, 3))]:
            against = NAMES[ref] if ref is not None else "absolute"
            seen = set()
            for tag, group, sliding, anchored in batches:
                if not len(group["frame"]):
                    continue
                for hit in compare(w, group, sliding, anchored, labels, ref, j):
                    ident = (hit["rule"], hit["pid"], hit["start"], hit["end"])
                    if tag in ("near_board", "far_board", "joint") and ident in seen:
                        continue
                    seen.add(ident)
                    yield dict(candidate=candidate, against=against, evidence=tag, **hit)
            if ref is not None:
                for hit in motion_alerts(e["pts"], r["speed"], r["midpoint"], ref, j):
                    yield dict(candidate=candidate, against=against, evidence="movement", **hit)


def gate(r, hits, coverage):
    """Return one decision for the entire shot, never splice cameras at selected PTS."""
    reasons = set()
    for h in hits:
        if h["candidate"] == "guarded":
            reasons.add(h["rule"])
    if r["invalid"][..., -1].any() or not np.isfinite(r["midpoint"][:-1, -1]).all():
        reasons.add("invalid")
    if reasons:
        return "blocked", sorted(reasons)
    if not np.all(coverage) or not np.isfinite(r["speed"][:-1, -1]).all():
        return "incomplete", ["coverage"]
    return "screened", []


def publish(tasks, out):
    from .ptz_guard_page import report
    report(tasks, out)
