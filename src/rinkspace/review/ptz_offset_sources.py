"""Re-read the same finite paint stations over all co-visible native exposures."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import ptz_contour_policy as policy, ptz_contours as reader
from .ptz_geometry import field
from .ptz_inputs import camera, require


def catalogue(f, w, labels):
    found = {}
    for pid, path in enumerate(f.paths.values()):
        label = path["label"]
        if label in labels:
            require(label not in found and path["layer"] == "ice" and path["kind"] in (1, 6),
                    "ambiguous material "+label)
            found[label] = pid
    require(set(found) == set(labels), "missing ice path")
    geometry = [dict(label=k, kind=f.paths[f.keys[found[k]]]["kind"],
                     parameters=f.paths[f.keys[found[k]]]["parameters"]) for k in labels]
    return dict(event=w["event"], metres=w["metres"], paths=geometry), [found[k] for k in labels]


def schedule(f, c, paths, targets):
    """Only the registered projection determines the search area. Preserve every source case."""
    k = (np.arange(24)+.5)/24
    points = np.concatenate([f.at(f.keys[p], k)[0] for p in paths])
    q = c.project(f.core, np.repeat(np.arange(len(c.pts)), len(points)), np.tile(points, (len(c.pts), 1)))
    uv = q["uv"]
    live = (q["status"] == 0) & (uv > [16, 28]).all(1) & (uv < [1904, 1052]).all(1)
    count = live.reshape(len(c.pts), len(paths), -1).sum(-1)
    required = np.zeros_like(count, bool)
    for i, p, label in targets:
        require(f.paths[f.keys[p]]["label"] == label, "target material")
        required[i, paths.index(p)] = True
    return count, required


def capture(item, labels, targets):
    job, _, _, spec, _ = item
    w = job[0][0][0]
    f = field(w)
    with np.load(w["camera"]) as pack:
        c = camera(pack, w)
    scene, paths = catalogue(f, w, labels)
    count, required = schedule(f, c, paths, targets)
    take = (count >= 4) | required
    sampled = np.zeros(len(c.pts), bool)
    # Status codes: 0 masked, 1 valid strip, 2 local edge, 3 supported arc, 4 repeated.
    state = np.zeros((*take.shape, 256, 3), np.uint8)
    pieces = []
    for lo in range(0, len(c.pts), 128):
        batch = [(int(lo+i), paths[j], labels[j]) for i, j in zip(*np.nonzero(take[lo:lo+128]))]
        if not batch:
            continue
        a = reader.capture(job, SimpleNamespace(f=f, c=c), batch, spec)
        sampled |= a["sampled"]
        path = a["path"]
        order = np.full(len(f.keys), -1)
        order[paths] = np.arange(len(paths))
        col = order[path]
        require((col >= 0).all(), "unknown contour")
        use = a["target"]
        frame, slot = a["frame"][use], a["slot"][use]
        index = frame, col[use], slot
        z = policy.detect(a, 0)
        for j in range(3):
            s = z if j == 0 else policy.detect(a, j)
            state[index+(j,)] = sum(s[k][use].astype(np.uint8) for k in ("safe", "local", "arc", "stable"))
        code = state[index]
        ok = np.flatnonzero(use)[(code[:, 0] == 4) & (code[:, 1:].max(1) < 4)]
        piece = {k:a[k][ok] for k in ("frame", "path", "slot", "station", "xyz", "base", "normal")}
        piece.update({k:z[k][ok] for k in ("uv", "contrast", "hue", "count", "shape")})
        piece.update(material=col[ok], raw=a["profiles"][ok, 0])
        pieces.append(piece)
    d = {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]} if pieces else {}
    return dict(d, pts=c.pts, paths=paths, visible=count, required=required, take=take, sampled=sampled, state=state), scene


def confirm(d, old):
    """The expanded schedule must reproduce the upstream observations including failures."""
    require(np.array_equal(old["pts"], d["pts"]), "old exposure clock")
    ids = np.flatnonzero(old["observed"])
    current = {}
    if len(ids) or "frame" in d:
        sel = d["required"][d["frame"], d["material"]]
        current = {(f, p, s):uv for f, p, s, uv in zip(*(d[k][sel] for k in ("frame", "path", "slot", "uv")))}
    require(len(ids) == len(current), "change to upstream reads")
    for j in ids:
        key = tuple(old[k][j] for k in ("frame", "path", "slot"))
        require(key in current and np.allclose(current[key], old["uv"][j], atol=.0001, rtol=0.),
                "native contour mismatch")
