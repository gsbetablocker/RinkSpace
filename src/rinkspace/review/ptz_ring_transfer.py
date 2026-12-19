"""Discover replay witnesses and resect them solely on independently visible print."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from io import BytesIO
from types import SimpleNamespace as NS

import av
import cv2
import numpy as np

from . import ptz_house_corners as corners, ptz_edge_motion as edge, ptz_ring_controls as control
from .ptz_inputs import digest, frames, require
from .ptz_report import csv_file
from ..session import ptz_resection as resection


def templates(views, spec):
    result = []
    for row in spec["templates"]:
        v = views[row["name"]]
        j = row["frame"]
        require(v.mount == spec["mount"] and int(v.camera().pts[j]) == row["pts"], "wrong appearance seed")
        _, bgr, _ = next(frames(v.w, [row["pts"]], bgr=True))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        a, b, r, d = np.array(row["box"]) * 3
        crop = gray[b:d, a:r]
        bank = []
        for fx in np.geomspace(5100.0, 19800.0, 13):
            f = fx / row["focal"] / 6.0
            im = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            bank.append((fx, round(fx * row["height"]), im))
        result.append(bank)
    return result


def shortlist(frame):
    """Use the long blue rail and warm ink only for discovery in the low-resolution copy."""
    require(frame.format.name == "yuv420p" and (frame.width, frame.height) == (640, 360), "proxy changed")

    def plane(i):
        p = frame.planes[i]
        return np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: p.height, : p.width]

    u, v = plane(1), plane(2)
    blue = cv2.subtract(u, v) > 11
    blue[:42, :99] = False
    blue[:22] = False
    count = blue[:119].sum(1)
    top = int(count.argmax())
    if count[top] < 96:
        return
    if (v[top + 2 : top + 47] > 137).sum() < 40:
        return
    y = cv2.resize(plane(0), (320, 180), interpolation=cv2.INTER_AREA)
    return frame.pts, top, int(count[top]), y


def ranking(item, banks):
    pts, rail, span, image = item
    row = dict(pts=pts, rail=rail, span=span)
    for i, bank in enumerate(banks):

        def score(f, distance, patch):
            h, w = patch.shape
            centre = rail + distance
            top = max(0, centre - h // 2 - 7)
            crop = image[top : centre + h // 2 + 9]
            if len(crop) < h:
                return 0.0, 0, 0, 0
            _, v, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED))
            return v, f, (x + w * 0.5) * 6.0, (y + top + h * 0.5) * 6.0

        row.update(
            {
                name + str(i): round(value, 5)
                for name, value in zip(("score", "f", "x", "y"), max(score(*args) for args in bank))
            }
        )
    return row


def discover(views, cfg, settings, excluded, media, workers, path):
    proxy = media / settings["discovery"]["proxy"]
    require(proxy.parent == media and digest(proxy) == settings["discovery"]["sha256"], "wrong proxy")
    banks = templates(views, cfg)
    ranked, pending = [], []
    seen = 0
    with av.open(str(proxy)) as stream, ThreadPoolExecutor(workers) as pool:
        st = stream.streams.video[0]
        require(
            [st.time_base.numerator, st.time_base.denominator] == settings["tb"]
            and st.duration == settings["duration"],
            "wrong proxy clock",
        )
        st.thread_count = 4
        for frame in stream.decode(st):
            t = frame.pts
            if t % settings["discovery"]["step"]:
                continue
            seen += 1
            if any(a <= t < b for a, b in excluded):
                continue
            data = shortlist(frame)
            if data is not None:
                pending.append(pool.submit(ranking, data, banks))
            if len(pending) >= 256:
                ranked.extend(f.result() for f in pending)
                pending.clear()
            if seen % 10000 == 0:
                print("proxy", seen, len(ranked), flush=True)
        ranked.extend(f.result() for f in pending)
    require(seen == settings["discovery"]["pts_checked"], "incomplete discovery")
    csv_file(path, ranked)
    return ranked


def labels(g, cfg):
    """Use directed outer print contours, including the two flanking adverts.
    The existing print reader treats slot 4 as reversed and slots 5+ as thin dark ridges.
    """
    marks = []
    for spec in cfg["marks"]:
        for key in g.keys:
            if not key.startswith(spec["prefix"]):
                continue
            if spec.get("outer_only") and key.endswith("0001"):
                continue
            count = spec["samples"]
            x, t = g.at(key, (np.arange(count) + 0.5) / count)
            marks.append(np.c_[x, t * spec["direction"], np.full(count, spec["group"])])
    require(marks and len({a[0, 6] for a in marks}) >= 4, "missing reference print")
    return np.vstack(marks)


def aim(g, rig, cfg, row, marks):
    """Initial PTZ from two print centres on the proxy. Ice is excluded."""
    state = np.array([*cfg["axis"], np.log(row["f"])])
    groups = (0, 1) if row["code"] == 2 else (row["code"],)
    landmarks = [marks[marks[:, 6] == (5 if k == 1 else k), :3] for k in groups]
    target = np.array([[row["a" + str(k)], row["b" + str(k)]] for k in groups])

    def centres(p):
        out = []
        for points in landmarks:
            a = corners.project(g, rig, p[None], points)[0]
            out.append(0.5 * (a.min(0) + a.max(0)))
        return np.stack(out)

    for _ in range(6):
        current = centres(state)
        jac = np.stack(
            [(centres(state + u) - current) * 1.0e6 for u in np.eye(3)[: min(3, len(groups) * 2)] * 1.0e-6], -1
        )
        move = np.linalg.lstsq(jac.reshape(target.size, -1), (target - current).ravel(), rcond=None)[0]
        state[: len(move)] += move
    return state


def support(j, group, n, uv, delta, total):
    """A low median is insufficient if the exposure is supported by one narrow logo."""
    rows = []
    for i in range(total):
        k = j == i
        count = int(k.sum())
        span = np.ptp(uv[k, 0]) if count else 0.0
        err = np.median(abs(delta[k])) if count else np.inf
        # The shield and its enclosing ring belong to the same print.
        ids = np.where(group[k] == 5, 3, group[k])
        groups = (np.bincount(ids) >= 14).sum()
        clear = k & (abs(n[:, 0]) > 0.82)
        horizontal = np.ptp(uv[clear, 0]) if clear.sum() >= 20 else 0.0
        good = count >= 120 and span >= 700.0 and err <= 2.0 and groups >= 2 and horizontal >= 460.0
        rows.append([count, span, err, groups, horizontal, good])
    return np.array(rows)


def bootstrap(g, rig, marks, images, pts, settings, window):
    boxes = settings["hud"] + window["exclude"]
    c, (j, group, xyz, n, uv, delta, quality) = edge.resect(g, rig, pts, settings, window, marks, images, boxes)
    checks = support(j, group, n, uv, delta, len(pts))
    return c, checks, dict(frame=j, group=group, xyz=xyz, n=n, uv=uv, delta=delta, quality=quality)


def landmark_phases(g, rig, pose, marks, images):
    """Measure a background post against a baseline defined solely by two adverts."""
    projected = [corners.project(g, rig, pose, marks[marks[:, 6] == k, :3]) for k in (0, 5)]
    a, b = [0.5 * (p.min(1) + p.max(1)) for p in projected]
    normal = np.stack([(a - b)[:, 1], -(a - b)[:, 0]], 1)
    # Normalised wall coordinate is 0 at the circular crest and 190 at the wordmark.
    u = np.arange(360.0, 504.0) - 288.0
    j = np.arange(35.0, 44.0) - 79.0
    coords = (
        b[:, None, None]
        + ((a - b)[:, None, None] * u[None, None, :, None] - normal[:, None, None] * j[None, :, None, None]) / 190.0
    )
    rows = []
    for im, xy in zip(images, coords):
        patch = cv2.remap(im, xy.astype("f"), None, cv2.INTER_LINEAR)
        v = np.median(patch, axis=0)
        avg = np.convolve(v, np.ones(21) / 21.0, mode="same")
        mid = 10 + np.argmax(avg[10:130])
        delta = np.median(v[35:70]) - np.median(v[79:112])
        visible = (v[28:116] > 10.0).all()
        rows.append([mid + 360, delta, avg[mid], visible])
    return np.array(rows)


def mask_view(native, pts, window, settings):
    """Adapt an explicit broadcast exclusion to the same footprints used for programmes."""
    mask = BytesIO()
    rects = window["exclude"]
    np.savez(
        mask, pts=pts, boxes=np.tile(np.asarray(rects), (len(pts), 1)), offsets=np.arange(len(pts) + 1) * len(rects)
    )
    mask.seek(0)
    w = dict(source=str(native), tb=settings["tb"], gates=[], mask=mask, hud=settings["hud"], step=settings["step"])
    return NS(w=w, settings={"hud": []})


def capture(g, rig, marks, native, settings, cfg, pts, window):
    images = corners.decode(native, pts, settings["tb"], settings["duration"])
    c, checks, data = bootstrap(g, rig, marks, images, pts, settings, window)
    p = c.pose(g.core, c.time)
    pose = np.array([p[key] for key in ("pan", "tilt", "log_f")]).T
    phase = landmark_phases(g, rig, pose, marks, images)
    del images
    v = mask_view(native, pts, window, settings)
    z = control.sample_ends(v, g, c, cfg["ring"] + ":outer")
    records = {"m_" + k: v.astype("i" if k in ("frame", "group") else "f") for k, v in data.items()}
    return dict(**vars(c), **records, **{"z_" + k: v for k, v in z.items()}, checks=checks, phase=phase)


def acquire(g, rig, marks, native, settings, cfg, pts, window, path):
    signature = control.local.source_key(
        capture,
        labels,
        bootstrap,
        support,
        landmark_phases,
        mask_view,
        control.sample_ends,
        control.windows,
        edge.resect,
        corners.wall_fit,
        corners.print_rows,
        corners.follow,
        corners.initialise,
        resection.spline,
    )
    key = [
        signature,
        settings["sha256"],
        settings["tb"],
        settings["hud"],
        cfg["marks"],
        cfg["ring"],
        cfg["geometry_sha"],
        rig.tolist(),
        window,
        control.U.tolist(),
        control.V.tolist(),
    ]
    code = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    require(path.resolve() == path, "indirect broadcast cache")
    if path.exists():
        a = control.arrays(path)
        if str(a["signature"]) == code:
            require(np.array_equal(a["pts"], pts), "wrong cached clock")
            return a
    a = capture(g, rig, marks, native, settings, cfg, pts, window)
    control.house.save(path, **a, signature=code)
    return a


def post_test(checks, phase, spec):
    """Require a consistent background witness over the clip, independently of the ice."""
    valid = (checks[:, 5] > 0) & (phase[:, 3] > 0)
    lo, hi = spec["interval"]
    good = valid & (phase[:, 0] >= lo) & (phase[:, 0] <= hi) & (phase[:, 1] <= spec["delta_max"])
    return good, valid, bool(good.sum() >= max(spec["minimum"], spec["share"] * valid.sum()))


def controls(views, spec, field, marks, camera):
    witnesses = []
    for n, pt in spec["witnesses"]:
        v = views[n]
        c = camera(v)
        j = c.pts.searchsorted(pt)
        require(c.pts[j] == pt, "wrong witness PTS")
        p = c.pose(field.core, c.time[j : j + 1])
        state = np.array([p[k] for k in ("pan", "tilt", "log_f")]).T
        _, planes, _ = next(frames(v.w, [pt]))
        x, d, peak, live = landmark_phases(field, c.rig, state, marks, [planes[0]])[0]
        require(live, "lost post")
        witnesses.append(dict(name=n, pts=pt, mount=v.mount, phase=x, difference=d, light=peak))
    # The veto is deliberately conservative. It may reject a known view, never admit a different mount.
    positive = [r["phase"] for r in witnesses if r["mount"] == spec["mount"]]
    negative = [r["phase"] for r in witnesses if r["mount"] != spec["mount"]]
    require(max(negative) < spec["screen"]["interval"][0] <= min(positive), "ambiguous camera witnesses")
    return witnesses


def paired_picture(source, settings, c, z, r, k, title):
    """Original luminance, then the same samples with display gain and two independent readouts."""
    pt = int(z["pts"][k])
    im = corners.decode(source, np.array([pt]), settings["tb"], settings["duration"])[0]
    rows = []
    for i in np.flatnonzero((z["pts"] == pt) & r.ok):
        j, side, t, x, y = z["ends"][i, :5]
        require(c.pts[int(j)] == pt, "wrong display PTS")
        x0 = int(np.clip(round(x) - 200, 0, 1520))
        y0 = int(np.clip(round(y) - 60, 0, 960))
        raw = im[y0 : y0 + 120, x0 : x0 + 400]
        gain = np.clip((raw.astype(float) - np.median(raw)) * 5.0 + 165.0, 0.0, 255.0).astype("uint8")
        shown = cv2.cvtColor(gain, cv2.COLOR_GRAY2BGR)
        for delta, color, sign in [
            (0.0, (0, 140, 255), 1),
            (r.dx[i], (30, 230, 0), 1),
            (r.chord[i], (255, 200, 0), -1),
        ]:
            col = round(x - x0 + delta)
            for direction in (-1, 1):
                if sign == -1 and direction == 1:
                    continue
                start, end = (30, 46) if sign == -1 else (8, 28)
                cv2.line(
                    shown,
                    (col, round(y - y0) + start * direction),
                    (col, round(y - y0) + end * direction),
                    color,
                    1,
                )
        head = np.full((28, 800, 3), 24, np.uint8)
        label = f"{title}  PTS {pt}  {'L' if side < 0 else 'R'}    dx {r.dx[i]:+.2f}   chord {r.chord[i]:+.2f} px"
        cv2.putText(head, label, (7, 20), 0, 0.52, (222, 235, 242), 1, cv2.LINE_AA)
        rows.append(np.vstack((head, np.hstack((cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), shown)))))
    return np.vstack(rows)
