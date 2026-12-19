"""Physical visibility of inward print faces and local, multi-material PTZ checks."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from .ptz_geometry import field
from .ptz_guard_report import NAMES
from .ptz_inputs import cameras, require, read
from .ptz_quality_replay import trial
from .ptz_signals import finite, source_time


def variants(job):
    item, dest, _ = job
    w = item[0][0]
    c = cameras(w)[0]
    control = Path(read(dest/"guarded.json")["control"])
    return [c]+[trial(c, p) for p in (item[0][3]/"revised.npz", item[1]/"edges.npz",
                                      control, dest/"guarded.npz")]


def inward(xy, tangent):
    n = tangent[:, ::-1]*[1., -1.]
    n *= -np.sign(np.sum(xy*n, axis=1))[:, None]
    require((np.linalg.norm(n, axis=1) > 0).all(), "undefined board normal")
    return n/np.linalg.norm(n, axis=1)[:, None]


def incidence(f, cam, frame, uv, point, n):
    time = cam.time[frame]+cam.rig[37]*(uv[:, 1]/1079.-.5)
    result = np.empty(len(frame))
    for j in range(0, len(frame), 32768):
        ix = slice(j, j+32768)
        q = cam.pose(f.core, time[ix])
        require(not q["status"].any(), "missing centre for facing test")
        result[ix] = np.sum((q["centre"][:, :2]-point[ix])*n[ix], axis=1)
    return result


def visibility(job, e, a, b):
    """The inward surface of a convex dasher cannot be seen through its rear."""
    w, src, *_ = job[0][0]
    f, cams = field(w), variants(job)
    print_path = np.array([p["kind"] == 8 for p in f.paths.values()])
    top = next(k for k, p in f.paths.items() if p["kind"] == 7 and p["label"].endswith(".top"))
    key = dict(programme=w["programme"], shot=w["shot"])
    rows, totals = [], {}
    for name, obs in (("packet", e), ("track", a), ("border", b)):
        ix = np.flatnonzero(print_path[obs["path"]])
        totals[name] = len(ix)
        if not len(ix):
            continue
        idx = ix[np.argsort(obs["path"][ix], kind="stable")]
        if name == "packet":
            with np.load(src/"rows.npz") as z:
                station = z["s"][obs["row"][idx]]
        else:
            station = obs["station"][idx]
        pid = obs["path"][idx]
        s = np.empty(len(idx))
        for group in np.split(np.arange(len(idx)), np.flatnonzero(np.diff(pid))+1):
            p = f.paths[f.keys[pid[group[0]]]]
            s[group] = np.interp(station[group], p["knots"], np.asarray(p["vertices"])[:, 0])
        xy, tan = f.at(top, s % f.period)
        n = inward(xy[:, :2], tan[:, :2])
        frame, uv = obs["frame"][idx], obs["uv"][idx]
        side = np.stack([incidence(f, cam, frame, uv, xy[:, :2], n) for cam in cams], axis=1)
        # Re-evaluate the continuous board at suspect stations before flagging.
        check = np.flatnonzero(side.min(axis=1) <= .001)
        if not len(check):
            continue
        def at(delta):
            return f.exact(top, (s[check]+delta) % f.period)[:, :2]
        point = at(0.)
        normal = inward(point, at(1.e-6)-at(-1.e-6))
        exact = np.stack([incidence(f, cam, frame[check], uv[check], point, normal) for cam in cams], axis=1)
        board = np.flatnonzero(e["path"] == f.ids[top])
        if len(board):
            tree = cKDTree(np.c_[e["frame"][board]*1.e4, e["uv"][board]])
            distance, neighbor = tree.query(np.c_[frame[check]*1.e4, uv[check]])
        for j in np.flatnonzero(np.min(exact, axis=1) < -1.e-6):
            i = check[j]
            t = int(e["pts"][frame[i]])
            dupe = len(board) and distance[j] < 10.
            rows.append(dict(**key, pts=t, time=source_time(t, w["tb"]), evidence=name,
                        pid=int(pid[i]), path=f.keys[pid[i]], label=f.paths[f.keys[pid[i]]]["label"],
                        row=int(obs["row"][idx[i]]), kind=int(obs["kind"][idx[i]]),
                        u=finite(uv[i, 0]), v=finite(uv[i, 1]), duplicate=int(dupe),
                        rim_row=int(e["row"][board[neighbor[j]]]) if dupe else None,
                        rim_distance=finite(distance[j]) if dupe else None,
                        **{k:float(value) for k, value in zip(NAMES, exact[j])}))
    return rows, totals


def hidden_alerts(rows):
    groups = {}
    for row in rows:
        key = (row["pts"], row["pid"], row["evidence"])
        if row["guarded"] < -1.e-6:
            groups.setdefault(key, []).append(row)
    for (t, p, tag), group in groups.items():
        yield dict(candidate="guarded", against="visibility", evidence=tag, rule="backface",
                   start=t, end=t, pts=t, pid=p, label=group[0]["label"], exposures=1,
                   row=group[0]["row"], before=None, after=None, peak=0., rows=len(group), flagged=len(group))

def minimax(jac, intercept):
    """Smallest worst signed group mean in a local three-DOF PTZ linearization."""
    a = np.vstack([jac, -jac])
    result = linprog([0., 0., 0., 1.], np.c_[a, -np.ones(len(a))], np.r_[-intercept, intercept],
                     bounds=[(None, None)]*4, method="highs")
    require(result.success, "local minimax solve")
    return result.x[:3], max(0., result.x[3])


def group_test(cams, f, data, size=None):
    """All controls receive one common offset for this diagnostic exposure only."""
    ix = np.concatenate([np.full(len(g["frame"]), j) for j, g in enumerate(data)])
    frame, xyz, uv, n = (np.concatenate([g[k] for g in data]) for k in ("frame", "xyz", "uv", "normal"))
    sign = np.sign(n[np.arange(len(n)), np.argmax(abs(n), axis=1)])
    n *= sign[:, None]
    def measure(cam, points=xyz):
        q = cam.project(f.core, frame, points)
        require(not q["status"].any(), "lost diagnostic group")
        distance = np.sum((q["uv"]-uv)*n, axis=1)
        return np.bincount(ix, weights=distance)/np.bincount(ix)
    c = cams[0]
    values = np.stack([measure(cam) for cam in cams], axis=1)
    fx = c.pose(f.core, c.time[frame[:1]])["fx"][0]
    scale = np.array([fx, fx, 960.])
    deriv = np.stack([(measure(replace(c, ctrl=c.ctrl+d))-measure(replace(c, ctrl=c.ctrl-d)))/2.e-6
                      for d in np.eye(3)*1.e-6], axis=1)/scale
    if np.linalg.matrix_rank(deriv) != 3:
        return None
    result, optimum = minimax(deriv, values[:, 0])
    exact = measure(replace(c, ctrl=c.ctrl+result/scale))
    extra = {}
    if size is not None:
        # Two vertical panel ends, board top, transverse ice stripe.
        # The left null vector cancels all three first-order PTZ parameters.
        pids, stations, metres = size
        require(len(data) == 4, "size test needs four groups")
        null = np.linalg.svd(deriv, full_matrices=True)[0][:, -1]
        null /= np.linalg.norm(null, 1)
        null *= np.sign(null[np.argmax(abs(null))])
        def position(pid, st):
            path = f.paths[f.keys[pid]]
            require(path["kind"] == 8, "expected panel edge")
            v = np.asarray(path["vertices"])
            return np.array([np.interp(st, path["knots"], col) for col in v.T])
        ends = [position(pid, st) for pid, st in zip(pids, stations)]
        orientation = np.sign(ends[1][0].mean()-ends[0][0].mean())
        require(orientation != 0., "undefined panel span")
        def shift(distance, probe):
            world = xyz.copy()
            unit = distance*.01/metres
            if probe == "panel":
                for j, (s, z) in enumerate(ends):
                    moved = (s+orientation*(j-.5)*unit) % f.period
                    world[ix == j] = f.core.board_points(f.board, moved, z)
            else:
                row, axis = (2, 2) if probe == "height" else (3, 0)
                world[ix == row, axis] += unit
            return measure(c, world)
        extra["closure"] = float(null@values[:, 0])
        for name in ("panel", "height", "stripe"):
            response = float(null@(shift(.1, name)-shift(-.1, name))/.2)
            extra[name+"_px_cm"] = response
            extra[name+"_cm"] = finite(-extra["closure"]/response) if abs(response) > 1.e-7 else None
    return values, exact, dict(linear_px=finite(optimum), replay_px=finite(abs(exact).max()),
                             pan_px=finite(result[0]), tilt_px=finite(result[1]),
                             zoom_px=finite(result[2]), fx=finite(fx), **extra)


def select(e, old, b, tag, p):
    if tag in ("supported", "unverified"):
        take = (e["path"] == p) & (e["kind"] == int(tag == "supported"))
        return e, np.flatnonzero(take)
    if tag == "border":
        return b, np.flatnonzero(b["path"] == p)
    accepted = old["accepted"] | (old["reason"] == list(old["reasons"]).index("duplicate"))
    if tag == "probe":
        accepted |= old["reason"] == list(old["reasons"]).index("no_seed")
    else:
        require(tag == "track", "unknown observation source")
    return old, np.flatnonzero(accepted & (old["path"] == p))


def conflicts(job, e, old, b, specs):
    """Compare named groups wherever the same scene, mount and all readings coincide."""
    w, src, *_ = job[0][0]
    cams, f = None, None
    for spec in specs:
        if spec["mount"] != w["mount"]:
            continue
        queries = [(tag, pid) for tag in ("track", "probe", "supported") for pid in spec.get(tag, [])]
        require(len(queries) >= 4, "insufficient groups to test common PTZ")
        groups = []
        n = len(e["pts"])
        ok = np.ones(n, bool)
        for tag, pid in queries:
            v, ii = select(e, old, b, tag, pid)
            fr = v["frame"][ii]
            ok &= np.bincount(fr, minlength=n) >= spec.get("min_points", 3)
            groups.append((v, ii, fr))
        if not ok.any():
            continue
        if cams is None:
            cams, f = variants(job), field(w)
            with np.load(src/"rows.npz") as z:
                e["xyz"] = z["xyz"][e["row"]]
        for i in np.flatnonzero(ok):
            data = [{key:v[key][ii[fr == i]] for key in ("frame", "uv", "xyz", "normal")}
                    for v, ii, fr in groups]
            size = None
            if spec.get("size_test"):
                size = (spec["track"], [v["station"][ii[fr == i]] for v, ii, fr in groups[:2]], w["metres"])
            result = group_test(cams, f, data, size)
            if result is None:
                continue
            values, exact, metrics = result
            record = dict(programme=w["programme"], shot=w["shot"], group=spec["name"],
                          pts=int(e["pts"][i]), time=source_time(e["pts"][i], w["tb"]), **metrics)
            for j, (tag, pid) in enumerate(queries):
                record.update({f"p{j}":pid, f"n{j}":len(data[j]["frame"]), f"source{j}":tag,
                               f"best{j}":finite(exact[j])})
                for k, name in enumerate(NAMES):
                    record[name+str(j)] = finite(values[j, k])
            yield record

def evidence(job, e, old, b, cases, out):
    """Native adjacent exposures over the same crop, plus the central measured stations."""
    import cv2
    from .ptz_inputs import frames
    from .ptz_quality_page import original
    w, src, *_ = job[0][0]
    if not cases:
        return
    f, cams = field(w), variants(job)
    if "xyz" not in e:
        with np.load(src/"rows.npz") as z:
            e["xyz"] = z["xyz"][e["row"]]
    for t, pid, tag in cases:
        i = np.searchsorted(e["pts"], t)
        require(i < len(e["pts"]) and e["pts"][i] == t, "review PTS")
        v, ix = select(e, old, b, tag, pid)
        ii = ix[v["frame"][ix] == i]
        if tag == "track":
            ii = ii[v["accepted"][ii]]
        require(len(ii), f"missing example {t} {pid} {tag}")
        uv, xyz, normal = (v[k][ii] for k in ("uv", "xyz", "normal"))
        ref = uv[np.argsort(uv[:, 1], kind="stable")[len(uv)//2]]
        x, y = np.clip(np.rint(ref).astype(int)-[114, 70], 0, [1920-228, 1080-140])
        record = dict(programme=w["programme"], shot=w["shot"], pts=t, time=source_time(t, w["tb"]),
                      pid=pid, path=f.keys[pid], evidence=tag, points=len(ii))
        def tile(image, title):
            view = cv2.resize(image, (342, 210), interpolation=cv2.INTER_NEAREST)
            canvas = cv2.copyMakeBorder(view, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(56, 39, 20))
            cv2.putText(canvas, title, (9, 20), 0, .52, (245, 237, 213), 1, cv2.LINE_AA)
            return canvas
        xy0 = [x, y]
        def marker(canvas, point, radius, color):
            loc = tuple(np.rint((point-xy0)*1.5+[.25, 28.25]).astype(int))
            if 0 <= loc[0] < 342 and 28 <= loc[1] < 238:
                cv2.circle(canvas, loc, radius, (18, 33, 25), 3, cv2.LINE_AA)
                cv2.circle(canvas, loc, radius, color, 2, cv2.LINE_AA)
        strip = []
        times = e["pts"][max(0, i-2):i+3]
        for j, planes, _ in frames(w, times):
            patch = planes[0][y:y+140, x:x+228]
            strip.append(tile(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), f"Y    PTS {times[j]}"))
        while len(strip) < 5:
            strip.append(tile(np.zeros((140, 228, 3), np.uint8), "Outside shot"))
        source = original(w, t)[y:y+140, x:x+228]
        tiles = [tile(source, "SOURCE     "+tag)]
        for k, cam in enumerate(cams):
            q = cam.project(f.core, v["frame"][ii], xyz)
            require(not q["status"].any(), "illustration projection")
            err = np.sum((q["uv"]-uv)*normal, 1)
            record[NAMES[k]] = finite(np.median(abs(err)))
            if k == 1:
                continue
            panel = tile(source, f"{NAMES[k]}    {record[NAMES[k]]:.2f} px")
            for p, proj in zip(uv, q["uv"]):
                marker(panel, p, 6, (72, 246, 115))
                marker(panel, proj, 3, (32, 174, 254))
            tiles.append(panel)
        file = f"{w['programme']}_{w['shot']}_{t}_{pid}_{tag}.png"
        canvas = np.vstack([np.hstack(strip), np.hstack(tiles)])
        cv2.imencode(".png", canvas)[1].tofile(out/file)
        yield dict(record, image=file)


def sensitivity(rows):
    """One response at a time. Equal shot mass; report coupling of the columns."""
    results = []
    for name in sorted({r["group"] for r in rows if "closure" in r}):
        pool = [r for r in rows if r["group"] == name]
        shots = [(r["programme"], r["shot"]) for r in pool]
        weights = np.array([1./shots.count(k) for k in shots])
        weights /= weights.sum()
        keys = ("panel", "height", "stripe")
        d = np.array([[r[k+"_px_cm"] for k in keys] for r in pool])
        y = np.array([r["closure"] for r in pool])
        require(np.allclose(abs(y), [r["linear_px"] for r in pool], atol=.0001), "linear closure")
        columns = d*np.sqrt(weights[:, None])
        columns /= np.linalg.norm(columns, axis=0)
        for j, key in enumerate(keys):
            slope = d[:, j]
            step = -(weights*slope)@y/((weights*slope)@slope)
            results.append(dict(group=name, parameter=key, shots=len(set(shots)), exposures=len(pool),
                   equivalent_cm=finite(step), initial_px=finite(np.sqrt(weights@(y*y))),
                   linear_px=finite(np.sqrt(weights@(y+step*slope)**2)),
                   **{k:float(columns[:, j]@columns[:, i]) for i, k in enumerate(keys)}))
    return results

def polarity(job, e, paths):
    """Signed native luma steps across nearly upright glyph strokes; no identity rewrite."""
    from .ptz_inputs import frames
    if not paths:
        return
    w, src, *_ = job[0][0]
    use = np.flatnonzero(np.isin(e["path"], paths))
    cams, f = variants(job), field(w)
    with np.load(src/"rows.npz") as z:
        xyz = z["xyz"][e["row"][use]]
    uv = e["uv"][use]
    frame = e["frame"][use]
    sites = {"reading":uv}
    for name, cam in zip(NAMES, cams):
        q = cam.project(f.core, frame, xyz)
        require(not q["status"].any(), "polarity projection")
        sites[name] = q["uv"]
    if not len(use):
        return
    start = frame.min()
    for i, planes, _ in frames(w, e["pts"][start:frame.max()+1]):
        y = planes[0]
        for k in np.flatnonzero(frame == start+i):
            j = use[k]
            pc = int(e["pts"][frame[k]])
            row = dict(programme=w["programme"], shot=w["shot"], pts=pc, time=source_time(pc, w["tb"]),
                       pid=int(e["path"][j]), row=int(e["row"][j]), kind=int(e["kind"][j]))
            for name, xy in sites.items():
                x0, y0 = xy[k]
                x, v = np.rint(xy[k]).astype(int)
                row[name+"_x"], row[name+"_y"] = finite(x0), finite(y0)
                row[name] = None
                if 8 <= x < 1912 and 2 <= v < 1078:
                    r = y[v-2:v+3]
                    row[name] = finite(np.median(r[:, x+6:x+9])-np.median(r[:, x-8:x-5]))
            yield row
