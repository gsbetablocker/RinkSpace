"""Visual records, same-pixel attribution and complete historical replay at ice crossings."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import ptz_arc_report as arc, ptz_continuity_report as history, ptz_junctions as policy
from .ptz_audit import save_json
from .ptz_continuity_report import frame_key, tag
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, source_time
from .ptz_stripe_tracks import HALO as H, CENTRE as C, OFFSETS


def state(z, k):
    if z["accepted"][k]:
        return "reconstructed"
    s = str(z["cross_state"][k, H])
    if s == "four_arms":
        return "weak_time"
    return s


def exposure(z, a, k, h):
    p, q = 2*k, 2*k+1
    i = a["times"][p, h]
    angle = abs(a["normal"][p, h, C]@a["normal"][q, h, C])
    values = dict(delta=h-H, sample_pts=int(a["pts"][i]), angle=finite(np.degrees(np.arccos(min(angle, 1.)))),
                  fit=z["cross_state"][k, h], consistent=int(z["cross_track"][k, h]),
                  order_tests=int(z["compared"][k, h]), split=finite(z["split"][k, h]),
                  edge=finite(z["edge_error"][k, h]), band_rms=finite(z["band_rms"][k, h]),
                  other_rms=finite(z["other_rms"][k, h]), continuous=int(z["band"][k, h]))
    for name, j in (("p", p), ("q", q)):
        values[name+"_broad"] = int(z["broad"][j, h])
        values[name+"_rms"] = finite(z["rms"][j, h])
        values[name+"_width"] = finite(z["width"][j, h])
        for side, sign in (("minus", -1), ("plus", 1)):
            mask = a["outside"][j, h] & (sign*OFFSETS > 0)
            for key, data in (("projected", a), ("inside", a), ("safe", a), ("direct", z), ("support", z), ("used", z)):
                values["_".join((name, side, key))] = int((data[key][j, h] & mask).sum())
    return values


def annotate(rows, prev, cases, z, a, tables):
    require(len(rows) == len(prev) == len(z["row"]), "lost crossing records")
    for n, (v, source) in enumerate(zip(rows, prev)):
        k = z["group"][n]
        case = cases[k]
        require(int(source["row"]) == v["row"] == z["row"][n] and v["pts"] == case["pts"], "row order")
        route = "retained"
        if v["action"] == "replace":
            route = "separated" if z["accepted"][k] else "continuous"
            require(z["tracks"][n, H] and v["trace"] >= 7 and v["centre_check"] <= 1.75
                    and (z["band"][k, H] or (z["accepted"][k] and z["apart"][n, H])), "missing current read")
        v.update(cohort=case["cohort"], route=route, prior_reason=source["reason"], crossing_path=case["q"],
                 crossing=case["state"], image=case["image"], local=int(z["local"][n].sum()),
                 other_gap=finite(z["other_distance"][n, H]), centre_gap=finite(z["centre"][n, H]),
                 local_width=finite(z["near_width"][n, H]), stripe_width=case["p_width"],
                 tint=finite(z["tint"][n]), minus=z["minus"][n], plus=z["plus"][n])
        marks = []
        for h, frame in enumerate(a["times"][2*k]):
            if frame < 0:
                marks.append("/")
                continue
            code = ("T" if z["tracks"][n, h] else "B" if z["band_match"][n, h] else
                    "L" if z["local"][n, h] else ".")
            marks.append(code)
            tables["trace"].append(dict(programme=v["programme"], shot=v["shot"], row=v["row"], pts=v["pts"],
                 delta=h-H, sample_pts=int(a["pts"][frame]), state=code, corr=finite(z["correlation"][n, h]),
                 centre=finite(z["centre"][n, h]), p_gap=finite(z["stripe_distance"][n, h]),
                 q_gap=finite(z["other_distance"][n, h]), width=finite(z["near_width"][n, h])))
        v["timeline"] = "".join(marks)


def details(task, rows, cohort, tables):
    _, current, _, prev = task
    dest = current[1]
    w = current[0][0][0][0][0][0]
    z = load_file(dest/"links.npz")
    with np.load(dest/"grid.npz") as f:
        a = {k:f[k] for k in ("base", "normal", "safe", "inside", "projected", "times", "pts", "cases")}
    n = 2*len(z["cases"])
    a["outside"] = policy.outside({k:a[k][:n] for k in ("base", "normal")})
    group = z["group"]
    cases = []
    for k, (t, p, q) in enumerate(z["cases"]):
        indices = np.flatnonzero(group == k)
        src = prev[indices[0]]
        image = f'evidence/{len(tables["junctions"])+1:03d}_{t}_{p}_{q}.png'
        common = dict(programme=w["programme"], shot=w["shot"], pts=int(t), time=source_time(t, w["tb"]),
                      p=int(p), q=int(q), cohort=cohort)
        for h in np.flatnonzero(a["times"][2*k] >= 0):
            reading = exposure(z, a, k, h)
            tables["tracks"].append(dict(common, **reading))
            if h == H:
                now = reading
        projected = a["base"][2*k, H, C]
        point = z["xy"][k, H] if z["accepted"][k] else np.full(2, np.nan)
        v = dict(common, image=image, candidate=src["candidate_label"], crossing=src["crossing_label"],
                 rows=len(indices), changed=int((z["action"][indices] == "replace").sum()),
                 state=state(z, k), projected_x=finite(projected[0]), projected_y=finite(projected[1]),
                 inferred_x=finite(point[0]), inferred_y=finite(point[1]), offset=finite(np.linalg.norm(point-projected)),
                 repetitions=int(z["cross_track"][k].sum()), band_count=int(z["band"][k].sum()),
                 second_line_seen=int(not z["isolated"][k]), minus=int(z["minus_cross"][k]),
                 plus=int(z["plus_cross"][k]), **now)
        tables["junctions"].append(v)
        cases.append(v)
    annotate(rows, prev, cases, z, a, tables)
    return a, z, cases


def alarms(tables, src, focus, out):
    before = arc.alarm_keys(read_rows(src/"matched_alerts.csv"), "trial")
    labels = arc.alarm_keys(tables["matched_alerts"], "previous")
    after = arc.alarm_keys(tables["matched_alerts"], "trial")
    unique = arc.alarm_keys(tables["distinct_alerts"])
    for k in sorted((before ^ labels) | (labels ^ after)):
        tables["alarm_changes"].append(dict(programme=k[0], shot=k[1], pts=k[2], pid=k[3], evidence=k[4],
              original=int(k in before), relabelled=int(k in labels), trial=int(k in after),
              state="added" if k in after-before else "dropped" if k in before-after else "intermediate"))
    def counts(include):
        a, b, c, d = [{k for k in data if include("/".join(k[:2]))} for data in (before, labels, after, unique)]
        return dict(previous=len(a), relabelled=len(b), trial=len(c), dropped=len(a-c), added=len(c-a),
                    camera_added=len(c-b), camera_dropped=len(b-c), distinct_difference=len(c ^ d))
    hits = {k[:3] for k in after | unique}
    by_time = defaultdict(list)
    for v in tables["history"]:
        by_time[frame_key(v)].append(v)
    status = {}
    for prior in read_rows(src/"history_targets.csv"):
        k = frame_key(prior)
        seq = by_time.pop(k)
        severe = sum(v["severe"] for v in seq)
        status[k] = "alert" if k in hits else "residual" if severe else "quiet"
        tables["history_targets"].append(dict(programme=k[0], shot=k[1], pts=k[2], time=prior["time"],
                rows=len(seq), changed=sum(v["changed"] for v in seq), before=prior["after"],
                severe=severe, after=status[k]))
    require(not by_time, "missing times in historical ledger")
    for v in tables["targets"]:
        v["status"] = status[frame_key(v)]
    old = {(tag(v), int(v["row"])):v for v in read_rows(src/"pending.csv")}
    new = {(tag(v), v["row"]):v for v in tables["rows"]}
    for v in tables["history"]:
        if not v["severe"]:
            continue
        key = tag(v), v["row"]
        if key in new:
            item = new[key]
            reason = item["reason"]
            image = str(out/item["image"])
        elif key in old:
            item = old[key]
            reason, image = item["reason"], item["evidence"]
        else:
            # A previously quiet row may become severe even outside the selected subset.
            origin = Path(read(src/"bindings.json")["review"])
            item = next(r for r in read_rows(origin/"rows.csv") if (tag(r), int(r["row"])) == key)
            image = str(origin/next(r["image"] for r in read_rows(origin/"examples.csv") if frame_key(r) == frame_key(v)))
            reason = "new_severe"
        tables["pending"].append(dict(v, status=status[frame_key(v)], reason=reason, raw_u=float(item["raw_u"]),
             raw_v=float(item["raw_v"]), old=int(item["old"]), rival=int(item["rival"]), evidence=image))
    tables["pending"].sort(key=lambda v:(v["status"] != "alert", -abs(v["after"]), tag(v), v["pts"]))
    return counts(lambda _:True), counts(focus.__contains__), counts(lambda s:s not in focus)


def summarize(tables, groups, src, focus, out):
    total, primary, extra = alarms(tables, src, focus, out)
    before = read(src/"summary.json")
    rows, shots = tables["rows"], tables["shots"]
    totals = {k:sum(v[k] for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border",
              "tips", "windows", "alarm_frames", "invalid", "protected", "changed", "correlated", "refit",
              "missing_motion", "missing_x")}
    require(all(totals[k] == before[k] for k in ("frames", "intermediate", "rows", "edges", "border",
            "tips", "invalid")) and len(shots) == before["shots"] and total["previous"] == before["absolute"]["trial"]
            and totals["changed"] == sum(v["changed"] for v in tables["history"]) ==
            sum(v["action"] == "replace" for v in rows), "incomplete replay")
    def subset(seq, cases):
        return dict(**history.group_stats(seq), cases=len(cases), states=Counter(v["state"] for v in cases),
                    offset_crosses=sum(v["minus"]+v["plus"] for v in cases))
    cohorts = {}
    for label, counts in (("focus", primary), ("transfer", extra)):
        seq = [v for v in rows if v["cohort"] == label]
        cases = [v for v in tables["junctions"] if v["cohort"] == label]
        cohorts[label] = dict(**subset(seq, cases), absolute=counts,
             sampled=sum((tag(v) in focus) == (label == "focus") for v in tables["curve"]))
    names = dict(zip(arc.base.ARMS, arc.ARMS))
    metrics = {k:{names.get(label, label):v for label, v in m.items()}
               for k, m in arc.base.statistics(groups).items()}
    return dict(**totals, shots=len(shots), states=Counter(v["state"] for v in shots),
             cumulative_correlated=sum(v["cumulative_correlated"] for v in shots),
             by_shot={s:history.group_stats([v for v in rows if tag(v) == s]) for s in sorted(set(map(tag, rows)))},
             min_weight=min(v["min_weight"] for v in shots), max_rise=max(v["max_rise"] for v in shots),
             max_step=max(v["max_step"] for v in shots), regressions=Counter(v["rule"] for v in
                tables["matched_alerts"] if v["against"] == "previous"), absolute=total,
             all_inputs=subset(rows, tables["junctions"]), cohorts=cohorts,
             historical_status=Counter(v["after"] for v in tables["history_targets"]),
             remaining_severe=len(tables["pending"]), pending=Counter(v["reason"] for v in tables["pending"]),
             metrics=metrics)


def recheck_drift(task, rows):
    """Bound the image motion on an identical path grid when the local station search jumps."""
    if not rows:
        return
    from .ptz_geometry import residuals
    shot, e = arc.read_shot(task[0][0][0][0])
    arc.overlay(shot, e, load_file(task[1]/"change.npz"))
    cameras = [arc.trial(shot.c, path) for path in (task[2]["previous"]["limited"], task[1]/"limited.npz")]
    ix = np.searchsorted(e["row"], [v["row"] for v in rows])
    a = {k:v[ix] for k, v in shot.a.items()}
    a.update(uv=e["uv"][ix], row=e["row"][ix], keep=np.ones(len(ix), bool))
    local = [residuals(shot.f, a, c, init=a["s"]) for c in cameras]
    for j, v in enumerate(rows):
        require(a["row"][j] == v["row"] and e["pts"][a["frame"][j]] == v["pts"], "drift row")
        # Only unrestricted paths. A global search on a bounded material would change its meaning.
        if a["fixed"][j] or not np.isinf(a["radius"][j]):
            continue
        key = shot.f.keys[a["path"][j]]
        end = shot.f.period if shot.f.paths[key]["kind"] == 7 else 1.
        s = np.linspace(0., end, 16385)
        xyz = shot.f.at(key, s)[0]
        projections = [cam.project(shot.f.core, np.full(len(s), a["frame"][j]), xyz) for cam in cameras]
        if any(b["status"].any() for b in projections):
            continue
        u, w = [b["uv"] for b in projections]
        d = np.linalg.norm(np.stack([u, w])-a["uv"][j], axis=2)
        v.update(local_before=finite(local[0]["s"][j]), local_after=finite(local[1]["s"][j]),
                 grid_before=finite(d[0].min()), grid_after=finite(d[1].min()),
                 grid_change=finite(d[1].min()-d[0].min()), grid_size=len(s),
                 max_motion=finite(np.linalg.norm(u-w, axis=1).max()))


def collect(tasks, out):
    tables, groups, manifest = defaultdict(list), defaultdict(list), {}
    src = Path(tasks[0][2]["continuity"])
    origin = Path(read(src/"bindings.json")["review"])
    focus = set(tasks[0][2]["focus"]) or {task[1][2]["tag"] for task in tasks}
    old = {(tag(v), int(v["row"])):v["after"] for v in read_rows(src/"history.csv")}
    history_rows = defaultdict(list)
    for v in read_rows(origin/"rows.csv"):
        v["new_trial"] = old.pop((tag(v), int(v["row"])))
        history_rows[tag(v)].append(v)
    for n, task in enumerate(tasks, 1):
        current, prev = task[1], task[3]
        dest, name = current[1], current[2]["tag"]
        start = len(tables["rows"])
        drift_start = len(tables["drift"])
        arc.evaluate(current, dest, tables, groups, manifest)
        if tables["shots"][-1]["refit"]:
            recheck_drift(current, tables["drift"][drift_start:])
        rows = tables["rows"][start:]
        shot = tables["shots"][-1]
        shot["cumulative_correlated"] = shot["correlated"]
        shot["correlated"] = sum(v["duplicate"] for v in rows)
        history.historical(current, history_rows.pop(name, []), tables["history"])
        if prev:
            args = details(task, rows, "focus" if name in focus else "transfer", tables)
            gallery(out, current[0][0][0][0][0][0], rows, *args)
            manifest[name]["hashes"].update({k:digest(dest/(k+".npz")) for k in ("grid", "minus", "plus")})
        if n % 10 == 0:
            print("replayed", n, flush=True)
    require(not old and not history_rows and len(tables["rows"]) == sum(len(t[3]) for t in tasks), "lost rows")
    stats = summarize(tables, groups, src, focus, out)
    return tables, stats, manifest


def contrast(bgr):
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    value = np.clip(154.+9.*(y-cv2.GaussianBlur(y, (0, 0), 12)), 0., 255.).astype(np.uint8)
    return cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)


def panel(frame, k, a, z, rows, case):
    """An untouched crop, measured arms on enhanced ice, and two views of the original pixels."""
    mid = a["base"][2*k, H, C]
    size = np.array([800, 224])
    x, y = np.clip(np.rint(mid-size*.5).astype(int), 0, np.array(frame.shape[1::-1])-size)
    tile = frame[y:y+224, x:x+800]
    overlay = contrast(tile)
    strip = np.full((28, 800, 3), 35, np.uint8)
    text = f'{case["time"]}    PTS {case["pts"]}    {case["p"]} x {case["q"]}    {case["state"]}'
    cv2.putText(strip, text, (10, 19), 0, .49, (240, 240, 240), 1, cv2.LINE_AA)
    left, top = np.clip(np.rint(mid-[50, 25]).astype(int), [x, y], [x+700, y+174])
    def crop(image):
        return cv2.resize(image[top-y:top-y+50, left-x:left-x+100], (400, 200), interpolation=cv2.INTER_NEAREST)
    inset = crop(overlay)
    def point(uv):
        return tuple(np.rint(uv-[x, y]).astype(int))
    def zoom(uv):
        return tuple(np.rint((uv-[left, top])*4.+1.5).astype(int))
    for j, colour in ((2*k, (252, 218, 27)), (2*k+1, (0, 146, 255))):
        base = a["base"][j, H, C]
        axis = policy.tangent(a["normal"][j, H, C])
        for d in range(-360, 361, 10):
            cv2.circle(overlay, point(base+d*axis), 1, (111, 91, 92), -1, cv2.LINE_AA)
        for i in np.flatnonzero(z["support"][j, H]):
            selected = z["used"][j, H, i]
            cv2.circle(overlay, point(z["point"][j, H, i]), 3 if selected else 2,
                       colour if selected else (85, 85, 85), -1 if selected else 1, cv2.LINE_AA)
        if np.isfinite(z["rms"][j, H]):
            normal = z["normals"][j, H, 0]
            origin = base+normal*z["bias"][j, H, 0]
            direction = policy.tangent(normal)
            cv2.line(inset, zoom(origin-direction*140), zoom(origin+direction*140), colour, 1, cv2.LINE_AA)
    for i in range(C-4, C+5):
        if z["direct"][2*k, H, i]:
            shift = a["normal"][2*k, H, i]*z["breadth"][2*k, H, i]/2.
            for sign in (-1, 1):
                pt = z["point"][2*k, H, i]+sign*shift
                cv2.circle(inset, zoom(pt), 2, (255, 244, 174), -1, cv2.LINE_AA)
    for row in rows:
        xy = np.array([row["raw_u"], row["raw_v"]])
        color = (72, 244, 95) if row["action"] == "replace" else (223, 46, 242)
        cv2.circle(inset, zoom(xy), 5, color, 2, cv2.LINE_AA)
    cv2.drawMarker(overlay, point(mid), (215, 60, 205), cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
    if z["accepted"][k]:
        cv2.drawMarker(inset, zoom(z["xy"][k, H]), (34, 242, 255), cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)
    return np.vstack([strip, tile, overlay, np.hstack([crop(tile), inset])])


def gallery(out, w, rows, a, z, cases):
    wanted = np.isin(a["pts"], z["cases"][:, 0])
    seen = set()
    for i, frame in arc.pictures(w, a["pts"], wanted):
        for k in np.flatnonzero(z["cases"][:, 0] == a["pts"][i]):
            selected = [rows[j] for j in np.flatnonzero(z["group"] == k)]
            picture = panel(frame, k, a, z, selected, cases[k])
            target = out/cases[k]["image"]
            target.parent.mkdir(exist_ok=True, parents=True)
            cv2.imencode(".png", picture)[1].tofile(target)
            seen.add(k)
    require(len(seen) == len(cases), "incomplete native gallery")


LABELS = dict(missing_stripe="主线双侧不足", missing_cross="交叉线双侧不足", missing_both="两线双侧均不足",
              shallow_angle="交角太小", unstable_position="交会位置不稳", overlap="线段未分开", swapped="顺序冲突",
              weak_time="相邻曝光支持不足", reconstructed="四臂重建", stripe="改绑", off_centre="偏离实测中线",
              unstable_cross="第二条线时隐时现", unclear_edges="局部双边未通过", merged="两线重叠",
              missing_centre="原位中心不足", masked="原位被遮挡", prior_centre="早期中心不符",
              camera_disagreement="双版本几何不符", colour_or_order="颜色或顺序不足")


def page(out, tables, stats):
    data = stats["all_inputs"]
    a = stats["absolute"]
    body = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>冰面交会区域复核</title>
<style>body{max-width:960px;margin:auto;padding:1rem;background:#f3f6f7;color:#172a35;font:16px/1.6 system-ui}
a{color:#006371} nav{position:sticky;top:0;background:#f3f6f7;padding:.6rem 0;z-index:1}
input,select{font:inherit;padding:.4rem} details{background:white;margin:8px 0;border-radius:7px;padding:12px}
summary{cursor:pointer}b{color:#046c59}img{max-width:100%;display:block}section{overflow:auto}
table{font:14px monospace;white-space:nowrap;width:100%;text-align:right}td,th{padding:.3rem;border-bottom:1px solid #dde6e7}
small{color:#436471}p{margin:.5rem 0}</style><h1>冰面交会区域复核</h1>""",
        f'<p>{data["targets"]} 次曝光 · {data["cases"]} 处交会 · {data["inputs"]} 行。'
        f'从四臂重建 {data["states"]["reconstructed"]} 处。试验改绑 {data["changed"]} 行，'
        f'其中 {data["correlated"]} 行与其他观测重复。</p>',
        f'<p>绝对报警从 {a["previous"]} 到只改绑的 {a["relabelled"]}，重拟合后 {a["trial"]}。'
        f'历史记录仍有 {stats["remaining_severe"]} 行偏差至少 8 px。</p>',
        '<p><a href="drift.csv">评分跳变</a> · <a href="junctions.csv">交会</a> · <a href="rows.csv">原始行</a> · <a href="tracks.csv">各臂可见性</a> · '
        '<a href="trace.csv">逐点追踪</a> · <a href="pending.csv">剩余大偏差</a> · <a href="summary.json">统计</a></p>',
        '<p>上图为原片裁切，中图增强局部明暗。灰色虚点和紫十字为登记投影。青、橙实点分别是两条线在远段的拟合内点。'
        '底部左侧为原片放大，右侧为增强对照。细线为拟合中线，浅蓝小点为局部两侧边缘，黄叉为四臂推算的交点。'
        '绿圈改绑，紫圈保留。只确认主线时不画交点。</p>',
        '<nav><input id="search" placeholder="镜头、PTS、行号、线名"> <select id="mode">'
        '<option value="">全部</option><option value="changed">有改绑</option><option value="cross">四臂重建</option>'
        '<option value="kept">全部保留</option></select> <span id="count"></span></nav>']
    groups = defaultdict(list)
    for row in tables["rows"]:
        groups[row["image"]].append(row)
    cases = sorted(tables["junctions"], key=lambda v:(v["cohort"] != "focus", v["state"] != "reconstructed",
                   not v["changed"], tag(v), v["pts"], v["p"], v["q"]))
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    for i, v in enumerate(cases):
        flags = ("changed" if v["changed"] else "kept")+(" cross" if v["state"] == "reconstructed" else "")
        body.append(f'<details data-mode="{flags}" {"open" if not i else ""}><summary>{escape(tag(v))} · '
            f'{v["time"]} · PTS {v["pts"]} · {v["p"]} × {v["q"]} · {LABELS[v["state"]]} · '
            f'<b>改绑 {v["changed"]}/{v["rows"]}</b></summary>'
            f'<p>{escape(v["candidate"])} × {escape(v["crossing"])}　交角 {fmt(v["angle"])}°　'
            f'四臂重复 {v["repetitions"]} 次　双边连续 {v["band_count"]} 次</p>'
            f'<a href="{v["image"]}"><img loading="lazy" src="{v["image"]}" alt="原片与测量对照"></a>'
            '<section><table><tr><th>行号</th><th>判断</th><th>主线距离</th><th>交叉线距离</th><th>追踪</th>'
            '<th>旧标签</th><th>只改标签</th><th>重拟合</th></tr>')
        for row in groups[v["image"]]:
            reason = LABELS[row["reason"]]
            body.append(f'<tr><td>{row["row"]}</td><td>{reason}</td><td>{fmt(row["extrapolation"])}</td>'
               f'<td>{fmt(row["other_gap"])}</td><td>{row["timeline"]}</td><td>{fmt(row["old_previous"])}</td>'
               f'<td>{fmt(row["new_previous"])}</td><td>{fmt(row["new_trial"])}</td></tr>')
        body.append('</table></section><small>距离与有符号站位残差均为 px。追踪中间一格为当前曝光，T 为连续支持，'
                    'B 为中心符合，L 为局部可读，点号为缺证，斜线为镜外。</small></details>')
    body.append("""<script>
const searchBox=document.querySelector('#search'), mode=document.querySelector('#mode')
function filter(){
  let n=0
  for(const d of document.querySelectorAll('details')){
    d.hidden=!d.textContent.toLowerCase().includes(searchBox.value.trim().toLowerCase()) ||
             !d.dataset.mode.includes(mode.value)
    if(!d.hidden)n++
  }
  document.querySelector('#count').textContent=n+' 处'
}
searchBox.oninput=mode.onchange=filter
filter()
</script></html>""")
    (out/"index.html").write_text("\n".join(body), encoding="utf-8")


def publish(tasks, out):
    tables, stats, manifest = collect(tasks, out)
    for k, values in tables.items():
        csv_file(out/(k+".csv"), values)
    save_json(out/"summary.json", stats)
    page(out, tables, stats)
    files = ["summary.json", "index.html", *(k+".csv" for k in tables), *(v["image"] for v in tables["junctions"])]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              shots=manifest, reports={k:digest(out/k) for k in files}))
    print(stats["all_inputs"], stats["absolute"], flush=True)
