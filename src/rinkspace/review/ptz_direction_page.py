"""Inspection of per-step influences and same-pixel direction trials."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from .ptz_audit import save_json
from .ptz_direction_report import NAMES
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, read, require
from .ptz_quality_page import original
from .ptz_quality_replay import changes, trial
from .ptz_report import csv_file
from .ptz_revision_page import large_losses, load_file
from .ptz_signals import finite, grouped, source_time


def panel(w, pts, center, xy, label, observed=None):
    """Keep a clean native crop and use identical pixel extents for all arms."""
    image = original(w, int(pts))
    x, y = np.clip(np.rint(center).astype(int)-[78, 46], 0, [1920-156, 1080-92])
    crop = cv2.resize(image[y:y+92, x:x+156], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    tiles = [crop.copy() for _ in range(4)]
    def mark(j, xy, color, size):
        q = tuple(np.rint(2*(xy-[x, y])+.5).astype(int))
        cv2.circle(tiles[j], q, size, (12, 28, 34), 3, cv2.LINE_AA)
        cv2.circle(tiles[j], q, size, color, 2, cv2.LINE_AA)
    for j in range(3):
        if observed is not None:
            mark(j+1, observed, (61, 249, 115), 7)
        mark(j+1, xy[:, j], (26, 185, 255), 3)
    canvas = cv2.copyMakeBorder(np.hstack(tiles), 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(45, 33, 26))
    def caption(x, y, text, col):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .52, col, 1, cv2.LINE_AA)
    caption(8, 19, f"{w['programme']}  {w['shot']}   {source_time(pts, w['tb'])}  PTS {pts}    {label}",
            (248, 248, 248))
    for j, name in enumerate(("SOURCE   2x", "REGISTERED", "BASELINE REFIT", "EDGE REFIT")):
        caption(8+j*crop.shape[1], 42, name, (235, 216, 158))
    return canvas


def sequence(item, e, z, row, title):
    """Adjacent exposures project the same physical anchor, with no fabricated measurement."""
    task, dest, *_ = item
    w, src, _, d, *_ = task
    j = np.searchsorted(e["row"], row)
    require(e["row"][j] == row and e["kind"][j] == 1, "source point")
    frame = e["frame"][j]
    with np.load(src/"rows.npz") as base:
        xyz = base["xyz"][row]
    c = cameras(w)[0]
    cams = (c, trial(c, d/"revised.npz"), trial(c, dest/"edges.npz"))
    f = field(w)
    panels = []
    for k in range(max(0, frame-1), min(len(c.pts), frame+2)):
        projected = [cam.project(f.core, [k], xyz[None]) for cam in cams]
        if any(q["status"][0] for q in projected):
            continue
        xy = np.stack([q["uv"][0] for q in projected], axis=1)
        if k == frame:
            require(np.allclose(xy, z["anchor_uv"][j, :, :3], rtol=0, atol=.001), "figure projection")
        observed = e["uv"][j] if k == frame else None
        caption = f"{title}   #{row}" if k == frame else "same 3D anchor / model only"
        panels.append(panel(w, c.pts[k], xy[:, 0], xy, caption, observed))
    return np.vstack(panels)


def summary(chunks):
    a = np.vstack(chunks)
    ok = np.isfinite(a).all(1)
    v = np.abs(a[ok])
    record = dict(count=len(a), missing=int((~ok).sum()))
    if len(v):
        for j, name in enumerate(NAMES):
            record[name] = dict(zip(("p50", "p95", "p99"), map(finite, np.percentile(v[:, j], [50, 95, 99]))))
            for b in (0, 1):
                delta = v[:, j]-v[:, b]
                record[name][NAMES[b]] = dict(worse=int((delta >= 4).sum()), better=int((delta <= -4).sum()))
    return record


def ledger(item, e, z, tracks, labels, key, tables):
    task, dest, _, cases = item
    if not cases:
        return
    t = load_file(dest/"trace.npz")
    require(np.array_equal(t["pts"], e["pts"]), "trace clock")
    horizontal = abs(t["normal"][:, 0]) >= .85
    for case in cases:
        pts, pid = int(case["pts"]), int(case["pid"])
        k = np.searchsorted(e["pts"], pts)
        info = dict(**key, pts=pts, time=case["time"], pid=pid, label=case["label"], row=int(case["row"]))
        ctrl = (e["frame"] == k) & (e["path"] == pid) & (e["kind"] == 1)
        med = np.median(abs(z["anchor_err"][ctrl]), axis=0)
        require(np.allclose(med[:2], [float(case["registered"]), float(case["revised"])], atol=.0001),
                "changed historical control")
        use = (t["frame"] == k) & (t["path"] == pid) & (t["kind"] == 1) & horizontal
        nearby = abs(t["frame"]-k) <= 10
        extra = ((abs(tracks["frame"]-k) <= 10) & (tracks["path"] == pid) & tracks["accepted"])
        status = dict(**info, rows=int(ctrl.sum()), horizontal=int(use.sum()),
                      extra_frames=len(np.unique(tracks["frame"][extra])),
                      **{name:finite(v) for name, v in zip(NAMES, med)})
        for j, (state, totals) in enumerate(zip(t["states"], t["totals"])):
            tables["iterations"].append(dict(**info, step=j, accepted=int(totals[0]), data=totals[1],
                  prior=totals[2], objective=totals[3],
                  horizontal_median=finite(np.median(abs(state[use, 0]))) if use.any() else None,
                  horizontal_cost=finite(state[use, 1].sum()),
                  irls=finite(np.median(state[use, 2])) if use.any() else None))
        status.update(irls_start=tables["iterations"][-len(t["states"])]["irls"],
                      irls_end=tables["iterations"][-1]["irls"])
        tables["cases"].append(status)
        categories = dict(verified_x=horizontal & (t["kind"] == 1), auxiliary_x=horizontal & (t["kind"] == 5),
                          other_x=horizontal & ~np.isin(t["kind"], (1, 5)), other_directions=~horizontal)
        for category, mask in categories.items():
            keep = nearby & mask
            for path in [None, *np.unique(t["path"][keep])]:
                sub = keep if path is None else keep & (t["path"] == path)
                values = t["states"][:, sub, 1].sum(1)
                tables["costs"].append(dict(**info, group=category, path="total" if path is None else path,
                      material="total" if path is None else labels[path][1], count=int(sub.sum()),
                      exposures=len(np.unique(t["frame"][sub])), start=finite(values[0]), end=finite(values[-1]),
                      change=finite(values[-1]-values[0])))


def extra_alerts(w, a, z, labels, tables, shot):
    """Also score historic cameras on the new population, separate from the original comparison."""
    ids = np.flatnonzero(a["accepted"])
    e = dict(row=ids, frame=a["frame"][ids], path=a["path"][ids], uv=a["uv"][ids],
             pts=a["pts"], kind=np.ones(len(ids), np.int8))
    for j, name in enumerate(NAMES[1:], 1):
        for b in range(min(j, 2)):
            key = dict(programme=w["programme"], shot=w["shot"], against=NAMES[b], candidate=name)
            err = z["track"][:, [0, b, j]]
            hits = list(large_losses(dict(e, anchor_err=err), labels, 1, 2))
            series = list(changes(e["frame"], e["path"], e["uv"], abs(err[:, 1:]), labels, e["pts"], w, name))
            shot["extra_"+name+"_runs_vs_"+NAMES[b]] = len(series)
            shot["extra_"+name+"_spikes_vs_"+NAMES[b]] = len(hits)
            for r in hits:
                r.pop("registered")
                tables["extra_spikes"].append(dict(**key, track_index=r.pop("row"), before=r.pop("reference"),
                         after=r.pop("revised"), time=source_time(r["pts"], w["tb"]), **r))
            tables["extra_runs"].extend(dict(**r, against=NAMES[b]) for r in series)


def extra_pictures(items, tables, out):
    lookup = {(t[0][0]["programme"], t[0][0]["shot"]):t for t in items}
    older = [v for v in tables["extra_spikes"] if v["candidate"] == "baseline"]
    remain = [v for v in tables["extra_spikes"]+tables["extra_runs"]
              if v["candidate"] == "edges" and v["against"] == "registered"]
    if older:
        remain.append(max(older, key=lambda r:r["median_delta"]))
    examples = []
    seen = set()
    for r in remain:
        key = r["programme"], r["shot"]
        item = lookup[key]
        t, pid = int(r["pts"]), int(r["pid"])
        if (key, t, pid) in seen:
            continue
        seen.add((key, t, pid))
        a = load_file(item[1]/"tracks.npz")
        picture = edge_example(item, a, t, pid, r["label"])
        if picture is not None:
            name = f"coverage_{key[0]}_{key[1]}_{t}_{pid}.png"
            cv2.imencode(".png", picture)[1].tofile(out/name)
            title = "　".join([*key, r["time"], r["label"]])
            examples.append((title, name, "extra"))
    return examples


def report_shot(item, out, groups, tables, figures):
    task, dest, meta, cases = item
    w, src, _, d, *_ = task
    labels = read(src/"paths.json")
    e = load_file(d/"evaluation.npz")
    z = load_file(dest/"comparison.npz")
    tracks = load_file(dest/"tracks.npz")
    key = dict(programme=w["programme"], shot=w["shot"])
    require(z["names"].tolist() == list(NAMES) and np.array_equal(z["row"], e["row"]) and
            np.array_equal(z["pts"], e["pts"]), "case replay mismatch")
    pts, frame, path, kind = (e[k] for k in ("pts", "frame", "path", "kind"))
    err = abs(z["errors"])
    ok = kind == 1
    x = abs(e["normal"][:, 0]) >= .85
    sel = tracks["accepted"]
    linked = tracks["next_id"] >= 0
    shot = dict(**key, frames=len(pts), original=len(frame), added=int(sel.sum()), pairs=int(linked.sum()),
                supported=int(ok.sum()), horizontal=int((ok & x).sum()), invalid=int(z["invalid"].sum()),
                lost=int((~np.isfinite(err)).sum()))
    for name, take in (("supported", ok), ("horizontal", ok & x), ("other_directions", ok & ~x),
                       ("near", ok & e["near"]), ("far", ok & ~e["near"]), ("fixed", kind == 2),
                       ("rim", kind == 3), ("rebound", kind == 4)):
        groups[name].append(err[take])
    for k in ("track", "relative", "flow", "speed", "acc", "midpoint", "tip"):
        groups[k].append(z[k])
    groups["anchored"].append(z["anchor_err"][ok])
    for j, name in enumerate(NAMES):
        if j >= 2:
            fit = read(dest/(name+".json"))
            shot[name+"_reason"] = fit["reason"]
            shot[name+"_steps"] = fit["steps"]
        if j == 0:
            continue
        for b in range(min(j, 2)):
            run = list(changes(frame[ok], path[ok], e["uv"][ok], err[ok][:, [b, j]], labels, pts, w, name))
            spike = list(large_losses(dict(e, anchor_err=z["anchor_err"][:, [0, b, j]]), labels, 1, 2))
            shot[name+"_runs_vs_"+NAMES[b]] = len(run)
            shot[name+"_spikes_vs_"+NAMES[b]] = len(spike)
            for r in run:
                tables["runs"].append(dict(**r, against=NAMES[b]))
                if j == 2:
                    ii = np.flatnonzero(ok & (path == r["pid"]) & (frame == np.searchsorted(pts, r["pts"])))
                    ix = ii[np.argsort(err[ii, j]-err[ii, b])[len(ii)//2]]
                    title = r["label"]+"   /  vs "+NAMES[b]
                    figures.append((item, int(e["row"][ix]), title, int(pts[frame[ix]]), r["pid"],
                                    "conflict" if b else "run"))
            for r in spike:
                r.pop("registered")
                tables["spikes"].append(dict(**key, candidate=name, against=NAMES[b],
                      time=source_time(r["pts"], w["tb"]), before=r.pop("reference"), after=r.pop("revised"), **r))
    ledger(item, e, z, tracks, labels, key, tables)
    extra_alerts(w, tracks, z, labels, tables, shot)
    for r in cases:
        figures.append((item, int(r["row"]), r["label"], int(r["pts"]), int(r["pid"]), "alarm"))
    times = len(pts)
    counts = [np.bincount(q, minlength=times) for q in
              (frame, frame[ok], frame[ok & x], tracks["frame"][sel], tracks["frame"][linked])]
    medians = {}
    for j, name in enumerate(NAMES):
        for k, subset in (("all", ok), ("x", ok & x)):
            medians[name+"_"+k] = grouped(frame[subset], err[subset, j], times)[0]
        medians[name+"_links"] = grouped(tracks["frame"][linked], abs(z["relative"][:, j]), times)[0]
        medians[name+"_motion"] = z["speed"][:, j]
        medians[name+"_midpoint"] = z["midpoint"][:, j]
    for k, t in enumerate(pts):
        tables["frames"].append(dict(**key, pts=t, time=source_time(t, w["tb"]), rows=counts[0][k],
            supported=counts[1][k], horizontal=counts[2][k], added=counts[3][k], links=counts[4][k],
            **{name:finite(q[k]) for name, q in medians.items()}))
    shot.update(extra_exposures=int((counts[3] > 0).sum()), paired_exposures=int((counts[4] > 0).sum()))
    for j, r in enumerate(tracks["reasons"]):
        shot[str(r)+"_points"] = int((tracks["reason"] == j).sum())
    if cases:
        trace = load_file(dest/"trace.npz")
        shot.update(max_cost_error=trace["max_cost_error"].item(), max_ctrl_error=trace["max_ctrl_error"].item())
    tables["shots"].append(shot)
    return dict(directory=str(dest), revision=meta, source_time_base=w["tb"],
                hashes={k:digest(dest/(k+".npz")) for k in
                        ["tracks", "comparison", *NAMES[2:]]+(["trace"] if cases else [])})


def pictures(figures, out):
    pictures = []
    for item, row, title, pts, pid, group in sorted(figures, key=lambda v:v[-1]):
        task, dest, *_ = item
        w, src, _, d, *_ = task
        e = load_file(d/"evaluation.npz")
        z = load_file(dest/"comparison.npz")
        k = np.searchsorted(e["pts"], pts)
        j = np.searchsorted(e["row"], row)
        require(e["frame"][j] == k and e["path"][j] == pid, "figure identity")
        if group == "run":
            crop = panel(w, pts, e["uv"][j], z["anchor_uv"][j, :, :3], title, e["uv"][j])
        else:
            crop = sequence(item, e, z, row, title)
        prefix = f"{w['programme']}_{w['shot']}_{pts}_{pid}"
        caption = f"{w['programme']}　{w['shot']}　{source_time(pts, w['tb'])}　{title}"
        name = group+"_"+prefix+".png"
        cv2.imencode(".png", crop)[1].tofile(out/name)
        pictures.append((caption, name, group))
        if group == "run":
            continue
        a = load_file(dest/"tracks.npz")
        if group == "conflict":
            i = np.flatnonzero(abs(a["frame"][a["accepted"]]-k) <= 2)
            if not len(i):
                continue
            trial = z["track"][i]
            best = i[np.argmax(abs(trial[:, 1])-abs(trial[:, 2]))]
            pid = a["path"][a["accepted"]][best]
        label = read(src/"paths.json")[pid][1]
        extra = edge_example(item, a, pts, pid, label)
        if extra is not None:
            name = "extra_"+group+"_"+prefix+".png"
            cv2.imencode(".png", extra)[1].tofile(out/name)
            pictures.append((caption+" 附近新增读边　"+label, name, group))
    return pictures


def page(out, s, cases, figures):
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>横向约束与原片运动核查</title>
<style>body{font:16px/1.7 system-ui;color:#162d37;background:#f3f4f0;max-width:1248px;margin:auto;padding:3vw}
nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#046058}img{width:100%;margin:6px 0 21px}
section{overflow:auto}table{border-collapse:collapse;text-align:right;background:white;font-variant-numeric:tabular-nums}
td,th{padding:7px 14px;border-bottom:1px solid #d6dfdf;white-space:nowrap}td:first-child,th:first-child{text-align:left}
small{color:#526873}p{max-width:94ch}h2{margin-top:2em}</style>
<small>RinkSpace　/　PTZ</small><h1>横向约束与原片运动核查</h1>""",
        f"<p>{s['shots']} 个镜头，{s['frames']:,} 次曝光，原包有效行 {s['original']:,}。"
        f"在 {s['extra_exposures']:,} 次曝光补入 {s['added']:,} 条实测边缘，"
        f"在相邻曝光核对同一三维位置 {s['pairs']:,} 次。</p>",
        "<p>基线取上一阶段修订包重拟合。补边组只增加连续原片观测。极值组只降低横向过渡宽于 6 px 的"
        "辅助圆环极值点的残差系数。组合组同时采用两项修改。登记相机、共同场地和现有原始行保留原样。</p>",
        f"<p>相对登记版，原支持点上基线与补边组的单帧大偏差分别为 {s['baseline_spikes_vs_registered']} 和 "
        f"{s['edges_spikes_vs_registered']} 次，持续退化分别为 {s['baseline_runs_vs_registered']} 和 "
        f"{s['edges_runs_vs_registered']} 段。补边组相对基线出现 {s['edges_runs_vs_baseline']} 段持续退化。"
        f"共 {s['stalled']} 次新求解因代价改善趋缓停下，未达到收敛标准。</p>"]
    parts.append(f"<p>另用新增观测比较，基线和补边组相对登记相机的单帧大偏差分别为 "
                 f"{s['extra_baseline_spikes_vs_registered']} 和 {s['extra_edges_spikes_vs_registered']} 次，"
                 f"持续退化分别为 {s['extra_baseline_runs_vs_registered']} 和 {s['extra_edges_runs_vs_registered']} 段。"
                 "按路径和曝光计数。同一边连续报警会重复计数。新增观测直接参与补边组拟合，原支持点分开统计。</p>")
    links = dict(cases="原报警位置", iterations="逐步代价", costs="邻近曝光贡献", shots="逐镜头",
                 frames="逐曝光", spikes="单帧大偏差", runs="持续退化", extra_spikes="新增点单帧", extra_runs="新增点持续")
    parts.append('<nav>'+"".join(f'<a href="{k}.csv">{v}</a>' for k, v in links.items())+
                 '<a href="summary.json">全部指标</a><a href="manifest.json">文件清单</a></nav>')
    headers = "<th>登记</th><th>基线</th><th>补边</th><th>极值</th><th>组合</th>"
    if cases:
        parts.append("<h2>原有报警位置</h2><p>按相同路径和相同三维位置列出绝对法向误差中位数，单位 px。"
                     "末列是原重拟合中横向敏感点的 Huber 迭代权重中位数，1 表示未折减。</p>"
                     "<section><table><tr><th>镜头与原片时间</th>"+headers+"<th>起点 → 终点</th></tr>")
        for r in cases:
            title = escape(f"{r['programme']}　{r['shot']}　{r['time']}")
            parts.append(f"<tr><td>{title}</td>"+"".join(f"<td>{r[n]:.2f}</td>" for n in NAMES)+
                         f"<td>{r['irls_start']} → {r['irls_end']}</td></tr>")
        parts.append("</table></section>")
    parts.append("<h2>全量中位数 / 95 分位</h2><p>单位为像素，运动按相邻曝光计算。新增读边也参与了拟合。"
                 "帧间中点只检查模型。空值不纳入分位数，缺测数见全部指标。</p>"
                 "<section><table><tr><th>测量范围</th><th>可比较</th>"+headers+"</tr>")
    for group, label in (("supported", "原片支持曲线"), ("horizontal", "其中横向敏感点"),
                         ("other_directions", "其余方向"), ("fixed", "固定点"), ("rim", "修订圆环"),
                         ("rebound", "改绑圆环"), ("track", "新增边缘"), ("relative", "同一位置的帧间变化"),
                         ("flow", "横向光流及法向光流"), ("speed", "区域运动残差"), ("midpoint", "模型中点偏离")):
        m = s["metrics"][group]
        n = m["count"]-m["missing"]
        if n:
            parts.append(f"<tr><td>{label}</td><td>{n:,}</td>"+
                         "".join(f"<td>{m[q]['p50']:.3f} / {m[q]['p95']:.3f}</td>" for q in NAMES)+"</tr>")
    parts.append('</table></section><h2>原片与投影</h2><p>左至右为原片、登记相机、基线、补边。绿色为空间位置对应的'
                 '原画读数，黄色为同一三维位置的投影。相邻帧仅投影时不画绿圈。点图可查看原始大小。</p>')
    last = None
    for title, name, group in figures:
        if last != group:
            label = dict(alarm="原单帧报警与补测", conflict="相对基线新出现的持续退化", run="相对登记版的持续退化峰值",
                         extra="新增点上的补边后报警和基线最大偏差")
            parts.append(f"<h3>{label[group]}</h3>")
            last = group
        parts.append(f'<div>{escape(title)}</div><a href="{name}"><img src="{name}" loading="lazy" '
                     f'alt="{escape(title)}"></a>')
    (out/"index.html").write_text("\n".join(parts)+"</html>", encoding="utf-8")


def publish(tasks, out):
    tables = {k:[] for k in ("shots", "frames", "spikes", "runs", "costs", "iterations", "cases",
                             "extra_runs", "extra_spikes")}
    groups, figures, shots = defaultdict(list), [], {}
    for item in tasks:
        d = item[1]
        shots[d.relative_to(out).as_posix()] = report_shot(item, out, groups, tables, figures)
    metrics = {k:summary(values) for k, values in groups.items()}
    for k, rows in tables.items():
        csv_file(out/(k+".csv"), rows)
    counts = {k:sum(r[k] for r in tables["shots"]) for k in tables["shots"][0] if k in
              ("frames", "added", "original", "pairs", "extra_exposures", "paired_exposures", "invalid", "lost")
              or "_vs_" in k}
    stops = {n:Counter(r[n+"_reason"] for r in tables["shots"]) for n in NAMES[2:]}
    s = dict(**counts, shots=len(tasks), metrics=metrics, stops=stops,
             stalled=sum(v.get("cost_progress_stagnation_without_convergence", 0) for v in stops.values()))
    save_json(out/"summary.json", s)
    crops = pictures(figures, out)+extra_pictures(tasks, tables, out)
    page(out, s, tables["cases"], crops)
    files = [k+".csv" for k in tables]+[name for _, name, _ in crops]+["summary.json", "index.html"]
    save_json(out/"manifest.json", dict(shots=shots, code=digest(Path(__file__)),
              reports={name:digest(out/name) for name in files}))


def edge_example(item, a, t, pid, label):
    """For the exposure nearest t with an added measurement on this path, follow its physical station."""
    task, dest, *_ = item
    w, _, _, d, *_ = task
    frame = np.searchsorted(a["pts"], t)
    ii = np.flatnonzero((a["path"] == pid) & a["accepted"] & (abs(a["frame"]-frame) <= 10))
    if not len(ii):
        return None
    order = np.lexsort((abs(a["uv"][ii, 1]-540), abs(a["frame"][ii]-frame)))
    i = ii[order[0]]
    c = cameras(w)[0]
    cams = [c, trial(c, d/"revised.npz"), trial(c, dest/"edges.npz")]
    f = field(w)
    ids = np.flatnonzero((a["run"] == a["run"][i]) & (a["track"] == a["track"][i]) &
                         (abs(a["frame"]-a["frame"][i]) <= 1) & a["accepted"])
    panels = []
    for j in ids:
        k = a["frame"][j]
        xy = np.stack([cam.project(f.core, [k], a["xyz"][j:j+1])["uv"][0] for cam in cams], axis=1)
        panels.append(panel(w, c.pts[k], a["uv"][j], xy, label+"  /  new measurement", a["uv"][j]))
    return np.vstack(panels)
