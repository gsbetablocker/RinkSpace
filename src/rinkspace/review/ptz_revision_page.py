"""Publish the local source crops and tables for one matched revision experiment."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path

import cv2
import numpy as np

from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, read, require
from .ptz_quality_page import original
from .ptz_quality_replay import changes, trial
from .ptz_report import csv_file
from .ptz_revision_report import KINDS, NAMES
from .ptz_signals import finite, grouped, source_time


def load_file(path):
    with np.load(path) as a:
        return {k:a[k] for k in a.files}


def panel(w, e, c, rows, title):
    """Original, old/new observations, then three projections of identical world points."""
    ix = np.searchsorted(e["row"], rows)
    require(len(ix) and np.array_equal(e["row"][ix], rows) and np.ptp(e["frame"][ix]) == 0,
            "visual case row mismatch")
    pts = e["pts"][e["frame"][ix[0]]]
    image = original(w, pts)
    uv = e["uv"][ix]
    center = np.median(uv, axis=0)
    size = np.array([142, 100])
    x, y = np.clip(np.rint(center).astype(int)-size//2, 0, [1920, 1080]-size)
    crop = cv2.resize(image[y:y+size[1], x:x+size[0]], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    panels = [crop.copy() for _ in range(5)]
    edits = {r:i for i, r in enumerate(c["row"])}
    def mark(index, point, colour, radius=4):
        pos = tuple(np.rint((point-[x, y])*2+.5).astype(int))
        cv2.circle(panels[index], pos, radius, (22, 24, 28), 3, cv2.LINE_AA)
        cv2.circle(panels[index], pos, radius, colour, 2, cv2.LINE_AA)
    for j in ix:
        i = edits.get(e["row"][j])
        if i is not None:
            mark(1, c["old_uv"][i], (255, 230, 0))
        if e["kind"][j] in (1, 3, 4):
            mark(1, e["uv"][j], (62, 255, 75))
        for arm in range(3):
            mark(arm+2, e["anchor_uv"][j, :, arm], (0, 190, 255))
    strip = np.hstack(panels)
    canvas = cv2.copyMakeBorder(strip, 50, 0, 0, 0, cv2.BORDER_CONSTANT, value=(37, 28, 22))
    def put(text, pos, color):
        cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    put(f"{w['programme']}  {w['shot']}   {source_time(pts, w['tb'])}   PTS {pts}   {title}   " +
        " ".join("#"+str(j) for j in rows[:6]), (9, 18), (255, 255, 255))
    for j, text in enumerate(("01  SOURCE   2x", "02  OBSERVATIONS", "03  REGISTERED", "04  ORIGINAL REFIT",
                              "05  REVISED REFIT")):
        put(text, (crop.shape[1]*j+9, 41), (222, 215, 170))
    return canvas


def burst(task, e, c, row, title):
    """Follow the exact same 3-D anchor through adjacent native exposures."""
    w, src, _, dest, *_ = task
    j = np.searchsorted(e["row"], row)
    require(e["kind"][j] == 1 and e["row"][j] == row, "spike anchor")
    frame = e["frame"][j]
    with np.load(src/"rows.npz") as a:
        world = a["xyz"][row]
    cam = cameras(w)[0]
    cams = [cam]+[trial(cam, dest/(k+".npz")) for k in NAMES[1:]]
    f = field(w)
    sequence = []
    for k in range(max(0, frame-1), min(len(cam.pts), frame+2)):
        if k == frame:
            sequence.append(panel(w, e, c, [row], title))
            continue
        projections = [camera.project(f.core, np.array([k]), world[None]) for camera in cams]
        if any(q["status"].any() for q in projections):
            continue
        xy = np.stack([q["uv"] for q in projections], axis=-1)
        sample = dict(row=np.array([row]), frame=np.array([k]), pts=e["pts"], anchor_uv=xy,
                      uv=xy[:, :, 0], kind=np.zeros(1, int))
        sequence.append(panel(w, sample, dict(row=[]), [row], "same 3D point / projection only"))
    return np.vstack(sequence)


def gallery_image(task, e, c, rows, title):
    if title.startswith(("revised 8px", "edit 8px")):
        return burst(task, e, c, rows[0], title)
    uv = e["uv"][np.searchsorted(e["row"], rows)]
    if np.any(np.ptp(uv, axis=0) > [128, 85]):
        return np.vstack([panel(task[0], e, c, [r], title) for r in rows])
    return panel(task[0], e, c, rows, title)


def stats(values):
    x = np.asarray(values).reshape(-1, 3)
    ok = np.isfinite(x).all(1)
    v = np.abs(x[ok])
    result = dict(count=len(x), missing=int((~ok).sum()))
    if len(v):
        for k, q in enumerate(NAMES):
            result[q+"_p50"], result[q+"_p95"] = map(finite, np.percentile(v[:, k], [50, 95]))
        for i, j, kind in ((1, 2, "edit"), (0, 1, "reference"), (0, 2, "revised")):
            diff = v[:, j]-v[:, i]
            for threshold in (1, 4):
                result[f"{kind}_worse_{threshold}"] = int((diff >= threshold).sum())
                result[f"{kind}_better_{threshold}"] = int((diff <= -threshold).sum())
    return result


def side_summary(values):
    result = {}
    for label, chunks in values.items():
        a = np.vstack(chunks)
        ok = np.isfinite(a).all(1)
        distances = abs(a[ok])
        row = dict(total=len(a), checked=int(ok.sum()))
        if len(distances):
            for k, key in enumerate(("old", "new")):
                row[key+"_p50"], row[key+"_p95"] = map(finite, np.percentile(distances[:, k], [50, 95]))
            row["over_2"] = int((distances[:, 1] > 2).sum())
        result[label] = row
    return result


def indexes(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            groups[r["programme"], r["shot"]].append(r)
    return groups


def direction_support(e, labels):
    """Count distinct visible paths sensitive to horizontal or vertical image motion."""
    frame, path, pts = e["frame"], e["path"], e["pts"]
    result = {}
    for k, axis in enumerate(("x", "y")):
        use = (e["kind"] == 1) & (abs(e["normal"][:, k]) >= .85)
        keys = frame[use].astype(np.int64)*len(labels)+path[use]
        result[axis+"_support"] = np.bincount(frame[use], minlength=len(pts))
        result[axis+"_paths"] = np.bincount(np.unique(keys)//len(labels), minlength=len(pts))
    return result


def large_losses(e, labels, first, last):
    """Same station and normal as the registered camera, even across a projection minimum switch."""
    errors = abs(e["anchor_err"])
    change = errors[:, last]-errors[:, first]
    ok = (e["kind"] == 1) & np.isfinite(change)
    worsening = ok & (change >= 8.)
    group = e["frame"].astype(np.int64)*len(labels)+e["path"]
    unique, size = np.unique(group[worsening], return_counts=True)
    ids = np.flatnonzero(ok & np.isin(group, unique[size >= 3]))
    ordered = ids[np.argsort(group[ids], kind="stable")]
    for ii in np.split(ordered, np.flatnonzero(np.diff(group[ordered]))+1):
        jj = ii[worsening[ii]]
        if len(jj) < 3 or len(jj) < .65*len(ii) or np.ptp(e["uv"][jj], axis=0).max() < 30:
            continue
        j = jj[np.argsort(change[jj])[len(jj)//2]]
        yield dict(pid=int(e["path"][j]), label=labels[e["path"][j]][1], pts=int(e["pts"][e["frame"][j]]),
                   row=int(e["row"][j]), rows=len(ii), flagged=len(jj), median_delta=finite(np.median(change[ii])),
                   **{name:finite(np.median(errors[ii, i])) for i, name in enumerate(NAMES)})


def audit_shot(task, e, c, tables, groups, side, checks, widths, gallery):
    w, src, _, d, *_ = task
    key = dict(programme=w["programme"], shot=w["shot"])
    pts, frame, row, pid, uv, kind = (e[k] for k in ("pts", "frame", "row", "path", "uv", "kind"))
    labels = read(src/"paths.json")
    require(e["names"].tolist() == list(NAMES) and e["kinds"].tolist() == list(KINDS), "replay order")
    error, anchor = abs(e["errors"]), abs(e["anchor_err"])
    move = np.linalg.norm(e["anchor_uv"][:, :, 2]-e["anchor_uv"][:, :, 1], axis=1)
    support = kind == 1
    directions = direction_support(e, labels)
    info = read(d/"repair.json")
    shot = dict(**key, frames=len(pts), rows=len(row), no_rows=int((np.bincount(frame, minlength=len(pts)) == 0).sum()),
                invalid=int(e["invalid"].sum()), **{k:info[k] for k in ("rim", "rebound", "refused")})
    for name in NAMES[1:]:
        v = read(d/(name+".json"))
        shot.update({name+"_"+k:v[k] for k in ("steps", "accepted", "reason", "initial", "final")})
    shot["max_motion_from_edit"] = finite(move[support].max()) if support.any() else None
    shot.update(stats(error[support]))
    for k, name in enumerate(KINDS):
        groups[name].append(error[kind == k])
    for k in ("speed", "midpoint", "acc", "tip", "span"):
        groups[k].append(e[k].reshape(-1, 3))
    groups["anchored"].append(anchor[support])
    for label, mask in (("near", e["near"]), ("far", ~e["near"])):
        groups[label].append(error[support & mask])

    for name, test, i, j in (("edit", error, 1, 2), ("edit_anchor", anchor, 1, 2),
                             ("reference", error, 0, 1), ("revised", error, 0, 2)):
        events = list(changes(frame[support], pid[support], uv[support], test[support][:, [i, j]],
                              labels, pts, w, name))
        tables["regressions"].extend(events)
        shot[name+"_runs"] = len(events)
        for r in events:
            if name not in ("edit", "revised"):
                continue
            ii = np.flatnonzero(support & (pid == r["pid"]) & (frame == np.searchsorted(pts, r["pts"])))
            j0 = ii[np.argsort(test[ii, j]-test[ii, i])[len(ii)//2]]
            gallery.append((task, [row[j0]], name+" / "+r["label"]))
    for name, i, j in (("edit", 1, 2), ("reference", 0, 1), ("revised", 0, 2)):
        alerts = list(large_losses(e, labels, i, j))
        shot[name+"_spikes"] = len(alerts)
        for r in alerts:
            index = np.searchsorted(pts, r["pts"])
            tables["spikes"].append(dict(**key, candidate=name, time=source_time(r["pts"], w["tb"]), **r,
                 supported=int((support & (frame == index)).sum()), **{k:v[index] for k, v in directions.items()}))
            if name != "reference":
                gallery.append((task, [r["row"]], name+" 8px / "+r["label"]))
    tables["shots"].append(shot)
    for j in np.flatnonzero(support & (abs(error[:, 2]-error[:, 1]) >= 4)):
        tables["jumps"].append(dict(**key, row=row[j], pts=pts[frame[j]], time=source_time(pts[frame[j]], w["tb"]),
              label=labels[pid[j]][1], sliding_delta=finite(error[j, 2]-error[j, 1]),
              anchored_delta=finite(anchor[j, 2]-anchor[j, 1]), station_motion=finite(move[j])))
        gallery.append((task, [row[j]], "sliding / "+labels[pid[j]][1]))

    counts = np.bincount(frame, minlength=len(pts))
    changed = np.bincount(frame[kind >= 3], minlength=len(pts))
    medians = {}
    for a, name in enumerate(NAMES):
        m, n = grouped(frame[support], error[support, a], len(pts))
        medians[name] = m
        for k in ("speed", "acc", "midpoint"):
            medians[name+"_"+k] = e[k][:, a]
    medians["same_station_motion"] = grouped(frame[support], move[support], len(pts))[0]
    for k, axis in enumerate(("x", "y")):
        delta = e["anchor_uv"][support, k, 2]-e["anchor_uv"][support, k, 0]
        medians["revised_d"+axis] = grouped(frame[support], delta, len(pts))[0]
    for i, t in enumerate(pts):
        tables["frames"].append(dict(**key, pts=t, time=source_time(t, w["tb"]), rows=counts[i],
              edited=changed[i], supported=n[i], invalid=int(e["invalid"][i].sum()),
              **{k:v[i] for k, v in directions.items()},
              **{k:finite(v[i]) for k, v in medians.items()}))

    selected, line = c["accepted"], c["conflict"]
    for k, mask, column in (("rim", ~line, "side"), ("rebound", line, "side"), ("pair", line, "side_pair")):
        s = e[column][mask & selected]
        side[k].append(np.c_[s, s-c["shift"][mask & selected]])
    lookup = {r:i for i, r in enumerate(c["row"])}
    with np.load(d/"strips.npz") as z:
        gap = z["gap_cm"]
    for i, r in enumerate(c["row"]):
        j = np.searchsorted(row, r)
        require(row[j] == r and pts[frame[j]] == c["pts"][i], "candidate mismatch")
        left, right = c["edges"][i, 1]
        independent = e["side_pair" if line[i] else "side"][i]
        distance = abs(independent-c["shift"][i])
        review = ("unchanged" if not selected[i] else "unavailable" if not np.isfinite(distance)
                  else "over_2px" if distance > 2 else "within_2px")
        if review == "over_2px":
            gallery.append((task, [r], "side check / "+labels[pid[j]][1]))
        tables["changes"].append(dict(**key, row=r, pts=c["pts"][i], time=source_time(c["pts"][i], w["tb"]),
              material=c["material"][i], original=labels[c["path"][i]][1], proposal=labels[c["target"][i]][1],
              effective=labels[pid[j]][1], reason=c["reasons"][c["reason"][i]], gap_cm=finite(gap[i]),
              old_x=finite(c["old_uv"][i, 0]), old_y=finite(c["old_uv"][i, 1]), x=finite(c["uv"][i, 0]),
              y=finite(c["uv"][i, 1]), proposed_shift=finite(c["shift"][i]), band_width=finite(right-left),
              side=finite(e["side"][i]), side_pair=finite(e["side_pair"][i]),
              review=review, side_distance=finite(distance) if selected[i] else None,
              **{name:finite(error[j, a]) if selected[i] else None for a, name in enumerate(NAMES)}))
    for r in widths:
        i, j = (lookup[int(r[k])] for k in ("outer", "middle"))
        require(c["pts"][i] == c["pts"][j] == int(r["pts"]), "width clock")
        both = bool(selected[i] and selected[j])
        value = abs(c["uv"][i, 1]-c["uv"][j, 1])
        tables["widths"].append(dict(**r, both=int(both), effective=finite(value),
                                     effective_delta=finite(value-float(r["original"]))))
    confirmed = defaultdict(list)
    for r in checks:
        if r["criterion"].isdigit() and r["passed"] == "1":
            confirmed[r["name"], int(r["pts"])].append(int(r["criterion"]))
    for (name, t), ids in confirmed.items():
        j = np.searchsorted(row, ids)
        require((pts[frame[j]] == t).all(), "example clock")
        ok = (kind[j] == 1) | (kind[j] >= 3)
        if ok.any():
            group = j[ok]
            tables["controls"].append(dict(**key, name=name, pts=t, time=source_time(t, w["tb"]),
                 count=len(group), **{q:finite(np.median(error[group, a])) for a, q in enumerate(NAMES)}))
            gallery.append((task, row[group].tolist(), name))
    return shot


def publish(tasks, out):
    require(tasks, "no revision tasks")
    root = tasks[0][2].parents[1]
    checks, widths = (indexes(root/(name+".csv")) if (root/(name+".csv")).is_file() else {}
                      for name in ("checks", "widths"))
    tables = {key:[] for key in ("shots", "frames", "changes", "widths", "controls", "regressions", "jumps", "spikes")}
    groups, sides, gallery, shots = defaultdict(list), defaultdict(list), [], {}
    lookup = {}
    for task in tasks:
        w, src, qual, d, *_ = task
        k = w["programme"], w["shot"]
        lookup[k] = task
        ev = read(d/"evaluation.json")
        require(ev["sha256"] == digest(d/"evaluation.npz"), "stale evaluation")
        e, c = (load_file(d/(n+".npz")) for n in ("evaluation", "changes"))
        audit_shot(task, e, c, tables, groups, sides, checks.get(k, ()), widths.get(k, ()), gallery)
        info = read(d/"repair.json")
        shots["/".join(k)] = dict(tb=w["tb"], source=w["source"], source_sha256=w["source_sha256"],
             original=w["packet"], original_sha256=w["packet_sha256"], base_camera=w["camera_sha256"],
             geometry=w["field"], directory=str(d), evaluation=ev["sha256"],
             **{v:info[v] for v in ("strips", "packet", "changes")},
             **{v:read(d/(v+".json"))["sha256"] for v in NAMES[1:]})
    metrics = {k:stats(np.vstack(v)) for k, v in groups.items()}
    sums = {k:sum(int(r[k]) for r in tables["shots"]) for k in
            ("frames", "rows", "no_rows", "invalid", "rim", "rebound", "refused",
             "edit_runs", "edit_anchor_runs", "reference_runs", "revised_runs",
             "edit_spikes", "reference_spikes", "revised_spikes")}
    pairs = [r for r in tables["widths"] if r["both"]]
    if pairs:
        for r in (max(pairs, key=lambda x:abs(x["effective_delta"])), pairs[len(pairs)//2]):
            gallery.append((lookup[r["programme"], r["shot"]], [int(r["outer"]), int(r["middle"])],
                            r["label"]+" / width"))
    summary = dict(**sums, shots=len(tasks), edited_shots=sum(bool(r["rim"]+r["rebound"]) for r in tables["shots"]),
                   metrics=metrics, sides=side_summary(sides), pairs=len(pairs), all_pairs=len(tables["widths"]),
                   reasons=Counter(r["reason"] for r in tables["changes"]),
                   review=Counter(r["review"] for r in tables["changes"]),
                   stops={name:Counter(r[name+"_reason"] for r in tables["shots"]) for name in NAMES[1:]})
    for k, rows in tables.items():
        csv_file(out/(k+".csv"), rows)
    save_json(out/"manifest.json", dict(shots=shots, report=digest(Path(__file__)),
              diagnostics={name:digest(root/name) for name in ("widths.csv", "checks.csv") if (root/name).exists()},
              tables={k:digest(out/(k+".csv")) for k in tables}))
    save_json(out/"summary.json", summary)
    page(out, tables, summary, gallery)


def page(out, tables, s, gallery):
    text = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>观测修订与同条件重拟合</title>
<style>body{max-width:1270px;margin:auto;padding:3vw;background:#f6f5f1;color:#1b303d;font:16px/1.6 system-ui}
h1,h2{letter-spacing:.02em}a{color:#075875}td,th{border-bottom:1px solid #c4d0d4;text-align:right;padding:6px 12px}
th:first-child,td:first-child{text-align:left}table{border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
img{width:100%;margin:.4rem 0 1rem}p{max-width:90ch}.scroll{overflow:auto}small{color:#3a6272}</style>
<small>RinkSpace　/　PTZ</small><h1>观测修订与同条件重拟合</h1>""",
            f"<p>{s['shots']} 个镜头，{s['frames']:,} 次曝光。修订了 {s['edited_shots']} 个镜头的 "
            f"{s['rim']:,} 个圆环读点和 {s['rebound']:,} 个误认成直线的点。{s['refused']:,} 个候选保留旧值。</p>",
            f"<p>未改动且有原片支持的轮廓中，修订包比原包重拟合多偏至少 4 像素的持续区间有 "
            f"{s['edit_runs']} 段。与登记相机相比，原包重拟合有 {s['reference_runs']} 段，修订包重拟合有 "
            f"{s['revised_runs']} 段。两组只改 PTZ，停止原因见镜头表。登记版本保持原样。</p>"]
    text.append(f"<p>固定三维位置比较，每帧同一条轮廓上至少 3 点、跨度至少 30 px、"
                f"至少 65% 的读点误差增加 8 px 以上时，单帧单独报警。两组重拟合之间有 {s['edit_spikes']} 项，"
                f"原包和修订包相对登记版分别有 {s['reference_spikes']} 和 {s['revised_spikes']} 项。</p>")
    total = sum(v.get("cost_progress_stagnation_without_convergence", 0) for v in s["stops"].values())
    if total:
        text.append(f"<p><b>有 {total} 次求解因代价改善趋缓停下，未达到收敛标准。</b></p>")
    alerts = [r for r in tables["spikes"] if r["candidate"] == "revised"]
    if alerts:
        text.append('<h2>单帧大偏差</h2><p>下表比较同一条轮廓、同一组三维位置的法向绝对误差中位数。'
                    '横向敏感点来自该帧有原画支持且未改动的全部曲线点，法向水平分量绝对值至少为 0.85。'
                    '路径数按几何路径编号去重。</p><div class="scroll"><table><tr><th>镜头与原片时间</th>'
                    '<th>轮廓</th><th>登记</th><th>原包</th><th>修订包</th><th>横向敏感点 / 支持点</th>'
                    '<th>横向敏感路径</th></tr>')
        for r in alerts:
            title = escape(f"{r['programme']}　{r['shot']}　{r['time']}")
            text.append(f"<tr><td>{title}</td><td>{escape(r['label'])}</td>"+
                        "".join(f"<td>{r[k]:.2f}</td>" for k in NAMES)+
                        f"<td>{r['x_support']} / {r['supported']}</td><td>{r['x_paths']}</td></tr>")
        text.append("</table></div>")
    links = dict(shots="镜头", frames="逐曝光", changes="逐点修订与拒绝原因", widths="成对宽度", controls="历史样本",
                 regressions="持续退化", spikes="单帧退化", jumps="单点跳变")
    text.append("　".join(f'<a href="{k}.csv">{name}</a>' for k, name in links.items())+
                '　<a href="manifest.json">文件清单</a>　<a href="summary.json">全部统计</a>')
    text.append("<h2>相邻像素带核验</h2><p>沿切向两侧各隔 15 px 另读边缘。圆环在原位置两侧搜索，"
                "旧直线从原中心向两边各找一次反向过渡。表中距离来自两条轨迹都清楚的点。</p>")
    for k, label in (("rim", "同一圆环边"), ("pair", "直线改绑后的圆环外缘")):
        v = s["sides"][k]
        if v["checked"]:
            old = f"旧点中位距离 {v['old_p50']:.2f} px，" if k == "rim" else ""
            text.append(f"<p><b>{label}</b>　{v['checked']:,} / {v['total']:,} 点可核对。{old}新点中位距离 "
                        f"{v['new_p50']:.2f} px，95 分位 {v['new_p95']:.2f} px，超过 2 px 的有 {v['over_2']} 点。</p>")
    text.append('<h2>绝对误差 · 像素</h2><div class="scroll"><table><tr><th>材料或指标</th><th>可配对</th>'
                '<th>登记 p50 / p95</th><th>原包重拟合</th><th>修订包重拟合</th></tr>')
    for k, name in (("supported", "未改动且有画面支持"), ("anchored", "同一批点固定三维位置"),
                    ("rim", "修订圆环边"), ("rebound", "改绑后的外缘"), ("fixed", "固定观测"),
                    ("tip", "辅助极值点"), ("speed", "相邻曝光运动残差"), ("midpoint", "模型帧间偏离")):
        v = s["metrics"][k]
        if v["count"] > v["missing"]:
            text.append(f"<tr><td>{name}</td><td>{v['count']-v['missing']:,}</td>"+
                        "".join(f"<td>{v[a+'_p50']:.3f} / {v[a+'_p95']:.3f}</td>" for a in NAMES)+"</tr>")
    text.append('</table></div><h2>原片核对</h2><p>每行依次是原片、观测、登记相机、原包重拟合、修订包重拟合。'
                '青色为原候选，绿色为图像复读，黄色为同一三维位置的投影。行号从 0 开始。'
                '8px 报警附上可投影的相邻曝光，前后帧只追踪同一三维点，第二栏留原画。'
                'sliding 提示最近位置可能跳变，revised / 标出相对登记版本持续变差的区间峰值。</p>')
    for i, (task, rows, title) in enumerate(sorted(gallery, key=lambda g:"8px" not in g[2])):
        w, _, _, d, *_ = task
        e, c = (load_file(d/(n+".npz")) for n in ("evaluation", "changes"))
        name = f"example_{i:03d}.png"
        crop = gallery_image(task, e, c, rows, title)
        cv2.imencode(".png", crop)[1].tofile(out/name)
        j = np.searchsorted(e["row"], rows[0])
        frame = e["pts"][e["frame"][j]]
        caption = f"{w['programme']}　{w['shot']}　{source_time(frame, w['tb'])}　{title}"
        text.append(f'<div>{escape(caption)}</div><a href="{name}"><img loading="lazy" '
                    f'alt="{escape(title)}" src="{name}"></a>')
    (out/"index.html").write_text("\n".join(text)+"</html>", encoding="utf-8")
