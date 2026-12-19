"""Whole-shot replay, unchanged historical cohort and native temporal review."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np

from . import ptz_arc_report as arc, ptz_continuity as policy
from .ptz_audit import save_json
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite
from .ptz_stripe_tracks import HALO, CENTRE, REASONS


def shot_key(v):
    return v["programme"], v["shot"]


def frame_key(v):
    return (*shot_key(v), int(v["pts"]))


def tag(v):
    return "/".join(shot_key(v))


def group_stats(rows):
    take = [v for v in rows if v["action"] == "replace"]
    before = [abs(v["old_nearest"]) for v in take]
    after = [abs(v["rival_nearest"]) for v in take]
    def measure(values):
        if not len(values):
            return {}
        return dict(zip(("p50", "p95", "max"), map(finite, np.percentile(values, [50, 95, 100]))))
    return dict(inputs=len(rows), changed=len(take), correlated=sum(v["duplicate"] for v in take),
                targets=len({frame_key(v) for v in rows}), affected=len({frame_key(v) for v in take}),
                reasons=Counter(v["reason"] for v in rows), route=Counter(v["route"] for v in take),
                earlier=Counter(v["prior_reason"] for v in take), control_tests=2*len(rows),
                control_passes=sum(v[side] == "stripe" for v in rows for side in ("minus", "plus")),
                old_nearest=measure(before), new_nearest=measure(after),
                shifted=measure([v["centre_check"] for v in take]),
                previous=measure([abs(v["new_previous"]) for v in take]),
                trial=measure([abs(v["new_trial"]) for v in take]))


def details(dest, rows, cohort, tables):
    z = load_file(dest/"links.npz")
    with np.load(dest/"grid.npz") as f:
        a = {k:f[k] for k in ("pts", "times", "inside", "safe", "live", "score")}
    require(len(rows) == len(z["row"]), "missing track result")
    for i, v in enumerate(rows):
        require(int(z["row"][i]) == v["row"], "track order")
        bilateral = z["tracks"][i] & z["bilateral"][i]
        mode = "retained"
        if v["action"] == "replace":
            mode = "edge" if z["edge"][i] else "bracket" if z["bracket"][i] else "bilateral"
        timeline = []
        for h, frame in enumerate(a["times"][i]):
            if frame < 0:
                timeline.append("/")
                continue
            code = ("B" if bilateral[h] else "F" if z["tracks"][i, h] else "L" if z["local"][i, h] else
                    "X" if not a["safe"][i, h, CENTRE] else ".")
            timeline.append(code)
            ft = z["features"][i, h]
            tables["tracks"].append(dict(programme=v["programme"], shot=v["shot"], row=v["row"], pts=v["pts"],
                  delta=h-HALO, sample_pts=int(a["pts"][frame]), state=code, local=int(z["local"][i, h]),
                  measured=int(a["live"][i, h, CENTRE]), corr=finite(z["correlation"][i, h, CENTRE]),
                  amp=finite(a["score"][i, h, CENTRE, 1]), width=finite(a["score"][i, h, CENTRE, 2]),
                  far=int(z["actual"][i, h].sum()), shared=int(z["shared"][i, h]), span=finite(ft[policy.SPAN]),
                  rms=finite(ft[policy.RMS]), extrapolation=finite(ft[policy.ERROR]), tint=finite(ft[policy.TINT])))
        neighbours = z["local"][i] & (np.arange(len(timeline)) != HALO)
        corr = z["correlation"][i, neighbours, CENTRE]
        v.update(cohort=cohort, prior_reason=z["prior_reason"][i], route=mode, local=int(z["local"][i].sum()),
                 bilateral=int(bilateral.sum()), local_hue=int(z["local_hue"][i]), tint=finite(z["tint"][i]),
                 correlation=finite(np.median(corr)) if len(corr) else None, timeline="".join(timeline),
                 minus=z["minus"][i], plus=z["plus"][i])
        require(mode == "retained" or (timeline[HALO] in "BF" and v["centre_check"] <= 1.75
                and (v["junction"] is None or v["junction"] > 26.)), "no present evidence")


def historical(task, rows, out_rows):
    """Re-evaluate the complete previous cohort, including hits outside the selected failure modes."""
    if not rows:
        return
    dest = task[1]
    previous = arc.control(task)
    trial = previous
    if (dest/"links.npz").is_file():
        with np.load(dest/"links.npz") as z:
            if (z["action"] == "replace").any():
                trial = dest
    shot, e = arc.read_shot(task[0][0][0][0])
    ix = np.searchsorted(e["row"], [int(v["row"]) for v in rows])
    raw = np.array([[float(v["raw_u"]), float(v["raw_v"])] for v in rows])
    require(np.array_equal(e["row"][ix], [int(v["row"]) for v in rows])
            and np.array_equal(shot.pixel[ix], raw), "historical row alignment")
    def values(root):
        with np.load(root/"replay.npz") as r:
            require(np.array_equal(r["row"], e["row"]), "historical packet changed")
            normal = np.sum((raw-e["uv"][ix])*e["normal"][ix], axis=1)
            err = r["anchor_err"][ix, 4]+normal
            selected = r["replace"]
            reverse = np.full(len(e["row"]), -1, int)
            reverse[selected] = np.arange(len(selected))
            at = reverse[ix]
            take = at >= 0
            err[take] = r["new_anchor_err"][at[take], 4]
            return err, take
    before, old = values(previous)
    after, new = values(trial) if previous != trial else (before, old)
    require(np.allclose(before, [float(v["new_trial"]) for v in rows], atol=6.e-5, rtol=0)
            and (new | ~old).all(), "prior historical result lost")
    for v, a, b, p, q in zip(rows, before, after, old, new):
        out_rows.append(dict(programme=v["programme"], shot=v["shot"], pts=int(v["pts"]), row=int(v["row"]),
                            entry_reason=v["reason"], earlier=int(p), changed=int(q and not p),
                            before=finite(a), after=finite(b), severe=int(abs(b) >= 8.)))


def compare(tables, src, focus):
    old = arc.alarm_keys(read_rows(src/"matched_alerts.csv"), "trial")
    same = arc.alarm_keys(tables["matched_alerts"], "previous")
    new = arc.alarm_keys(tables["matched_alerts"], "trial")
    distinct = arc.alarm_keys(tables["distinct_alerts"])
    for key in sorted((old ^ same) | (same ^ new)):
        programme, shot, pts, pid, evidence = key
        tables["alarm_changes"].append(dict(programme=programme, shot=shot, pts=pts, pid=pid, evidence=evidence,
            original=int(key in old), relabelled=int(key in same), trial=int(key in new),
            state="added" if key in new-old else "dropped" if key in old-new else "intermediate"))
    def counts(include):
        a, b, c, d = [{k for k in s if include("/".join(k[:2]))} for s in (old, same, new, distinct)]
        return dict(previous=len(a), relabelled=len(b), trial=len(c), dropped=len(a-c), added=len(c-a),
                    camera_added=len(c-b), camera_dropped=len(b-c), distinct_difference=len(c ^ d))
    hits = {k[:3] for k in new | distinct}
    previous = {k[:3] for k in old}
    by_time = defaultdict(list)
    for v in tables["history"]:
        by_time[frame_key(v)].append(v)
    for prior in read_rows(src/"targets.csv"):
        key = frame_key(prior)
        history = by_time.pop(key)
        severe = sum(v["severe"] for v in history)
        tables["history_targets"].append(dict(programme=key[0], shot=key[1], pts=key[2], time=prior["time"],
             rows=len(history), changed=sum(v["changed"] for v in history), before=prior["status"],
             severe=severe, after="alert" if key in hits else "residual" if severe else "quiet"))
    require(not by_time, "historical coverage")
    full = {frame_key(v):v for v in tables["history_targets"]}
    for v in tables["targets"]:
        k = frame_key(v)
        v.update(cohort="focus" if tag(v) in focus else "transfer", before_any=int(k in previous),
                 after_any=int(k in hits), status=full[k]["after"], all_severe=full[k]["severe"])
    return counts(lambda _:True), counts(focus.__contains__), counts(lambda s:s not in focus)


def summarize(tables, groups, src, focus):
    total, primary, extra = compare(tables, src, focus)
    rows, shots = tables["rows"], tables["shots"]
    baseline = read(src/"summary.json")
    totals = {k:sum(v[k] for v in shots) for k in ("frames", "intermediate", "rows", "edges", "border",
              "tips", "windows", "alarm_frames", "invalid", "protected", "changed", "correlated", "refit",
              "missing_motion", "missing_x")}
    require(all(totals[k] == baseline[k] for k in ("frames", "intermediate", "rows", "edges", "border",
            "tips", "invalid")) and len(tables["history"]) == baseline["inputs"]
            and len(shots) == baseline["shots"] and total["previous"] == baseline["absolute"]["trial"],
            "incomplete full-shot replay")
    require(totals["changed"] == sum(v["changed"] for v in tables["history"])
            == sum(v["action"] == "replace" for v in rows), "revision count")
    result = {}
    for name, alarms in (("focus", primary), ("transfer", extra)):
        seq = [v for v in rows if v["cohort"] == name]
        targets = [v for v in tables["targets"] if v["cohort"] == name]
        result[name] = dict(**group_stats(seq), absolute=alarms,
             sampled=sum((tag(v) in focus) == (name == "focus") for v in tables["curve"]),
             target_status=Counter(v["status"] for v in targets))
    names = dict(zip(arc.base.ARMS, arc.ARMS))
    metrics = {k:{names.get(label, label):v for label, v in m.items()}
               for k, m in arc.base.statistics(groups).items()}
    return dict(**totals, cumulative_correlated=sum(v["cumulative_correlated"] for v in shots),
                shots=len(shots), states=Counter(v["state"] for v in shots),
                min_weight=min(v["min_weight"] for v in shots), max_rise=max(v["max_rise"] for v in shots),
                max_step=max(v["max_step"] for v in shots), regressions=Counter(v["rule"] for v in
                    tables["matched_alerts"] if v["against"] == "previous"), absolute=total,
                all_inputs=group_stats(rows), cohorts=result,
                by_shot={s:group_stats([v for v in rows if tag(v) == s]) for s in sorted(set(map(tag, rows)))},
                historical_status=Counter(v["after"] for v in tables["history_targets"]),
                remaining_severe=sum(v["severe"] for v in tables["history"]),
                metrics=metrics)


def collect(tasks, src):
    tables, groups, manifest = defaultdict(list), defaultdict(list), {}
    focus = set(tasks[0][2]["focus"]) or {task[1][2]["tag"] for task in tasks}
    old = defaultdict(list)
    for v in read_rows(src/"rows.csv"):
        old[tag(v)].append(v)
    selected = {(tag(v), int(v["row"])) for rows in old.values() for v in rows if v["reason"] in REASONS}
    for n, (_, task, _) in enumerate(tasks, 1):
        dest, name = task[1], task[2]["tag"]
        first = len(tables["rows"])
        arc.evaluate(task, dest, tables, groups, manifest)
        shot = tables["shots"][-1]
        shot["cumulative_correlated"] = shot["correlated"]
        shot["correlated"] = sum(v["duplicate"] for v in tables["rows"][first:])
        historical(task, old.pop(name, []), tables["history"])
        if (dest/"links.npz").is_file():
            details(dest, tables["rows"][first:], "focus" if name in focus else "transfer", tables)
            manifest[name]["hashes"].update({k:digest(dest/(k+".npz")) for k in ("grid", "minus", "plus")})
        if n % 10 == 0:
            print("replayed", n, flush=True)
    require(not old and len(selected) == len(tables["rows"])
            and selected == {(tag(v), v["row"]) for v in tables["rows"]}, "untracked input")
    stats = summarize(tables, groups, src, focus)
    return tables, stats, manifest


LABELS = dict(edge="画面边缘截断", bilateral="两侧实测", bracket="相邻曝光两侧补证",
              missing_arm="直线一侧不足", short_current="当前远段不足", near_junction="靠近交点",
              missing_centre="当前中心不足", weak_time_support="双向重复不足", weak_far_track="远段追踪不足",
              colour_or_order="颜色或顺序不足", masked="遮挡", camera_disagreement="相机对照冲突")


def page(out, tables, examples, stats):
    """Static, self-contained filtering. Images are loaded only when their entries are opened."""
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>冰面断续线段复核</title>
<style>
body{margin:0;background:#f4f7fa;color:#1c3345;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1150px;margin:28px auto;padding:0 16px}h1{margin:.25em 0}h2{font-size:1.14em}
small,a{color:#116d7c}nav{display:flex;gap:1em;flex-wrap:wrap}details,.sheet{background:white;margin:8px 0;
border:1px solid #dce5eb;border-radius:8px;padding:10px 14px;overflow:auto}summary{cursor:pointer}
summary b{float:right}table{font:14px/1.6 inherit;border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}
td,th{padding:5px 9px;border-bottom:1px solid #edf0f2}td:first-child,th:first-child{text-align:left}
select,input{padding:7px;margin:4px;border:1px solid #a6b7c0;border-radius:5px}img{display:block;width:100%}
code{letter-spacing:.15em;color:#245473}strong{color:#007460}.alert{color:#ab3c24}.residual{color:#876000}
mark{background:#d2efeb;border:1px solid #288a7e}p{max-width:82ch}details[hidden]{display:none}
</style><main><small>共同场地 · 时变 PTZ　/　原片逐曝光复核</small><h1>冰面直线在哪里断开</h1>
<p>按同一冰面位置复读条带，前后各取最多 6 次曝光。只有本次实测到中心和远段的点才允许改绑。
保留原始像素。切镜、遮挡或出画位置不补点。</p><nav>"""]
    for name, text in (("rows", "原始行"), ("tracks", "逐时刻实测"), ("alarm_changes", "报警变化"),
                       ("history_targets", "上轮全部曝光"), ("pending", "保留大偏差"), ("junctions", "交点"),
                       ("spans", "同线远段"), ("shots", "整镜"), ("frames", "全片")):
        parts.append(f'<a href="{name}.csv">{text}</a>')
    parts.append('</nav><div class="sheet"><table><tr><th>范围</th><th>曝光</th><th>待查</th><th>改绑</th>'
                 '<th>其中重复</th><th>偏移对照通过</th><th>保留</th></tr>')
    for name, key in (("重点镜头", "focus"), ("其余镜头", "transfer")):
        m = stats["cohorts"][key]
        parts.append(f'<tr><td>{name}</td><td>{m["targets"]}</td><td>{m["inputs"]}</td><td>{m["changed"]}</td>'
                     f'<td>{m["correlated"]}</td><td>{m["control_passes"]}/{m["control_tests"]}</td>'
                     f'<td>{m["inputs"]-m["changed"]}</td></tr>')
    a = stats["absolute"]
    parts.append('</table></div>')
    if stats["pending"]["crossings"]:
        counts = stats["pending"]["crossings"]
        parts.append(f'<p>上轮完整清单还剩 {stats["remaining_severe"]} 行偏差达到 8 px，其中 '
                     f'{sum(counts.values())} 行因靠近交点而保留。'
                     f'画面中成功拟合交点的有 {counts.get("measured", 0)} 行。</p>')
    parts.append(f"""<p>全片绝对报警从 {a['previous']} 项到改绑后的 {a['relabelled']} 项，再到重拟合的
{a['trial']} 项。曝光状态按所有材料的组报警和上轮完整清单中偏差达到 8 px 的单点判定。
偏移对照将探测位置和待查像素同时沿法线平移 ±18 px，复读同一批原画。</p>
<h2>逐曝光对照</h2><p>图中绿色圆圈为改绑，橙色为重复改绑，蓝色为保留。青点为实测直线，紫点为中圈候选。
下两栏对比上版与试验相机。每条追踪记录中间一格为本次，B 表示双侧远段，F 表示远段支持，
L 表示仅有局部实测，X 表示遮挡或出画，点号表示缺少匹配，斜线表示镜头外。</p>
<input id="search" placeholder="节目、镜号、PTS 或行号"><select id="group"><option value="">全部镜头</option>
<option value="focus">重点</option><option value="transfer">其余</option></select><select id="status">
<option value="">全部状态</option><option value="alert">仍报警</option><option value="residual">仍有单点大偏差</option>
<option value="quiet">两项均未触发</option></select><small id="count"></small>""")
    sequence = defaultdict(list)
    for v in tables["rows"]:
        sequence[frame_key(v)].append(v)
    status = dict(alert="仍报警", residual="仍有单点大偏差", quiet="两项均未触发")
    for example in sorted(examples, key=lambda x:x["cohort"] != "focus"):
        state = example["status"]
        title = escape(f'{tag(example)}　{example["time"]}　PTS {example["pts"]}')
        path = escape(example["image"])
        parts.append(f'<details data-group="{example["cohort"]}" data-status="{state}"><summary>'
                     f'<b class="{state}">{status[state]}</b>{title}　改绑 {example["changed"]}/{example["rows"]}'
                     f'</summary><p>上轮清单仍有 {example["all_severe"]} 个大偏差。'
                     f'<a href="{path}">原尺寸</a></p><img loading="lazy" src="{path}" alt="{title}">'
                     '<table><tr><th>原包行</th><th>依据或保留原因</th><th>相邻曝光</th><th>读点差 px</th>'
                     '<th>交点距离 px</th><th>旧材料 px</th><th>改绑后 px</th><th>重拟合 px</th></tr>')
        for r in sequence[frame_key(example)]:
            code = r["timeline"]
            label = LABELS[r["route"] if r["action"] == "replace" else r["reason"]]
            if r["action"] == "replace":
                label = "<strong>"+label+(" · 重复" if r["duplicate"] else "")+"</strong>"
            timeline = f'{code[:HALO]}<mark>{code[HALO]}</mark>{code[HALO+1:]}'
            parts.append(f'<tr><td>{r["row"]}</td><td>{label}</td><td><code>{timeline}</code></td>')
            for k in ("centre_check", "junction", "old_previous", "new_previous", "new_trial"):
                value = "—" if r[k] is None else f'{abs(r[k]):.2f}'
                parts.append(f'<td>{value}</td>')
            parts.append('</tr>')
        parts.append('</table></details>')
    parts.append("""</main><script>
const q=document.querySelector('#search'), g=document.querySelector('#group'), s=document.querySelector('#status');
function filter(){let n=0;for(const row of document.querySelectorAll('details')){
 row.hidden=(g.value&&row.dataset.group!==g.value)||(s.value&&row.dataset.status!==s.value)||
 !row.textContent.toLowerCase().includes(q.value.toLowerCase().trim());if(!row.hidden)n++}
 document.querySelector('#count').textContent=n+' 次曝光'}
for(const el of [q,g,s])el.addEventListener('input',filter);filter()
</script></html>""")
    (out/"index.html").write_text("".join(parts), encoding="utf-8")


def pending(tables, src, out, path_files):
    """Retain every severe historical anchor and record where intersection checks actually failed."""
    original = {(tag(v), int(v["row"])):v for v in read_rows(src/"rows.csv")}
    updated = {(tag(v), v["row"]):v for v in tables["rows"]}
    status = {frame_key(v):v["after"] for v in tables["history_targets"]}
    evidence = {frame_key(v):str((src/v["image"]).resolve()) for v in read_rows(src/"examples.csv")}
    current = {frame_key(v):str(out/v["image"]) for v in tables["examples"]}
    last = None
    for entry in tables["history"]:
        if not entry["severe"]:
            continue
        name = tag(entry)
        key = name, entry["row"]
        v = updated.get(key, original[key])
        row = dict(entry, status=status[frame_key(v)], reason=v["reason"], raw_u=float(v["raw_u"]),
                   raw_v=float(v["raw_v"]), old=int(v["old"]), rival=int(v["rival"]),
                   evidence=(current if key in updated else evidence)[frame_key(v)])
        tables["pending"].append(row)
        if v["reason"] != "near_junction":
            continue
        if last != name:
            labels = read(path_files[name])
            with np.load(src/name/"links.npz") as z:
                frame = dict(zip(z["row"], z["frame"]))
                intersections = z["intersections"]
            last = name
        q = intersections[(intersections[:, 0] == frame[entry["row"]]) & (intersections[:, 1] == row["rival"])]
        require(len(q) > 0, "missing protected intersection")
        point = [row["raw_u"], row["raw_v"]]
        projected = np.linalg.norm(q[:, 4:6]-point, axis=1)
        measured = np.where(q[:, 8] == 2, np.linalg.norm(q[:, 6:8]-point, axis=1), np.inf)
        k = np.argmin(np.minimum(projected, measured))
        state = ["insufficient", "fit_failed", "measured", "displaced"][int(q[k, 8])]
        tables["junctions"].append(dict(row, crossing_path=int(q[k, 2]), projection_x=finite(q[k, 4]),
            candidate_label=labels[row["rival"]][1], crossing_label=labels[int(q[k, 2])][1],
            projection_y=finite(q[k, 5]), protection_distance=float(v["junction"]),
            projected_distance=finite(projected[k]), measured_distance=finite(measured[k]), state=state))
    tables["pending"].sort(key=lambda v:(v["status"] != "alert", -abs(v["after"]), tag(v), v["pts"]))
    return dict(reasons=Counter(v["reason"] for v in tables["pending"]),
                crossings=Counter(v["state"] for v in tables["junctions"]),
                exposure_count=len({frame_key(v) for v in tables["junctions"]}))


def publish(tasks, out):
    src = Path(tasks[0][2]["review"])
    tables, stats, manifest = collect(tasks, src)
    examples = arc.gallery([t[1] for t in tasks], out, "", tables, manifest)
    tables["examples"] = examples
    paths = {task[2]["tag"]:task[0][0][0][0][0][1]/"paths.json" for _, task, _ in tasks}
    stats["pending"] = pending(tables, src, out, paths)
    require(len(tables["pending"]) == stats["remaining_severe"]
            and stats["correlated"] == stats["all_inputs"]["correlated"], "inconsistent counts")
    for k, values in tables.items():
        csv_file(out/(k+".csv"), values)
    save_json(out/"summary.json", stats)
    page(out, tables, examples, stats)
    files = ["summary.json", "index.html", *(k+".csv" for k in tables), *(v["image"] for v in examples)]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              shots=manifest, reports={k:digest(out/k) for k in files}))
    print(stats["all_inputs"], stats["absolute"], flush=True)
