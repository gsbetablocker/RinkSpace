"""Aggregate identical exposures across hypotheses. No registration is changed here."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape

import numpy as np

from .ptz_compare import NAMES, TITLES
from .ptz_audit import save_json
from .ptz_inputs import read, require, digest
from .ptz_report import csv_file
from .ptz_ring_check import check_arcs
from .ptz_signals import RULES, Series, finite, intervals, ring_signals, source_time


LABEL = {
    "right_px": "两圈右端间距", "left_px": "两圈左端间距", "span": "两圈四向间距",
    "tip": "目标圈内沿极值", "target": "目标圈轮廓", "control": "邻圈轮廓", "edge": "全场轮廓",
    "lane": "Lane", "other_ice": "其他冰面", "board_near": "近半场围挡", "board_far": "远半场围挡",
    "board_top": "围挡上沿", "board_bottom": "围挡下沿", "ad_near": "近半场广告", "ad_far": "远半场广告",
    "fixed": "固定点", "speed": "背景速度差", "accel": "背景加速度差", "midpoint": "帧间弯曲",
    "fixed_cm": "固定点反投偏差", "ice_shift_cm": "冰面反投变化", "activity_cm": "活动区反投变化",
    "upper_px": "两圈上端间距", "lower_px": "两圈下端间距", "unmasked_right": "两端均无遮挡提示的右端间距",
    "midpair": "四端齐全时两中点相对偏差"
}
# Conservative triage rules, explicitly independent of the optimizer.
MARGINS = {"control": 1., "lane": 1., "other_ice": 1., "board_near": 1., "board_far": 1.,
           "ad_near": 1., "ad_far": 1., "fixed": 1., "fixed_cm": 2.,
           "speed": .25, "accel": .35, "midpoint": .5}
UNITS = {"speed":"px/帧", "accel":"px/帧²"}


def metric_table(data):
    """Every column sees the same intersection. Report dropped coverage explicitly."""
    good = np.all(np.isfinite(data), axis=0)
    values = data[:, good]
    n = values.shape[1]
    base = int(np.isfinite(data[0]).sum())
    if n:
        stat = np.percentile(values, [50, 95], axis=1)
        med, p95 = stat.tolist()
    else:
        med, p95 = [None]*len(data), [None]*len(data)
    return dict(n=n, baseline=base, lost=base-n, p50=med, p95=p95,
                over10=(values > 10).sum(axis=1).tolist(),
                median_change=[finite(np.median(x-values[0])) if n else None for x in values])


def regression_segments(v, baseline, margin, min_hits=6):
    fail = np.flatnonzero((v-baseline > margin) & np.isfinite(v) & np.isfinite(baseline))
    for group in np.split(fail, np.flatnonzero(np.diff(fail) > 1)+1):
        if len(group) >= min_hits:
            yield group


def worst_change(a, reference, margin):
    delta = a-reference
    valid = np.flatnonzero(np.isfinite(delta) & (delta > margin))
    if len(valid):
        j = valid[np.argmax(delta[valid])]
        return int(j), float(delta[j])
    return None


def report_group(vectors):
    return {k:metric_table(np.concatenate(v, axis=1)) for k, v in vectors.items()}


def decompose(tips, labels, target, du, n):
    """Horizontal error even/odd components require two visible edges of one ring."""
    ii, pid, axis, side = tips[:, :4].astype(int).T
    use = (labels[pid] == target+":inner") & (axis == 0)
    pos = ii[use]*2 + (side[use] > 0)
    require(len(np.unique(pos)) == len(pos), "duplicate ring extremum")
    ends = np.full((len(du), n*2), np.nan)
    ends[:, pos] = du[:, use]
    left, right = ends[:, ::2], ends[:, 1::2]
    return (right+left)/2, (right-left)/2


def verify_fit(dest, pts, w):
    """Check the conditional fit really used this shot's current common solution."""
    import hashlib
    signature = hashlib.sha256()
    for key in ("parameters", "pooled", "registered"):
        signature.update(digest(dest/(key+".npz")).encode())
    with np.load(dest/"parameters.npz") as z:
        variants = dict(z)
    audit = {}
    for name, delta in variants.items():
        ref = "registered" if name in ("ptz", "rings", "local_rings") else "pooled"
        with np.load(dest/(name+".npz")) as z, np.load(dest/(ref+".npz")) as r:
            require(str(z["key"]) == signature.hexdigest() and np.array_equal(pts, z["pts"]), "stale fit")
            rig = r["rig"].copy()
            rig[15:18] += delta[-4:-1]/(w["metres"]*100)
            rig[37] += delta[-1]*.001
            require(np.array_equal(z["shift"], delta[:-4]) and np.array_equal(z["rig"], rig), "wrong update")
            require(abs(rig[37]) <= .022, "readout outside support")
            if name == "rings":
                require(np.array_equal(z["ctrl"], r["seed"]), "rings must keep the registered camera")
            audit[name] = dict(readout_ms=1000*rig[37], initial=float(z["initial"]), final=float(z["final"]))
    return audit


def review_scores(w, dest):
    with np.load(dest/"scores.npz") as z:
        require(list(z["names"]) == list(NAMES), "variant order")
        pts = z["pts"]
        t = z["tip_rows"]
        paths = read(dest/"comparison.json")
        require(paths["camera"] == w["camera_sha256"] and paths["packet"] == w["packet_sha256"],
                "wrong camera/observations")
        data = {key:z[key] for key in LABEL if key in z}
    spans = []
    with np.load(dest/"baseline_replay.npz") as base:
        require(base["signed"].shape == (paths["n"],), "missing baseline row")
    for name in NAMES:
        with np.load(dest/(name+"_replay.npz")) as z:
            spans.append(abs(z["span_du"]))
    for axis, key in enumerate(("left_px", "right_px", "upper_px", "lower_px")):
        data[key] = np.array([m[:, axis] for m in spans])
    return pts, data, t, paths


def verdict(table, index, problems, failures, mounts=()):
    flags = []
    if any(x["lost"] for x in table.values()):
        flags.append("共同曝光覆盖不足")
    if failures:
        flags.append("模型或同点覆盖缺失")
    if not table["right_px"]["n"]:
        flags.append("缺少同帧间距")
    elif table["right_px"]["p50"][index] >= table["right_px"]["p50"][0]:
        flags.append("右端间距无改善")
    for name, measurement in mounts:
        if measurement["n"] >= 10 and measurement["p50"][index] > measurement["p50"][0]+1:
            flags.append(name+" 右端间距退化")
    for k, margin in MARGINS.items():
        x = table[k]
        if x["n"] and x["p95"][index]-x["p95"][0] > margin:
            flags.append(LABEL[k]+"尾部退化")
    if table["activity_cm"]["n"] and table["activity_cm"]["p95"][index] > 10:
        flags.append("活动区位移大")
    if problems:
        flags.append(f"持续退化 {problems} 段")
    return flags


def union_counts(runs):
    """Count a simultaneous failure once per exposure, keeping material-specific rows in CSV."""
    intervals = defaultdict(set)
    for r in runs:
        intervals[r["programme"], r["shot"]].update(range(r["first_index"], r["first_index"]+r["n"]))
    return len(intervals), sum(map(len, intervals.values()))


def audit_windows(w, src, pts, names, targets, metrics, models=NAMES):
    """Reproduce the audit triggers, then keep those exact indices even after an improvement."""
    with np.load(src/"pixels.npz") as z:
        model = dict(pts=z["pts"], fx=z["fx"], tips=z["tips"])
    require(np.array_equal(pts, model["pts"]), "audit window clock")
    ref = Series(w, model)
    ring_signals(ref, model, names)
    pair = " / ".join(sorted(q+":inner" for q in targets))
    for kind, label, sparse in ref.rows:
        if kind != "span" or label.rsplit(".", 1)[0] != pair:
            continue
        x = np.full(len(pts), np.nan)
        x[sparse[:, 0].astype(int)] = sparse[:, 1]
        axis = label.rsplit(".", 1)[1]
        key = {"top":"upper", "bottom":"lower"}.get(axis, axis)+"_px"
        for hit in intervals(x, RULES[kind]):
            if len(hit) < 10:
                continue
            a = metrics[key][:, hit]
            require(np.isfinite(a).all(), "lost a priority ring pair")
            yield dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], axis=axis,
                       start=int(pts[hit[0]]), end=int(pts[hit[-1]]), hits=len(hit),
                       start_time=source_time(pts[hit[0]], w["tb"]), end_time=source_time(pts[hit[-1]], w["tb"]),
                       audit_signed=finite(np.median(x[hit])),
                       **{m:finite(np.median(v)) for m, v in zip(models, a)})


def summarize(spec, items, out, workers=4):
    groups = defaultdict(lambda: defaultdict(list))
    regressions, by_shot, fixed, roster, peaks = [], [], [], [], []
    stops = defaultdict(Counter)
    failures = Counter()
    counts = Counter()
    common = read(out/"common.json")
    rig_check = {}
    differences, perturbation, widths, windows = [], [], [], []
    labels = LABEL.copy()
    for k, target in enumerate(spec["targets"]):
        labels[f"offset{k}"] = target+" 左右中点"
        labels[f"width{k}"] = target+" 投影半宽"
    for w, src, dest in items:
        pts, metrics, t, meta = review_scores(w, dest)
        audit = verify_fit(dest, pts, w)
        for name, delta in meta["stamp"]["isolated"].items():
            require(common["variants"].setdefault(name, delta) == delta, "inconsistent isolated geometry")
        for name in ("shared", "joint", "minus", "plus"):
            group = (name, w["epoch"], w["mount"])
            with np.load(dest/(name+".npz")) as z:
                rig = z["rig"]
            require(np.array_equal(rig_check.setdefault(group, rig), rig), "split installation")
        keys = read(src/"paths.json")
        names = np.array([x[1] for x in keys])
        windows.extend(audit_windows(w, src, pts, names, spec["targets"], metrics))
        idx = t[:, 0].astype(int)
        right = np.isin(names[t[:, 1].astype(int)], [q+":inner" for q in spec["targets"]])
        right &= (t[:, 2] == 0) & (t[:, 3] == 1)
        bad = np.zeros(len(pts), bool)
        bad[idx[right & (t[:, 9] > 0)]] = True
        metrics["unmasked_right"] = np.where(bad[None, :], np.nan, metrics["right_px"])
        for name, s in meta["models"].items():
            stops[name][s.get("stop", "registered")] += 1
            failures[name] += s["invalid"]+s["lost_ice"]
        counts.update({k:meta[k] for k in ("n", "tips", "motion", "frames")})
        with np.load(dest/"registered.npz") as base:
            differences.append(float(base["discrepancy"][-1]))
        with np.load(dest/"scores.npz") as z:
            rows = z["ice_fixed_rows"]
        with np.load(src/"rows.npz") as z, np.load(src/"ice.npz") as ice:
            index = np.searchsorted(ice["index"], rows)
            require(np.array_equal(ice["index"][index], rows), "fixed ice points")
            crossing = ice["crossing"][index]
            paths = z["path"][rows]
            stamps = z["pts"][rows]
        errors, xy, du = [], {}, []
        for name in NAMES:
            with np.load(dest/(name+"_replay.npz")) as z:
                errors.append(z["fixed_error_cm"])
                du.append(z["tip_du"])
                require(z["signed"].shape == (meta["n"],) and np.isfinite(z["signed"]).all(),
                        "incomplete measured rows")
                delta = common["variants"].get(name, np.zeros(3*len(spec["targets"])))
                require(np.array_equal(z["shift"], delta[:3*len(spec["targets"])]), "changed field update")
                if name in ("minus", "plus"):
                    xy[name] = z["proxy_xy"]
        perturbation.extend(np.linalg.norm(xy["plus"]-xy["minus"], axis=1)*w["metres"]*100)
        offsets = []
        for k, target in enumerate(spec["targets"]):
            offset, half = decompose(t, names, target, np.asarray(du), len(pts))
            offsets.append(offset)
            metrics[f"offset{k}"] = abs(offset)
            metrics[f"width{k}"] = abs(half)
            for j in np.flatnonzero(np.isfinite(half[0])):
                widths.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                    target=target, pts=int(pts[j]), time=source_time(pts[j], w["tb"]),
                    **{f"{name}_offset":finite(a[j]) for name, a in zip(NAMES, offset)},
                    **{f"{name}_half":finite(a[j]) for name, a in zip(NAMES, half)}))
        metrics["midpair"] = abs(offsets[0]-offsets[1])
        for j, row in enumerate(rows):
            entity = names[paths[j]]
            if crossing[j] >= 0:
                entity += " / "+names[crossing[j]]
            fixed.append(dict(programme=w["programme"], shot=w["shot"], path=entity, row=int(row),
                         pts=int(stamps[j]), time=source_time(stamps[j], w["tb"]),
                         **{name:finite(e[j]) for name, e in zip(NAMES, errors)}))
        for name in NAMES:
            c = meta["models"][name]
            roster.append(dict(programme=w["programme"], shot=w["shot"], model=name,
                               epoch=w["epoch"], mount=w["mount"], rows=meta["n"], tips=meta["tips"],
                               frames=len(pts), source=w["source_sha256"], registration=w["camera_sha256"],
                               result=meta["hashes"][name+"_replay.npz"],
                               **audit.get(name, {}), **c))
        for key, a in metrics.items():
            for group in ("all", "mount/"+w["mount"], "programme/"+w["programme"], "epoch/"+w["epoch"]):
                groups[group][key].append(a)
            res = metric_table(a)
            for i, name in enumerate(NAMES):
                by_shot.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                                    model=name, metric=key, n=res["n"], p50=res["p50"][i],
                                    p95=res["p95"][i], delta=res["median_change"][i], lost=res["lost"]))
                if i == 0 or key not in MARGINS:
                    continue
                peak = worst_change(a[i], a[0], MARGINS[key])
                if peak is not None:
                    j, delta = peak
                    peaks.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                                      model=name, metric=key, pts=int(pts[j]), time=source_time(pts[j], w["tb"]),
                                      baseline=finite(a[0, j]), trial=finite(a[i, j]), delta=finite(delta),
                                      ratio=finite(delta/MARGINS[key])))
                for hit in regression_segments(a[i], a[0], MARGINS[key]):
                    d = a[i, hit]-a[0, hit]
                    j = hit[d.argmax()]
                    regressions.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                        model=name, metric=key, start=int(pts[hit[0]]), end=int(pts[hit[-1]]), peak=int(pts[j]),
                        start_time=source_time(pts[hit[0]], w["tb"]), end_time=source_time(pts[hit[-1]], w["tb"]),
                        peak_time=source_time(pts[j], w["tb"]), first_index=int(hit[0]),
                        n=len(hit), median=finite(np.median(d)),
                        baseline=finite(a[0, j]), trial=finite(a[i, j]), maximum=finite(d.max())))
    tables = {k: report_group(v) for k, v in groups.items()}
    mounts = [(key.split("/", 1)[1], group["right_px"]) for key, group in tables.items()
              if key.startswith("mount/")]
    calls = []
    peaks.sort(key=lambda p: -p["ratio"])
    for i, name in enumerate(NAMES[1:], 1):
        runs = [r for r in regressions if r["model"] == name]
        reasons = verdict(tables["all"], i, len(runs), failures[name], mounts)
        residual = sum(v[name] >= RULES["span"][0] for v in windows)
        wins = sum(v[name] < v["baseline"] for v in windows)
        worst = next((p for p in peaks if p["model"] == name), None)
        if worst and worst["ratio"] >= 10:
            reasons.append("局部增量达筛查幅度的十倍以上")
        if residual:
            reasons.append(f"原优先段仍有 {residual}/{len(windows)} 段中位偏差达 {RULES['span'][0]} px")
        shots_hit, frames_hit = union_counts(runs)
        calls.append(dict(model=name, segments=len(runs), frames=frames_hit, shots=shots_hit,
                          windows=len(windows), improved=wins, residual=residual, worst=worst,
                          decision="保留登记" if reasons else "保留候选", reasons=reasons))
    probe = np.array(perturbation)
    probe = probe[np.isfinite(probe)]
    overview = dict(labels=labels, margins=MARGINS, shots=len(items), arcs=check_arcs(items, out, workers),
                    probe_n=len(probe),
                    probe_distance_cm=np.percentile(probe, [50, 95, 100]).tolist() if len(probe) else [],
                    counts=dict(counts), models=NAMES, tables=tables, decisions=calls, stops=stops,
                    failures=dict(failures), max_solver_replay_difference_px=max(differences),
                    common=common)
    save_json(out/"result.json", overview)
    csv_file(out/"metrics.csv", by_shot)
    csv_file(out/"cameras.csv", roster)
    csv_file(out/"fixed.csv", fixed)
    csv_file(out/"widths.csv", widths)
    csv_file(out/"windows.csv", windows)
    csv_file(out/"peaks.csv", peaks)
    csv_file(out/"regressions.csv", sorted(regressions, key=lambda r:-r["n"]*r["median"]))
    (out/"index.html").write_text(page(overview, regressions, windows), encoding="utf-8")
    print(out/"index.html", flush=True)


def page(report, regressions, original):
    """Self-contained local report. Render all measurements before the optional selector."""
    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    def table(labels, rows):
        return ("<div class=scroll><table><thead><tr>" +
                "".join(f"<th>{escape(str(x))}</th>" for x in labels) +
                "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")

    def row(vals):
        return "<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in vals)+"</tr>"

    def cell(x, b):
        state = "" if x is None or b is None or abs(x-b) < .005 else "down" if x < b else "up"
        return f'<td class="{state}">{fmt(x)}</td>'

    def panel(key, metrics, i):
        parts = []
        for stat, title in [("p50", "中位数"), ("p95", "第 95 百分位")]:
            lines = []
            for k, label in report["labels"].items():
                m = metrics[k]
                unit = UNITS.get(k, "cm" if k.endswith("_cm") else "px")
                ref = None if k in ("ice_shift_cm", "activity_cm") else m[stat][0]
                lines.append("<tr><td>"+escape(label)+" · "+unit+"</td><td>"+f'{m["n"]:,}'+"</td>" +
                             "".join(cell(x, ref) for x in m[stat])+"</tr>")
            parts.append(f"<h3>{title}</h3>"+table(["指标", "共同曝光", *TITLES], lines))
        return f'<section id="group{i}"><h2>{escape(key)}</h2>'+"".join(parts)+"</section>"

    common = report["common"]
    slot = common["probe_slot"]
    param = common["targets"][slot//3]+" "+common["field_parameters"][slot%3]
    choices = ["全部" if key == "all" else key for key in report["tables"]]
    options = "".join(f'<option value="{i}">{escape(k)}</option>' for i, k in enumerate(choices))
    panels = "".join(panel(k, v, i) for i, (k, v) in enumerate(zip(choices, report["tables"].values())))
    names = dict(zip(NAMES, TITLES))
    decisions = table(["候选", "判断", "退化镜头", "去重曝光", "持续退化段", "原优先段改善", "原因"], [
        row([names[r["model"]], r["decision"], r["shots"], r["frames"],
             r["segments"], f'{r["improved"]} / {r["windows"]}', "、".join(r["reasons"]) or "需查局部证据"])
        for r in report["decisions"]])
    arcs = table(["内圈", "两种读法均偏窄 / 成对", "半对比半宽 px", "梯度半宽 px",
                  "弧线偏内 / 有效", "弧线半径偏差 %", "色差达标 / 可见方向"], [
        row([k, f'{d["narrower"]} / {d["n"]}', fmt(d["half_px"]), fmt(d["gradient_px"]),
             f'{d["arc_narrower"]} / {d["arc_n"]}', fmt(d["arc_pct"]), f'{d["colour"]} / {d["support"]}'])
        for k, d in report["arcs"].items()])
    spikes = table(["候选", "节目", "镜头", "原片时间", "指标", "登记", "候选值", "增量"], [
        row([names[p["model"]], p["programme"], p["shot"], p["time"], LABEL[p["metric"]]+" · "+
             UNITS.get(p["metric"], "cm" if p["metric"].endswith("_cm") else "px"),
             fmt(p["baseline"]), fmt(p["trial"]), fmt(p["delta"])])
        for d in report["decisions"] if (p := d["worst"])])
    previous = table(["节目", "镜头", "起始时间", "方向", "曝光数", *TITLES], [
        row([v["programme"], v["shot"], v["start_time"], v["axis"], v["hits"],
             *[fmt(v[k]) for k in NAMES]]) for v in original])
    rings = table(["候选", *[q+" "+s for q in common["targets"] for s in ("ΔX", "ΔY", "Δ内沿半径")]],
        [row([names[k], *map(fmt, v[:len(common["targets"])*3])]) for k, v in common["variants"].items()])
    windows = []
    for name in NAMES[1:]:
        best = sorted((v for v in regressions if v["model"] == name),
                      key=lambda r: (-r["n"], -r["median"]))[:4]
        for r in best:
            windows.append(row([names[name], r["programme"], r["shot"], LABEL[r["metric"]],
                        r["start_time"]+" – "+r["end_time"], r["n"], fmt(r["median"]), r["peak_time"]]))
    longest = table(["候选", "节目", "镜头", "指标", "原片时间", "曝光数", "中位增量", "最大增量时刻"], windows)
    files = {"windows.csv":"原优先段复测", "metrics.csv":"逐镜指标", "peaks.csv":"逐镜最大退化",
             "regressions.csv":"持续退化段", "cameras.csv":"相机与停止原因",
             "widths.csv":"左右端分解", "arcs.csv":"弧线核对", "fixed.csv":"固定读点",
             "common.json":"共享参数与谱", "result.json":"汇总数据"}
    links = "".join(f'<a href="{k}">{v}</a>' for k, v in files.items())
    s = report["counts"]
    stalled = sum(c.get("cost_progress_stagnation_without_convergence", 0) for c in report["stops"].values())
    rank = common["geometry"]
    displacement = " / ".join(map(fmt, report["probe_distance_cm"])) or "—"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>共同场地与时变相机 · 候选对照</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6f7;color:#132a38;font:15px/1.65 system-ui,sans-serif}}
main{{max-width:1390px;margin:auto;padding:2.6vw}}header{{border-top:4px solid #09716a;padding-top:14px}}
h1{{font-size:clamp(24px,3vw,38px);margin:.3em 0}}h2{{font-size:22px;margin:1.5em 0 .3em}}
h3{{font-size:16px;margin:.9em 0 .3em}}p{{max-width:97ch;margin:.6em 0;color:#435768}}
nav{{display:flex;gap:8px 20px;flex-wrap:wrap;margin-top:18px}}a,.down{{color:#006b57}}.up{{color:#ac461d}}
.scroll{{overflow:auto;border:1px solid #d7e0e4;border-radius:8px}}table{{background:white;width:100%;border-collapse:collapse}}
th,td{{white-space:nowrap;padding:7px 11px;text-align:right;font-size:14px;border-bottom:1px solid #e8edef;font-variant-numeric:tabular-nums}}
th:first-child,td:first-child{{text-align:left;position:sticky;left:0;background:inherit}}
tr{{background:white}}thead tr{{color:#ecf4f6;background:#183743}}tbody tr:hover{{background:#effaf7}}
.decisions td:last-child{{text-align:left;white-space:normal;min-width:260px;line-height:1.45}}
label{{display:block;position:sticky;top:0;z-index:1;padding:10px 0;background:#f3f6f7}}
select{{font:inherit;max-width:75%;padding:4px 8px;border:1px solid #849da9;border-radius:4px}}
</style><main><header>RINKSPACE　/　02　·　同一批原片读点
<h1>共同场地与时变相机对照</h1>
<b>{report["shots"]} 镜　·　{s["frames"]:,} 次曝光　·　{s["n"]:,} 条材料观测　·　{s["tips"]:,} 个圈端读点　·　{s["motion"]:,} 个运动锚点</b>
<nav>{links}</nav></header>
<h2>候选筛查</h2>
<p>全部实验保存在独立目录。{stalled} 次局部拟合因代价改善停滞而停止，未达到收敛判据。共享参数仅作一步局部估计。各指标独立计段，同一时段可命中多项。原优先段沿用首轮命中的曝光，改善指绝对误差中位数下降。</p>
<div class="decisions">{decisions}</div>
<details><summary>展开原优先段的同点复测 · px</summary>{previous}</details>
<h2>各候选最突出的局部退化</h2>
<p>每个候选取单曝光增量相对该指标筛查幅度最大的实例。超过幅度即记录，持续时间另算。</p>
{spikes}
<h2>逐曝光比较</h2>
<p>同一行取各版都有效的曝光。<b class=down>绿色</b>表示误差低于登记，<b class=up>橙色</b>表示高于登记。距离变化以登记为参照。活动区使用人物框底部的冰面投影。左右中点与半宽只比较同帧可见的两端。缺测显示为 —。</p>
<label>选择范围　<select id="choice">{options}</select></label>
{panels}
<h2>共同几何的局部变化量 · cm</h2>
<p>每组移动同心圆中心并调内沿半径。消去机座和读出后，几何有效秩为 {rank["rank"]}/{rank["columns"]}。
{escape(param)} 损失的信息比例最大，约 {100*common["information_loss"][slot]:.1f}%。正负扰动两版之间的活动区反投距离中位数、P95 和最大值为 {displacement} cm。</p>
{rings}
<h2>登记状态下的同圈半宽与弧线</h2>
<p>两端均无遮挡提示时，比较半对比和梯度两种亮度读法。再避开水平端点，沿冰面相对方向成对读弧。负值表示读到的位置偏内。两种读法取自同一原片。色差达标指 U 或 V 内外相差至少 6 级。</p>
{arcs}
<h2>各候选最长的持续退化段</h2>
<p>每个候选最多展示四段。至少连续六次曝光超过同一指标的增量阈值，按镜头分段。全部区间和整数 PTS 见 <a href="regressions.csv">退化明细</a>。</p>
{longest}
</main><script>
const choice = document.getElementById("choice");
function showGroup() {{
  document.querySelectorAll("section").forEach((s,i) => s.hidden = i !== choice.selectedIndex);
}}
choice.addEventListener("change",showGroup);
showGroup();
</script></html>"""


def horizontal_limits(trace):
    """Subsample both extrema on a closed, uniformly sampled projected curve."""
    x = np.asarray(trace, float)[:, 0]
    require(len(x) >= 8 and np.isfinite(x).all() and np.ptp(x) > 0., "invalid opening outline")

    def maximum(t):
        i = np.argmax(t)
        y0, y1, y2 = t[i-1], t[i], t[(i+1) % len(t)]
        denom = 2*y1-y0-y2
        return y1 + (y2-y0)**2/(8.*denom) if denom > 0. else y1

    return -maximum(-x), maximum(x)


def opening_support(views, ref, workers):
    """Report out-of-span readings even where one or both horizontal tips are missing."""
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from . import ptz_house_aperture as aperture
    from .ptz_geometry import residuals
    from ..session import ptz_house_fit as house, ptz_opening_fit as opening

    dest = ref/"opening_joint"
    report = read(dest/"summary.json")
    require(report["inputs"] == digest(dest/"inputs.json") and
            read(dest/"inputs.json")["verified"] == digest(ref/"aperture"/"summary.json") and
            all(digest(dest/k) == h for k, h in report["hashes"].items()), "changed opening result")
    bank = opening.inputs(views, ref)
    arms = ("control", "candidate")
    fits = {}
    for arm in arms:
        folder = dest/arm
        require(digest(folder/"fit.json") == read(folder/"summary.json")["hashes"]["fit.json"],
                "changed camera result")
        fits[arm] = read(folder/"fit.json")["shots"]

    def check(item):
        index, view = item
        data = opening.packet(bank, index)
        if not len(data["frame"]):
            return []
        cuts = dest/(view.name+"_cuts.npz")
        require(digest(cuts) == report["horizontal"][view.name], "changed tip readings")
        tips = opening.arrays(cuts)
        frames, at = np.unique(data["frame"], return_inverse=True)
        require(np.array_equal(frames, tips["frame"]) and np.array_equal(data["pts"], tips["pts"][at]),
                "unmatched tip exposures")
        packet = opening.opening_rows(data, (), adjusted=False)
        x = packet["uv"][:, 0]
        pid = int(data["pid"][0])
        require(np.all(data["pid"] == pid), "multiple opening materials")
        rows = [dict(programme=view.pg, shot=view.shot, mount=view.mount, frame=j, pts=tips["pts"][i],
                     points=count, tips=int(tips["use"][i]))
                for i, (j, count) in enumerate(zip(frames, np.bincount(at), strict=True))]
        for arm in arms:
            path = dest/arm/"parameters"/(view.name+".npz")
            require(digest(path) == fits[arm][view.name]["sha256"], "changed opening parameters")
            g, c = house.load_trial(view, path)
            g.core.motion_projection_threads = 1
            trace = residuals(g, packet, c, init=packet["station"], guard_ring=True)
            distance = np.linalg.norm(trace["duv"], axis=1)
            contour = aperture.projected(g, c, frames, [pid])
            require(np.isfinite(distance).all(), "nonfinite opening replay")
            for i, (j, (stamp, curves)) in enumerate(zip(frames, contour, strict=True)):
                require(stamp == j and c.pts[j] == tips["pts"][i], "unmatched opening clock")
                left, right = horizontal_limits(curves[0])
                mask = at == i
                dx = np.maximum(left-x[mask], x[mask]-right)
                err = distance[mask]
                bad, outside = err >= 8., dx > 0.
                metrics = dict(left=left, right=right, outside=outside.sum(), outside8=(dx >= 8.).sum(),
                               ge8=bad.sum(), outside_ge8=(bad & outside).sum(), worst_px=err.max(),
                               worst_x=x[mask][np.argmax(err)], max_overshoot=max(0., dx.max()))
                rows[i].update({arm+"_"+key:value for key, value in metrics.items()})
        return rows

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(check, enumerate(views)) for r in batch]
    require(len(rows) == report["frames"] and sum(r["points"] for r in rows) == report["stable_points"]
            and sum(r["tips"] for r in rows) == report["tip_pairs"], "incomplete opening coverage")
    rows.sort(key=lambda r:r["candidate_worst_px"], reverse=True)
    csv_file(dest/"support.csv", rows)
    totals = {arm:{k:int(sum(r[arm+"_"+k] for r in rows)) for k in
                   ("outside", "outside8", "ge8", "outside_ge8")} for arm in arms}
    save_json(dest/"support.json", dict(result=digest(dest/"summary.json"), code=digest(Path(__file__)),
              table=digest(dest/"support.csv"), frames=len(rows), totals=totals))
    print("Opening limits", totals, flush=True)
