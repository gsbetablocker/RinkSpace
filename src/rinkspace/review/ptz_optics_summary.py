"""Paired camera diagnostics, stratified by installation, zoom and board support."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from itertools import combinations

import numpy as np

from rinkspace.session.ptz_optics import VARIANTS, verified
from rinkspace.session.ptz_optics_fit import responses
from .ptz_audit import save_json
from .ptz_experiment_report import (MARGINS, audit_windows, metric_table,
                                     regression_segments, union_counts, worst_change)
from .ptz_inputs import read, require
from .ptz_materials import LAYERS
from .ptz_optics_limits import sensitivity
from .ptz_optics_report import MODELS, KEYS, check_fit, replay_key
from .ptz_report import csv_file
from .ptz_signals import finite, source_time


def view_rows(w, z, source):
    with np.load(source/"multi_view.npz") as m:
        pts, band = m["pts"], m["band"]
    require(np.array_equal(pts[::2], pts[1::2]) and np.array_equal(band[::2], band[1::2]), "view order")
    xy = z["views"][:, ::2, :2]-z["views"][:, 1::2, :2]
    for j, (pts0, layer) in enumerate(zip(pts[::2], band[::2])):
        good = bool(np.isfinite(xy[:, j]).all())
        for model, (dx, dy) in zip(MODELS, xy[:, j]):
            yield dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], epoch=w["epoch"],
                       pts=int(pts0), time=source_time(pts0, w["tb"]), layer=LAYERS[layer],
                       model=model, common=good, dx=finite(dx), dy=finite(dy))


def compare_views(rows):
    by_camera, by_programme = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["common"]:
            for group in ("all", r["programme"]):
                by_camera[group, r["mount"], r["layer"], r["model"]].append(r)
    relative = []
    for (programme, mount, layer, name), values in by_camera.items():
        per_shot = defaultdict(list)
        for r in values:
            per_shot[r["programme"], r["shot"]].append((r["dx"], r["dy"]))
        m = np.median([(r["dx"], r["dy"]) for r in values], axis=0)
        equal = np.median([np.median(a, axis=0) for a in per_shot.values()], axis=0)
        relative.append(dict(programme=programme, mount=mount, layer=layer, model=name,
                             n=len(values), shots=len(per_shot), largest=max(map(len, per_shot.values())),
                             dx=finite(m[0]), dy=finite(m[1]), shot_dx=finite(equal[0]), shot_dy=finite(equal[1])))
        by_programme[programme, layer, name].append((mount, m, equal, len(values)))
    pairs = []
    for (programme, layer, name), mounts in by_programme.items():
        for (a, u, ue, n), (b, v, ve, k) in combinations(sorted(mounts), 2):
            pairs.append(dict(programme=programme, layer=layer, model=name, first=a, second=b, n1=n, n2=k,
                              dx=finite(u[0]-v[0]), dy=finite(u[1]-v[1]), distance=finite(np.linalg.norm(u-v)),
                              equal_shot_distance=finite(np.linalg.norm(ue-ve))))
    return relative, pairs


def point_rows(w, z, path, names):
    with np.load(path/"points.npz") as pt:
        for j, (i, direct, (a,b)) in enumerate(zip(pt["idx"], pt["measured"], pt["paths"])):
            t = z["pts"][i]
            yield dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], row=j,
                       pts=int(t), time=source_time(t, w["tb"]), type="direct" if direct else "derived",
                       material=names[a]+(" / "+names[b] if b >= 0 else ""),
                       **{m+"_cm":finite(v[j]) for m,v in zip(MODELS, z["point_cm"])},
                       **{m+"_px":finite(v[j]) for m,v in zip(MODELS, z["point_px"])})


def breakdown(table, use, rows, group, axes=KEYS):
    result = {}
    for key in axes:
        data = table[key][:, use]
        stat = metric_table(data)
        good = np.isfinite(data).all(axis=0)
        a = data[:, good]
        maximum = a.max(axis=1).tolist() if a.shape[1] else [None]*len(a)
        result[key] = dict(**stat, peak=maximum)
        if a.shape[1]:
            for i, name in enumerate(MODELS):
                change = a[i]-a[1]
                rows.append(dict(group=group, model=name, metric=key, n=stat["n"], lost=stat["lost"],
                    p50=finite(stat["p50"][i]), p95=finite(stat["p95"][i]), peak=finite(maximum[i]),
                    delta_vs_registration=stat["median_change"][i], delta_vs_control=finite(np.median(change)),
                    better_by_one=int((change < -1).sum()), worse_by_one=int((change > 1).sum())))
    return result


def incident_rows(w, pts, scores, peaks, runs):
    for key, margin in MARGINS.items():
        a = scores[key]
        for j in (0, 1):
            for i in range(j+1, len(MODELS)):
                common = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                              metric=key, reference=MODELS[j], model=MODELS[i])
                worst = worst_change(a[i], a[j], margin)
                if worst:
                    index, d = worst
                    peaks.append(dict(**common, pts=int(pts[index]), time=source_time(pts[index], w["tb"]),
                                      before=finite(a[j,index]), after=finite(a[i,index]), delta=finite(d)))
                for hit in regression_segments(a[i], a[j], margin):
                    runs.append(dict(**common, start=int(pts[hit[0]]), end=int(pts[hit[-1]]),
                        start_time=source_time(pts[hit[0]], w["tb"]), end_time=source_time(pts[hit[-1]], w["tb"]),
                        n=len(hit), first_index=int(hit[0]), delta=finite(np.median(a[i,hit]-a[j,hit]))))


def incidents(runs, windows):
    results = []
    for j, ref in enumerate(MODELS[:2]):
        for model in MODELS[j+1:]:
            fail = [r for r in runs if r["model"] == model and r["reference"] == ref]
            shots, frames = union_counts(fail)
            results.append(dict(model=model, reference=ref, shots=shots, frames=frames, segments=len(fail),
                                windows=len(windows), improved=sum(r[model]<r[ref] for r in windows),
                                residual=sum(r[model]>=14 for r in windows)))
    return results


def curves(out, rigs):
    rows = []
    for profile in read(out/"profiles.json")["rows"]:
        group = profile["epoch"]+"/"+profile["mount"]
        rig, cm = rigs[group]
        name = profile["variant"]
        knots = np.log(profile["focal_px"])
        logf = np.linspace(knots[0], knots[-1], 65)
        pupil, lens = responses(rig, logf)
        x = np.array(profile["delta"])
        change = pupil@x[:2]
        initial = pupil@rig[22:24]*cm
        shifts = (lens@x[2:]).reshape(len(logf), -1, 2)
        for j, f in enumerate(logf):
            z = f-np.log(rig[24])
            k = rig[31:37]+x[2:8]
            wide = np.maximum(0., rig[38]-f)**2
            coeff = [k[0]+k[1]*z, k[2]+k[3]*z, *k[4:]]+wide*(rig[39:43]+x[8:])
            rows.append(dict(group=group, model=name, focal_px=finite(np.exp(f)), relative_before_cm=finite(initial[j]),
                       pupil_change_cm=finite(change[j]), relative_after_cm=finite(initial[j]+change[j]),
                       max_ray_change_px=finite(np.linalg.norm(shifts[j], axis=1).max()),
                       **dict(zip(("k1", "k2", "p1", "p2"), coeff))))
    return rows


def summarize(items, spec, out):
    aggregate, rigs, counts = defaultdict(list), {}, Counter()
    points, views, windows, runs, peaks, fits, metrics = [], [], [], [], [], [], []
    groups, mass, factors, weights = [], [], [], []
    for w, src, trial, evidence, dest in items:
        check_fit(dest)
        info = read(dest/"replay.json")
        require(info["key"] == replay_key(dest) and verified(dest, info["hashes"]), "replay changed")
        counts.update({k:info[k] for k in ("samples", "rows", "tips", "anchors", "frames")})
        group = w["epoch"]+"/"+w["mount"]
        with np.load(dest/"scores.npz") as scores, np.load(dest/"weights.npz") as support:
            z = dict(scores)
            pts = z["pts"]
            require(tuple(z["names"]) == MODELS and np.array_equal(pts, support["pts"]), "scores identity")
            mass.append(support["mass"])
            factors.append(support["factor"])
        groups.extend([group]*len(pts))
        names = np.array([p[1] for p in read(src/"paths.json")])
        windows.extend(audit_windows(w, src, pts, names, spec["targets"], z, MODELS))
        points.extend(point_rows(w, z, evidence, names))
        views.extend(view_rows(w, z, evidence))
        incident_rows(w, pts, z, peaks, runs)
        breakdown(z, slice(None), metrics, "shot/"+w["programme"]+"/"+w["shot"])
        for k in (*KEYS, "logf"):
            aggregate[k].append(z[k])
        for i, name in enumerate(VARIANTS, 1):
            folder = evidence if name == "recovered" else dest
            with np.load(folder/(name+".npz")) as c:
                require(np.array_equal(pts, c["pts"]), "fit PTS")
                if name == "recovered":
                    require(np.array_equal(rigs.setdefault(group, (c["rig"], w["metres"]*100))[0], c["rig"]),
                            "multiple camera seeds")
                fits.append(dict(programme=w["programme"], shot=w["shot"], group=group, model=name,
                    steps=int(c["steps"]), accepted=int(c["accepted"]), reason=str(c["reason"]),
                    initial=float(c["initial"]), final=float(c["final"]), invalid=int(z["invalid"][i]),
                    lost=int(z["lost_ice"][i])))
        for i in np.flatnonzero(mass[-1].min(axis=1)>0):
            weights.append(dict(programme=w["programme"], shot=w["shot"], mount=w["mount"],
                pts=int(pts[i]), time=source_time(pts[i], w["tb"]),
                near=finite(mass[-1][i,0]), far=finite(mass[-1][i,1]),
                near_factor=finite(factors[-1][i,0]), far_factor=finite(factors[-1][i,1]),
                **{m+"_near":finite(a[i]) for m,a in zip(MODELS,z["board_near"])},
                **{m+"_far":finite(a[i]) for m,a in zip(MODELS,z["board_far"])}))
    counts["shots"] = len(items)
    counts["direct_points"] = sum(x["type"] == "direct" for x in points)
    counts["derived_points"] = len(points)-counts["direct_points"]
    counts["lost_pairs"] = sum(not x["common"] for x in views[::len(MODELS)])
    counts["invalid"] = sum(x["invalid"] for x in fits)
    counts["lost_ice"] = sum(x["lost"] for x in fits)
    data = {k:np.hstack(v) for k,v in aggregate.items()}
    mass, factors, groups = np.vstack(mass), np.vstack(factors), np.array(groups)
    require(np.allclose(mass.sum(axis=1), (mass*factors**2).sum(axis=1), atol=1e-9, rtol=0), "weight drift")
    counts["mixed"] = len(weights)
    counts["near_up"] = int((factors[:,0]>1+1e-8).sum())
    counts["near_down"] = int((factors[:,0]<1-1e-8).sum())
    counts["capped"] = int((factors.max(axis=1)>3-1e-8).sum())
    tables = {}
    strata = {"all":np.ones(len(groups), bool), "near_up":factors[:,0]>1+1e-8,
              "near_down":factors[:,0]<1-1e-8, "near_sparse":factors[:,0]>=2,
              "mixed":mass.min(axis=1)>0}
    zoom = []
    bands = ("short", "central", "long")
    for group in sorted(rigs):
        use = groups == group
        strata[group] = use
        z = data["logf"][1]
        limits = np.quantile(z[use], [0, 1/3, 2/3, 1])
        bucket = np.searchsorted(limits[1:3], z, side="right")
        for i, band in enumerate(bands):
            label = group+"/"+band
            strata[label] = use & (bucket == i)
            zoom.append(dict(group=group, band=band, frames=int(strata[label].sum()),
                             start_focal_px=finite(np.exp(limits[i])), end_focal_px=finite(np.exp(limits[i+1]))))
    for group, use in strata.items():
        tables[group] = breakdown(data, use, metrics, group)
    relative, pairs = compare_views(views)
    outcomes = incidents(runs, windows)
    leverage, by_window = [], []
    profiles = read(out/"profiles.json")["rows"]
    for item in items:
        if any((r["programme"], r["shot"]) == (item[0]["programme"], item[0]["shot"]) for r in windows):
            detail, result = sensitivity(item, spec, profiles)
            leverage.extend(detail)
            by_window.extend(result)
    def signature(row):
        return tuple(row[k] for k in ("programme", "shot", "axis", "start", "end", "hits"))
    require(list(map(signature, windows)) == list(map(signature, by_window)), "audit windows changed")
    counts["limits_above_threshold"] = sum(r["optimistic"]>=14 for r in by_window)
    counts["double_above_threshold"] = sum(r["double_range"]>=14 for r in by_window)
    for filename, rows in (("metrics", metrics), ("regressions", runs), ("peaks", peaks), ("windows", windows),
                           ("outcomes", outcomes), ("views", views), ("relative", relative), ("pairs", pairs),
                           ("points", points), ("weights", weights), ("zoom", zoom), ("curves", curves(out, rigs)),
                           ("fits", fits), ("limits", by_window), ("leverage", leverage)):
        csv_file(out/(filename+".csv"), rows)
    result = dict(models=MODELS, counts=dict(counts), stop=dict(Counter(x["reason"] for x in fits)),
                  tables=tables, outcomes=outcomes, pairs=pairs)
    save_json(out/"result.json", result)
    dashboard(out, result, windows, by_window)
    print(result["counts"], result["stop"], flush=True)


def dashboard(out, result, windows, bounds):
    labels = ("登记", "共用机座对照", "入瞳", "畸变", "入瞳和畸变", "权重", "权重和入瞳", "权重和畸变", "三项联调")
    c = result["counts"]
    page = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>相机与材料权重对照</title>
<style>
body{margin:32px auto;padding:0 18px;max-width:1160px;color:#203749;font:15px/1.65 system-ui,sans-serif}
p{max-width:78ch}h1{font-size:26px}h2,summary{font-weight:650;font-size:19px;margin:24px 0 8px}
a{color:#006c78}div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;
font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px 9px;border-bottom:1px solid #dfe7e9}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}
th{background:#eaf0f2}summary{cursor:pointer}small{color:#486371}b{color:#ac422d}
</style><h1>入瞳、镜头畸变与近远侧材料权重</h1>""",
            f'<p>{c["shots"]} 镜 · {c["frames"]:,} 次曝光 · {c["rows"]:,} 条材料读点 · {len(windows)} 个原重点段</p>',
            '<p>每项改动都和共用机座对照比较。登记版用于检查换版风险。数值越小越好。'
            '持续退化按相对登记版的同一指标连续至少六次曝光超限统计。</p>']
    stalled = result["stop"].get("cost_progress_stagnation_without_convergence", 0)
    if stalled:
        page.append(f'<p><b>{stalled} 次求解因代价改善停滞而停止，未达到收敛判据。</b>'
                    '公共光学取一步有界调整，随后重拟合每镜 PTZ。原登记保持不变。</p>')

    def table(header, rows):
        page.append("<div><table><thead><tr>"+"".join("<th>"+escape(s)+"</th>" for s in header)+"</tr></thead>")
        for row in rows:
            values = ["—" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
            page.append("<tr>"+"".join("<td>"+escape(v)+"</td>" for v in values)+"</tr>")
        page.append("</table></div>")

    data = result["tables"]["all"]
    fail = {r["model"]:r for r in result["outcomes"] if r["reference"]=="baseline"}
    table(("方案", "右端间距 px", "近板 P95 px", "远板 P95 px", "固定点 cm", "推算点 cm", "仍达 14 px", "持续退化镜头"),
          [[labels[i], data["right_px"]["p50"][i], data["board_near"]["p95"][i], data["board_far"]["p95"][i],
            data["fixed_cm"]["p50"][i], data["inferred_cm"]["p50"][i], fail[m]["residual"] if i else
            sum(w[m]>=14 for w in windows), fail[m]["shots"] if i else None] for i,m in enumerate(MODELS)])
    page.append('<p>除标为 P95 的列外，误差均取逐曝光中位数。'
                '<a href="outcomes.csv">按两个参照查看退化统计</a> · <a href="regressions.csv">逐段定位</a></p>')
    page.append('<details open><summary>哪些圈距偏差能靠光学调整缩小</summary>'
                '<p>各列是同一批命中曝光的间距误差中位数，单位 px。最后一列在共用机座对照处线性化，'
                '允许每帧单独选择最有利的光学变化，给出乐观估计。表中权重列仅调整近远侧权重。</p>')
    table(("节目 / 镜头", "原片起点", "方向", "命中", *labels[:6], labels[-1], "一阶乐观值"),
          [[r["programme"]+" / "+r["shot"], r["start_time"], r["axis"], r["hits"],
            *(r[m] for m in (*MODELS[:6],MODELS[-1])), b["optimistic"]] for r,b in zip(windows,bounds)])
    page.append('<p><a href="windows.csv">全部组合与原片 PTS</a> · <a href="leverage.csv">逐曝光估计与实算偏差</a></p></details>')
    page.append('<details><summary>近侧材料权重至少翻倍的曝光</summary>'
                '<p>近远两侧各自按有读点的曝光统计，单位 px。各方案使用相同曝光集合。</p>')
    sub = result["tables"]["near_sparse"]
    table(("方案", "近板", "近板 P95", "远板", "远板 P95", "近侧广告", "远侧广告"),
          [[name, *[sub[k][q][i] for k in ("board_near", "board_far") for q in ("p50", "p95")],
            sub["ad_near"]["p50"][i], sub["ad_far"]["p50"][i]] for i,name in enumerate(labels)])
    page.append('<p><a href="weights.csv">核对权重与原片时刻</a></p></details>')
    page.append('<details><summary>同节目跨机位相对圆心分歧</summary>'
                '<p>两圈相对偏移向量的机位间距离，单位 cm。每个机位分别取 X 和 Y 的中位数。'
                '样本少的层仅作定位参考。</p>')
    pairs = defaultdict(dict)
    for row in result["pairs"]:
        if row["programme"] != "all":
            pairs[row["programme"], row["layer"], row["first"], row["second"], row["n1"], row["n2"]][row["model"]] = row
    table(("节目", "层", "机位", "帧数", *labels),
          [[p, layer, a+" / "+b, str(n)+" / "+str(k), *(rows[m]["distance"] for m in MODELS)]
           for (p,layer,a,b,n,k),rows in pairs.items()])
    page.append('<p><a href="pairs.csv">分轴与等镜头统计</a> · <a href="views.csv">同像素重算</a></p></details>')
    page.append('<p><a href="curves.csv">入瞳与畸变曲线</a> · <a href="metrics.csv">逐镜及分焦段指标</a> · '
                '<a href="points.csv">冰面点</a> · <a href="fits.csv">求解停止原因</a> · '
                '<a href="result.json">完整数据</a></p></html>')
    (out/"index.html").write_text("\n".join(page), encoding="utf-8")
