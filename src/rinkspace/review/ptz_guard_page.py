"""One review decision per shot with compact windows and an auditable denominator."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np

from .ptz_audit import save_json
from . import ptz_conflicts
from .ptz_guard_report import NAMES, alerts, gate, replay_key, tracks
from .ptz_inputs import digest, read, require
from .ptz_profiles import valid
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, grouped, source_time


def summary(groups):
    out = {}
    for name, values in groups.items():
        a = np.vstack(values)
        ok = np.isfinite(a).all(1)
        rec = dict(rows=len(a), missing=int((~ok).sum()))
        if ok.any():
            quantiles = np.percentile(abs(a[ok]), [50, 95, 99, 100], axis=0)
            for i, key in enumerate(NAMES):
                rec[key] = dict(zip(("p50", "p95", "p99", "max"), map(finite, quantiles[:, i])))
        out[name] = rec
    return out


def windows(pts, hits):
    """Merge adjacent exposures only inside one shot; preserve all underlying causes."""
    slots = {int(t):i for i, t in enumerate(pts)}
    runs = []
    for h in sorted(hits, key=lambda v:v["start"]):
        start, end = slots[h["start"]], slots[h["end"]]
        if runs and start <= runs[-1][1]+1:
            runs[-1][1] = max(end, runs[-1][1])
            runs[-1][2].append(h)
        else:
            runs.append([start, end, [h]])
    for start, end, items in runs:
        peak = max(items, key=lambda v:v["peak"])
        yield dict(start=int(pts[start]), end=int(pts[end]), exposures=end-start+1,
                   pts=peak["pts"], evidence=peak["evidence"], rule=peak["rule"],
                   peak=peak["peak"], against=peak["against"], pid=peak.get("pid"),
                   label=peak.get("label"), rules=" ".join(sorted({h["rule"] for h in items})))


def analyze(job, tables, groups, manifest, spec):
    item, dest, _ = job
    w, src, _, revision, *_ = item[0]
    require(valid(dest, "replay", replay_key(job)), "stale evaluation")
    key = dict(programme=w["programme"], shot=w["shot"])
    status = read(dest/"guarded.json")
    labels = read(src/"paths.json")
    z = load_file(dest/"replay.npz")
    e = load_file(revision/"evaluation.npz")
    old = load_file(item[1]/"tracks.npz")
    a = tracks(old)
    raw = load_file(dest/"border.npz")
    b = tracks(raw)
    for sample, source in ((a, old), (b, raw)):
        sample["station"] = source["station"][sample["row"]]
    pts = z["pts"]
    n = len(pts)
    require(pts.dtype.kind in "iu" and z["names"].tolist() == list(NAMES)
            and np.array_equal(e["row"], z["row"]) and np.array_equal(pts, e["pts"])
            and len(e["row"]) == status["rows"] and len(b["row"]) == status["extra"]
            and len(a["row"]) == status["edges"], "guard population")
    tag = key["programme"]+"/"+key["shot"]
    files = ["guarded", "border", "replay"]+(["expanded"] if status["extra"] else [])
    manifest[tag] = dict(pts=[int(pts[0]), int(pts[-1])], tb=w["tb"], parent=job[2],
                         hashes={v:read(dest/(v+".json"))["sha256"] for v in files},
                         camera=w["camera_sha256"], source=w["source_sha256"], field=w["field"])
    supported = e["kind"] == 1
    for name, use in (("supported", supported), ("horizontal", supported & (abs(e["normal"][:, 0]) >= .85)),
                      ("other", supported & (abs(e["normal"][:, 0]) < .85)),
                      ("near", supported & e["near"]), ("far", supported & ~e["near"]),
                      ("fixed", e["kind"] == 2), ("repaired", e["kind"] >= 3)):
        groups[name].append(z["errors"][use])
    for name in ("track", "border", "relative", "flow", "speed", "acc", "midpoint"):
        groups[name].append(z[name][:-1] if name in ("speed", "midpoint") else z[name])
    back, examined = ptz_conflicts.visibility(job, e, a, b)
    tables["visibility"].extend(back)
    hits = list(alerts(w, labels, e, a, b, z))+list(ptz_conflicts.hidden_alerts(back))
    tables["alerts"].extend(dict(**key, time=source_time(h["pts"], w["tb"]), **h) for h in hits)
    current = [h for h in hits if h["candidate"] == "guarded"]
    if w["field"] == spec.get("field"):
        tables["conflicts"].extend(ptz_conflicts.conflicts(job, e, old, b, spec["groups"]))
        tests = [p for pg, shot, p in spec.get("polarity", []) if pg == w["programme"] and shot == w["shot"]]
        tables["polarity"].extend(ptz_conflicts.polarity(job, e, tests))
    cases = [(t, p, tag) for pg, shot, t, p, tag in spec.get("examples", [])
             if pg == w["programme"] and shot == w["shot"]]
    # Automatically include the most severe direct visual miss and relative
    # loss per shot, even on a new event with no named controls.
    controls = set(cases)
    for relative in (False, True):
        candidates = [h for h in current if h["evidence"] in ("supported", "track", "border") and
                      (h["against"] != "absolute") == relative]
        if candidates:
            h = max(candidates, key=lambda v:v["peak"])
            entry = h["pts"], h["pid"], h["evidence"]
            if entry not in cases:
                cases.append(entry)
    for r in ptz_conflicts.evidence(job, e, old, b, cases, dest.parents[1]):
        r["source"] = "control" if (r["pts"], r["pid"], r["evidence"]) in controls else "automatic"
        tables["examples"].append(r)
    review = list(windows(pts, current))
    tables["queue"].extend(dict(**key, time=source_time(v["pts"], w["tb"]), **v) for v in review)
    def count(f):
        return np.bincount(f, minlength=n)
    before = count(e["frame"])
    edge, border = count(a["frame"]), count(b["frame"])
    nr = count(e["frame"][supported])
    seen_x = count(e["frame"][supported & (abs(e["normal"][:, 0]) >= .85)])+edge+border
    present = nr+edge+border
    state, flags = gate(z, current, (present > 0) & (seen_x > 0))
    info = dict(**key, mount=w["mount"], state=state, flags=" ".join(flags), windows=len(review),
                frames=n, intermediate=n-1, no_evidence=int((present == 0).sum()), no_x=int((seen_x == 0).sum()),
                backface=len(back), **{"print_"+k:v for k, v in examined.items()},
                no_motion=int(np.isnan(z["speed"][:-1, -1]).sum()), invalid=int(z["invalid"].sum()),
                **{k:status[k] for k in ("rows", "edges", "extra", "tips", "protected", "cuts", "reason",
                                         "initial", "final", "steps", "accepted", "control_stop")})
    for tag in sorted(set(raw["reasons"])):
        info["border_"+tag] = int((raw["reason"] == list(raw["reasons"]).index(tag)).sum())
    tables["shots"].append(info)
    flag = np.zeros(n, bool)
    for v in review:
        flag[(pts >= v["start"]) & (pts <= v["end"])] = True
    values = [grouped(e["frame"][supported], abs(z["errors"][supported, j]), n)[0] for j in range(len(NAMES))]
    for i, t in enumerate(pts):
        tables["frames"].append(dict(**key, pts=int(t), time=source_time(t, w["tb"]),
                rows=int(before[i]), supported=int(nr[i]), track_count=int(edge[i]), border=int(border[i]),
                x_points=int(seen_x[i]), alarm=int(flag[i]), motion=finite(z["speed"][i, -1]),
                midpoint=finite(z["midpoint"][i, -1]), invalid=int(z["invalid"][i, :, -1].sum()),
                **{name:finite(value[i]) for name, value in zip(NAMES, values)}))
    for j, ix in enumerate(b["row"]):
        tables["border"].append(dict(**key, pts=int(pts[b["frame"][j]]), pid=int(b["path"][j]),
                path=labels[b["path"][j]][0], seed=int(pts[raw["seed_frame"][ix]]), index=int(ix),
                u=finite(b["uv"][j, 0]), v=finite(b["uv"][j, 1]), width=finite(raw["width"][ix]),
                samples=int((raw["raw"][ix, 1] >= 0).sum()),
                **{name:finite(z["border"][j, k]) for k, name in enumerate(NAMES)}))


def report(tasks, out):
    groups, manifest = defaultdict(list), {}
    tables = {k:[] for k in ("shots", "frames", "alerts", "queue", "border", "visibility", "conflicts",
                            "examples", "polarity")}
    config = Path(tasks[0][0][0][0]["registration"]).parents[2]/"ptz_conflicts.json"
    spec = read(config) if config.is_file() else {}
    require(not spec or spec.get("schema") == "rinkspace.ptz-conflicts/1", "conflict controls")
    for job in tasks:
        analyze(job, tables, groups, manifest, spec)
    tables["sensitivity"] = ptz_conflicts.sensitivity(tables["conflicts"])
    families = defaultdict(list)
    for v in tables["queue"]:
        families[v["label"] or "movement"].append(v)
    tables["families"] = []
    for label, hits in sorted(families.items(), key=lambda pair:-len(pair[1])):
        h = max(hits, key=lambda v:v["peak"])
        tables["families"].append(dict(label=label, windows=len(hits), exposures=sum(v["exposures"] for v in hits),
                     shots=len({(v["programme"], v["shot"]) for v in hits}), programme=h["programme"],
                     shot=h["shot"], pts=h["pts"], peak=h["peak"], rule=h["rule"]))
    shots = tables["shots"]
    counts = Counter((h["candidate"], h["against"], h["evidence"], h["rule"]) for h in tables["alerts"])
    tables["counts"] = [dict(candidate=j, against=k, evidence=v, rule=r, count=n)
                        for (j, k, v, r), n in sorted(counts.items())]
    for name, rows in tables.items():
        csv_file(out/(name+".csv"), rows)
    totals = {k:sum(x[k] for x in shots) for k in ("frames", "intermediate", "no_evidence", "no_x",
              "no_motion", "rows", "edges", "extra", "invalid", "protected", "tips", "cuts", "windows",
              "print_packet", "print_track", "print_border", "backface")}
    stats = dict(**totals, shots=len(shots), alerted_frames=sum(r["exposures"] for r in tables["queue"]),
                 states=Counter(x["state"] for x in shots), stops=Counter(x["reason"] for x in shots),
                 metrics=summary(groups))
    save_json(out/"summary.json", stats)
    decisions = {}
    for r in shots:
        key = r["programme"]+"/"+r["shot"]
        decisions[key] = dict(state=r["state"], reasons=r["flags"].split(), windows=r["windows"],
                              candidate_sha256=manifest[key]["hashes"]["guarded"],
                              keep_registered_sha256=manifest[key]["camera"])
    save_json(out/"decisions.json", dict(schema="rinkspace.ptz-screen/1", shots=decisions,
              screened=[k for k, v in decisions.items() if v["state"] == "screened"]))
    page(out, tables, stats)
    files = [k+".csv" for k in tables]+["summary.json", "decisions.json", "index.html"]
    files.extend(v["image"] for v in tables["examples"])
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), shots=manifest,
              diagnostic_spec=digest(config) if spec else None,
              code=digest(Path(__file__)), checks=digest(Path(ptz_conflicts.__file__)),
              reports={k:digest(out/k) for k in files}))
    print("screening", stats["states"], "windows", stats["windows"], flush=True)

def page(out, tables, stats):
    def table(head, rows, ident=""):
        def cells(v, tag):
            return "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in v)
        return (f'<table id="{ident}"><thead><tr>'+cells(head, "th")+"</tr></thead><tbody>"
                +"".join("<tr>"+cells(v, "td")+"</tr>" for v in rows)+"</tbody></table>")
    rows = []
    titles = dict(supported="原支持曲线", horizontal="原横向敏感", other="其他方向", fixed="固定点",
                  repaired="已修订", track="上轮补边", border="本轮边界", relative="相邻补边变化",
                  speed="分区运动", flow="横向光流", midpoint="模型中点")
    for name, title in titles.items():
        m = stats["metrics"][name]
        rows.append([title, m["rows"]-m["missing"], *[m.get(k, {}).get("p95", "—") for k in NAMES]])
    head = ["材料", "有效数", "登记", "修订基线", "上轮补边", "补到边界", "加轨迹约束"]
    states = dict(blocked="拦截", incomplete="证据不足", screened="通过筛查")
    reasons = dict(run="持续退化", spike="单帧退化", absolute="绝对偏差", motion="运动", motion_jump="运动突变",
                   midpoint="帧间中点", invalid="无效姿态", coverage="证据不足", backface="广告背面")
    shot_rows = [[v["programme"], v["shot"], states[v["state"]], v["windows"], v["frames"],
                  v["no_evidence"], v["no_motion"], v["extra"], " · ".join(reasons[r] for r in v["flags"].split())]
                 for v in tables["shots"]]
    queue = sorted(tables["queue"], key=lambda r:-r["peak"])
    records = [[v["programme"], v["shot"], v["time"], v["start"], v["end"], v["exposures"],
                v["label"] or "运动", v["pid"] if v["pid"] is not None else "—", reasons[v["rule"]],
                v["against"], v["peak"] if v["rule"] != "backface" else "—"] for v in queue]
    links = "　".join(f'<a href="{k}.csv">{label}</a>' for k, label in
                    (("queue", "合并区间"), ("shots", "整镜决定"), ("frames", "逐曝光"), ("alerts", "所有报警"),
                     ("counts", "分类统计"), ("border", "边界读数"), ("visibility", "背面错绑"),
                     ("families", "材料归组"), ("conflicts", "同帧冲突"), ("sensitivity", "几何灵敏度"),
                     ("examples", "原画索引"), ("polarity", "字形亮暗方向")))
    gallery = []
    for row in sorted(tables["examples"], key=lambda r:r["source"] != "control"):
        title = escape("　".join(str(row[k]) for k in ("programme", "shot", "time", "pts", "path")))
        file = escape(row["image"])
        gallery.append(f'<details><summary>{title}</summary><a href="{file}"><img loading="lazy" width="100%" src="{file}"></a></details>')
    families = [[r[k] for k in ("label", "windows", "shots", "exposures", "programme", "shot", "pts")]
                for r in tables["families"][:10]]
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>PTZ 局部退化检查</title>
<style>body{{margin:32px auto;padding:0 20px;max-width:1260px;color:#15354a;font:15px/1.6 system-ui}}
a{{color:#00656f}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}}
td,th{{padding:6px 9px;text-align:right;border-bottom:1px solid #ccdce0}}td:first-child,th:first-child{{text-align:left}}
th{{background:#15354a;color:white;position:sticky;top:0}}tr:nth-child(even){{background:#eef5f6}}
input{{font:inherit;padding:5px 10px}}b{{color:#ab4109}}h2{{margin-top:32px}}section{{overflow:auto;max-height:65vh}}
</style><h1>PTZ 逐镜头筛查</h1><p>{stats["shots"]} 镜头，共 {stats["frames"]:,} 次曝光。
<b>拦截 {stats["states"]["blocked"]} 个镜头</b>，另有 {stats["states"]["incomplete"]} 个证据不足。
{stats["windows"]} 个区间覆盖 {stats["alerted_frames"]} 次曝光。保留全部登记相机。</p>
<p>{links}　<a href="summary.json">分位数</a>　<a href="decisions.json">筛查清单</a>　<a href="manifest.json">来源清单</a></p>
<p>发现 {stats["backface"]:,} 行广告背面观测。完整保留输入，对应镜头自动拦截。无报警时还需核对横向约束和分区运动覆盖。</p>
<h2>同一批实测位置上的 95 分位误差，px</h2>{table(head, rows, "metrics")}
<p>后两列共用 {stats["rows"]:,} 行有效原始材料、{stats["edges"]:,} 行连续补边、{stats["extra"]:,} 行边界补测和
{stats["tips"]:,} 行辅助极值点。帧间中点检查模型弯曲程度。分区运动只计有足够图像证据的曝光对。</p>
<h2>高频材料</h2><p>按合并区间的峰值材料归组。一次区间可以同时涉及其他路径。</p>
{table(["峰值材料","区间","涉及镜头","曝光","峰值节目","镜头","PTS"], families, "family")}
<h2>原片核对</h2><p>展开查看原生亮度连续裁片。下排为原画、登记、上轮补边、补到边界、加轨迹约束。
绿圈为局部阅读值，橙点为同一场地位置的投影。probe 含未经旧点确认的边，unverified 为缺少画面支持的旧点。
图注取该路径该组点的绝对法向误差中位数，部分点可在裁片外。自动选图取每镜严重偏差及相对退化峰值，另列专项对照。</p>
<section>{''.join(gallery)}</section>
<h2>需要定位的区间</h2><p>按最严重的一次报警排序。绝对偏差取固定三维位置的法向绝对误差，退化取误差增加量。
同一镜头中相邻报警合并，原片时间指向峰值。判据和全部对照见分类统计与所有报警。</p>
<p><input id="filter" placeholder="筛选节目、镜头或材料" oninput="filterRows(this.value)"></p>
<section>{table(["节目","镜头","峰值时刻","开始 PTS","结束 PTS","曝光","材料","路径","问题","参照","峰值 px"],records,"queue")}</section>
<h2>整镜结论</h2><section>{table(["节目","镜头","结果","区间","曝光","缺读点","缺运动","新增点","原因"],shot_rows,"shots")}</section>
<script>function filterRows(q){{for(const r of document.querySelectorAll('#queue tbody tr,#shots tbody tr'))
r.hidden=!q.toLowerCase().trim().split(/ +/).every(x=>r.innerText.toLowerCase().includes(x)||r.textContent.toLowerCase().includes(x))}}</script></html>"""
    (out/"index.html").write_text(html, encoding="utf-8")
