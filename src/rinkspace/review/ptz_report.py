"""Evidence index, historical replay and a self-contained offline review page."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path

import numpy as np

from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_signals import RULES, analyze, finite, source_time

TITLES = {
    "height": "同列板高", "tip": "靶圈极值", "span": "两圈间距", "edge": "轮廓法向",
    "print": "广告轮廓", "fixed": "固定点", "fixed_aux": "未参加拟合的角点", "fixed_cm": "冰面交点", "activity_cm": "活动区反投",
    "candidate_cm": "共享机位反投", "change_cm": "换版反投", "regression": "同像素退化",
    "clock": "曝光时刻映射", "repeat": "画面重复", "pulse": "局部回摆", "reversal": "连续反向回摆",
    "speed": "速度残差", "normal_speed": "单方向速度", "drift": "持续速度偏差", "invalid": "物理包络", "midpoint": "帧间弯曲",
    "stripe": "围挡色带", "missing": "投影附近缺读点", "no_rows": "整帧无材料行",
    "unknown": "未配对色带", "conflict": "颜色与梯度冲突"
}
UNITS = {**{k: "cm" for k in ("fixed_cm", "activity_cm", "candidate_cm", "change_cm")},
         "reversal": "px/帧²", "pulse": "px/帧²", "drift": "px/帧", "speed": "px/帧",
         "normal_speed": "px/帧", "missing": "处", "unknown": "列", "clock": "步", "invalid": "", "repeat": "", "no_rows": ""}
MOUNTS = {"main": "主", "secondary": "副", "end": "端"}


def csv_file(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fields or list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    return dict(n=len(valid), p50=finite(np.median(valid)) if len(valid) else None,
                p95=finite(np.percentile(valid, 95)) if len(valid) else None,
                over10=int(np.sum(valid > 10)), over20=int(np.sum(valid > 20)))


def check_cases(path, items, incidents):
    if path is None:
        return []
    cases = read(path)
    require(cases["schema"] == "rinkspace.ptz-review-cases/1", "case list")
    shots = {(w["programme"], w["shot"]): (w, d) for w, d in items}
    results = []
    for case in cases["cases"]:
        key = (case["programme"], case["shot"])
        if key not in shots:
            continue
        w, d = shots[key]
        require(w["tb"] == cases["time_base"], "case time base")
        with np.load(d / "signals.npz") as z:
            keys, offsets, data = z["keys"], z["offsets"], z["data"]
        with np.load(d / "pixels.npz") as z:
            pts = z["pts"]
        relevant = [r for r in incidents if (r["programme"], r["shot"]) == key and
                    r["kind"] == case["kind"] and r["label"] in case["labels"]]
        for t in case["pts"]:
            require(t in pts, (key, t))
            j = int(np.searchsorted(pts, t))
            rec = dict(title=case["title"], programme=key[0], shot=key[1], pts=t,
                       time=source_time(t, w["tb"]), kind=case["kind"])
            for col, state in enumerate(("current", "previous"), 1):
                vals = []
                hits = []
                for ix, (kind, label) in enumerate(keys):
                    if kind != case["kind"] or label not in case["labels"]:
                        continue
                    table = data[offsets[ix]:offsets[ix+1]]
                    x = table[table[:, 0] == j, col]
                    if len(x) and np.isfinite(x[0]):
                        vals.append(float(x[0]))
                        if abs(x[0]) >= RULES[kind][0] and any(
                            r["state"] == state and r["label"] == label and r["start"] <= t <= r["end"]
                            for r in relevant
                        ):
                            hits.append(str(label))
                rec[state] = "检出" if hits else ("未触发" if vals else "证据不足")
                rec[state+"_value"] = finite(max(vals, key=abs)) if vals else None
                rec[state+"_hits"] = ", ".join(hits)
            results.append(rec)
    return results


def routing(item):
    k, n, v = item["kind"], item["hits"], abs(item["median"])
    if item["state"] == "previous":
        return "历史对照"
    if k in ("conflict", "missing", "no_rows", "unknown", "fixed_aux"):
        return "补查读点"
    if k in ("candidate_cm", "change_cm", "activity_cm"):
        return "反投分歧"
    if k in ("drift", "speed", "pulse", "reversal", "normal_speed", "clock", "repeat", "invalid", "midpoint"):
        return "运动与时钟"
    if k == "fixed_cm" or (k == "span" and n >= 10) or (k == "height" and n >= 20):
        return "优先核对"
    if k in ("fixed", "edge", "print") and n >= 18 and v >= 10:
        return "优先核对"
    return "局部偏差"


def action(k):
    if k in ("span", "tip"):
        return "按原片亮度复读两端，核对同焦段相邻靶圈与遮挡提示"
    if k in ("stripe", "conflict", "height"):
        return "核实色带边界、远近板和门洞，再比较同列顶底"
    if k in ("candidate_cm", "activity_cm", "change_cm", "fixed_cm"):
        return "核对交点身份与方向灵敏度，保留两组反投坐标"
    if k in ("clock", "midpoint", "repeat", "invalid"):
        return "查原片节奏与镜内支持时刻，切点两边分别处理"
    if k in ("speed", "pulse", "reversal", "drift", "normal_speed"):
        return "回查同镜背景纹理与投影位移，检查摇摄和变焦相位"
    if k in ("unknown", "missing", "no_rows"):
        return "从原片扩大检索，核实遮挡与材料归属"
    return "同像素复算后核实轮廓身份、局部支撑与相邻材料"


def consolidate(events):
    by_key = defaultdict(list)
    for r in events:
        k = r["kind"]
        r.update(route=routing(r), action=action(k), unit=UNITS.get(k, "px"))
        r["zoom_bin"] = round(2*math.log2(max(1, r["fx"])/2000))
        by_key[(r["state"], k, r["label"], r["mount"], r["epoch"], r["zoom_bin"])].append(r)
    cohorts = []
    for cid, (key, items) in enumerate(by_key.items(), 1):
        for r in items:
            r["cohort"] = cid
        best = max(items, key=lambda x: x["score"])
        cohorts.append(dict(cohort=cid, state=key[0], kind=key[1], label=key[2], mount=key[3], epoch=key[4],
                            zoom_bin=key[5], programmes=len({r["programme"] for r in items}),
                            shots=len({(r["programme"], r["shot"]) for r in items}), segments=len(items),
                            hits=sum(r["hits"] for r in items), positive=sum(r["median"] > 0 for r in items),
                            peak_programme=best["programme"], peak_shot=best["shot"], peak=best["peak"]))
    return cohorts


def queue(events):
    # Collapse repeated measurements of one world entity. Cohorts retain the lens/mount split.
    groups = defaultdict(list)
    for r in events:
        route, k, n = r["route"], r["kind"], r["hits"]
        if route == "历史对照":
            continue
        label = r["label"]
        if route == "优先核对":
            if k == "span":
                label = label.rsplit(".", 1)[0]
            family = (k, label)
        elif route == "反投分歧" and n >= 20 and abs(r["median"]) >= 15:
            family = (k, r["mount"]+" · "+label)
        elif k == "invalid" or (k == "reversal" and n >= 4) or (k == "conflict" and n >= 20):
            family = (k, r["mount"] if k == "reversal" else label)
        else:
            continue
        groups[family].append(r)
    ranked = []
    for (kind, name), items in groups.items():
        lead = max(items, key=lambda r: (not r.get("mask_hint"), r["score"]))
        count = len({r["programme"] for r in items})
        if kind in ("edge", "print", "fixed") and count < 2:
            continue
        score = min(25, max(r["score"] for r in items)) + 3*count
        score += {"span": 18, "fixed_cm": 24, "height": 9, "invalid": 50, "activity_cm": 8,
                  "missing": -12, "no_rows": -6}.get(kind, 0)
        ranked.append(dict(kind=kind, subject=name, programmes=count, segments=len(items),
                           hits=sum(r["hits"] for r in items), rank=round(score, 2), lead=lead["id"],
                           cohorts=sorted({r["cohort"] for r in items})))
    return sorted(ranked, key=lambda r: -r["rank"])


def report(out, items, cases=None):
    incidents, inventory, all_frames = [], [], defaultdict(list)
    for no, (w, dest) in enumerate(items, 1):
        rows, frames, info = analyze(w, dest)
        geo, raw = read(dest / "geometry.json"), read(dest / "pixels.json")
        keys = list(frames)
        with (dest / "frames.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["source_time"]+keys)
            for row in zip(*frames.values()):
                writer.writerow([source_time(row[0], w["tb"])]+[finite(x) if isinstance(x, np.floating)
                                 else int(x) for x in row])
        for k, v in frames.items():
            all_frames[k].append(v)
        flat = dict(programme=w["programme"], shot=w["shot"], mount=w["mount"], epoch=w["epoch"],
                    first_pts=int(frames["pts"][0]), last_pts=int(frames["pts"][-1]),
                    tb="/".join(map(str, w["tb"])), frames=geo["frames"], model_samples=raw["model_samples"],
                    invalid=raw["invalid"], active=geo["accepted"], unresolved=geo["unresolved"],
                    reseeded=geo["reseeded"], gates=raw["gates"], gate_rows=geo["gate_rows"],
                    tracked=raw["tracked"], probes=raw["probes"], missing=int((frames["rows"] == 0).sum()),
                    ice=int((frames["ice_count"] > 0).sum()), source=w["source"], source_sha256=w["source_sha256"],
                    camera_sha256=w["camera_sha256"], prior_sha256=w.get("prior_sha256"),
                    field=w["field"], packet_sha256=w["packet_sha256"], path=str(dest), **geo["changes"], **info)
        inventory.append(flat)
        for event in rows:
            event["id"] = len(incidents)+1
            incidents.append(event)
        if no % 10 == 0:
            print("summarized", no, flush=True)
    # Historical times are first opened here, after every shot detector has finished.
    controls = check_cases(cases, items, incidents)
    cohorts = consolidate(incidents)
    inbox = queue(incidents)
    totals = {k: sum(r[k] for r in inventory) for k in
              ("frames", "model_samples", "invalid", "active", "unresolved", "reseeded", "gates", "gate_rows",
               "tracked", "probes", "missing", "ice", "motion_supported", "normal_only", "verified_tips")}
    totals.update(programmes=len({r["programme"] for r in inventory}), shots=len(inventory),
                  auxiliary=sum(r["auxiliary"] for r in inventory),
                  old_missing=sum(r["comparison"] == "unavailable" for r in inventory),
                  routes=dict(Counter(r["route"] for r in incidents)))
    for key in ("candidate_cm", "activity_candidate_cm", "activity_prior_cm", "prior_cm", "cm_per_v"):
        totals[key] = summary(np.concatenate(all_frames[key]))
    totals["cases_sha256"] = digest(cases) if cases else None
    save_json(out / "summary.json", dict(totals=totals, shots=inventory, cases=controls, queue=inbox))
    csv_file(out / "shots.csv", [{k: v for k, v in s.items() if k != "pairs"} for s in inventory])
    csv_file(out / "events.csv", incidents)
    csv_file(out / "cohorts.csv", cohorts)
    csv_file(out / "queue.csv", inbox)
    if cases:
        csv_file(out / "history.csv", controls)
    page = dashboard(totals, inventory, incidents, controls, inbox)
    (out / "index.html").write_text(page, encoding="utf-8")
    print(out / "index.html", flush=True)

def dashboard(totals, inventory, events, cases, inbox):
    def link(path, caption):
        return '<a href="' + escape(Path(path).as_uri(), quote=True) + '">' + escape(caption) + '</a>'

    def local(s):
        return escape(str(s))

    head = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RinkSpace · 共同场地与 PTZ 审阅</title>
<style>
:root{--ink:#142f41;--line:#d9e4e7;--sea:#016a68;--soft:#587080}
*{box-sizing:border-box}body{background:#f3f6f6;color:var(--ink);font:15px/1.6 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1380px;margin:auto;padding:30px 4vw 60px}
header{background:#123144;color:white;padding:26px 4vw 32px;border-bottom:5px solid #39b4a8}
header div{max-width:1270px;margin:auto}header small{color:#95ded5;letter-spacing:3px}h1{font-size:29px;margin:6px 0}h2{font-size:19px;margin:30px 0 10px}p{margin:6px 0}
a,button{color:var(--sea);text-underline-offset:3px}button{cursor:pointer}button,select,input{font:inherit;border-radius:6px;border:1px solid #bfd0d6;padding:6px 11px;background:white}
button:hover{background:#e4f8f3}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.grid div,.box{padding:16px 18px;background:white;border:1px solid var(--line);border-radius:10px;overflow:auto}
.grid b{display:block;font-size:27px;font-weight:600;letter-spacing:-.7px}
.grid span,.dim,summary{color:var(--soft)}.tag{color:#995216;background:#fff4df;padding:2px 6px;border-radius:4px}
table{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:9px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--soft);background:#f8fbfc}
tbody tr:hover{background:#f5faf9}summary{cursor:pointer}summary:hover{color:var(--sea)}
details{margin:12px 0}code,.num{font-family:Consolas,monospace}code{word-break:break-all}nav{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:14px 0}
#trace{border-left:3px solid #12958c;background:#ebf7f4;padding:10px 18px;overflow-wrap:anywhere}
#trace:empty{display:none}.warn{color:#a85817}.good{color:#016a68}.n{color:#6d8088}
</style><header><div><small>RINKSPACE　/　PTZ AUDIT</small><h1>共同场地与时变相机审阅</h1>
<p>按原片时钟定位。所有记录保留在本地，冻结场地与登记相机维持原状。</p></div></header><main>"""
    out = [head, '<section class="grid">']
    for name, v in [("节目 / 镜头", f'{totals["programmes"]} / {totals["shots"]}'),
                    ("原片曝光", f'{totals["frames"]:,}'), ("材料读点", f'{totals["active"]:,}'),
                    ("合并待查项", len(inbox)), ("旧包缺失镜头", totals["old_missing"])]:
        out.append(f"<div><span>{name}</span><b>{v}</b></div>")
    transitions = totals["frames"]-totals["shots"]
    no_motion = transitions-totals["motion_supported"]-totals["normal_only"]
    out.append('</section><h2>先看这几项</h2><section class="box">')
    out.append(f'<p>镜内相邻曝光共 {transitions:,} 对，光流支持 {totals["motion_supported"]:,} 对，'
               f'另有 {totals["normal_only"]:,} 对只核对了轮廓法向，{no_motion:,} 对缺少可靠位移。'
               f'当前材料包有 {totals["missing"]:,} 帧无有效行。</p>')
    out.append('<p>同一实体的重复信号已合并。每项展示一段代表证据，点击名称可查同组片段。排位同时考虑偏差幅度、持续帧数和节目数。</p>')
    out.append('<p class="dim">活动区取人物框底部中点作代理。candidate 指同场地另一组相机，prior 指旧版本。'
               '候选间反投差用来显示位置敏感度。颜色与梯度冲突的边界另列。</p>')
    out.append('<div id="rank"></div><p><button id="more">展开全部待查项</button></p></section>')
    if cases:
        out.append('<h2>历史问题复查</h2><section class="box"><p>检测结束后才按指定材料、原片 PTS 和信号核对。'
                   '旧列为对照相机在同批像素上的复算。空白表示该路证据不足，蓝带与红中线分别计。</p>')
        out.append('<table><thead><tr><th>部位</th><th>原片时间</th><th>PTS</th><th>旧相机</th><th>登记相机</th></tr></thead><tbody>')
        for r in cases:
            out.append(f'<tr><td>{local(r["title"])}</td><td>{r["shot"].upper()}　{r["time"]}</td><td>{r["pts"]}</td>')
            for state in ("previous", "current"):
                val = r[state+"_value"]
                text = "—" if val is None else f'{val:+.2f} {UNITS.get(r["kind"], "px")}'
                color = "warn" if r[state] == "检出" else "dim"
                out.append(f'<td class="{color}">{r[state]}　{text}</td>')
            out.append('</tr>')
        out.append('</tbody></table></section>')
    out.append("""<h2 id="detail">片段与证据</h2><section class="box">
<p>时间为原片分秒。命中帧数与片段所跨总帧数分列，方向按画面向右、向下为正。曲线法向取 (−dy, dx)，回摆中位数取绝对幅度。</p>
<nav><select id="pg" aria-label="节目"></select><select id="route" aria-label="分类"></select>
<input id="search" placeholder="实体、镜头或原片时间" aria-label="筛选"><button id="reset">清空筛选</button><span id="count"></span></nav>
<div id="trace"></div><div id="table"></div>
<nav><button id="back">上一页</button><button id="next">下一页</button></nav></section>
<h2>覆盖与来源</h2><section class="box">""")
    for name in dict.fromkeys(x["programme"] for x in inventory):
        ss = [r for r in inventory if r["programme"] == name]
        out.append(f'<details><summary>{local(name)}　{len(ss)} 镜　{sum(x["frames"] for x in ss):,} 帧</summary>')
        out.append('<p>原片　<code>'+local(ss[0]["source"])+'</code></p><p>登记相机 SHA256　<code>'+local(ss[0]["camera_sha256"])+'</code></p>')
        out.append('<table><tr><th>镜头</th><th>曝光</th><th>有冰面点</th><th>光流支持</th><th>另有法向</th><th>无材料行</th><th>旧包</th><th>逐帧</th><th>来源</th></tr>')
        for s in ss:
            base = Path(s["path"])
            status = {"none":"未指定","identical":"同包","union":"并集","unavailable":"缺包"}[s["comparison"]]
            out.append(f'<tr><td>{s["shot"].upper()} · {local(s["mount"])}</td><td>{s["frames"]}</td>'
                       f'<td>{s["ice"]}</td><td>{s["motion_supported"]}</td><td>{s["normal_only"]}</td><td>{s["missing"]}</td>'
                       f'<td>{status}</td><td>{link(base/"frames.csv", "CSV")}</td><td>{link(base/"source.json", "JSON")}</td></tr>')
        out.append('</table></details>')
    out.append('</section><nav>')
    for name, text in [("summary.json","摘要"), ("queue.csv","待查项"), ("events.csv","所有片段"),
                       ("cohorts.csv","机位与焦段分组"), ("shots.csv","各镜覆盖")]:
        out.append(f'<a href="{name}">{text}</a>')
    out.append('</nav></main><script>')
    meta = {r["programme"]+"/"+r["shot"]: Path(r["path"]).as_uri() for r in inventory}
    data = dict(rows=events, queue=inbox, meta=meta, titles=TITLES, mounts=MOUNTS)
    out.append("const DATA=" + json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c") + ";")
    out.append(SCRIPT)
    return "".join(out)


SCRIPT = r"""
const $=id=>document.getElementById(id),{rows,queue,meta,titles,mounts}=DATA;
let curr=0, filter=null, expanded=false, selected=[];
const sorted=[...rows].sort((a,b)=>b.score-a.score);
function node(tag,text,parent){const e=document.createElement(tag);e.textContent=text;parent.append(e);return e}
function btn(text,fn,p){const b=node("button",text,p);b.onclick=fn;return b}
function table(id,cols){const box=$(id);box.replaceChildren();const t=node("table","",box),h=node("tr","",node("thead","",t));cols.forEach(x=>node("th",x,h));return node("tbody","",t)}
const fmt=x=>(x>0?"+":"")+x.toFixed(2);
const who=e=>e.programme.replace(/_sp$/,"").replaceAll("_"," ")+" · "+e.shot.toUpperCase()+" · "+(mounts[e.mount]||e.mount);
const magnitude=e=>fmt(e.median)+" "+e.unit;
function trace(e){
 const p=$("trace");p.replaceChildren();node("b",who(e)+"　"+titles[e.kind]+"　"+e.label,p);
 const dir=meta[e.programme+"/"+e.shot];
 node("p","原片 "+e.start_time+" – "+e.end_time+"　峰值 "+e.peak_time+"　PTS "+e.peak+
 "　"+fmt(e.extreme)+" "+e.unit+"　焦距约 "+e.fx+" px　"+e.epoch,p);
 const detail=[];
 if(e.row!=null)detail.push((["tip","span"].includes(e.kind)?"tips 表行 ":"观测样例行 ")+e.row+"　("+e.u+", "+e.v+")");
 if(e.dx!=null)detail.push("原片减投影 ("+e.dx+", "+e.dy+") px");
 if(e.width!=null)detail.push("过渡宽度 "+e.width+" px");
 if(e.hint!=null&&["span","tip"].includes(e.kind))detail.push("同帧梯度法 "+fmt(e.hint)+" px");
 if(e.support!=null)detail.push((e.kind==="span"?"峰值帧在遮挡提示区外的端点数 ":"峰值帧支持量 ")+e.support);
 if(e.mask_hint)detail.push("该样例落入遮挡提示区");
 if(e.peer!=null)detail.push("另一版可配对 "+e.paired+" 帧，中位 "+fmt(e.peer)+" "+e.unit);
 if(detail.length)node("p",detail.join("　·　"),p);
 node("p",e.action,p);
 if(e.path)node("code",e.path+"　"+e.material,p);
 const nav=node("nav","",p);for(const [name,cap] of [["frames.csv","逐帧数据"],["source.json","绑定与原片路径"],["paths.json","实体索引"]])node("a",cap,nav).href=dir+"/"+name;
}
function rank(){
 const body=table("rank",["检查","实体 / 位置","涉及节目","代表片段","中位偏差","检出帧"]);
 for(const g of queue.slice(0,expanded?queue.length:7)){
 const e=rows[g.lead-1],r=node("tr","",body);node("td",titles[g.kind],r);
 btn(g.subject,()=>{reset();filter=new Set(g.cohorts);draw();trace(e);$("detail").scrollIntoView()},node("td","",r));
 [g.programmes,who(e)+"　"+e.start_time+" – "+e.end_time,magnitude(e),e.hits+" / "+e.total].forEach(v=>node("td",v,r));
 }
 $("more").hidden=queue.length<=7;$("more").textContent=expanded?"只看前七项":"查看全部 "+queue.length+" 项";
}
function options(id,first,values){
 const s=$(id);node("option",first,s).value="";for(const v of new Set(values))node("option",v,s).value=v;
}
function reset(){curr=0;filter=null;$("pg").value=$("route").value=$("search").value="";$("trace").replaceChildren()}
function draw(){
 const pg=$("pg").value,route=$("route").value,q=$("search").value.toLowerCase().trim();
 selected=sorted.filter(e=>(!filter||filter.has(e.cohort))&&(!pg||e.programme===pg)&&
 (!route||e.route===route)&&[who(e),e.label,titles[e.kind],e.peak_time,e.start_time,e.end_time,e.peak].join(" ").toLowerCase().includes(q));
 const body=table("table",["定位","分类","节目与机位","实体","原片区间","中位偏差","命中 / 总帧"]);
 for(const e of selected.slice(curr,curr+25)){
 const r=node("tr","",body);btn(e.peak_time,()=>{trace(e);$("trace").scrollIntoView({block:"nearest"})},node("td","",r));
 [e.route,who(e),titles[e.kind]+" · "+e.label,e.start_time+" – "+e.end_time,magnitude(e),e.hits+" / "+e.total].forEach(v=>node("td",v,r));
 }
 $("count").textContent=(filter?"组内　":"")+(selected.length?curr+1:0)+"–"+Math.min(curr+25,selected.length)+" / "+selected.length;
 $("next").disabled=curr+25>=selected.length;$("back").disabled=curr===0
}
options("pg","全部节目",rows.map(x=>x.programme));options("route","全部分类",rows.map(x=>x.route));
for(const id of ["pg","route","search"])$(id).oninput=()=>{curr=0;$("trace").replaceChildren();draw()};
$("reset").onclick=()=>{reset();draw()};$("more").onclick=()=>{expanded=!expanded;rank()};
$("back").onclick=()=>{curr=Math.max(0,curr-25);draw()};$("next").onclick=()=>{curr+=25;draw()};
rank();draw()
</script></html>"""
