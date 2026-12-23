"""One source crop per presentation, independently switchable hypotheses and calibrated traces."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from rinkspace.frame_cache import iter_video_frames
from .binding import read
from .contracts import validate, envelope, require, PENDING
from .workflow import _asset, _records, _file
from .execution import replay
from .competition import groups_for, paired_scores
from .proposals import chunk_for, build
from calibration.program_tracking.body_tracking.local_refinement_candidates import (
    equipment,
    project,
    points,
)
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion


def union_bbox(width, height, points, border):
    data = np.concatenate([np.asarray(v, float).reshape(-1, 2) for v in points])
    data = data[np.isfinite(data).all(1)]
    require(len(data) and border >= 0, "no finite projection")
    limit = np.array([width, height])
    a = np.clip(np.floor(data.min(0) - border).astype(int), 0, limit)
    b = np.clip(np.ceil(data.max(0) + border + 1).astype(int), 0, limit)
    require(np.all(b > a), "review targets outside source")
    return list(map(int, [*a, *(b - a)]))


def encode(ext, array):
    success, buf = cv2.imencode(ext, array)
    require(success, "crop encoder")
    return buf.tobytes()


def projection(camera, packet, job, rows, steps):
    ids = np.array(job["ids"])
    motion = ProgrammeMotion.from_exposures(camera, packet)
    time = motion.times[ids]
    ticks = np.interp(np.arange((len(ids) - 1) * steps + 1) / steps, np.arange(len(ids)), time)
    state = motion(ticks)
    j, r = state["joints"] * 1000, state["rotations"]
    steel, local = equipment(packet)
    uv = []
    arm = job["mode"] in ("upper_chain", "coupled")
    for b in range(2):
        pos = points(j[::steps, 4 + b], j[::steps, 7 + b], r[::steps, 7 + b], local[b])
        if arm:
            pos = j[::steps, np.array([13, 16, 18, 20, 25]) + np.array([b, b, b, b, b * 15])]
        uv.append(project(camera.c[rows], pos))
    side = 1 if job["side"] == "R" else 0
    if job["side"] == "both":
        side = int(job.get("curve_side", 0))
    z = j[:, side + 7, 2] + (r[:, side + 7, 2] @ steel[side].T).min(1)
    trace = dict(
        label="腕" if arm else "踝",
        time_ms=((ticks - ticks[0]) * 1000).round(4).tolist(),
        side="LR"[side],
        xyz_mm=j[:, side + (20 if arm else 7)].round(5).tolist(),
        steel_height_mm=z.round(5).tolist(),
        samples_per_interval=steps,
        exposure_pts=camera.pts[rows].astype(int).tolist(),
    )
    return np.stack(uv, axis=1), trace


def overlay(box, coords, reads):
    x, y, w, h = box
    layer = np.zeros((h, w, 4), np.uint8)

    def xy(p):
        return tuple(np.rint(p - [x, y]).astype(int))

    for b, pts in enumerate(coords):
        color = [(255, 225, 71, 255), (40, 157, 255, 255)][b]
        for v in ((0, 1), (1, 2), (3, 4)):
            cv2.line(layer, xy(pts[v[0]]), xy(pts[v[1]]), color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(layer, xy(p), 3, color, -1, cv2.LINE_AA)
        cv2.putText(
            layer, "LR"[b], xy(pts[1] + [4, -5]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    for point in reads:
        if np.isfinite(point).all():
            cv2.drawMarker(layer, xy(point), (183, 255, 83, 255), cv2.MARKER_CROSS, 8, 2, cv2.LINE_AA)
    return layer


def inspect_window(job, rows, stamps, camera, projections):
    anchor = job["frames"].index(job["anchor"])
    chosen = {0: "seam", len(rows) - 1: "seam", anchor: "core"}
    for frame in job.get("review_frames", []):
        chosen.setdefault(job["frames"].index(frame), "peak")
    for row in projections:
        rejected = row["state"] == "rejected"
        if rejected and row.get("screen", {}).get("hits"):
            k = round(row["screen"]["hits"][0]["first"])
            if k in job["ids"]:
                chosen.setdefault(job["ids"].index(k), "rejected")
        m = row.get("measurement", {})
        if m.get("direct"):
            chosen.setdefault(job["raw"][np.argmax(m["direct"])]["i"], "peak")
        if rejected:
            for part in ("exposure", "midpoint"):
                peak = row.get("screen", {}).get("surface", {}).get(part, {}).get("peak")
                if peak and peak["state"] in job["ids"]:
                    chosen.setdefault(job["ids"].index(peak["state"]), "rejected")
    baseline = projections[0].get("measurement", {})
    if baseline.get("direct"):
        chosen.setdefault(job["raw"][np.argmax(baseline["direct"])]["i"], "peak")
    return [(i, role, stamps[int(rows[i])]) for i, role in sorted(chosen.items())]


def read_points(job, i):
    readings = []
    for rec in job["obs"].values():
        row = np.array(rec["target"][i], float)
        readings.extend(list(row[np.isfinite(row).all(1)]))
    for r in job["raw"]:
        if r["i"] == i:
            readings.extend(np.array(r["target"]))
    for r in job.get("arm_observations", []):
        if r["i"] == i:
            readings.append(np.asarray(r["uv"]))
    for r in job.get("detections", []):
        if r.get("i") == i:
            readings.extend(np.asarray(r["uv"]))
    return readings


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#0e1620;color:#e7eef2;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main,header{max-width:1500px;margin:auto;padding:22px 4vw}header{padding-bottom:4px}
small,.dim{color:#9db1c1}h1{font-size:30px;letter-spacing:1px;margin:5px 0}h2{margin:0;font-size:21px}
nav{display:flex;gap:7px;flex-wrap:wrap;margin:14px 0}button,select{background:#1b2b39;color:#d8eafa;border:1px solid #3a5267;padding:8px 14px;border-radius:5px;cursor:pointer}
button:hover,button.active{background:#83e1ce;color:#102d35} .compare{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
figure{margin:0;min-width:0}figcaption{padding:6px 0;font-size:13px;color:#bdd3df}
.image{position:relative;background:#19222a;aspect-ratio:1.04}
img{position:absolute;width:100%;height:100%;inset:0;object-fit:contain}
section{padding:18px;background:#142331;border:1px solid #263d4c;border-radius:8px;margin:15px 0}
.row{display:flex;gap:18px;align-items:center;flex-wrap:wrap;justify-content:space-between}
.b{color:#4fe1ff}.o{color:#ffac48}.g{color:#89f5a6}.warn{color:#ffcc90}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px}svg{width:100%;background:#0c1925;border-radius:4px}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:7px;border-bottom:1px solid #2b4050}
@media(max-width:820px){.compare{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}section{padding:9px}}
"""

SCRIPT = """
const $=id=>document.getElementById(id);
let group=0,frame=0,rival=0;
const safe=x=>String(x).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
function tabs(id,items,current,callback){
 const n=$(id);n.replaceChildren();
 items.forEach((item,i)=>{let b=document.createElement('button');b.textContent=item;
 b.className=i===current?'active':'';b.onclick=()=>callback(i);n.append(b)})}
function chart(name,series,arr,idx){
 let vals=arr.flat(),lo=Math.min(...vals),hi=Math.max(...vals);
 let x=i=>55+462*series.time_ms[i]/series.time_ms.at(-1),y=v=>138-100*(v-lo)/Math.max(hi-lo,1e-9);
 let lines=arr.map((a,k)=>{let col=['#8da2bc','#6cedc9','#ffae66'][k];
 let pts=a.map((v,i)=>[x(i).toFixed(2),y(v).toFixed(2)].join(',')).join(' ');
 return '<polyline stroke="'+col+'" stroke-width="1.7" fill="none" points="'+pts+'"/>'+
 a.map((v,i)=>i%series.samples_per_interval?'':'<circle r="2.6" fill="'+col+'" cx="'+x(i)+'" cy="'+y(v)+'"/>').join('')}).join('');
 return '<svg viewBox="0 0 538 164"><g fill="#a6c6da" font-size="12"><text x="14" y="20">'+name+' · mm</text><text x="5" y="41">'+hi.toFixed(1)+'</text><text x="5" y="140">'+lo.toFixed(1)+'</text><text x="55" y="157">0 ms</text><text x="450" y="157">'+series.time_ms.at(-1).toFixed(1)+' ms</text></g><path stroke="#516a80" d="M55 33V140H518"/><path stroke="#557487" stroke-dasharray="4 3" d="M'+x(idx*series.samples_per_interval)+' 28V141"/>'+lines+'</svg>'
}
function show(){
 const g=data[group],d=g.items[frame],r=g.rivals[rival];
 tabs('groups',data.map(v=>'窗口 '+v.id),group,i=>{group=i;frame=data[i].core;rival=0;show()});
 tabs('frames',g.items.map(v=>'F'+v.frame+' '+v.tag),frame,i=>{frame=i;show()});
 tabs('rivals',g.rivals.map(v=>'对手 '+v),rival,i=>{rival=i;show()});
 $('stamp').textContent='F'+d.frame+'　PTS '+d.pts+'　'+d.time+'　'+d.shot;
 $('state').textContent='状态 '+d.state+'　'+d.note;
 const cases=[['原片',null],['父版',g.base],['工作候选 · '+g.choice,g.choice],['对照 · '+(r||'无可用增量'),r]];
 $('images').innerHTML=cases.map(([label,key])=>'<figure><figcaption>'+safe(label)+'</figcaption><div class="image"><img alt="原片" src="'+d.crop+'">'+(key?'<img alt="投影" src="'+d.overlays[key]+'">':'')+'</div></figure>').join('');
 const ids=[g.base,g.choice,r].filter(Boolean),t=g.curves[g.base];
 $('charts').innerHTML=[t.label+' X',t.label+' Y',t.label+' Z','钢刃最低点'].map((s,i)=>chart(t.side+' · '+s,t,ids.map(k=>i===3?g.curves[k].steel_height_mm:g.curves[k].xyz_mm.map(v=>v[i])),d.index)).join('');
 $('flags').innerHTML=g.rows.map(row=>'<tr>'+row.map(x=>'<td>'+safe(x)+'</td>').join('')+'</tr>').join('');
 $('note').textContent=g.note;
}
document.onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
 frame=Math.max(0,Math.min(data[group].items.length-1,frame+(e.key==='ArrowRight'?1:-1)));show()}};
frame=data[0].core;show();
"""


def page(data, qa, base):
    sweep = qa["sweeps"][0]
    status = "硬拒，需修复" if qa["result"] == "rejected" else "待人工审阅"
    title = "全片" if qa["scope"] == "full" else "局部"
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>局部轨迹复核</title><style>{STYLE}</style><body>
<header><small>RINKSPACE　/　运动复核　·　整数时基 {base[0]}/{base[1]}</small>
<div class="row"><h1>局部轨迹复核</h1><strong class="warn">{status}</strong></div>
<div class="dim">{title}实扫 {sweep['unique_samples']:,} 点　·　硬命中 {sweep['hard_hit_count']}　·　曝光 / 中点软表面峰值 {sweep['soft_at_exposures_mm']:.2f} / {sweep['soft_between_mm']:.2f} mm</div>
<nav id="groups"></nav></header><main>
<div class="row"><h2 id="stamp"></h2><span class="dim" id="state"></span></div>
<nav id="frames"></nav><div id="images" class="compare"></div>
<div class="row"><div><span class="b">● 左侧</span>　<span class="o">● 右侧</span>　<span class="g">＋ 图像读点</span></div><nav id="rivals"></nav></div>
<section><div class="row"><h2>三维轨迹</h2><div>● 实拍曝光时刻的模型值　━ 模型插值</div></div>
<p class="dim">灰蓝为父版，青绿为工作候选，橙色为对手。横轴是窗口内的运动时间。使用键盘左右键切换原片曝光。</p>
<div class="charts" id="charts"></div></section>
<section><h2>竞争记录与反例</h2><p id="note"></p><table><thead><tr><th>方案</th><th>目标值</th><th>接触冲突</th><th>软表面 mm</th><th>结论及见证</th></tr></thead><tbody id="flags"></tbody></table></section>
</main><script>const data={text};{SCRIPT}</script></body></html>"""


def execute(args, run, writer, clock):
    key = next(
        (
            k
            for k in ("verify.full", "verify.local")
            if k in run["stages"] and run["stages"][k]["summary"].get("executed")
        ),
        None,
    )
    require(key, "executed QA required")
    qa = read(writer.root / _asset(run, key, "QA")["path"])
    inputs, target, _, patch, _ = replay(run)
    p, s, t, book = inputs
    source = _file(run, book["source"], str(p["source_sha256"]))
    annotations = {}
    material_ref = book.get("materials")
    if material_ref:
        require(material_ref in book["assets"], "missing material digest")
        index = read(
            _file(run, Path(run["request_file"]).parent / material_ref["path"], material_ref["sha256"])
        )
        require(index["source"]["sha256"] == str(p["source_sha256"]), "foreign materials")
        annotations = {row["pts"]: row["active"] for row in index["association_only"]}
    jobs = {j["window"]: j for j in book["jobs"]}
    windows = {w["case_id"]: w for w in _records(run, "plan", "Window")}
    choices = run["stages"]["compare"]["summary"]["choices"]
    policy = run["policy"]
    items, panels, residuals = [], [], []
    stamps = [r["stamp"] for r in clock]
    for k, pool in groups_for(run).items():
        job = jobs[k]
        pool = paired_scores(job, pool, policy)
        if job["side"] == "both" and "curve_side" not in job:
            anchor = job["frames"].index(job["anchor"])
            visible = {x["side"] for x in job["raw"] if x["i"] == anchor}
            if len(visible) == 1:
                job = dict(job, curve_side=next(iter(visible)))
        ids = job["ids"]
        rows = np.searchsorted(t.frame, s["frame"][ids])
        require(np.array_equal(t.pts[rows], s["pts"][ids]), "ambiguous review layer")
        coords, curves = {}, {}
        base = pool[0]["id"]
        choice = choices[k]
        comparison = run["stages"]["compare"]["summary"]
        for row in pool:
            name = row["id"]
            if name == base:
                posed = p
            elif name == choice:
                posed = target
            elif row["delta"] and row.get("audit"):
                posed, _, _ = build(
                    p, t, s, [chunk_for(writer.root, row)], book, policy, run["protected_states"]
                )
            else:
                continue
            coords[name], curves[name] = projection(t, posed, job, rows, policy.get("trace_steps", 16))
            del posed
        rivals = sorted(
            [name for name in coords if name not in (choice, base)],
            key=lambda name: next(r["state"] != "rejected" for r in pool if r["id"] == name),
        )
        asset = writer.put("Trace", curves)
        entries = inspect_window(job, rows, stamps, t, pool)
        details = []
        for pair in comparison.get("joint", []):
            info = pair["combination"]
            if any(r["window_id"] == k for r in info["members"]) and "contact" in info["joint_checks"]:
                joint_rows = read(writer.root / info["compatibility_ref"]["path"])
                details.append(f"联合比较 {len(joint_rows)} 组，合格 {pair['eligible']} 组。")
                for trial in joint_rows:
                    if trial.get("peak_mm") is not None:
                        state = "淘汰" if trial["flags"] else "通过初筛"
                        details.append(
                            " + ".join(trial["members"]) + f" 软表面 {trial['peak_mm']:.2f} mm，{state}。"
                        )
        joint_note = " ".join(details)
        by_pts = {at["pts"]: (i, role, at) for i, role, at in entries}
        shown = []
        for pts, raw in iter_video_frames(source, pts_filter=by_pts, pixel_format="bgr24", thread_count=2):
            i, role, at = by_pts[pts]
            reads = read_points(job, i)
            box = union_bbox(
                raw.shape[1],
                raw.shape[0],
                [*(v[i] for v in coords.values()), *reads],
                policy["crop_border"],
            )
            x, y, w, h = box
            image = writer.binary("Crop", encode(".jpg", raw[y : y + h, x : x + w]), ".jpg")
            overlays = {
                name: writer.binary("Overlay", encode(".png", overlay(box, arr[i], reads)), ".png")
                for name, arr in coords.items()
            }
            note = "两侧身份仍须核看重叠与遮挡" if not reads else "读点含人工估读或检测，遮挡关系待核"
            if annotations.get(pts):
                note += "。" + " ".join(
                    x["side"] + " · " + x["material"] + " " + x["reason"] for x in annotations[pts]
                )
            items.append(
                dict(
                    window_id=k,
                    at=at,
                    source_crop=image,
                    baseline_overlay=overlays[base],
                    selected_overlay=overlays[choice],
                    rival_overlays=[overlays[r] for r in rivals],
                    crop_xywh=box,
                    curve_ref=asset,
                    evidence_ids=list(coords) + ([material_ref["sha256"]] if annotations.get(pts) else []),
                    role=role,
                    notes=[note]
                    + details
                    + ([comparison["notes"][k]] if k in comparison.get("notes", {}) else []),
                )
            )
            seconds = pts * t.time_base[0] / t.time_base[1]
            tag = {"core": "重点", "rejected": "反例", "seam": "接缝", "peak": "峰值"}[role]
            shown.append(
                dict(
                    index=i,
                    frame=at["frame"],
                    pts=int(pts),
                    state=at["state_id"],
                    shot=at["shot_id"],
                    tag=tag,
                    note=note,
                    time=f"{int(seconds//60):02d}:{seconds%60:06.3f}",
                    crop=image["path"],
                    overlays={name: a["path"] for name, a in overlays.items()},
                )
            )
        require(len(shown) == len(by_pts), "missing source exposure")
        comparisons = []
        for row in pool:
            m = row.get("measurement", {})
            check = row.get("screen", {})
            soft = check.get("surface")
            err = (
                comparison.get("vetoes", {}).get(row["id"])
                or row.get("failure_reason", "")
                or ", ".join(row["failures"])
                or (
                    "锁髋对照未触发联动"
                    if row.get("activation") and not row["activation"]["physical_witness"]
                    else ""
                )
            )
            comparisons.append(
                [
                    row["id"],
                    "—" if m.get("score") is None else round(m["score"], 3),
                    len(m["conflicts"]) if job.get("contact") and "conflicts" in m else "—",
                    round(max(soft[g]["max_mm"] for g in ("exposure", "midpoint")), 2) if soft else "—",
                    err or ("工作候选" if row["id"] == choice else "父版" if row["parent"] else "保留对照"),
                ]
            )
        window = windows[k]
        effect = "、".join(window["frozen_chain_ids"] + window["protected_ids"]) or "未授权链全部冻结"
        panels.append(
            dict(
                id=k,
                items=shown,
                core=next(i for i, r in enumerate(shown) if r["tag"] == "重点"),
                base=base,
                choice=choice,
                rivals=rivals,
                curves=curves,
                rows=comparisons,
                note=f"目标 {job['objective']} {job.get('decision_stat','')} · 保护范围 {effect}。空缺表示该证据未提供。"
                + comparison.get("notes", {}).get(k, "")
                + joint_note,
            )
        )
        residuals.append(
            dict(
                id="review." + k,
                at=window["anchor"],
                side=job["side"],
                issue="Identity, occlusion and contact",
                severity="uncertain",
                disposition="unresolved",
                evidence_ids=[choice],
                next_action="Inspect paired source crops and seams",
            )
        )
    index = writer.put(
        "ReviewIndex",
        dict(
            qa=qa["record_id"], items=items, residuals=residuals, source=str(source), materials=material_ref
        ),
    )
    html = writer.binary("Compare", page(panels, qa["payload"], t.time_base).encode("utf8"), ".html")
    record = dict(
        qa_id=qa["record_id"],
        candidate_sha256=patch["candidate_sha256"],
        source_sha256=str(p["source_sha256"]),
        index=index,
        items=items,
        residuals=residuals,
        decision="pending",
        user_record=None,
        registration_change=False,
    )
    writer.put("Review", validate(envelope("Review", record, "review", run=run["id"])))
    return (
        PENDING,
        dict(page=html, index=index, items=len(items), decision="pending"),
        ["No human decision"],
        [],
    )
