"""Local raw images, common-plane comparisons and whole-shot replay of cross-programme decisions."""
from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import ptz_arc_report as arc, ptz_continuity_report as history, ptz_junction_report as prior
from . import ptz_crossview_policy as policy
from .ptz_audit import save_json
from .ptz_continuity_report import tag
from .ptz_crossview import C, H, DISTANCE, FAR, material
from .ptz_geometry import field
from .ptz_identity_page import read_rows
from .ptz_inputs import cameras, digest, read, require
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import finite, source_time
from .ptz_stripe_tracks import OFFSETS


def site(v):
    return int(v["p"]), int(v["q"])


def votes(refs, programme, pair):
    r = policy.consensus(refs, programme, pair)
    return dict(through=len(r["through"]), breaks=len(r["broken"]), cross=len(r["cross"]),
                sources=" ".join(r["through"]), interrupted=" ".join(r["broken"]),
                crossing_sources=" ".join(r["cross"]), coverage=" ".join(map(str, r["stations"])))


def sensitivity(refs, programme, pair, position, local, accepted):
    """Remove each foreign programme from the veto only. Never change the fit or its inputs."""
    alternatives = sorted({r["programme"] for r in refs} - {programme})
    eligible = local == "stripe"
    def passes(records):
        evidence = policy.consensus(records, programme, pair)
        return eligible and not policy.reference_decision(evidence, position)[0]
    require(passes(refs) == accepted, "reference and local decisions disagree")
    flips = [name for name in alternatives if eligible and
             passes([r for r in refs if r["programme"] != name]) != accepted]
    return dict(local_reason=local, single_removals=len(alternatives), flips=len(flips), sensitive_to=" ".join(flips))


def arm_counts(a, z, k):
    """Describe the current main stripe before and after masking, without changing admission."""
    i = 2*k
    result = {}
    for name, sign in (("minus", -1), ("plus", 1)):
        distance = sign*OFFSETS
        band = (distance >= 50.) & (distance <= 340.)
        projected = band & a["projected"][i,H,:FAR]
        inside = projected & a["inside"][i,H,:FAR]
        safe = inside & a["safe"][i,H,:FAR]
        stages = dict(sampled=band, projected=projected, inside=inside, safe=safe,
                      direct=safe & z["direct"][i,H], support=band & z["support"][i,H],
                      used=band & z["used"][i,H])
        for stage, mask in stages.items():
            result[f"{name}_{stage}"] = int(mask.sum())
    return result


def crop(frame, f, c, unit, i, a, z, k):
    """Rectification is display-only. Retain both the native crop and its local contrast view."""
    mid = a["base"][2*k,H,C]
    ab, _, centre = material(f, a["cases"][k,1:])
    axes = ab[:,1]-ab[:,0]
    axes /= np.linalg.norm(axes, axis=1)[:, None]*unit
    size = 193
    coords = np.mgrid[-.72:.72:193j, -.72:.72:193j][::-1].reshape(2,-1).T
    xyz = centre+coords@axes
    proj = c.project(f.core, np.full(len(xyz), i), xyz)
    uv = proj["uv"].astype(np.float32)
    uv[proj["status"] != 0] = -1.
    uv = uv.reshape(size, size, 2)
    x, y = np.clip(np.rint(mid-[230,96]).astype(int), 0, np.array(frame.shape[1::-1])-[460,193])
    raw = frame[y:y+size, x:x+460]
    overlay = prior.contrast(raw)
    # Enhance in the camera image before remapping, so foreshortening cannot amplify texture.
    pts = uv.reshape(-1, 2)
    valid = (pts >= 0).all(1) & (pts < [1919,1079]).all(1)
    require(valid.any(), "invisible comparison patch")
    lo = np.maximum(0, np.floor(pts[valid].min(0)).astype(int)-40)
    hi = np.ceil(pts[valid].max(0)).astype(int)+41
    image = prior.contrast(frame[lo[1]:hi[1],lo[0]:hi[0]])
    top = cv2.remap(image, uv-lo.astype(np.float32), None, cv2.INTER_LINEAR, borderValue=(28,28,28))
    for j, color in ((2*k,(252,219,20)), (2*k+1,(0,144,255))):
        for n in np.flatnonzero(z["local_good"][j,H]):
            pt = z["near_point"][j,H,n]-[x,y]
            cv2.circle(overlay, tuple(np.rint(pt).astype(int)), 2, color, -1, cv2.LINE_AA)
    return np.hstack((raw, overlay, top))


def visual_record(task, out, refs, tables, rows, focus):
    _, current, _, prev, cases = task
    dest, name = current[1], current[2]["tag"]
    w = current[0][0][0][0][0][0]
    f, c = field(w), cameras(w)[0]
    a = load_file(dest/"grid.npz")
    z = load_file(dest/"links.npz") if prev else policy.read_bands(a)
    reference = {cases.index((v["pts"], *site(v))):v for v in refs if tag(v) == name}
    targets = set(z["group"]) if prev else set()
    require(len(rows) == len(prev) and len(reference.keys() | targets) == len(cases), "lost cases")
    cohort = "focus" if name in focus else "transfer"
    prefix = dict(programme=w["programme"], shot=w["shot"])
    wanted = np.isin(a["pts"], a["cases"][:,0])
    require(np.array_equal(c.pts, a["pts"]), "clock changed")
    seen = []
    for i, frame in arc.pictures(w, c.pts, wanted):
        for k in np.flatnonzero(a["cases"][:,0] == c.pts[i]):
            seen.append(k)
            t, p, q = map(int, a["cases"][k])
            key = dict(prefix, pts=t, p=p, q=q, time=source_time(t, w["tb"]), mount=w["mount"])
            patch = f'ice/{len(tables["patches"])+1:03d}_{t}_{p}_{q}.png'
            cv2.imencode(".png", crop(frame, f, c, w["metres"], i, a, z, k))[1].tofile(out/patch)
            tables["patches"].append(dict(key, image=patch, reference=int(k in reference), target=int(k in targets)))
            if k in reference:
                v = reference[k]
                data = v["evidence"]
                tables["references"].append(dict(key, angle=finite(v["angle"]), image=patch,
                    through=int(data["through"]), broken=int(data["broken"]), clear_p=int(data["p"]),
                    clear_q=int(data["q"]), middle=data["middle"], breaks=data["breaks"],
                    minus=v["minus"], plus=v["plus"]))
            for j in (2*k,2*k+1):
                # A clipped line is a target-only diagnostic and cannot add a reference vote.
                hits = z["local_good"][j] & ~z.get("clipped", np.zeros_like(z["rms"], bool))[j,:,None]
                for r, d in enumerate(DISTANCE):
                    tables["stations"].append(dict(key, line=int(a["path"][j]), metres=round(d, 2),
                         safe=int(a["safe"][j,:,FAR+r].sum()), double_edge=int(z["near_direct"][j,:,r].sum()),
                         matches=int(hits[:,r].sum()), current=int(hits[H,r]), image=patch))
            if k not in targets:
                continue
            ids = np.flatnonzero(z["group"] == k)
            values = [rows[j] for j in ids]
            point = z["xy"][k,H] if z["accepted"][k] else np.full(2, np.nan)
            case = dict(key, cohort=cohort, image=f'evidence/{len(tables["junctions"])+1:03d}_{t}_{p}_{q}.png',
                        patch=patch, rows=len(ids), changed=int((z["action"][ids] == "replace").sum()),
                        state=prior.state(z,k), minus=int(z["minus_cross"][k]), plus=int(z["plus_cross"][k]),
                        inferred_x=finite(point[0]), inferred_y=finite(point[1]),
                        clipped=int(z["clipped"][2*k,H]), left=finite(z["left"][k,H]), right=finite(z["right"][k,H]),
                        p_rms=finite(z["band_rms"][k,H]) if z["section"][k,H] else None,
                        q_rms=finite(z["other_rms"][k,H]) if z["section"][k,H] else None,
                        **arm_counts(a,z,k), **votes(refs,w["programme"],(p,q)))
            tables["junctions"].append(case)
            panel = prior.panel(frame, k, a, z, values, case)
            cv2.imencode(".png", panel)[1].tofile(out/case["image"])
            for n in ids:
                v = rows[n]
                require(v["row"] == int(prev[n]["row"]) == z["row"][n] and v["pts"] == t, "order")
                route = "retained"
                if v["action"] == "replace":
                    route = "clipped" if case["clipped"] else "bilateral"
                    require(z["tracks"][n,H] and v["trace"] >= 7 and z["votes"][n] >= 3 and
                            case["cross"] >= 2 and case["breaks"] < 2 and v["centre_check"] <= 1.75,
                            "decision has no evidence")
                marks = []
                for h, idx in enumerate(a["times"][2*k]):
                    if idx < 0:
                        marks.append("/")
                        continue
                    code = ("T" if z["tracks"][n,h] else "B" if z["band_match"][n,h] else
                            "L" if z["local"][n,h] else ".")
                    marks.append(code)
                    tables["trace"].append(dict(key, row=v["row"], sample_pts=int(c.pts[idx]), delta=h-H, state=code,
                        p_gap=finite(z["stripe_distance"][n,h]), q_gap=finite(z["other_distance"][n,h]),
                        centre=finite(z["centre"][n,h]), local_width=finite(z["raw_width"][n,h]),
                        connected=int(z["connected"][n,h]), clear=int(z["clear"][k,h]),
                        left=finite(z["left"][k,h]), right=finite(z["right"][k,h]), clipped=int(z["clipped"][2*k,h])))
                v.update(route=route, cohort=cohort, prior_reason=z["prior_reason"][n], minus=z["minus"][n],
                         plus=z["plus"][n], crossing_path=q, image=case["image"], patch=patch,
                         metres=finite(z["position"][n]), votes=int(z["votes"][n]), through=case["through"],
                         cross=case["cross"], breaks=case["breaks"], timeline="".join(marks),
                         centre_gap=finite(z["centre"][n,H]), q_gap=finite(z["other_distance"][n,H]),
                         tint=finite(z["tint"][n]))
                v.update(sensitivity(refs, w["programme"], (p,q), z["position"][n],
                                     z["local_verdict"][n], v["action"] == "replace"))
    require(sorted(seen) == list(range(len(cases))), "lost native comparison")


def summarize(tables, groups, src, origin, focus, out):
    """Bind the junction baseline to the original review used for newly severe rows."""
    # The shared alarm ledger needs both generations, including images for previously quiet
    # rows outside this round. Never extend or edit an upstream signed binding in place.
    with TemporaryDirectory(dir=out) as temp:
        baseline = Path(temp)
        for name in ("summary.json", "matched_alerts.csv", "history_targets.csv", "pending.csv"):
            copyfile(src/name, baseline/name)
        save_json(baseline/"bindings.json", dict(review=str(origin)))
        return prior.summarize(tables, groups, baseline, focus, out)


def collect(tasks, out):
    src = Path(tasks[0][2]["junctions"])
    origin = Path(read(Path(read(src/"bindings.json")["continuity"])/"bindings.json")["review"])
    refs = read(out/"reference.json")["records"]
    focus = set(tasks[0][2]["focus"]) or {t[1][2]["tag"] for t in tasks}
    old = {(tag(v), int(v["row"])):v["after"] for v in read_rows(src/"history.csv")}
    historical = defaultdict(list)
    for v in read_rows(origin/"rows.csv"):
        v["new_trial"] = old.pop((tag(v), int(v["row"])))
        historical[tag(v)].append(v)
    tables, groups, manifest = defaultdict(list), defaultdict(list), {}
    for n, t in enumerate(tasks, 1):
        current = t[1]
        dest, name = current[1], current[2]["tag"]
        start = len(tables["rows"])
        drift = len(tables["drift"])
        arc.evaluate(current, dest, tables, groups, manifest)
        rows = tables["rows"][start:]
        shot = tables["shots"][-1]
        if shot["refit"]:
            prior.recheck_drift(current, tables["drift"][drift:])
        shot["cumulative_correlated"] = shot["correlated"]
        shot["correlated"] = sum(v["duplicate"] for v in rows)
        history.historical(current, historical.pop(name, []), tables["history"])
        if t[4]:
            visual_record(t, out, refs, tables, rows, focus)
            manifest[name]["hashes"].update({k:digest(dest/(k+".npz")) for k in ("grid","minus","plus")})
        if n % 10 == 0:
            print("replayed", n, flush=True)
    require(not old and not historical and len(tables["rows"]) == sum(len(t[3]) for t in tasks)
            and len(tables["references"]) == len(refs), "lost historical inputs or reference images")
    stats = summarize(tables, groups, src, origin, focus, out)
    rows = tables["rows"]
    stats["crossview"] = dict(views=len(refs), sites=len({site(v) for v in refs}),
        local_only=sum(v["local_reason"] == "stripe" for v in rows),
        stable_changes=sum(v["action"] == "replace" and not v["flips"] for v in rows),
        sensitive_changes=sum(v["action"] == "replace" and bool(v["flips"]) for v in rows),
        sensitive_kept=sum(v["action"] == "keep" and bool(v["flips"]) for v in rows),
        through=sum(v["evidence"]["through"] for v in refs), breaks=sum(v["evidence"]["broken"] for v in refs),
        controls=2*len(refs), control_passes=sum(v["minus"]+v["plus"] for v in refs),
        exposures=sum(read(t[1][1]/"grid.json")["exposures"] for t in tasks if t[4]))
    return tables, stats, manifest


REASONS = dict(stripe="改绑", repeated_break="多节目重复中断", few_views="对照节目不足",
    unconfirmed_station="同位置复测不足", masked="当前点被遮挡", missing_stripe="本片主线不足",
    off_centre="偏离本片中线", overlap="交叉线重叠", broken_edges="双边不连续", missing_centre="原点复读不足",
    weak_time="前后曝光不足", colour_or_order="色差或顺序不足", prior_centre="旧复读不符",
    camera_disagreement="两版相机不一致")


def page(out, tables, stats):
    info, alarms = stats["crossview"], stats["absolute"]
    data = stats["all_inputs"]
    model = read(out/"views.json")["model"]
    labels = {site(v):" × ".join(v["labels"]) for v in model["sites"]}
    body = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>同一冰面位置的跨节目复核</title>
<style>body{font:16px/1.6 system-ui;color:#193342;background:#f3f6f8;max-width:1150px;margin:auto;padding:1rem}
nav{position:sticky;top:0;background:#f3f6f8;padding:8px 0;z-index:2}a{color:#005b73}h1,h2{line-height:1.3}
input,select,button{font:inherit;margin:2px;padding:.3rem}article,details{background:white;padding:.7rem;margin:8px 0;border-radius:8px}
summary{cursor:pointer}b{color:#086956}strong{color:#ad4225}img{display:block;max-width:100%}
section{overflow:auto}table{white-space:nowrap;width:100%;font:14px monospace;text-align:right}td,th{border-bottom:1px solid #dbe5e9;padding:4px}
p{margin:6px 0}small{color:#425b6b}.patch{border-top:1px solid #d3e0e9;padding:5px 0}mark{background:#ffe5be}
</style><h1>同一冰面位置的跨节目复核</h1>""",
        f'<p>{info["sites"]} 组交线 · {info["views"]} 个参考窗口 · {info["exposures"]} 次原片曝光。'
        f'{data["inputs"]} 行中试验改绑 {data["changed"]} 行，其中 {data["correlated"]} 行与已有点重复。</p>',
        f'<p>绝对报警从 {alarms["previous"]} 项到只改绑的 {alarms["relabelled"]} 项，重拟合后 {alarms["trial"]} 项。'
        f'历史记录仍有 {stats["remaining_severe"]} 行偏差至少 8 px。</p>',
        f'<p>只检查本片时有 {info["local_only"]} 行通过。逐一撤去其他节目的参考，'
        f'{info["stable_changes"]} 行始终通过，{info["sensitive_changes"]} 行依赖特定参考。'
        '这项检查只重算判定，拟合始终使用全部原始观测。</p>',
        '<p><a href="references.csv">参考窗口</a> · <a href="stations.csv">沿线实测</a> · <a href="rows.csv">原始行</a> · '
        '<a href="trace.csv">逐曝光复读</a> · <a href="pending.csv">剩余大偏差</a> · <a href="summary.json">统计</a></p>',
        '<p>每组按同一冰面位置排列。横排左侧是原画，中间为增强对照，青点和橙点分别为符合主线、交叉线的局部双边读数。'
        '右侧是同一块 1.44 m 见方的冰面，横向沿主线，纵向沿交叉线。俯视图只供辨认图案，测量取自原片。</p>',
        '<p>参考图展示全部节目。逐行判断时排除本节目，同一节目只计一次。展开原点可查看本片远段、双边和原始读点。'
        '绿圈为试验改绑，紫圈保留，黄叉为本片四臂推算的交点。T 为追踪通过，B 为原点符合，L 为局部可读，点号为缺证，斜线为镜外。</p>',
        '<nav><input id="q" placeholder="目标节目、镜头、PTS 或行号"> <select id="site"><option value="">全部交线</option>']
    by_site, by_image = defaultdict(list), defaultdict(list)
    for v in tables["junctions"]:
        by_site[site(v)].append(v)
    for v in tables["rows"]:
        by_image[v["image"]].append(v)
    ordered = sorted(by_site, key=lambda k:-sum(v["rows"] for v in by_site[k] if v["cohort"] == "focus"))
    for p,q in ordered:
        body.append(f'<option value="{p}_{q}">{p} × {q}　{escape(labels[p,q])}</option>')
    body.append('</select> <select id="mode"><option value="">全部判定</option><option value="yes">有改绑</option>'
                '<option value="no">全部保留</option></select> <span id="count"></span></nav>')
    def img(path):
        url = escape(path)
        return f'<a href="{url}"><img loading="lazy" src="{url}" alt="原片和读数"></a>'
    for p,q in ordered:
        items = by_site[p,q]
        body.append(f'<div data-site="{p}_{q}"><h2>{p} × {q}　{escape(labels[p,q])}</h2>'
                    f'<p>本组 {sum(v["rows"] for v in items)} 行，改绑 {sum(v["changed"] for v in items)} 行。</p>'
                    '<details><summary>展开各节目参考画面与对应冰面位置</summary>')
        for r in tables["references"]:
            if site(r) != (p,q):
                continue
            flag = "<b>主线连续</b>" if r["through"] else "<strong>主线局部中断</strong>" if r["broken"] else "主线证据不足"
            body.append(f'<section class="patch">{escape(tag(r))}　{r["time"]}　PTS {r["pts"]}　{flag}　'
                        f'交叉线双侧{"可测" if r["clear_q"] else "不足"}{img(r["image"])}</section>')
        body.append('</details>')
        for v in sorted(items, key=lambda r:(r["cohort"] != "focus",not r["changed"],tag(r),r["pts"])):
            flag = "yes" if v["changed"] else "no"
            counts = [" / ".join(str(v[side+"_"+stage]) for stage in
                      ("sampled","inside","safe","direct","support","used")) for side in ("minus","plus")]
            body.append(f'<details data-mode="{flag}"><summary>{escape(tag(v))}　{v["time"]}　PTS {v["pts"]}　'
              f'<b>改绑 {v["changed"]}/{v["rows"]}</b>　其他节目连续 {v["through"]} · 中断 {v["breaks"]} · '
              f'交叉线可测 {v["cross"]}</summary>{img(v["patch"])}'
              f'<p>连续支持来自 {escape(v["sources"]) or "无"}。中断来自 {escape(v["interrupted"]) or "无"}。'
              f'本片沿主线连续读到两侧 {v["left"]:.1f} 和 {v["right"]:.1f} px。</p>'
              f'<p>本片主线远段采样 / 入画 / 未遮挡 / 双边可读 / 重复可读 / 拟合内点　'
              f'负向 {counts[0]}　正向 {counts[1]}</p>'
              f'{img(v["image"])}<section><table><tr><th>行号</th><th>决定</th><th>仅本片</th><th>支持节目</th><th>站位 m</th>'
              '<th>追踪</th><th>原归属 px</th><th>改归属 px</th><th>重拟合 px</th></tr>')
            for row in by_image[v["image"]]:
                note = ('<strong title="撤去下列任一节目时判定改变">＊</strong>' if row["flips"] else "")
                local = "通过" if row["local_reason"] == "stripe" else REASONS[row["local_reason"]]
                body.append(f'<tr><td>{row["row"]}</td><td>{REASONS[row["reason"]]}{note}</td>'
                  f'<td>{local}</td><td>{row["votes"]}</td>'
                  f'<td>{row["metres"]:.2f}</td><td>{row["timeline"]}</td><td>{row["old_previous"]:.2f}</td>'
                  f'<td>{row["new_previous"]:.2f}</td><td>{row["new_trial"]:.2f}</td></tr>')
            body.append('</table></section>')
            for row in by_image[v["image"]]:
                if row["flips"]:
                    body.append(f'<p>＊行 {row["row"]} 撤去以下任一节目时判定改变　{escape(row["sensitive_to"])}</p>')
            body.append('</details>')
        body.append('</div>')
    body.append("""<script>
const field=document.querySelector('#q'), site=document.querySelector('#site'), mode=document.querySelector('#mode')
function refresh(){
  let total=0
  for (const card of document.querySelectorAll('[data-site]')){
    let n=0
    for(const v of card.querySelectorAll('[data-mode]')){
      v.hidden=(site.value && card.dataset.site!==site.value) || (mode.value && v.dataset.mode!==mode.value) ||
        !v.querySelector('summary').textContent.concat(v.querySelector('table').textContent).toLowerCase().includes(field.value.trim().toLowerCase())
      if(!v.hidden)n++
    }
    card.hidden=!n
    total+=n
  }
  document.querySelector('#count').textContent=total+' 处'
}
field.oninput=site.onchange=mode.onchange=refresh
refresh()
</script></html>""")
    (out/"index.html").write_text("\n".join(body), encoding="utf-8")


def publish(tasks, out):
    for sub in ("ice","evidence"):
        (out/sub).mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    tables, stats, manifest = collect(tasks, out)
    for name, rows in tables.items():
        csv_file(out/(name+".csv"), rows)
    save_json(out/"summary.json", stats)
    page(out, tables, stats)
    files = ["views.json", "reference.json", "summary.json", "index.html", *(k+".csv" for k in tables),
             *(v["image"] for v in tables["junctions"]), *(v["image"] for v in tables["patches"])]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              shots=manifest, reports={k:digest(out/k) for k in files}))
    print(stats["all_inputs"], stats["absolute"], flush=True)
