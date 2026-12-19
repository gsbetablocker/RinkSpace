"""Offline comparisons of real frames, identical measured cells and native projections."""
from __future__ import annotations

from html import escape
from pathlib import Path

import cv2
import numpy as np

from . import ptz_depth_model as model
from .ptz_arc_report import pictures
from .ptz_depth_report import context, exposure, installation, replay
from .ptz_identity_page import read_rows
from .ptz_inputs import require
from .ptz_junction_report import contrast
from .ptz_revision_page import load_file


def select(src, tables):
    for v in read_rows(src/"examples.csv"):
        yield v["programme"], v["shot"], int(v["frame"]), "同一场地法线", v["contour"]
    frames = {(v["programme"], v["shot"], v["frame"], v["model"]):v for v in tables["replay"]}
    sample = [k[:3] for k in frames if k[-1] == "prior"]
    for name, reason in (("ice_max", "冰面最大退化"), ("rms", "全帧最大退化"), ("wall_max", "控制区最大退化")):
        def loss(key):
            return frames[(*key, "joint_zoom")][name]-frames[(*key, "prior")][name]
        if sample and max(map(loss, sample)) > 0.:
            yield *max(sample, key=loss), reason, ""
    runs = [v for v in tables["runs"] if v["model"] == "joint_zoom"]
    for side, title in (("worse", "连续退化"), ("better", "连续改善")):
        cases = sorted((v for v in runs if v["change"] == side), key=lambda v:-v["n"])
        for v in cases if side == "worse" else cases[:2]:
            yield v["programme"], v["shot"], v["frame"], title+f' · {v["n"]} 次', v["contour"]


def mark(img, uv, moved, kind, crop):
    out = img.copy()
    d = np.asarray(crop)
    for x in moved-d:
        cv2.drawMarker(out, tuple(np.rint(x).astype(int)), (255, 170, 0), cv2.MARKER_CROSS, 9, 1)
    for x, layer in zip(uv-d, kind):
        color = (40, 250, 80) if layer >= 4 else (25, 190, 255)
        cv2.circle(out, tuple(np.rint(x).astype(int)), 2, color, -1)
    return out


def card(job, i, label, labels, tables, reason, out, number):
    w, _, dest, _ = context(job)
    d, runner = load_file(dest/"depth.npz"), replay(job)
    info = exposure(w, d, i)
    _, source = next(pictures(w, d["pts"], d["pts"] == info["pts"]))
    _, ids, z, _, ptz, lever = next(v for v in model.valid_frames(d) if v[0] == i)
    valid = (z[:, 1] < 4) | (lever <= 4.)
    z, ids = z[valid], ids[valid]
    common = next(v for v in tables["parameters"] if v["scope"] == "all" and v["model"] == "joint_zoom"
                  and v["installation"] == installation(w))
    delta = np.array([common.get(k, 0.) for k in model.PARAMS])
    delta[model.HEIGHT] += common["octave"]*(info["log_f"]-np.log(common["reference_f"]))/np.log(2.)
    def project(step):
        return runner.evaluate(i, ids, z, step, ptz, info["fx"], details=True)
    uv, before, family = project(np.zeros_like(delta))
    _, after, _ = project(delta)
    area = (family-4)//2
    if label:
        sel = area == labels.index(label)
    else:
        # Centre the diagnostic crop on the cell that got worse, not on the athlete.
        cells = [runner.evaluate(i, ids, z, v, ptz, info["fx"])[0] for v in (np.zeros_like(delta), delta)]
        wall = reason == "控制区最大退化"
        candidate = z[:, 1] < 4 if wall else z[:, 1] >= 4
        k = np.argmax(np.where(candidate, abs(cells[1])-abs(cells[0]), -np.inf))
        sel = np.repeat(np.arange(len(z)) == k, z[:, 3].astype(int))
    require(sel.any(), "unobserved gallery selection")
    centre = np.median(uv[sel], axis=0)
    x, y = np.clip(np.rint(centre).astype(int)-[480, 80], 0, [960, 920])
    tile = source[y:y+160, x:x+960]
    enhanced = contrast(tile)
    overview = mark(source, uv, after, family, [0, 0])
    cv2.rectangle(overview, (x, y), (x+959, y+159), (255, 255, 255), 2)
    panels = [cv2.resize(overview, (960, 540), interpolation=cv2.INTER_AREA), tile,
              mark(enhanced, uv, before, family, [x, y]), mark(enhanced, uv, after, family, [x, y])]
    for panel, text in zip(panels[2:], ("PTZ", "PTZ + depth + zoom")):
        cv2.rectangle(panel, (0, 0), (len(text)*9+12, 23), (36, 32, 28), -1)
        cv2.putText(panel, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    name = f'views/{number:02d}_{info["pts"]}'
    cv2.imencode(".png", source)[1].tofile(out/(name+"_source.png"))
    cv2.imencode(".png", np.vstack(panels))[1].tofile(out/(name+".png"))
    def same(v):
        return all(v[k] == info[k] for k in ("programme", "shot", "frame"))
    stats = {v["model"]:v for v in tables["replay"] if same(v)}
    return dict(info, reason=reason, contour=label, source=name+"_source.png", image=name+".png",
                **{name+"_"+key:stats[name][key] for name in ("prior", "joint_zoom")
                   for key in ("rms", "wall_max", "ice_max")})


def gallery(jobs, config, tables, out):
    lookup = {}
    for job in jobs:
        w = context(job)[0]
        lookup[w["programme"], w["shot"]] = job
    (out/"views").mkdir(exist_ok=True)
    for j, (programme, shot, i, reason, label) in enumerate(select(Path(config["offsets"]), tables), 1):
        tables["examples"].append(card(lookup[programme, shot], i, label, config["labels"], tables, reason, out, j))


def write(out, tables, stats):
    names = {"prior":"围挡与广告校正 PTZ", "grounded":"光心高度、安装倾斜和围挡顶",
             "rigid_zoom":"再加水平平移和焦距项", "joint":"高度和倾斜、分开检验三条高度",
             "joint_zoom":"三条高度与机位联合，再加焦距项"}
    rows = []
    for v in tables["native"]:
        cells = "".join(f'<td>{v[k]:.2f}</td>' for k in ("wall_rms", "ice_rms", "all_rms", "p95", "worst"))
        rows.append(f'<tr><td>{names[v["model"]]}</td>{cells}<td>{v["large_step"]:,}</td></tr>')
    episodes = []
    for v in tables["runs"]:
        if v["model"] != "joint_zoom" or v["change"] != "worse":
            continue
        name = escape(v["programme"]+"/"+v["shot"])
        episodes.append(f'<tr><td>{name}</td><td>{escape(v["contour"])}</td><td>{v["start"]} – {v["stop"]}</td>'
                        f'<td>{v["n"]}</td><td>{v["before"]:.2f} → {v["after"]:.2f}</td></tr>')
    cards = []
    for v in tables["examples"]:
        name = escape(v["programme"]+"/"+v["shot"])
        category = "loss" if "退化" in v["reason"] else ("gain" if "改善" in v["reason"] else "site")
        def text(k):
            return f'{v["prior_"+k]:.2f} → {v["joint_zoom_"+k]:.2f}'
        cards.append(f"""<article data-kind="{category}">
<header>{escape(v["reason"])}　{escape(v["contour"])}</header>
<h3>{name} · {escape(v["mount"])}</h3>
<p><a href="{v["source"]}">未标注原画</a>　{v["time"]}　原片 PTS {v["pts"]}</p>
<p>冰面最大误差 <b>{text("ice_max")}</b>　控制区 <b>{text("wall_max")}</b> px</p>
<a href="{v["image"]}"><img src="{v["image"]}" loading="lazy" alt="原画局部、原投影和联合试算投影"></a>
</article>""")
    nav = {"runs":"连续变化", "residuals":"各材料复算", "replay":"逐曝光复算", "by_shot":"逐镜对照",
           "targets":"单独改高度", "shared":"跨帧共同参数", "channels":"亮度与色度", "materials":"同列围挡",
           "parameters":"响应估计", "zoom":"同站位变焦", "shots":"覆盖范围"}
    if tables.get("run_pairs"):
        nav["run_pairs"] = "同机位相反变化"
    links = "".join(f'<a href="{key}.csv">{title}</a>' for key, title in nav.items())
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>相机高度、接冰边与冰面深度</title>
<style>
body{{margin:auto;max-width:1430px;padding:24px;font:16px/1.6 system-ui;color:#f3f8fc;background:#111b24}}
h1,h2{{line-height:1.2;margin:1.4em 0 .5em}}h3,p{{margin:.35em 0}}p{{color:#c6d5dd}}
a,b,header{{color:#91e1ed}}nav{{display:flex;gap:18px;flex-wrap:wrap;margin:18px 0}}
table{{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%}}section{{overflow:auto}}
th,td{{padding:.5em;text-align:right;border-bottom:1px solid #354451;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}}tr:last-child{{color:#b4e8d5}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(520px,100%),1fr));gap:16px}}
article{{border-radius:12px;padding:15px;background:#1d2b37}}img{{width:100%;height:auto;margin-top:.5em}}
button{{padding:.5em 1em;color:inherit;border:1px solid #57818b;border-radius:22px;background:none;cursor:pointer}}
button[aria-pressed=true]{{background:#a8e4e0;color:#102026}}
</style>
<h1>光心高度、围挡与冰面深度</h1>
<p>检查 {stats["shots"]} 镜的 {stats["exposures"]:,} 次曝光，其中 {stats["used"]:,} 次可用同一批控制区和冰面弧线做深度检验。
下表为原生滚动快门复算，单位为像素。基准使用围挡和广告估计当帧 PTZ，未改动登记相机和冻结场地。</p>
<nav>{links}</nav>
<h2>同一批原片上的物理试算</h2>
<p>三条高度指围挡顶、黄色接冰边和冰面标线。后三列依次给出每帧 RMS 的第 95 百分位、所有分区最大误差和归一化 PTZ 改变量超过 20 的曝光数。前三列按节目和安装组等权。</p>
<section><table><thead><tr><th>试算条件</th><th>控制区 RMS</th><th>冰面 RMS</th><th>整体 RMS</th>
<th>P95</th><th>最坏分区</th><th>大幅调整</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>
<h2>联合试算加焦距项后的连续退化</h2>
<p>同一镜头、同一材料，分区绝对误差中位数从至多 2 px 升至至少 4 px，持续至少六次原始曝光。缺测即断开。表内为各段的中位数。</p>
<section><table><tr><th>节目与镜头</th><th>轮廓</th><th>原片时间</th><th>曝光数</th><th>偏差 px</th></tr>{"".join(episodes)}</table></section>
<h2>原画与投影对照</h2>
<p>每张卡上方为联合试算全图，白框对应下方原尺寸局部。局部从上到下依次为未标记原画、基准增强图、联合试算增强图。
绿色点是冰面实测，橙色点是围挡与广告实测，蓝色十字是投影。点击图片查看原尺寸。</p>
<nav><button aria-pressed="true" data-filter="all">全部</button><button data-filter="loss">退化</button>
<button data-filter="gain">连续改善</button><button data-filter="site">跨机位同位置</button></nav>
<main>{"".join(cards)}</main>
<script>const buttons=document.querySelectorAll('button');
buttons.forEach(btn=>btn.onclick=()=>{{
 buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
 document.querySelectorAll('article').forEach(a=>a.hidden=btn.dataset.filter!=='all'&&a.dataset.kind!==btn.dataset.filter);
}})</script></html>"""
    (out/"index.html").write_text(html, encoding="utf-8")
