"""A compact visual index for diagnostic same-normal comparisons."""
from __future__ import annotations

from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np

from .ptz_arc_report import pictures
from .ptz_geometry import field
from .ptz_inputs import camera, require
from .ptz_junction_report import contrast
from .ptz_offset_model import read_samples
from .ptz_offset_report import group
from .ptz_quality_replay import trial
from .ptz_signals import source_time


def representatives(tables, focus):
    """Prefer simultaneous coverage from multiple mounts, never the largest error."""
    keys = ("programme", "shot", "contour")
    cases = group(tables["plane_pairs"]+tables["within_pairs"], keys)
    lookup = {(v["programme"], v["shot"], v["contour"], v["slot"], v["scope"]):v for v in tables["plane"]}
    for key, rows in sorted(cases.items()):
        if focus and "/".join(key[:2]) not in focus:
            continue
        def priority(pool):
            mounts = {v["other_mount"] for v in pool}
            same = pool[0]["mount"] in mounts
            return (same and len(mounts) > 1, len(mounts), len(pool), min(v["frames"] for v in pool))
        selected = max(group(rows, ("slot",)).values(), key=priority)
        slot = selected[0]["slot"]
        yield key, lookup[(*key, slot, "target")]
        used = set()
        for v in sorted(selected, key=lambda v:(v["other"] != key[0], -v["other_frames"])):
            mount = v["other_mount"]
            # Allow a within-programme example as well as one external example on each mount.
            code = (mount, v["other"] == key[0])
            if code not in used:
                used.add(code)
                yield key, lookup[(v["other"], v["other_shot"], key[2], slot, "all")]


def draw(out, entry, w, path, label_index, index):
    i, stamp = entry["frame"], entry["pts"]
    folder = out/w["programme"]/w["shot"]
    n, a, b = (read_samples(folder/(k+".npz")) for k in ("offsets", "ice", "wall"))
    pts = a["pts"]
    require(stamp == pts[i] and n["fit"][i, -1] == 1., "gallery station")
    _, img = next(pictures(w, pts, pts == stamp))
    active = np.flatnonzero((a["frame"] == i) & (a["material"] == label_index))
    k = active[a["slot"][active] == entry["segment_start"]].item()
    require(a["slot"][k+1] == a["slot"][k]+1 and k+1 in active, "missing ground bracket")
    centre = a["uv"][k]+entry["fraction"]*(a["uv"][k+1]-a["uv"][k])
    with np.load(w["camera"]) as z:
        c = trial(camera(z, w), path)
    delta = n["fit"][i, :3]/[n["fx"][i], n["fx"][i], 960.]
    f = field(w)
    adjusted = replace(c, ctrl=c.ctrl+delta)
    q = adjusted.project(f.core, a["frame"][active], a["xyz"][active])
    require(not q["status"].any(), "invalid gallery projection")
    # Use original resolution for all annotations. Supply the untouched native frame independently.
    annotated = img.copy()
    picked = np.flatnonzero((b["frame"] == i) & n["wall_used"])
    for j in picked:
        color = (0, 190, 255) if b["kind"][j] == 2 else (255, 120, 0)
        cv2.circle(annotated, tuple(np.rint(b["uv"][j]).astype(int)), 4, color, -1)
    for j in np.flatnonzero(a["frame"] == i):
        cv2.circle(annotated, tuple(np.rint(a["uv"][j]).astype(int)), 3, (70, 240, 55), -1)
    cv2.circle(annotated, tuple(np.rint(centre).astype(int)), 19, (40, 40, 255), 3)
    xy = np.clip(np.rint(centre).astype(int)-[480, 96], 0, [960, 888])
    x, y = xy
    crop = img[y:y+192, x:x+960]
    raw = contrast(crop)
    marked = raw.copy()
    for u in q["uv"]:
        cv2.drawMarker(marked, tuple(np.rint(u-xy).astype(int)), (255, 180, 0), cv2.MARKER_CROSS, 7, 1)
    for u in a["uv"][active]:
        cv2.circle(marked, tuple(np.rint(u-xy).astype(int)), 2, (40, 255, 45), -1)
    cv2.circle(marked, tuple(np.rint(centre-xy).astype(int)), 10, (40, 40, 255), 1)
    display = np.vstack([cv2.resize(annotated, (960, 540), interpolation=cv2.INTER_AREA), raw, marked])
    name = f'views/{index:02d}_{stamp}'
    cv2.imencode(".png", img)[1].tofile(out/(name+"_source.png"))
    cv2.imencode(".png", display)[1].tofile(out/(name+".png"))
    return dict(entry, time=source_time(stamp, w["tb"]), image=name+".png", source=name+"_source.png")


def gallery(jobs, tables, out, config):
    (out/"views").mkdir(exist_ok=True)
    sources = {}
    for t, *_ in jobs:
        w = t[1][0][0][0][0][0][0]
        sources[w["programme"], w["shot"]] = w, Path(t[1][2]["previous"]["trial"])
    for idx, (key, entry) in enumerate(representatives(tables, config["focus"]), 1):
        w, path = sources[entry["programme"], entry["shot"]]
        data = draw(out, entry, w, path, config["labels"].index(entry["contour"]), idx)
        tables["examples"].append(dict(data, target="/".join(key[:2])))


def write(out, stats, tables):
    def num(v):
        return "—" if v is None else f"{v:+.2f}"
    body = []
    for v in tables["materials"]:
        name = escape(v["programme"]+"/"+v["shot"])
        cells = "".join(f'<td>{num(v[k])}</td>' for k in ("top", "foot", "ink_y", "prev_y", "rest_y"))
        body.append(f'<tr><td>{name}</td><td>{escape(v["contour"])}</td><td>{v["measured"]}/{v["targets"]}</td>'
                    f'{cells}<td>{v["stable"]}</td><td>{v["conflict"]}/{v["wall_ok"]}</td></tr>')
    sections = []
    for (target, contour, slot), cases in group(tables["examples"], ("target", "contour", "slot")).items():
        blocks = []
        for v in cases:
            blocks.append(f"""<article><h3>{escape(v["programme"])}/{escape(v["shot"])} · {escape(v["mount"])}</h3>
<p>{v["time"]}　PTS {v["pts"]}　<a href="{v["source"]}">查看未标记原片</a></p>
<p>同一法线的反投影偏移中位数 <b>{v["displacement"]:+.0f} mm</b>，共 {v["exposures"]} 次曝光</p>
<a href="{v["image"]}"><img src="{v["image"]}" alt="曝光与局部边界对照" loading="lazy"></a></article>""")
        sections.append(f'<h2>{escape(target)} · {escape(contour)} · 法线 {slot}</h2><div>{"".join(blocks)}</div>')
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>同一曝光与同一场地位置</title>
<style>body{{font:16px/1.6 system-ui;margin:auto;max-width:1450px;padding:22px;background:#111a24;color:#eff4fa}}
h1,h2{{margin-top:1.5em}}p{{color:#c2cfdf}}td,th{{padding:.5em;border-bottom:1px solid #415366;text-align:right}}
td:first-child,td:nth-child(2){{text-align:left}}table{{width:100%;font-variant-numeric:tabular-nums}}
div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(530px,100%),1fr));gap:15px}}
article{{padding:0 14px 14px;background:#1d2a38;border-radius:12px}}img{{width:100%;height:auto}}a,b{{color:#93d5ff}}
nav{{display:flex;gap:18px;flex-wrap:wrap}}section{{overflow:auto}}</style>
<h1>同一曝光与同一场地位置</h1>
<p>共检查 {stats["shots"]} 镜的 {stats["exposures"]:,} 次曝光。{stats["measured"]:,} 次读到稳定轮廓，
其中 {stats["stable_wall"]:,} 次有足够的围挡与广告支持局部 PTZ 诊断。以冰道复核后的相机为基准，未改写登记参数。</p>
<h2>同一曝光内的偏移</h2>
<p>偏移以像素计，向下为正。表中前四种偏移按曝光取中位数。剩余偏移仅统计有可靠 PTZ 对照和至少三个可用站位的曝光。
冲突数统计围挡和广告能同时控制在 2 px 内、加入目标后公共 PTZ 检验超过 2 px 的曝光。</p>
<section><table><tr><th>节目 / 镜头</th><th>目标</th><th>有实测 / 总数</th><th>围挡顶</th><th>围挡底</th><th>广告</th>
<th>冰面</th><th>剩余</th><th>可比较数</th><th>冲突 / 对照通过</th></tr>{"".join(body)}</table></section>
<p>对照通过数为零时，证据不足。<a href="thresholds.csv">不同误差阈值下的对照结果</a></p>
<h2>同一冰面法线上的原片对照</h2>
<p>红圈标出相邻实测点夹住的比较位置。上图的蓝色点和黄色点分别为围挡和广告控制点，下两图为相同裁切的增强图及标记图。
绿色点是实测冰面边界，青色十字是用围挡和广告估计局部 PTZ 后的投影。毫米值为该相机条件下推算的法向距离，向外为正，禁止直接写回场地。</p>
<nav><a href="summary.json">批次统计</a><a href="materials.csv">目标汇总</a><a href="targets.csv">逐次曝光</a>
<a href="synchronous.csv">同帧其他冰面材料</a><a href="plane_transfer.csv">跨节目同法线</a>
<a href="within.csv">同节目跨机位</a><a href="plane_pairs.csv">逐站读数</a><a href="shots.csv">镜头覆盖</a></nav>
{"".join(sections)}</html>"""
    (out/"index.html").write_text(html, encoding="utf-8")
