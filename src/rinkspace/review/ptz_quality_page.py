"""Local evidence page with source-decoded comparisons and context for material conflicts."""
from __future__ import annotations

from html import escape

import cv2
import numpy as np

from .ptz_geometry import field
from .ptz_inputs import cameras, read, require
from .ptz_quality import MATCH, OFFSET, SUSPECT
from .ptz_signals import source_time


def original(w, pts):
    import av
    from fractions import Fraction
    with av.open(w["source"]) as reader:
        video = reader.streams.video[0]
        require(video.time_base == Fraction(*w["tb"]), "time base")
        reader.seek(int(pts), stream=video)
        frame = next(f for f in reader.decode(video) if f.pts >= pts)
        require(frame.pts == pts, "missing source frame")
        return frame.to_ndarray(format="bgr24")


def panel(w, pts, xy, normal, shift, signed, title):
    """Pixel-preserving paired crops. No colour overlays on the left."""
    image = original(w, pts)
    u, v = np.rint(xy).astype(int)
    x, y = np.clip(u-102, 0, 1920-204), np.clip(v-46, 0, 1080-92)
    raw = cv2.resize(image[y:y+92, x:x+204], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    marked = raw.copy()
    t = np.array([-normal[1], normal[0]])
    for pos, side, colour in [(0, -1, (255, 235, 0)), (-signed, 1, (0, 206, 255)),
                              (shift, 0, (60, 255, 90))]:
        if not np.isfinite(pos) or (side == -1 and not np.isfinite(signed)):
            continue
        center = 2*(xy-[x, y]+normal*pos)+.5
        a, b = ([-5, 5] if side == 0 else [8*side, 29*side])
        def loc(s):
            return tuple(np.rint(center+s*t).astype(int))
        cv2.line(marked, loc(a), loc(b), (30, 30, 30), 3, cv2.LINE_AA)
        cv2.line(marked, loc(a), loc(b), colour, 1, cv2.LINE_AA)
    canvas = np.full((214, 820, 3), 28, np.uint8)
    canvas[30:, :408] = raw
    canvas[30:, 412:] = marked
    cv2.putText(canvas, title, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, .51, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas

def examples(tables):
    """One longest local run and one high-contrast reread per programme."""
    for programme in dict.fromkeys(v["programme"] for v in tables["shots"]):
        for key, score in (("events", "exposures"), ("continuous", "strength")):
            rows = [v for v in tables[key] if v["programme"] == programme]
            if rows:
                yield key, max(rows, key=lambda v: float(v[score]))


def picture(item, row):
    w, src, dest, _ = item
    with np.load(dest/"scores.npz") as z, np.load(dest/"profiles.npz") as p:
        ids = np.flatnonzero((z["row"] == int(row["row"])) & ~z["secondary"] &
                             (z["pts"][z["frame"]] == int(row["pts"])))
        require(len(ids) == 1, "panel pointer")
        i = ids[0]
        xy, n = p["uv"][i], p["normal"][i]
        shift = z["measurements"][i, 0] if z["state"][i] in (MATCH, OFFSET, SUSPECT) else np.nan
        signed = z["signed"][i]
        title = f'{w["programme"]} {w["shot"]} {row["pts"]} #{row["row"]} {row["label"]}  d={signed:.1f}  shift={shift:.1f}'
        return panel(w, int(row["pts"]), xy, n, shift, signed, title)


def context(item, row):
    w, src, dest, _ = item
    labels = read(src/"paths.json")
    pid = row["pid"]
    f, cam = field(w), cameras(w)[0]
    idx = np.flatnonzero(cam.pts == row["pts"]).item()
    raw = original(w, row["pts"])
    marked = raw.copy()
    with np.load(dest/"profiles.npz") as p, np.load(dest/"scores.npz") as z:
        hits = ((z["path"] == pid) & (z["frame"] == idx) & (z["row"] >= 0) & ~z["secondary"])
        dots = p["uv"][hits]
        conflict = z["competing"][hits] >= 0
    other = row["competing"].rsplit(":", 1)[0]
    for k, (key, name, _) in enumerate(labels):
        if k != pid and name not in (other+":outer", other+":middle"):
            continue
        xyz = f.at(key, np.linspace(0., 1., 601))[0]
        proj = cam.project(f.core, np.full(len(xyz), idx), xyz)
        loc = proj["uv"]
        valid = np.flatnonzero((proj["status"] == 0) & (loc > -8).all(1) & (loc < [1928, 1088]).all(1))
        for segment in np.split(valid, np.flatnonzero(np.diff(valid) != 1)+1):
            if len(segment) >= 2:
                cv2.polylines(marked, [np.rint(loc[segment]).astype(np.int32)], False,
                              (0, 190, 255) if k == pid else (255, 130, 216), 2, cv2.LINE_AA)
    for xy, bad in zip(dots, conflict):
        cv2.circle(marked, tuple(np.rint(xy).astype(int)), 5, (255, 250, 0) if bad else (80, 80, 80), 2)
    return np.vstack([cv2.resize(im, (1152, 648), interpolation=cv2.INTER_AREA) for im in (raw, marked)])


def picture_file(directory, name, canvas):
    path = directory/(name+".png")
    cv2.imencode(".png", canvas)[1].tofile(path)
    return "panels/"+path.name


def sequence_picture(item, row):
    """The flanking exposures show only their own image reading."""
    w, _, _, _ = item
    xy = np.array([row["x"], row["y"]])
    n = (np.array([row["proposed_x"], row["proposed_y"]])-xy)/row["shift"]
    tiles = []
    for prefix in ("prev_", "", "next_"):
        pts = row[prefix+"pts"]
        shift = row[prefix+"shift"]
        title = f'{w["programme"]} {w["shot"]} PTS {pts} {row["label"]}   shift={shift:.1f}'
        if not prefix:
            title += f'   #{row["row"]}'
        tiles.append(panel(w, pts, xy, n, shift, np.nan if prefix else row["packet_error"], title))
    return np.vstack(tiles)


def gallery(items, tables, out):
    index = {(w["programme"], w["shot"]):(w, src, dest, spec) for w, src, dest, spec in items}
    directory = out/"panels"
    directory.mkdir(exist_ok=True)
    sequence = []
    for i, (key, row) in enumerate(examples(tables)):
        work = index[row["programme"], row["shot"]]
        src = picture_file(directory, "local_%02d" % i, picture(work, row))
        title = "持续偏离" if key == "events" else "两侧邻点和前后帧支持复读"
        sequence.append((row, src, title))
    for i, row in enumerate(tables["identity"][:2]):
        work = index[row["programme"], row["shot"]]
        src = picture_file(directory, "identity" if not i else "identity_%02d" % i, context(work, row))
        sequence.insert(0, (row, src, "材料身份冲突"))
    for i, row in enumerate(tables["anchors"]):
        work = index[row["programme"], row["shot"]]
        src = picture_file(directory, "sequence_%02d" % i, sequence_picture(work, row))
        sequence.insert(0, (row, src, "前后帧独立复读"))
    return sequence


def summary_lines(s, tables):
    covered = s["supported"]+s["projection"]
    lines = [
        f'{s["programmes"]} 套节目 · {s["shots"]} 镜头 · {s["exposures"]:,} 次原片曝光 · {s["midpoints"]:,} 个模型帧间时刻',
        f'原包有效行 {s["original"]:,}，局部画面支持 {covered:,}，其中 {s["projection"]:,} 个点显示投影偏离。'
        f'按同一镜头、同一路径和连续同号偏差归成 {s["events"]:,} 段。',
        f'复读候选 {s["reread"]:,}，两侧可见邻点也支持的有 {s["flanked"]:,} 个，其中 {s["continuous"]:,} 个还通过了前后两帧复读。'
        f'另有 {s["conflict"]:,} 个点与其他材料冲突，保留原始身份并暂停用于相机对照。',
        f'把前后帧支持的候选按镜头内路径合并，得到 {s["locations"]} 组。'
        f'其中圆环两边都入选且接近同列、能唯一配对的有 {s["width_pairs"]} 对，'
        f'复读宽度缩小至少 4 px 的有 {s["narrower"]} 对，增大至少 4 px 的有 {s["wider"]} 对。',
        f'弱对比 {s["weak"]:,}，边界歧义 {s["ambiguous"]:,}，遮挡或邻域被遮 {s["masked"]:,}，'
        f'边界越界、固定点缺第二条边或无法判读 {s["unresolved"]:,}。',
        f'{s["empty"]:,} 次曝光没有有效原点，共 {s["gaps"]:,} 个时段。'
        f'额外扫描 {s["probes"]:,} 个投影附近缺点的位置，{s["probe_signal"]:,} 处检测到局部结构。'
        '补测线索与原点分列。',
        f'两圈优先报警 {s["priority"]:,} 对，涉及 {s["unique_priority"]:,} 次曝光。'
        f'两端各 30 px 内都有同层原点 {s["priority_counts"]["both_30"]} 对，'
        f'同时得到原点画面支持 {s["priority_counts"]["both_supported_30"]} 对，'
        f'主扫描窗碰到画面信息框 {s["priority_counts"]["hud"]} 对。',
        f'历史样本检查 {s["checks"]} 项，失败 {s["failed"]} 项。所有源时间均来自整数 PTS。'
    ]
    for name, row in s.get("comparison", {}).items():
        lines.append(f'{name} 在同一批 {row["rows"]:,} 个可用曲线点上重放。'
                     f'绝对误差增加至少 4 px 的有 {row["worse_4"]:,} 个，减少至少 4 px 的有 {row["better_4"]:,} 个，'
                     f'两版未能配对 {row["lost"]:,} 个，发现 {row["regressions"]} 段持续退化。')
    for r in tables.get("controls", []):
        lines.append(f'{r["programme"]} {r["shot"]} · PTS {r["pts"]} · {r["count"]} 点画面复读后的法向绝对误差中位数'
                     f'从登记 {r["registered"]:.2f} px 变为 {r["candidate"]} 的 {r["trial"]:.2f} px。')
    return lines


def publish(items, tables, summary, out):
    pics = gallery(items, tables, out)
    lines = summary_lines(summary, tables)
    title = "原片观测质量与 PTZ 视觉验收"
    links = {"shots":"镜头", "frames":"逐曝光", "materials":"材料", "locations":"复读分组", "widths":"近同列环宽",
             "continuous":"双侧与邻帧支持", "peers":"双侧支持复读", "rereads":"全部复读", "anchors":"锚点复读",
             "conflicts":"身份冲突点", "identity":"身份冲突段", "events":"持续偏离", "drift":"偏离逐帧",
             "gaps":"无点区间", "tips":"圈端", "pairs":"圈距", "checks":"回归检查",
             "comparison":"相机对照", "controls":"画面对照点", "regressions":"持续退化"}
    nav = " ".join(f'<a href="{key}.csv">{links[key]}</a>' for key in links if key in tables)
    content = []
    for row, image, kind in pics:
        name = f'{kind} · {row["programme"]} {row["shot"]} · {row["time"]} · PTS {row["pts"]} · {row["label"]}'
        content.append(f'<figure><figcaption>{escape(name)}</figcaption>'
                       f'<a href="{image}"><img loading="lazy" alt="{escape(name)}" src="{image}"></a></figure>')
    sections = []
    times = {(w["programme"], w["shot"]): w["tb"] for w, *_ in items}
    for key in ("identity", "events", "gaps", "regressions"):
        if not tables.get(key):
            continue
        rows = []
        for r in tables[key]:
            duration = r["exposures"]
            a, b = r["programme"], r["shot"]
            tb = times[a, b]
            period = source_time(r.get("start", r["pts"]), tb)+" – "+source_time(r["end"], tb)
            label = r.get("label", "无点")
            value = {"identity": r.get("competing"), "events":r.get("median_px"),
                     "regressions":r.get("median_increase_px"), "gaps":r.get("with_signal")}[key]
            cells = (a, b, period, duration, label, r.get("candidate", ""), value)
            rows.append("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in cells)+"</tr>")
        column = {"identity":"可能的色环","events":"偏离中位 px","regressions":"增加中位 px","gaps":"有局部信号的曝光"}[key]
        sections.append(f'<details><summary>{links[key]} · {len(rows)}</summary><div><table>'
                        f'<thead><tr><th>节目</th><th>镜头</th><th>原片时间</th><th>曝光</th>'
                        f'<th>材料</th><th>候选</th><th>{column}</th></tr></thead><tbody>{"".join(rows)}</tbody>'
                        '</table></div></details>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{margin:3em auto;padding:0 4vw;max-width:1060px;background:#f4f7fa;color:#142947;font:16px/1.7 system-ui}}
h1,h2{{letter-spacing:.02em}}p{{margin:.6em 0}}nav{{display:flex;flex-wrap:wrap;gap:6px;margin:1em 0}}
nav a,summary{{background:#174356;color:white;text-decoration:none;padding:.35em .85em;border-radius:5px;cursor:pointer}}
details{{margin:.6em 0}}details div{{max-height:440px;overflow:auto}}table{{border-collapse:collapse;width:100%;
white-space:nowrap;font-size:14px}}td,th{{padding:.5em .75em;text-align:left}}tr:nth-child(even),figure{{background:white}}
figure{{padding:1em;margin:1em 0}}img{{width:100%;display:block;margin-top:.6em}}input{{padding:.65em;width:70%}}</style>
<h1>{title}</h1>{''.join('<p>'+escape(x)+'</p>' for x in lines)}<nav>{nav}</nav>
<h2>连续区间</h2><input id="filter" placeholder="按节目、镜头、材料或候选筛选" aria-label="筛选">
{''.join(sections)}<h2>原片对照</h2><p>全景上方是原片，下方黄线为登记直线，粉线为相邻圆环，青点为身份冲突。局部图左边是原片，右边青色短线为原点，绿色为复读，黄色为登记投影的法向位置。短线沿切向错开以免互相遮挡。点击图片查看大图。</p>
{''.join(content)}<script>document.querySelector('#filter').oninput=e=>{{
const words=e.target.value.toLowerCase().trim().split(/\\s+/);
for(const r of document.querySelectorAll('tbody tr,figure'))r.hidden=!words.every(w=>r.textContent.toLowerCase().includes(w))
}}</script></html>"""
    (out/"index.html").write_text(html, encoding="utf-8")
    (out/"findings.md").write_text("# "+title+"\n\n"+"\n\n".join(lines)+
        "\n\n[原片对照与区间筛选](index.html) · [输入绑定](bindings.json)\n", encoding="utf-8")
