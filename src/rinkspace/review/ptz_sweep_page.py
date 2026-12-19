"""Offline crops of native pixels, span checks, matched pans and counterexamples from full shots."""
from __future__ import annotations

from html import escape

import cv2
import numpy as np

from . import ptz_depth_model as model
from . import ptz_geometry, ptz_sweep as sw, ptz_sweep_transfer as tr, ptz_sweep_mount as mount
from .ptz_arc_report import pictures
from .ptz_inputs import read, require
from .ptz_junction_report import contrast
from .ptz_revision_page import load_file
from .ptz_signals import source_time
from ..session import ptz_sweep as ss

LABEL = dict(previous="受约束基准", hold="围挡锁焦", free="围挡自由变焦", free_joint="自由变焦＋分层",
             hold_joint="锁焦＋分层", fixed_joint="固定曲线＋分层", both_joint="冰面参与锁焦＋分层",
             both_grounded="冰面参与锁焦＋同高", mount_fit="全片刚性机座")
RESULT = dict(baseline="基准", reject="拦截", reject_full="全片拦截", metric_disagreement="两种检验有分歧", no_sustained_alarm="未触发连续报警")


def tag(row):
    return row["programme"]+"/"+row["shot"]


def select(t):
    jumps = [v for v in t["jumps"] if v["model"] == "mount_fit"]
    if jumps:
        row = max(jumps, key=lambda v:v["jump"])
        yield tag(row), row["frame"], "jump", row, "同一条印刷轮廓 · 独立搜索跳点"
    for r in t["input_agree"]:
        if r["change"] == "worse" and r["layer"] != "tip":
            yield tag(r), r["frame"], "input", r, "受约束曲线退化 · 两种检验一致"
    for change, reason in (("worse", "二维距离报警 · 需对照法向"), ("better", "受约束曲线改善 · 两种检验一致")):
        used = set()
        for r in sorted(t["input_runs" if change == "worse" else "input_agree"], key=lambda v:-v["n"]):
            if change == "worse" and any(tag(v) == tag(r) and v["path"] == r["path"] and v["change"] == change
                    and v["first"] <= r["frame"] <= v["last"] for v in t["input_agree"]):
                continue
            if r["change"] != change or r["programme"] in used or r["layer"] == "tip":
                continue
            used.add(r["programme"])
            yield tag(r), r["frame"], "input", r, reason
    seen = set()
    for v in sorted(t["alerts"], key=lambda r:-r["n"]):
        if v["test"] != "width" or v["model"] != "free" or v["programme"] in seen:
            continue
        seen.add(v["programme"])
        yield tag(v), v["frame"], "width", v, "广告宽度连续退化"
    seen.clear()
    for v in sorted(t["agreed_runs"], key=lambda r:-r["n"]):
        if v["change"] != "worse" or v["model"] != tr.NAME:
            continue
        if v["programme"] in seen and v["layer"] in seen:
            continue
        seen.update((v["programme"], v["layer"]))
        yield tag(v), v["frame"], "full", v, "全片回放发现退化"
    seen.clear()
    groups = [v for v in t["sweeps"] if v["limit"] == .05 and v["pairs"]]
    for v in sorted(groups, key=lambda row:-row["pairs"]):
        group = (v["mount"], v["programme"] if v["mount"] == "secondary" else "")
        if group in seen:
            continue
        seen.add(group)
        matches = [r for r in t["pairs"] if tag(v) == tag(r) and v["limit"] == r["limit"]
                   and r["status"] == "paired" and r["contour"] == v["contour"]]
        row = min(matches, key=lambda x:abs(x["free"]-v["free"]))
        for side, title in (("left", "左"), ("right", "右")):
            yield tag(v), row[side], "pair", row, "同镜同站 · "+title


def crop(img, centre, size):
    origin = np.clip(np.rint(np.asarray(centre)-np.asarray(size)/2.).astype(int), 0,
                     np.array(img.shape[1::-1])-size)
    x, y = origin
    return img[y:y+size[1], x:x+size[0]].copy(), origin


def mark(img, points, origin, colour, size=2):
    result = img.copy()
    for p in points:
        cv2.circle(result, tuple(np.rint(p-origin).astype(int)), size, colour, -1, cv2.LINE_AA)
    return result


GREEN, BLUE, PINK = (56, 255, 55), (255, 202, 0), (125, 0, 255)


def width_card(img, t, row, i):
    v = next(r for r in t["widths"] if tag(row) == tag(r) and r["frame"] == i and r["panel"] == row["material"])
    panels = []
    for x in (v["x0"], v["x1"]):
        r = next(z for z in t["sides"] if tag(z) == tag(row) and z["frame"] == i and abs(z["x"]-x) < .001)
        patch, off = crop(img, [x, r["y"]], (128, 154))
        copy = patch.copy()
        for err, colour, dy in [(r["previous"], BLUE, -34), (0., GREEN, 0), (r["free"], PINK, 34)]:
            u = int(round(x-err-off[0]))
            y = int(round(r["y"]-off[1]))
            cv2.line(copy, (u, y+dy-10), (u, y+dy+10), colour, 1)
            cv2.line(copy, (u, y+dy), (u+5, y+dy), colour, 1)
        panels.extend((patch, copy))
    image = cv2.resize(np.hstack(panels), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    return image, (f'{v["panel"]} · 实测横跨 {v["x1"]-v["x0"]:.1f} px · 宽度差 '
                   f'{v["previous"]:+.2f} → {v["free"]:+.2f} px · 锁焦 {v["hold"]:+.2f} px')


def full_card(job, img, row, i):
    f = ptz_geometry.field(ss.context(job)[0])
    shot = mount.assemble(job)
    at = np.flatnonzero((shot.frame[:shot.n] == i) & (shot.pid[:shot.n] == f.ids[row["path"]]))
    c = ss.baseline(job)
    key = read(job[1]/"transfer.json")["key"]
    epoch = key["parameters"]
    from .ptz_depth_report import installation
    key_id = installation(shot.w)
    off = {(key_id, k):epoch[k] for k in (*model.MOUNT, "octave")}
    off.update({k:epoch[k] for k in model.SURFACE})
    solution = (off, {key_id:key["centre"]})
    g, b, _, _ = tr.transform(shot, c, solution)
    a = {k:v[at] for k, v in shot.a.items() if k in ("path", "frame", "station", "uv", "radius", "fixed", "s")}
    a.update(row=at, keep=np.ones(len(at), bool))
    xyz = [a["uv"]]
    for surface, camera in ((f, c), (g, b)):
        raw = ptz_geometry.residuals(surface, a, camera, init=a["s"])
        require(np.isfinite(raw["err"]).all(), "lost visual example")
        xyz.append(a["uv"]-raw["duv"])
    tile, origin = crop(img, [row["x"], row["y"]], (832, 122))
    bg = contrast(tile) if row["layer"] == "ice" else tile
    return np.vstack([tile]+[mark(bg, p, origin, colour) for p, colour in zip(xyz, (GREEN, BLUE, PINK))]), (
        f'{row["path"]} · {row["n"]} 帧 · 绝对残差 {row["normal_before"]:.2f} → {row["normal_after"]:.2f} px')


def pair_card(job, img, row, i):
    a = load_file(job[1]/"sweep.npz")["samples"]
    pick = (a[:, 0] == i) & (a[:, 1] == job[3].index(row["contour"]))
    v = a[pick]
    point = v[v[:, 2] == row["slot"]][0]
    tile, origin = crop(img, point[3:5], (832, 108))
    bg = contrast(tile)
    overlays = []
    for k, colour in ((None, GREEN), (sw.PREV, BLUE), (sw.REST, PINK)):
        xy = v[:, 3:5].copy()
        if k is not None:
            xy[:, 1] -= v[:, k]
        box = mark(bg, xy, origin, colour, 1)
        u = int(round(point[3]-origin[0]))
        cv2.line(box, (u, 0), (u, 14), colour, 2)
        overlays.append(box)
    return np.vstack([tile, *overlays]), (f'{row["contour"]} · 站 {row["slot"]} · 右减左 '
        f'{row["previous"]:+.2f} → {row["free"]:+.2f} px · 锁焦 {row["hold"]:+.2f} px')


def input_card(job, img, row, i):
    """Mark the closest location in the shared candidate set for each raw observation."""
    from .ptz_inputs import camera
    from .ptz_sweep_station import project, seed
    shot = mount.assemble(job)
    f = shot.f
    ids = np.flatnonzero((shot.frame[:shot.n] == i) & (shot.pid[:shot.n] == f.ids[row["path"]]))
    with np.load(shot.w["camera"]) as data:
        old = camera(data, shot.w)
    b = ss.baseline(job)
    a = {k:v[ids] for k, v in shot.a.items() if k in ("path", "frame", "station", "uv", "radius", "fixed", "s")}
    a.update(row=ids, keep=np.ones(len(ids), bool))
    world = [seed(f, a)]+[ptz_geometry.residuals(f, a, c, init=a["s"])["xyz"] for c in (old, b)]
    points = [a["uv"]]
    for c in (old, b):
        xy = np.stack([project(f, c, a["frame"], p) for p in world])
        nearest = np.linalg.norm(xy-a["uv"], axis=2).argmin(0)
        points.append(xy[nearest, np.arange(len(ids))])
    tile, off = crop(img, [row["x"], row["y"]], (832, 122))
    bg = contrast(tile) if row["layer"] == "ice" else tile
    return np.vstack([tile]+[mark(bg, p, off, colour) for p, colour in zip(points, (GREEN, BLUE, PINK))]), (
        f'{row["path"]} · {row["n"]} 帧 · 共同候选距离 {row["before"]:.2f} → {row["after"]:.2f} px')


def gallery(jobs, out, t):
    lookup = {ss.tag(job):job for job in jobs}
    (out/"views").mkdir(exist_ok=True)
    for n, (key, i, kind, r, title) in enumerate(select(t), 1):
        job = lookup[key]
        w = ss.context(job)[0]
        clock = ss.baseline(job).pts
        _, img = next(pictures(w, clock, clock == clock[i]))
        if kind == "jump":
            region, off = crop(img, [r["x"], r["y"]], (448, 162))
            vis = region.copy()
            for x, y, color in (("x", "y", GREEN), ("u1", "v1", PINK), ("fixed_x", "fixed_y", BLUE)):
                cv2.drawMarker(vis, tuple(np.rint(np.array([r[x], r[y]])-off).astype(int)), color,
                               cv2.MARKER_CROSS, 11, 1)
            vis = cv2.resize(np.vstack([region, vis]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            text = (f'独立搜索落点相差 {r["jump"]:.2f} px · 同站最大位移 {r["bound"]:.2f} px · '
                    f'共同候选距离 {r["paired_before"]:.2f} → {r["paired_after"]:.2f} px')
        elif kind == "width":
            vis, text = width_card(img, t, r, i)
        elif kind == "input":
            vis, text = input_card(job, img, r, i)
        elif kind == "full":
            vis, text = full_card(job, img, r, i)
        else:
            vis, text = pair_card(job, img, r, i)
        rec = dict(programme=w["programme"], shot=w["shot"], frame=i, pts=int(clock[i]),
                   time=source_time(int(clock[i]), w["tb"]), kind=kind, title=title, text=text)
        for label, frame in (("source", img), ("image", vis)):
            path = f"views/{n:02d}_{clock[i]}_{label}.png"
            ok, buf = cv2.imencode(".png", frame)
            require(ok, "failed PNG")
            buf.tofile(out/path)
            rec[label] = path
        t["examples"].append(rec)


def write(out, t, info):
    def table(head, rows):
        def cell(v):
            value = (f"{v:.3f}" if isinstance(v, float) else str(v)) if v is not None else "—"
            return "<td>"+escape(value)+"</td>"
        return ('<div class="scroll"><table><thead><tr>'+"".join("<th>"+s+"</th>" for s in head)
                +"</tr></thead><tbody>"+"".join("<tr>"+"".join(map(cell, row))+"</tr>" for row in rows)
                +"</tbody></table></div>")

    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>平摇、变焦与全片复核</title><style>
    body{background:#f3f5f6;color:#162836;font:16px/1.65 system-ui,sans-serif;margin:3vw auto;padding:0 4vw;max-width:1180px}
    h1,h2{line-height:1.35;letter-spacing:.01em}h2{margin-top:2em}a{color:#075e70}p{max-width:88ch}
    table{background:white;font-size:14px;min-width:100%;border-collapse:collapse;white-space:nowrap}
    td,th{text-align:right;border-bottom:1px solid #d6e2e5;padding:.5em .9em}td:first-child,th:first-child{text-align:left}
    th{background:#20424c;color:#fff}tr:hover{background:#e6f5f8} .scroll{overflow:auto}article{background:white;
    border:1px solid #d6e2e5;border-radius:8px;padding:1em;margin:1em auto}img{display:block;width:100%;max-width:1024px}
    small{color:#415a6c}nav a{display:inline-block;margin-right:1em}.t{color:#076959}button{font:inherit}
    </style><h1>同镜平摇与全片复核</h1>""",
    f'<p>{info["programmes"]} 套节目 · {info["shots"]} 镜 · {info["exposures"]:,} 次曝光 · '
    f'{info["paired"]:,} 次围挡与冰面共视 · {info["wide"]:,} 次曝光有足够宽的广告</p>',
    '<p>先看广告能否支持变焦，再核实冰面和其他材料是否同步改善。距离单位为原片像素。</p>']
    html.append("<nav>"+"".join(f'<a href="{k}.csv">{title}</a>' for k, title in
        (("input_shots","输入相机逐镜"), ("input_agree","两种检验一致"), ("input_runs","二维距离"), ("input_normal","法向误差"), ("input_checks","新测量对照"), ("gate","自动拦截"), ("protected","历史退化段"), ("shared","同帧双材料"), ("widths","广告宽度"), ("alerts","连续变化"), ("cross","同站互换"),
         ("materials","冰面分材料"), ("matched","同位置核对"), ("paired_runs","全片连续段"), ("examples","原片索引")))+"</nav>")
    html.append("<h2>输入相机与受约束曲线</h2>")
    html.append("<p>逐镜比较方向为输入相机到受约束曲线。下表按节目汇总镜头数。新退化列要求原有轮廓的二维距离和法向检查在相同曝光上一致，或复读冰面、广告宽度触发连续退化。仅一种轮廓检验报警时单列。"
                "通过原有检查但没有共视证据的镜头单列。缺失时保留输入。下文的物理试算均以受约束曲线为起点。</p>")
    summary = []
    for programme in dict.fromkeys(v["programme"] for v in t["input_shots"]):
        group = [r for r in t["input_shots"] if r["programme"] == programme]
        summary.append([programme, len(group), sum(r["decision"] == "regression" for r in group),
                        sum(r["decision"] == "metric_disagreement" for r in group),
                        sum(r["decision"] == "no_shared_view" for r in group),
                        sum(r["decision"] == "no_sustained_alarm" for r in group)])
    html.append(table(("节目", "镜头", "有新退化", "检验分歧", "缺共视证据", "有共视且无连续退化"), summary))
    html.extend(["<h2>哪些变化会被拦下</h2>",
        table(("方案","围挡 RMS","冰面 RMS","宽度退化次数","冰面退化段","全片退化段","共同候选退化段","两者一致","判定"),
          ([LABEL[r["model"]], r["wall_rms"], r["ice_rms"], r["width_bad"], r["ice_worse_runs"],
           r.get("full_runs"), r.get("paired_runs"), r.get("agreed_runs"), RESULT[r["decision"]]] for r in t["gate"])),
        "<p>宽度误差增加至少 4 px，或同材料绝对残差中位数从至多 2 px 增到至少 4 px，连续 6 帧触发。"
        "表中全片三列仅针对能覆盖原有曲线的两种试算。全片按路径逐帧计，同帧多条路径分别记录。</p>"])
    rows = []
    for r in t["full"]:
        if r["group"] != "all":
            continue
        matched = [v for v in t["matched"] if v["model"] == r["model"]]
        rows.append([LABEL[r["model"]], r["n"], r["before_rms"], r["after_rms"], r["worse"],
                     sum(x["worse"] for x in matched), sum(x["better"] for x in matched)])
    html.extend(["<h2>全片原始对应与补充观测</h2>",
        table(("方案", "观测数", "原 RMS", "试算 RMS", "原算法退化", "同候选退化", "同候选改善"), rows),
        "<p>原算法沿各自的轮廓切线更新位置，再量法向残差。共同候选检查把初始位置和两次搜索所得的位置同时投回两版，"
        "比较同一组候选中最小的二维距离，避免复杂字形跳点。固定点保持原位置。</p>"])
    html.extend(["<h2>上轮退化区段的原片复核</h2>",
        "<p>保持上轮每段起止曝光，用同样的材料分区比较绝对误差中位数。上轮深度试验以围挡自由变焦为起点。</p>",
        table(("节目 / 镜头","材料","时间","基准","围挡变焦","自由变焦＋分层","锁焦＋分层","固定曲线＋分层","全片机座"),
              ([tag(r), r["contour"], r["start"], r["previous"], r["free"], r["free_joint"], r["hold_joint"],
                r["fixed_joint"], r["mount_fit"]] for r in t["protected"] if r["change"] == "worse"))])
    sweeps = [r for r in t["sweeps"] if r["limit"] == .05 and r["pairs"]]
    html.extend(["<h2>同一站位从画面左侧移到右侧</h2>",
        "<p>焦距跨度上限 5%，两侧各连续三次原片读数。右减左，向下为正。倾斜列仅取有足够控制的站位。</p>",
        table(("节目 / 镜头","机位","轮廓","站位数","原值","锁焦","自由变焦","另调横滚","横滚可比站"),
              ([tag(r), r["mount"], r["contour"], r["pairs"], r["previous"], r["hold"], r["free"],
                r["roll"], r["roll_n"]] for r in sweeps))])
    captions = dict(input="从上到下依次为原图、绿色原有观测、蓝色输入相机、红色受约束曲线。冰面后三排增强局部对比度。",
                    width="每侧原图与标记并排。短线分别表示基准投影、实测和围挡推算变焦后的投影。",
        pair="从上到下依次为原图、绿色实测、蓝色基准、红色围挡变焦。竖线标出同一站位所在列。",
        full="从上到下依次为原图、绿色原有观测、蓝色基准、红色固定曲线分层试算。冰面后三排增强局部对比度。",
        jump="上方为原图。绿色为观测，蓝色为同站投影，红色为独立搜索结果。")
    html.append("<h2>原片证据</h2><p>点击裁切查看无叠加的完整曝光。标记基于原始像素坐标。镜内序号从 0 起算。</p>")
    for row in t["examples"]:
        src, img = row["source"], row["image"]
        html.append(f'<article><strong class="t">{row["title"]}</strong> · {escape(tag(row))} · '
                    f'{row["time"]} · PTS {row["pts"]} · 第 {row["frame"]} 帧'
                    f'<p>{escape(row["text"])}</p><a href="{src}"><img src="{img}" loading="lazy" alt="原片对照"></a>'
                    f'<small>{captions[row["kind"]]}</small></article>')
    html.append("</html>")
    (out/"index.html").write_text("\n".join(html), encoding="utf-8")
