"""Native-clock diagnostics for new programmes, including unsupported times."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import os

import cv2
import numpy as np

from .draw import overlay, top_down, text
from .ptz_arc_report import pictures
from .ptz_geometry import field
from .ptz_inputs import require
from ..session.ptz_resection import spline


def seed_camera(w, k):
    s = w["shots"][k]
    with np.load(w["out"]/(k+"_seed.npz")) as z:
        require(str(z["source_sha256"]) == w["source_sha256"] and str(z["field_sha256"]) == w["field"]
                and np.array_equal(z["pts"], s["pts"]) and np.array_equal(z["live"], s["live"])
                and str(z["config_sha256"]) == w["config_sha256"], k+" navigation binding")
        return spline(s["pts"][s["live"]], w["tb"], z["rig"], z["context_ptz"][s["live"]])


@lru_cache(maxsize=2)
def display_paths(f, omit_centre=False):
    cuts, blocks, cursor = [], [], 0
    from .ptz_geometry import house_centers
    omit = house_centers(f) if omit_centre else None
    for index, (k, p) in enumerate(f.paths.items()):
        if omit is not None and omit[index]:
            continue
        kind = p["kind"]
        if kind == 8:
            knots = np.union1d(p["knots"], np.linspace(0., 1., 13))
        else:
            count = {7:4097, 0:513, 1:257, 6:193}[kind]
            knots = np.linspace(0., f.period if kind == 7 else 1., count)
        pts = f.exact(k, knots)
        cuts.append(dict(begin=cursor, end=cursor+len(pts), layer=p["layer"], label=p["label"]))
        blocks.append(pts)
        cursor += len(pts)
    world = np.concatenate(blocks)
    return world, cuts, top_down(world, cuts)


def render(w, f, c, i, im, k, uv=(), *, display=None):
    world, cuts, overview = display_paths(f, True) if display is None and w.get("omit_centre") else (
        display_paths(f) if display is None else display)
    pose = c.pose(f.core, c.time[i])
    loc = (world-pose["centre"])@pose["rotation"][0].T
    # Conservative frustum with halo. No test on residual or confidence.
    use = ((loc[:, 2] > 0) & (abs(loc[:, 0])*pose["fx"][0] < 1750*loc[:, 2]) &
           (abs(loc[:, 1])*pose["fy"][0] < 1350*loc[:, 2]))
    js = np.flatnonzero(use)
    proj = c.project(f.core, np.full(len(js), i), world[js])
    q = dict(uv=np.full((len(world), 2), np.nan), status=np.full(len(world), -1, int),
             root_equality_px=np.full(len(world), np.nan))
    for key in q:
        q[key][js] = proj[key]
    active = [a for a in cuts if use[a["begin"]:a["end"]].any()]
    return overlay(im, q, active, overview, c.pts[i], Fraction(*w["tb"]), uv, k, i, len(c.pts))[0]


def preview(w, args):
    f = field(w)
    for k in ([args.shot] if args.shot else w["shots"]):
        c = seed_camera(w, k)
        with np.load(w["out"]/(k+"_seed.npz")) as z:
            idx = z["flow_idx"]
            live = z["live"]
            err = np.linalg.norm(z["flow_uv"], axis=1)
            times = np.unique(idx[live[idx] & live[idx+1]])
            worst = times[np.argmax([np.nanmedian(err[idx == i]) for i in times])]-np.flatnonzero(live)[0]
        sel = [0, len(c.pts)//2, len(c.pts)-1, worst, worst+1]
        wanted = np.isin(np.arange(len(c.pts)), sel)
        panels = {}
        for i, im in pictures(w, c.pts, wanted):
            img = render(w, f, c, i, im, k)[:, :1920]
            cv2.imwrite(str(w["out"]/f"{k}_initial_{c.pts[i]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            panels[i] = cv2.resize(img, (608, 342), interpolation=cv2.INTER_AREA)
            text(panels[i], k+" %.3fs"%(c.pts[i]*float(Fraction(*w["tb"]))), (15, 21), .6)
        cv2.imwrite(str(w["out"]/(k+"_start.jpg")), np.hstack([panels[i] for i in sel[:3]]))
        cv2.imwrite(str(w["out"]/(k+"_pair.jpg")), np.hstack([panels[i] for i in sel[3:]]))


def annotate(w, f, c, i, im, k, a, review, ix):
    from .draw import COLORS
    fixed = a["family"][ix] == 7
    motif = a["fixed"][ix] & ~fixed
    trim = a["trim_inferred"][ix] if "trim_inferred" in a else np.zeros(len(ix), bool)
    layer = review["layers"][i]
    disputed = a["ring_ambiguous"][ix] if "ring_ambiguous" in a else np.zeros(len(ix), bool)
    if "patch_ambiguous" in a:
        disputed = disputed | a["patch_ambiguous"][ix]
    direct = ix[~fixed & ~motif & ~trim & ~disputed]
    result = render(w, f, c, i, im, k, a["uv"][direct])
    result[:65, :1920] = im[:65]
    for xy in a["uv"][ix[fixed]]:
        cv2.drawMarker(result, tuple(np.rint(xy).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 10, 2)
    for xy in a["uv"][ix[motif]]:
        cv2.drawMarker(result, tuple(np.rint(xy).astype(int)), (255, 255, 0), cv2.MARKER_DIAMOND, 9, 2)
    for xy in a["uv"][ix[trim]]:
        cv2.drawMarker(result, tuple(np.rint(xy).astype(int)), (0, 170, 255), cv2.MARKER_TRIANGLE_UP, 6, 1)
    for xy in a["uv"][ix[disputed]]:
        cv2.drawMarker(result, tuple(np.rint(xy).astype(int)), (200, 200, 200), cv2.MARKER_TILTED_CROSS, 7, 1)
    side = result[:, 1920:]
    side[:320] = 22
    elapsed = int(c.pts[i])*float(Fraction(*w["tb"]))
    minutes = int(elapsed//60)
    label = f'{minutes:02d}:{elapsed % 60:06.3f}'
    text(side, f'{k.upper()}  /  {w["shots"][k]["mount"]}    {label}   PTS {c.pts[i]}', (22, 39), .78)
    depth = w.get("marking_depth_mm", 0.)
    trial = f" / paint -{depth:g} mm" if depth else ""
    text(side, f'Exposure {i+1} / {len(c.pts)}   |   {w["geometry"]["version_id"]}{trial}', (22, 76), .54)
    text(side, f'Ice  {layer[0]}', (22, 123), .61, COLORS["ice"])
    text(side, f'Boards  {layer[1]}', (197, 123), .61, COLORS["board"])
    text(side, f'Print  {layer[2]}', (400, 123), .61, COLORS["advertisement"])
    text(side, f'Direct readings  {len(direct)}', (22, 163), .58, (90, 115, 255))
    text(side, f'Crossings  {layer[3]}', (345, 163), .58, (230, 112, 240))
    p95, ratio = review["p95"][i], review["ratio"][i]
    quality = f'P95  {p95:.2f} px' if np.isfinite(p95) else 'No new readings'
    text(side, f'{quality}      Focal length  {review["fx"][i]:.1f} px', (22, 214), .62)
    text(side, f'Spatial support  {ratio:.3f}', (22, 259), .59)
    if ratio < .03:
        text(side, "WEAK SUPPORT", (316, 259), .66, (64, 162, 255))
    elif "x_weak" in review and review["x_weak"][i]:
        text(side, "WEAK HORIZONTAL", (316, 259), .60, (64, 162, 255))
    if not layer[0]:
        text(side, "No ice readings", (22, 301), .54, (55, 198, 251))
    if motif.any():
        text(side, f'Cyan diamonds  /  {motif.sum()} motifs', (300, 301), .51, (255, 255, 0))
    if disputed.any():
        text(side, f'Grey x   /   {disputed.sum()} uncertain ice readings', (22, 338), .51)
    if "origin" in a:
        kind = a["origin"][ix]
        text(side, f'Lip  {(kind==0).sum()}      Goal  {(kind==1).sum()}      Logo  {(kind==2).sum()}',
             (22, 377), .56)
        if i+1 < len(c.pts) and review["gaps"][i]:
            text(side, f'Inferred sensor interval  x{1+review["gaps"][i]}', (22, 782), .57, (64, 162, 255))
    side[797:] = 22
    if "print_hits" in review and review["print_hits"][i]:
        dx = review["print_peak_x"][i]
        text(side, f'Local print check   max |dx|  {dx:.2f} px', (22, 783), .56,
             (64, 162, 255) if dx > w["print_groups"]["alarm_px"] else (210, 230, 220))
    if "registered_count" in review:
        n = review["registered_count"][i]
        r = review["registered_p95"][i]
        extra = f'   P95  {r:.2f} px' if n else ''
        text(side, f'Archive  {n}{extra}   Reversed  {review["registered_reversed"][i]}', (22, 817), .53)
    text(side, 'To next native exposure', (22, 852), .60)
    if i+1 == len(c.pts):
        text(side, 'End of shot', (22, 889), .65)
    else:
        flow = review["flow_median"][i]
        flow_text = (f'Background flow error  {flow:.2f} px  /  {review["flow_n"][i]} pairs'
                     if np.isfinite(flow) else 'No measured background pairs')
        text(side, flow_text, (22, 889),
             .59, (64, 162, 255) if flow > 2 else (221, 220, 220))
        text(side, f'Midpoint curvature  {review["mid"][i]:.2f} px  (model)', (22, 928), .57)
    if trim.any():
        text(side, f'Orange triangles  /  {trim.sum()} inferred trim positions', (22, 967), .53, (0, 170, 255))
    note = (f'Grey X  /  {disputed.sum()} ambiguous line or ring readings' if disputed.any()
            else 'Source pixels  /  continuous PTZ projection')
    text(side, note, (22, 1004), .57)
    text(side, 'Red dots = direct     Purple crosses = intersections', (22, 1042), .54)
    return result


def encode_shot(w, k, *, verified_packet=None):
    import av
    from .ptz_replay import arrays, packet
    from .ptz_inputs import digest
    cv2.setNumThreads(1)
    dest = w.get("review_dir", w["out"]/"review")
    f = field(w)
    a, _, c = packet(w, k) if verified_packet is None else verified_packet
    r = arrays(dest/(k+".npz"))
    require(str(r["camera_sha256"]) == digest(w["out"]/w["solution"]/(k+".npz"))
            and np.array_equal(c.pts, r["pts"]), "replay changed before rendering")
    clock = Fraction(*w["tb"])
    runs = np.split(np.argsort(a["frame"], kind="stable"), np.cumsum(r["count"])[:-1])
    file = w.get("video_chunks", dest)/(k+"_overlay.mp4")
    chosen = {0, len(c.pts)//2, len(c.pts)-1, np.nanargmax(r["p95"]), np.argmin(r["ratio"])}
    with av.open(str(file), mode="w", options={"video_track_timescale":str(clock.denominator)}) as stream:
        video = stream.add_stream("h264_nvenc", rate=1/(clock*w["step"]))
        video.width, video.height = 2560, 1080
        video.pix_fmt = "yuv420p"
        video.time_base = video.codec_context.time_base = clock
        video.codec_context.max_b_frames = 0
        cq = str(w.get("review_cq", os.environ.get("RINKSPACE_REVIEW_CQ", "24")))
        video.options = {"preset":"p4", "rc":"vbr", "cq":cq, "b":"0"}
        for i, im in pictures(w, c.pts, np.ones(len(c.pts), bool)):
            canvas = annotate(w, f, c, i, im, k, a, r, runs[i])
            if i in chosen:
                require(cv2.imwrite(str(dest/f"{k}_{c.pts[i]}.jpg"), canvas,
                                    [cv2.IMWRITE_JPEG_QUALITY, 96]), "image write")
            frame = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            frame.pts, frame.time_base = int(c.pts[i]), clock
            for chunk in video.encode(frame):
                stream.mux(chunk)
        for chunk in video.encode():
            stream.mux(chunk)
    print("rendered", k, len(c.pts), flush=True)
    return file


def join_video(w, files):
    import av
    from .ptz_inputs import digest
    from .ptz_audit import save_json
    dest = w.get("review_dir", w["out"]/"review")
    clock = Fraction(*w["tb"])
    pts = np.concatenate([s["pts"][s["live"]] for s in w["shots"].values()])
    tmp = dest/"projection.pending.mp4"
    video = None
    n = 0
    with av.open(str(tmp), mode="w", options={"video_track_timescale":str(clock.denominator)}) as out:
        for file in files:
            with av.open(str(file)) as stream:
                src = stream.streams.video[0]
                if video is None:
                    video = out.add_stream_from_template(src)
                    video.time_base = clock
                require(src.time_base == clock and video.codec_context.extradata == src.codec_context.extradata,
                        "incompatible video chunk")
                for chunk in stream.demux(src):
                    if chunk.dts is None:
                        continue
                    require(chunk.pts == pts[n] and chunk.dts == chunk.pts, "video packet PTS")
                    chunk.stream = video
                    out.mux(chunk)
                    n += 1
    require(n == len(pts), "missing video packets")
    with av.open(str(tmp)) as stream:
        src = stream.streams.video[0]
        src.thread_type = "AUTO"
        src.thread_count = 4
        require(src.time_base == clock and np.array_equal([frame.pts for frame in stream.decode(src)], pts),
                "decoded clock mismatch")
    path = tmp.replace(dest/"projection.mp4")
    save_json(dest/"projection.json", dict(time_base=w["tb"], first=int(pts[0]), last=int(pts[-1]),
              marking_depth_mm=w.get("marking_depth_mm", 0.),
              frames=len(pts), sha256=digest(path), source_sha256=w["source_sha256"], field=w["field"],
              cameras={k:digest(w["out"]/w["solution"]/(k+".npz")) for k in w["shots"]}))
    print("verified video", n, path, flush=True)


def video(w, args):
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    from tempfile import TemporaryDirectory
    keys = [args.shot] if args.shot else w["shots"]
    with TemporaryDirectory(dir=w.get("review_dir", w["out"]/"review"), prefix="encoding_") as temp:
        job = w if args.shot else dict(w, video_chunks=Path(temp))
        with ProcessPoolExecutor(min(3, args.workers)) as pool:
            runs = {k:pool.submit(encode_shot, job, k) for k in
                    sorted(keys, key=lambda key:-len(w["shots"][key]["pts"]))}
            files = [runs[k].result() for k in keys]
        if not args.shot:
            join_video(w, files)


def gallery(w, info):
    """Pair unmarked crops with projected geometry on the very same native frame."""
    import csv
    from html import escape
    from .ptz_replay import arrays, packet
    dest = w["out"]/"review"
    f = field(w)
    with (dest/"windows.csv").open(encoding="utf-8-sig") as stream:
        windows = list(csv.DictReader(stream))
    crossings = []
    if "inferred_ice_cm" in info:
        with (dest/"crossings.csv").open(encoding="utf-8-sig") as stream:
            crossings = list(csv.DictReader(stream))
    signals = [("persistent", "持续偏差"), ("regression", "局部退化"), ("recovery", "局部改善")]
    labels = [("peak","单点峰值"), ("weak","弱约束"), ("motion","帧间偏差"), ("cross","交点偏差")]+signals
    ice_cases, ice_links = {}, []
    for flag, title, filename, metric in (
            ("overlap", "线环冲突", "line_ring_overlap.csv", "error_px"),
            ("grazing", "低角度横线", "grazing.csv", "error_px"),
            ("flank", "圆环弧尖", "flanks.csv", "dx_px"),
            ("historical", "原有冰面交点", "fixed_ice.csv", "distance_cm")):
        if filename not in info.get("evidence", {}):
            continue
        labels.append((flag, title))
        ice_links.append(f'<a href="{filename}">{title}</a>')
        with (dest/filename).open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row.get("used") == "0" or row.get("ambiguous_after") == "0":
                    continue
                value = float(row[metric])
                if not np.isfinite(value):
                    continue
                # Show each ring separately. Among line conflicts, prioritize
                # ones that became ambiguous only after the new joint fit.
                key = row["shot"], flag, row.get("label", "")
                rank = row.get("reduced_in_fit") == "0", abs(value)
                if key not in ice_cases or rank > ice_cases[key][0]:
                    ice_cases[key] = rank, row, value
    if "flank_pairs.csv" in info.get("evidence", {}):
        ice_links.append('<a href="flank_pairs.csv">同帧左右弧尖与邻圈对照</a>')
    side_alerts = {}
    print_alerts = {}
    if "print_groups" in info:
        labels.extend([("word", "字组偏差"), ("jump", "短时变化"), ("patch", "局部笔画")])
        with (dest/"print_alerts.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                flag = ("patch" if row["kind"] == "strokes" else
                        "jump" if row["signal"].startswith("change_") else "word")
                key = row["shot"], flag, row["label"] if flag != "patch" else "", row["word"]
                print_alerts.setdefault(key, row)
    if "short_side" in info:
        labels.extend([("short", "远端短边"), ("near", "近处对照"), ("missing", "远端缺证")])
        with (dest/"short_side_alerts.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                key = row["shot"], row["signal"]
                if key not in side_alerts or int(row["count"]) > int(side_alerts[key]["count"]):
                    side_alerts[key] = row
    metrics = info["metrics"]["direct"]
    motion = info.get("slow_motion")
    local = ""
    if motion:
        local = (f'<p><a href="intervals.csv">低速背景分区复核</a>　'
                 f'约 0.1 秒的连续窗口共 {motion["peak"]["n"]:,} 个，'
                 f'左右或中部累积位移差超过 1 像素的有 {motion["above_one_px"]:,} 个。'
                 '相邻窗口可重叠，缺测中断累计。')
        if motion["above_one_px"]:
            local += '　<a href="motion_alerts.csv">超限窗口</a>'
        if motion["rechecked"]:
            local += (f'　<a href="ink_rechecks.csv">笔画重读</a>　'
                      f'{motion["rechecked"]} 组待查，采用 {motion["replaced"]} 组备选峰。')
        local += '</p>'
    parts = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>相机重建 · 原片局部复核</title><style>
body{margin:3% auto;max-width:1300px;padding:0 20px;background:#111a23;color:#e2eaf2;
font:16px/1.65 system-ui,sans-serif}a{color:#81dae0}b{color:#fcbd69}nav{display:flex;
flex-wrap:wrap;gap:12px}figure{margin:16px 0 28px}img{width:100%;display:block;margin-top:6px}
section{margin-top:24px;border-top:1px solid #526374}small{color:#b8c9d5}
h1,h2{line-height:1.3}button{font:inherit;padding:5px 12px;background:#243648;color:#e6ecfd;
border:1px solid #557084;border-radius:6px;cursor:pointer}button[aria-pressed=true]{background:#145e65}
</style><h1>相机重建 · 原片局部复核</h1>""",
        f'<p>{escape(w["scope"]["programme_id"])}　{escape(w["geometry"]["version_id"])}　'
        f'{info["exposures"]:,} 帧　{info["intervals"]:,} 个镜内区间　'
        f'直接读数 P95 从 {metrics["start"]["p95"]:.2f} 降至 {metrics["final"]["p95"]:.2f} 像素</p>',
        local,
        ('<p>'+'　'.join(ice_links)+'　圆环弧尖按原画减投影报告横差。线环冲突优先展示拟合后新出现的一处。'
         '低角度横线按法向计，历史交点按冰面距离计。</p>' if ice_links else ''),
        ('<p><a href="print_groups.csv">字组原片复读</a>　<a href="print_support.csv">字组接续与缺测</a>　'
         '<a href="print_regions.csv">分区笔画</a>　'
         '<a href="print_alerts.csv">局部偏差与短时变化</a>　字组横差为原画减投影。'
         '分区笔画来自原有读点。缺测会中断连续段。'
         f'横向支撑弱 {info["print_groups"]["x_weak"]:,} 帧，详见逐帧表。</p>'
         if "print_groups" in info else ''),
        ('<p><a href="short_side.csv">远端短边逐帧复读</a>　'
         '<a href="short_side_alerts.csv">持续偏差及缺证区段</a>　'
         '竖差为正表示投影偏高，左右差按画面右端减左端计算。远端宽图上方为原画，下方为投影。'
         '分区复核每镜每个信号显示最长一段。缺证表示上沿或两组广告无法同时复读。</p>'
         if "short_side" in info else ''),
        '<p>左图为原片局部，右图叠加相机投影。黄线表示冰面，蓝线表示围挡，绿线表示广告。'
        '白圈标出读点，红线连到预计位置。帧间偏差一项并列显示前后两张原画。</p>',
        '<p>每镜每类选一处。区段按持续长度选取，画面定位到该段峰值。'
        '局部改善和退化均以同一批读数的自动初值为参照。'
        '时间均从原片开头计算，误差单位为原片像素。</p>',
        (f'<p><a href="crossings.csv">推断交点</a>　冰面反投差的中位数为 '
         f'{info["inferred_ice_cm"]["median"]:.2f} 厘米，P95 为 {info["inferred_ice_cm"]["p95"]:.2f} 厘米。'
         '交点由两条实测线段推断。远端的数个像素可能对应很大的冰面距离。</p>' if crossings else ''),
        '<p><a href="exposures.csv">逐帧</a>　<a href="intervals.csv">帧间</a>　'
        '<a href="windows.csv">全部区段</a>　<a href="summary.json">原始统计</a></p>',
        '<nav>'+''.join(f'<a href="#{k}">{k.upper()}</a>' for k in w["shots"])+'</nav>',
        '<p id="controls"><button data-mode="all" aria-pressed="true">全部</button> '+
        ' '.join(f'<button data-mode="{key}">{name}</button>' for key, name in labels)+'</p>']
    names = dict(labels)
    ratio = float(Fraction(*w["tb"]))
    for k, stats in info["shots"].items():
        a, _, c = packet(w, k)
        q = arrays(dest/(k+".npz"))
        peak = stats["peak"]
        parts.append(f'<section id="{k}"><h2>{k.upper()}　{escape(stats["mount"])}</h2>'
                     f'{len(c.pts)} 帧　P95 {stats["final"]["p95"]:.2f}　'
                     f'弱约束 {stats["weak"]} 帧　无冰面读数 {stats["no_ice"]} 帧')
        cases = [("peak", int(a["frame"][peak["row"]]), peak["row"],
                  f'{peak["material"]}　{stats["final"]["maximum"]:.2f}')]
        for (shot, flag, label), (_, row, value) in ice_cases.items():
            if shot != k:
                continue
            i = int(np.searchsorted(c.pts, int(row["pts"])))
            j = tuple(round(float(row[v])) for v in ("x", "y"))
            if flag == "flank":
                desc = f'{label}　横差 {value:+.2f} px'
            elif flag == "historical":
                desc = (f'反投差 {value:.2f} 厘米，最敏感方向每像素 {float(row["cm_per_px_max"]):.2f} 厘米，'
                        f'同帧横线补读 {row["frame_grazing_count"]} 条')
            else:
                j = int(row["row"])
                desc = f'{row["line"]}　法向偏差 {value:+.2f} px'
                if flag == "overlap":
                    desc += "　已降权" if row["reduced_in_fit"] == "1" else "　重算后新增冲突"
            cases.append((flag, i, j, desc))
        for (shot, flag, _, _), alarm in print_alerts.items():
            if shot == k:
                i = int(np.searchsorted(c.pts, int(alarm["peak_pts"])))
                point = tuple(round(float(alarm[v])) for v in ("x", "y"))
                desc = (f'{alarm["label"]}　{alarm["part"]}　{alarm["signal"]}　'
                        f'{alarm["count"]} 帧，峰值 {float(alarm["peak"]):+.2f} px')
                cases.append((flag, i, point, desc))
        candidates = [v for v in crossings if v["shot"] == k and np.isfinite(float(v["distance_cm"]))]
        if candidates:
            worst = max(candidates, key=lambda v:float(v["distance_cm"]))
            j = int(worst["row"])
            cases.append(("cross", int(a["frame"][j]), j, f'{worst["first"]} × {worst["second"]}　'
                          f'{float(worst["distance_px"]):.2f} px，反投差 {float(worst["distance_cm"]):.2f} 厘米'))
        if stats["weak"]:
            i = int(np.argmin(q["ratio"]))
            cases.append(("weak", i, -1, f'方向比 {q["ratio"][i]:.4f}，材料约束 {q["layers"][i,:3].sum()}'))
        if (q["flow_median"] > 2.).any():
            i = int(np.nanargmax(q["flow_median"]))
            cases.append(("motion", i, -1, f'至下一帧　{q["flow_median"][i]:.2f}，配对 {q["flow_n"][i]}'))
        for flag, _ in signals:
            u = next((row for row in windows if row["shot"] == k and row["flag"] == flag), None)
            if u is None:
                continue
            i = int(np.searchsorted(c.pts, int(u["peak_pts"])))
            ids = np.flatnonzero((a["frame"] == i) & (a["path"] == int(u["pid"])))
            err = abs(q["start" if flag == "recovery" else "final"][ids])
            j = ids[np.argmin(abs(err-np.median(err)))]
            cases.append((flag, i, j, f'{u["name"]}　{u["exposures"]} 帧，段中位 '
                          f'{float(u["before"]):.2f} → {float(u["after"]):.2f}'))
        for (shot, key), alarm in side_alerts.items():
            if shot != k or key == "motion_px":
                continue
            i = int(np.searchsorted(c.pts, int(alarm["peak_pts"])))
            desc = f'{key}　持续 {alarm["count"]} 帧'
            flag, j = "short", -1
            if key == "insufficient":
                flag = "missing"
            else:
                desc += f'，段中位 {float(alarm["median"]):+.2f} px，峰值 {float(alarm["worst"]):+.2f} px'
            if key in ("near_ice_dy", "side_dy"):
                flag = "near"
                layer = [4] if key == "side_dy" else [0, 1, 2, 6]
                ix = np.flatnonzero((a["frame"] == i) & (a["depth_bin"] == 0) & np.isin(a["family"], layer)
                                    & (abs(a["normal"][:, 1]) > .7))
                j = ix[np.argmin(abs(q["duv"][ix, 1]-float(alarm["worst"])))]
            cases.append((flag, i, j, desc))
        wanted = [i for flag, i, j, desc in cases]+[i+1 for flag, i, j, desc in cases if flag == "motion"]
        images = dict(pictures(w, c.pts, np.isin(np.arange(len(c.pts)), wanted)))
        for flag, i, j, desc in cases:
            im = images[i]
            if flag == "motion":
                pair = np.hstack([im, images[i+1]])
            else:
                overlay_im = render(w, f, c, i, im, k)[:, :1920].copy()
                overlay_im[:65] = im[:65]
                if flag in ("short", "missing"):
                    y = a["uv"][(a["frame"] == i) & (a["depth_bin"] == 2) &
                                np.isin(a["family"], [3, 5]), 1]
                    if len(y):
                        lo = int(np.clip(np.median(y)-155, 0, 740))
                        pair = np.vstack([im[lo:lo+340], overlay_im[lo:lo+340]])
                    else:
                        pair = np.vstack([im, overlay_im])
                elif isinstance(j, tuple):
                    if flag in ("flank", "historical"):
                        cv2.circle(overlay_im, j, 8, (255,255,255), 1, cv2.LINE_AA)
                    x, y = np.clip(np.array(j)-[320, 145], [0, 0], [1280, 790])
                    pair = np.hstack([im[y:y+290, x:x+640], overlay_im[y:y+290, x:x+640]])
                elif j >= 0:
                    x, y = np.rint(a["uv"][j]).astype(int)
                    pt = tuple(np.rint(a["uv"][j]-q["duv"][j]).astype(int))
                    cv2.circle(overlay_im, (x,y), 9, (255,255,255), 1, cv2.LINE_AA)
                    cv2.line(overlay_im, (x,y), pt, (30,30,255), 2, cv2.LINE_AA)
                    x, y = np.clip([x-320,y-145], [0,0], [1280,790])
                    pair = np.hstack([im[y:y+290,x:x+640], overlay_im[y:y+290,x:x+640]])
                else:
                    pair = np.hstack([im, overlay_im])
            suffix = f"_{j[0]}_{j[1]}" if isinstance(j, tuple) else ""
            name = f"{k}_{flag}_{c.pts[i]}{suffix}.jpg"
            require(cv2.imwrite(str(dest/name), pair, [cv2.IMWRITE_JPEG_QUALITY, 96]), "review picture")
            t = int(c.pts[i])*ratio
            parts.append(f'<figure data-kind="{flag}"><b>{names[flag]}</b>　'
                         f'{int(t//60):02d}:{t%60:06.3f}　<small>PTS {c.pts[i]}</small>　{escape(desc)}'
                         f'<a href="{name}"><img loading="lazy" src="{name}" alt="{k} {names[flag]}"></a></figure>')
        parts.append('</section>')
    parts.append("""<script>
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));
  document.querySelectorAll('figure').forEach(x=>x.hidden=b.dataset.mode!=='all'&&x.dataset.kind!==b.dataset.mode);
  document.querySelectorAll('section').forEach(s=>s.hidden=!s.querySelector('figure:not([hidden])'));
});
</script></html>""")
    (dest/"index.html").write_text("\n".join(parts), encoding="utf-8")
