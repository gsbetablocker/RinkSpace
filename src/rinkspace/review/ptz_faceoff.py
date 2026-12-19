"""Identical source addresses for the parent, field-only and joint faceoff projections."""

from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

from . import ptz_depth_fit as dr, ptz_shift as sr, ptz_parallax as pp
from .ptz_audit import save_json
from .ptz_geometry import residuals
from .ptz_ice_marks import camera
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file, summary
from ..session.ptz_joint import MATERIAL


def score(ctx):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = next(iter(tasks.values()))
    labels = w.get("circle_labels", ())[:3] or (w["faceoff"],)
    frames = []
    data = defaultdict(list)
    for pg, k in groups:
        mount = tasks[pg]["shots"][k]["mount"]
        with np.load(out / pg / (k + "_normal.npz")) as q:
            ix = q["index"]
            if not len(ix):
                continue
            used = q["used"]
            pts = q["pts"]
            m = q["measurements"]
            original = q["original"]
            n = q["normal"]
            predicted = q["before"]
            reread = q["e"]
            part = q["part"] if "part" in q else np.zeros(len(ix), int)
        with np.load(src / pg / (k + "_packet.npz")) as pack:
            a = {h: pack[h][ix] for h in MATERIAL}
        f0, c0 = camera(tasks[pg], k, parent, spec)
        f, c = camera(tasks[pg], k, out, spec)
        with np.load(parent / "fit" / pg / (k + ".npz")) as z:
            station = z["station"][ix]
        with np.load(out / "fit" / pg / (k + ".npz")) as z:
            measured = z["err"][ix]
        require(
            np.array_equal(pts, c.pts[a["frame"]])
            and np.array_equal(a["uv"], original)
            and np.array_equal(n, a["normal"]),
            "stripe source changed",
        )
        for source, mask in (("original", np.ones(len(ix), bool)), ("repeat", used)):
            if not mask.any():
                continue
            sub = {h: v[mask] for h, v in a.items()}
            if source == "repeat":
                sub["uv"] = sub["uv"] + m[:, mask, 0].mean(0)[:, None] * n[mask]
            errors = []
            for field, cam in ((f0, c0), (f, c0), (f, c)):
                r = residuals(field, sub, cam, init=station[mask])["err"]
                require(np.isfinite(r).all(), "stripe replay failed")
                errors.append(r)
            if source == "original":
                # Use the all-row closest-point solve for the official score.
                errors[0], errors[2] = predicted, measured
            else:
                require(np.allclose(errors[0], reread, atol=1.0e-5), "inconsistent repeat")
            e = np.column_stack(errors)
            for j in np.unique(part[mask]):
                data[pg, mount, source, labels[j]].append(e[part[mask] == j])
            for t, j in np.unique(np.c_[pts[mask], part[mask]], axis=0):
                select = (pts[mask] == t) & (part[mask] == j)
                mid = np.median(abs(e[select]), axis=0)
                x, y = np.median(sub["uv"][select], axis=0)
                frames.append(
                    dict(
                        programme=pg,
                        shot=k,
                        mount=mount,
                        pts=int(t),
                        source=source,
                        label=labels[j],
                        n=int(select.sum()),
                        x=x,
                        y=y,
                        prior=mid[0],
                        field=mid[1],
                        joint=mid[2],
                        change=mid[2] - mid[0],
                    )
                )
    scores = []
    focus = []
    for (pg, mount, source, label), values in sorted(data.items()):
        v = np.vstack(values)
        rows = [
            r
            for r in frames
            if (r["programme"], r["mount"], r["source"], r["label"]) == (pg, mount, source, label)
        ]
        for i, variant in enumerate(("prior", "field", "joint")):
            scores.append(
                dict(
                    programme=pg,
                    mount=mount,
                    source=source,
                    label=label,
                    variant=variant,
                    frames=len(rows),
                    **summary(abs(v[:, i])),
                    mean=float(abs(v[:, i]).mean()),
                    camera_p95=float(np.percentile(abs(v[:, i] - v[:, 1]), 95)) if i == 2 else None,
                )
            )
        if source == "repeat":
            pool = [r for r in rows if r["n"] >= 6]
            if pool:
                for compare, reason in (
                    (lambda r: -r["change"], "改善最大"),
                    (lambda r: r["change"], "退步最大"),
                    (lambda r: r["joint"], "剩余偏差最大"),
                ):
                    focus.append(dict(max(pool, key=compare), label=label, reason=reason))
    csv_file(out / "faceoff.csv", scores)
    csv_file(out / "faceoff_frames.csv", frames)
    return scores, focus


def panel(stats, delta):
    text = "<h2>共同场地的变化量</h2>"
    text += f"<p>争球圈 X {delta[0]:+.3f} cm　Y {delta[1]:+.3f} cm　半径 {delta[2]:+.3f} cm。"
    if len(delta) > 3:
        text += f"靶心 X {delta[3]:+.3f} cm　Y {delta[4]:+.3f} cm　外圈半径 {delta[5]:+.3f} cm　中圈半径 {delta[6]:+.3f} cm。"
    text += "各单元格显示法向绝对误差中位数和 P95，单位为原片像素。中间列固定上轮相机，仅换用联合解的场地。</p>"
    text += '<div class="scroll"><table><tr><th>节目</th><th>机位</th><th>轮廓</th><th>观测</th><th>曝光</th><th>点数</th><th>上轮</th><th>只换场地</th><th>联合解</th></tr>'
    for r in stats:
        if r["variant"] != "joint":
            continue
        pair = [s for s in stats if all(s[h] == r[h] for h in ("programme", "mount", "source", "label"))]
        source = "原始" if r["source"] == "original" else "双窗复读"
        fields = [r["programme"], r["mount"], r["label"], source, r["frames"], r["n"]] + [
            f'{s["p50"]:.2f} / {s["p95"]:.2f}' for s in pair
        ]
        text += "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in fields) + "</tr>"
    return text + "</table></div>"


def circle_panel(result, transfer):
    def table(headers, data):
        def row(tag, cells):
            return "<tr>" + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in cells) + "</tr>"

        return (
            '<div class="scroll"><table>'
            + row("th", headers)
            + "".join(row("td", r) for r in data)
            + "</table></div>"
        )

    text = "<h2>同一组角度上的主机与端机差异</h2>"
    text += "<p>单位为厘米。按节目和场地方向配对，各机位至少两个曝光。争球线比较单侧径向偏差，靶圈比较同帧两端直径。表中为跨机位差的绝对值中位数。</p>"
    text += table(
        ["轮廓", "配对组", "上轮", "联合解"],
        [
            [r["label"], r["n"], f'{r["prior"]:.2f}', f'{r["joint"]:.2f}']
            for r in result["scale"]
            if r["programme"] == "all"
        ],
    )
    if transfer:
        text += "<h2>其他节目固定相机复投</h2><p>只替换圆弧几何，按原来角度与法线计算同一批原画读点的绝对偏差，单位为像素。"
        text += (
            '<a href="transfer/fixed_camera.csv">分节目明细</a>　<a href="paired_summary.csv">分节目配对</a></p>'
        )
        pairs = defaultdict(dict)
        for r in transfer:
            if r["programme"] == "all":
                pairs[r["mount"], r["label"]][r["variant"]] = r
        text += table(
            ["机位", "轮廓", "读点", "原中位数", "本轮中位数", "原 P95", "本轮 P95"],
            [
                [m, h, t["prior"]["n"], *[f'{t[j][v]:.2f}' for v in ("p50", "p95") for j in ("prior", "field")]]
                for (m, h), t in pairs.items()
            ],
        )
    return text


def report(ctx, args):
    tasks, groups, side, spec, ref, src, borders, parent, out = ctx
    w = next(iter(tasks.values()))
    circles = w.get("circle_labels")
    label = " / ".join(circles[:3]) if circles else w["faceoff"]
    stats, focus = score(ctx)
    parts = dr.gather(ctx, args.workers)
    qs, proposals, cameras, other, result, scores, replay, metrics, side, alerts, motion = parts
    focus.extend(other)
    result["faceoff"] = stats
    result["contrast"] = dr.compare_depth(tasks, parent, out)
    column = "circle_cm" if circles else "faceoff_cm"
    delta = read(out / "candidate.json")[column]
    result[column] = delta
    comparison = ""
    if circles:
        from .ptz_circle_scale import compare_candidate, transfer

        result["scale"] = compare_candidate(ctx)
        comparison = circle_panel(result, transfer(parent, out, Path(args.spec).parent / spec["job"]))
    photos = pp.gallery(tasks, spec["targets"], qs, proposals, out, args.view or [], cameras=cameras, focus=focus)
    section = (
        comparison + panel(stats, delta) + sr.panel(tasks, photos, focus, result, metrics, side, alerts, motion)
    )
    pp.html(
        out,
        spec,
        tasks,
        result["counts"],
        scores,
        replay,
        photos,
        multi=section,
        balance=True,
        shift=True,
        faceoff=label,
    )
    result["views"] = len(photos)
    files = [
        p
        for p in out.iterdir()
        if p.is_file()
        and p.name != "result.json"
        and p.suffix in (".csv", ".html", ".js", ".json", ".npz", ".png")
    ]
    if circles:
        files.extend(out / "transfer" / p for p in ("result.json", "scores.npz", "fixed_camera.csv"))
    for pg in tasks:
        files.extend(
            p for p in (out / pg).glob("*.npz") if not p.name.endswith(("_normal.npz", "_replay_joint.npz"))
        )
    result["hashes"] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(files)}
    save_json(out / "result.json", result)
