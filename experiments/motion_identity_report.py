"""Continuity comparison and source-linked audit of read-only identity alerts."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path
from shutil import copyfile

import numpy as np

from .motion_identity import paths, related, alert_runs, panels, require, sha, read, dump


def continuous_vote(td, z, store):
    from calibration.program_tracking.body_tracking.coupled_bundle_builder import temporal_leg_identity
    from .motion_field import load_obs

    b = load_obs(td, store)
    ix = np.searchsorted(b["pts"], z["pts"])
    require(np.array_equal(b["pts"][ix], z["pts"]), "Observation mismatch")
    rtm = b["rtm"].copy()
    # load_obs already undoes the ankle swap. Restore knees and heel sides too.
    for sid in np.unique(b["shot_ids"]):
        with np.load(store.event / td["rtmw"] / sid / "rtmw133_associated.npz") as raw:
            f = np.flatnonzero(b["shot_ids"] == sid)[raw["swapped_frames"].astype(int)]
            for a, c in ((13, 14), (19, 22)):
                rtm[f, a : c + 1 : c - a] = rtm[f, a : c + 1 : c - a][:, ::-1]
    rtm = rtm[ix]
    require(np.array_equal(rtm[:, 15:17, :2], z["rtmw_uv"]), "Pose alignment changed")
    # Leave out all programme-specific spin holds here.
    split = np.cumsum(
        z["blocked"] | np.r_[True, z["shot"][1:] != z["shot"][:-1]] | np.r_[False, z["blocked"][:-1]]
    )
    state = temporal_leg_identity(rtm, split, z["pts"], z["scale"], np.full(len(ix), -1))
    adjusted = np.where(state, -z["rtmw"], z["rtmw"])
    core = (adjusted > 0) & z["touch"] & ~z["blocked"]
    flagged = np.zeros(len(ix), bool)
    for grp in related(core, z["blocked"] | (adjusted < 0), z["shot"], 2):
        if len(grp) >= 5:
            flagged[grp[0] : grp[-1] + 1] = True
    return adjusted, flagged


def continuity_control(args, store, folder):
    """Second, exploratory detector. Reuse the same source frames and support tests."""
    dst = folder / "continuity"
    dst.mkdir(exist_ok=True)
    trials = {t["programme"]: t for t in read(args.trials)["trials"]}
    specs = read(folder / "scans.json")
    plan = read(folder / "plan.json")
    require(
        sha(args.trials) == plan["trials"] and sha(folder / "plan.json") == specs["plan_sha256"],
        "Scan inputs changed",
    )
    for item in specs["runs"]:
        name, v = item["programme"], item["version"]
        td = trials[name]
        base = folder / name
        sub = dst / name
        sub.mkdir(exist_ok=True)
        if not (sub / "source_pose.npz").exists():
            copyfile(base / "source_pose.npz", sub / "source_pose.npz")
        require(sha(sub / "source_pose.npz") == item["pose"], "Pose changed")
        path = base / (v + "_scan.npz")
        require(sha(path) == item["output"], "Scan changed")
        with np.load(path) as source:
            z = {k: source[k] for k in source.files}
        adj, flag = continuous_vote(td, z, store)
        z.update(track_vote=adj, alert=flag, direct=flag & (adj > 0) & z["touch"])
        item["alerts"] = alert_runs(z)
        np.savez_compressed(sub / path.name, **z)
        item["output"] = sha(sub / path.name)
        print(name, v, len(item["alerts"]), "alerts", flag.sum(), "frames", flush=True)
    specs["control_sha256"] = sha(Path(__file__))
    specs["association_sha256"] = sha(association_code())
    dump(dst / "scans.json", specs)
    panels(args, store, dst)


LABELS = {"known": "已知错跟", "likely_fp": "倾向误报", "suspect": "疑似新错跟", "unclear": "待辨认"}
DIRECTIONS = {"?": [0, 0], "L": [-1, 0], "R": [1, 0], "D": [0, 1], "U": [0, -1]}


def association_code():
    from calibration.program_tracking.body_tracking import coupled_bundle_builder

    return Path(coupled_bundle_builder.__file__)


def classify(order, delta, known):
    margin = float(delta @ DIRECTIONS[order])
    if known:
        return "known", margin
    if abs(margin) < 15:
        return "unclear", margin
    return ("likely_fp" if margin > 0 else "suspect"), margin


def stable_hold(spin, height, support):
    """Downrank only if every exposure has the same recorded and physical support."""
    side = int(spin[0])
    if side not in (0, 1) or not np.all(spin == side):
        return False
    return bool(((height[:, side] < 0.05) & (height[:, 1 - side] > 0.05) & (support[:, side] > 0.40)).all())


def review_runs(base, store, trials, notes, method):
    folder = base if method == "fusion" else base / "continuity"
    specs = read(folder / "scans.json")
    if method == "continuity":
        require(
            specs["control_sha256"] == sha(Path(__file__))
            and specs["association_sha256"] == sha(association_code()),
            "Continuity code changed",
        )
    require(specs["plan_sha256"] == sha(base / "plan.json"), "Invalid plan")
    events = []
    known = []
    coverage = []
    for run in specs["runs"]:
        name, v = run["programme"], run["version"]
        td = trials[name]
        prefix = folder / name
        path = prefix / (v + "_scan.npz")
        require(
            sha(path) == run["output"]
            and sha(store.event / td[v]) == td[v + "_sha256"] == run["trajectory"],
            "Motion or scores changed",
        )
        require(sha(store.event / td["observations"]) == td["observations_sha256"], "Observations changed")
        require(sha(prefix / "source_pose.npz") == run["pose"], "Original detections changed")
        with np.load(path) as data:
            z = {k: data[k] for k in data.files}
        require(alert_runs(z) == run["alerts"], "Incorrect alert boundaries")
        p = z["pts"]
        require(
            (np.diff(p) == 256).all()
            and not np.any(z["alert"] & z["blocked"])
            and not np.any(z["direct"] & ~z["alert"]),
            "Bad clock or alert flags",
        )
        with np.load(store.event / td["observations"]) as b:
            ix = np.searchsorted(b["pts"], p)
            require(np.array_equal(b["pts"][ix], p), "Support clock changed")
            spin = b["spin_support_foot"][ix]
        covered = np.zeros(len(p), bool)
        for lo, hi in td.get("reviewed_left_ankle_right_of_right", []):
            f = (p >= lo) & (p <= hi)
            require(p[f][0] == lo and p[f][-1] == hi and not np.any(covered & f), "Bad reference range")
            correct = z["uv"][f, 0, 0] > z["uv"][f, 1, 0]
            require(np.all(correct == run["control"]), "Reference direction changed")
            covered |= f
            known.append(
                dict(
                    programme=name,
                    method=method,
                    control=run["control"],
                    version=v,
                    first_pts=lo,
                    last_pts=hi,
                    n=int(f.sum()),
                    direct=int(z["direct"][f].sum()),
                    alerted=int(z["alert"][f].sum()),
                    missed=int((~z["alert"][f]).sum()) if not run["control"] else None,
                    false_positive=int(z["alert"][f].sum()) if run["control"] else None,
                    true_negative=int((~z["alert"][f]).sum()) if run["control"] else None,
                )
            )
        coverage.append(
            dict(
                programme=name,
                label=run["label"],
                control=run["control"],
                version=v,
                frames=len(p),
                blocked=run["blocked"],
                support=run["supported"],
                alerts=len(run["alerts"]),
                flagged=int(z["alert"].sum()),
                outside_reference=int((z["alert"] & ~covered).sum()),
            )
        )
        if run["control"]:
            continue
        panels_data = read(prefix / (v + "_panels.json"))
        used = np.zeros(len(p), bool)
        for row, note, panel in zip(run["alerts"], notes[name][method], panels_data, strict=True):
            first, last = row["first_pts"], row["last_pts"]
            frame = row["example_pts"]
            require(
                [first, last] == note["pts"]
                and panel["pts"][3] == frame == note["example_pts"]
                and row["id"] == panel["id"],
                "Readout does not match alert",
            )
            k = np.searchsorted(p, frame)
            j = (p >= first) & (p <= last)
            require(
                p[k] == frame
                and z["direct"][k]
                and not used[j].any()
                and j.sum() == row["frames"]
                and np.all(z["shot"][j] == row["shot"]),
                "Bad alert membership",
            )
            used[j] = True
            status, margin = classify(note["order"], z["uv"][k, 0] - z["uv"][k, 1], covered[j].any())
            stable = stable_hold(spin[j], z["height"][j], z["support"][j])
            photo = prefix / f"{v}_{row['id']:02d}.jpg"
            require(photo.is_file(), "Missing source panel")
            events.append(
                dict(
                    method=method,
                    programme=name,
                    label=run["label"],
                    version=v,
                    priority="low" if stable else "review",
                    status=status,
                    assessment=LABELS[status],
                    **row,
                    first_s=first / 12800,
                    last_s=last / 12800,
                    example_s=frame / 12800,
                    known_frames=int(covered[j].sum()),
                    source_order=note["order"],
                    axis_margin_px=round(margin, 2),
                    spin_frames=int((spin[j] >= 0).sum()),
                    left_min_mm=round(float(z["height"][k, 0] * 1000), 2),
                    right_min_mm=round(float(z["height"][k, 1] * 1000), 2),
                    left_support=round(float(z["support"][k, 0]), 3),
                    right_support=round(float(z["support"][k, 1]), 3),
                    note=note["note"],
                    panel=photo.relative_to(base).as_posix(),
                )
            )
        require(np.array_equal(used, z["alert"]), "Unreported alert")
    return events, dict(coverage=coverage, known=known)


def summary(rows):
    return dict(
        segments=len(rows),
        frames=sum(x["frames"] for x in rows),
        overlap_spin=sum(x["spin_frames"] > 0 for x in rows),
        **{status: sum(r["status"] == status for r in rows) for status in LABELS},
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(args, store, folder):
    from . import motion_identity as detector

    plan = read(folder / "plan.json")
    require(
        sha(args.trials) == plan["trials"]
        and sha(Path(detector.__file__)) == plan["algorithm"]
        and sha(Path(__file__).with_name("motion_field.py")) == plan["field"],
        "Method changed",
    )
    trials = {r["programme"]: r for r in read(args.trials)["trials"]}
    notes = {r["programme"]: r for r in read(args.review)["trials"]}
    require(set(trials) == set(notes), "Different review roster")
    results = {}
    all_rows = []
    for method in ("fusion", "continuity"):
        entries, result = review_runs(folder, store, trials, notes, method)
        all_rows.extend(entries)
        result["all"] = summary(entries)
        result["priority"] = summary([r for r in entries if r["priority"] == "review"])
        result["programmes"] = {
            name: summary([r for r in entries if r["programme"] == name]) for name in trials
        }
        results[method] = result
    first = [row for row in all_rows if row["method"] == "continuity" and row["priority"] == "review"]
    write_csv(folder / "alerts.csv", all_rows)
    write_csv(folder / "review_first.csv", first)
    write_csv(folder / "known.csv", [k for v in results.values() for k in v["known"]])
    dump(
        folder / "metrics.json",
        dict(
            results=results,
            plan=plan,
            review_sha256=sha(args.review),
            report_code_sha256=sha(Path(__file__)),
        ),
    )
    (folder / "report.html").write_text(render(results, all_rows), encoding="utf-8")
    print("Summary", folder / "report.html", results["continuity"]["priority"])


def render(results, rows):
    from .motion_field_report import table

    def known(method, control):
        return [r for r in results[method]["known"] if r["control"] == control]

    def ratio(a, b):
        return f"{a}/{b}　{a/b:.1%}" if b else "—"

    def count(method, control, field):
        return sum(r[field] for r in known(method, control))

    def text_time(r):
        return f'{r["first_pts"]/12800:.2f}–{r["last_pts"]/12800:.2f}'

    cases = []
    for f, c, o, n in zip(
        known("fusion", False),
        known("fusion", True),
        known("continuity", False),
        known("continuity", True),
        strict=True,
    ):
        require(
            len({(r["first_pts"], r["last_pts"]) for r in (f, c, o, n)}) == 1,
            "Different reference exposure",
        )
        cases.append(
            [
                text_time(f),
                f["n"],
                f["direct"],
                f["alerted"],
                c["alerted"],
                o["direct"],
                o["alerted"],
                o["missed"],
                n["alerted"],
            ]
        )
    cases.append(["合计", *(sum(col) for col in list(zip(*cases))[1:])])
    ranges = table(
        [
            "原片秒数",
            "帧",
            "初版直接",
            "初版覆盖",
            "初版误报¹",
            "追踪直接",
            "追踪覆盖",
            "追踪漏报",
            "追踪误报¹",
        ],
        cases,
    )

    def cols(label, s):
        return [label, s["segments"], s["frames"], *[s[k] for k in LABELS]]

    totals = []
    for method, title in (("fusion", "初版"), ("continuity", "连续追踪")):
        totals.append(cols(title + "全部", results[method]["all"]))
        totals.append(cols(title + "优先复查", results[method]["priority"]))
    heads = ["范围", "段", "报警帧", "已知命中段", "倾向误报", "疑似新错跟", "待辨认"]
    counts = table(heads, totals)
    track = results["continuity"]
    main = [r for r in track["coverage"] if not r["control"]]
    people = table(
        heads,
        [
            cols(
                r["label"] + (" · 旧版" if r["version"] == "previous" else ""),
                track["programmes"][r["programme"]],
            )
            for r in main
        ],
    )
    n = count("continuity", False, "n")
    hits = count("continuity", False, "direct")
    false = count("continuity", True, "alerted")
    all_frames = sum(r["frames"] for r in main)
    low = track["all"]["segments"] - track["priority"]["segments"]
    detail = []
    for method, title in (("continuity", "连续追踪"), ("fusion", "初版")):
        pool = [r for r in rows if r["method"] == method]
        detail.append(f"<h3>{title}</h3>")
        for key in ("suspect", "known", "unclear", "likely_fp", "low"):
            label = LABELS.get(key, "低优先级 · 旋转支撑一致")
            items = [
                r
                for r in pool
                if (key == "low" and r["priority"] == "low")
                or (r["priority"] == "review" and r["status"] == key)
            ]
            if not items:
                continue
            expanded = " open" if key == "suspect" and method == "continuity" else ""
            detail.append(f"<details{expanded}><summary>{label}　{len(items)} 段</summary>")
            for r in items:
                link = escape(r["panel"])
                label = escape(r["label"])
                note = escape(r["note"])
                detail.append(
                    f"""<article><strong>{label}　{text_time(r)} 秒</strong>
                    <span>{r["frames"]} 帧　{r["shot"]}　#{r["id"]:02d}</span>
                    <p>{note}。示例 {r["example_s"]:.2f} 秒，PTS {r["example_pts"]}。</p>
                    <a href="{link}"><img alt="{label} 原片连续裁幅" loading="lazy" src="{link}"></a></article>"""
                )
            detail.append("</details>")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>RinkSpace · 左右脚错跟复核</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}body{{background:#f6f7f8;color:#143039;font:16px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}}
main{{max-width:1130px;margin:32px auto;padding:0 18px}}header{{border-top:5px solid #147267;padding-top:14px}}
h1,h2,h3{{line-height:1.35}}h1{{font-size:clamp(24px,3.4vw,34px)}}h2{{font-size:23px;margin-top:36px}}
.flex{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
.flex div{{background:#103c43;color:#ebfcf8;border-radius:10px;padding:18px}}b{{display:block;color:#95edd3;font-size:24px}}
.scroll{{overflow-x:auto}}table{{background:white;width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:9px;text-align:right;border-bottom:1px solid #e0e7ea;font-size:14px}}th{{background:#dceae9}}td:first-child,th:first-child{{text-align:left}}
p{{margin:10px 0 16px}}details{{margin:10px 0;background:white;border:1px solid #dde5e6;border-radius:8px}}
summary{{padding:13px;cursor:pointer;font-weight:bold}}article{{padding:14px;border-top:1px solid #dae2e5}}
article p,span,small{{font-size:14px;color:#47616b}}span{{display:inline-block;margin-left:16px}}img{{width:100%;display:block}}
a{{color:#066957}}.note{{background:#fff0de;border-left:4px solid #ce7328;padding:12px}}
</style><main><header><small>RINKSPACE　/　四套节目 · {all_frames:,} 帧 · 只读检查</small>
<h1>左右脚错跟识别与原片复核</h1>
<div class="flex"><div>连续追踪 · 旧版直接命中<b>{ratio(hits,n)}</b>已知错跟</div>
<div>修订版同区间 · 误报<b>{ratio(false,n)}</b>仅针对已修订的曝光</div>
<div>四套节目 · 优先复查<b>{track["priority"]["segments"]} / {track["all"]["segments"]} 段</b>另有 {low} 段保留在低优先级列表</div></div>
<p>初版结合两套原片姿态检测、刀刃高度、支撑概率和冻结运动网络等信息。看过初版结果后，追加了基于膝、踝和鞋跟连续性的检测。两版共用测试节目，均未自动改动轨迹。追加版的效果仍需用新节目验证。</p></header>
<p><a href="#clips">浏览报警画面</a>　<a href="review_first.csv">优先复核表</a>　<a href="alerts.csv">两版全部报警</a>　<a href="known.csv">已知区间</a>　<a href="metrics.json">统计与摘要</a></p>
<h2>同一段动作，旧版能抓多少，修订后还报多少</h2>
{ranges}
<p>¹ 按原片复核记录，三段交叉步中左踝在画面右侧。旧版的投影顺序全反，修订版全对。检测时不读取答案。直接命中只算有判据的曝光，覆盖还计入报警内部连起的短空隙。两侧供复核的画面不计分。</p>
<p class="note">修订版仅作相同曝光的对照。上方的误报比例只反映这三段难例。四套节目没有完整逐帧左右脚真值，下面按报警段估计复核工作量。</p>
<h2>四套节目的报警去向</h2>{counts}
<p>一段连续报警算一条，同一次交叉或旋转可能触发多条。追踪版有 {track["all"]["overlap_spin"]} 条与旋转支撑记录重叠。追加的优先级规则把每一帧支撑侧都与既有旋转记录一致、同侧刀刃近冰而对侧离冰的 {low} 条放到低优先级。它们仍在全部报警中。</p>
<h3>连续追踪版 · 全部报警</h3>{people}
<p>每段用原片前后画面复核一处代表曝光。AI 估读的踝部方向和现有投影一致归入“倾向误报”，相反归入“疑似新错跟”。看不清或该轴两踝投影相差不足 15 像素归入“待辨认”。有已知区间时以历史原片复核为准。旋转参考已有支撑记录，这些记录也可能参与原拟合，自由滑时段尤其需要复核。没有把代表帧判断外推到整段的每一帧。</p>
<h2 id="clips">原片回查</h2>
<p>每行七幅图，第三、第五列为报警起止，第四列是代表曝光，前后各留两幅上下文。同一曝光可以重复出现。点击画面可查看大图。时间为原片秒数，整数 PTS 时基为 1/12800 秒。</p>
{"".join(detail)}
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compare", "report"])
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    store, folder = paths(args)
    if args.action == "compare":
        continuity_control(args, store, folder)
    else:
        report(args, store, folder)


if __name__ == "__main__":
    main()
