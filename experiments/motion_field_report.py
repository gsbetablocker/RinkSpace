"""Verify a frozen field run and build local review tables without re-training."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
from string import Template

import numpy as np

from rinkspace.storage import AssetStore
from .motion_windows import read, require, sha

METHODS = ("world", "pelvis", "net")
SCORES = ("current", *METHODS, *(key + "_20" for key in METHODS))
DIRECTIONS = {"R": [1, 0], "L": [-1, 0], "U": [0, -1], "D": [0, 1], "?": [0, 0]}


def positions(rows, prefix):
    samples = [row for row in rows if row[prefix + "_current"]]
    if not samples:
        return {"n": 0}
    values = np.array([[float(row[prefix + "_" + m]) for m in SCORES] for row in samples])
    require(np.isfinite(values).all(), "Non-finite error")
    stats = dict(n=len(samples))
    for m, x in zip(SCORES, values.T):
        stats[m] = dict(
            mean=float(x.mean()), p95=float(np.percentile(x, 95)), wins=int((x < values[:, 0]).sum())
        )
    return stats


def combine(items):
    """Each event counts once. Combine frame counts before computing any rates."""
    rows = [r for item in items for r in item["rows"]]
    ids = [item["scores"]["identity"] for item in items]
    identity = {k: sum(rec[k] for rec in ids) for k in ("frames", "eligible", "readable", "before")}
    for m in METHODS:
        identity[m] = {k: sum(rec[m][k] for rec in ids) for k in ids[0][m]}
    return dict(auto=positions(rows, "auto"), read=positions(rows, "read"), identity=identity)


def check_identity(z, scores):
    pts = z["pts"]
    eligible, readable, oppose, agree = (z[key] for key in ("eligible", "readable", "oppose", "agree"))
    require(len(pts) == scores["frames"] and np.all(np.diff(pts) == 256), "Bad PTS")
    require(
        not (readable & ~eligible).any()
        and not (oppose & agree).any()
        and not ((oppose | agree) & ~readable).any(),
        "Inconsistent audit flags",
    )
    require(
        [int(x.sum()) for x in (eligible, readable, oppose)]
        == [scores[k] for k in ("eligible", "readable", "before")],
        "Coverage changed",
    )
    for m in METHODS:
        mask = z[m + "_swap"]
        require(not (mask & ~eligible).any(), "Ineligible change")
        s = scores[m]
        require(
            int(mask.sum()) == s["proposals"]
            and int((mask & oppose).sum()) == s["resolved"]
            and int((mask & agree).sum()) == s["introduced"]
            and int((mask & ~(oppose | agree)).sum()) == s["undecided"]
            and s["after"] == scores["before"] - s["resolved"] + s["introduced"],
            "Wrong assignment counts",
        )


def alert_rows(name, dst, notes, z):
    panels = read(dst / "alert.json")
    require([p["pts"] for p in panels] == [p["pts"] for p in notes], "Stale alert panel")
    lookup = {p["pts"]: (i, p) for i, p in enumerate(notes, 1)}
    ix = np.flatnonzero(z["net_swap"])
    pts, shots, uv = z["pts"], z["shot"], z["current_uv"]
    result = []
    for g in np.split(ix, np.flatnonzero(np.diff(ix) > 1) + 1):
        if not len(g):
            continue
        require(len(g) >= 3 and shots[g[0]] == shots[g[-1]], "Invalid proposal")
        marked = [j for j in g if pts[j] in lookup]
        require(len(marked) <= 1, "Duplicated alert sample")
        panel = sample = direction = margin = note = ""
        if marked:
            j = marked[0]
            sample = int(pts[j])
            panel, item = lookup.pop(sample)
            direction, note = item["order"], item["note"]
            if direction != "?":
                margin = round(float((uv[j, 0] - uv[j, 1]) @ DIRECTIONS[direction]), 2)
        result.append(
            dict(
                programme=name,
                shot=shots[g[0]],
                from_pts=int(pts[g[0]]),
                to_pts=int(pts[g[-1]]),
                from_s=pts[g[0]] / 12800,
                to_s=pts[g[-1]] / 12800,
                frames=len(g),
                resolved=int(z["oppose"][g].sum()),
                introduced=int(z["agree"][g].sum()),
                panel_row=panel,
                sample_pts=sample,
                left_relative_to_right=direction,
                axis_margin_px=margin,
                note=note,
            )
        )
    require(not lookup, "Alert not present in the saved predictions")
    return result


def read_returns(dst, version, anchors, pts):
    with (dst / (version + "_returns.csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        require(
            i == int(row["event"]) and int(row["pts"]) == pts[int(row["return_frame"])],
            "Return frame mismatch",
        )
    panels = read(dst / "cross.json")
    require(len(panels) == len(anchors), "Missing return crops")
    for n, (ref, panel) in enumerate(zip(anchors, panels), 1):
        row = rows[ref["event"]]
        require(
            ref["pts"] == panel["image_pts"][3] == int(row["pts"]) and ref["event"] == panel["event"],
            "Stale return crop",
        )
        row["panel_row"] = n
        if ref["uv"] is None:
            require(row["visual"] == "unresolved" and not row["read_current"], "Ambiguous anchor")
            continue
        x, y, w = panel["crop_xyw"][3]
        crop = np.asarray(ref["raw_crop_200"]).reshape(2, 2)
        estimated = (crop + 0.5) * w / 200 - 0.5 + [x, y]
        points = np.asarray(ref["uv"]).reshape(2, 2)
        require(np.max(abs(estimated - points)) <= 1, "Incorrect source coordinates")
        for m in SCORES:
            pred = np.array([float(row[m + "_" + key]) for key in ("lx", "ly", "rx", "ry")]).reshape(2, 2)
            error = min(np.linalg.norm(pred - order, axis=1).mean() for order in (points, points[::-1]))
            require(abs(error - float(row["read_" + m])) < 1e-6, "Return error changed")
    return rows


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(folder, protocol):
    run, train, frozen = (read(folder / f) for f in ("field.json", "training.json", "frozen.json"))
    spec = read(protocol)
    anchors = protocol.parent / spec["anchors"]
    require(
        sha(protocol) == run["protocol_sha256"]
        and sha(anchors) == run["annotations_sha256"]
        and sha(Path(__file__).with_name("motion_field.py")) == run["evaluator_sha256"],
        "Protocol, reader or evaluator changed",
    )
    require(
        sha(folder / "direct.pt") == run["model"] == frozen["model_sha256"]
        and sha(folder / "training.json") == frozen["training_sha256"],
        "Frozen files changed",
    )
    train_sources = {p["source_sha256"] for p in train["programmes"]}
    test_sources = {p["source_sha256"] for p in spec["trials"]}
    require(
        len(train_sources) == len(train["programmes"])
        and len(test_sources) == len(spec["trials"])
        and train_sources.isdisjoint(test_sources),
        "Training / trial overlap",
    )
    notes = {r["programme"]: r for r in read(anchors)["trials"]}
    names = [td["programme"] for td in spec["trials"]]
    require(set(names) == set(notes) == set(run["trials"]), "Mismatched rosters")
    alerts, detail, versions = [], [], {}
    for version in ("motion", "previous"):
        records = {}
        for td in spec["trials"]:
            name = td["programme"]
            dst, trial = folder / name, run["trials"][name]
            scores = trial[version + "_scores"]
            require(trial[version] == td[version + "_sha256"], "Motion version changed")
            with np.load(dst / (version + "_identity.npz"), allow_pickle=False) as z:
                check_identity(z, scores["identity"])
                rows = read_returns(dst, version, notes[name]["anchors"], z["pts"])
                if version == "motion":
                    runs = alert_rows(name, dst, notes[name]["alerts"], z)
                    require(len(runs) == scores["identity"]["net"]["runs"], "Alert count changed")
                    alerts.extend(runs)
            require(len(rows) == trial["events"], "Missing events")
            records[name] = dict(rows=rows, scores=scores)
            for r in rows:
                detail.append(
                    dict(
                        programme=name,
                        version=version,
                        panel_row=r.get("panel_row", ""),
                        **{k: v for k, v in r.items() if k != "panel_row"},
                    )
                )
        data = list(records.values())
        result = {"total": combine(data)}
        for seen, key in ((False, "unseen"), (True, "seen")):
            subset = [records[n] for n in names if run["trials"][n]["seen_in_training"] == seen]
            if subset:
                result[key] = combine(subset)
        for n in names:
            result[n] = combine([records[n]])
        for case in train["cases"]:
            subset = [r for item in data for r in item["rows"] if r["case"] == case]
            if subset:
                result[case] = {src: positions(subset, src) for src in ("auto", "read")}
        versions[version] = result
    return run, train, versions, alerts, detail


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(x))}</td>" for x in row)
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def error_table(groups):
    rows = []
    for label, s in groups:
        if s["n"]:
            means = [f'{s[k]["mean"]:.2f}' for k in SCORES]
            rows.append([label, s["n"], *means, s["net"]["wins"], s["net_20"]["wins"]])
    return table(
        [
            "样本",
            "段",
            "原轨迹",
            "世界",
            "骨盆",
            "网络",
            "世界 20%",
            "骨盆 20%",
            "网络 20%",
            "网络胜",
            "混合胜",
        ],
        rows,
    )


def known_table(run):
    rows, current = [], []
    for trial in run["trials"].values():
        prev = trial["previous_scores"]["known"]
        for old, new in zip(prev, trial["motion_scores"]["known"], strict=True):
            require(
                old["pts"] == new["pts"] and old["eligible"] == new["eligible"] == old["frames"],
                "Unaligned review range",
            )
            seconds = "–".join(f"{t/12800:.2f}" for t in old["pts"])
            rows.append(
                [
                    trial["label"] + " · " + seconds,
                    old["frames"],
                    old["before"],
                    *[old[k] for k in METHODS],
                    new["before"],
                    new["net"],
                ]
            )
            current.append(old)
    if not rows:
        return "", ""
    rows.append(["合计", *(sum(col) for col in list(zip(*rows))[1:])])
    auto = table(
        ["原片秒数", "帧", "旧版", "旧版＋世界", "旧版＋骨盆", "旧版＋网络", "现版", "现版＋网络"], rows
    )
    compare = []
    for label, key in (
        ("全片扫描 · 换脚", None),
        ("给定区间 · 换脚", "located_gate"),
        ("给定区间 · 直接预测位置", "located"),
    ):
        items = [item[key] if key else item for item in current]
        if all(items):
            compare.append([label, *[sum(item[m] for item in items) for m in METHODS]])
    return auto, table(["旧版上处理方式", "世界", "骨盆", "网络"], compare)


def render(run, train, versions, alerts):
    trials = run["trials"]
    results = versions["motion"]
    groups = {n: td["label"] for n, td in trials.items()}
    groups.update({"unseen": "新选手", "seen": "训练见过选手", "total": "全部节目"})
    readings, automatic, identity, panels, closures = [], [], [], [], []
    for n, label in groups.items():
        if n not in results:
            continue
        item = results[n]
        readings.append((label, item["read"]))
        automatic.append((label, item["auto"]))
        x = item["identity"]
        net = x["net"]
        identity.append(
            [
                label,
                x["readable"],
                x["before"],
                x["world"]["after"],
                x["pelvis"]["after"],
                net["after"],
                net["runs"],
                net["proposals"],
                net["resolved"],
                net["introduced"],
                net["undecided"],
            ]
        )
    for n, td in trials.items():
        links = " · ".join(
            f'<a href="{escape(n)}/{p}.jpg">{title}</a>'
            for p, title in (("cross", "交叉重现"), ("alert", "换脚提示"), ("source", "初筛"))
        )
        panels.append(f'<li><strong>{escape(td["label"])}</strong> {links}</li>')
        for version in ("motion", "previous"):
            check = td[version + "_scores"]["closure"]
            if check["over_3_mm_pts"]:
                where = "旧版" if version == "previous" else "现版"
                closures.append(
                    f'{td["label"]} {where}在 PTS {check["over_3_mm_pts"]} 的踝与鞋原点'
                    f'偏离超过 3 毫米，最大 {check["max_mm"]:.2f} 毫米。保留原始变换。'
                )
    short = []
    for case, label in (("both_15", "遮 0.30 秒"), ("both_30", "遮 0.60 秒")):
        if case in results:
            short.extend(
                [(label + " · 原片", results[case]["read"]), (label + " · 检测", results[case]["auto"])]
            )
    old = versions["previous"]["total"]
    short.extend([("旧版 · 原片", old["read"]), ("旧版 · 检测", old["auto"])])
    total = results["total"]
    readouts, det, ident = total["read"], total["auto"], total["identity"]
    orig, net, mix = (readouts[k]["mean"] for k in ("current", "net", "net_20"))
    known, located = known_table(run)
    marked = [r for r in alerts if r["sample_pts"] != ""]
    margins = [r["axis_margin_px"] for r in marked if r["axis_margin_px"] != ""]
    roster = "、".join(p["label"] for p in train["programmes"])
    template = Template(Path(__file__).with_name("motion_field.html").read_text(encoding="utf-8"))
    return template.substitute(
        programmes=len(trials),
        params=f'{train["parameters"]:,}',
        samples=train["train_windows"],
        seed=train["seed"],
        epochs=train["epochs"],
        roster=escape(roster),
        gpu=escape(train["device"]),
        train_frames=f'{sum(p["clock"]["frames"] for p in train["programmes"]):,}',
        frames=f'{ident["frames"]:,}',
        eligible=f'{ident["eligible"]:,}',
        readable=f'{ident["readable"]:,}',
        n=readouts["n"],
        before=f"{orig:.2f}",
        net=f"{net:.2f}",
        mix=f"{mix:.2f}",
        a=det["n"],
        auto_before=f'{det["current"]["mean"]:.2f}',
        auto_net=f'{det["net"]["mean"]:.2f}',
        auto_mix=f'{det["net_20"]["mean"]:.2f}',
        p95=f'{det["current"]["p95"]:.2f}',
        p95_net=f'{det["net"]["p95"]:.2f}',
        was=ident["before"],
        after=ident["net"]["after"],
        verdict=(
            "建议保留现有轨迹，换脚提示交给原片复核"
            if net >= orig and ident["net"]["after"] >= ident["before"]
            else "按原片复核各项变化后再决定是否采用"
        ),
        readings=error_table(readings),
        automatic=error_table(automatic),
        splits=error_table(short),
        identity=table(
            [
                "节目",
                "可核对帧",
                "原冲突",
                "世界后",
                "骨盆后",
                "网络后",
                "提示段",
                "提示帧",
                "消除",
                "新增",
                "不明",
            ],
            identity,
        ),
        known=known,
        located=located,
        panels="".join(panels),
        marked=len(marked),
        undecided=len(marked) - len(margins),
        keep=sum(v >= 15 for v in margins),
        swap=sum(v <= -15 for v in margins),
        weak=sum(abs(v) < 15 for v in margins),
        closures=escape("".join(closures)),
        digest=run["model"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    store = AssetStore(Path.cwd())
    root = (store.event / "qa/motion_jepa").resolve()
    folder = (root / args.run).resolve()
    require(
        store.configured and folder.parent == root and not root.is_relative_to(store.project),
        "Invalid output",
    )
    run, train, versions, alerts, detail = collect(folder, args.trials)
    report = render(run, train, versions, alerts)
    save_csv(folder / "returns.csv", detail)
    save_csv(folder / "alerts.csv", alerts)
    summary = dict(field_sha256=sha(folder / "field.json"), model_sha256=run["model"], results=versions)
    (folder / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (folder / "report.html").write_text(report, encoding="utf-8")
    print(folder / "report.html", len(detail), "return rows,", len(alerts), "alerts")


if __name__ == "__main__":
    main()
