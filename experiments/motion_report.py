"""Score saved out-of-fold predictions without re-training or averaging coordinates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .motion_windows import CASES, LENGTH, PRIMARY, interval, read, require, sha


def aggregate(errors, owner):
    """Shape S × W × T × F. Unit is millimetres. Give skaters equal weight."""
    by_window = errors.mean((2, 3))
    folds = np.stack([by_window[:, owner == k].mean(1) for k in np.unique(owner)], axis=1)
    last = errors[:, :, -1].mean(-1)
    return dict(mean=float(folds.mean()), pooled=float(errors.mean()),
                last=float(np.mean([last[:, owner == k].mean() for k in np.unique(owner)])),
                median=float(np.median(errors)), p95=float(np.percentile(errors, 95)),
                over100=float(100*(errors > 100).mean()), by_fold=folds.mean(0).tolist(),
                by_seed=folds.mean(1).tolist(), by_seed_fold=folds.tolist())


def element_group(label):
    if not label:
        return "other"
    if "Sp" in label:
        return "spin"
    if "StSq" in label:
        return "step"
    return "element"


def score_case(config, case, references, outputs):
    fit_ids = config["seeds"]
    methods = config["methods"]
    all_errors = {name: [] for name in methods}
    windows = []
    first, stop = interval(case)
    k = stop-first
    sides = [0] if case.startswith("left") else [1] if case.startswith("right") else [0, 1]
    for i, reg in enumerate(config["programmes"]):
        ref = references[i]
        ix = ref["start"]
        ix = ix[ix % LENGTH == 0]
        require(len(ix) == reg["test_windows"] and (np.diff(ix) >= LENGTH).all(), "Window mismatch")
        pts = ref["pts"]
        num, den = reg["clock"]["time_base"]
        for start in ix:
            b, e = start+first, start+stop-1
            label = str(ref["element"][(b+e)//2])
            require(ref["shot"][start] == ref["shot"][start+LENGTH-1], "Shot cut")
            windows.append(dict(case=case, fold=i, athlete=reg["label"], name=reg["programme"],
                                shot=reg["shots"][ref["shot"][b]], element=label, group=element_group(label),
                                start_frame=int(b), end_frame=int(e), first_pts=int(pts[b]), last_pts=int(pts[e]),
                                tb_num=num, tb_den=den, source_s=round(float(pts[b]*num/den), 6)))
        truth = ref[case+"_target"]
        for method in methods:
            if method == "world":
                pred = np.zeros_like(truth)
            elif method == "pelvis":
                pred = ref[case+"_delta"]
            else:
                pred = np.stack([outputs[(s, i)][method][list(CASES).index(case), :, :k] for s in fit_ids])
            # Target and output are both offsets from the same bridge in orthonormal axes.
            d = np.linalg.norm(pred-truth, axis=-1)*1000
            d = np.broadcast_to(d, (len(fit_ids), len(ix), k, 2))[..., sides]
            require(np.isfinite(d).all(), "Non-finite distances")
            all_errors[method].append(d)
    owner = np.array([row["fold"] for row in windows])
    groups = np.array([row["group"] for row in windows])
    summary = dict(windows=len(windows), points_per_seed=len(windows)*len(sides)*k, methods={}, groups={})
    for key in sorted(set(groups)):
        summary["groups"][key] = dict(count=int((groups == key).sum()), pooled={})
    for method, parts in all_errors.items():
        errors = np.concatenate(parts, axis=1)
        perf = aggregate(errors, owner)
        summary["methods"][method] = perf
        for key in summary["groups"]:
            summary["groups"][key]["pooled"][method] = float(errors[:, groups == key].mean())
        for row, value in zip(windows, errors.mean((0, 2, 3)), strict=True):
            row[method] = float(value)
    summary["comparisons"] = {}
    for method in ("world", "pelvis", "direct", "direct_long", "frozen"):
        a, b = (summary["methods"][m] for m in (method, "tuned"))
        gap = np.array(a["by_seed_fold"]) - b["by_seed_fold"]
        gains = np.array([row[method] - row["tuned"] for row in windows])
        summary["comparisons"][method] = dict(
            reduction_mm=float(gap.mean()), reduction_pct=float(100*gap.mean()/a["mean"]) if a["mean"] else None,
            seeds_mm=gap.mean(1).tolist(), skaters_mm=gap.mean(0).tolist(),
            skaters_won=int((gap.mean(0) > 0).sum()), windows_won=int((gains > 0).sum()),
            median_window_gain_mm=float(np.median(gains)))
    return summary, windows


def score(run):
    config = read(run/"protocol.json")
    require(config["cases"] == CASES and config["primary"] == PRIMARY, "Protocol changed")
    refs, outputs = [], {}
    owners = list(range(len(config["programmes"])))
    for i in owners:
        with np.load(run/f"reference_{i}.npz", allow_pickle=False) as ref:
            refs.append(dict(ref))
        for seed in config["seeds"]:
            folder = run/f"s{seed}_f{i}"
            log = read(folder/"fit.json")
            require(log["seed"] == seed and log["fold"] == i and
                    log["train_owners"] == [k for k in owners if k != i] and
                    log["train_count"] == sum(config["programmes"][k]["train_candidates"] for k in owners if k != i)
                    and log["test_count"] == config["programmes"][i]["test_windows"], "Fold mismatch")
            require(log["predictions_sha256"] == sha(folder/"predictions.npz")
                    and log["weights_sha256"] == sha(folder/"weights.pt"), "Changed fold files")
            for key in ("jepa", *config["methods"][2:]):
                require(len(log[key]["logs"]) == config["epochs"], "Incomplete training")
            with np.load(folder/"predictions.npz", allow_pickle=False) as data:
                outputs[seed, i] = dict(data)
    result = dict(primary=PRIMARY, methods=config["methods"], epochs=config["epochs"],
                  batch=config["batch"], params=log["parameters"], device=config["device"],
                  seeds=config["seeds"], athletes=[p["label"] for p in config["programmes"]],
                  train_candidates=sum(p["train_candidates"] for p in config["programmes"]),
                  frames=sum(p["clock"]["frames"] for p in config["programmes"]),
                  test_windows=[p["test_windows"] for p in config["programmes"]], cases={})
    windows = []
    for case in CASES:
        result["cases"][case], rows = score_case(config, case, refs, outputs)
        windows.extend(rows)
    return result, windows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(run):
    """Rebuild the held-out inputs and replay every saved coordinate model."""
    import torch
    from .motion_jepa import Encoder, Windows, head, predict, split
    from .motion_windows import load_programmes, world

    cfg = read(run/"protocol.json")
    for name, digest in cfg["modules"].items():
        require(sha(Path(__file__).with_name(name)) == digest, "Training source changed")
    require(sha(Path(cfg["cohort"])) == cfg["cohort_sha256"], "Changed cohort")
    ps = list(load_programmes(Path(cfg["cohort"]), Path(cfg["dist"])))
    require([p.meta for p in ps] == cfg["programmes"], "Changed input registration")
    torch.set_num_threads(3)
    device = torch.device("cpu" if cfg["device"] == "cpu" else "cuda")
    cache = Windows(ps, device)
    enc, dec = Encoder(cache.dim+3).to(device), head(8).to(device)
    audit = []
    worst = 0.
    for i, p in enumerate(ps):
        _, ix = split(cache.owner, cache.grid, i)
        ids = torch.as_tensor(ix, device=device)
        with np.load(run/f"reference_{i}.npz", allow_pickle=False) as archive:
            ref = dict(archive)
        require(np.array_equal(p.pts, ref["pts"]) and np.array_equal(p.start, ref["start"])
                and np.array_equal(p.shot, ref["shot"]) and np.array_equal(p.element, ref["element"]),
                "Changed reference grid")
        for case in CASES:
            lo, hi = interval(case)
            y = p.shoe[p.start[p.test, None] + np.arange(lo, hi)]
            restored = ref[case+"_base"] + world(ref[case+"_target"], ref[case+"_axes"])
            gap = float(np.max(np.abs(y-restored)))
            require(gap < 1e-12, "World reference mismatch")
            worst = max(worst, gap)
        for seed in cfg["seeds"]:
            path = run/f"s{seed}_f{i}"
            checkpoint = torch.load(path/"weights.pt", map_location=device, weights_only=True)
            with np.load(path/"predictions.npz", allow_pickle=False) as saved:
                for method in cfg["methods"][2:]:
                    weights, readout = checkpoint[method]
                    enc.load_state_dict(weights)
                    dec.load_state_dict(readout)
                    diff = float(np.max(np.abs(saved[method]-predict(cache, ids, enc, dec))))
                    require(diff < 2e-6, f"Checkpoint mismatch in {path.name} {method}")
                    audit.append(dict(folder=path.name, method=method, max_deviation_m=diff))
    report = dict(largest_reference_roundtrip_m=worst, checked=len(audit), checkpoints=audit)
    (run/"replay_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"Replayed {len(audit)} coordinate models, maximum difference",
          max(x["max_deviation_m"] for x in audit), "m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--verify", action="store_true", help="Also replay the weights in the original runtime")
    args = parser.parse_args()
    run = args.run.resolve()
    finish = read(run/"complete.json")
    result, windows = score(run)
    if args.verify:
        verify(run)
    result["training"] = finish
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (run/"metrics.json").write_text(payload+"\n", encoding="utf-8")
    write_csv(run/"windows.csv", windows)
    fold_rows = []
    for key, case in result["cases"].items():
        for k, seed in enumerate(result["seeds"]):
            for i, name in enumerate(result["athletes"]):
                fold_rows.append(dict(case=key, seed=seed, fold=i, athlete=name,
                                      windows=result["test_windows"][i],
                                      **{m: v["by_seed_fold"][k][i] for m, v in case["methods"].items()}))
    write_csv(run/"folds.csv", fold_rows)
    template = Path(__file__).with_name("motion_report.html").read_text(encoding="utf-8")
    content = json.dumps([result, windows], ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (run/"report.html").write_text(template.replace("/*DATA*/", content), encoding="utf-8")
    print("Case / mean distance (mm)", *result["methods"])
    for key, case in result["cases"].items():
        print(key, *(f"{m['mean']:.2f}" for m in case["methods"].values()))
    print(run/"report.html")


if __name__ == "__main__":
    main()
