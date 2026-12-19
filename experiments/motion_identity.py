"""Read-only ankle identity alerts, source image pass and isolated 3-D scoring."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from rinkspace.storage import AssetStore
from .motion_windows import read, require, sha
from .motion_field import load_case, groups, norm, Reproject
from .motion_jepa import dump


def paths(args):
    store = AssetStore(Path.cwd())
    root = (store.event / "qa/motion_jepa").resolve()
    folder = (root / args.run).resolve()
    require(
        store.configured and folder.parent == root and not root.is_relative_to(store.project),
        "Invalid output",
    )
    return store, folder


def frames(source, pts):
    """Read the original clock once. No video export or interpolated frames."""
    import av

    with av.open(str(source)) as movie:
        stream = movie.streams.video[0]
        require(
            (stream.time_base.numerator, stream.time_base.denominator) == (1, 12800), "Source clock changed"
        )
        stream.thread_count = 4
        movie.seek(int(pts[0]), stream=stream)
        i = 0
        for f in movie.decode(stream):
            if f.pts is None or f.pts < pts[0]:
                continue
            if f.pts > pts[-1]:
                break
            require(
                i < len(pts) and f.pts == pts[i] and (f.width, f.height) == (1920, 1080),
                "Unexpected exposure",
            )
            yield i, f.to_ndarray(format="bgr24")
            i += 1
            if i == len(pts):
                break
        require(i == len(pts), "Incomplete source decode")


def boxes(b):
    # A symmetric crop encloses both legs regardless of which ankle is left.
    pts = b["rtm"][:, :17]
    valid = (pts[:, :, 2] > 2) & np.isfinite(pts).all(-1)
    fallback = np.sum(valid, axis=1) < 5
    x = pts[:, :, :2]
    lo = np.where(valid[..., None], x, 4096).min(1)
    hi = np.where(valid[..., None], x, -4096).max(1)
    mid = (lo + hi) * 0.5
    mid[fallback] = [960, 540]
    w = np.maximum(1.30 * (hi - lo).max(1), 2.05 * b["px_per_m"])
    w[fallback] = 1080
    w = np.clip(np.rint(w), 240, 1080).astype(int)
    origin = np.clip(np.rint(mid - w[:, None] * 0.5), 0, [1920, 1080] - w[:, None]).astype(int)
    return np.column_stack((origin, w))


def image_pass(args, store, folder):
    import cv2

    cv2.setNumThreads(2)
    os.environ["YOLO_CONFIG_DIR"] = str(store.data / "runtime_tools/ultralytics_cfg")
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    import ultralytics

    model_path = store.data / "cache/pretrained/yolo11n-pose.pt"
    require(model_path.is_file(), "Missing local pose model")
    pose = ultralytics.YOLO(str(model_path), task="pose")
    folder.mkdir(exist_ok=True, parents=True)
    size = 448
    for td in read(args.trials)["trials"]:
        dst = folder / td["programme"]
        dst.mkdir(exist_ok=True)
        b, reg = load_case(td, args.trials, store)
        movie = Path(read(reg)["source"]["path"])
        require(sha(movie) == td["source_sha256"], "Video changed")
        loc = boxes(b)
        pts = b["pts"]
        y = np.zeros((len(pts), 17, 3), dtype=np.float32)
        batch = []
        print("Reading", td["programme"], len(pts), flush=True)
        for i, image in frames(movie, pts):
            x0, y0, w = loc[i]
            batch.append(
                cv2.resize(image[y0 : y0 + w, x0 : x0 + w], (size, size), interpolation=cv2.INTER_LINEAR)
            )
            if len(batch) < 48 and i + 1 < len(pts):
                continue
            results = pose.predict(
                batch,
                imgsz=size,
                device=0,
                quantize=16,
                conf=0.18,
                iou=0.6,
                max_det=5,
                save=False,
                verbose=False,
                show=False,
                augment=False,
            )
            require(len(results) == len(batch), "Lost pose output")
            for k, res in enumerate(results, i + 1 - len(batch)):
                kp = res.keypoints.data.cpu().numpy()
                if len(kp):
                    c = kp[:, [5, 6, 11, 12], :2].mean(1)
                    conf = res.boxes.conf.cpu().numpy()
                    rank = conf - 1.4 * norm(c / size - 0.5)
                    chosen = kp[int(np.argmax(rank))].astype(np.float32)
                    chosen[:, :2] = (chosen[:, :2] + 0.5) * (loc[k, 2] / size) - 0.5 + loc[k, :2]
                    y[k] = chosen
            batch.clear()
            if (i + 1) % 2400 == 0:
                print("  ", i + 1, flush=True)
        path = dst / "source_pose.npz"
        np.savez_compressed(path, pts=pts, boxes=loc, kps=y)
        dump(
            dst / "source_pose.json",
            dict(
                source=td["source_sha256"],
                observations=td["observations_sha256"],
                rtmw=td["rtmw_digest"],
                weights=sha(model_path),
                ultralytics=ultralytics.__version__,
                size=size,
                frames=len(pts),
                seen=int(np.sum(y[:, :, 2].max(1) > 0)),
                pose=sha(path),
            ),
        )
        print("  poses", np.sum(y[:, :, 2].max(1) > 0), flush=True)


def visual_vote(uv, pose, scale, conf):
    """+1 when the opposite association is a better image match, -1 for recorded."""
    ankle = pose[:, 15:17]
    obs = ankle[:, :, :2]
    same = norm(uv - obs).mean(1) / scale
    other = norm(uv[:, ::-1] - obs).mean(1) / scale
    gain = same - other
    usable = (
        (ankle[:, :, 2] >= conf).all(1)
        & ((obs > 0) & (obs < [1920, 1080])).all((1, 2))
        & (np.minimum(same, other) < 0.19 + 4 / scale)
        & (np.minimum(norm(uv[:, 0] - uv[:, 1]), norm(obs[:, 0] - obs[:, 1])) > 0.07 * scale)
    )
    return np.where(usable & (abs(gain) > 0.04), np.sign(gain), 0).astype(np.int8), gain


def ice_contact(packet, ix):
    """Minimum over both steel edges, plus marginal support of that same skate."""
    rot = packet["skate_world_rotation"][ix]
    edge = packet["skate_edge_local_m"]
    height = packet["skate_world_origin_m"][ix, :, 2] + np.einsum("tli,leki->tlek", rot[:, :, 2], edge).min(
        (2, 3)
    )
    states = packet["contact_state_names"].tolist()
    prob = packet["contact_state_probabilities"][ix]
    require(np.isfinite(height).all() and np.allclose(prob.sum(1), 1, atol=1e-4), "Invalid blade data")
    support = prob[:, [states.index(k) for k in ("left_support", "right_support")]]
    support += prob[:, states.index("both_support"), None]
    return height, support


def related(mask, hard_stop, shot, max_missing=3):
    """Group votes without crossing a shot, a dropped exposure or an explicit veto."""
    stop = hard_stop.copy()
    ids = np.flatnonzero(mask & ~stop)
    if not len(ids):
        return []
    segment = np.cumsum(stop | np.r_[True, shot[1:] != shot[:-1]])
    return np.split(
        ids, np.flatnonzero((np.diff(ids) > max_missing + 1) | (np.diff(segment[ids]) != 0)) + 1
    )


def predictors(args, store):
    import torch
    from .motion_jepa import Encoder, head

    folder = (store.event / "qa/motion_jepa" / args.model).resolve()
    require(folder.parent == (store.event / "qa/motion_jepa").resolve(), "Invalid model path")
    meta = read(folder / "training.json")
    log = read(folder / "frozen.json")
    require(
        sha(folder / "direct.pt") == log["model_sha256"]
        and sha(folder / "training.json") == log["training_sha256"],
        "Model changed",
    )
    for k, v in meta["modules"].items():
        require(sha(Path(__file__).with_name(k)) == v, "Changed training code")
    train = {item["source_sha256"] for item in meta["programmes"]}
    require(all(td["source_sha256"] not in train for td in read(args.trials)["trials"]), "Source overlap")
    torch.set_num_threads(3)
    device = torch.device("cuda")
    weights = torch.load(folder / "direct.pt", map_location=device, weights_only=True)
    model = Encoder(weights["net"]["embed.weight"].shape[1]).to(device)
    decoder = head(8).to(device)
    model.load_state_dict(weights["net"])
    decoder.load_state_dict(weights["head"])
    return (model.eval(), decoder.eval()), device, log["model_sha256"]


def context(p, b, seeds, nets, device):
    """Center on visual runs, never on review labels. Resolve long runs by nearest window."""
    from .motion_field import valid_context, infer
    from .motion_windows import interval, LENGTH

    valid = valid_context(b)
    pos = interval("both_30")[0]
    gains = {m: np.full(len(p.pts), np.nan) for m in ("pelvis", "net")}
    centers = np.full(len(p.pts), -1, int)
    for indices in seeds:
        a = int(indices[0])
        end = int(indices[-1]) + 1
        for g in np.array_split(np.arange(a, end), (end - a + 23) // 24):
            start = (int(g[0]) + int(g[-1]) + 1 - LENGTH) // 2
            if 0 <= start < len(valid) and valid[start]:
                centers[g] = start
    starts = np.unique(centers[centers >= 0])
    if len(starts):
        v = infer(p, starts, "both_30", nets, device)
        ids = np.flatnonzero(centers >= 0)
        x = p.shoe[ids]
        for m in gains:
            pred = v[m][np.searchsorted(starts, centers[ids]), ids - centers[ids] - pos]
            gains[m][ids] = norm(x - pred).mean(1) - norm(x[:, ::-1] - pred).mean(1)
    return centers, gains


def decisions(r, y, heights, support, blocked, shot, gains):
    """One output mask. Strong multi-frame evidence is required even for short alerts."""
    touch = ((heights < 0.05) & (support > 0.40)).any(1)
    low = heights.max(1) < 0.45
    dual = (r > 0) & (y > 0)
    single = (r > 0) | (y > 0)
    agree = (r < 0) & (y < 0)
    stop = blocked | agree
    kin = (gains["net"] > 0.015) | (gains["pelvis"] > 0.03)
    strong_kin = (gains["net"] > 0.015) & (gains["pelvis"] > 0.015)
    standard = touch & (dual | (single & kin & ((r + y > 0) | strong_kin)))
    alert = np.zeros(len(r), bool)
    direct = np.zeros(len(r), bool)
    for g in related(standard, stop, shot):
        if len(g) < 3:
            continue
        # Require a continuing visual discrepancy with evidence from outside
        # the candidate interval, or a sustained two-model near-ice conflict.
        corroborated = kin[g].sum() >= 2 and (dual[g].sum() >= 2 or strong_kin[g].sum() >= 3)
        persistent = (dual[g] & low[g]).sum() >= 5
        if not (corroborated or persistent):
            continue
        alert[g[0] : g[-1] + 1] = True
        direct[g] = True
    return dict(
        touch=touch,
        low=low,
        dual=dual,
        kin=kin,
        strong_kin=strong_kin,
        standard=standard,
        direct=direct,
        alert=alert,
    )


def measure(td, trial_path, store, dst, version, nets, device):
    from .motion_field import programme

    # Only the selected version is read. The review intervals are not passed here.
    selection = dict(td, motion=td[version], motion_sha256=td[version + "_sha256"])
    b, reg = load_case(selection, trial_path, store)
    selection["camera_sha256"] = read(reg)["camera"]["sha256"]
    p = programme(selection, store, b, version)
    meta = read(dst / "source_pose.json")
    require(
        meta["source"] == td["source_sha256"]
        and meta["pose"] == sha(dst / "source_pose.npz")
        and meta["rtmw"] == td["rtmw_digest"]
        and meta["observations"] == td["observations_sha256"],
        "Stale source poses",
    )
    with np.load(dst / "source_pose.npz") as z:
        require(np.array_equal(z["pts"], p.pts), "Image clock mismatch")
        poses = z["kps"]
    with np.load(store.event / td[version]) as z:
        require(np.array_equal(z["pts"], p.pts), "Blade clock mismatch")
        heights, support = ice_contact(z, np.arange(len(p.pts)))
    project = Reproject(reg, b)
    f = np.arange(len(p.pts))
    uv = project(f, p.shoe, p.shoe[np.maximum(f - 1, 0)], p.shoe[np.minimum(f + 1, len(f) - 1)])
    scale = b["px_per_m"]
    require(np.isfinite(scale).all() and (scale > 0).all(), "Invalid pixel scale")
    r, rd = visual_vote(uv, b["rtm"], scale, 2.7)
    y, yd = visual_vote(uv, poses, scale, 0.60)
    blocked = b["stream_drop_mask"].astype(bool) | b["boots_offscreen_mask"].astype(bool)
    stop = blocked | ((r < 0) & (y < 0))
    seeds = [g for g in related((r > 0) | (y > 0), stop, p.shot) if len(g) >= 3]
    centers, gains = context(p, b, seeds, nets, device)
    flags = decisions(r, y, heights, support, blocked, p.shot, gains)
    return dict(
        pts=p.pts,
        shot=p.shot,
        uv=uv,
        rtmw_uv=b["rtm"][:, 15:17, :2],
        yolo_uv=poses[:, 15:17, :2],
        scale=scale,
        height=heights,
        support=support,
        blocked=blocked,
        rtmw=r,
        yolo=y,
        rtmw_gain=rd,
        yolo_gain=yd,
        context_start=centers,
        net_gain=gains["net"],
        pelvis_gain=gains["pelvis"],
        **flags,
    )


def alert_runs(z):
    alerts = []
    for span in related(z["alert"], z["blocked"], z["shot"], 0):
        pts = z["pts"]
        valid = span[z["direct"][span]]
        dual = valid[z["dual"][valid]]
        subset = dual if len(dual) else valid
        separation = norm(z["uv"][subset, 0] - z["uv"][subset, 1])
        example = int(subset[np.argmax(separation)])
        alerts.append(
            dict(
                id=len(alerts) + 1,
                shot=str(z["shot"][example]),
                first_pts=int(pts[span[0]]),
                last_pts=int(pts[span[-1]]),
                example_pts=int(pts[example]),
                frames=len(span),
                direct=len(valid),
                dual=len(dual),
                motion=int(z["kin"][valid].sum()),
                support=int(z["touch"][valid].sum()),
            )
        )
    return alerts


def scan(args, store, folder):
    require(args.model, "Supply a frozen network run")
    nets, device, digest = predictors(args, store)
    roster = read(args.trials)["trials"]
    require(set(args.paired) <= set(t["programme"] for t in roster), "Unknown paired programme")
    plan = dict(
        algorithm=sha(Path(__file__)),
        field=sha(Path(__file__).with_name("motion_field.py")),
        trials=sha(args.trials),
        model=digest,
        paired=args.paired,
    )
    path = folder / "plan.json"
    if path.exists():
        require(read(path) == plan, "Use a new run for a different detector")
    else:
        dump(path, plan)
    all_runs = []
    for raw in roster:
        td = {
            key: value
            for key, value in raw.items()
            if key not in ("review", "reviewed_left_ankle_right_of_right")
        }
        name = td["programme"]
        dst = folder / name
        for version in (["previous", "motion"] if name in args.paired else ["motion"]):
            z = measure(td, args.trials, store, dst, version, nets, device)
            runs = alert_runs(z)
            path = dst / (version + "_scan.npz")
            np.savez_compressed(path, **z)
            record = dict(
                programme=name,
                label=td["label"],
                version=version,
                source=td["source_sha256"],
                trajectory=td[version + "_sha256"],
                pose=sha(dst / "source_pose.npz"),
                output=sha(path),
                frames=len(z["pts"]),
                blocked=int(z["blocked"].sum()),
                supported=int((~z["blocked"] & z["touch"]).sum()),
                control=name in args.paired and version == "motion",
                alerts=runs,
            )
            all_runs.append(record)
            print(name, version, len(runs), "alerts", int(z["alert"].sum()), "frames", flush=True)
    dump(folder / "scans.json", dict(plan_sha256=sha(folder / "plan.json"), runs=all_runs))


def panel_indices(z, row):
    a, m, b = np.searchsorted(z["pts"], [row[k] for k in ("first_pts", "example_pts", "last_pts")])
    # Column 4 is the scored example. Context columns may repeat near a cut.
    f = np.array([a - 12, a - 5, a, m, b, b + 5, b + 12])
    ix = np.flatnonzero(z["shot"] == z["shot"][m])
    return np.clip(f, ix[0], ix[-1])


def panels(args, store, folder):
    import av
    import cv2

    roster = {t["programme"]: t for t in read(args.trials)["trials"]}
    for item in read(folder / "scans.json")["runs"]:
        name, v = item["programme"], item["version"]
        dst = folder / name
        td = roster[name]
        video = Path(read(args.trials.parent / td["camera"])["source"]["path"])
        require(sha(video) == td["source_sha256"], "Source changed")
        require(sha(dst / (v + "_scan.npz")) == item["output"], "Predictions changed")
        with np.load(dst / (v + "_scan.npz")) as data:
            z = {k: data[k] for k in ("pts", "shot", "uv", "scale")}
        with np.load(dst / "source_pose.npz") as data:
            loc = data["boxes"]
        panels = []
        with av.open(str(video)) as movie:
            stream = movie.streams.video[0]
            stream.thread_count = 3
            require(
                (stream.time_base.numerator, stream.time_base.denominator) == (1, 12800),
                "Invalid video clock",
            )
            for row in item["alerts"]:
                ix = panel_indices(z, row)
                pts = z["pts"][ix]
                movie.seek(int(pts[0]), stream=stream)
                images = {}
                for f in movie.decode(stream):
                    if f.pts in pts:
                        images[f.pts] = f.to_ndarray(format="bgr24")
                    if f.pts >= pts[-1]:
                        break
                require(len(images) == len(set(pts)), "Missing panel exposure")
                cells = []
                for k, t in zip(ix, pts):
                    x, y, w = loc[k]
                    cells.append(
                        cv2.resize(
                            images[t][y : y + w, x : x + w], (224, 224), interpolation=cv2.INTER_AREA
                        )
                    )
                panels.append(dict(id=row["id"], pts=pts.tolist(), boxes=loc[ix].tolist()))
                strip = np.hstack(cells)
                fn = dst / f"{v}_{row['id']:02d}.jpg"
                require(cv2.imwrite(str(fn), strip, [cv2.IMWRITE_JPEG_QUALITY, 97]), "Image output failed")
                if (row["id"] - 1) % 4 == 0:
                    page = []
                page.append(strip)
                if len(page) == 4 or row["id"] == len(item["alerts"]):
                    fn = dst / f"{v}_p{(row['id']-1)//4+1}.jpg"
                    require(
                        cv2.imwrite(str(fn), np.vstack(page), [cv2.IMWRITE_JPEG_QUALITY, 96]), "Page failed"
                    )
        dump(dst / (v + "_panels.json"), panels)
        print(name, v, len(panels), "panels", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["images", "scan", "panels"])
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--model")
    parser.add_argument("--paired", nargs="*", default=[])
    args = parser.parse_args()
    store, folder = paths(args)
    if args.action == "images":
        image_pass(args, store, folder)
    elif args.action == "scan":
        scan(args, store, folder)
    else:
        panels(args, store, folder)


if __name__ == "__main__":
    main()
