"""Train on one frozen release. Evaluate real track breaks without editing any fits."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from rinkspace.storage import AssetStore
from .motion_windows import (
    CASES,
    LENGTH,
    Programme,
    features,
    interval,
    load_programmes,
    read,
    require,
    sample,
    sha,
    states,
    world,
)
from .motion_jepa import Encoder, Windows, cpu_state, decode, dump, fit, head, make_schedule, masks


def train(args, folder, device):
    ps = list(load_programmes(args.cohort, args.dist))
    folder.mkdir(parents=True, exist_ok=False)
    data = Windows(ps, device)
    torch.manual_seed(args.seed)
    model = Encoder(data.dim + 3).to(device)
    decoder = head(8).to(device)
    params = sum(p.numel() for p in [*model.parameters(), *decoder.parameters()])
    schedule = make_schedule(np.arange(len(data.owner)), args.epochs, 64, args.seed + 2, device)
    config = dict(
        cohort=str(args.cohort.resolve()),
        cohort_sha256=sha(args.cohort),
        programmes=[p.meta for p in ps],
        train_windows=len(data.owner),
        parameters=params,
        epochs=args.epochs,
        seed=args.seed,
        batch=64,
        cases=CASES,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        modules={
            name: sha(Path(__file__).with_name(name)) for name in ("motion_windows.py", "motion_jepa.py")
        },
    )
    dump(folder / "training.json", config)
    print(f"Training {params} parameters, {len(ps)} programmes, {len(data.owner)} windows", flush=True)
    log, _ = fit(data, schedule, model, decoder, "direct", args.epochs, device)
    torch.save(dict(net=cpu_state(model), head=cpu_state(decoder)), folder / "direct.pt")
    dump(
        folder / "frozen.json",
        dict(training_sha256=sha(folder / "training.json"), model_sha256=sha(folder / "direct.pt"), **log),
    )
    print("Frozen", sha(folder / "direct.pt"), folder, flush=True)


def load_obs(td, store):
    p = store.event / td["observations"]
    require(sha(p) == td["observations_sha256"], "Changed observations")
    with np.load(p, allow_pickle=False) as data:
        b = {
            k: data[k]
            for k in (
                "pts",
                "time_base",
                "source_sha256",
                "camera_sha256",
                "shot_ids",
                "px_per_m",
                "mask_valid",
                "boots_offscreen_mask",
                "stream_drop_mask",
                "joint_offsets",
            )
        }
    chunks = []
    h = hashlib.sha256()
    for name in sorted(np.unique(b["shot_ids"])):
        raw = store.event / td["rtmw"] / name / "rtmw133_associated.npz"
        h.update(sha(raw).encode())
        with np.load(raw, allow_pickle=False) as z:
            values = z["kps"][:, :23].copy()
            swaps = z["swapped_frames"].astype(int)
            require(len(values) == (b["shot_ids"] == name).sum(), "Shot length mismatch")
            values[swaps, 15:17] = values[swaps, 15:17][:, ::-1]
            chunks.append(values)
    require(h.hexdigest() == td["rtmw_digest"], "Changed detector cache")
    require(np.all(b["shot_ids"][:-1] <= b["shot_ids"][1:]), "Unexpected shot ordering")
    b["rtm"] = np.concatenate(chunks)
    return b


def norm(x):
    return np.linalg.norm(x, axis=-1)


def groups(mask):
    t = np.flatnonzero(mask)
    return [s for s in np.split(t, np.flatnonzero(np.diff(t) > 1) + 1) if len(s)]


def visibility(b):
    ankles = b["rtm"][:, 15:17]
    uv = ankles[:, :, :2]
    sep = norm(uv[:, 0] - uv[:, 1]) / b["px_per_m"]
    visible = (ankles[:, :, 2] > 3.5).all(1) & ((uv > 0) & (uv < [1920, 1080])).all((1, 2))
    visible &= ~b["boots_offscreen_mask"].astype(bool)
    return uv, sep, visible


def load_case(td, trials, store):
    reg = (trials.parent / td["camera"]).resolve()
    require(sha(reg) == td["camera_registration_sha256"], "Changed frozen camera registration")
    b = load_obs(td, store)
    info = read(reg)
    require(str(b["source_sha256"]) == td["source_sha256"] == info["source"]["sha256"], "Source mismatch")
    require(str(b["camera_sha256"]) == info["camera"]["sha256"], "Camera mismatch")
    motion = store.event / td["motion"]
    require(sha(motion) == td["motion_sha256"], "Current motion changed")
    with np.load(motion, allow_pickle=False) as p:
        pt = p["pts"]
        require(np.array_equal(b["time_base"], p["time_base"]), "Time base mismatch")
    idx = np.searchsorted(b["pts"], pt)
    require(
        np.array_equal(b["pts"][idx], pt)
        and np.all(np.diff(pt) == 256)
        and b["time_base"].tolist() == [1, 12800],
        "PTS mismatch",
    )
    b = {k: v[idx] for k, v in b.items() if v.ndim and len(v) == len(b["pts"])}
    b["camera_index"] = idx
    return b, reg


def valid_context(b):
    bad = b["stream_drop_mask"].astype(bool) | b["boots_offscreen_mask"].astype(bool)
    shots = b["shot_ids"]
    return ~np.lib.stride_tricks.sliding_window_view(bad, LENGTH).any(1) & (
        shots[: 1 - LENGTH] == shots[LENGTH - 1 :]
    )


def episodes(b):
    _, sep, seen = visibility(b)
    clear = (sep > 0.20) & seen
    usable = valid_context(b)
    cases = []
    for s in groups(~clear):
        if len(s) < 2 or len(s) > 24 or not (np.min(sep[s]) < 0.13):
            continue
        name = "both_15" if len(s) <= 10 else "both_30"
        lo, hi = interval(name)
        st = int(s[0] - (hi - lo - len(s)) // 2 - lo)
        if st < 0 or st >= len(usable) or not usable[st]:
            continue
        if not np.all(
            clear[
                np.r_[s[0] - 2 : s[0], s[-1] + 1 : s[-1] + 3, st + lo - 2 : st + lo, st + hi : st + hi + 2]
            ]
        ):
            continue
        end = int(s[-1] + 1)
        require(st + lo <= s[0] and end + 1 < st + hi, "Reference frame outside gap")
        cases.append(
            dict(
                start=st,
                case=name,
                first=int(s[0]),
                last=end - 1,
                return_frame=end,
                pts=int(b["pts"][end]),
                low=int(s[np.argmin(sep[s])]),
                mask_missing=not bool(b["mask_valid"][s].all()),
                min_sep=float(sep[s].min()),
            )
        )
    return cases


def review(trials, folder, store, low=False):
    """Create unannotated source crops before any candidate scores are viewed."""
    import av
    import cv2

    for td in read(trials)["trials"]:
        b, reg = load_case(td, trials, store)
        dst = folder / td["programme"]
        dst.mkdir(exist_ok=True)
        cases = episodes(b)
        pool = [(idx, c) for idx, c in enumerate(cases) if c["mask_missing"] and c["min_sep"] < 0.09]
        if low:
            pool = low_pool(b, cases)
        count = 6 if low else 5
        prefix = "cross" if low else "source"
        chosen = [pool[k] for k in np.linspace(0, len(pool) - 1, min(count, len(pool)), dtype=int)]
        print(
            td["label"],
            len(cases),
            "overlaps",
            len(pool),
            prefix,
            len(chosen),
            "for blind review",
            flush=True,
        )
        movie = Path(read(reg)["source"]["path"])
        require(sha(movie) == td["source_sha256"], "Video digest mismatch")
        source = av.open(str(movie))
        stream = source.streams.video[0]
        require(
            (stream.time_base.numerator, stream.time_base.denominator) == (1, 12800), "Bad source time base"
        )
        stream.thread_count = 3
        rows = []
        for idx, c in chosen:
            first, last, k = c["first"], c["last"], c["return_frame"]
            frames = np.array([first - 3, first - 1, c["low"], k, k + 1, k + 4])
            if low:
                frames = frames[[0, 1, 2, 3, 5]]
            pt = b["pts"][frames]
            source.seek(int(pt[0]), stream=stream, any_frame=False, backward=True)
            images = {}
            for fr in source.decode(stream):
                if fr.pts in pt:
                    images[fr.pts] = fr.to_ndarray(format="bgr24")
                if fr.pts >= pt[-1]:
                    break
            require(len(images) == len(pt), "Missing source image")
            boxes = []
            cells = []
            for f, t in zip(frames, pt):
                mid = b["rtm"][f, 11:13, :2].mean(axis=0)
                w = int(np.clip(b["px_per_m"][f] * 1.50, 180, 1080))
                if low:
                    w = int(np.clip(b["px_per_m"][f] * 1.1, 160, 1080))
                x = int(np.clip(round(mid[0] - w * 0.5), 0, 1920 - w))
                y = int(np.clip(round(mid[1] - w * (0.04 if low else 0.27)), 0, 1080 - w))
                size = 200 if low else 210
                cells.append(
                    cv2.resize(images[t][y : y + w, x : x + w], (size, size), interpolation=cv2.INTER_AREA)
                )
                boxes.append([x, y, w])
            rows.append(dict(event=idx, image_pts=pt.tolist(), crop_xyw=boxes, **c))
            cells = np.hstack(cells)
            if len(rows) == 1:
                sheet = cells
            else:
                sheet = np.vstack((sheet, cells))
        source.close()
        if rows:
            require(
                cv2.imwrite(str(dst / (prefix + ".jpg")), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96]),
                "Cannot save crops",
            )
        dump(dst / (prefix + ".json"), rows)
        dump(dst / "episodes.json", cases)


def low_pool(b, cases):
    kk = b["rtm"]
    uv, _, _ = visibility(b)
    scale = b["px_per_m"]
    pool = []
    for i, c in enumerate(cases):
        f, a = c["return_frame"], c["first"] - 1
        v = [f, f + 1, a, a - 1]
        ht = (uv[v, :, 1] - kk[v, 11:13, 1]) / scale[v, None]
        if (
            c["min_sep"] < 0.08
            and np.min(ht) > 0.38
            and np.max(ht) < 1.04
            and np.max(abs(np.diff(uv[v, :, 1], axis=1).ravel()) / scale[v]) < 0.25
            and c["last"] - c["first"] >= 3
        ):
            pool.append((i, c))
    return pool


class Reproject:
    """Project at the sensor row with the native three camera samples.

    All candidate paths use the same linear interpolation between their own
    adjacent exposures. Scored instants are internal to a predicted span.
    """

    def __init__(self, reg, b):
        from calibration.program_tracking.body_tracking.programme_world_fit import calibration
        from calibration.program_tracking.body_tracking.programme_motion_overlay import camera_nodes

        _, pts, _, self.camera = calibration(reg)
        self.ix = b["camera_index"]
        require(
            np.array_equal(pts[self.ix], b["pts"])
            and np.array_equal(self.camera.shot_ids[self.ix], b["shot_ids"]),
            "PTZ exposure mismatch",
        )
        self.nodes = camera_nodes(self.camera)
        self.scale = self.camera.info["metres_per_scene_unit"]

    def __call__(self, frames, xyz, before, after):
        from calibration.program_tracking.body_tracking.programme_motion_overlay import optical

        ids = self.ix[frames]
        alpha = self.camera.readout_times(ids)[:, None, None] * 25
        require(np.max(np.abs(alpha)) <= 1, "Readout exceeds the interpolation interval")
        a, m, b = [
            optical(x, pose, ids, self.scale)
            for pose, x in zip(self.nodes, (xyz + (before - xyz) * alpha, xyz, xyz + (after - xyz) * alpha))
        ]
        uv = m
        for _ in range(3):
            row = (2 * uv[:, :, 1:2] / 1079 - 1).clip(-1, 1)
            uv = m + 0.5 * row * (b - a) + 0.5 * row**2 * (b + a - 2 * m)
        require(np.isfinite(uv).all(), "Non-finite camera projection")
        return uv


def programme(td, store, b, version):
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion

    src = store.event / td[version]
    require(sha(src) == td[version + "_sha256"], "Changed trajectory")
    motion = ProgrammeMotion(src)
    p = motion.packet
    ix = np.searchsorted(p["pts"], b["pts"])
    require(
        np.array_equal(p["pts"][ix], b["pts"])
        and p["time_base"].tolist() == [1, 12800]
        and str(p["source_sha256"]) == td["source_sha256"],
        "Trial clock or source mismatch",
    )
    require(str(p["camera_sha256"]) == td["camera_sha256"], "Trial camera mismatch")
    result = motion(motion.times[ix])
    j = result["joints"][:, :22]
    origin = p["skate_world_origin_m"][ix]
    # Earlier unconstrained fits may have a separate shoe transform. Keep
    # that transform and log its disagreement, including the failed check.
    gap = norm(j[:, 7:9] - origin).max(axis=1)
    td[version + "_closure"] = dict(
        max_mm=float(gap.max() * 1000), over_3_mm_pts=b["pts"][gap > 0.003].tolist()
    )
    if version == "motion":
        require(gap.max() < 0.003, "Shoe and ankle origins disagree")
    state, basis = features(j, origin, p["skate_world_rotation"][ix])
    require(np.isfinite(state).all() and np.allclose(np.linalg.det(basis), 1), "Invalid state")
    return Programme(
        td, np.empty(0, dtype=int), state, j[:, 0], basis, origin, b["pts"], b["shot_ids"], None
    )


@torch.inference_mode()
def infer(p, starts, case, nets, device):
    from dataclasses import replace

    q = replace(p, start=np.asarray(starts, dtype=int))
    aux = sample(q, case)
    full = states(q)
    keep, flags, query, _ = masks(full.shape[-1])
    k = list(CASES).index(case)
    n = CASES[case]
    inp = np.concatenate([full * keep[k], np.broadcast_to(flags[k], (len(starts), LENGTH, 3))], axis=2)
    model, decoder = nets
    pred = []
    for begin in range(0, len(starts), 128):
        sl = slice(begin, begin + 128)
        x = torch.as_tensor(inp[sl], device=device)
        read = torch.as_tensor(query[k, :n], device=device).expand(len(x), -1)
        h = model(x, read)
        cue = torch.as_tensor(aux["cue"][sl], device=device, dtype=torch.float32)
        delta = torch.as_tensor(aux["delta"][sl], device=device, dtype=torch.float32)
        scale = torch.as_tensor(aux["scale"], device=device, dtype=torch.float32)[None, :, None, None]
        pred.append(decode(decoder, h, cue, delta, scale).cpu().numpy())
    base = aux["base"]
    return dict(
        world=base,
        pelvis=base + world(aux["delta"], aux["axes"]),
        net=base + world(np.concatenate(pred), aux["axes"]),
    )


def unordered(uv, anchor):
    return np.minimum(norm(uv - anchor).mean(-1), norm(uv[:, ::-1] - anchor).mean(-1))


def score_returns(p, b, episodes_, anchors, project, nets, device):
    obs, _, _ = visibility(b)
    scores = []
    meta = {v["event"]: v for v in anchors["anchors"]}
    for name in ("both_15", "both_30"):
        ids = [i for i, c in enumerate(episodes_) if c["case"] == name]
        if not ids:
            continue
        st = np.array([episodes_[i]["start"] for i in ids])
        at = np.array([episodes_[i]["return_frame"] for i in ids])
        gap = interval(name)[0]
        values = infer(p, st, name, nets, device)
        values["current"] = p.shoe[st[:, None] + gap + np.arange(CASES[name])]
        # Exploratory weak prior. Fix the same weight for all three methods.
        # Blend in 3-D with the original anatomical assignment, before projection.
        for method in ("world", "pelvis", "net"):
            values[method + "_20"] = 0.8 * values["current"] + 0.2 * values[method]
        index = np.repeat(np.arange(len(st)), 2)
        f = np.repeat(at, 2) + np.tile([0, 1], len(st))
        pos = f - st[index] - gap
        require(pos.min() >= 1 and pos.max() < CASES[name] - 1, "Invalid interior samples")
        pixels = {
            k: project(f, x[index, pos], x[index, pos - 1], x[index, pos + 1]) for k, x in values.items()
        }
        for q, i in enumerate(ids):
            c = episodes_[i]
            ix = 2 * q
            entry = meta.get(i)
            if entry:
                require(entry["pts"] == c["pts"], "Mismatched blind observation")
            point = entry.get("uv") if entry else None
            row = dict(
                event=i,
                **c,
                shot=str(p.shot[at[q]]),
                first_seconds=c["pts"] / 12800,
                visual="read" if point else ("unresolved" if entry else "unsampled"),
            )
            for k, uv in pixels.items():
                row["auto_" + k] = float(unordered(uv[ix : ix + 2], obs[f[ix : ix + 2]]).mean())
                row["read_" + k] = (
                    float(unordered(uv[ix : ix + 1], np.asarray(point).reshape(1, 2, 2))[0])
                    if point
                    else None
                )
                for side, label in enumerate(["l", "r"]):
                    row[k + "_" + label + "x"] = float(uv[ix, side, 0])
                    row[k + "_" + label + "y"] = float(uv[ix, side, 1])
            scores.append(row)
    return sorted(scores, key=lambda row: row["event"])


def swap_decision(xyz, proposal, eligible):
    # No detector score or later revision enters the assignment rule.
    gain = norm(xyz - proposal).mean(1) - norm(xyz[:, ::-1] - proposal).mean(1)
    apart = np.minimum(norm(xyz[:, 0] - xyz[:, 1]), norm(proposal[:, 0] - proposal[:, 1]))
    choice = np.zeros(len(xyz), dtype=bool)
    for span in groups(eligible & (gain > 0.10) & (apart > 0.15)):
        if len(span) >= 3:
            choice[span] = True
    return choice, gain


def identity(p, b, project, nets, device):
    n = len(p.pts)
    fis = np.arange(n)
    st = np.flatnonzero(valid_context(b))
    st = st[st % 5 == 0]
    eligible = np.zeros(n, bool)
    all_x = {m: np.full_like(p.shoe, np.nan, dtype=float) for m in ("world", "pelvis", "net")}
    uv = project(fis, p.shoe, p.shoe[np.maximum(fis - 1, 0)], p.shoe[np.minimum(fis + 1, n - 1)])
    u_net = np.full_like(uv, np.nan)
    # Each core uses a 0.60 s mask, with at least 12 missing frames on either side.
    for off in range(0, len(st), 384):
        sub = st[off : off + 384]
        pred = infer(p, sub, "both_30", nets, device)
        ix = np.repeat(np.arange(len(sub)), 5)
        pos = np.tile(np.arange(13, 18), len(sub))
        target = sub[ix] + interval("both_30")[0] + pos
        require(not eligible[target].any(), "Repeated central frame")
        eligible[target] = True
        for m in all_x:
            all_x[m][target] = pred[m][ix, pos]
        v = pred["net"]
        u_net[target] = project(target, v[ix, pos], v[ix, pos - 1], v[ix, pos + 1])
    obs, sep, seen = visibility(b)
    readable = eligible & seen & (sep > 0.18)
    diff = (norm(uv - obs).mean(1) - norm(uv[:, ::-1] - obs).mean(1)) / b["px_per_m"]
    oppose = readable & (diff > 0.08)
    agree = readable & (diff < -0.08)
    out = dict(
        pts=p.pts,
        shot=p.shot,
        current_uv=uv,
        predicted_uv=u_net,
        rtm_uv=obs,
        eligible=eligible,
        readable=readable,
        oppose=oppose,
        agree=agree,
        rtm_delta_m=diff,
    )
    stats = dict(
        frames=n, eligible=int(eligible.sum()), readable=int(readable.sum()), before=int(oppose.sum())
    )
    for method, v in all_x.items():
        choice, gain = swap_decision(p.shoe, v, eligible)
        out[method + "_swap"] = choice
        out[method + "_gain"] = gain
        after = (oppose & ~choice) | (agree & choice)
        stats[method] = dict(
            proposals=int(choice.sum()),
            runs=len(groups(choice)),
            resolved=int((oppose & choice).sum()),
            introduced=int((agree & choice).sum()),
            undecided=int((choice & ~(agree | oppose)).sum()),
            after=int(after.sum()),
        )
    out["net_position_m"] = all_x["net"]
    known = []
    valid = valid_context(b)
    for lo, hi in p.meta.get("reviewed_left_ankle_right_of_right", []):
        ix = (p.pts >= lo) & (p.pts <= hi)
        require(p.pts[ix][0] == lo and p.pts[ix][-1] == hi, "Missing reviewed exposure")
        correct = uv[:, 0, 0] > uv[:, 1, 0]
        # Exploratory localization control, explicitly supplied with the
        # documented interval. Only compare the projected horizontal order.
        located = {}
        located_gate = {}
        ids = np.flatnonzero(ix)
        start = int((ids[0] + ids[-1] + 1 - LENGTH) // 2)
        pos = ids - start - interval("both_30")[0]
        if 0 <= start < len(valid) and valid[start] and pos.min() > 0 and pos.max() < 29:
            for m, v in infer(p, [start], "both_30", nets, device).items():
                z = project(ids, v[0, pos], v[0, pos - 1], v[0, pos + 1])
                located[m] = int((z[:, 0, 0] > z[:, 1, 0]).sum())
                decision, _ = swap_decision(p.shoe[ids], v[0, pos], np.ones(len(ids), dtype=bool))
                located_gate[m] = int((correct[ids] ^ decision).sum())
        known.append(
            dict(
                pts=[lo, hi],
                frames=int(ix.sum()),
                eligible=int((ix & eligible).sum()),
                located=located,
                located_gate=located_gate,
                before=int(correct[ix].sum()),
                net_positions=int((u_net[ix, 0, 0] > u_net[ix, 1, 0]).sum()),
                **{m: int((correct ^ out[m + "_swap"])[ix].sum()) for m in all_x},
            )
        )
    return out, stats, known


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(trials, folder, store, device):
    manifest = read(trials)
    labels = trials.parent / manifest["anchors"]
    notes = {item["programme"]: item for item in read(labels)["trials"]}
    log = read(folder / "frozen.json")
    train_info = read(folder / "training.json")
    require(
        sha(folder / "direct.pt") == log["model_sha256"]
        and sha(folder / "training.json") == log["training_sha256"],
        "Training files changed",
    )
    for k, v in train_info["modules"].items():
        require(sha(Path(__file__).with_name(k)) == v, "Training module changed")
    checkpoint = torch.load(folder / "direct.pt", map_location=device, weights_only=True)
    model = Encoder(checkpoint["net"]["embed.weight"].shape[1]).to(device)
    decoder = head(8).to(device)
    model.load_state_dict(checkpoint["net"])
    decoder.load_state_dict(checkpoint["head"])
    nets = (model.eval(), decoder.eval())
    begin = time.perf_counter()
    summary = dict(
        model=log["model_sha256"],
        protocol_sha256=sha(trials),
        annotations_sha256=sha(labels),
        evaluator_sha256=sha(Path(__file__)),
        trials={},
    )
    for td in manifest["trials"]:
        name = td["programme"]
        require(
            td["source_sha256"] not in {t["source_sha256"] for t in train_info["programmes"]},
            "Training source in external testing",
        )
        dst = folder / name
        dst.mkdir(exist_ok=True)
        b, reg = load_case(td, trials, store)
        td["camera_sha256"] = read(reg)["camera"]["sha256"]
        proj = Reproject(reg, b)
        ep = episodes(b)
        record = dict(
            label=td["label"],
            seen_in_training=td["seen_in_training"],
            events=len(ep),
            motion=td["motion_sha256"],
            previous=td["previous_sha256"],
        )
        for version in ("motion", "previous"):
            p = programme(td, store, b, version)
            rows = score_returns(p, b, ep, notes[name], proj, nets, device)
            write_rows(dst / (version + "_returns.csv"), rows)
            result, stats, known = identity(p, b, proj, nets, device)
            np.savez_compressed(dst / (version + "_identity.npz"), **result)
            record[version + "_scores"] = dict(
                identity=stats, known=known, closure=td[version + "_closure"]
            )
            print(name, version, len(rows), stats["before"], stats["net"], flush=True)
        summary["trials"][name] = record
        dump(dst / "trial.json", record)
    summary["duration_s"] = time.perf_counter() - begin
    dump(folder / "field.json", summary)


def identity_review(trials, folder, store):
    """Alert-selected source panels with no predicted or detected side labels."""
    import av
    import cv2

    for td in read(trials)["trials"]:
        dst = folder / td["programme"]
        b, reg = load_case(td, trials, store)
        with np.load(dst / "motion_identity.npz") as z:
            require(np.array_equal(b["pts"], z["pts"]), "Stale alert PTS")
            selected = []
            controls = []
            for group in groups(z["net_swap"]):
                for kind, pool in (("oppose", selected), ("agree", controls)):
                    valid = group[z[kind][group]]
                    if valid.size:
                        # One source example per run, strongest detector separation.
                        pool.append(int(valid[np.argmax(np.abs(z["rtm_delta_m"][valid]))]))
                        break
            n = min(5, len(controls))
            selected.extend(controls[k] for k in np.linspace(0, len(controls) - 1, n, dtype=int))
            selected = sorted(selected)
        movie = Path(read(reg)["source"]["path"])
        require(sha(movie) == td["source_sha256"], "Video digest mismatch")
        source = av.open(str(movie))
        stream = source.streams.video[0]
        require(
            (stream.time_base.numerator, stream.time_base.denominator) == (1, 12800), "Bad source time base"
        )
        stream.thread_count = 3
        rows = []
        for i in selected:
            frames = i + np.array([-6, -3, 0, 3, 6])
            pt = b["pts"][frames]
            source.seek(int(pt[0]), stream=stream, any_frame=False, backward=True)
            images = {}
            for fr in source.decode(stream):
                if fr.pts in pt:
                    images[fr.pts] = fr.to_ndarray(format="bgr24")
                if fr.pts >= pt[-1]:
                    break
            require(len(images) == len(pt), "Missing alert image")
            cells = []
            for f, t in zip(frames, pt):
                kps = b["rtm"][f, :17, :2]
                mid = (kps.min(0) + kps.max(0)) / 2
                w = int(np.clip(max(np.ptp(kps, axis=0)) * 1.32, 220, 1080))
                x = int(np.clip(round(mid[0] - w * 0.5), 0, 1920 - w))
                y = int(np.clip(round(mid[1] - w * 0.5), 0, 1080 - w))
                cells.append(
                    cv2.resize(images[t][y : y + w, x : x + w], (204, 204), interpolation=cv2.INTER_AREA)
                )
            rows.append(dict(frame=i, pts=int(pt[2]), image_pts=pt.tolist()))
            row = np.hstack(cells)
            sheet = row if len(rows) == 1 else np.vstack((sheet, row))
        source.close()
        if rows:
            require(
                cv2.imwrite(str(dst / "alert.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96]),
                "Cannot save source panels",
            )
        dump(dst / "alert.json", rows)
        print(td["label"], [r["pts"] for r in rows], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "review", "alerts"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--dist", type=Path)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--low", action="store_true")
    args = parser.parse_args()
    store = AssetStore(Path.cwd())
    root = (store.event / "qa/motion_jepa").resolve()
    folder = (root / args.run).resolve()
    require(
        store.configured and folder.parent == root and not root.is_relative_to(store.project),
        "Invalid output",
    )
    torch.set_num_threads(3)
    device = torch.device("cuda")
    if args.action == "train":
        require(args.cohort and args.dist and args.epochs > 0, "Supply cohort and website root")
        train(args, folder, device)
    elif args.action == "review":
        review(args.trials, folder, store, args.low)
    elif args.action == "alerts":
        identity_review(args.trials, folder, store)
    else:
        evaluate(args.trials, folder, store, device)


if __name__ == "__main__":
    main()
