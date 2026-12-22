"""Native exposure-row adapter for the common SAM2 exposed_lower detector."""

from pathlib import Path
import hashlib, time, json
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from rinkspace.storage import resolve_asset
from calibration.program_tracking.body_tracking import exposed_lower_mask as ex


def boot_luminance_shift(luminance: np.ndarray, mask_mode: np.ndarray, sam_iou: np.ndarray) -> float:
    """Adapt absolute white-boot luminance floor to the broadcast exposure level.

    Returns 0.0 on bright broadcasts (reference L80 P75 >= 240, preserving
    existing Chongqing thresholds bit-for-bit) and shifts down smoothly (capped
    at -55) on dimmer broadcasts while still rejecting dark costumes/boards.
    """
    bright = np.asarray(luminance, dtype=np.float64)[:, :, 1]
    ok = (np.asarray(mask_mode) > 0) & np.isfinite(bright) & (bright > 0.0)
    if not np.any(ok):
        return 0.0
    hi = ok & (np.asarray(sam_iou, dtype=np.float64) >= 0.50)
    sample = bright[hi] if int(hi.sum()) >= 32 else bright[ok]
    ref_b = float(np.percentile(sample, 75))
    return float(np.clip(ref_b - 240.0, -55.0, 0.0))


def measure_exposures(
    track,
    source,
    support,
    frames,
    first_frame,
    dest,
    *,
    stage="all",
    batch=8,
    attire_mode="half_covered_tights",
):
    """Extract both shoes on the native source clock. Use a separate output
    directory per set of prompts. Reuse only checkpoints from those prompts.
    The masks keep the original detector order, prior to reassociation.
    """
    project = Path.cwd()
    dest.mkdir(parents=True, exist_ok=True)
    cache = resolve_asset(project, project / "models/cache/sam2.1-hiera-tiny")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    d = dict(np.load(source))
    raw = frames
    frame = d["frame"]
    n = len(frame)
    idx = frame - first_frame
    for key in ["frame", "pts", "shot"]:
        np.testing.assert_array_equal(d[key], getattr(track, key))
    if idx.min() < 0 or idx.max() >= len(raw) or raw.shape[1:] != (1080, 1920, 3):
        raise ValueError("Source buffer mismatch")
    axis = track.motion_axis()
    d.update(
        weight=track.weight,
        frame_index=idx,
        exposure_frame=track.exposure_frame,
        time_base=np.asarray(track.time_base),
        motion_state=axis.row_to_state,
        motion_state_ns=axis.time_ns,
    )
    sig = dest / "prompts.sha256"
    if sig.exists() and sig.read_text() != sha(source):
        raise ValueError("Stale boot prompts")
    sig.write_text(sha(source))
    cv2.setNumThreads(1)
    X = d["whole"][:, :23].astype("f4")
    ank = X[:, 15:17, :2]
    knee = X[:, 13:15, :2]
    toe = (X[:, 17:23:3, :2] + X[:, 18:23:3, :2]) * 0.5
    heel = X[:, 19:23:3, :2]
    conf = np.stack([X[:, [15 + f, 17 + 3 * f, 18 + 3 * f, 19 + 3 * f], 2].mean(1) for f in (0, 1)], axis=1)
    center = 0.45 * toe + 0.35 * heel + 0.20 * ank
    off = np.clip(np.round(center), [128, 128], [1792, 952]).astype(np.int32) - 128
    box = np.concatenate([off, off + 256], axis=2)

    def read(i, f):
        x, y, u, v = box[i, f]
        return np.ascontiguousarray(raw[idx[i], y:v, x:u])

    def prompt(key):
        i, f = key
        x0 = off[i, f]

        def data(g):
            return dict(
                ankle=ank[i, g] - x0,
                knee=knee[i, g] - x0,
                toe_mid=toe[i, g] - x0,
                heel=heel[i, g] - x0,
                conf=conf[i, g],
            )

        if conf[i, f] < 0.28 or min(X[i, 15 + f, 2], X[i, 13 + f, 2]) < 0.21:
            return None
        crop = read(i, f)
        info = ex.build_foot_prompt_and_barrier(crop, data(f), data(1 - f), attire_mode=attire_mode)
        if info["offscreen"]:
            return None
        return crop, info

    def path(a):
        return dest / "masks" / f"{a:05}_{min(n,a+160):05}.npz"

    def chunk(a):
        b = min(a + 160, n)
        return [(i, f) for i in range(a, b) for f in range(2)]

    def generate():
        import torch
        from transformers import Sam2Model

        torch.set_num_threads(2)
        device = "cuda"
        model, diag = Sam2Model.from_pretrained(str(cache), local_files_only=True, output_loading_info=True)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if diag.get(k):
                print(k, str(diag[k])[:160], flush=True)
        model = model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        pre = json.loads((cache / "preprocessor_config.json").read_text())
        mean = torch.tensor(pre["image_mean"], device=device)[None, :, None, None]
        std = torch.tensor(pre["image_std"], device=device)[None, :, None, None]
        assert pre["size"]["width"] == pre["size"]["height"] == 1024
        (dest / "masks").mkdir(exist_ok=True)
        t0 = time.time()
        pool = ThreadPoolExecutor(6)
        later = ThreadPoolExecutor(3)
        batches = [a for a in range(0, n, 160) if not path(a).exists()]

        def prepare(a):
            return [(k, pool.submit(prompt, k)) for k in chunk(a)]

        nextjobs = prepare(batches[0]) if batches else []
        for m, a in enumerate(batches):
            b = min(n, a + 160)
            K = b - a
            groups = {}
            for (i, f), item in nextjobs:
                data = item.result()
                if data is None:
                    continue
                crop, info = data
                groups.setdefault(len(info["pos_pts"]) + len(info["neg_pts"]), []).append(
                    (i - a, f, crop, info)
                )
            nextjobs = prepare(batches[m + 1]) if m + 1 < len(batches) else []
            masks = np.zeros((K, 2, 256, 32), "u1")
            rawbits = np.zeros_like(masks)
            down = np.zeros((K, 2, 2), "f4")
            ii = np.zeros((K, 2), "f4")
            jobs = []
            active = np.zeros((K, 2), bool)
            with torch.inference_mode():
                for count, rows in groups.items():
                    for start in range(0, len(rows), batch):
                        pack = rows[start : start + batch]
                        pixels = np.ascontiguousarray(np.stack([crop for _, _, crop, _ in pack])[..., ::-1])
                        t = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2)
                        t = torch.nn.functional.interpolate(
                            t.float(), (1024, 1024), mode="bilinear", align_corners=False
                        ).round()
                        t = ((t * pre["rescale_factor"] - mean) / std).to(torch.bfloat16)
                        bxs = (
                            torch.tensor(
                                [[info["ps_w_box"]] for _, _, _, info in pack],
                                device=device,
                                dtype=torch.float32,
                            )
                            * 4
                        )
                        points = (
                            torch.tensor(
                                [[info["pos_pts"] + info["neg_pts"]] for _, _, _, info in pack],
                                device=device,
                                dtype=torch.float32,
                            )
                            * 4
                        )
                        labels = torch.tensor(
                            [
                                [[1] * len(info["pos_pts"]) + [0] * len(info["neg_pts"])]
                                for _, _, _, info in pack
                            ],
                            device=device,
                        )
                        out = model(
                            pixel_values=t,
                            input_boxes=bxs,
                            input_points=points,
                            input_labels=labels,
                            multimask_output=False,
                        )
                        probs = torch.sigmoid(out.pred_masks[:, 0, 0].float().clamp(-12, 12)).cpu().numpy()
                        ious = out.iou_scores.float().cpu().numpy().reshape(-1)
                        for k, (i, f, crop, info) in enumerate(pack):
                            active[i, f] = True
                            ii[i, f] = ious[k]
                            down[i, f] = info["u_down"]
                            rawbits[i, f] = np.packbits(probs[k] > 0.5, axis=-1)
                            jobs.append((i, f, later.submit(ex.refine_exposed_mask, probs[k], info)))
                        del out, probs, t
            for i, f, job in jobs:
                masks[i, f] = np.packbits(job.result(), axis=-1)
            p = path(a)
            tmp = p.with_suffix(".pending.npz")
            np.savez_compressed(
                tmp,
                frame=frame[a:b],
                pts=d["pts"][a:b],
                motion_state=d["motion_state"][a:b],
                crop_boxes=box[a:b],
                masks=masks,
                raw_masks=rawbits,
                down=down,
                active=active,
                iou=ii,
            )
            tmp.replace(p)
            print(
                "sam",
                a,
                b,
                len(jobs),
                np.any(masks, axis=(2, 3)).sum(),
                round(time.time() - t0, 2),
                flush=True,
            )
        pool.shutdown()
        later.shutdown()

    angles = np.arange(16) * np.pi / 8
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    def unit(a):
        return a / np.maximum(norm(a)[..., None], 1e-6)

    def shape(q, *dims):
        return np.full((q, 2, *dims), np.nan, "f4")

    def zeros(q, *dims):
        return np.zeros((q, 2, *dims), "f4")

    def sample(im, p):
        x, y = np.rint(p).astype(int).T
        return im[np.clip(y, 0, 255), np.clip(x, 0, 255)]

    def contour_pixels(c, im, other):
        # Positive and negative normal samples in the original 1080p crop.
        tangent = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        n = unit(tangent[:, ::-1] * [-1.0, 1.0])
        if cv2.contourArea(c.astype("f4"), oriented=True) < 0:
            n *= -1
        pin, pout = sample(im, c + 2 * n).astype("f4"), sample(im, c - 2 * n).astype("f4")
        return norm(pin - pout), sample(other, c) > 0

    def fragment(a):
        t0 = time.time()
        p = path(a)
        g = dict(np.load(p))
        m = np.unpackbits(g["masks"], axis=-1)
        q = len(m)
        sl = slice(a, a + q)
        np.testing.assert_array_equal(g["pts"], d["pts"][sl])
        np.testing.assert_array_equal(g["crop_boxes"], box[sl])
        c64 = shape(q, 64, 2)
        c96 = shape(q, 96, 2)
        white96 = shape(q, 96, 2)
        quality = zeros(q, 9)
        contrast = zeros(q, 64)
        ambig = np.ones((q, 2, 64), bool)
        signal = zeros(q, 16)
        ht = zeros(q, 16)
        wt = zeros(q, 16)
        wh = zeros(q, 16)
        ww = zeros(q, 16)
        sm = np.zeros((q, 2), "u1")
        confm = zeros(q)
        pairs = np.zeros(q, "f4")
        area = zeros(q)
        wc = zeros(q)
        outdir = zeros(q, 2)
        uni = np.full((q, 96, 2), np.nan, "f4")
        uv = np.zeros(q, bool)
        usable = np.zeros_like(ambig)
        down = g["down"]
        iou = g["iou"]
        for j in range(q):
            i = j + a
            sh = norm(ank[i] - knee[i])
            torso = norm(X[i, 5:7, :2].mean(0) - X[i, 11:13, :2].mean(0))
            size = np.clip(np.median([sh[0], sh[1], 0.9 * torso]), 33, 280)
            span_ank = norm(ank[i, 0] - ank[i, 1])
            span_feet = norm(center[i, 0] - center[i, 1])
            oth = []
            for f in [0, 1]:
                oth.append(
                    cv2.warpAffine(
                        m[j, 1 - f],
                        np.column_stack([np.eye(2), off[i, 1 - f] - off[i, f]]).astype("f4"),
                        (256, 256),
                        flags=cv2.INTER_NEAREST,
                    )
                )
            share = int(np.sum(oth[0] & m[j, 0])) / max(1, min(m[j, 0].sum(), m[j, 1].sum()))
            pairs[j] = share
            near = share > 0.1 or min(span_ank, span_feet) < 0.42 * size
            for f in [0, 1]:
                if not g["active"][j, f]:
                    continue
                core = m[j, f].copy()
                other = oth[f]
                # If both feet land on the same silhouette, preserve the raw masks, but
                # admit only the better-supported one and mark the overlap ambiguous.
                if share > 0.45:
                    score = iou[j] + 0.15 * X[i, 15:17, 2]
                    if f != np.argmax(score):
                        continue
                cnt = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                if not cnt:
                    continue
                z = max(cnt, key=cv2.contourArea)
                A = cv2.contourArea(z)
                x, y, w, h = cv2.boundingRect(z)
                if A < 14 or min(w, h) < 3:
                    continue
                area[j, f] = A
                origin = off[i, f]
                im = read(i, f)
                edge = ex.resample_closed_contour(z, 64)
                e = ex.resample_closed_contour(z, 96)
                c64[j, f] = edge + origin
                c96[j, f] = e + origin
                filled = cv2.drawContours(np.zeros_like(core), [z], 0, 1, -1) & core
                pixels = im[filled > 0].astype("f4")
                L = pixels.mean(1)
                C = np.ptp(pixels, axis=1)
                lo = float(np.median(L))
                chrom = float(np.median(C))
                dcen = cv2.pointPolygonTest(z, tuple(map(float, center[i, f] - origin)), True)
                quality[j, f] = [A, w, h, size * 0.43, dcen, cv2.arcLength(z, True), lo, chrom, share]
                other = cv2.dilate(other, np.ones((5, 5), "u1"))
                contrast[j, f], ambig[j, f] = contour_pixels(edge, im, other)
                cont, occ = contour_pixels(e, im, other)
                # The exposed white toe is a partial visual support for the upper only.
                # Require a bright neutral component and measured contrast at its edge.
                ymap = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                white = (
                    (filled > 0) & (ymap >= max(148, np.percentile(L, 82) - 23)) & (np.ptp(im, axis=2) <= 32)
                )
                white = cv2.morphologyEx(white.astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
                cwh = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                if len(cwh):
                    wz = max(cwh, key=cv2.contourArea)
                    wa = cv2.contourArea(wz)
                    wc[j, f] = wa
                    if wa >= max(16, 0.06 * A):
                        ew = ex.resample_closed_contour(wz, 96)
                        white96[j, f] = ew + origin
                mode = 0
                cf = 0
                mid = e.mean(0) + origin
                ratio = A / ((0.52 * size) ** 2)
                idok = (
                    norm(mid - ank[i, f]) < 1.15 * size
                    and norm(mid - ank[i, f]) <= norm(mid - ank[i, 1 - f]) + 6
                )
                visible = x > 1 and y > 1 and x + w < 255 and y + h < 255
                ok = (
                    visible
                    and idok
                    and 0.075 <= ratio <= 2.4
                    and max(w, h) < 1.27 * size + 12
                    and min(w, h) > 0.08 * max(w, h)
                    and A > 0.2 * w * h
                )
                ok = (
                    ok
                    and lo > 93
                    and chrom < min(55, 0.27 * lo + 6)
                    and dcen > -0.38 * size
                    and wc[j, f] >= max(12, 0.033 * A)
                )
                ok = ok and (iou[j, f] > 0.18 or (wc[j, f] >= 0.25 * A and iou[j, f] > 0.02))
                if ok:
                    if near:
                        mode = 2
                        cf = 0.65
                    elif ratio >= 0.26 and w >= 0.22 * size and h >= 0.17 * size:
                        mode = 1
                        cf = np.clip(1 - 0.35 * abs(np.log(ratio)), 0.45, 1.0)
                    else:
                        mode = 3
                        cf = 0.35
                sm[j, f] = mode
                confm[j, f] = cf * np.clip((iou[j, f] + 0.08) / 0.78, 0.15, 1)
                ht[j, f] = np.max(c96[j, f] @ dirs.T, axis=0)
                if mode == 0:
                    continue
                own = unit(mid - center[i, 1 - f])
                outdir[j, f] = own
                dots = dirs @ unit(knee[i, f] - ank[i, f])
                keep = 1 / (1 + np.exp((dots - 0.08) / 0.08))
                if near:
                    keep *= np.clip((dirs @ own - 0.12) / 0.37, 0, 1)
                if mode == 3:
                    keep *= 0
                if share >= 0.45:
                    keep *= 0
                usable[j, f] = (~ambig[j, f]) & (contrast[j, f] >= 5) & (share < 0.45)

                def support(cur, sig, bad):
                    proj = cur @ dirs.T
                    ids = np.argsort(proj, axis=0)[-5:]
                    trusted = np.where(bad[ids], 0.0, sig[ids])
                    return np.clip((np.median(trusted, axis=0) - 3) / 23, 0.0, 1.0)

                sig = support(e, cont, occ)
                signal[j, f] = sig
                wt[j, f] = sig * keep * confm[j, f]
                if np.isfinite(white96[j, f]).all():
                    wh[j, f] = (white96[j, f] @ dirs.T).max(0)
                    cs, co = contour_pixels(ew, im, other)
                    # Do not infer a metal boundary from a brightness isophote. Limit to
                    # near-exterior arcs or physically distinct upper-to-metal transitions.
                    diff = ht[j, f] - wh[j, f]
                    separated = (cw := dirs @ down[j, f]) > 0.3
                    gate = (diff <= 2.5) | ((diff <= 0.35 * size) & separated & (diff >= 4.0))
                    ww[j, f] = (
                        keep
                        * support(ew, cs, co)
                        * gate
                        * confm[j, f]
                        * np.clip(wc[j, f] / (0.2 * A), 0.15, 1)
                    )
            if np.all(sm[j] > 0):
                u = unit(c96[j, 0].mean(0) - c96[j, 1].mean(0))
                outdir[j] = [u, -u]
                both = np.concatenate(c96[j])
                uni[j] = both[::2]
                uv[j] = True
        centers = c96.mean(2)
        span = np.ptp(c96, axis=2).max(2)
        data = dict(
            contour=c64,
            contours_uv=c96,
            quality=quality,
            contrast=contrast,
            ambiguous=ambig,
            usable_points=usable,
            height=ht,
            weight=wt,
            signal=signal,
            upper_height=wh,
            upper_weight=ww,
            upper_contour=white96,
            upper_area=wc,
            centers=centers,
            span=span,
            area=area,
            mask_mode=sm,
            mask_conf=confm,
            mask_outward_dir=outdir,
            pair_overlap=pairs,
            down=down,
            union_uv=uni,
            union_valid=uv,
            sam_iou=iou,
            crop_boxes=g["crop_boxes"],
            active=g["active"],
        )
        out = dest / "fragments" / p.name
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(".pending.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(out)
        print(
            "measured",
            a,
            np.bincount(sm.ravel(), minlength=4),
            int((wt.max(2) > 0).sum()),
            round(time.time() - t0, 1),
            flush=True,
        )

    def combine(name):
        keys = [
            "camera_sha256",
            "source_sha256",
            "time_base",
            "frame",
            "pts",
            "shot",
            "motion_state",
            "motion_state_ns",
            "frame_index",
            "exposure_frame",
        ]
        out = {k: d[k] for k in keys}
        out.update(directions=dirs, layer_weight=d["weight"], obs_sha256=sha(source), kps=X)
        blocks = []
        done = np.zeros(n, bool)
        for a in range(0, n, 160):
            file = dest / "fragments" / path(a).name
            if not file.exists():
                continue
            data = dict(np.load(file))
            done[a : a + len(data["active"])] = True
            for key, v in data.items():
                if key not in out:
                    out[key] = np.zeros((n, *v.shape[1:]), v.dtype)
                out[key][a : a + len(v)] = v
        out["measured_rows"] = done
        for key in ("weight", "upper_weight"):
            print(key, sum(done), int(np.sum(out[key] > 0)), int(np.sum(out[key].max(2) > 0)), flush=True)
        outpath = dest / (name + ".npz")
        tmp = dest / (name + ".pending.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(outpath)

    def luminance(z):
        nrow = len(z["frame"])
        out = np.zeros((nrow, 2, 6), "f4")
        for i, f in zip(*np.where(z["mask_mode"] > 0)):
            e = z["upper_contour"][i, f] - off[i, f]
            if not np.isfinite(e).all():
                continue
            xy = np.rint(e).astype(np.int32)
            lo = np.maximum(0, xy.min(0) - 12)
            hi = np.minimum(256, xy.max(0) + 13)
            x, y = lo
            u, v = hi
            im = read(i, f)[y:v, x:u]
            L = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            mask = cv2.drawContours(np.zeros_like(L), [xy - lo], 0, 1, -1)
            ring = cv2.dilate(mask, np.ones((21, 21), "u1")) - cv2.dilate(mask, np.ones((7, 7), "u1"))
            if not (ring.any() and mask.any()):
                continue
            out[i, f] = [
                *np.percentile(L[mask != 0], [50, 80, 96]),
                *np.percentile(L[ring != 0], [50, 80, 96]),
            ]
        return out

    def verified():
        base = dest / "original_boot_envelopes.npz"
        z = dict(np.load(base))
        assert z["measured_rows"].all()
        p = np.load(support)
        np.testing.assert_array_equal(p["motion_ms"] * 1000000, z["motion_state_ns"])
        state = z["motion_state"]
        sh = np.clip(np.median(norm(ank - knee), 1), 34, 240)
        L = luminance(z)
        c = z["quality"]
        # Gate the foreground by local luminance and visible contrast. White ice in
        # the gap between two legs can have high SAM confidence but no white toe.
        bright = L[:, :, 1]
        delta = bright - L[:, :, 4]
        peak = L[:, :, 2]
        shift = boot_luminance_shift(L, z["mask_mode"], z["sam_iou"])
        visible = (bright >= 191.0 + shift) & (
            (delta >= 2.0) | (bright >= 223.0 + shift) | (peak >= 236.0 + shift)
        )
        region = (c[:, :, 4] < -0.14 * sh[:, None]) & (delta < 5.0) & (bright < 221.0 + shift)
        gate = np.clip((peak - (185.0 + shift)) * 0.032, 0.1, 1.0) * np.clip(
            (np.maximum(delta, (bright - (218.0 + shift)) * 0.85) + 5.0) * 0.084, 0.1, 1.0
        )
        # Do not pull a lifted leg down to its partner if both RTMW feet are on
        # the same foreground skate. Preserve the source masks and exclude labels.
        close = (norm(ank[:, 0] - ank[:, 1]) < 0.23 * sh) & (norm(center[:, 0] - center[:, 1]) < 0.28 * sh)
        sp = (np.char.find(p["element"][state].astype(str), "Sp") >= 0) & (p["confidence"][state] >= 0.8)
        partial = np.repeat((close & sp)[:, None], 2, axis=1)
        severe = (z["pair_overlap"] > 0.45)[:, None]
        reviewed = np.zeros((n, 2), bool)
        # The observed arm of a silhouette can be a thin sliver of the hidden
        # skate. Such rows stay in the record with mode 3 but carry no equality.
        reject = (z["mask_mode"] == 0) | (~visible) | region | partial | severe | reviewed
        z["reject_code"] = (
            np.uint16(z["mask_mode"] == 0)
            + np.uint16(~visible) * 2
            + np.uint16(region) * 4
            + np.uint16(partial) * 8
            + np.uint16(severe) * 16
            + np.uint16(reviewed) * 32
        )
        z["luminance"] = L
        z["luminance_shift"] = np.float32(shift)
        z["attire_mode"] = np.asarray(str(attire_mode))
        z["mask_mode"][reject] = 0
        z["mask_conf"][reject] = 0
        z["mask_conf"] *= gate
        z["usable_points"][reject] = False
        z["union_valid"] &= np.all(~reject, axis=1)
        for name in ["weight", "upper_weight"]:
            w = z[name]
            w[reject] = 0
            w *= gate[:, :, None]
            w[w < 0.035] = 0
            print(name, (w.max(2) > 0).sum(), (w > 0).sum())
        z["support_sha256"] = sha(support)
        z["pretrained_sha256"] = sha(cache / "model.safetensors")
        z["extractor_sha256"] = sha(Path(ex.__file__))
        z["raw_envelopes_sha256"] = sha(base)
        # Distinct rows for each dissolve layer. Camera weighting is external.
        target = dest / "verified.npz"
        tmp = target.with_suffix(".pending.npz")
        np.savez_compressed(tmp, **z)
        tmp.replace(target)
        print(target, sha(target))

    def sides():
        src = dest / "verified.npz"
        z = dict(np.load(src))
        # Support distances are lower bounds when hidden heel/cuff material is absent.
        # An independent empty-background constraint requires a resolved exterior.
        X = z["kps"]
        q = np.stack([X[:, [17, 20], :2], X[:, [18, 21], :2], X[:, [19, 22], :2]], axis=2)
        proj = np.max(q @ dirs.T, axis=2)
        margin = z["height"] - proj
        scale = np.maximum(40, z["quality"][:, :, 3] / 0.43)
        dot_up = unit(knee - ank) @ dirs.T
        spread = np.linalg.norm(heel - toe, axis=-1) / scale
        # Extreme departures from keypoint prompts and merged board lettering
        # have poor foreground evidence. They get no outside pressure.
        L = z["luminance"]
        ratio = z["upper_area"] / np.maximum(1, z["area"])
        confidence = np.clip((z["sam_iou"] - 0.14) / 0.5, 0, 1)
        uncertain = (L[:, :, 4] > 245) & ((L[:, :, 1] - L[:, :, 4]) <= 3)
        tiny = z["quality"][:, :, 4] < -0.20 * scale
        flat = (ratio > 0.49) & (spread > 0.36)
        raw = z["weight"]
        directional = np.clip((margin - 1.0) / (scale[..., None] * 0.045 + 1.0), 0, 1)
        away = np.clip((0.055 - dot_up) / 0.18, 0, 1)
        exterior = directional * away * confidence[..., None]
        exterior[uncertain | tiny] = 0
        exterior[flat] *= 0.22
        cover = raw.copy()
        cover[uncertain] *= 0.1
        cover[tiny] *= 0.25
        upcover = z["upper_weight"].copy()
        upcover[uncertain] *= 0.1
        upcover[tiny] *= 0.25
        empty = cover * exterior
        empty[empty < 0.04] = 0
        target = dest / "sided.npz"
        np.savez_compressed(
            target,
            frame=frame,
            pts=d["pts"],
            verified_sha256=sha(src),
            directions=dirs,
            margin=margin.astype("f4"),
            cover=cover,
            empty=empty.astype("f4"),
            upper_cover=upcover,
        )
        print(
            "coverage",
            int(np.count_nonzero(cover)),
            int(np.count_nonzero(empty)),
            int((empty.max(2) > 0).sum()),
        )
        print(sha(target))

    if stage in ("all", "sam"):
        generate()
    if stage in ("all", "measure"):
        for a in range(0, n, 160):
            if not (dest / "fragments" / path(a).name).exists():
                fragment(a)
        combine("original_boot_envelopes")
        verified()
        sides()
