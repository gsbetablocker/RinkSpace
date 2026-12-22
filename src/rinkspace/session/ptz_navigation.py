"""Native-source navigation using registered views and within-shot optical flow.

These texture correspondences can include the upper arena. They are only
navigation evidence. Material measurements are made separately on the source.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..review.ptz_audit import save_json
from ..review.ptz_inputs import cameras, digest, frames, plan, read, require
from ..review.ptz_pixels import people
from .ptz_experiment import save_arrays


def mask(boxes):
    m = np.full((540, 960), 255, np.uint8)
    for x, y, r, b in boxes:
        cv2.rectangle(m, (int(x/2)-6, int(y/2)-6), (int(r/2)+6, int(b/2)+6), 0, -1)
    return m


def features(y, m):
    kp, d = cv2.SIFT_create(nfeatures=950, contrastThreshold=.022).detectAndCompute(y, m)
    if d is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    return (np.float32([p.pt for p in kp])*2+.5, np.sqrt(d/np.maximum(d.sum(axis=1, keepdims=True), 1)))


def bank(w, workers):
    root = w["out"]/"references"
    root.mkdir(exist_ok=True)
    evidence = [v["classification_witness"] for v in w["scope"]["shots"] if "classification_witness" in v]
    bindings = w["scope"]["rig_bindings"]
    target = w["scope"]["programme_id"]
    require(w["spec"]["mount_seed"] != target, "cannot initialize from the target programme")
    sources = [z for z in plan(w["job"], navigation_target=target) if z["mount"] in bindings and
               z["epoch"] == bindings[z["mount"]]["installation_id"] and z["source_sha256"] != w["source_sha256"]]

    def sample(z):
        k = z["shot"]
        p = root / (z["programme"]+"_"+k+".npz")
        c = cameras(z)[0]
        required = [r["reference_pts"] for r in evidence if
                    r["reference_programme"] == z["programme"] and r["reference_shot"] == k]
        step = round(.86*z["tb"][1]/z["tb"][0]/z["step"])
        want = set(range(0, len(c.pts), step)) | {len(c.pts)-1, len(c.pts)//2}
        want.update(np.where(np.isin(c.pts, required))[0])
        boxes, _ = people(z, c.pts)
        xy, des, pts, offsets = [], [], [], [0]
        for i, (y, _, _), _ in frames(z, c.pts):
            if i not in want:
                continue
            im = cv2.resize(y, (960, 540), interpolation=cv2.INTER_AREA)
            x, d = features(im, mask(w["hud"] + boxes[i]))
            if len(d) < 10:
                continue
            xy.append(x)
            des.append(d)
            pts.append(c.pts[i])
            offsets.append(offsets[-1]+len(x))
        require(len(xy), p)
        save_arrays(p, xy=np.concatenate(xy), desc=np.concatenate(des), pts=pts, offsets=offsets,
                    rig=c.rig, ctrl=c.ctrl, first=c.first, dt=c.dt, clock=c.pts, times=c.time)
        print("views", p.stem, len(pts), flush=True)
        return dict(path=p.name, sha256=digest(p), programme=z["programme"], shot=k, mount=z["mount"],
                    epoch=z["epoch"], camera_sha256=z["camera_sha256"], source_sha256=z["source_sha256"],
                    mask_sha256=z["mask_sha256"], count=len(pts))

    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(sample, sources))
    save_json(root/"index.json", dict(views=result, hud=w["hud"], job_sha256=digest(w["job"])))
    print("bank", len(result), sum(z["count"] for z in result), flush=True)


def restore_matches(w, tag):
    """Reuse validated detections and feature matches only. Never reuse the target camera."""
    import shutil
    from .. import ptz_storage
    from ..review.ptz_inputs import checked
    root = w["out"]
    old = root.with_name(tag).resolve()
    require(old.parent == root.parent and old != root and old.is_dir(), "invalid navigation source")
    index = old/"references"/"index.json"
    db = read(index)
    require(db["hud"] == w["hud"] and db["job_sha256"] == digest(w["job"]), "bank policy")
    files = [index, old/"people.npz"]
    for entry in db["views"]:
        require(entry["programme"] != w["scope"]["programme_id"] and
                entry["source_sha256"] != w["source_sha256"], "self reference")
        path = checked(entry, index.parent)
        require(path.parent == index.parent, "foreign navigation view")
        files.append(path)
    mask = digest(old/"people.npz")
    with np.load(old/"people.npz") as z:
        require(str(z["source_sha256"]) == w["source_sha256"] and
                str(z["model_sha256"]) == w["spec"]["person_weights"]["sha256"] and
                np.array_equal(z["pts"],np.concatenate([s["pts"] for s in w["shots"].values()])), "mask inputs")
    for k, shot in w["shots"].items():
        track, matches = old/(k+"_track.npz"), old/(k+"_matches.npz")
        with np.load(track) as z, np.load(matches) as m:
            require(str(z["source_sha256"]) == w["source_sha256"] and str(z["mask_sha256"]) == mask and
                    np.array_equal(shot["pts"],z["pts"]) and str(m["track_sha256"]) == digest(track)
                    and str(m["bank_sha256"]) == digest(index), "changed matches")
        files.extend([track, matches])
    (root/"references").mkdir(exist_ok=True)
    for src in files:
        dest = root/src.relative_to(old)
        if not dest.exists():
            with ptz_storage.staging(dest) as tmp:
                mode = ptz_storage.link_or_copy(src, tmp, replace=True, verify=True)
                if mode != "hardlink":
                    require(digest(tmp) == digest(src), "changed navigation cache")
                ptz_storage.publish(tmp, dest, replace=False)
        require(digest(dest) == digest(src), "navigation output occupied")
    print("navigation inputs", tag, len(files), flush=True)


def navigate(w, args):
    if getattr(args, "from_navigation", None):
        from .ptz_resection import resect
        resect(w, args)
        return 0
    if args.stage in ("all", "bank"):
        bank(w, args.workers)
    if args.stage in ("all", "track"):
        track_all(w, args)
    if args.stage in ("all", "match"):
        match(w, args)
    if args.stage in ("all", "seed"):
        from .ptz_resection import resect
        resect(w, args)
    return 0


def track_pair(a, b, ma, mb):
    p = cv2.goodFeaturesToTrack(a, 220, .0015, 18, mask=ma, blockSize=5)
    empty = np.empty((0, 7), np.float32)
    if p is None:
        return empty
    opts = dict(winSize=(19, 19), maxLevel=3, criteria=(3, 20, .015))
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    fb = np.linalg.norm(back[:, 0]-p[:, 0], axis=1)*2
    u, v = np.round(q[:, 0]).astype(int).T
    use = ((fb < 1.2) & (err[:, 0] < 16) & ok.ravel().astype(bool) & rev.ravel().astype(bool) &
           (u > 7) & (u < 952) & (v > 7) & (v < 532) & (mb[v.clip(0, 539), u.clip(0, 959)] > 0))
    p, q = p[use, 0]*2+.5, q[use, 0]*2+.5
    if len(p) < 3:
        return empty
    _, keep = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=3., maxIters=300)
    if keep is None:
        return empty
    return np.c_[p, q, fb[use], err[use, 0], keep.ravel()]


def tracks(w, k):
    t = w["shots"][k]["pts"]
    boxes, stamp = people(w, t)
    require(np.array_equal(t, stamp), k + " missing exact mask PTS")
    flow, offsets = [], [0]
    xy, desc, ids, slices = [], [], [], [0]
    wanted = np.arange(len(t)) % 9 == 0
    wanted[[-1, 0]] = True
    for r in w["scope"]["shots"]:
        if r["id"] == k and "classification_witness" in r:
            wanted |= t == r["classification_witness"]["target_pts"]
    for i, (y, _, _), _ in frames(w, t):
        im = cv2.resize(y, (960, 540), interpolation=cv2.INTER_AREA)
        m = mask(w["hud"]+boxes[i])
        if i:
            pairs = track_pair(prev, im, last, m)
            flow.append(pairs)
            offsets.append(offsets[-1]+len(pairs))
        if wanted[i]:
            x, d = features(im, m)
            ids.append(i)
            slices.append(slices[-1]+len(d))
            xy.append(x)
            desc.append(d)
        prev, last = im, m
    save_arrays(w["out"]/(k+"_track.npz"), pts=t, flow=np.concatenate(flow), offsets=offsets, idx=ids,
                xy=np.concatenate(xy), desc=np.concatenate(desc), slices=slices,
                source_sha256=w["source_sha256"], mask_sha256=digest(w["mask"]))
    print("tracked", k, len(t), "under 10", np.sum(np.diff(offsets) < 10), flush=True)


def track_all(w, args):
    with np.load(w["mask"]) as z:
        require(str(z["source_sha256"]) == w["source_sha256"] and
                str(z["model_sha256"]) == w["spec"]["person_weights"]["sha256"], "mask binding")
    selected = [args.shot] if args.shot else list(w["shots"])
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda k: tracks(w, k), sorted(selected, key=lambda k: -len(w["shots"][k]["pts"]))))


def load_bank(w, mount):
    from ..review.ptz_inputs import Camera, checked
    root = w["out"]/"references"
    db = read(root/"index.json")
    require(db["hud"] == w["hud"] and db["job_sha256"] == digest(w["job"]), "bank config")
    views = []
    rig = None
    for j, r in enumerate(db["views"]):
        if r["mount"] != mount:
            continue
        require(r["programme"] != w["scope"]["programme_id"] and
                r["source_sha256"] != w["source_sha256"], "target in navigation bank")
        require(r["epoch"] == w["scope"]["rig_bindings"][mount]["installation_id"], "mount epoch")
        with np.load(checked(r, root)) as z:
            cam = Camera(z["clock"], z["rig"], z["ctrl"], z["times"], float(z["first"]), float(z["dt"]))
            if r["programme"] == w["spec"]["mount_seed"]:
                if rig is not None:
                    require(np.array_equal(rig, cam.rig), "seed mount differs between shots")
                rig = cam.rig
            xy, desc, offsets = z["xy"], z["desc"], z["offsets"]
            for p, a, b in zip(z["pts"], offsets, offsets[1:]):
                views.append((xy[a:b], desc[a:b], cam, np.searchsorted(cam.pts, p), j))
    require(rig is not None, "no shared seed for "+mount)
    return views, rig


def candidates(views, rows, workers):
    # Nearest-neighbour votes nominate references. Verify each with fresh
    # within-image ratio tests, unique matches and a spatial consensus.
    cv2.setRNGSeed(31)
    index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=3), dict(checks=40))
    index.add([v[1] for v in views])
    index.train()

    def find(pair):
        x, d = pair
        if len(d) < 10:
            return []
        votes = [m.imgIdx for row in index.knnMatch(d, k=4) for m in row if m.distance < .62]
        rank = np.bincount(votes, minlength=len(views))
        results = []
        for r in np.argsort(-rank)[:10]:
            if rank[r] < 5:
                break
            z, dt = views[r][:2]
            mm = [(m.distance, m.trainIdx, m.queryIdx) for m, n in
                  cv2.BFMatcher().knnMatch(d, dt, k=2) if m.distance < n.distance*.78]
            uniq = {a:b for _, a, b in sorted(mm, reverse=True)}
            if len(uniq) < 8:
                continue
            dest, src = x[list(uniq.values())], z[list(uniq)]
            affine, keep = cv2.estimateAffinePartial2D(src, dest, ransacReprojThreshold=9., maxIters=500)
            if affine is None or affine[0, 0] <= 0 or abs(affine[1, 0]) > .2*affine[0, 0]:
                continue
            keep = keep.ravel().astype(bool)
            if keep.sum() < 8 or max(np.ptp(dest[keep], axis=0)) < 105:
                continue
            cells = np.unique((dest[keep]//[160, 135]).astype(int), axis=0)
            if len(cells) >= 3:
                results.append((keep.sum()*len(cells)**.4, r, src[keep], dest[keep], affine))
        return sorted(results, key=lambda v: -v[0])[:4]

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(find, rows))


def match(w, args):
    for mount in sorted({s["mount"] for k, s in w["shots"].items() if not args.shot or args.shot == k}):
        views, rig = load_bank(w, mount)
        for k, s in w["shots"].items():
            if s["mount"] != mount or (args.shot and args.shot != k):
                continue
            file = w["out"]/(k+"_track.npz")
            with np.load(file) as z:
                xy, des, offsets, ids = z["xy"], z["desc"], z["slices"], z["idx"]
                require(np.array_equal(z["pts"], s["pts"]) and str(z["source_sha256"]) == w["source_sha256"],
                        "track clock")
            found = candidates(views, [(xy[a:b], des[a:b]) for a, b in zip(offsets, offsets[1:])], args.workers)
            rows, pairs = [], []
            for i, matches in zip(ids, found):
                for score, ref, src, dest, affine in matches:
                    rows.append([i, ref, score, len(src), *affine.ravel()])
                    pairs.append(np.c_[src, dest])
            require(len(rows), k+" no cross-programme matches")
            save_arrays(w["out"]/(k+"_matches.npz"), rows=np.array(rows), pairs=np.concatenate(pairs),
                        track_sha256=digest(file), bank_sha256=digest(w["out"]/"references"/"index.json"))
            print("anchored", k, sum(map(bool, found)), "/", len(ids), "queries", len(rows), flush=True)
