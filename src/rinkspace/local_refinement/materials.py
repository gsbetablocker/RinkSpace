"""Independent image evidence for material and side hypotheses."""

from pathlib import Path

import numpy as np

from rinkspace.io import sha256
from rinkspace.frame_cache import iter_video_frames
from .contracts import require
from .ledger import Writer, read


def profile(img, uv, radius):
    """Luminance samples on signed normals. Do not infer material from intensity."""
    import cv2

    u = np.asarray(uv, float)
    require(u.shape in ((1, 2), (2, 2)) and np.isfinite(u).all(), "bad segment")
    length = np.linalg.norm(u[-1] - u[0])
    if not length:
        return None
    delta = u[-1] - u[0]
    normal = np.array([-delta[1], delta[0]]) / length
    offsets = np.arange(-radius, radius + 1)
    xy = np.linspace(u[0], u[-1], int(np.ceil(length)) + 1)[None, :, :] + offsets[:, None, None] * normal
    valid = ((xy >= 0) & (xy < [img.shape[1] - 1, img.shape[0] - 1])).all(axis=2)
    gray = cv2.remap(img, xy.astype(np.float32), None, cv2.INTER_LINEAR)
    return dict(
        normal=normal.tolist(),
        offset=offsets.tolist(),
        valid_px=valid.sum(axis=1).tolist(),
        median=[float(np.median(r[m])) if m.any() else None for r, m in zip(gray, valid)],
    )


def resolve(rows, decisions, minimum):
    from calibration.program_tracking.body_tracking.local_refinement_candidates import association_only

    images = {x["crop"]["sha256"] for x in rows}
    raw = {d["id"]: row for row in rows for d in row["raw"]}
    require(len(raw) == sum(len(r["raw"]) for r in rows), "duplicate detection")
    grouped = {}
    for choice in decisions:
        row = raw[choice["raw_id"]]
        require(
            row["crop"]["sha256"] in choice["source_ids"] and set(choice["source_ids"]) <= images,
            "unbound source image",
        )
        grouped.setdefault(row["pts"], []).append(choice)
    return [
        dict(pts=row["pts"], **association_only(row["raw"], [grouped.get(row["pts"], [])], minimum)[0])
        for row in rows
    ]


def collect(path, out):
    import cv2

    req = read(path)
    writer = Writer(out, req["storage"])
    refs = req["assets"]
    for ref in refs:
        require(sha256(Path(ref["path"])) == ref["sha256"], "material input changed")
    prior = req.get("previous")
    if prior:
        require(prior in refs, "unbound predecessor")
        data = read(Path(prior["path"]))
        rows = data["frames"]
        for row in rows:
            asset = row["crop"]
            file = (writer.root / asset["path"]).resolve()
            require(file.parent == writer.root and sha256(file) == asset["sha256"], "image changed")
        source = data["source"]
        revision = data["revision"] + 1
    else:
        from rinkspace.exposure_camera import ExposureCamera

        source = req["source"]
        require(source in refs and req["camera"] in refs, "missing image binding")
        t = ExposureCamera.load(Path(req["camera"]["path"]))
        require(req["track"] in refs, "unbound track")
        with np.load(req["track"]["path"], allow_pickle=False) as track:
            require(
                str(track["source_sha256"]) == source["sha256"]
                and str(track["camera_sha256"]) == req["camera"]["sha256"],
                "wrong original",
            )
        rows = []
        revision = 1
        radius = req["radius_px"]
        require(type(radius) == int and radius > 0, "profile radius")
        seen = set()
        for group in req["groups"]:
            by_pts = {r["pts"]: r for r in group}
            require(len(by_pts) == len(group) and not seen.intersection(by_pts), "duplicate PTS")
            for pts, frame in iter_video_frames(
                Path(source["path"]), pts_filter=by_pts, pixel_format="bgr24", thread_count=2
            ):
                r = by_pts[pts]
                require(np.any((t.frame == r["frame"]) & (t.pts == pts)) and pts not in seen, "image clock")
                seen.add(pts)
                x, y, a, b = r["box"]
                require(
                    0 <= x < a <= frame.shape[1] and 0 <= y < b <= frame.shape[0], "crop outside original"
                )
                crop = frame[y:b, x:a]
                ok, content = cv2.imencode(".png", crop)
                require(ok, "PNG encoder")
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                profiles = {d["id"]: profile(gray, np.asarray(d["uv"]) - [x, y], radius) for d in r["raw"]}
                rows.append(
                    dict(r, profiles=profiles, crop=writer.binary("Original", content.tobytes(), ".png"))
                )
            require(seen.issuperset(by_pts), "missing raw PTS")
    require(rows, "empty material series")
    associations = resolve(rows, req.get("choices", []), req["min_axis_px"])
    index = writer.put(
        "Materials",
        dict(
            revision=revision,
            previous=prior,
            source=source,
            request_sha256=sha256(path),
            frames=rows,
            association_only=associations,
            affects_fit=False,
        ),
    )
    return dict(index=index, frames=len(rows), decisions=len(req.get("choices", [])))
