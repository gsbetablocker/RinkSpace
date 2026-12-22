"""Read this programme's historical render receipts for the shared body-fit delivery."""
import json
from contextlib import nullcontext
from pathlib import Path
import re

from rinkspace.review.body_storage import BodyReview, Programme, digest, file_lock, inside, read, rotate, source_clock


PUBLIC = Path(__file__).resolve().parents[2] / "fit_v11"
REGISTRATIONS = ("visible_parts_1121.json", "whole_pose_1122.json", "body_refit_1130.json", "body_motion_pass_1130.json")
NATIVE = "native_nodes.mp4"
JOINT = "whole_programme_reprojection.mp4"
FIELD = "Okada_body_reprojection.mp4"


def check_video(path, source_pts):
    import av
    import numpy as np
    with av.open(str(path)) as media:
        times = [float(frame.pts * frame.time_base) for frame in media.decode(video=0)]
    if len(times) != len(source_pts) or not times:
        raise ValueError(f"Incomplete review movie {path}")
    np.testing.assert_allclose(times, (source_pts - source_pts[0]) / 12800, rtol=0, atol=1e-8)


def _reviews(programme, family, previous=()):
    work = programme / "joint_motion_1121"
    if family == NATIVE:
        receipts = work.rglob("video.json")
    elif family == JOINT:
        receipts = work.glob("whole_video*.json")
    else:
        # Earlier field-overlay producers used the body_* model directories.
        receipts = set(programme.glob("body_*/**/video.json"))
        receipts.update(folder / "video.json" for folder in previous if inside(folder, programme))
    for path in receipts:
        if not inside(path, programme) or not path.is_file():
            continue
        try:
            info = read(path)
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(info, dict) or not isinstance(info.get("path"), str):
            continue
        movie = Path(info.get("path", ""))
        if movie.name != family or not inside(movie, programme):
            continue
        folder = movie.parent
        if family == JOINT:
            expected = "whole_video.json" if folder.name == "delivery" else f"whole_video_{folder.name}.json"
            if folder.parent != work or path != work / expected:
                continue
        elif folder != path.parent:
            continue
        yield movie, info


def _source_clock(info):
    import numpy as np
    pts = info.get("source_pts")
    if isinstance(pts, list) and pts and info.get("frames"):
        count, first, last = info["frames"], pts[0], pts[-1]
        if len(pts) == count:
            return source_clock(pts, info.get("time_base", (1, 12800)))
    elif all(isinstance(info.get(k), (int, float)) for k in ("exposures", "source_first_s", "source_last_s")):
        count, first, last = info["exposures"], round(info["source_first_s"] * 12800), round(info["source_last_s"] * 12800)
    else:
        return None
    # These legacy producers verified every native 50 Hz exposure at 1/12800.
    if count > 0 and last - first == (count - 1) * 256:
        return source_clock(np.arange(first, last + 1, 256), (1, 12800))


def _original(folder, info):
    source = info.get("source_video")
    if not source and (folder / "viewer3d.json").is_file():
        source = read(folder / "viewer3d.json").get("source_video")
    return Path(source).resolve() if source else None


def _review_media(movie, info):
    sha = info.get("video_sha256", info.get("sha256"))
    yield movie, sha
    if movie.name == JOINT:
        for name, expected in info.get("excerpt_sha256", {}).items():
            path = movie.parent / name
            if re.fullmatch(r"(?:3F|3T|2A|3Lz|glide|support_spin)_reprojection\.mp4", name) and inside(path, movie.parent):
                yield path, expected
    if movie.name == NATIVE:
        record = movie.parent / "crossing_videos.json"
        if record.exists():
            excerpts = read(record)
            if excerpts["parent_video_sha256"] == sha:
                for clip in excerpts["clips"]:
                    path = Path(clip["path"])
                    if (path.parent == movie.parent and inside(path, movie.parent) and
                            re.fullmatch(r"(?:overlap_47|overlap_187|left_glide_52|opening_right|turned_right|"
                                         r"free_blade_73|grip_90|landing_118|cross_132|turn_138)\.mp4", path.name)):
                        yield path, clip["sha256"]


def _scope(programme, data, public):
    scope = Programme.from_binding(public.parent, data=data)
    if scope.runtime != programme:
        raise ValueError(f"Runtime does not match programme binding {public.parent}")
    return scope


def _registrations(public):
    return [public / name for name in REGISTRATIONS if (public / name).is_file()]


def programme_scope():
    from joint_evidence import PROGRAM, DATA
    return _scope(PROGRAM, DATA, PUBLIC)


def _review(movie, info):
    original = _original(movie.parent, info)
    clock = _source_clock(info)
    if not original or not clock:
        return None
    (_, sha), *excerpts = _review_media(movie, info)
    return BodyReview(movie.name, movie, sha, movie.parent / "candidate.npz",
                      info.get("model_sha256", info.get("candidate")), original, clock, tuple(excerpts), info.get("source_sha256"))


def _legacy_history(scope, movie, public):
    index = scope.runtime / "latest_body_reviews.json"
    pending = index.with_suffix(".pending.json")
    if not all(scope.owns(p) for p in (index, pending)):
        raise ValueError("Redirected legacy review index")
    latest = read(index) if index.exists() else {}
    previous = list(map(Path, latest.values()))
    older = (_review(path, info) for path, info in _reviews(scope.runtime, movie.name, previous))
    active = [Path(folder) for family, folder in latest.items() if family != movie.name]
    options = dict(older=(r for r in older if r), active=active, registrations=_registrations(public))
    def remember():
        latest[movie.name] = str(movie.parent)
        pending.write_text(json.dumps(latest, indent=2), encoding="utf8")
        pending.replace(index)
    return options, remember


def native_history(review):
    return _legacy_history(programme_scope(), review.movie, PUBLIC)


def obsolete(programme, data, receipt, *, public=None, apply=False, **parts):
    public = public or PUBLIC
    scope = _scope(programme, data, public)
    movie = Path(receipt["path"])
    if movie.name not in (NATIVE, JOINT, FIELD) or not scope.owns(movie):
        raise ValueError(f"Unexpected programme film {movie}")
    current = _review(movie, receipt)
    if current is None:
        return []
    options, remember = _legacy_history(scope, movie, public)
    retired = rotate(scope, current, apply=apply, **options, **parts)
    if apply:
        remember()
    return retired


def review_commit(folder):
    scope = programme_scope()
    return scope.commit_lock() if scope.managed_output(folder) else nullcontext()


def after_movie(folder, receipt, **parts):
    from joint_evidence import PROGRAM, DATA
    if not _scope(PROGRAM, DATA, PUBLIC).owns(folder):
        return
    if Path(receipt["path"]).parent != folder:
        raise ValueError(f"Receipt does not belong to {folder}")
    for path in obsolete(PROGRAM, DATA, receipt, apply=True, **parts):
        print("Retired verified review artifact", path, flush=True)


def after_blade_movies(folder, pair):
    """Both halves must have committed before either previous review can be retired."""
    from joint_evidence import PROGRAM, DATA, WORK
    scope = _scope(PROGRAM, DATA, PUBLIC)
    if not scope.owns(folder) or not inside(folder, WORK):
        return

    def blade(base, items, side):
        item = items[side]
        movie = base / (side + "_blade.mp4")
        source = _original(base, {})
        if item["path"] != str(movie) or not source:
            return None
        return BodyReview(movie.name, movie, item["sha256"], base / "candidate.npz",
                          item["candidate"], source, (item["frames"], *item["source_seconds"]), source_sha256=item.get("source_sha256"))

    pair_reviews = [blade(folder, pair, side) for side in ("left", "right")]
    if any(not r or digest(r.movie) != r.sha256 or digest(r.parameter) != r.parameter_sha256
           for r in pair_reviews):
        raise ValueError(f"Changed blade movie in {folder}")
    index = PROGRAM / "latest_body_reviews.json"
    active = list(map(Path, read(index).values())) if index.exists() else []
    previous = [(f.parent, read(f)) for f in WORK.rglob("blade_movies.json") if scope.owns(f)]
    for side, current in zip(("left", "right"), pair_reviews):
        older = (blade(base, items, side) for base, items in previous if side in items)
        for path in rotate(scope, current, older=(r for r in older if r), active=active,
                           registrations=_registrations(PUBLIC)):
            print("Retired superseded blade artifact", path, flush=True)
