"""Assemble and deliver a fitted programme review on its exact source clock."""
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
import subprocess

import av

from rinkspace.review.body_storage import (
    BodyReview, Programme, digest, file_lock, live_references, read, rotate, segment_files, source_clock,
)
from rinkspace.review.render import validate_video


def deliver_body_review(scope, pending, movie, *, source_video, pts, time_base, parameter,
                        parameter_sha256, family="body_reprojection", evidence=None, history=None,
                        segments=(), sidecars=(), indexes=()):
    """Install a fully decoded movie, commit evidence, then rotate the programme's media.

    A producer may save additional measurements and import historical receipts.
    New programmes need only their binding, the render and its fitted inputs.
    """
    movie, pending, source, parameter = map(Path, (movie, pending, source_video, parameter))
    managed = scope is not None and scope.managed_output(movie)
    if (pending.parent != movie.parent or pending == movie or movie.suffix.lower() != ".mp4"
            or pending.resolve() != pending or movie.resolve() != movie or not source.is_file()
            or source.resolve() in (pending, movie) or parameter.resolve() in (pending, movie)):
        raise ValueError(f"Invalid body review destination {movie}")
    if managed and not (scope.owns(parameter) or parameter.is_relative_to(scope.public)
                        and parameter.resolve() == parameter):
        raise ValueError(f"Fitted parameter belongs to another programme: {parameter}")
    clock = source_clock(pts, time_base)
    if managed:
        segment_files(scope, movie.parent, segments, sidecars, indexes)
    try:
        validate_video(pending, pts, Fraction(clock[3], clock[4]))
    except RuntimeError as exc:
        raise ValueError(f"Incomplete review or source clock mismatch in {pending}: {exc}") from exc
    review = BodyReview(family, movie, digest(pending), parameter, parameter_sha256, source.resolve(), clock)
    with scope.commit_lock() if managed else nullcontext():
        if digest(parameter) != parameter_sha256:
            raise ValueError("Fitted parameter changed during rendering")
        options, remember = history(review) if managed and history else ({}, None)
        if "older" in options:
            options["older"] = list(options["older"])
        if managed and movie.is_file():
            previous_sha = digest(movie)
            if previous_sha != review.sha256:
                pins = live_references(scope)
                if movie in pins.media or movie.parent in pins.folders:
                    raise ValueError(f"Review destination is in use as a replay or comparison: {movie}")
                index = scope.runtime / "body_review_history.json"
                known = read(index) if index.is_file() else []
                known.extend(r.record() for r in options.get("older", ()))
                if not any(row["movie"] == str(movie) and row["sha256"] == previous_sha for row in known):
                    raise ValueError(f"Existing movie has no matching body-review receipt: {movie}")
        pending.replace(movie)
        if evidence:
            evidence(review)
        if managed:
            rotate(scope, review, segments=segments, sidecars=sidecars, indexes=indexes, **options)
            if remember:
                remember()
    return review


def render_body_review(scope, movie, parts, *, source_video, pts, time_base, raster, parameter,
                       parameter_sha256, family="body_reprojection", source_audio=False,
                       frame_duration_pts=None, evidence=None, history=None, sidecars=()):
    """Join this fit's ordered render shards and automatically retire verified outputs."""
    movie = Path(movie)
    scope.managed_output(movie)
    parts = tuple(map(Path, parts))
    if not parts:
        raise ValueError("A rendered programme must contain at least one shard")
    folder = parts[0].parent
    if (folder.parent != movie.parent or folder.resolve() != folder or
            any(p.parent != folder or p.resolve() != p or not p.is_file() for p in parts)):
        raise ValueError("Render shards must belong to the movie's own run")
    segment_files(scope, movie.parent, parts, sidecars, ("concat.txt",))
    clock = source_clock(pts, time_base)
    index = folder / "concat.txt"
    pending = movie.with_suffix(".pending.mp4")
    if (index.resolve() != index or pending.resolve() != pending or movie.resolve() != movie or
            Path(source_video).resolve() in (movie, pending) or Path(parameter).resolve() in (movie, pending)):
        raise ValueError(f"Invalid body review destination {movie}")
    # Safe concat input uses local shard names and preserves worker ordering.
    if any(not p.stem.replace("_", "").isdigit() or p.suffix != ".mp4" for p in parts):
        raise ValueError("Unexpected render shard name")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "1", "-i", index.name]
    if source_audio:
        base = Fraction(clock[3], clock[4])
        if frame_duration_pts is None or frame_duration_pts <= 0:
            raise ValueError("Expected the duration of the last source exposure")
        start = clock[1] * base
        duration = (clock[2] - clock[1] + frame_duration_pts) * base
        cmd += ["-ss", str(float(start)), "-t", str(float(duration)), "-i", str(source_video),
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    with file_lock(movie.parent / ".body-review-assembly.lock"):
        index.write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="ascii")
        subprocess.run([*cmd, "-c:v", "copy", "-movflags", "+faststart", str(pending)], cwd=folder, check=True)
        with av.open(str(pending)) as media:
            video = media.streams.video[0]
            if (video.width, video.height) != tuple(raster) or len(media.streams.audio) != int(source_audio):
                raise ValueError("Unexpected review raster or audio")
        return deliver_body_review(scope, pending, movie, source_video=source_video, pts=pts, time_base=time_base,
                                   parameter=parameter, parameter_sha256=parameter_sha256, family=family,
                                   evidence=evidence, history=history, segments=parts, sidecars=sidecars,
                                   indexes=("concat.txt",))


def main(argv=None):
    from argparse import ArgumentParser
    import numpy as np
    from .body_clock import time_base

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--programme", required=True, type=Path, help="Project programme binding directory")
    parser.add_argument("--movie", required=True, type=Path)
    parser.add_argument("--parts", required=True, type=Path, nargs="+", help="Render shards in exposure order")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--clock", required=True, type=Path, help="NPZ with source_pts or pts and source time base")
    parser.add_argument("--parameter", required=True, type=Path)
    parser.add_argument("--parameter-sha256", required=True, help="Fitted parameter digest used by the workers")
    parser.add_argument("--raster", required=True, type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--family", default="body_reprojection")
    parser.add_argument("--audio-final-duration-pts", type=int, help="Mux source audio through the final exposure")
    args = parser.parse_args(argv)
    scope = Programme.from_binding(args.programme)
    with np.load(args.clock, allow_pickle=False) as packet:
        pts = packet["source_pts"] if "source_pts" in packet else packet["pts"]
        base = time_base(packet)
    review = render_body_review(scope, args.movie.absolute(), [p.absolute() for p in args.parts],
                               source_video=args.source.absolute(), pts=pts, time_base=base, raster=args.raster,
                               parameter=args.parameter.absolute(), parameter_sha256=args.parameter_sha256,
                               family=args.family, source_audio=args.audio_final_duration_pts is not None,
                               frame_duration_pts=args.audio_final_duration_pts)
    print(review.movie)


if __name__ == "__main__":
    main()
