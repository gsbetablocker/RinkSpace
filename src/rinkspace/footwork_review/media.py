"""Bounded one-packet media I/O. Frames never accumulate in an uncompressed archive."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from fractions import Fraction
import re
from shutil import rmtree

import av
import cv2
import numpy as np

from rinkspace.frame_cache import iter_video_frames
from .source import digest, file_hash, require, write


def plan(doc):
    clock = Fraction(*doc["time_base"])
    frames = doc["frames"]
    pts = [f[0] for f in frames]
    require(pts and all(a < b for a, b in zip(pts, pts[1:])), "Unordered native clock")
    cuts = [i for i in range(1, len(pts)) if frames[i][1] != frames[i-1][1]]
    segments = []
    start = pts[0]
    while True:
        a = bisect_left(pts, start)
        b = bisect_left(pts, start + 4 / clock)
        require(a < b, "Native timeline contains an empty segment")
        marks = {a, b - 1}
        for cut in cuts:
            if a <= cut < b:
                marks.add(cut)
                if a < cut:
                    marks.add(cut - 1)
        next_sample = pts[a]
        for j in range(a, b):
            if pts[j] >= next_sample:
                marks.add(j)
                next_sample += Fraction(3, 25) / clock
        segments.append(dict(id=len(segments) + 1, start_pts=pts[a], end_pts=pts[b] if b < len(pts) else pts[-1]+1,
                             pts=pts[a:b], timeline_pts=[pts[j] for j in sorted(marks)]))
        if b == len(pts):
            break
        start += 3 / clock
    union = {p for s in segments for p in s["pts"]}
    require(union == set(pts), "Blind plan misses exposures")
    return dict(time_base=doc["time_base"], frame_count=len(pts), exposure_count=sum(f[2] for f in frames),
                layers=[[f[0], f[2]] for f in frames if f[2] > 1],
                cuts=[pts[i] for i in cuts], segments=segments)


def clean(base, name=None):
    """Only delete a packet created by this module, never siblings or user files."""
    if not base.exists():
        return
    require(not base.is_symlink() and base.resolve() == base.absolute(), "Redirected packet root")
    for path in ([base / name] if name else list(base.iterdir())):
        if not path.exists():
            continue
        require(re.fullmatch(r"(blind|detail)-[0-9]+", path.name)
                and path.resolve().parent == base.resolve() and path.resolve() == path.absolute()
                and (path / ".packet").is_file(), "Not a managed review packet")
        rmtree(path)
    # Neighboring shards can open or release another packet at this instant.
    try:
        base.rmdir()
    except FileNotFoundError:
        pass
    except OSError as exc:
        import errno
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def prepare(base, name):
    require(re.fullmatch(r"(blind|detail)-[0-9]+", name) and base.resolve() == base.absolute(),
            "Invalid packet location")
    clean(base, name)
    path = base / name
    path.mkdir(parents=True)
    (path / ".packet").touch()
    return path


def fit(frame, size, box=None):
    """Pad a full-body/boot crop rather than stretch it or discard truncated feet."""
    w, h = size
    if box:
        x, y, r, b = box
        height, width = frame.shape[:2]
        cx, cy = (x + r) / 2, (y + b) / 2
        s = max((r-x)/w, (b-y)/h, 0.3)
        dx, dy = min(width, int(w*s)), min(height, int(h*s))
        x, y = min(max(0, round(cx - dx/2)), width-dx), min(max(0, round(cy - dy/2)), height-dy)
        frame = frame[y:y+dy, x:x+dx]
    height, width = frame.shape[:2]
    s = min(w/width, h/height)
    iw, ih = max(1, round(s*width)), max(1, round(s*height))
    canvas = np.zeros((h, w, 3), np.uint8)
    x, y = (w-iw)//2, (h-ih)//2
    canvas[y:y+ih, x:x+iw] = cv2.resize(frame, (iw, ih), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return canvas


class Sheets:
    """One contact sheet in memory at a time. The PTS map lives outside the pixels."""
    def __init__(self, path, name, columns, rows):
        self.path, self.name, self.columns, self.rows = path, name, columns, rows
        self.index, self.times = [], []

    def add(self, pts, image):
        height, width = image.shape[:2]
        if not self.times:
            self.canvas = np.zeros((self.rows * height, self.columns * width, 3), np.uint8)
        j, i = divmod(len(self.times), self.columns)
        self.canvas[j*height:(j+1)*height, i*width:(i+1)*width] = image
        self.times.append(pts)
        if len(self.times) == self.columns * self.rows:
            self.flush()

    def flush(self):
        if self.times:
            filename = f"{self.name}-{len(self.index)+1:03d}.jpg"
            ok, encoded = cv2.imencode(".jpg", self.canvas, [cv2.IMWRITE_JPEG_QUALITY, 91])
            require(ok, "Could not encode contact sheet")
            (self.path / filename).write_bytes(encoded.tobytes())
            self.index.append(dict(file=filename, columns=self.columns, pts=self.times))
            self.times = []


def frames_for(doc, ticks):
    require(ticks, "Empty slice")
    frames = iter_video_frames(doc["source"], start_pts=ticks[0], end_pts=ticks[-1],
                               pixel_format="bgr24", thread_count=2)
    count = 0
    for i, (pts, image) in enumerate(frames):
        require(i < len(ticks) and pts == ticks[i], f"Unexpected or missing source exposure near {pts}")
        count += 1
        yield pts, image
    require(count == len(ticks), "Early end of source")


def blind(doc, segment, path):
    """Write a silent, normal-speed, no-overlay segment and sampled contact sheet."""
    time_base = Fraction(*doc["time_base"])
    ticks = segment["pts"]
    selected = set(segment["timeline_pts"])
    geometry = {f[0]: f for f in doc["frames"]}
    sheets = Sheets(path, "timeline", 7, 5)
    target = path / "original.mp4"
    rate = Fraction(1, 1) / (time_base * int(np.median(np.diff(ticks)))) if len(ticks) > 1 else 25
    with av.open(str(target), "w", options={"video_track_timescale": str(time_base.denominator)}) as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 960, 540, "yuv420p"
        stream.codec_context.time_base = stream.time_base = time_base
        stream.codec_context.thread_count = 2
        stream.options = {"preset": "veryfast", "crf": "20", "bf": "0"}
        for pts, image in frames_for(doc, ticks):
            if pts in selected:
                sheets.add(pts, fit(image, (192, 256), geometry[pts][3]))
            frame = av.VideoFrame.from_ndarray(fit(image, (960, 540)), format="bgr24")
            frame.pts, frame.time_base = pts - ticks[0], time_base
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    sheets.flush()
    with av.open(str(target)) as movie:
        video = movie.streams.video[0]
        actual = [p.pts * video.time_base for p in movie.demux(video) if p.pts is not None]
        require(actual == [(p-ticks[0])*time_base for p in ticks], "Transcode changed exposure timing")
    require([p for page in sheets.index for p in page["pts"]] == segment["timeline_pts"], "Incomplete timeline")
    return dict(**segment, time_base=doc["time_base"], video=target.name, pages=sheets.index,
                count=len(ticks), missing_pts=[])


def selection(pts, time_base, item, *, full_sheet=False):
    """One definition of exact frame membership for planning, encoding and verification."""
    a, b = (bisect_left(pts, item[k]) for k in ("start_pts", "end_pts"))
    window = pts[a:b]
    require(window and item["id"] in window, "Empty or misplaced detail window")
    if full_sheet:
        return window, window
    radius = Fraction(6, 25) / Fraction(*time_base)
    keys = item["key_pts"]
    require(keys and set(keys).issubset(window), "Key outside detail window")
    # Round neither endpoint to a nominal FPS. Both ±0.24 s limits are inclusive.
    selected = set()
    for key in keys:
        selected.update(pts[bisect_left(pts, key-radius):bisect_right(pts, key+radius)])
    if item.get("rotation"):
        lo, hi = item.get("motion_pts", (item["start_pts"], item["end_pts"]))
        require(item["start_pts"] <= lo < hi <= item["end_pts"], "Truncated rotation")
        selected.update(pts[bisect_left(pts, lo):bisect_left(pts, hi)])
    return window, [p for p in window if p in selected]


class PairVideo:
    """Write one silent stream with one encoded sample per native exposure."""
    def __init__(self, stack, target, ticks, clock, factor):
        self.target, self.clock, self.factor = target, clock, factor
        self.ticks = ticks
        dt = int(np.median(np.diff(ticks))) if len(ticks) > 1 else 1
        self.movie = stack.enter_context(av.open(str(target), "w", options={
            "video_track_timescale": str(clock.denominator)}))
        self.stream = self.movie.add_stream("libx264", rate=1 / (clock * dt * factor))
        self.stream.width, self.stream.height, self.stream.pix_fmt = 688, 360, "yuv420p"
        self.stream.codec_context.time_base = self.stream.time_base = clock
        self.stream.codec_context.thread_count = 1
        self.stream.options = {"preset": "veryfast", "crf": "18", "bf": "0"}

    def write(self, pts, pixels):
        frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
        frame.pts = (pts-self.ticks[0])*self.factor
        frame.time_base = self.clock
        for packet in self.stream.encode(frame):
            self.movie.mux(packet)

    def finish(self):
        for packet in self.stream.encode():
            self.movie.mux(packet)

    def verify(self):
        with av.open(str(self.target)) as movie:
            require(len(movie.streams) == 1 and len(movie.streams.video) == 1, "Unexpected media stream")
            video = movie.streams.video[0]
            timing = [p.pts * video.time_base for p in movie.demux(video) if p.pts is not None]
        require(timing == [(p-self.ticks[0]) * self.clock * self.factor for p in self.ticks],
                "Detail video timing mismatch")
        return dict(file=self.target.name, pts_multiplier=self.factor, frames=len(timing))


def detail(doc, item, path, *, full_sheet=False):
    """Decode once. Both videos use the same pixels as the full-resolution contact sheets."""
    frames = {f[0]: f for f in doc["frames"]}
    ticks, sheet_pts = selection(list(frames), doc["time_base"], item, full_sheet=full_sheet)
    selected = set(sheet_pts)
    sheets = Sheets(path, "pair", 2, 4)
    unavailable = []
    clock = Fraction(*doc["time_base"])
    with ExitStack() as stack:
        videos = [PairVideo(stack, path / name, ticks, clock, speed) for name, speed in (
            ("side_by_side_1x.mp4", 1), ("side_by_side_05x.mp4", 2))]
        for pts, image in frames_for(doc, ticks):
            body, boots = frames[pts][3:5]
            if not body or not boots:
                unavailable.append(pts)
            if boots:
                x, y, r, b = boots
                pad = max(28, (r-x)//4, (b-y)//4)
                boots = (x-pad, y-pad, r+pad, b+pad)
            pair = np.hstack((fit(image, (272, 360), body), fit(image, (416, 360), boots)))
            for video in videos:
                video.write(pts, pair)
            if pts in selected:
                sheets.add(pts, pair)
        for video in videos:
            video.finish()
    sheets.flush()
    require([p for page in sheets.index for p in page["pts"]] == sheet_pts, "Incomplete detail sheet")
    return dict(**item, time_base=doc["time_base"], pts=ticks, pages=sheets.index, sheet_pts=sheet_pts,
                full_sheet=full_sheet, videos=[v.verify() for v in videos],
                count=len(ticks), missing_pts=[], fallback_full_image_pts=unavailable)


def packet(doc, base, mode, spec, *, discard=False, full_sheet=False):
    name = f"{mode}-{spec['id']}"
    path = prepare(base, name)
    success = False
    try:
        manifest = blind(doc, spec, path) if mode == "blind" else detail(doc, spec, path, full_sheet=full_sheet)
        manifest["files"] = {p.name: file_hash(p) for p in path.iterdir() if not p.name.startswith(".")}
        manifest["receipt"] = digest(manifest)
        write(path / "manifest.json", manifest)
        success = True
        return manifest
    finally:
        if discard or not success:
            clean(base, name)


def scan(doc, base, report):
    """Replay packet generation one at a time. Never mark any exposure as reviewed."""
    info = plan(doc)
    counts, visited, peak = [], set(), 0
    for spec in info["segments"]:
        tmp = base / f"blind-{spec['id']}"
        require(not tmp.exists(), "Clean the open segment before transport self-check")
        try:
            record = packet(doc, base, "blind", spec)
            peak = max(peak, sum(p.stat().st_size for p in tmp.iterdir()))
            visited.update(record["pts"])
            counts.append(dict(id=spec["id"], count=record["count"], receipt=record["receipt"]))
        finally:
            if tmp.exists():
                clean(base, tmp.name)
    require(visited == {f[0] for f in doc["frames"]}, "Missing source frames")
    result = dict(transport_only=True, seal=doc["seal"], geometry=doc["geometry_hash"],
                  plan_hash=digest(info), segments=counts, frame_count=len(visited),
                  layers=info["exposure_count"], cuts=len(info["cuts"]), peak_packet_bytes=peak)
    write(report, result)
    return result
