"""Read a broadcast in display order and retain native addresses for visual review.

Differences, similar thumbnails and shot boundaries are leads only. No exposure
is removed, and no source time is reconstructed from a frame rate.
"""
from __future__ import annotations

from collections import Counter
import csv
from fractions import Fraction
import io
from pathlib import Path

import av
import cv2
import numpy as np

from . import media
from .io import dump_json
from .path_policy import PROJECT_ROOT
from .ptz_storage import ensure_compressed_dir
from .storage import AssetStore


SHAPE = (180, 320, 3)
THUMB_FORMATS = ("npy", "jpeg", "none")
FRAME_FIELDS = ("frame", "pts", "key", "time_s", "delta_pts", "mad", "hsv",
                "mad_top", "mad_mid", "mad_bottom", "ice", "near_repeat", "identical_thumb", "cut")
SHOT_FIELDS = ("shot", "first_frame", "last_frame", "first_pts", "last_pts",
               "count", "first_s", "last_s", "reason", "mad", "hsv")
CHECKPOINT = 2000


class ThumbnailStore:
    """Read-only sequence adapter over either legacy ``thumbs.npy`` or compact ``thumbs.jpgpack``."""

    def __init__(self, survey_dir: str | Path):
        self.root = Path(survey_dir).expanduser().resolve()
        npy_path = self.root / "thumbs.npy"
        jpg_path = self.root / "thumbs.jpgpack"
        idx_path = self.root / "thumbs_index.npy"
        self._array = None
        self._pack = None
        self._index = None
        if npy_path.is_file():
            self.format = "npy"
            self._array = np.load(npy_path, mmap_mode="r", allow_pickle=False)
            self.shape = tuple(self._array.shape)
            self.dtype = self._array.dtype
        elif jpg_path.is_file() and idx_path.is_file():
            self.format = "jpeg"
            self._index = np.load(idx_path, allow_pickle=False)
            if self._index.ndim != 2 or self._index.shape[1] != 2:
                raise ValueError(f"Invalid thumbnail index shape: {self._index.shape}")
            self._pack = jpg_path.open("rb")
            self.shape = (len(self._index), *SHAPE)
            self.dtype = np.dtype(np.uint8)
        else:
            raise FileNotFoundError(f"No thumbs.npy or thumbs.jpgpack found in {self.root}")

    def __len__(self) -> int:
        return int(self.shape[0])

    def _decode_one(self, idx: int) -> np.ndarray:
        n = len(self)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Thumbnail index {idx} out of range for {n} frames")
        offset, length = int(self._index[idx, 0]), int(self._index[idx, 1])
        self._pack.seek(offset)
        raw = self._pack.read(length)
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or tuple(img.shape) != SHAPE:
            raise ValueError(f"Corrupt JPEG thumbnail at index {idx}")
        return img

    def __getitem__(self, key):
        if self.format == "npy":
            return self._array[key]
        if isinstance(key, (int, np.integer)):
            return self._decode_one(int(key))
        if isinstance(key, slice):
            return np.stack([self._decode_one(i) for i in range(*key.indices(len(self)))], axis=0)
        raise TypeError(f"Unsupported thumbnail index type: {type(key).__name__}")

    def close(self) -> None:
        if self._pack is not None:
            self._pack.close()
            self._pack = None
        if self._array is not None and getattr(self._array, "_mmap", None) is not None:
            self._array._mmap.close()
            self._array = None

    def __enter__(self) -> "ThumbnailStore":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _header(count):
    """An appendable C-order NPY stream also works with unknown container counts."""
    buf = io.BytesIO()
    np.lib.format.write_array_header_2_0(buf, {
        "descr": np.dtype(np.uint8).str, "fortran_order": False, "shape": (count, *SHAPE)})
    return buf.getvalue()


def _publish(out, state):
    part = out / "summary.part.json"
    dump_json(part, state)
    part.replace(out / "summary.json")


def _checkpoint(out, state, table, images, *, thumbs_format="npy", offsets=None):
    # Publish only whole frames. Readers can mmap the prefix while decoding continues.
    table.flush()
    if thumbs_format == "npy":
        header = _header(state["frame_count"])
        if len(header) != len(_header(0)):
            raise ValueError("Thumbnail header outgrew its reserved space")
        images.seek(0)
        images.write(header)
        images.seek(0, 2)
        images.flush()
    elif thumbs_format == "jpeg":
        images.flush()
        arr = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
        part = out / "thumbs_index.part.npy"
        with part.open("wb") as handle:
            np.save(handle, arr)
        part.replace(out / "thumbs_index.npy")
    _publish(out, state)


def _compare(bgr, previous):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    hist /= gray.size
    ice = cv2.countNonZero(cv2.inRange(hsv, (0, 0, 146), (179, 69, 255))) / gray.size
    mad = distance = top = mid = bottom = 0.
    near = identical = cut = False
    if previous is not None:
        last_bgr, last_gray, last_hist = previous
        diff = cv2.absdiff(gray, last_gray)
        top, mid, bottom = (cv2.mean(band)[0] / 255 for band in diff.reshape(3, -1, SHAPE[1]))
        mad = (top + mid + bottom) / 3
        distance = cv2.norm(hist, last_hist, cv2.NORM_L1) / 2
        near = mad < .003 and distance < .01
        identical = mad == 0 and np.array_equal(bgr, last_bgr)
        # Same signal convention as workspace.prepare_source. Keep every raw
        # candidate in frames.csv, even during dissolves and LED transitions.
        cut = (mad > .055 and distance > .16) or mad > .31
    values = (mad, distance, top, mid, bottom, ice, int(near), int(identical), int(cut))
    return (bgr, gray, hist), values


def _shots(path, starts, count, last_pts, tb):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SHOT_FIELDS)
        for i, (first, pts, _, mad, hsv) in enumerate(starts):
            if i + 1 < len(starts):
                following, _, end_pts, _, _ = starts[i + 1]
                last = following - 1
            else:
                last, end_pts = count - 1, last_pts
            writer.writerow((i, first, last, pts, end_pts, last - first + 1,
                             float(pts * tb), float(end_pts * tb),
                             "cut_candidate" if i else "source_start", mad, hsv))


def _decode(video, out, state, *, thumbs_format: str = "npy", jpeg_quality: int = 85):
    info = media.probe(video)
    meta = next(s for s in info["probe"]["streams"] if s["codec_type"] == "video")
    tb = Fraction(meta["time_base"])
    declared = int(meta.get("nb_frames") or 0)
    state.update(source_sha256=info["sha256"], size_bytes=info["size_bytes"],
                 time_base=str(tb), time_base_num=tb.numerator, time_base_den=tb.denominator,
                 codec=meta["codec_name"], width=meta["width"], height=meta["height"],
                 declared_frame_count=declared or None, stage="decode")
    dump_json(out / "probe.json", info)
    _publish(out, state)
    converter = av.video.reformatter.VideoReformatter()
    starts = []
    offsets = []
    pack_offset = 0
    previous = last_pts = last_duration = None
    from contextlib import ExitStack

    with ExitStack() as stack:
        cap = stack.enter_context(av.open(str(video)))
        table = stack.enter_context((out / "frames.csv").open("x", newline="", encoding="utf-8"))
        if thumbs_format == "npy":
            images = stack.enter_context((out / "thumbs.npy").open("xb"))
            images.write(_header(0))
        elif thumbs_format == "jpeg":
            images = stack.enter_context((out / "thumbs.jpgpack").open("xb"))
        else:
            images = None
        stream = cap.streams.video[0]
        if stream.time_base != tb or stream.index != meta["index"]:
            raise ValueError("Probe and decoder disagree on stream or time base")
        stream.thread_type = "AUTO"
        writer = csv.writer(table)
        writer.writerow(FRAME_FIELDS)
        try:
            for n, frame in enumerate(cap.decode(stream)):
                if frame.pts is None or frame.time_base != tb or frame.is_corrupt:
                    raise ValueError(f"Frame {n} has missing PTS, changed time base or corrupt pixels")
                pts = int(frame.pts)
                if (frame.width, frame.height) != (state["width"], state["height"]):
                    raise ValueError(f"Frame {n} PTS {pts} changed native image dimensions")
                delta = None if last_pts is None else pts - last_pts
                if delta is not None:
                    if delta <= 0:
                        raise ValueError(f"Non-increasing PTS at frame {n}: {last_pts} -> {pts}")
                    # Permit clock rounding (e.g. 33/34 ms) without imposing CFR.
                    if last_duration and delta > last_duration + int(last_duration > 1):
                        raise ValueError(f"PTS gap at frame {n}: {last_pts} + {last_duration} -> {pts}")
                bgr = converter.reformat(frame, width=SHAPE[1], height=SHAPE[0],
                                         format="bgr24").to_ndarray()
                previous, values = _compare(bgr, previous)
                mad, hsv, _, _, _, _, near, identical, cut = values
                if n == 0:
                    state["first_pts"] = pts
                    starts.append((n, pts, None, mad, hsv))
                elif cut and (pts - starts[-1][1]) * tb >= Fraction(35, 100):
                    starts.append((n, pts, last_pts, mad, hsv))
                if thumbs_format == "npy":
                    images.write(np.ascontiguousarray(bgr))
                elif thumbs_format == "jpeg":
                    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
                    if not ok:
                        raise ValueError(f"Failed to JPEG-encode thumbnail at frame {n}")
                    raw = encoded.tobytes()
                    images.write(raw)
                    offsets.append((pack_offset, len(raw)))
                    pack_offset += len(raw)
                writer.writerow((n, pts, int(frame.key_frame), float(pts * tb), delta, *values))
                last_pts, last_duration = pts, frame.duration
                if delta is not None:
                    state["delta_pts_histogram"][str(delta)] += 1
                state["near_repeat_count"] += near
                state["identical_thumb_count"] += identical
                state["raw_cut_count"] += cut
                state.update(frame_count=n + 1, last_pts=pts, shot_count=len(starts))
                if (n + 1) % CHECKPOINT == 0:
                    _checkpoint(out, state, table, images, thumbs_format=thumbs_format, offsets=offsets)
        finally:
            _checkpoint(out, state, table, images, thumbs_format=thumbs_format, offsets=offsets)
    count = state["frame_count"]
    if not count or (declared and count != declared):
        raise ValueError(f"Decoded {count} frames, expected {declared or 'a nonempty stream'}")
    if thumbs_format == "npy":
        thumbs = np.load(out / "thumbs.npy", mmap_mode="r", allow_pickle=False)
        if thumbs.shape != (count, *SHAPE) or thumbs.dtype != np.uint8:
            raise ValueError("Incomplete thumbnail array")
    elif thumbs_format == "jpeg":
        with ThumbnailStore(out) as store:
            if len(store) != count or tuple(store[0].shape) != SHAPE:
                raise ValueError("Incomplete JPEG thumbnail pack")
    _shots(out / "shots.csv", starts, count, last_pts, tb)


def run(video: str | Path, out: str | Path, *, thumbs_format: str = "npy", jpeg_quality: int = 85) -> dict:
    if thumbs_format not in THUMB_FORMATS:
        raise ValueError(f"thumbs_format must be one of {THUMB_FORMATS}, got {thumbs_format!r}")
    if not (1 <= int(jpeg_quality) <= 100):
        raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")
    store = AssetStore(Path.cwd())
    video = store.source(video)
    out = Path(out).expanduser().resolve()
    if out.is_relative_to(PROJECT_ROOT):
        raise ValueError("Put the broadcast survey on the data volume outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Survey directory is not empty: {out}")
    ensure_compressed_dir(out)
    # Reserve the destination exclusively before publishing atomic updates.
    (out / "summary.json").touch(exist_ok=False)
    if thumbs_format == "npy":
        thumb_meta = dict(file="thumbs.npy", format="npy", dtype="uint8", order="BGR", shape_per_frame=SHAPE)
    elif thumbs_format == "jpeg":
        thumb_meta = dict(file="thumbs.jpgpack", index="thumbs_index.npy", format="jpeg",
                          quality=int(jpeg_quality), dtype="uint8", order="BGR", shape_per_frame=SHAPE)
    else:
        thumb_meta = dict(file=None, format="none", shape_per_frame=SHAPE)
    state = dict(schema="rinkspace.broadcast-survey/1", status="running", stage="probe",
                 source=str(video), out=str(out), frame_count=0, delta_pts_histogram=Counter(),
                 raw_cut_count=0, shot_count=0, near_repeat_count=0, identical_thumb_count=0,
                 thumbnail=thumb_meta,
                 shots="zero-based inclusive frame/PTS candidates, 0.35 s minimum cut spacing",
                 metrics="MAD on gray thirds / 255, HSV H/S histogram total variation, ice occupancy heuristic",
                 repeat_hint="MAD < 0.003 and HSV < 0.01, identical_thumb compares BGR. All frames retained.")
    _publish(out, state)
    try:
        before = video.stat()
        _decode(video, out, state, thumbs_format=thumbs_format, jpeg_quality=int(jpeg_quality))
        after = video.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Source changed during survey")
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        _publish(out, state)
        raise
    state.update(status="complete", stage="done")
    _publish(out, state)
    return state
