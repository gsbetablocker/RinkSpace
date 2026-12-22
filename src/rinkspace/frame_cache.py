"""Managed streaming video decode, lossless clip slicing, and bounded mmap frame cache."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

import av
import numpy as np

from .path_policy import PROJECT_ROOT
from .storage import AssetStore
from .storage_safety import busy, idle_tree
from .viewer3d.cache_use import file_lock

SUPPORTED_PIXEL_FORMATS = ("gray", "yuv420p", "bgr24", "rgb24")
HOT_CACHE_FORMATS = ("gray", "yuv420p", "bgr24")
_YUV_PLANAR_FORMATS = frozenset({
    "yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p",
    "nv12", "nv21", "gray",
})


def _extract_frame_array(frame: av.VideoFrame, pixel_format: str) -> np.ndarray:
    if pixel_format == "gray":
        fmt_name = getattr(frame.format, "name", "")
        if fmt_name in _YUV_PLANAR_FORMATS and frame.planes:
            plane = frame.planes[0]
            h, w = frame.height, frame.width
            stride = plane.line_size
            raw = np.frombuffer(plane, dtype=np.uint8)
            if stride == w and raw.size >= h * w:
                return raw[: h * w].reshape(h, w).copy()
            if stride > w and raw.size >= h * stride:
                return np.ascontiguousarray(raw[: h * stride].reshape(h, stride)[:, :w])
        return np.ascontiguousarray(frame.to_ndarray(format="gray"))
    if pixel_format in ("yuv420p", "bgr24", "rgb24"):
        return np.ascontiguousarray(frame.to_ndarray(format=pixel_format))
    raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")


def iter_video_frames(
    video_path: str | Path,
    *,
    start_pts: int | None = None,
    end_pts: int | None = None,
    pts_filter: Iterable[int] | None = None,
    pixel_format: str = "gray",
    thread_count: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream decoded frames in display order with exact native integer PTS."""
    if pixel_format not in SUPPORTED_PIXEL_FORMATS:
        raise ValueError(f"pixel_format must be one of {SUPPORTED_PIXEL_FORMATS}, got {pixel_format!r}")
    wanted: set[int] | None = None
    max_wanted: int | None = None
    min_wanted: int | None = None
    if pts_filter is not None:
        wanted = {int(v) for v in pts_filter}
        if not wanted:
            return
        min_wanted = min(wanted)
        max_wanted = max(wanted)

    effective_start = start_pts
    if min_wanted is not None:
        effective_start = min_wanted if effective_start is None else max(effective_start, min_wanted)
    effective_end = end_pts
    if max_wanted is not None:
        effective_end = max_wanted if effective_end is None else min(effective_end, max_wanted)

    with av.open(str(video_path)) as cap:
        stream = cap.streams.video[0]
        stream.thread_type = "AUTO"
        if thread_count > 0:
            stream.thread_count = int(thread_count)
        if effective_start is not None and effective_start > 0:
            try:
                cap.seek(int(effective_start), stream=stream, backward=True, any_frame=False)
            except av.AVError:
                cap.seek(0)
        for frame in cap.decode(stream):
            if frame.pts is None:
                continue
            pts = int(frame.pts)
            if effective_start is not None and pts < effective_start:
                continue
            if effective_end is not None and pts > effective_end:
                break
            if wanted is not None and pts not in wanted:
                continue
            yield pts, _extract_frame_array(frame, pixel_format)
            if wanted is not None and pts == max_wanted:
                break


def extract_lossless_clip(
    source_video: str | Path,
    out_clip: str | Path,
    start_s: float,
    duration_s: float | None = None,
    *,
    end_s: float | None = None,
    copy_audio: bool = False,
    overwrite: bool = False,
) -> Path:
    """Slice a keyframe-aligned stream-copied clip without transcoding while preserving native PTS."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for extract_lossless_clip")
    src = Path(source_video).expanduser().resolve()
    dst = Path(out_clip).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Destination clip already exists: {dst}")
    if duration_s is None and end_s is None:
        raise ValueError("Specify either duration_s or end_s")
    if duration_s is not None and end_s is not None:
        raise ValueError("Specify only one of duration_s or end_s")
    if start_s < 0:
        raise ValueError(f"start_s must be non-negative, got {start_s}")
    if duration_s is not None and duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if end_s is not None and end_s <= start_s:
        raise ValueError(f"end_s ({end_s}) must exceed start_s ({start_s})")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".clip_{os.getpid()}_{time.time_ns()}{dst.suffix}"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{float(start_s):.6f}", "-i", str(src)]
    if duration_s is not None:
        cmd.extend(["-t", f"{float(duration_s):.6f}"])
    else:
        cmd.extend(["-to", f"{float(end_s - start_s):.6f}"])
    cmd.extend(["-map", "0:v:0", "-c:v", "copy"])
    if copy_audio:
        cmd.extend(["-map", "0:a?", "-c:a", "copy"])
    else:
        cmd.append("-an")
    cmd.extend(["-copyts", "-avoid_negative_ts", "disabled", str(tmp)])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg stream copy failed ({proc.returncode}): {proc.stderr.strip()}")
        tmp.replace(dst)
        return dst
    finally:
        tmp.unlink(missing_ok=True)


def _npy_header(shape: tuple[int, ...], dtype=np.uint8, *, total_len: int = 192) -> bytes:
    """Build a fixed-length NPY v2.0 header so frame_count can be patched in place without copying."""
    shape_tuple = tuple(int(x) for x in shape)
    body = f"{{'descr': '{np.dtype(dtype).str}', 'fortran_order': False, 'shape': {shape_tuple}, }}".encode("latin1")
    target = max(int(total_len), ((12 + len(body) + 1 + 63) // 64) * 64)
    pad = target - 12 - len(body) - 1
    header_len = len(body) + pad + 1
    return b"\x93NUMPY\x02\x00" + struct.pack("<I", header_len) + body + (b" " * pad) + b"\n"


def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        for item in path.iterdir():
            if item.is_file() and not item.is_symlink():
                try:
                    total += item.lstat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (cleaned or "clip")[:32]


class HotFrameCache:
    """Bounded ephemeral mmap decoded-frame cache under data/cache/decoded_frames.

    Stores at most ``max_entries`` entries and ``max_gib`` GiB total, evicting
    the oldest unlocked entries before writing new ones. Supports compact pixel
    layouts (``gray`` = 1 B/px, ``yuv420p`` = 1.5 B/px, ``bgr24`` = 3 B/px).
    """

    def __init__(
        self,
        cache_root: str | Path | None = None,
        *,
        max_entries: int = 1,
        max_gib: float = 35.0,
    ):
        if cache_root is None:
            store = AssetStore(Path.cwd())
            if not store.configured:
                fallback = AssetStore(PROJECT_ROOT)
                if fallback.configured:
                    store = fallback
            cache_root = store.data / "cache" / "decoded_frames"
        self.root = Path(cache_root).expanduser().resolve()
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(float(max_gib) * (1 << 30)))

    def _entry_key(
        self,
        video_path: Path,
        stat: os.stat_result,
        pixel_format: str,
        start_pts: int | None,
        end_pts: int | None,
        pts_list: list[int] | None,
    ) -> str:
        payload = {
            "source": str(video_path.resolve()),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "pixel_format": pixel_format,
            "start_pts": None if start_pts is None else int(start_pts),
            "end_pts": None if end_pts is None else int(end_pts),
            "pts_sha": (
                None
                if pts_list is None
                else hashlib.sha256(np.asarray(pts_list, dtype=np.int64).tobytes()).hexdigest()
            ),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return f"{_safe_stem(video_path.stem)}_{pixel_format}_{digest}"

    def _is_valid_entry(self, entry: Path, expected_source: Path, stat: os.stat_result, pixel_format: str) -> bool:
        meta_path = entry / "metadata.json"
        if not (meta_path.is_file() and (entry / "frames.npy").is_file() and (entry / "pts.npy").is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            meta.get("schema") == "rinkspace.decoded-frame-cache/1"
            and meta.get("source") == str(expected_source)
            and meta.get("source_size") == int(stat.st_size)
            and meta.get("source_mtime_ns") == int(stat.st_mtime_ns)
            and meta.get("pixel_format") == pixel_format
            and int(meta.get("frame_count", 0)) > 0
        )

    def _list_entries(self) -> list[tuple[float, int, Path]]:
        if not self.root.is_dir():
            return []
        rows: list[tuple[float, int, Path]] = []
        for entry in self.root.iterdir():
            if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
                continue
            meta_path = entry / "metadata.json"
            if not meta_path.is_file() and not (entry / "frames.npy").is_file():
                continue
            try:
                mtime = (meta_path if meta_path.is_file() else entry).lstat().st_mtime
            except OSError:
                continue
            rows.append((mtime, _dir_bytes(entry), entry))
        return rows

    def _discard(self, entry, *, apply=True, quiet_hours=0.0):
        key = entry.name.removeprefix(".preparing_")
        gate = self.root / f".{key}.lock"
        if not key or entry.parent != self.root or entry.resolve() != entry or busy(gate):
            return False
        # The per-key gate serialises publishing, reader registration and eviction.
        # Never unlink a gate after unlocking it: another process may already own it.
        with file_lock(gate, blocking=False) if apply else nullcontext(True) as acquired:
            if not acquired or not entry.is_dir() or not idle_tree(entry, hours=quiet_hours):
                return False
            if any(not f.is_file() or (f.name not in {"metadata.json", "frames.npy", "pts.npy"}
                                      and not f.name.startswith(".lease-")) for f in entry.iterdir()):
                return False
            if apply:
                try:
                    shutil.rmtree(entry)
                except FileNotFoundError:
                    pass
                except PermissionError:
                    return False
            return True

    def _clean_stale_staging(self, *, min_age_s=3600.0, apply=True, quiet_hours=0.0):
        removed = []
        for item in self.root.glob(".preparing_*"):
            if item.is_dir() and (not min_age_s or time.time() - item.lstat().st_mtime >= min_age_s):
                size = _dir_bytes(item)
                if self._discard(item, apply=apply, quiet_hours=quiet_hours):
                    removed.append((item, size))
        return removed

    def evict_to_budget(
        self,
        *,
        max_entries: int | None = None,
        max_gib: float | None = None,
        reserve_entries: int = 0,
        reserve_bytes: int = 0,
        keep: Iterable[Path] = (),
        apply: bool = True,
    ) -> list[tuple[Path, int]]:
        """Evict oldest unlocked cache entries until count and total size satisfy the budget."""
        if not self.root.is_dir():
            return []
        entry_limit = max(0, (self.max_entries if max_entries is None else int(max_entries)) - int(reserve_entries))
        byte_limit = max(
            0,
            (self.max_bytes if max_gib is None else int(float(max_gib) * (1 << 30))) - int(reserve_bytes),
        )
        protected = {Path(p).resolve() for p in keep}
        evicted = self._clean_stale_staging(apply=apply)
        entries = sorted(self._list_entries(), key=lambda row: row[0])
        remaining_count = len(entries)
        total_bytes = sum(size for _, size, _ in entries)
        for _, size, entry in entries:
            if remaining_count <= entry_limit and total_bytes <= byte_limit:
                break
            if entry.resolve() in protected:
                continue
            if self._discard(entry, apply=apply):
                evicted.append((entry, size))
                remaining_count -= 1
                total_bytes -= size
        return evicted

    def evict_expired(
        self,
        *,
        max_age_hours: float = 24.0,
        quiet_hours: float = 0.0,
        keep: Iterable[Path] = (),
        apply: bool = True,
    ) -> list[tuple[Path, int]]:
        """Remove unlocked decoded-frame cache entries older than max_age_hours."""
        if not self.root.is_dir():
            return []
        cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
        protected = {Path(p).resolve() for p in keep}
        evicted = self._clean_stale_staging(
            min_age_s=min(3600.0, max(0.0, float(max_age_hours)) * 3600.0), apply=apply, quiet_hours=quiet_hours)
        for mtime, size, entry in sorted(self._list_entries(), key=lambda row: row[0]):
            if (max_age_hours > 0 and mtime > cutoff) or entry.resolve() in protected:
                continue
            if self._discard(entry, apply=apply, quiet_hours=quiet_hours):
                evicted.append((entry, size))
        return evicted

    @contextmanager
    def lease(self, video_path, **options):
        """Share an mmap for this session. The last reader retires it, even on exceptions."""
        with ExitStack() as readers:
            entry = self.ensure(video_path, _readers=readers, **options)
            try:
                frames, pts, meta = self.open_entry(entry)
                try:
                    yield frames, pts, meta
                finally:
                    frames._mmap.close()
            finally:
                readers.close()
                self.release(entry)

    def release(self, entry):
        """Reclaim a managed entry if no reader or decoder is still using it."""
        return self._discard(Path(entry))

    @staticmethod
    def _register_reader(entry, readers):
        if readers is not None:
            marker = entry / f".lease-{os.getpid()}-{time.time_ns()}.lock"
            readers.callback(marker.unlink, missing_ok=True)
            readers.enter_context(file_lock(marker))
        return entry

    def ensure(
        self,
        video_path: str | Path,
        *,
        pixel_format: str = "gray",
        start_pts: int | None = None,
        end_pts: int | None = None,
        pts_list: Iterable[int] | None = None,
        thread_count: int = 0,
        _readers: ExitStack | None = None,
    ) -> Path:
        """Ensure a decoded frame range is present in the hot cache and return its directory."""
        if pixel_format not in HOT_CACHE_FORMATS:
            raise ValueError(f"HotFrameCache pixel_format must be one of {HOT_CACHE_FORMATS}, got {pixel_format!r}")
        src = Path(video_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Video not found: {src}")
        stat = src.stat()
        pts_values = None if pts_list is None else sorted({int(v) for v in pts_list})
        key = self._entry_key(src, stat, pixel_format, start_pts, end_pts, pts_values)
        self.root.mkdir(parents=True, exist_ok=True)
        entry = self.root / key
        lock_path = self.root / f".{key}.lock"

        with file_lock(lock_path):
            if self._is_valid_entry(entry, src, stat, pixel_format):
                meta_path = entry / "metadata.json"
                now = time.time()
                os.utime(meta_path, (now, now))
                return self._register_reader(entry, _readers)

            self.evict_to_budget(reserve_entries=1, keep=(entry,), apply=True)
            staging = self.root / f".preparing_{key}"
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True, exist_ok=False)
            try:
                pts_recorded: list[int] = []
                frame_shape: tuple[int, ...] | None = None
                time_base_pair: list[int] | None = None
                with av.open(str(src)) as probe_cap:
                    tb = probe_cap.streams.video[0].time_base
                    time_base_pair = [int(tb.numerator), int(tb.denominator)]
                frames_file = staging / "frames.npy"
                header_len = 0
                with frames_file.open("wb") as handle:
                    for pts, arr in iter_video_frames(
                        src,
                        start_pts=start_pts,
                        end_pts=end_pts,
                        pts_filter=pts_values,
                        pixel_format=pixel_format,
                        thread_count=thread_count,
                    ):
                        if frame_shape is None:
                            frame_shape = tuple(int(d) for d in arr.shape)
                            placeholder = _npy_header((0, *frame_shape), np.uint8)
                            header_len = len(placeholder)
                            handle.write(placeholder)
                        elif tuple(arr.shape) != frame_shape:
                            raise ValueError(f"Frame shape changed during decode: {arr.shape} != {frame_shape}")
                        handle.write(memoryview(np.ascontiguousarray(arr)).cast("B"))
                        pts_recorded.append(pts)
                    if not pts_recorded or frame_shape is None:
                        raise ValueError(f"No frames decoded from {src} for requested range")
                    final_header = _npy_header((len(pts_recorded), *frame_shape), np.uint8, total_len=header_len)
                    if len(final_header) != header_len:
                        raise ValueError("NPY header outgrew its reserved space")
                    handle.seek(0)
                    handle.write(final_header)
                    handle.flush()
                pts_arr = np.asarray(pts_recorded, dtype=np.int64)
                np.save(staging / "pts.npy", pts_arr)
                now = time.time()
                meta = {
                    "schema": "rinkspace.decoded-frame-cache/1",
                    "source": str(src),
                    "source_size": int(stat.st_size),
                    "source_mtime_ns": int(stat.st_mtime_ns),
                    "pixel_format": pixel_format,
                    "frame_count": len(pts_recorded),
                    "shape": [len(pts_recorded), *frame_shape],
                    "dtype": "uint8",
                    "time_base": time_base_pair,
                    "first_pts": int(pts_arr[0]),
                    "last_pts": int(pts_arr[-1]),
                    "created_at": now,
                    "last_accessed_at": now,
                }
                (staging / "metadata.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                if entry.exists():
                    if not idle_tree(entry):
                        raise RuntimeError(f"Busy frame cache: {entry}")
                    shutil.rmtree(entry)
                staging.rename(entry)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
            # Enforce size cap after writing (never evicting the entry we just built).
            self.evict_to_budget(keep=(entry,), apply=True)
            return self._register_reader(entry, _readers)

    @staticmethod
    def open_entry(entry_dir: str | Path) -> tuple[np.memmap, np.ndarray, dict]:
        entry = Path(entry_dir).expanduser().resolve()
        meta = json.loads((entry / "metadata.json").read_text(encoding="utf-8"))
        frames = np.load(entry / "frames.npy", mmap_mode="r", allow_pickle=False)
        pts = np.load(entry / "pts.npy", allow_pickle=False)
        return frames, pts, meta
