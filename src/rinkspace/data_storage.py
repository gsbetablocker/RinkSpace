"""Unified storage reporting, NTFS compression, programme deduplication, and safe GC."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

from .frame_cache import HotFrameCache
from . import ptz_storage
from .review.body_storage import (
    MeshStore,
    Programme,
    evict_results3d_lru,
    live_references,
    mesh_limit_gib,
    review_slots,
)
from .storage import AssetStore
from .storage_safety import busy, idle_tree, locked_above, lock_marker

GIB = ptz_storage.GIB
MIB = ptz_storage.MIB
COMPACT_EXTENSIONS = frozenset({".npz", ".npy", ".csv", ".json"})
SKIP_COMPACT_NAMES = frozenset({"frames.npy", "thumbs.npy", "skin.npy"})
_MILESTONE_DIR_RE = re.compile(r"^(?:body_v\d+|official|registered|final)(?:$|[_-])", re.I)


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def _receipt_dir(data_root: Path) -> Path:
    folder = data_root / "maintenance" / "storage"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _resolve_target(data_root: Path, target: str) -> Path:
    data = data_root.resolve()
    root = (data / target).resolve() if target else data
    if root != data and not root.is_relative_to(data):
        raise ValueError(f"Target must stay under the data root: {target}")
    if ".git" in (p.lower() for p in root.parts):
        raise ValueError(f"Refusing to operate on Git metadata: {root}")
    if not root.is_dir() or ptz_storage.linked(root.lstat()):
        raise ValueError(f"Expected an ordinary directory: {root}")
    return root


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inode_key(info: os.stat_result) -> tuple[int, int] | None:
    if info.st_ino:
        return (int(info.st_dev), int(info.st_ino))
    return None


def report(data_root: Path, *, top: int = 12) -> dict:
    """Fast read-only disk inventory of the configured RinkSpace data volume."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root not found: {root}")

    seen_inodes: set[tuple[int, int]] = set()
    top_physical: Counter[str] = Counter()
    top_logical: Counter[str] = Counter()
    event_physical: Counter[str] = Counter()
    ephemeral_bytes: Counter[str] = Counter()
    ephemeral_counts: Counter[str] = Counter()
    file_count = 0
    total_logical = 0
    total_physical = 0

    for path, info in ptz_storage.walk(root):
        if info is None:
            continue
        file_count += 1
        logical = int(info.st_size)
        disk = ptz_storage.allocated(path, info)
        total_logical += logical
        key = _inode_key(info)
        unique_disk = disk
        if key is not None:
            if key in seen_inodes:
                unique_disk = 0
            else:
                seen_inodes.add(key)
        total_physical += unique_disk

        rel = path.relative_to(root).parts
        bucket = rel[0] if rel else "."
        top_logical[bucket] += logical
        top_physical[bucket] += unique_disk
        if bucket == "events" and len(rel) >= 2:
            event_physical[rel[1]] += unique_disk
            lname = path.name.lower()
            if lname in ("frames.npy", "thumbs.npy", "skin.npy", "crops.npz"):
                ephemeral_bytes[lname] += unique_disk
                ephemeral_counts[lname] += 1

    results3d_root = root / "cache" / "results3d"
    results3d_entries = 0
    results3d_bytes = 0
    if results3d_root.is_dir():
        for meta in results3d_root.glob("*/*/metadata.json"):
            if meta.is_file():
                results3d_entries += 1
        for path, info in ptz_storage.walk(results3d_root):
            if info is not None:
                results3d_bytes += ptz_storage.allocated(path, info)

    frame_cache_root = root / "cache" / "decoded_frames"
    frame_cache_entries = 0
    frame_cache_bytes = 0
    if frame_cache_root.is_dir():
        for meta in frame_cache_root.glob("*/metadata.json"):
            if meta.is_file():
                frame_cache_entries += 1
        for path, info in ptz_storage.walk(frame_cache_root):
            if info is not None:
                frame_cache_bytes += ptz_storage.allocated(path, info)

    headroom = ptz_storage.check_free_space(root)
    return {
        "data_root": str(root),
        "file_count": file_count,
        "logical_gib": round(total_logical / GIB, 3),
        "physical_gib": round(total_physical / GIB, 3),
        "free_gib": round(headroom["free_gib"], 3),
        "system_free_gib": None if headroom["system_free_gib"] is None else round(headroom["system_free_gib"], 3),
        "warnings": headroom["warnings"],
        "top_dirs_gib": {k: round(v / GIB, 3) for k, v in top_physical.most_common(top)},
        "events_gib": {k: round(v / GIB, 3) for k, v in event_physical.most_common(top)},
        "caches": {
            "results3d_entries": results3d_entries,
            "results3d_gib": round(results3d_bytes / GIB, 3),
            "decoded_frames_entries": frame_cache_entries,
            "decoded_frames_gib": round(frame_cache_bytes / GIB, 3),
        },
        "ephemeral_candidates": {
            name: {"count": ephemeral_counts[name], "gib": round(ephemeral_bytes[name] / GIB, 3)}
            for name in sorted(ephemeral_counts)
        },
    }


def apply_inherit(data_root: Path, *, target: str = "events") -> dict:
    """Enable NTFS compression inheritance for future files under data_root/target."""
    if os.name != "nt":
        raise ValueError("NTFS compression inheritance requires Windows NTFS")
    root = _resolve_target(data_root, target)
    changed = ptz_storage.inherit(root)
    return {"target": str(root), "directories_updated": changed}


def _pack_file(root: Path, entry: ptz_storage.Entry) -> dict:
    import msvcrt

    path = entry.path
    row = {"file": path.relative_to(root).as_posix(), "before": entry.disk}
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Unsafe file outside root: {path}")
    try:
        with ptz_storage._open_for_compression(path) as stream:
            info = os.fstat(stream.fileno())
            if (
                ptz_storage.linked(info)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size != entry.size
                or info.st_mtime_ns != entry.mtime
            ):
                return dict(row, skipped="linked or changed")
            row["sha256"] = ptz_storage.checksum(stream)
            ptz_storage._compress_handle(msvcrt.get_osfhandle(stream.fileno()))
            if ptz_storage.checksum(stream) != row["sha256"]:
                raise RuntimeError(f"File contents changed during compression: {path}")
            row["after"] = ptz_storage.allocated(path, path.stat())
    except OSError as exc:
        return dict(row, skipped=str(exc))
    return row


def compact_tree(
    data_root: Path,
    *,
    target: str = "events",
    min_mib: float = 1.0,
    max_mib: float = 2048.0,
    min_age_hours: float = 2.0,
    workers: int = 4,
    apply: bool = False,
) -> dict:
    """Lossless, SHA-256-verified in-place NTFS compression for uncompressed arrays and tables."""
    if workers < 1 or not math.isfinite(min_mib) or min_mib <= 0 or max_mib < min_mib:
        raise ValueError("Invalid compact size or worker bounds")
    if apply and os.name != "nt":
        raise ValueError("In-place NTFS compression requires Windows NTFS")

    root = _resolve_target(data_root, target)
    min_bytes = int(min_mib * MIB)
    max_bytes = int(max_mib * MIB)
    cutoff_ns = int((time.time() - max(0.0, float(min_age_hours)) * 3600.0) * 1e9)

    jobs: list[ptz_storage.Entry] = []
    for path, info in ptz_storage.walk(root):
        if info is None:
            continue
        if path.suffix.lower() not in COMPACT_EXTENSIONS:
            continue
        if path.name.lower() in SKIP_COMPACT_NAMES:
            continue
        if info.st_nlink != 1:
            continue
        if bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED):
            continue
        if not (min_bytes <= info.st_size <= max_bytes):
            continue
        if info.st_mtime_ns > cutoff_ns:
            continue
        jobs.append(
            ptz_storage.Entry(
                path=path,
                size=int(info.st_size),
                disk=ptz_storage.allocated(path, info),
                mtime=int(info.st_mtime_ns),
                compressed=False,
            )
        )
    jobs.sort(key=lambda item: -item.size)
    candidate_bytes = sum(item.disk for item in jobs)
    summary = {
        "apply": bool(apply),
        "target": str(root),
        "eligible_files": len(jobs),
        "eligible_gib": round(candidate_bytes / GIB, 3),
        "compressed_files": 0,
        "skipped_files": 0,
        "saved_gib": 0.0,
        "journal": None,
    }
    if not apply or not jobs:
        return summary

    journal = _receipt_dir(data_root) / f"compact_{_stamp()}.jsonl"
    saved = 0
    skipped = 0
    compressed = 0
    with journal.open("x", encoding="utf-8", buffering=1) as log:
        log.write(json.dumps({"target": str(root), "planned": len(jobs), "eligible_bytes": candidate_bytes}) + "\n")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(jobs), 4 * workers):
                batch = jobs[i : i + 4 * workers]
                for row in pool.map(lambda entry: _pack_file(root, entry), batch):
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if "skipped" in row:
                        skipped += 1
                    else:
                        compressed += 1
                        saved += max(0, row["before"] - row["after"])
        log.write(json.dumps({"compressed": compressed, "skipped": skipped, "saved_bytes": saved}) + "\n")
    summary.update(
        compressed_files=compressed,
        skipped_files=skipped,
        saved_gib=round(saved / GIB, 3),
        journal=str(journal),
    )
    return summary


def _programme_roots(data_root: Path) -> list[Path]:
    events_dir = data_root / "events"
    if not events_dir.is_dir():
        return []
    roots = []
    for prog in events_dir.glob("*/programmes/*"):
        if prog.is_dir() and prog.resolve() == prog and not ptz_storage.linked(prog.lstat()):
            roots.append(prog.resolve())
    return sorted(roots)


def dedup_programmes(
    data_root: Path,
    *,
    min_mib: float = 1.0,
    min_age_hours: float = 2.0,
    workers: int = 4,
    apply: bool = False,
) -> dict:
    """SHA-256-verified hardlink deduplication of immutable NPZ files strictly under events/*/programmes/.

    Excludes event ``qa/`` trees to preserve derivative-cache single-link invariants.
    """
    if workers < 1 or not math.isfinite(min_mib) or min_mib <= 0:
        raise ValueError("Positive workers and min_mib required")

    root = Path(data_root).expanduser().resolve()
    min_bytes = int(min_mib * MIB)
    cutoff_ns = int((time.time() - max(0.0, float(min_age_hours)) * 3600.0) * 1e9)
    by_size: dict[int, list[tuple[Path, os.stat_result]]] = defaultdict(list)

    for prog_root in _programme_roots(root):
        for path, info in ptz_storage.walk(prog_root):
            if info is None or path.suffix.lower() != ".npz":
                continue
            if info.st_size < min_bytes or info.st_mtime_ns > cutoff_ns:
                continue
            by_size[int(info.st_size)].append((path, info))

    hash_candidates: list[tuple[Path, os.stat_result]] = []
    for group in by_size.values():
        if len(group) < 2:
            continue
        inodes = {_inode_key(info) for _, info in group}
        if len(inodes) < 2 and None not in inodes:
            continue
        hash_candidates.extend(group)

    by_digest: dict[tuple[int, str], list[tuple[Path, os.stat_result]]] = defaultdict(list)
    if hash_candidates:
        def _hash_one(pair: tuple[Path, os.stat_result]):
            p, st = pair
            try:
                return (p, st, _file_sha256(p))
            except OSError:
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_hash_one, hash_candidates):
                if item is not None:
                    p, st, digest = item
                    by_digest[(int(st.st_size), digest)].append((p, st))

    dup_groups = 0
    dup_files = 0
    reclaimable_bytes = 0
    linked_files = 0
    skipped_files = 0
    freed_bytes = 0
    journal_path: Path | None = None
    records: list[dict] = []

    for (_, digest), items in sorted(by_digest.items(), key=lambda kv: -kv[0][0] * len(kv[1])):
        unique_inodes = {_inode_key(st) for _, st in items}
        if len(items) < 2 or (len(unique_inodes) < 2 and None not in unique_inodes):
            continue
        # Prefer an already-compressed canonical file, else oldest mtime, else path order.
        items.sort(
            key=lambda pair: (
                0 if bool(getattr(pair[1], "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED) else 1,
                pair[1].st_mtime_ns,
                str(pair[0]),
            )
        )
        canonical, canon_st = items[0]
        canon_ino = _inode_key(canon_st)
        targets = [
            (p, st)
            for p, st in items[1:]
            if canon_ino is None or _inode_key(st) != canon_ino
        ]
        if not targets:
            continue
        dup_groups += 1
        dup_files += len(targets)
        for p, st in targets:
            reclaimable_bytes += ptz_storage.allocated(p, st)

        if not apply:
            continue

        # Compress canonical before linking while nlink == 1 so shared extents stay compact.
        if (
            os.name == "nt"
            and canon_st.st_nlink == 1
            and not bool(getattr(canon_st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED)
        ):
            entry = ptz_storage.Entry(
                path=canonical,
                size=int(canon_st.st_size),
                disk=ptz_storage.allocated(canonical, canon_st),
                mtime=int(canon_st.st_mtime_ns),
                compressed=False,
            )
            try:
                _pack_file(root, entry)
            except (OSError, RuntimeError):
                pass

        for dup, dup_st in targets:
            row = {
                "canonical": canonical.relative_to(root).as_posix(),
                "duplicate": dup.relative_to(root).as_posix(),
                "sha256": digest,
                "disk_before": ptz_storage.allocated(dup, dup_st),
            }
            tmp = dup.parent / f".dedup_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp"
            try:
                now_st = dup.lstat()
                if (
                    ptz_storage.linked(now_st)
                    or now_st.st_size != dup_st.st_size
                    or now_st.st_mtime_ns != dup_st.st_mtime_ns
                    or _file_sha256(dup) != digest
                    or _file_sha256(canonical) != digest
                ):
                    row["skipped"] = "changed during dedup"
                    skipped_files += 1
                else:
                    os.link(canonical, tmp)
                    tmp.replace(dup)
                    linked_files += 1
                    freed_bytes += row["disk_before"]
                    row["status"] = "linked"
            except OSError as exc:
                row["skipped"] = str(exc)
                skipped_files += 1
            finally:
                tmp.unlink(missing_ok=True)
            records.append(row)

    if apply and records:
        journal_path = _receipt_dir(root) / f"dedup_{_stamp()}.jsonl"
        with journal_path.open("x", encoding="utf-8") as log:
            for row in records:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "apply": bool(apply),
        "duplicate_groups": dup_groups,
        "duplicate_files": dup_files,
        "reclaimable_gib": round(reclaimable_bytes / GIB, 3),
        "linked_files": linked_files,
        "skipped_files": skipped_files,
        "freed_gib": round(freed_bytes / GIB, 3),
        "journal": None if journal_path is None else str(journal_path),
    }


def _safe_candidate(path, data, quiet_hours):
    return (not locked_above(path, data) and not busy(path)
            and (not quiet_hours or idle_tree(path.parent, hours=quiet_hours, recursive=False)))


def _gc_skins(data_root: Path, *, keep_skins: int, min_age_hours: float, apply: bool,
              quiet_hours=0, pins=None) -> dict:
    cutoff = time.time() - max(0.0, float(min_age_hours)) * 3600.0
    removed: list[str] = []
    freed = 0
    keep_n = max(0, int(keep_skins))

    for prog_root in _programme_roots(data_root):
        # 1. Per-trial review skin.npy files (only when a sibling parameter .npz exists).
        review_dir = prog_root / "body" / "review"
        if review_dir.is_dir():
            candidates: list[tuple[float, int, Path]] = []
            for skin in review_dir.glob("*/skin.npy"):
                if not skin.is_file() or ptz_storage.linked(skin.lstat()):
                    continue
                trial = skin.parent
                if _MILESTONE_DIR_RE.match(trial.name):
                    continue
                has_param = (trial / f"{trial.name}.npz").is_file() or any(
                    f.is_file() and f.stat().st_size > 1024 for f in trial.glob("*.npz")
                )
                if not has_param:
                    continue
                st = skin.lstat()
                candidates.append((st.st_mtime, ptz_storage.allocated(skin, st), skin))
            candidates.sort(key=lambda row: row[0], reverse=True)
            for idx, (mtime, disk, skin) in enumerate(candidates):
                if (idx < keep_n or mtime > cutoff or (pins and pins.protects(skin))
                        or not _safe_candidate(skin, data_root, quiet_hours)):
                    continue
                if apply:
                    try:
                        skin.unlink()
                    except PermissionError:
                        continue
                removed.append(skin.relative_to(data_root).as_posix())
                freed += disk

        # 2. Content-addressed hot skin caches.
        hot_dir = prog_root / "body" / ".skin_cache"
        if hot_dir.is_dir():
            hot_items: list[tuple[float, int, Path]] = []
            for skin in hot_dir.glob("skin_*.npy"):
                if not skin.is_file() or ptz_storage.linked(skin.lstat()):
                    continue
                st = skin.lstat()
                hot_items.append((st.st_mtime, ptz_storage.allocated(skin, st), skin))
            hot_items.sort(key=lambda row: row[0], reverse=True)
            for idx, (mtime, disk, skin) in enumerate(hot_items):
                if (idx < keep_n or mtime > cutoff or (pins and pins.protects(skin))
                        or not _safe_candidate(skin, data_root, quiet_hours)):
                    continue
                if apply:
                    try:
                        skin.unlink()
                        skin.with_suffix(".sha256").unlink(missing_ok=True)
                    except PermissionError:
                        continue
                removed.append(skin.relative_to(data_root).as_posix())
                freed += disk

    return {"count": len(removed), "freed_gib": round(freed / GIB, 3), "paths": removed}


def _gc_crops(data_root: Path, *, min_age_hours: float, apply: bool) -> dict:
    cutoff = time.time() - max(0.0, float(min_age_hours)) * 3600.0
    removed: list[str] = []
    freed = 0
    for prog_root in _programme_roots(data_root):
        crops = prog_root / "body" / "prior" / "crops.npz"
        prior = prog_root / "body" / "prior" / "camera_prior.npz"
        if not (crops.is_file() and prior.is_file()):
            continue
        st = crops.lstat()
        if ptz_storage.linked(st) or st.st_mtime > cutoff:
            continue
        if prior.lstat().st_mtime < st.st_mtime or not _safe_candidate(crops, data_root, 0):
            continue
        disk = ptz_storage.allocated(crops, st)
        if apply:
            try:
                crops.unlink()
            except PermissionError:
                continue
        removed.append(crops.relative_to(data_root).as_posix())
        freed += disk
    return {"count": len(removed), "freed_gib": round(freed / GIB, 3), "paths": removed}


def _gc_tmp(data_root: Path, *, tmp_hours: float, apply: bool, quiet_hours=0) -> dict:
    cutoff = time.time() - max(0.0, float(tmp_hours)) * 3600.0
    removed: list[str] = []
    freed = 0

    for bucket in (data_root / "tmp", data_root / "cache" / "pytest_tmp"):
        if not bucket.is_dir() or ptz_storage.linked(bucket.lstat()):
            continue
        for child in list(bucket.iterdir()):
            try:
                st = child.lstat()
            except OSError:
                continue
            if (ptz_storage.linked(st) or st.st_mtime > cutoff or lock_marker(child)
                    or locked_above(child, data_root)):
                continue
            if stat.S_ISDIR(st.st_mode):
                size = 0
                newest = st.st_mtime
                for p, info in ptz_storage.walk(child):
                    if info is not None:
                        size += ptz_storage.allocated(p, info)
                        newest = max(newest, info.st_mtime)
                if newest > cutoff or not idle_tree(child, hours=quiet_hours):
                    continue
                if apply:
                    shutil.rmtree(child, ignore_errors=True)
                    if child.exists():
                        continue
                removed.append(child.relative_to(data_root).as_posix())
                freed += size
            elif stat.S_ISREG(st.st_mode):
                if not _safe_candidate(child, data_root, quiet_hours):
                    continue
                disk = ptz_storage.allocated(child, st)
                if apply:
                    try:
                        child.unlink()
                    except PermissionError:
                        continue
                removed.append(child.relative_to(data_root).as_posix())
                freed += disk

    events_dir = data_root / "events"
    if events_dir.is_dir():
        for path, info in ptz_storage.walk(events_dir):
            if info is None or info.st_mtime > cutoff:
                continue
            name = path.name
            is_orphan = (
                name.endswith(".partial")
                or (name.startswith(".dedup_") and name.endswith(".tmp"))
                or (name.startswith(".skin_") and name.endswith(".tmp.npy"))
            )
            if not is_orphan or not _safe_candidate(path, data_root, quiet_hours):
                continue
            disk = ptz_storage.allocated(path, info)
            if apply:
                try:
                    path.unlink()
                except PermissionError:
                    continue
            removed.append(path.relative_to(data_root).as_posix())
            freed += disk

    return {"count": len(removed), "freed_gib": round(freed / GIB, 3), "paths": removed}


def _summary(items, root=None):
    return dict(count=len(items), freed_gib=round(sum(size for _, size in items) / GIB, 3),
                paths=[p.relative_to(root).as_posix() if root else str(p) for p, _ in items])


def _has_delivery(render):
    """Only discard a single-track intermediate after its replacement exists."""
    import av

    def tracks(path):
        try:
            with av.open(str(path)) as video:
                return [v.frames for v in video.streams.video if v.frames > 0]
        except (OSError, ValueError):
            return []

    original = tracks(render)
    if len(original) != 1:
        return False
    for other in render.parent.glob("*.mp4"):
        if (other == render or other.name.startswith(".") or ".pending." in other.name
                or other.resolve() != other or other.stat().st_mtime < render.stat().st_mtime):
            continue
        streams = tracks(other)
        if len(streams) >= 2 and original[0] in streams:
            return True
    return False


def _gc_renders(data, pins, *, apply, quiet_hours, extra=()):
    removed = []
    for root in (data / "events", *extra):
        if not root.is_dir() or root.resolve() != root:
            continue
        for render in root.rglob("render.mp4"):
            if (render.is_file() and not pins.protects(render)
                    and _safe_candidate(render, root, quiet_hours) and _has_delivery(render)):
                size = ptz_storage.allocated(render, render.stat())
                if apply:
                    try:
                        render.unlink()
                    except PermissionError:
                        continue
                removed.append((render, size))
    return _summary(removed)


def _frames(data, *, hours, quiet_hours, apply):
    root = data / "cache/decoded_frames"
    if not root.is_dir() or root.resolve() != root or (quiet_hours and locked_above(root, data)):
        return []
    return HotFrameCache(root).evict_expired(max_age_hours=hours, quiet_hours=quiet_hours, apply=apply)


def task_gc(project, home, shared):
    """On exit, do not scan the shared event archive or run mesh/NPZ analyses."""
    data = home / "data"
    roots = {data, shared}
    roots.update(p for p in (shared / "workbench/tasks").glob("*/data")
                 if p.resolve() == p and (p.parent / "ready.json").is_file())
    frames = [item for root in roots for item in _frames(root, hours=0, quiet_hours=0, apply=True)]
    pins = live_references(MeshStore(project, data))
    return dict(decoded_frames=_summary(frames),
                renders=_gc_renders(data, pins, apply=True, quiet_hours=0, extra=(home / "out",)),
                skins=_gc_skins(data, keep_skins=2, min_age_hours=2, apply=True, pins=pins),
                tmp=_gc_tmp(data, tmp_hours=24, apply=True),
                task_tmp=_gc_tmp(home, tmp_hours=24, apply=True))


def review_inventory(project, data, pins, *, keep=2):
    reviews = []
    for root in _programme_roots(data):
        scope = Programme(project, data, root.parents[1].name, root.name)
        kept, cold = review_slots(scope, pins, keep=keep)
        if kept or cold:
            reviews.append(dict(event=scope.event, programme=scope.programme,
                                kept=sorted(p.relative_to(data).as_posix() for p in kept),
                                candidates=sorted(p.relative_to(data).as_posix() for p in cold)))
    return reviews


def run_gc(project_root, data_root, *, apply=False, max_results3d_gib=None, keep_skins=2,
           min_age_hours=2.0, frame_cache_hours=0.0, tmp_hours=24.0, prune_crops=False,
           keep_reviews=2, quiet_hours=0.0):
    """Collect disposable caches. Older review movies require a verified vault receipt."""
    project, data = Path(project_root).resolve(), Path(data_root).resolve()
    store = MeshStore(project, data)
    pins = _cold_references(project, data)
    limit = mesh_limit_gib() if max_results3d_gib is None else max_results3d_gib
    evicted = evict_results3d_lru(store, max_gib=limit, apply=apply, quiet_hours=quiet_hours)
    mesh = _summary(evicted)
    mesh.update(retired_count=len(evicted), limit_gib=limit)
    root = data / "cache/results3d"
    if root.is_dir() and root.resolve() == root:
        total = sum(st.st_size for _, st in ptz_storage.walk(root) if st)
        remaining = total if apply else total - sum(size for _, size in evicted)
        mesh.update(remaining_bytes=max(0, remaining), over_limit=remaining > limit * GIB)
    frames = _frames(data, hours=frame_cache_hours, quiet_hours=quiet_hours, apply=apply)
    result = dict(apply=bool(apply), data_root=str(data), results3d=mesh,
                  decoded_frames=_summary(frames),
                  skins=_gc_skins(data, keep_skins=keep_skins, min_age_hours=min_age_hours,
                                  apply=apply, quiet_hours=quiet_hours, pins=pins),
                  renders=_gc_renders(data, pins, apply=apply, quiet_hours=quiet_hours),
                  crops=_gc_crops(data, min_age_hours=min_age_hours, apply=apply) if prune_crops else _summary([]),
                  tmp=_gc_tmp(data, tmp_hours=tmp_hours, apply=apply, quiet_hours=quiet_hours),
                  reviews=review_inventory(project, data, pins, keep=keep_reviews), receipt=None)
    result["estimated_freed_gib"] = round(sum(row["freed_gib"] for row in result.values()
                                              if isinstance(row, dict)), 3)
    if apply:
        receipt = _receipt_dir(data) / f"gc_{_stamp()}.json"
        result["receipt"] = str(receipt)
        receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _eligible_files(paths, data, *, hours, quiet_hours, skipped):
    """Check each containing directory once. Consult open handles even on a dry run."""
    cutoff = time.time() - hours * 3600
    pending = defaultdict(list)
    for path in paths:
        if path.is_file() and (not hours or path.stat().st_mtime <= cutoff):
            pending[path.parent].append(path)
    for folder, files in pending.items():
        if locked_above(files[0], data) or not idle_tree(folder, hours=quiet_hours, recursive=False):
            skipped.append(str(folder))
            continue
        for path in files:
            if path.resolve() == path:
                yield path


def _trial_dir(path):
    """Only generated, versioned trial trees, never observation, model or original-media roots."""
    parts = path.parts
    if len(parts) < 2:
        return None
    if re.fullmatch(r"(?:auto|fit|trial|history|joint)_[\w.-]+", parts[0], re.I):
        return Path(parts[0])
    if len(parts) < 3:
        return None
    if (parts[0] in ("runs", "trials", "history") or
            (parts[0] == "body" and re.fullmatch(r"trajectory_v\d+|trial_[\w.-]+", parts[1], re.I))):
        return Path(*parts[:2])
    return None


def _programme_path(scope, value):
    """Resolve DB locations and registration paths without following links outside managed roots."""
    if not isinstance(value, str) or not value or "://" in value:
        return None
    value = value.replace("\\", "/")
    path = Path(value)
    if value.startswith(("data/", "repo/")):
        namespace, _, name = value.partition("/")
        path = (scope.data if namespace == "data" else scope.project) / name
    elif value.startswith("events/"):
        path = scope.data / path
    elif not path.is_absolute():
        path = scope.runtime / path
    if ".." in path.parts or not (path.is_relative_to(scope.data) or path.is_relative_to(scope.project)):
        return None
    return path


def _protect_run(pins, scope, path):
    """A nested packet, export or review belongs to the enclosing programme run."""
    if path is None or not path.is_relative_to(scope.data):
        return
    pins.files.add(path)
    if not path.is_relative_to(scope.runtime):
        return
    rel = path.relative_to(scope.runtime)
    if not rel.parts:
        return
    # A folder reference such as runs/v6 must be handled like runs/v6/result.npz.
    trial = _trial_dir(rel / "_")
    if trial:
        pins.folders.add(scope.runtime / trial)
    elif rel.parts[0] not in ("body", "runs", "review", "history", "trials"):
        pins.folders.add(scope.runtime / rel.parts[0])
    elif len(rel.parts) > 2 or (len(rel.parts) == 2 and not path.suffix):
        pins.folders.add(scope.runtime.joinpath(*rel.parts[:2]))


def _camera_locations(doc):
    """Collect source/output roots and explicit paths, including nested full-review media."""
    if isinstance(doc, list):
        for item in doc:
            yield from _camera_locations(item)
    elif isinstance(doc, dict):
        for key, value in doc.items():
            if isinstance(value, str):
                if (key in {"path", "output", "data_relative", "qa_root", "source_run", "artifact"}
                        or value.lower().endswith((".npz", ".mp4", ".npy", ".json", ".csv"))):
                    yield value
            else:
                yield from _camera_locations(value)


def _cold_references(project, data):
    """Extend retention for archival only. These files do not permanently pin viewer meshes."""
    pins = live_references(MeshStore(project, data))
    for (event, programme), row in pins.rows.items():
        scope = Programme(project, data, event, programme)
        for section in ("candidates", "history"):
            for item in row.get(section, []):
                for field in ("origin", "packet", "path"):
                    path = _programme_path(scope, item.get(field))
                    if path is None:
                        continue
                    if section == "candidates":
                        _protect_run(pins, scope, path)
                    else:
                        # A historical packet does not reserve its trial's other derived files.
                        pins.files.add(path)
        evidence = row.get("evidence", {})
        for label in ("相机参数", "公开相机参数", "相机登记"):
            ref = evidence.get(label)
            if not ref:
                continue
            path = _programme_path(scope, ref.get("path"))
            _protect_run(pins, scope, path)
            if label != "相机登记":
                continue
            # A concurrent re-registration may change the entire source run. Wait for a fresh snapshot.
            raw = path.read_bytes() if path and path.resolve() == path and path.is_file() else None
            if raw is None or (ref.get("sha256") and hashlib.sha256(raw).hexdigest() != ref["sha256"]):
                pins.programmes.discard((event, programme))
                pins.folders.add(scope.runtime)
                continue
            for value in _camera_locations(json.loads(raw)):
                _protect_run(pins, scope, _programme_path(scope, value))
    return pins


def _trials(scope, pins, quiet_hours, skipped, age):
    if (scope.event, scope.programme) not in pins.programmes:
        skipped.append(f"{scope.event}/{scope.programme}: missing or conflicted programme-db row")
        return
    groups = defaultdict(list)
    cutoff = time.time() - age * 3600
    for path, st in ptz_storage.walk(scope.runtime):
        if not st or (age and st.st_mtime > cutoff) or path.suffix.lower() != ".npz":
            continue
        rel = path.relative_to(scope.runtime)
        trial = _trial_dir(rel)
        if (trial is not None and not set(rel.parts) & {"events", "inputs", "raw", "source", "observations", "obs"}
                and not any(part.startswith("pytest-") for part in rel.parts)):
            groups[scope.runtime / trial].append(path)
    for folder, files in groups.items():
        if (any(p.is_relative_to(folder) for p in pins.parameters | pins.folders | pins.media)
                or pins.protects(folder) or _MILESTONE_DIR_RE.match(folder.name)
                or (scope.event, scope.programme, folder.name) in pins.names):
            continue
        if quiet_hours and not idle_tree(folder, hours=max(age, quiet_hours)):
            skipped.append(str(folder))
            continue
        yield from (path for path in files if path not in pins.files)


def _programme_groups(project, data, *, programme=None, event=None, category=None, relative=None,
                      keep=2, review_hours=0, trial_hours=0, quiet_hours=0, skipped=None):
    from .archive_vault import REVIEWS, TRIALS

    skipped = skipped if skipped is not None else []
    pins = _cold_references(project, data)
    roots = [r for r in _programme_roots(data) if (not event or r.parents[1].name == event)
             and (not programme or r.name == programme)
             and (relative is None or relative.is_relative_to(r) or r.is_relative_to(relative))]
    if programme and len(roots) != 1:
        raise ValueError("Select a unique programme with --event and --programme")
    for root in roots:
        scope = Programme(project, data, root.parents[1].name, root.name)
        key = f"{scope.event}/{scope.programme}"
        if quiet_hours and (scope.event, scope.programme) not in pins.programmes:
            skipped.append(f"{key}: missing, stale or conflicted programme-db registration")
            continue
        for kind, age in ((REVIEWS, review_hours), (TRIALS, trial_hours)):
            if category and category != kind:
                continue
            if kind == REVIEWS:
                _, candidates = review_slots(scope, pins, keep=keep)
            else:
                candidates = _trials(scope, pins, quiet_hours, skipped, age)
            selected = (p for p in candidates if relative is None or p.is_relative_to(relative))
            items = list(_eligible_files(selected, data, hours=age, quiet_hours=max(age, quiet_hours),
                                         skipped=skipped))
            if items:
                yield kind, key, items


def _topic_files(root, data, *, quiet_hours, skipped):
    from .experiments import excluded

    if root.relative_to(data).parts[0].lower() not in {"audit", "audits", "video_production", "exports", "diagnostics"}:
        raise ValueError("Use a derived programme path or a topic under audit, audits, video_production, exports or diagnostics")
    if not root.exists():
        raise FileNotFoundError(root)
    paths = [root] if root.is_file() else (p for p, st in ptz_storage.walk(root) if st)
    allowed = {".npz", ".npy", ".mp4", ".mov", ".mkv", ".webm", ".wav", ".png", ".jpg", ".jpeg",
               ".json", ".csv", ".zip", ".zst", ".bin", ".glb", ".blend", ".m4a", ".mp3", ".webp"}
    selected = (p for p in paths if p.suffix.lower() in allowed and not excluded(str(p.relative_to(data)))
                and not set(part.lower() for part in p.relative_to(data).parts) & {"raw", "originals", "inputs", "source"}
                and p.stem.lower() not in {"raw", "original", "source", "full_source", "broadcast"})
    return list(_eligible_files(selected, data, hours=0, quiet_hours=quiet_hours, skipped=skipped))


def _backup_sources(project, vault, *, quiet_hours, skipped):
    from .archive_vault import DISASTER
    from .experiments import excluded

    data = vault.data
    snapshots = {}
    for receipt in sorted(vault.receipts(), key=lambda r: r["checked_at"]):
        if receipt["category"] == DISASTER and receipt["remote"] == vault.remote:
            snapshots.update({row["path"]: row["sha256"] for row in receipt["files"]})
    selected = {}
    inspected = {}

    def include(path, root, name):
        if (not path.is_file() or path.resolve() != path or excluded(name)
                or path.stat().st_size > 16 * MIB or lock_marker(path)):
            return
        if path.parent not in inspected:
            inspected[path.parent] = (not locked_above(path, root) and not busy(path)
                                      and (not quiet_hours or idle_tree(path.parent, hours=quiet_hours, recursive=False)))
            if not inspected[path.parent]:
                skipped.append(str(path.parent))
        if inspected[path.parent] and snapshots.get(name) != _file_sha256(path):
            selected[name] = path

    for folder in (data / "workbench/programmes", data / "workbench/releases"):
        if folder.is_dir() and folder.resolve() == folder:
            for path, st in ptz_storage.walk(folder):
                if st and path.suffix.lower() in {".json", ".jsonl", ".csv", ".md", ".txt"}:
                    include(path, data, path.relative_to(data).as_posix())
    for pattern in ("*/body_fit_continuation.json", "*/public_results.json", "*/programmes/*/*.json"):
        for path in (project / "events").glob(pattern):
            include(path, project, "recovery/repo/" + path.relative_to(project).as_posix())
    # Back up verified cold indexes too. Exclude backup receipts to avoid recursive churn.
    for record in vault.receipts():
        if record["category"] != DISASTER:
            path = vault.home / (record["id"] + ".json")
            if not quiet_hours or time.time() - path.stat().st_mtime >= quiet_hours * 3600:
                include(path, data, path.relative_to(data).as_posix())
    # Read refs only. Restore under recovery/, never into the live Git repository.
    git = data / ".git"
    if not git.is_dir() and (project / ".git").is_dir():
        git = project / ".git"
    if git.is_dir() and git.resolve() == git:
        for path in [git / "HEAD", git / "packed-refs", *(git / "refs").rglob("*")]:
            include(path, git, "recovery/git/" + path.relative_to(git).as_posix())
    return selected


def archive_selection(project, vault, *, apply=False, upload_only=False, programme=None, event=None,
                      relative=None, category=None, keep_indexes=True, keep=2, quiet_hours=0,
                      review_hours=0, trial_hours=0, automatic=False, skipped=None, budget=None):
    from .archive_vault import DISASTER, TRIALS, local_path

    data = vault.data
    skipped = skipped if skipped is not None else []
    if category == DISASTER:
        if relative or programme or event:
            raise ValueError("Disaster recovery uses the fixed metadata selection")
        files = _backup_sources(project, vault, quiet_hours=quiet_hours, skipped=skipped)
        batch = vault.archive(files, category, apply=apply, budget=budget) if files else None
        return [batch] if batch else []
    if not automatic and not (relative or programme):
        raise ValueError("Select --path or --programme")
    root = local_path(data, relative.replace("\\", "/")) if relative else None
    topic = root is not None and not root.is_relative_to(data / "events")
    if root and not topic and not root.exists():
        raise FileNotFoundError(root)
    if topic and (programme or event):
        raise ValueError("Choose a topic or programme, not both")

    def groups(key=None, kind=None):
        if topic:
            pins = _cold_references(project, data)
            files = [p for p in _topic_files(root, data, quiet_hours=quiet_hours, skipped=skipped)
                     if not pins.protects(p)]
            if files:
                yield category or TRIALS, None, files
        else:
            ev, prog = key.split("/") if key else (event, programme)
            yield from _programme_groups(project, data, programme=prog, event=ev, category=kind or category,
                                         relative=root, keep=keep, review_hours=review_hours, trial_hours=trial_hours,
                                         quiet_hours=quiet_hours, skipped=skipped)

    reports = []
    for kind, key, paths in groups():
        def eligible(checksums):
            if automatic and _active_tasks(data):
                skipped.append(f"{key}: a new task started during archive")
                return set()
            pins = _cold_references(project, data)
            return {p for _, _, items in groups(key, kind) for p in items if not pins.protects(p)
                    and checksums.get(p) not in pins.hashes}

        sources = {p.relative_to(data).as_posix(): p for p in paths}
        batch = vault.archive(sources, kind, programme=key, apply=apply, budget=budget,
                              eligible=None if upload_only else eligible, keep_indexes=keep_indexes)
        if batch:
            reports.append(batch)
    return reports


def _active_tasks(data):
    return any(busy(path) for path in (data / "workbench/tasks").glob("*/.running/*.lock"))


def maintain(project, vault, *, apply=False, review_days=2, trial_days=7, keep=2, growth_gib=5,
             max_archive_gib=20.0):
    """An unattended pass is always more conservative than the immediate task exit hook."""
    from .archive_vault import DISASTER, UploadBudget
    from .experiments import publish, stamp
    from .viewer3d.cache_use import file_lock
    from contextlib import nullcontext

    if any(not math.isfinite(n) or n < 0 for n in (review_days, trial_days, growth_gib, keep, max_archive_gib)):
        raise ValueError("Invalid retention, growth or upload threshold")
    budget = UploadBudget(int(max_archive_gib * GIB) if max_archive_gib else None)
    data = vault.data
    if not data.is_dir() or data.is_relative_to(project):
        raise ValueError("Expected an external, configured data directory")
    home = data / "maintenance/storage"
    if home.resolve() != home:
        raise ValueError("Redirected maintenance directory")
    if apply:
        home.mkdir(parents=True, exist_ok=True)
    lock = home / ".maintain.lock"
    report = dict(started=stamp(), apply=apply, quiet_hours=2, skipped=[], warnings=[], errors=[],
                  max_archive_gib=max_archive_gib, archive_budget=budget.report(),
                  review_hours=max(2, review_days * 24), trial_hours=max(2, trial_days * 24), keep_reviews=keep,
                  free_before_bytes=shutil.disk_usage(data).free)
    with file_lock(lock, blocking=False) if apply else nullcontext(not busy(lock)) as idle:
        if (not idle or busy(data / ".body-review-publication.lock") or busy(vault.home / ".transfer.lock")
                or _active_tasks(data)):
            return dict(report, skipped=["Active task, publication or maintenance lock"], finished=stamp())
        last = home / "latest.json"
        if last.is_file():
            try:
                previous = json.loads(last.read_bytes())
                growth = previous["free_after_bytes"] - report["free_before_bytes"]
                report["volume_growth_bytes"] = growth
                if growth > growth_gib * GIB:
                    report["warnings"].append(f"Volume grew by {growth} bytes since the last inspection")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                report["warnings"].append(f"Cannot read previous inspection: {exc}")
        if report["free_before_bytes"] < 150 * GIB:
            report["warnings"].append("Low disk space (<150 GiB)")
        try:
            report["gc"] = run_gc(project, data, apply=apply, quiet_hours=2, keep_reviews=keep)
            report["gc"]["vault_staging"] = vault.stale_staging(apply=apply)
            task_frames = []
            for ready in (data / "workbench/tasks").glob("*/ready.json"):
                root = ready.parent / "data"
                if root.resolve() == root and not locked_above(root, data):
                    task_frames.extend(_frames(root, hours=0, quiet_hours=2, apply=apply))
            report["gc"]["task_frames"] = _summary(task_frames)
            if report["gc"]["results3d"].get("over_limit"):
                report["warnings"].append("Mesh cache remains over budget after protecting active or busy entries")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            report["errors"].append(f"gc: {exc}")
        for stage, category in (("cold", None), ("backup", DISASTER)):
            try:
                report[stage] = archive_selection(project, vault, apply=apply, automatic=True, category=category,
                                                  review_hours=24 * review_days, trial_hours=24 * trial_days,
                                                  quiet_hours=2, keep=keep, skipped=report["skipped"], budget=budget)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                report["errors"].append(f"{stage}: {exc}")
        if budget.oversized_count:
            report["warnings"].append("Some files exceed the daily upload budget. Increase --max-archive-gib "
                                      "or use storage archive for those files.")
        report.update(archive_budget=budget.report(), finished=stamp(), free_after_bytes=shutil.disk_usage(data).free,
                      skipped=sorted(set(report["skipped"])))
        if apply:
            receipt = home / f"maintain_{_stamp()}.json"
            report["receipt"] = str(receipt)
            publish(receipt, report)
            publish(last, report)
        return report


def run(args) -> dict:
    project_root = Path(args.project_root).expanduser().resolve() if getattr(args, "project_root", None) else Path.cwd().resolve()
    data_root = Path(args.data_root).expanduser().resolve() if getattr(args, "data_root", None) else AssetStore(project_root).data
    action = args.storage_action
    if action in {"archive", "fetch", "maintain"}:
        from .archive_vault import Vault
        if not data_root.is_dir() or data_root.is_relative_to(project_root):
            raise ValueError("Expected an external, configured data directory")
        vault = Vault.configured(project_root, data_root, remote=args.remote, tps=args.tpslimit,
                                 volume_gib=getattr(args, "volume_gib", None))
        if action == "fetch":
            if args.event and not args.programme:
                raise ValueError("Use --event with --programme")
            programme = f"{args.event}/{args.programme}" if args.event else args.programme
            return vault.fetch(archive_id=args.archive_id, programme=programme,
                               relative=args.path.replace("\\", "/") if args.path else None,
                               dry_run=args.dry_run, remote=args.remote or os.getenv("RINKSPACE_RCLONE_REMOTE"))
        if action == "maintain":
            return maintain(project_root, vault, apply=args.apply, review_days=args.review_days,
                            trial_days=args.trial_days, keep=args.keep_reviews, growth_gib=args.growth_gib,
                            max_archive_gib=args.max_archive_gib)
        skipped = []
        batches = archive_selection(project_root, vault, programme=args.programme, event=args.event,
                                    relative=args.path, category=args.category, apply=args.apply or args.upload_only,
                                    upload_only=args.upload_only, keep_indexes=not args.remove_indexes, skipped=skipped)
        return dict(batches=batches, skipped=skipped, dry_run=not (args.apply or args.upload_only))
    if action == "report":
        return report(data_root, top=args.top)
    if action == "inherit":
        return apply_inherit(data_root, target=args.target)
    if action == "compact":
        return compact_tree(
            data_root,
            target=args.target,
            min_mib=args.min_mib,
            max_mib=args.max_mib,
            min_age_hours=args.min_age_hours,
            workers=args.workers,
            apply=args.apply,
        )
    if action == "dedup":
        return dedup_programmes(
            data_root,
            min_mib=args.min_mib,
            min_age_hours=args.min_age_hours,
            workers=args.workers,
            apply=args.apply,
        )
    if action == "gc":
        return run_gc(
            project_root,
            data_root,
            apply=args.apply,
            max_results3d_gib=args.max_results3d_gib,
            keep_skins=args.keep_skins,
            keep_reviews=args.keep_reviews,
            min_age_hours=args.min_age_hours,
            frame_cache_hours=args.frame_cache_hours,
            tmp_hours=args.tmp_hours,
            prune_crops=args.prune_crops,
        )
    raise ValueError(f"Unknown storage action: {action}")
