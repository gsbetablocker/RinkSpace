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
    retire_interrupted_previews,
    retire_preview_meshes,
)
from .storage import AssetStore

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
        if prog.is_dir() and not ptz_storage.linked(prog.lstat()):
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


def _discover_programmes(project_root: Path, data_root: Path) -> list[Programme]:
    found: set[tuple[str, str]] = set()
    for base in (project_root / "events", data_root / "events"):
        if not base.is_dir():
            continue
        for prog in base.glob("*/programmes/*"):
            if prog.is_dir() and not ptz_storage.linked(prog.lstat()):
                found.add((prog.parents[1].name, prog.name))
    return [Programme(project_root, data_root, ev, pr) for ev, pr in sorted(found)]


def _gc_skins(data_root: Path, *, keep_skins: int, min_age_hours: float, apply: bool) -> dict:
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
                if idx < keep_n or mtime > cutoff:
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
                if idx < keep_n or mtime > cutoff:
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
        if prior.lstat().st_mtime < st.st_mtime:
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


def _gc_tmp(data_root: Path, *, tmp_hours: float, apply: bool) -> dict:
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
            if ptz_storage.linked(st) or st.st_mtime > cutoff:
                continue
            if stat.S_ISDIR(st.st_mode):
                size = 0
                newest = st.st_mtime
                for p, info in ptz_storage.walk(child):
                    if info is not None:
                        size += ptz_storage.allocated(p, info)
                        newest = max(newest, info.st_mtime)
                if newest > cutoff:
                    continue
                if apply:
                    shutil.rmtree(child, ignore_errors=True)
                    if child.exists():
                        continue
                removed.append(child.relative_to(data_root).as_posix())
                freed += size
            elif stat.S_ISREG(st.st_mode):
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
            if not is_orphan:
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


def run_gc(
    project_root: Path,
    data_root: Path,
    *,
    apply: bool = False,
    max_results3d_gib: float = 12.0,
    keep_skins: int = 2,
    min_age_hours: float = 2.0,
    frame_cache_hours: float = 24.0,
    tmp_hours: float = 24.0,
    prune_crops: bool = False,
) -> dict:
    """Safely reclaim rebuildable caches (results3d, skin.npy, decoded_frames, stale tmp)."""
    project = Path(project_root).expanduser().resolve()
    data = Path(data_root).expanduser().resolve()
    mesh_store = MeshStore(project, data)

    results3d_retired: list[str] = []
    results3d_freed = 0
    results3d_sizes: dict[Path, int] = {}
    results3d_root = data / "cache" / "results3d"
    if results3d_root.is_dir():
        for meta in results3d_root.glob("*/*/metadata.json"):
            entry = meta.parent.resolve()
            size = 0
            for item in entry.iterdir():
                if item.is_file() and not ptz_storage.linked(item.lstat()):
                    try:
                        size += ptz_storage.allocated(item, item.lstat())
                    except OSError:
                        pass
            results3d_sizes[entry] = size
    if apply:
        retire_interrupted_previews(mesh_store)
    seen_retired: set[Path] = set()
    for prog in _discover_programmes(project, data):
        try:
            retired = retire_preview_meshes(prog, apply=apply)
        except (OSError, ValueError, KeyError):
            retired = []
        for entry in retired:
            resolved = entry.resolve()
            if resolved in seen_retired:
                continue
            seen_retired.add(resolved)
            results3d_retired.append(str(entry))
            results3d_freed += results3d_sizes.get(resolved, 0)

    lru_evicted = evict_results3d_lru(
        mesh_store,
        max_gib=max_results3d_gib,
        apply=apply,
        clean_interrupted=False,
    )
    for entry, size in lru_evicted:
        resolved = entry.resolve()
        if resolved not in seen_retired:
            seen_retired.add(resolved)
            results3d_retired.append(str(entry))
            results3d_freed += results3d_sizes.get(resolved, size)

    skins = _gc_skins(data, keep_skins=keep_skins, min_age_hours=min_age_hours, apply=apply)

    frame_cache = HotFrameCache(data / "cache" / "decoded_frames")
    frame_evicted = frame_cache.evict_expired(max_age_hours=frame_cache_hours, apply=apply)
    frames_result = {
        "count": len(frame_evicted),
        "freed_gib": round(sum(sz for _, sz in frame_evicted) / GIB, 3),
        "paths": [str(p) for p, _ in frame_evicted],
    }

    crops = (
        _gc_crops(data, min_age_hours=min_age_hours, apply=apply)
        if prune_crops
        else {"count": 0, "freed_gib": 0.0, "paths": []}
    )
    tmp_result = _gc_tmp(data, tmp_hours=tmp_hours, apply=apply)

    total_freed_gib = round(
        results3d_freed / GIB + skins["freed_gib"] + frames_result["freed_gib"] + crops["freed_gib"] + tmp_result["freed_gib"],
        3,
    )
    result = {
        "apply": bool(apply),
        "data_root": str(data),
        "results3d": {
            "retired_count": len(results3d_retired),
            "freed_gib": round(results3d_freed / GIB, 3),
            "paths": results3d_retired,
        },
        "skins": skins,
        "decoded_frames": frames_result,
        "crops": crops,
        "tmp": tmp_result,
        "estimated_freed_gib": total_freed_gib,
        "receipt": None,
    }
    if apply:
        receipt = _receipt_dir(data) / f"gc_{_stamp()}.json"
        result["receipt"] = str(receipt)
        receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run(args) -> dict:
    store = AssetStore(Path.cwd())
    data_root = Path(args.data_root).expanduser().resolve() if getattr(args, "data_root", None) else store.data
    project_root = Path(args.project_root).expanduser().resolve() if getattr(args, "project_root", None) else Path.cwd().resolve()
    action = args.storage_action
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
            min_age_hours=args.min_age_hours,
            frame_cache_hours=args.frame_cache_hours,
            tmp_hours=args.tmp_hours,
            prune_crops=args.prune_crops,
        )
    raise ValueError(f"Unknown storage action: {action}")
