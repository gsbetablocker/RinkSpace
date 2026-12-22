"""Inventory and lossless, in-place NTFS compression of generated PTZ data."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
import uuid

from .storage import AssetStore

MIB = 1 << 20
GIB = 1 << 30
PACKABLE = {".npz", ".npy", ".csv"}
DEFAULT_LOW_SPACE_GIB = 80.0
DEFAULT_SYSTEM_LOW_SPACE_GIB = 10.0


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def qa_root(store):
    root = store.event / "qa"
    if (
        not store.configured
        or not store.event.is_relative_to(store.data)
        or root.resolve() != root
        or linked(root.lstat())
        or not root.is_dir()
        or ".git" in (p.lower() for p in root.parts)
    ):
        raise ValueError("Expected an ordinary event QA directory under the configured data root")
    return root


def allocated(path, info):
    """Account for NTFS compression, or st_blocks on POSIX. Tiny files are approximate."""
    if os.name != "nt":
        return info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
    if not info.st_file_attributes & (stat.FILE_ATTRIBUTE_COMPRESSED | stat.FILE_ATTRIBUTE_SPARSE_FILE):
        return info.st_size
    high = ctypes.c_uint32()
    low = ctypes.windll.kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high)) & 0xFFFFFFFF
    if low == 0xFFFFFFFF:
        raise OSError(f"Cannot measure {path}")
    return (high.value << 32) | low


@dataclass(frozen=True)
class Entry:
    path: Path
    size: int
    disk: int
    mtime: int
    compressed: bool


def walk(root):
    """Avoid traversing links, junctions and Git metadata."""
    pending = [root]
    while pending:
        here = pending.pop()
        yield here, None
        with os.scandir(here) as reader:
            for item in reader:
                if item.name.lower() == ".git":
                    continue
                info = item.stat(follow_symlinks=False)
                if linked(info):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(item.path))
                elif stat.S_ISREG(info.st_mode):
                    yield Path(item.path), info


def inventory(root):
    for path, info in walk(root):
        if info is not None:
            compressed = bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED)
            yield Entry(path, info.st_size, allocated(path, info), info.st_mtime_ns, compressed)


def summary(root, entries):
    totals = Counter()
    for item in entries:
        totals[item.path.relative_to(root).parts[0]] += item.disk
    return dict(
        count=len(entries),
        logical=sum(x.size for x in entries),
        allocated=sum(totals.values()),
        free=shutil.disk_usage(root).free,
        groups=dict(totals.most_common()),
    )


def display(data):
    print(
        f"{data['count']} files, {data['logical']/GIB:.3f} GiB logical, "
        f"~{data['allocated']/GIB:.3f} GiB on disk, {data['free']/GIB:.3f} GiB free",
        flush=True,
    )
    for name, amount in list(data["groups"].items())[:10]:
        print(f"{amount/GIB:9.3f} GiB  {name}", flush=True)


def _win_handle(path, *, directory=False):
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
    create.restype = w.HANDLE
    # GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, OPEN_EXISTING, OPEN_REPARSE_POINT.
    flags = 0x00200000 | (0x02000000 if directory else 0)
    handle = create(str(path), 0xC0000000, 7 if directory else 1, None, 3, flags, None)
    if handle == w.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, w.HANDLE(handle)


def _open_for_compression(path):
    """Deny concurrent writes and renames. Never follow a replacement symlink."""
    import msvcrt

    kernel, handle = _win_handle(path)
    try:
        fd = msvcrt.open_osfhandle(handle.value, os.O_RDWR | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(fd, "r+b", buffering=0)


def _compress_handle(handle):
    from ctypes import wintypes as w

    control = ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl
    control.argtypes = (w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD, ctypes.POINTER(w.DWORD), w.LPVOID)
    control.restype = w.BOOL
    fmt, used = ctypes.c_ushort(1), w.DWORD()
    # FSCTL_SET_COMPRESSION, COMPRESSION_FORMAT_DEFAULT
    if not control(handle, 0x0009C040, ctypes.byref(fmt), ctypes.sizeof(fmt), None, 0, ctypes.byref(used), None):
        raise ctypes.WinError(ctypes.get_last_error())


def inherit(root):
    """Only set the default for new descendants. Existing file bytes and flags stay intact."""
    changed = 0
    for folder, info in walk(root):
        if info is not None:
            continue
        if linked(folder.lstat()) or folder.resolve() != folder:
            raise ValueError(f"Unsafe directory {folder}")
        if folder.stat().st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED:
            continue
        kernel, handle = _win_handle(folder, directory=True)
        try:
            _compress_handle(handle)
        finally:
            kernel.CloseHandle(handle)
        if not folder.stat().st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED:
            raise RuntimeError(f"Compression inheritance failed: {folder}")
        changed += 1
    return changed


def ensure_compressed_dir(folder: str | Path) -> bool:
    """Best-effort NTFS compression inheritance for a newly created output directory."""
    if os.name != "nt":
        return False
    target = Path(folder)
    try:
        if not target.is_dir():
            return False
        st = target.lstat()
        if linked(st) or target.resolve() != target:
            return False
        if getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED:
            return False
        kernel, handle = _win_handle(target, directory=True)
        try:
            _compress_handle(handle)
        finally:
            kernel.CloseHandle(handle)
        return bool(getattr(target.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED)
    except OSError:
        return False


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_or_copy(src: str | Path, dst: str | Path, *, replace: bool = False, verify: bool = False) -> str:
    """Hardlink an immutable file on the same volume, falling back to an atomic copy.

    Never mutates an existing hardlinked target in place: when replace=True, both
    hardlink and copy paths stage in the destination directory and swap via replace().
    """
    source, target = Path(src), Path(dst)
    src_stat = source.lstat()
    if linked(src_stat) or not stat.S_ISREG(src_stat.st_mode):
        raise ValueError(f"Expected an ordinary file to link or copy: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        dst_stat = target.lstat()
        if not linked(dst_stat) and dst_stat.st_ino == src_stat.st_ino and dst_stat.st_dev == src_stat.st_dev:
            return "hardlink"
        if not replace:
            raise FileExistsError(f"Destination already exists: {target}")
    if not replace:
        try:
            os.link(source, target)
            return "hardlink"
        except OSError:
            pass
        tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:10]}.partial"
        try:
            shutil.copyfile(source, tmp)
            if verify and _file_sha256(tmp) != _file_sha256(source):
                raise OSError(f"Incomplete copy of {source} to {target}")
            if os.name == "nt":
                tmp.rename(target)
            else:
                os.link(tmp, target)
                tmp.unlink(missing_ok=True)
            return "copy"
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:10]}.partial"
    try:
        try:
            os.link(source, tmp)
            mode = "hardlink"
        except OSError:
            shutil.copyfile(source, tmp)
            if verify and _file_sha256(tmp) != _file_sha256(source):
                raise OSError(f"Incomplete copy of {source} to {target}")
            mode = "copy"
        tmp.replace(target)
        return mode
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def check_free_space(
    path: str | Path,
    *,
    min_gib: float | None = None,
    system_min_gib: float | None = None,
) -> dict:
    """Report volume headroom and print a stderr warning when free space falls below threshold."""
    target = Path(path)
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    limit = float(os.environ.get("RINKSPACE_LOW_SPACE_GIB", DEFAULT_LOW_SPACE_GIB)) if min_gib is None else float(min_gib)
    sys_limit = (
        float(os.environ.get("RINKSPACE_SYSTEM_LOW_SPACE_GIB", DEFAULT_SYSTEM_LOW_SPACE_GIB))
        if system_min_gib is None
        else float(system_min_gib)
    )
    usage = shutil.disk_usage(probe)
    free_gib = usage.free / GIB
    warnings = []
    if free_gib < limit:
        warnings.append(
            f"[RinkSpace storage warning] Data volume free space is low: {free_gib:.2f} GiB < {limit:.1f} GiB ({probe}). "
            "Run `python -m rinkspace storage report` or `python -m rinkspace storage gc --apply`."
        )
    sys_free_gib = None
    if os.name == "nt":
        sys_drive = os.environ.get("SystemDrive", "C:") + "\\"
        try:
            sys_free_gib = shutil.disk_usage(sys_drive).free / GIB
            if sys_free_gib < sys_limit:
                warnings.append(
                    f"[RinkSpace storage warning] System drive {sys_drive} free space is low: "
                    f"{sys_free_gib:.2f} GiB < {sys_limit:.1f} GiB."
                )
        except OSError:
            pass
    for msg in warnings:
        print(msg, file=sys.stderr, flush=True)
    return dict(
        path=str(probe),
        free_bytes=usage.free,
        free_gib=free_gib,
        threshold_gib=limit,
        system_free_gib=sys_free_gib,
        system_threshold_gib=sys_limit,
        warnings=warnings,
    )


def checksum(stream):
    stream.seek(0)
    return hashlib.file_digest(stream, "sha256").hexdigest()


def eligible(entry, minimum):
    return entry.path.suffix.lower() in PACKABLE and not entry.compressed and entry.size >= minimum


def pack_one(root, item):
    import msvcrt

    path = item.path
    result = dict(file=path.relative_to(root).as_posix(), before=item.disk)
    if not eligible(item, 1) or path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Unsafe QA file {path}")
    try:
        with _open_for_compression(path) as stream:
            info = os.fstat(stream.fileno())
            if (
                linked(info)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size != item.size
                or info.st_mtime_ns != item.mtime
            ):
                return dict(result, skipped="linked or changed")
            result["sha256"] = checksum(stream)
            _compress_handle(msvcrt.get_osfhandle(stream.fileno()))
            if checksum(stream) != result["sha256"]:
                raise RuntimeError(f"QA contents changed during compression: {path}")
            result["after"] = allocated(path, path.stat())
    except OSError as exc:
        return dict(result, skipped=str(exc))
    return result


def journal_dir(store):
    folder = store.data / "maintenance" / "ptz_storage"
    if folder.resolve() != folder:
        raise ValueError("Unsafe QA journal directory")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def run(args):
    store = AssetStore(Path.cwd())
    root = qa_root(store)
    if args.workers < 1 or not math.isfinite(args.min_mib) or args.min_mib <= 0:
        raise ValueError("Positive worker count and size required")
    if (args.inherit or args.compact) and os.name != "nt":
        raise ValueError("In-place PTZ compression requires NTFS")
    if args.inherit:
        print("QA directories updated for new files:", inherit(root), flush=True)
    entries = list(inventory(root))
    before = summary(root, entries)
    display(before)
    jobs = sorted((x for x in entries if eligible(x, max(1, args.min_mib * MIB))), key=lambda x: -x.size)
    print(f"Eligible: {len(jobs)} files, {sum(x.disk for x in jobs)/GIB:.3f} GiB", flush=True)
    if not args.compact or not jobs:
        return 0
    file = journal_dir(store) / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl")
    print(file, flush=True)
    saved = skipped = 0
    start = time.monotonic()
    with file.open("x", encoding="utf-8", buffering=1) as stream:

        def log(row):
            print(json.dumps(row, ensure_ascii=False), file=stream)

        log(dict(root=str(root), before=before, planned=len(jobs)))
        with ThreadPoolExecutor(args.workers) as pool:
            # Keep the queue bounded so interruptions stop promptly.
            for i in range(0, len(jobs), 4 * args.workers):
                batch = jobs[i : i + 4 * args.workers]
                for row in pool.map(lambda entry: pack_one(root, entry), batch):
                    log(row)
                    if "skipped" in row:
                        skipped += 1
                    else:
                        saved += row["before"] - row["after"]
                if time.monotonic() - start > 25:
                    print(
                        f"{i + len(batch)}/{len(jobs)} saved {saved/GIB:.3f} GiB, " f"{skipped} skipped",
                        flush=True,
                    )
                    start = time.monotonic()
        after = summary(root, list(inventory(root)))
        log(dict(after=after, skipped=skipped, saved=saved))
        display(after)
        print(f"Verified {len(jobs)-skipped}, skipped {skipped}, saved {saved/GIB:.3f} GiB", flush=True)
    return 0 if not skipped else 1


# A command can use both thread pools and spawned processes. Account for
# publication under one lock; partial files do not replace a usable result.
_remaining = None


def set_budget(value):
    global _remaining
    _remaining = value


def pool_budget():
    return dict(initializer=set_budget, initargs=(_remaining,)) if _remaining is not None else {}


def _growth(size, path):
    return size - (path.stat().st_size if path.exists() else 0)


def check_growth(size, path):
    if _remaining is not None and _growth(size, path) > _remaining.value:
        raise RuntimeError(
            f"NPZ growth limit reached before publishing {path}. "
            "The current file is preserved. Resume with --resume after reviewing ptz-storage."
        )


@contextmanager
def staging(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def publish(temp, path, *, replace=True):
    def install():
        if replace:
            temp.replace(path)
        elif os.name == "nt":
            temp.rename(path)
        else:
            os.link(temp, path)

    if _remaining is None:
        install()
    else:
        with _remaining.get_lock():
            size = temp.stat().st_size
            check_growth(size, path)
            amount = _growth(size, path)
            install()
            _remaining.value -= amount


@contextmanager
def experiment(args):
    """Report the selected output only. Never traverse an arbitrary --out argument."""
    from multiprocessing import Value

    limit = args.max_new_npz_gib
    if limit is not None and not (math.isfinite(limit) and 0 <= limit < (1 << 33)):
        raise ValueError("--max-new-npz-gib must be a finite nonnegative GiB amount")
    store = AssetStore(Path.cwd())
    root = (store.data / args.out).resolve()
    measure = (
        store.configured
        and root.is_relative_to(store.data)
        and root != store.data
        and ".git" not in (part.lower() for part in root.parts)
    )

    def usage():
        return sum(x.disk for x in inventory(root)) if measure and root.is_dir() else 0

    before = usage()
    if measure:
        print(
            f"PTZ output {root} ~{before/GIB:.3f} GiB, volume free {shutil.disk_usage(store.data).free/GIB:.3f} GiB",
            flush=True,
        )
        check_free_space(store.data)
        if root.is_dir():
            ensure_compressed_dir(root)
    previous = _remaining
    set_budget(None if limit is None else Value("q", int(limit * GIB)))
    try:
        yield
    finally:
        set_budget(previous)
        if measure:
            after = usage()
            print(
                f"PTZ output ~{after/GIB:.3f} GiB, change {(after-before)/GIB:+.3f} GiB, "
                f"volume free {shutil.disk_usage(store.data).free/GIB:.3f} GiB",
                flush=True,
            )
