"""Coordinate open 3D players and reclamation within one mesh cache root."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time


@contextmanager
def file_lock(path, *, blocking=True):
    with path.open('a+b') as lock:
        if os.name != 'nt':
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True
            return

        import msvcrt
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as exc:
                if exc.errno != errno.EACCES:
                    raise
                if not blocking:
                    yield False
                    return
                time.sleep(.1)
        try:
            yield True
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _entry_gate(root, *, blocking=True):
    # One short-lived registration gate for a store, independent of the number of versions.
    parent = root.parent if root.parent.name == "results3d" else root
    return file_lock(parent / ".mesh-entries.lock", blocking=blocking)


@contextmanager
def cache_use(root: Path, *, reclaim=False, entry=None):
    # A rollback-journal read transaction is shared by all open players.
    # The OS releases it even on a crash. A collector never waits for a player.
    root.mkdir(parents=True, exist_ok=True)
    if entry is not None and (Path(entry).name != entry or entry in ("", ".", "..") or ":" in entry):
        raise ValueError("Invalid mesh cache entry")
    database = ".readers.sqlite" if entry is None else f".{entry}.readers.sqlite"
    connection = None
    deadline = time.monotonic() + 30
    try:
        while True:
            try:
                with _entry_gate(root, blocking=not reclaim) as idle:
                    if not idle:
                        yield False
                        return
                    root.mkdir(exist_ok=True)
                    connection = sqlite3.connect(root / database, timeout=0, check_same_thread=False)
                    connection.execute("BEGIN EXCLUSIVE" if reclaim else "BEGIN")
                    connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
                break
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                if reclaim:
                    yield False
                    return
                connection.close()
                connection = None
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.05)
        yield True
    finally:
        if connection is not None:
            connection.close()


def _unlink_idle_readers(path):
    if not path.exists():
        return
    connection = sqlite3.connect(path, timeout=0)
    try:
        connection.execute("BEGIN EXCLUSIVE")
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    finally:
        connection.close()
    path.unlink()


def retire_orphan_locks(root):
    """Release idle sidecars and empty cache buckets under the same gate used to open them."""
    keys = set()
    for file in root.iterdir():
        match = re.fullmatch(r"\.([\w-]+_[0-9a-f]{20})\.(?:lock|readers\.sqlite)", file.name)
        if match:
            keys.add(match[1])
    with _entry_gate(root):
        for name in keys:
            if any((root / (prefix + name)).exists() for prefix in ("", ".preparing_", ".retired_")):
                continue
            writer, readers = root / f".{name}.lock", root / f".{name}.readers.sqlite"
            if any(file.resolve() != file or (file.exists() and (not file.is_file() or file.stat().st_size))
                   for file in (writer, readers)):
                continue
            try:
                with file_lock(writer, blocking=False) as idle:
                    if not idle:
                        continue
                    _unlink_idle_readers(readers)
                writer.unlink(missing_ok=True)
            except (OSError, sqlite3.OperationalError):
                continue
        if root.parent.name == "results3d":
            readers = root / ".readers.sqlite"
            try:
                if all(f == readers and f.resolve() == f and f.is_file() and not f.stat().st_size
                       for f in root.iterdir()):
                    _unlink_idle_readers(readers)
                    root.rmdir()
            except (OSError, sqlite3.OperationalError):
                pass


MESH_ARRAYS = ("vertices.npy", "faces.npy", "state.npz")


def published_mesh_identity(path, catalog, variant, current, reader_module):
    """A registered replay selects the mesh reviewed with that result and its original baker."""
    if path.parent != catalog.cache_root or path != path.resolve():
        return None
    files = [path / name for name in ("metadata.json", *MESH_ARRAYS)]
    if not all(f.is_file() and f.resolve() == f for f in files):
        return None
    try:
        meta = json.loads(files[0].read_text(encoding="utf8"))
        saved = meta["identity"]
        key = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()[:20]
        if (path.name != variant["id"] + "_" + key or not meta["no_new_pose_or_root_fit"]
                or not variant.get("parameter_sha256") or meta["variant"] != variant
                or Path(meta["source_result"]) != catalog.result_path(variant).resolve()
                or meta["schema"] != current["common"]["schema"] or meta["frames"] != len(catalog.pts)
                or meta["source_time_base"] != list(catalog.time_base)
                or meta["source_first_last_pts"] != catalog.pts[[0, -1]].tolist()):
            return None
        # The two viewer implementation hashes describe the original bake. All
        # other hashes, including fitted inputs, model, scene, warnings and base,
        # must still match. Generic previews always use the current renderer.
        files_now = current["common"]["files"].copy()
        for module in (reader_module, reader_module.with_name("prepare.py")):
            files_now[str(module)] = saved["common"]["files"][str(module)]
        expected = dict(current, common=dict(current["common"], files=files_now))
        return saved if saved == expected else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _same_bytes(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as left, second.open("rb") as right:
        while chunk := left.read(1024 * 1024):
            if chunk != right.read(len(chunk)):
                return False
        return not right.read(1)


def share_unchanged_mesh_arrays(staging, variant, result_hash):
    """A renderer update can leave two registered keys for byte-identical immutable arrays."""
    remaining = set(MESH_ARRAYS)
    root = staging.parent
    for metadata in root.glob(variant + "_*/metadata.json"):
        peer = metadata.parent
        if not re.fullmatch(re.escape(variant) + r"_[0-9a-f]{20}", peer.name) or metadata.resolve() != metadata:
            continue
        with cache_use(root, entry=peer.name):
            try:
                record = json.loads(metadata.read_text(encoding="utf8"))
                if not record.get("no_new_pose_or_root_fit") or record["identity"]["result"] != result_hash:
                    continue
                for name in tuple(remaining):
                    original, new = peer / name, staging / name
                    if original.resolve() != original or not _same_bytes(original, new):
                        continue
                    link = staging / (".link-" + name)
                    try:
                        os.link(original, link)
                        link.replace(new)
                    finally:
                        link.unlink(missing_ok=True)
                    remaining.remove(name)
            except (OSError, KeyError, TypeError, ValueError):
                continue
        if not remaining:
            return
