"""Bounded, deterministic ZIP volumes. No network operation except through local rclone."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from .experiments import encode, publish, safe_path, sha, stamp
from .ptz_storage import GIB
from .storage import read_storage_mapping
from .storage_safety import busy, idle_tree, locked_above
from .viewer3d.cache_use import file_lock

DISASTER, TRIALS, REVIEWS = ("01_disaster_recovery", "02_cold_trials", "03_review_videos")
CATEGORIES = (DISASTER, TRIALS, REVIEWS)
MANIFEST = "ARCHIVE_MANIFEST.json"
SCHEMA = "rinkspace.vault.v1"
BLOCK = 4 * 1024 * 1024


def local_path(root, name):
    """Accept canonical relative paths, including on Windows with NTFS streams."""
    rel = PureWindowsPath(name)
    if (not rel.parts or rel.as_posix() != name or rel.is_reserved()
            or any(piece.endswith((" ", ".")) or piece.lower() == ".git" for piece in rel.parts)):
        raise ValueError(f"Unsafe vault path: {name}")
    return safe_path(root, name)


def _fingerprint(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ino


def _transfer(source, dest, length, hasher):
    while length:
        buf = source.read(min(BLOCK, length))
        if not buf:
            raise ValueError("Truncated vault member")
        dest.write(buf)
        hasher.update(buf)
        length -= len(buf)


def _segments(row, limit, index, used):
    """Use identical conservative ZIP and manifest charges for reservation and packing."""
    offset = 0
    while True:
        entry = dict(row, offset=offset, length=row["size"] - offset,
                     member=f"payload/{index:08d}")
        overhead = len(encode(entry)) + 256
        if not index:
            used = 1024  # ZIP footer, manifest header and fixed metadata
        if used + overhead >= limit:
            if not index:
                raise ValueError("Volume is too small for its manifest")
            index = 0
            continue
        count = entry["length"] = min(entry["length"], limit - used - overhead)
        used += overhead + count
        index += 1
        yield entry, index, used
        offset += count
        if offset == row["size"]:
            break


def volumes(files, limit):
    """Pack across file boundaries, accounting for both ZIP headers and embedded JSON."""
    parts, used = [], 0
    for row in files:
        for entry, index, used in _segments(row, limit, len(parts), used):
            if index == 1 and parts:
                yield parts
                parts = []
            parts.append(entry)
    if parts:
        yield parts


@dataclass
class UploadBudget:
    """One inspection shares a ceiling across cold batches and incremental backups."""
    limit: int | None
    reserved: int = 0
    transferred: int = 0
    deferred_count: int = 0
    deferred_bytes: int = 0
    oversized_count: int = 0

    def select(self, files, volume_limit):
        # Reserve whole source files. Rejecting one must leave the previous ZIP layout intact.
        accepted = []
        index = used = 0
        for row in files:
            cost = 0
            previous = used
            for _, next_index, next_used in _segments(dict(row, sha256="0" * 64), volume_limit, index, used):
                cost += next_used - (previous if next_index > 1 else 0)
                previous = next_used
            if self.limit is not None and self.reserved + cost > self.limit:
                self.deferred_count += 1
                self.deferred_bytes += row["size"]
                if cost > self.limit:
                    self.oversized_count += 1
                continue
            index, used = next_index, next_used
            self.reserved += cost
            accepted.append(row)
        return accepted

    def report(self):
        return dict(limit_bytes=self.limit, reserved_bytes=self.reserved, zip_bytes=self.transferred,
                    deferred_count=self.deferred_count, deferred_bytes=self.deferred_bytes,
                    oversized_count=self.oversized_count)


def _pack(target, manifest, sources, hashes):
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as out:
        for item in manifest["files"]:
            src = sources[item["path"]]
            if src.resolve() != src or busy(src):
                raise ValueError(f"Source locked or redirected: {src}")
            digest = hashes.setdefault(src, hashlib.sha256())
            with src.open("rb") as stream, out.open(zipfile.ZipInfo(item["member"]), "w", force_zip64=True) as dest:
                stream.seek(item["offset"])
                _transfer(stream, dest, item["length"], digest)
            if item["offset"] + item["length"] == item["size"]:
                if hashes.pop(src).hexdigest() != item["sha256"]:
                    raise ValueError(f"Source changed while packing: {src}")
        out.writestr(zipfile.ZipInfo(MANIFEST), encode(manifest))


def _remote(value):
    value = value.removesuffix(":")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]+", value):
        raise ValueError("Expected an rclone remote name")
    return value


def rclone_executable(config):
    """Prefer explicit paths, then PATH, then the current user's WinGet installation."""
    explicit = os.environ.get("RINKSPACE_RCLONE") or config.get("executable")
    if explicit:
        return explicit
    command = shutil.which("rclone")
    local = os.environ.get("LOCALAPPDATA")
    if command or sys.platform != "win32" or not local:
        return command or "rclone"
    root = Path(local) / "Microsoft/WinGet"
    link = root / "Links/rclone.exe"
    if link.is_file():
        return str(link)
    packages = root / "Packages"
    binaries = [path for package in ("Rclone.Rclone", "Rclone.Rclone_*")
                for suffix in ("*/rclone.exe", "*/*/rclone.exe")
                for path in packages.glob(f"{package}/{suffix}") if path.is_file()]
    if binaries:
        return str(max(binaries, key=lambda p: (p.stat().st_mtime_ns, str(p))))
    return "rclone"


@dataclass
class Vault:
    data: Path
    remote: str = "gdrive_vault"
    executable: str = "rclone"
    tps: float = 4
    limit: int = 2 * GIB

    @classmethod
    def configured(cls, project, data, *, remote=None, tps=None, volume_gib=None):
        cfg = read_storage_mapping(project).get("archive_vault", {})
        name = remote or os.getenv("RINKSPACE_RCLONE_REMOTE") or cfg.get("remote", "gdrive_vault")
        exe = rclone_executable(cfg)
        rate = float(tps if tps is not None else cfg.get("tpslimit", 4))
        size = float(volume_gib if volume_gib is not None else cfg.get("volume_gib", 2))
        if not 1 <= size <= 4 or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Use a 1–4 GiB volume and a positive --tpslimit")
        return cls(data.resolve(), _remote(name), exe, rate, int(size * GIB))

    @property
    def home(self):
        return local_path(self.data, "maintenance/archive_vault")

    def _rclone(self, action, source, target, *extra):
        args = [self.executable, action, str(source), str(target), "--tpslimit", str(self.tps),
                "--retries", "5", "--low-level-retries", "12", *extra]
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError(f"rclone {action} failed ({result.returncode}): {result.stderr[-600:]}")

    def receipts(self):
        for path in self.home.glob("*.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            if path.resolve() != path:
                raise ValueError(f"Redirected vault receipt: {path}")
            receipt = json.loads(path.read_bytes())
            if (receipt["schema"] != SCHEMA or receipt["id"] != path.stem or
                    receipt["category"] not in CATEGORIES or receipt["verified"] is not True):
                raise ValueError(f"Invalid vault receipt: {path.name}")
            yield receipt

    def stale_staging(self, *, apply):
        """Remove only abandoned, recognisable transfer scratch after two quiet hours."""
        if not self.home.is_dir():
            return []
        gate = self.home / ".transfer.lock"
        removed = []
        with file_lock(gate, blocking=False) if apply else nullcontext(not busy(gate)) as idle:
            if not idle:
                return []
            for folder in self.home.iterdir():
                if (not re.fullmatch(r"(?:pack|fetch)-[a-z0-9_]{8}", folder.name)
                        or not folder.is_dir() or folder.resolve() != folder or not idle_tree(folder, hours=2)):
                    continue
                files = list(folder.iterdir())
                if not all(p.is_file() and re.fullmatch(r"part-\d+\.zip|restore-\d+|part-.*\.partial", p.name)
                           for p in files):
                    continue
                if apply:
                    for path in files:
                        path.unlink()
                    folder.rmdir()
                removed.append(folder.name)
        return removed

    def _folder(self, category, key):
        return f"{_remote(self.remote)}:RinkSpace_Vault/{category}/{key}"

    def archive(self, sources, category, *, programme=None, apply=False, eligible=None, keep_indexes=True,
                budget=None):
        """Only a caller-supplied, revalidated set of data paths can be unlinked."""
        if category not in CATEGORIES or not sources:
            raise ValueError("Expected a nonempty vault selection and known category")
        files, before = [], {}
        for name, path in sorted(sources.items()):
            local = local_path(self.data, name)
            if ((category != DISASTER and local != path) or path.resolve() != path
                    or not path.is_file() or busy(path)):
                raise ValueError(f"Unsafe or busy archive source: {name}")
            size, mtime, _ = before[path] = _fingerprint(path)
            files.append(dict(path=name, size=size, mtime_ns=mtime))
        if budget is not None:
            files = budget.select(files, self.limit)
            if not files:
                return None
        report = dict(category=category, programme=programme, apply=apply,
                      bytes=sum(f["size"] for f in files), count=len(files), removed=[], retained=[])
        if not apply:
            estimate = [dict(row, sha256="0" * 64) for row in files]
            report.update(paths=[row["path"] for row in files], volumes=sum(1 for _ in volumes(estimate, self.limit)))
            return report

        for row in files:
            src = sources[row["path"]]
            row["sha256"] = sha(src)
            if _fingerprint(src) != before[src]:
                raise ValueError(f"Source changed while hashing: {src}")
        base = dict(schema=SCHEMA, category=category, programme=programme, remote=self.remote,
                    volume_bytes=self.limit)
        key = hashlib.sha256(encode(dict(base, files=files))).hexdigest()[:32]
        remote = self._folder(category, key)
        receipt = self.home / (key + ".json")
        self.home.mkdir(parents=True, exist_ok=True)
        if receipt.resolve() != receipt:
            raise ValueError("Redirected receipt")
        with file_lock(self.home / ".transfer.lock", blocking=False) as idle:
            if not idle:
                raise RuntimeError("A vault transfer is already active")
            with TemporaryDirectory(dir=self.home, prefix="pack-") as folder:
                parts, hashes = [], {}
                for index, entries in enumerate(volumes(files, self.limit), 1):
                    name = f"part-{index:06d}.zip"
                    path = Path(folder) / name
                    manifest = dict(base, id=key, volume=name, files=entries)
                    if shutil.disk_usage(folder).free < sum(e["length"] for e in entries) + 16 * 1024**2:
                        raise OSError("Insufficient space to stage the next vault volume")
                    _pack(path, manifest, sources, hashes)
                    zip_size = path.stat().st_size
                    if zip_size > self.limit:
                        raise ValueError("ZIP volume exceeded the configured size")
                    if budget is not None and budget.limit is not None and budget.transferred + zip_size > budget.limit:
                        raise RuntimeError("ZIP exceeds remaining upload budget")
                    checksum = sha(path)
                    # Stable ID, member order and timestamps let copy skip completed volumes on restart.
                    self._rclone("copy", folder, remote, "--checksum", "--drive-chunk-size", "64M")
                    if budget is not None:
                        budget.transferred += zip_size
                    self._rclone("check", folder, remote, "--one-way")
                    if sha(path) != checksum:
                        raise ValueError("Staged ZIP changed during upload")
                    parts.append(dict(name=name, sha256=checksum, size=zip_size, entries=entries))
                    path.unlink()
                if hashes:
                    raise ValueError("Incomplete vault member")
            record = dict(base, id=key, verified=True, checked_at=stamp(), volumes=parts, files=files)
            publish(receipt, record)
            if json.loads(receipt.read_bytes()) != record:
                raise ValueError("Vault receipt readback failed")
            report.update(id=key, receipt=str(receipt), volumes=len(parts), remote=remote)
            if category == DISASTER or eligible is None:
                return report
            # Recompute live roles, rolling slots and quiet directories after the slow network phase.
            allowed = eligible({sources[row["path"]]: row["sha256"] for row in files})
            for row in files:
                path = sources[row["path"]]
                if (path not in allowed or (keep_indexes and path.suffix.lower() in {".json", ".csv"}
                                            and row["size"] <= 1024**2)):
                    report["retained"].append(row["path"])
                    continue
                try:
                    if (locked_above(path, self.data) or busy(path) or _fingerprint(path) != before[path]
                            or sha(path) != row["sha256"] or _fingerprint(path) != before[path]
                            or busy(path) or locked_above(path, self.data)):
                        report["retained"].append(row["path"])
                        continue
                    path.unlink()
                    report["removed"].append(row["path"])
                except OSError:
                    report["retained"].append(row["path"])
            return report

    def fetch(self, *, archive_id=None, programme=None, relative=None, dry_run=False, remote=None):
        if not (archive_id or programme or relative):
            raise ValueError("Select --id, --programme or --path")
        if relative:
            local_path(self.data, relative)
        matches = {}
        receipts = sorted(self.receipts(), key=lambda r: r["checked_at"], reverse=True)
        if programme and "/" not in programme and not archive_id:
            keys = {r["programme"] for r in receipts if (r["programme"] or "").split("/")[-1] == programme}
            if len(keys) > 1:
                raise ValueError("Ambiguous programme, use --programme EVENT/PROGRAMME")
        for record in receipts:
            if archive_id and record["id"] != archive_id:
                continue
            if programme and programme not in (record["programme"], (record["programme"] or "").split("/")[-1]):
                continue
            for row in record["files"]:
                name = row["path"]
                if relative and name != relative and not name.startswith(relative.rstrip("/") + "/"):
                    continue
                matches.setdefault(name, (row, record))
        if not matches:
            raise ValueError("No verified archive matches the selection")
        report = dict(dry_run=dry_run, paths=list(matches), existing=[], restored=[], volumes=[])
        needed = {}
        for name, (row, record) in matches.items():
            dest = local_path(self.data, name)
            if dest.exists():
                if not dest.is_file() or busy(dest) or sha(dest) != row["sha256"]:
                    raise FileExistsError(f"Refusing to replace a different or busy file: {dest}")
                report["existing"].append(name)
                continue
            needed.setdefault(record["id"], {})[name] = row
        for key, rows in needed.items():
            record = matches[next(iter(rows))][1]
            base = {k: record[k] for k in ("schema", "category", "programme", "remote", "volume_bytes")}
            if hashlib.sha256(encode(dict(base, files=record["files"]))).hexdigest()[:32] != key:
                raise ValueError("Damaged vault index")
            folder = f"{_remote(remote or record['remote'])}:RinkSpace_Vault/{record['category']}/{key}"
            parts = [v for v in record["volumes"] if any(e["path"] in rows for e in v["entries"])]
            if not parts:
                raise ValueError("Missing vault volume index")
            report["volumes"].extend(f"{folder}/{v['name']}" for v in parts)
            if dry_run:
                continue
            required = sum(r["size"] for r in rows.values()) + max(v["size"] for v in parts)
            if shutil.disk_usage(self.home).free < required:
                raise OSError(f"Insufficient restore space, need {required} bytes including one ZIP")
            with file_lock(self.home / ".transfer.lock", blocking=False) as idle, TemporaryDirectory(
                    dir=self.home, prefix="fetch-") as tmp:
                if not idle:
                    raise RuntimeError("A vault transfer is already active")
                stage = Path(tmp)
                targets = {name: stage / f"restore-{i}" for i, name in enumerate(rows)}
                for part in parts:
                    if not re.fullmatch(r"part-[0-9]{6,}\.zip", part["name"]):
                        raise ValueError("Invalid volume name")
                    path = stage / part["name"]
                    self._rclone("copy", f"{folder}/{path.name}", stage, "--checksum")
                    if path.stat().st_size != part["size"] or sha(path) != part["sha256"]:
                        raise ValueError(f"Volume SHA-256 mismatch: {path.name}")
                    with zipfile.ZipFile(path) as archive:
                        manifest = json.loads(archive.read(MANIFEST))
                        expected = dict(base, id=key, volume=path.name, files=part["entries"])
                        if manifest != expected:
                            raise ValueError("Archive manifest mismatch")
                        for entry in part["entries"]:
                            name = entry["path"]
                            if name not in rows:
                                continue
                            # Never use an archive member as a filesystem destination.
                            member = archive.getinfo(entry["member"])
                            if member.file_size != entry["length"]:
                                raise ValueError("Vault member length mismatch")
                            with archive.open(member) as src, targets[name].open("ab") as dest:
                                if dest.tell() != entry["offset"]:
                                    raise ValueError("Missing or out-of-order volume")
                                shutil.copyfileobj(src, dest, BLOCK)
                    path.unlink()
                for name, target in targets.items():
                    row = rows[name]
                    if target.stat().st_size != row["size"] or sha(target) != row["sha256"]:
                        raise ValueError(f"Restored file SHA-256 mismatch: {name}")
                for name, target in targets.items():
                    dest = local_path(self.data, name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if locked_above(dest, self.data):
                        raise ValueError(f"Restore destination is busy: {name}")
                    os.utime(target, ns=(rows[name]["mtime_ns"], rows[name]["mtime_ns"]))
                    # Atomic creation on the same volume, never replace a concurrent writer.
                    if os.name == "nt":
                        target.rename(dest)
                    else:
                        os.link(target, dest)
                    report["restored"].append(name)
        return report
