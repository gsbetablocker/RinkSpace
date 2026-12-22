"""Local, append-only research records. No Git writes, auto-execution or network."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import tempfile
import time
import uuid
import zlib


def git(root, *args, binary=False, input_bytes=None):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1",
               GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(key, None)
    cmd = ["git", "-c", "core.longpaths=true", "-c", "gc.auto=0", "-C", str(root), *args]
    result = subprocess.check_output(cmd, env=env, input=input_bytes)
    return result if binary else result.decode("utf-8").rstrip("\n")


def status(root):
    raw = git(root, "status", "--porcelain=v1", "--no-renames", "-uall", "-z")
    return {v[3:]: v[:2] for v in raw.split("\0") if v}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def uid():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + uuid.uuid4().hex[:12]


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def install(tmp, path, *, immutable=False):
    # NTFS can reject a replace while another route has the destination open.
    try:
        for delay in (0.01, 0.05, 0.2, None):
            if immutable and path.is_file():
                break
            try:
                if immutable:
                    os.rename(tmp, path)
                else:
                    os.replace(tmp, path)
                break
            except (PermissionError, FileExistsError):
                if immutable and path.is_file():
                    break
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        tmp.unlink(missing_ok=True)


def publish(path, obj, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    install(tmp, path, immutable=immutable)


def safe_path(root, name):
    rel = PureWindowsPath(name)
    if not rel.parts or rel.anchor or ".." in rel.parts or ":" in name or ".git" in rel.parts:
        raise ValueError(f"Invalid recovery path: {name}")
    path = root.joinpath(*rel.parts)
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"Path escapes recovery: {name}")
    return path


SECRET = re.compile(r"(?i)(?:^|[\\/._-])(?:env|secrets?|credentials?|tokens?|cookies?|passwords?|"
                    r"private[_-]?key|api[_-]?key|access[_-]?key|id_rsa|id_ed25519|netrc|npmrc|"
                    r"pypirc|aws|ssh|gnupg|kdbx|pem|pfx|p12|key)(?:[\\/._-]|$)")
SOURCE = set(".py .pyi .pyx .cpp .cc .c .h .hpp .cu .cuh .cmake .ps1 .sh .bat .cmd .rs .toml "
             ".ini .yaml .yml .lock .txt .md .js .jsx .mjs .ts .tsx .css .html .svg .xml .jsonc".split())
REFERENCE = set(".mp4 .avi .mov .mkv .tsvideo .webm .mxf .pt .pth .onnx .safetensors .ckpt "
                ".dll .pyd .so .exe .bin .glb".split())
MAX_OBJECT = 128 * 1024 * 1024


def excluded(name):
    return bool(SECRET.search(name) or set(Path(name).parts) &
                {".git", ".codex", ".gemini", ".antigravity", "__pycache__", ".venv", "node_modules", ".pytest_cache", ".cache"}
                or Path(name).name.lower() in {"frames.npy", "skin.npy", "storage.json"})


def checked_id(value):
    if not re.fullmatch(r"\d{8}T\d{12}Z-[a-f0-9]{12}", value):
        raise ValueError("Invalid record ID")
    return value


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


class Archive:
    """Frozen bytes are content-addressed. A live data file is never linked to a snapshot."""

    def __init__(self, data):
        self.root = safe_path(Path(data).resolve(), "experiments")

    def object(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid object hash")
        return self.root / "objects" / key[:2] / key

    def store_bytes(self, content):
        key = hashlib.sha256(content).hexdigest()
        dest = self.object(key)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                tmp = Path(f.name)
                f.write(zlib.compress(content, 1))
            install(tmp, dest, immutable=True)
        return dict(sha256=key, size=len(content))

    def freeze(self, path, *, release_asset=False):
        before = path.stat()
        keep = before.st_size <= MAX_OBJECT and path.suffix.lower() not in REFERENCE
        if release_asset and path.suffix.lower() in (".npz", ".glb", ".bin"):
            # Pack selected evidence independently of the mutable working file, including
            # observation bundles that exceed the ordinary experiment retention limit.
            key = sha(path)
            dest = self.object(key)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                compressor = zlib.compressobj(1)
                digest = hashlib.sha256()
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                    tmp = Path(f.name)
                    with path.open("rb") as src:
                        for chunk in iter(lambda: src.read(1024 * 1024), b""):
                            digest.update(chunk)
                            f.write(compressor.compress(chunk))
                    f.write(compressor.flush())
                if digest.hexdigest() != key:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(f"Changed while archiving: {path}")
                install(tmp, dest, immutable=True)
            keep = True
        elif keep:
            key = self.store_bytes(path.read_bytes())["sha256"]
        else:
            key = sha(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"File changed during snapshot: {path}")
        result = dict(sha256=key, size=before.st_size)
        if not keep:
            result["reference"] = str(path)
        return result

    def unpack(self, item):
        key = item["sha256"]
        try:
            raw = zlib.decompress(self.object(key).read_bytes())
        except zlib.error as err:
            raise ValueError(f"Corrupt object: {key}") from err
        if len(raw) != item["size"] or hashlib.sha256(raw).hexdigest() != key:
            raise ValueError(f"Hash mismatch: {key}")
        return raw

    def snapshot(self, tree):
        """Freeze executable source, build metadata and dirty local data, independent of HEAD."""
        head = git(tree, "rev-parse", "HEAD")
        changes = status(tree)
        names = set(git(tree, "ls-files", "-z", "--cached").split("\0")) | set(changes)
        # The packed-asset registry is loaded even when a lookup misses. Its indexes
        # may live under events/, outside the usual source snapshot.
        indexes = set()
        registry = "configs/packed_assets.json"
        if registry in names and (tree / registry).is_file():
            try:
                config = json.loads(safe_path(tree, registry).read_text(encoding="utf-8-sig"))
            except (ValueError, UnicodeError):
                config = {}  # Retain an incomplete edit for diagnosis.
            if isinstance(config, dict) and isinstance(config.get("indexes"), list):
                indexes = {n for n in config["indexes"] if isinstance(n, str) and n.endswith(".json")}
        files, delta = {}, {}
        for name in sorted(names):
            if not name or excluded(name):
                continue
            if name in changes:
                delta[name] = changes[name]
            p = tree / name
            suffix = p.suffix.lower()
            if not (suffix in SOURCE or (suffix == ".json" and not name.startswith("events/"))
                    or name in changes or name in indexes or p.name in {"Makefile", "Dockerfile", ".gitignore", ".gitattributes"}):
                continue
            if p.is_file():
                files[name] = self.freeze(safe_path(tree, name))
        if head != git(tree, "rev-parse", "HEAD") or changes != status(tree):
            raise ValueError("Git worktree changed during snapshot. Retry in a stable workspace.")
        snapshot = dict(head=head, branch=git(tree, "branch", "--show-current"),
                        files=files, changes=delta)
        key = digest(snapshot)
        path = self.root / "sources" / (key + ".json")
        if not path.exists():
            publish(path, snapshot, immutable=True)
        return key

    def source(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid source hash")
        value = json.loads((self.root / "sources" / (key + ".json")).read_bytes())
        if digest(value) != key:
            raise ValueError("Source manifest damaged")
        return value

    def save(self, record):
        publish(self.root / "runs" / (checked_id(record["id"]) + ".json"), record)

    def read(self, key):
        item = json.loads((self.root / "runs" / (checked_id(key) + ".json")).read_bytes())
        if item["id"] != key:
            raise ValueError("Inconsistent record ID")
        item["reviews"] = [json.loads(f.read_bytes())
                           for f in sorted((self.root / "reviews" / key).glob("*.json"))]
        if item["reviews"]:
            item["review"] = item["reviews"][-1]["decision"]
        return item

    def records(self, **filters):
        for file in sorted((self.root / "runs").glob("*.json"), reverse=True):
            item = self.read(file.stem)
            if all(v is None or item.get(k) == v for k, v in filters.items()):
                yield item

    def review(self, key, decision, note):
        if self.read(key)["state"] != "succeeded" or not note.strip():
            raise ValueError("Review requires a successful run and a reason")
        if decision not in ("accepted", "rejected", "uncertain", "pending"):
            raise ValueError("Unknown review")
        publish(self.root / "reviews" / key / (uid() + ".json"),
                dict(at=stamp(), decision=decision, note=note))
        return self.read(key)

    def checkpoint(self, tree, route, card=None, *, source=None):
        source = source or self.snapshot(tree)
        last = next(self.records(route=route), None)
        if last and last["source"] == source and last["tree"] == str(tree):
            return last["id"]
        item = dict(id=uid(), route=route, card=card, tree=str(tree), source=source,
                    workflow="checkpoint", state="saved", started=stamp())
        self.save(item)
        return item["id"]

    def evidence(self, record):
        for name, item in self.source(record["source"])["files"].items():
            yield "tree/" + name, item
        for group in ("inputs", "outputs"):
            for item in record.get(group, {}).values():
                yield item["restore"], item

    def verify(self, key, live=False):
        record = self.read(key)
        errors = []
        for name, item in self.evidence(record):
            if "reference" in item:
                p = Path(item["reference"])
                if not p.is_file() or sha(p) != item["sha256"]:
                    errors.append(name)
            else:
                self.unpack(item)
        if live:
            for path, item in record.get("inputs", {}).items():
                if "reference" not in item and (not Path(path).is_file() or sha(Path(path)) != item["sha256"]):
                    errors.append(path)
        return dict(id=key, valid=not errors, changed_or_missing=errors, state=record["state"],
                    missing_at_start=record.get("missing", []), record_error=record.get("record_error"),
                    source_changed="source_after" in record, changed_inputs=record.get("changed_inputs", []))

    def restore(self, key, *, source_only=False):
        """Materialize only into a new directory. Replays are always a separate decision."""
        record = self.read(key)
        if not source_only:
            check = self.verify(key)
            if not check["valid"]:
                raise ValueError("Missing or changed references: " + ", ".join(check["changed_or_missing"]))
        base = safe_path(self.root, "restored/" + uuid.uuid4().hex[:10])
        (base / "tree").mkdir(parents=True)
        for d in ("out", "data", "results"):
            (base / d).mkdir()
        refs = {}
        source = self.source(record["source"])["files"]
        evidence = (("tree/" + n, obj) for n, obj in source.items()) if source_only else self.evidence(record)
        for name, item in evidence:
            target = safe_path(base, name)
            if "reference" in item:
                refs[name] = item["reference"]
                continue
            if target.is_file() and sha(target) == item["sha256"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(self.unpack(item))
        if source_only:
            return dict(id=key, cwd=str(base / "tree"), skipped_references=refs)
        argv = list(record.get("argv", []))
        for index, value in record.get("remap", {}).items():
            arg = argv[int(index)]
            prefix = arg.split("=", 1)[0] + "=" if arg.startswith("-") and "=" in arg else ""
            argv[int(index)] = prefix + refs.get(value, str(safe_path(base, value)))
        recipe = dict(id=key, cwd=str(base / "tree"), argv=argv, references=refs,
                      env=dict(RINKSPACE_DATA_ROOT=str(base / "data"), RINKSPACE_TASK_OUT=str(base / "out"),
                               PYTHONPATH=os.pathsep.join([str(base / "tree/src"), str(base / "tree")]),
                               PYTHONDONTWRITEBYTECODE="1"),
                      results=str(base / "results"), missing=record.get("missing", []))
        settings = record.get("environment", {}).get("settings", {})
        for k in ("RINKSPACE_INPUT_ROOT", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED",
                  "CUDA_VISIBLE_DEVICES", "RINKSPACE_BODY_NATIVE_THREADS", "RINKSPACE_BODY_NATIVE_LIBRARY"):
            if k in settings:
                recipe["env"][k] = settings[k]
        publish(base / "replay.json", recipe)
        return recipe

    def compare(self, first, second):
        a, b = map(self.read, (first, second))

        def diff(left, right):
            return sorted(n for n in left.keys() | right.keys() if left.get(n) != right.get(n))

        def hashes(r, section):
            result = {}
            for item in r.get(section, {}).values():
                name = item["restore"]
                if section == "outputs" and name.count("/") >= 3:
                    # Different destination folders do not change the result.
                    _, index, _, relative = name.split("/", 3)
                    name = index + "/" + relative
                result[name] = item["sha256"]
            return result

        def parameters(record):
            return {k: value for k, value in record.get("parameters", {}).items()
                    if k not in {"out-dir", "output-dir", "out-json", "out-html"}}

        return dict(first=first, second=second,
                    source=diff(self.source(a["source"])["files"], self.source(b["source"])["files"]),
                    inputs=diff(hashes(a, "inputs"), hashes(b, "inputs")),
                    parameters=diff(parameters(a), parameters(b)),
                    environment=diff(a.get("environment", {}), b.get("environment", {})),
                    outputs=diff(hashes(a, "outputs"), hashes(b, "outputs")))
