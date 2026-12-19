"""Recoverable projection derivatives. Never evict observations or fitted parameters."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import stat

import numpy as np

from . import ptz_circle_views as cv, ptz_line_replay as lr
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from ..ptz_storage import GIB, allocated, check_growth, linked, publish, qa_root, staging
from ..storage import AssetStore

SCHEMA = "rinkspace.trimmed-derivatives/1"


def encoded(values, expected):
    """Serialize through the same NumPy writer used by the ordinary line stage."""
    buf = io.BytesIO()
    np.savez(buf, **values)
    raw = buf.getbuffer()
    require(hashlib.sha256(raw).hexdigest() == expected, "regenerated derivative has a different SHA-256")
    return raw


def receipt(folder):
    path = folder / "trimmed.json"
    mark = dict(schema=SCHEMA, manifest=digest(folder / "files.json"), files={})
    if path.exists():
        old = read(path)
        require(old["schema"] == SCHEMA and old["manifest"] == mark["manifest"], "different derivative manifest")
        mark = old
    return mark


def restore(path, expected, make):
    """Only intentionally evicted entries are recoverable. Reject all other gaps."""
    folder = path.parent.parent
    name = path.relative_to(folder).as_posix()
    require(receipt(folder)["files"].get(name) == expected, f"untracked missing derivative {path}")
    require(path.resolve() == path and not path.exists(), "unexpected derivative location")
    raw = encoded(make(), expected)
    check_growth(len(raw), path)
    with staging(path) as temp:
        temp.write_bytes(raw)
        require(digest(temp) == expected, "derivative write failed")
        publish(temp, path, replace=False)


def plans(out):
    for kind, origin in (("dense", "native"), ("wider", "neighbours")):
        for parent in (None, out, out / "metered", out / "unified"):
            folder = (parent / "shared" if parent else out) / kind
            if not (folder / "files.json").is_file():
                continue
            require(folder.resolve() == folder and not linked(folder.lstat()), "unsafe derivative directory")
            sources = out / origin / "sources.json"
            heads = None
            if parent:
                heads = parent / "heads" / "files.json"
                require(
                    read(folder / "inputs.json")
                    == dict(schema="rinkspace.shared-controls/1", heads=digest(heads), native=digest(sources)),
                    "changed derivative inputs",
                )
            yield folder, out / origin, parent, read(sources), read(heads) if heads else None


def checked_file(path, expected):
    info = path.lstat()
    require(
        path.resolve() == path
        and stat.S_ISREG(info.st_mode)
        and not linked(info)
        and info.st_nlink == 1
        and digest(path) == expected,
        f"unsafe or changed derivative {path}",
    )
    return info


def valid_key(folder, name):
    path = folder / name
    return (
        not Path(name).is_absolute()
        and len(Path(name).parts) == 2
        and all(p.lower() not in {".git", ".."} for p in Path(name).parts)
        and Path(name).as_posix() == name
        and path.parent.parent == folder
        and path.resolve() == path
        and path.suffix == ".npz"
    )


def trim(folder, expected, verified):
    """Commit the restore index before removing any bytes. A partial run is resumable."""
    require(folder.name in ("dense", "wider") and folder.resolve() == folder, "not a derivative cache")
    require(read(folder / "files.json") == expected, "derivative manifest changed")
    mark = receipt(folder)
    for name in verified:
        require(name in expected and valid_key(folder, name), "invalid derivative key")
        checked_file(folder / name, expected[name])
        mark["files"][name] = expected[name]
    partial = folder / "trimmed.json.partial"
    require(not partial.is_symlink() and not partial.exists(), "pending receipt write")
    save_json(folder / "trimmed.json", mark)
    require(receipt(folder) == mark, "missing derivative receipt")
    saved = 0
    for name in verified:
        path = folder / name
        info = checked_file(path, expected[name])
        amount = allocated(path, info)
        path.unlink()
        saved += amount
    return saved


def run(ctx, job, cfg, out, workers, action):
    from ..session.ptz_line_fit import configure

    root = qa_root(AssetStore(Path.cwd()))
    require(out.resolve() == out and out.parent == root and out.name.lower() != ".git", "QA experiment required")
    require(action in {"cache-check", "cache-trim", "cache-restore"}, "unknown derivative action")
    _, cfg = configure(ctx, ctx[-1] / cfg["metric"], cfg)
    items = {item[0] + "/" + item[1] + ".npz": item for item in cv.items(ctx, job)}
    total = freed = 0
    for folder, origin, parent, sources, heads in plans(out):
        index = read(folder / "files.json")
        require(
            set(index) == set(items) == set(sources) and (heads is None or set(heads) == set(index)),
            "incomplete derivative inputs",
        )
        require(all(valid_key(folder, name) for name in index), "unsafe derivative paths")
        old = receipt(folder)["files"]

        def one(name):
            path = folder / name
            if not path.exists():
                require(old.get(name) == index[name], f"missing derivative {path}")
                if action == "cache-trim":
                    return None
            elif action != "cache-trim":
                checked_file(path, index[name])
                if action == "cache-restore":
                    return None
            item = items[name]
            require(digest(origin / name) == sources[name]["sha"], "different native source")

            def make():
                if parent is None:
                    return lr.derivative_values(
                        ctx, cfg, item, out, None, None, None, native=True, extend=folder.name == "wider"
                    )
                head = parent / "heads" / name
                require(digest(head) == heads[name], "different camera head")
                z = arrays(origin / name)
                require(
                    str(z["source"]) == item[7] and np.array_equal(z["clock"], item[6].pts), "changed native clock"
                )
                return lr.different_camera(ctx, cfg, item, arrays(head), z)

            if action == "cache-restore":
                restore(path, index[name], make)
            else:
                encoded(make(), index[name])
            return name

        with ThreadPoolExecutor(workers) as pool:
            verified = []
            for name in pool.map(one, index):
                if name is not None:
                    verified.append(name)
                    if len(verified) % 20 == 0:
                        print(folder.relative_to(out), len(verified), "verified", flush=True)
        if action == "cache-trim" and verified:
            freed += trim(folder, index, verified)
        total += len(verified)
        print(action, folder.relative_to(out), len(verified), f"cumulative {freed/GIB:.3f} GiB freed", flush=True)
    print(action, total, "verified derivatives", flush=True)
    return 0
