"""Content-addressed sidecars. run.json is the only publication point."""

import sys
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import shutil
import tempfile

from rinkspace.experiment_runner import _disk_start
from rinkspace.io import sha256
from .binding import read
from .contracts import SCHEMA, digest, envelope, require, validate


def implementation():
    package = Path(__file__).parent
    body = package.parents[2] / "calibration/program_tracking/body_tracking"
    files = [
        SCHEMA,
        *(
            p
            for p in package.glob("*.py")
            if p.stem not in ("proposals", "competition", "execution", "review")
        ),
        package.parent / "exposure_camera.py",
        package.parent / "experiment_runner.py",
        package.parent / "cli.py",
        package.parent / "storage.py",
        body / "local_refinement_splice.py",
        body / "local_refinement_verify.py",
    ]
    for name in ["programme_world_motion", "programme_skate_assembly", "continuous_skate_mount"]:
        files.append(body / (name + ".py"))
    try:
        versions = {n: version(n) for n in ("numpy", "scipy", "jsonschema")}
    except PackageNotFoundError as exc:
        raise ImportError(str(exc)) from exc
    return digest(
        dict(python=sys.version, packages=versions, files={p.name: sha256(p) for p in files if p.is_file()})
    )


def check_inputs(paths):
    for name, expected in paths.items():
        require(sha256(Path(name)) == expected, f"input changed: {name}")


def open_run(path, *, archived=None):
    require(path.name == "run.json" and not path.is_symlink(), "expected run.json")
    saved = read(path)
    checksum = saved.pop("checksum")
    require(digest(saved) == checksum, "manifest digest mismatch")
    if archived is None:
        require(saved["implementation"] == implementation(), "implementation changed")
    else:
        require(
            sha256(path) == archived["sha256"] and saved["implementation"] == archived["implementation"],
            "ancestor stamp mismatch",
        )
    require(str(path.parent.resolve()) == saved["root"], "foreign run directory")
    check_inputs(saved["inputs"])
    for info in saved["stages"].values():
        validate(info["manifest"])
        for f in info["manifest"]["payload"]["files"]:
            asset = f["asset"]
            file = (path.parent / asset["path"]).resolve()
            require(
                file.parent == path.parent.resolve() and sha256(file) == asset["sha256"],
                "published result changed",
            )
    return saved


class Writer:
    def __init__(self, root, policy):
        self.root = Path(root).resolve(strict=True)
        require(self.root.is_dir(), "task output must exist")
        self.files = []
        self.disk = _disk_start(self.root.parent, ["local-refine"], os.environ)
        self.quota = policy.get("task_quota_bytes")
        self.peak = policy.get("planned_peak_bytes", 0)
        require(self.peak >= 0 and (self.quota is None or self.quota > 0), "invalid storage policy")
        self.initial = self.size()
        if self.disk["blocked"]:
            raise OSError("high-cache disk gate")
        self.check(self.peak)

    def size(self):
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def binary(self, kind, data, suffix):
        require(suffix in (".png", ".jpg", ".html", ".svg"), "review file type")
        self.check(len(data))
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
            temp = Path(f.name)
        try:
            temp.write_bytes(data)
            code = sha256(temp)
            dest = self.root / (kind + "-" + code + suffix)
            if dest.exists():
                require(not dest.is_symlink() and sha256(dest) == code, "review asset clash")
            else:
                temp.rename(dest)
            asset = dict(root="task", path=dest.name, sha256=code, bytes=len(data))
            self.files.append(dict(record_type=kind, asset=asset, rows=1))
            return asset
        finally:
            temp.unlink(missing_ok=True)

    def check(self, additional):
        if self.size() + additional >= min(self.disk["growth_limit_bytes"], 5 * 1024**3):
            raise OSError("strict task growth limit")
        if (self.quota is not None and self.size() + additional > self.quota) or shutil.disk_usage(
            self.root
        ).free < additional:
            raise OSError("disk or task quota exhausted")

    def put(self, kind, body, suffix=".json"):
        import numpy as np

        rows = 1
        packet = suffix == ".npz"
        if packet:
            self.check(sum(x.nbytes for x in body.values()) + len(body) * 1024)
        if suffix == ".jsonl":
            rows = len(body)
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as out:
            temp = Path(out.name)
        try:
            with temp.open("wb") as out:
                if packet:
                    np.savez(out, **body)
                else:
                    for index, row in enumerate(body if suffix == ".jsonl" else [body]):
                        line = (
                            json.dumps(row, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
                        ).encode()
                        if index % 256 == 0 or self.quota:
                            out.flush()
                            self.check(len(line))
                        out.write(line)
                out.flush()
                os.fsync(out.fileno())
            value = sha256(temp)
            name = kind + "-" + value + suffix
            path = self.root / name
            if path.exists():
                require(not path.is_symlink() and sha256(path) == value, "existing asset mismatch")
            else:
                temp.rename(path)
            asset = dict(root="task", path=name, sha256=value, bytes=path.stat().st_size)
            self.files.append(dict(record_type=kind, asset=asset, rows=rows))
            return asset
        finally:
            temp.unlink(missing_ok=True)

    def publish(self, run, stage, key, status, summary, signature, warnings, ledgers=()):
        check_inputs(run["inputs"])
        disk = self.disk
        disk["net_bytes"] = self.size() - self.initial
        disk["volume_net_bytes"] = disk["free_before_bytes"] - shutil.disk_usage(self.root).free
        for name in ("net_bytes", "volume_net_bytes"):
            if disk[name] > disk["growth_limit_bytes"]:
                disk["warnings"].append("excessive growth: " + name)
        payload = dict(
            run_id=run["id"],
            stage=stage,
            input_hashes=sorted(set(run["inputs"].values())),
            result="pending" if status == 1 else "failed" if status else "complete",
            files=self.files,
            record_counts={f["record_type"]: f["rows"] for f in self.files},
            warnings=warnings + disk["warnings"],
            rollback=run["rollback"],
            registration_change=False,
        )
        if ledgers:
            payload["trial_ledgers"] = list(ledgers)
        manifest = validate(envelope("Manifest", payload, "manifest." + key, run=run["id"]))
        run["stages"][key] = dict(
            signature=signature, manifest=manifest, status=status, disk=disk, summary=summary
        )
        out = self.root / "run.json"
        raw = (
            json.dumps(dict(run, checksum=digest(run)), allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        ).encode()
        self.check(len(raw))
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            if run.get("prior_hash"):
                require(sha256(out) == run["prior_hash"], "concurrent publication")
                os.replace(temp, out)
            else:
                require(not out.exists(), "run already exists")
                temp.rename(out)
        finally:
            temp.unlink(missing_ok=True)
        return status, dict(stage=key, summary=summary, warnings=payload["warnings"], run=str(out))
