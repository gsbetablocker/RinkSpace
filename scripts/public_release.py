"""Build or verify one self-contained CPU report ZIP per selected programme.

Only files read from the specified Git commit are packaged. The script never
executes the selected revision or publishes a tag, release or other Git ref.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from check_github_readiness import blob_reader
from rinkspace.public_results import SCHEMA, public_result


LOCK = "environments/requirements-cpu-validated-windows-lock.txt"
COMMON = ("LICENSE.md", "docs/LICENSING_REVIEW.md", "pyproject.toml", LOCK)
INPUTS = ("current", "parameter", "events", "camera_registration", "camera_parameter")


def relative(name):
    path = PurePosixPath(name)
    if (not path.parts or path.as_posix() != name or PureWindowsPath(name).anchor
            or ".." in path.parts or "\\" in name or ":" in name or "\n" in name):
        raise ValueError(f"Invalid relative file name: {name!r}")
    return path


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def check_report(reference, report, programme):
    """Check exact identities, native clocks and flags before rounded metrics."""
    if reference["schema"] != "rinkspace.report-reference.v1":
        raise ValueError("Unknown report reference")
    record = reference["programmes"][programme]
    prov = report["provenance"]
    if prov["programme_id"] != programme or prov["clock_policy"] != "native_integer_pts":
        raise ValueError("Unexpected programme or clock policy")
    for key, expected in record.items():
        if key == "overview":
            continue
        actual = prov["input_sha256"]["events"] if key == "events_sha256" else prov[key]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"{programme}: changed {key}")
    # Allow one unit in the last displayed digit across CPU platforms.
    tolerances = {"active_average_speed": .01, "peak_speed": .1, "active_distance": .1}
    for key, tolerance in tolerances.items():
        actual = report["overview"][key]
        expected = record["overview"][key]
        if actual["unit"] != expected["unit"] or not math.isclose(
                actual["value"], expected["value"], rel_tol=0, abs_tol=tolerance + 1e-10):
            raise ValueError(f"{programme}: changed {key} or unit")


def git_snapshot(project, ref):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(project), *args])

    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    files = {}
    for record in git("ls-tree", "-rz", commit).split(b"\0"):
        if record:
            header, name = record.split(b"\t", 1)
            mode, kind, oid = header.split()
            if kind == b"blob" and mode in (b"100644", b"100755"):
                files[name.decode()] = oid.decode()
    return commit, files


def programme_files(read, index, key, row, files):
    """Resolve published paths without following absolute provenance paths."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError(f"Invalid programme ID {key!r}")
    event = relative(index).parent
    for field in INPUTS:
        name = str(event / relative(row[field]))
        if not name.startswith(f"{event}/programmes/{key}/"):
            raise ValueError(f"{key} has a foreign {field} path")
        files[name] = read(name)
    camera = json.loads(files[str(event / row["camera_registration"])])
    pointer_path = event / "scene/current_fit.json"
    files[str(pointer_path)] = read(str(pointer_path))
    pointer = json.loads(files[str(pointer_path)])
    binding = pointer["registration"]
    registration = str(pointer_path.parent / relative(binding["path"]))
    files[registration] = read(registration)
    if sha256(files[registration]).hexdigest() != binding["sha256"]:
        raise ValueError("Scene registration hash mismatch")
    scene = json.loads(files[registration])
    if any(obj["event_id"] != event.name for obj in (camera, pointer, scene)):
        raise ValueError("Scene or camera belongs to another event")
    field = scene["geometry_binding"]
    other = camera["geometry_binding"]
    if any(field[k] != other[k] for k in ("version_id", "value_sha256")):
        raise ValueError("Camera geometry differs from the registered field")
    geometry = {"registration": registration, "scene_version": scene["version_id"],
                "field_version": field["version_id"], "value_sha256": field["value_sha256"]}
    for kind in ("snapshot", "structure"):
        # Historical registrations retain workstation paths. Only the basename
        # is used, under the selected event's own scene/field directory.
        name = str(pointer_path.parent / "field" / relative(PureWindowsPath(field[kind]["path"]).name))
        files[name] = read(name)
        if not (sha256(files[name]).hexdigest() == field[kind]["sha256"] == other[kind]["sha256"]):
            raise ValueError(f"Field {kind} hash mismatch")
        geometry[kind] = name
    return geometry


def bundle(read, common, commit, index, key, row, scratch):
    files = dict(common)
    geometry = programme_files(read, index, key, row, files)
    # Use the production reader to check all five inputs, including source
    # clocks and annotations. Never resolve a working fit or an external model.
    for name in [index, *(str(relative(index).parent / row[k]) for k in INPUTS)]:
        path = scratch / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
    result = public_result(scratch / index, key)
    body = result.record
    model = body["model"]
    if not re.fullmatch("[0-9a-f]{64}", model["asset_sha256"]):
        raise ValueError("Missing registered model identity")
    camera = json.loads(files[str(relative(index).parent / row["camera_registration"])])
    version = re.search(rb'^__version__\s*=\s*["\']([\w.+-]+)["\']', files["src/rinkspace/__init__.py"], re.M)
    if not version:
        raise ValueError("Cannot determine package version from commit")
    version = version[1].decode()
    package = f"rinkspace-{version}-{commit[:12]}-{key}.zip"
    metadata = {
        "schema": "rinkspace.programme-release.v1", "commit": commit, "software_version": version,
        "event_id": relative(index).parent.name, "programme_id": key, "index": index,
        "scope": "CPU report from registered motion and annotations",
        "reference_environment": {"python": "3.11", "platform": "Windows x64", "lock": LOCK},
        "source": {"sha256": body["source"]["sha256"], "pts": body["source_pts"],
                   "time_base": body["source_time_base"], "frames": body["frames"]},
        "geometry": geometry, "camera_version": camera["version_id"],
        "camera_sha256": body["camera_sha256"], "motion_sha256": row["sha256"],
        "motion_registration": row["current"], "events_sha256": row["events_sha256"],
        "external_model": {"name": model["body"], "sha256": model["asset_sha256"], "included": False},
        "status": body["status"], "accuracy_accepted": body["accuracy_accepted"],
    }
    files["REPRODUCE.txt"] = (
        f"RinkSpace {version}  {commit}\n"
        f"CPU report for {key} only. See LICENSE.md and RELEASE.json.\n"
        "Use a new Python 3.11 environment. On Windows x64 first run\n"
        f"python -m pip install --require-hashes -r {LOCK}\n"
        "Then from the extracted directory run\n"
        'python -m pip install ".[reports]"\n'
        f"python -m rinkspace programme-analytics --public-index {index} "
        f"--programme-id {key} --output-dir ../{key}-report\n"
        f"Expected {body['frames']} frames, motion SHA-256 {row['sha256']}.\n"
        "The original index is preserved. Only this programme's inputs are present.\n"
        "Footage and body model are external. Scale, 3D accuracy and contact remain under review.\n"
    ).encode()
    metadata["files_sha256"] = {name: sha256(blob).hexdigest() for name, blob in files.items()}
    files["RELEASE.json"] = encoded(metadata)
    return package, files


def archive(path, files, *, build):
    if build:
        with ZipFile(path, "x") as z:
            for name in sorted(files):
                info = ZipInfo(name)  # fixed timestamp and permissions
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = ZIP_STORED if name.endswith(".npz") else ZIP_DEFLATED
                z.writestr(info, files[name])
    with ZipFile(path) as z:
        if z.namelist() != sorted(files):
            raise ValueError(f"Missing, duplicate or extra archive member in {path}")
        for name, blob in files.items():
            info = z.getinfo(name)
            if (info.external_attr != 0o100644 << 16 or info.file_size != len(blob)
                    or z.read(info) != blob):
                raise ValueError(f"Archive differs from the selected revision: {name}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def release(project, ref, index, output, *, programme=None, build=False):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.is_relative_to(project) or project.is_relative_to(output):
        raise ValueError("Use an external release directory")
    path = relative(index)
    if len(path.parts) != 3 or path.parts[0] != "events" or path.name != "public_results.json":
        raise ValueError("Select an event's public_results.json")
    commit, objects = git_snapshot(project, ref)
    with blob_reader(project) as get:
        def read(name):
            if name not in objects:
                raise ValueError(f"Missing committed input at {commit}: {name}")
            blob = get(objects[name])
            if blob.startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Unresolved LFS pointer: {name}")
            return blob

        doc = json.loads(read(index))
        if doc["schema"] != SCHEMA or not doc["programmes"]:
            raise ValueError("Expected nonempty published results")
        rows = doc["programmes"]
        keys = sorted(rows) if programme is None else [programme]
        if any(key not in rows for key in keys):
            raise ValueError(f"Programme outside the public index: {programme}")
        names = [*COMMON, index, *(n for n in objects if n.startswith("src/rinkspace/"))]
        reference = str(path.parent / "report_reference.json")
        if reference in objects:
            names.append(reference)
        common = {str(relative(name)): read(name) for name in names}
        if reference in common:
            baseline = json.loads(common[reference])
            if (baseline["environment_sha256"] != sha256(common[LOCK]).hexdigest()
                    or set(baseline["programmes"]) != set(rows)):
                raise ValueError("Report reference differs from the selected lock or programme list")
        if build:
            output.mkdir(parents=True, exist_ok=False)
        sums = []
        for key in keys:
            with tempfile.TemporaryDirectory(dir=output.parent) as directory:
                package, files = bundle(read, common, commit, index, key, rows[key], Path(directory))
            digest = archive(output / package, files, build=build)
            sums.append(f"{digest}  {package}\n")
            print(sums[-1], end="", flush=True)
        checksums = output / "SHA256SUMS"
        expected = "".join(sums).encode()
        if build:
            with checksums.open("xb") as stream:
                stream.write(expected)
        if {p.name for p in output.glob("*.zip")} != {line.split("  ")[1].strip() for line in sums}:
            raise ValueError("Unexpected ZIP files in release directory")
        if checksums.read_bytes() != expected:
            raise ValueError("SHA256SUMS differs from the verified packages")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--ref", required=True, help="Commit or ref to resolve once")
    parser.add_argument("--index", required=True, help="Repository-relative public results index")
    parser.add_argument("--programme-id", help="Build or verify a single-programme release directory")
    parser.add_argument("--output", type=Path, required=True, help="External directory, new for build")
    args = parser.parse_args()
    release(PROJECT, args.ref, args.index, args.output, programme=args.programme_id,
            build=args.command == "build")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Release check failed: {exc}") from exc
