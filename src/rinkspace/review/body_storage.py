"""Ownership and retention for verified body-fit reviews in programme Data storage."""
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import os
import re
from fractions import Fraction

from rinkspace.viewer3d.cache_use import cache_use
from rinkspace.viewer3d.data import ResultCatalog
from rinkspace.viewer3d.prepare import _cache_writer_lock as file_lock


CACHE_FILES = {"metadata.json", "vertices.npy", "faces.npy", "state.npz", "progress.jsonl"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(path, root):
    """Exclude redirected directories, junctions and symbolic links."""
    return path.is_absolute() and path.is_relative_to(root) and path.resolve() == path


@dataclass(frozen=True)
class Programme:
    project: Path
    data: Path
    event: str
    programme: str

    @classmethod
    def from_binding(cls, binding, *, data=None):
        from rinkspace.storage import configured_data_root
        binding = Path(binding).absolute()
        if binding.parent.name != "programmes" or binding.parents[2].name != "events":
            raise ValueError(f"Expected an events/<event>/programmes/<programme> binding: {binding}")
        project = binding.parents[3]
        return cls(project, configured_data_root(project, data_root=data), binding.parents[1].name, binding.name)

    def __post_init__(self):
        for name in (self.event, self.programme):
            if not name or Path(name).name != name or name in (".", "..") or ":" in name:
                raise ValueError(f"Invalid programme binding {name!r}")
        if self.project == self.data or not inside(self.runtime, self.data) or not inside(self.public, self.project):
            raise ValueError("Redirected programme storage")

    @property
    def relative(self):
        return Path("events") / self.event / "programmes" / self.programme

    @property
    def runtime(self):
        return self.data / self.relative

    @property
    def public(self):
        return self.project / self.relative

    def owns(self, path):
        return inside(Path(path), self.runtime)

    def managed_output(self, path):
        if self.owns(path):
            return True
        for root in (self.project, self.data):
            if path.resolve().is_relative_to(root / "events") or path.is_relative_to(root / "events"):
                raise ValueError(f"Output does not belong to {self.event}/{self.programme}: {path}")
        return False

    def commit_lock(self):
        # Registrations can name a comparison in a different programme. Serialize
        # final publication and reference collection, while renders run in parallel.
        return file_lock(self.data / ".body-review-publication.lock")


@dataclass(frozen=True)
class BodyReview:
    family: str
    movie: Path
    sha256: str
    parameter: Path
    parameter_sha256: str
    source: Path
    clock: tuple
    excerpts: tuple = ()

    def record(self):
        return dict(family=self.family, movie=str(self.movie), sha256=self.sha256,
                    parameter=str(self.parameter), parameter_sha256=self.parameter_sha256,
                    source=str(self.source), clock=list(self.clock),
                    excerpts=[[str(path), sha] for path, sha in self.excerpts])

    @classmethod
    def load(cls, row):
        return cls(row["family"], Path(row["movie"]), row["sha256"], Path(row["parameter"]),
                   row["parameter_sha256"], Path(row["source"]), tuple(row["clock"]),
                   tuple((Path(path), sha) for path, sha in row["excerpts"]))

    def series(self):
        return self.family, self.source, self.clock


def source_clock(pts, time_base):
    import numpy as np
    stamps = np.asarray(pts)
    if (stamps.ndim != 1 or stamps.dtype.kind not in "iu" or not len(stamps)
            or np.any(stamps[1:] <= stamps[:-1])):
        raise ValueError("Expected ordered integer source PTS")
    tb = np.asarray(time_base)
    if tb.shape != (2,) or tb.dtype.kind not in "iu" or np.any(tb <= 0):
        raise ValueError("Expected a positive integer source time base")
    base = Fraction(*map(int, tb))
    return (len(stamps), int(stamps[0]), int(stamps[-1]), base.numerator, base.denominator,
            hashlib.sha256(stamps.astype("<i8", copy=False).tobytes()).hexdigest())


def _slots(scene, data):
    for variant in scene["variants"]:
        result = data / scene["source_run"] / variant["result"]
        yield scene["shot"], variant["id"], result.resolve()


def _files_named(root, predicate):
    # Never follow another programme's junctions during discovery.
    for base, dirs, files in os.walk(root):
        base = Path(base)
        dirs[:] = [name for name in dirs if inside(base / name, root)]
        for name in files:
            if predicate(name):
                yield base / name


class _Pins:
    def __init__(self):
        self.folders = set()
        self.media = set()
        self.slots = {}
        self.shared_slots = {}
        self.caches = set()

    def movies(self, value, bases):
        if isinstance(value, str) and value.lower().endswith(".mp4"):
            self.media.update((base / value).resolve() for base in bases)
        elif isinstance(value, (list, dict)):
            for item in value.values() if isinstance(value, dict) else value:
                self.movies(item, bases)

    def viewer(self, path, scope, foreign=False):
        scene = read(path)
        foreign = foreign or (scene.get("event", scope.event), scene.get("programme", scope.programme)) != (
            scope.event, scope.programme)
        self.movies(scene, (path.parent, scope.data, scope.data / scene["source_run"]))
        results = set()
        for slot in _slots(scene, scope.data):
            self.slots.setdefault(slot, set()).add(path)
            results.add(slot[2].parent)
            if foreign:
                # The legacy cache key contains the shot, variant and content
                # hashes, but not the programme or the result file's path.
                self.shared_slots.setdefault(slot[:2], set()).add(slot[2])
        self.folders.update(results)
        return results

    def registration(self, path, scope, *, comparison=True, foreign=False):
        record = read(path)
        runtime = (path.parent / record.get("runtime", ".")).resolve()
        foreign = foreign or not (inside(path, scope.public) or scope.owns(path))
        if "runtime" in record:
            self.folders.add(runtime)
        self.movies(record, (path.parent, runtime, scope.data))
        viewer = path.parent / record["viewer"] if record.get("viewer") else runtime / "viewer3d.json"
        if record.get("viewer") or viewer.is_file():
            self.viewer(viewer.resolve(), scope, foreign)
        if comparison and record.get("previous_registration"):
            previous = path.parent / record["previous_registration"]
            if ("previous_parameter_sha256" in record and
                    read(previous)["sha256"] != record["previous_parameter_sha256"]):
                raise ValueError(f"Comparison identity changed for {path}")
            self.registration(previous, scope, comparison=False, foreign=foreign)


def live_references(scope, active=(), registrations=()):
    pins = _Pins()
    pins.folders.update(active)
    records = set(registrations)
    for viewer in scope.runtime.glob("viewer3d*.json"):
        pins.viewer(viewer, scope)
    for public in (scope.project / "events").glob("*/programmes/*"):
        if not public.is_dir() or not inside(public, scope.project):
            continue
        for config in public.glob("viewer3d*.json"):
            pins.viewer(config, scope, foreign=public != scope.public)
        for name in ("registration.json", "body_review_registration.json"):
            if (public / name).is_file():
                records.add(public / name)
        for launcher in public.glob("START_*.cmd"):
            for role, value in re.findall(r'-(Registration|Config)\s+"([^"]+)"', launcher.read_text(encoding="utf8"), re.I):
                path = public / re.sub(r"^%~dp0", "", value, flags=re.I).replace("\\", "/")
                if role.lower() == "config":
                    pins.viewer(path, scope, foreign=public != scope.public)
                else:
                    records.add(path)
    for name in ("registration.json", "body_review_registration.json"):
        if (scope.runtime / name).is_file():
            records.add(scope.runtime / name)
    for record in records:
        pins.registration(record, scope)
    # An unpublished foreign replay can already be used as a comparison.
    # Inspect only viewer metadata. Foreign files are never retirement candidates.
    for other in (scope.data / "events").glob("*/programmes/*"):
        history = other / "body_review_history.json"
        if inside(history, scope.data) and history.is_file():
            pins.media.update(Path(row["source"]).resolve() for row in read(history))
        if other == scope.runtime or not other.is_dir() or not inside(other, scope.data):
            continue
        for config in _files_named(other, lambda name: name.startswith("viewer3d") and name.endswith(".json")
                                    or name in ("player_mesh_check.json", "registration.json", "body_review_registration.json")):
            if config.name == "player_mesh_check.json":
                pins.caches.add((config.parent / read(config)["cache"]).resolve())
            elif config.name in ("registration.json", "body_review_registration.json"):
                record = read(config)
                pins.movies(record, (config.parent, scope.data))
                if "runtime" in record:
                    pins.registration(config, scope)
            else:
                pins.viewer(config, scope, foreign=True)
    for folder in list(pins.folders):
        config = folder / "viewer3d.json"
        if config.is_file():
            pins.viewer(config, scope, foreign=not scope.owns(folder))
        mesh = folder / "player_mesh_check.json"
        if mesh.is_file():
            pins.caches.add((folder / read(mesh)["cache"]).resolve())
    return pins


def segment_files(scope, folder, paths, sidecars, indexes):
    if not paths or not scope.owns(folder):
        return []
    if (set(indexes) - {"concat.txt", "index.txt", "identity.json"} or
            set(sidecars) - {".npz", ".json", ".npy", ".previous.mp4", ".incomplete.mp4"}):
        raise ValueError("Unrecognised render shard sidecar or index")
    # Workers have exited and all per-frame measurements/receipts are now merged.
    # Unlisted files, including diagnostics from another attempt, keep their names.
    paths = list(map(Path, paths))
    directory = paths[0].parent
    if (directory.parent != folder or not inside(directory, folder.resolve()) or
            not re.fullmatch(r"segments|[\w-]+_[0-9a-f]{12}_[0-9a-f]{8}", directory.name)):
        raise ValueError(f"Unexpected segment directory {directory}")
    files = [directory / name for name in indexes]
    for path in paths:
        if path.parent != directory or not re.fullmatch(r"\d+(?:_\d+)?\.mp4", path.name):
            raise ValueError(f"Unexpected segment {path}")
        files.extend([path, *(path.with_suffix(ext) for ext in sidecars)])
    if not all(inside(path, directory) for path in files):
        raise ValueError(f"Redirected segment in {directory}")
    return files


def _release_segments(files, protected):
    if not files or not files[0].parent.is_dir():
        return
    directory = files[0].parent
    for path in files:
        if path.name == "identity.json" and any(entry not in files or entry in protected for entry in directory.iterdir()):
            continue
        if path not in protected:
            path.unlink(missing_ok=True)
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()


def _retire_movie(path, expected, hashes, apply):
    if not path.is_file() or hashes(path) != expected:
        return False
    if apply:
        try:
            path.unlink()
        except PermissionError:
            print("Movie in use; keeping", path, flush=True)
            return False
    return True


def _complete_replacement(path, result, variant_id):
    if not all((path / f).is_file() for f in ("metadata.json", "state.npz", "faces.npy", "vertices.npy")):
        return False
    try:
        meta = read(path / "metadata.json")
        key = hashlib.sha256(json.dumps(meta["identity"], sort_keys=True).encode()).hexdigest()[:20]
        return (meta["no_new_pose_or_root_fit"] and meta["variant"]["id"] == variant_id
                and Path(meta["source_result"]) == result and path.name == variant_id + "_" + key)
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _obsolete_cache(scope, owners, pins, hashes, *, apply):
    data = scope.data
    cache_root = data / "cache/results3d"
    if not inside(cache_root, data) or not cache_root.is_dir():
        return
    managed = set()
    for folder in owners:
        config = folder / "viewer3d.json"
        if inside(config, scope.runtime) and config.is_file():
            scene = read(config)
            if scene.get("event", scope.event) == scope.event and scene.get("programme", scope.programme) == scope.programme:
                for slot in _slots(scene, data):
                    if scope.owns(slot[2]):
                        managed.add(slot)
    live = pins.slots
    pinned = pins.caches

    @lru_cache(None)
    def current_path(config, variant_id):
        catalog = ResultCatalog(scope.project, data, config)
        return catalog.cache_path(variant_id)[0]

    shots = [cache_root / shot for shot in {slot[0] for slot in managed}]
    metadata_files = (meta for shot in shots if shot.parent == cache_root and inside(shot, cache_root)
                      for meta in shot.glob("*/metadata.json"))
    for metadata in metadata_files:
        path = metadata.parent
        if path in pinned or not inside(metadata, cache_root) or not re.fullmatch(
                r"(?:\.retired_)?[\w-]+_[0-9a-f]{20}", path.name):
            continue
        try:
            meta = read(metadata)
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict) or not meta.get("no_new_pose_or_root_fit"):
            continue
        if not isinstance(meta.get("variant"), dict) or not isinstance(meta.get("source_result"), str):
            continue
        result = Path(meta["source_result"])
        variant_id = meta["variant"].get("id")
        slot = (path.parent.name, variant_id, result)
        if (not isinstance(variant_id, str) or not re.fullmatch(r"[\w-]+", variant_id)
                or slot not in managed or not scope.owns(result)):
            continue
        if slot in live:
            if not any(p.parent != path for p in path.parent.glob(variant_id + "_*/metadata.json")):
                continue
        identity = meta.get("identity", {})
        if not isinstance(identity, dict) or not isinstance(identity.get("common"), dict):
            continue
        dependencies = identity["common"].get("files", {})
        if not isinstance(dependencies, dict) or not dependencies or not all(Path(file).is_file() for file in dependencies):
            continue
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        name = variant_id + "_" + key
        if (path.name.removeprefix(".retired_") != name
                or not result.is_file()
                or identity.get("result") != hashes(result)):
            continue
        if any(not peer.is_file() or peer == result or hashes(peer) == identity["result"]
               for peer in pins.shared_slots.get(slot[:2], ())):
            continue
        if slot in live:
            # A cache baked with an older renderer may still be the only
            # available replay. Retire it only after the live replacement exists.
            replacement = [current_path(config, variant_id) for config in live[slot]]
            if path in replacement or not all(_complete_replacement(p, result, variant_id) for p in replacement):
                continue
        # Only the baker's known files are disposable. Rename the whole entry
        # before unlinking so a busy Windows mapping cannot leave a half-cache.
        writer = path.parent / f".{name}.lock"
        with cache_use(path.parent, reclaim=True) if apply else nullcontext(True) as available:
            if not available:
                continue
            with file_lock(writer) if apply else nullcontext():
                if not path.is_dir():
                    continue
                files = list(path.iterdir())
                if any(f.name not in CACHE_FILES or not f.is_file() or not inside(f, path) for f in files):
                    continue
                if apply:
                    retired = path.with_name(".retired_" + name)
                    try:
                        if retired != path:
                            if retired.exists():
                                continue
                            path.rename(retired)
                        for file in sorted(files, key=lambda p: p.name == "metadata.json"):
                            (retired / file.name).unlink()
                        retired.rmdir()
                    except PermissionError:
                        print("Mesh cache in use; retry after the next verified render:", path, flush=True)
                        continue
                yield path


def rotate(scope, current, *, older=(), active=(), registrations=(), apply=True,
           segments=(), sidecars=(), indexes=()):
    """Publish under commit_lock after the renderer has verified the complete movie.

    The history is local to the programme. Keep receipts even after an unlink so a
    later delivery can retry an open movie or an old, temporarily mapped mesh.
    """
    hashes = lru_cache(None)(digest)

    def owned(review):
        return (scope.owns(review.movie) and review.movie.suffix.lower() == ".mp4"
                and review.movie != review.source and review.parameter != review.movie
                and (scope.owns(review.parameter) or inside(review.parameter, scope.public)))

    if not owned(current) or not current.clock or not current.family:
        raise ValueError(f"Unexpected programme review {current.movie}")
    if (not current.source.is_file() or hashes(current.movie) != current.sha256 or
            hashes(current.parameter) != current.parameter_sha256):
        raise ValueError(f"Verified film, source or fitted parameter changed in {current.movie.parent}")
    index = scope.runtime / "body_review_history.json"
    if not scope.owns(index):
        raise ValueError(f"Redirected review history {index}")
    parts = segment_files(scope, current.movie.parent, segments, sidecars, indexes)
    history = read(index) if index.exists() else []
    records = [BodyReview.load(row) for row in history]
    if any(not owned(record) for record in records):
        raise ValueError(f"Foreign entry in {index}")
    records = [record for record in records if record.movie != current.movie] + [current]
    latest = {record.series(): record for record in records}
    pins = live_references(scope, active, registrations)
    protected_folders = pins.folders.copy()
    candidates = {review.movie: review for review in records}
    candidates.update((review.movie, review) for review in older if owned(review))
    candidates[current.movie] = current
    for review in candidates.values():
        pins.media.add(review.source)
        pins.media.add(review.parameter)
    for review in latest.values():
        pins.media.add(review.movie)
        pins.media.update(path for path, _ in review.excerpts)
        config = review.movie.parent / "viewer3d.json"
        if config.is_file():
            comparisons = pins.viewer(config, scope) - {review.movie.parent}
            protected_folders.update(comparisons)
        mesh = review.movie.parent / "player_mesh_check.json"
        if mesh.is_file():
            pins.caches.add((mesh.parent / read(mesh)["cache"]).resolve())

    if apply:
        pending = index.with_suffix(".pending.json")
        if not scope.owns(pending):
            raise ValueError(f"Redirected review history {pending}")
        pending.write_text(json.dumps([r.record() for r in records], indent=2), encoding="utf8")
        pending.replace(index)

    owners = set()
    retired = []
    for review in candidates.values():
        if review.series() not in latest:
            continue
        folder = review.movie.parent
        owners.add(folder)
        if (folder in protected_folders or review.movie in pins.media
                or not review.parameter.is_file() or hashes(review.parameter) != review.parameter_sha256):
            continue
        for path, sha in ((review.movie, review.sha256), *review.excerpts):
            if (path.parent == folder and path.suffix.lower() == ".mp4" and scope.owns(path)
                    and path not in pins.media and _retire_movie(path, sha, hashes, apply)):
                retired.append(path)
    retired.extend(_obsolete_cache(scope, owners, pins, hashes, apply=apply))
    if apply:
        _release_segments(parts, pins.media)
    return retired
