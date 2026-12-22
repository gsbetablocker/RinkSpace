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

from rinkspace.viewer3d.cache_use import MESH_ARRAYS, cache_use, file_lock, retire_orphan_locks
from rinkspace.viewer3d.data import ResultCatalog


PENDING_MESH = "retire-on-release.json"
CACHE_FILES = {"metadata.json", "vertices.npy", "faces.npy", "state.npz", "progress.jsonl", PENDING_MESH}
STAGING_FILES = CACHE_FILES | {"preview-owner.json", *(".link-" + name for name in MESH_ARRAYS)}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def remember_whole_fit(root, output):
    """Keep the official whole-programme runs in launch order for progress films."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.parent != root:
        return
    root.mkdir(exist_ok=True, parents=True)
    index = root / 'whole_programme_runs.json'
    with file_lock(root / '.whole-programme-runs.lock'):
        previous = read(index) if index.is_file() else []
        if previous[:1] == [output.name]:
            return
        runs = [output.name, *(name for name in previous if name != output.name)]
        pending = index.with_suffix('.pending')
        pending.write_text(json.dumps(runs, ensure_ascii=False), encoding='utf8')
        pending.replace(index)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(path, root):
    """Exclude redirected directories, junctions and symbolic links."""
    return path.is_absolute() and path.is_relative_to(root) and path.resolve() == path


@dataclass(frozen=True)
class MeshStore:
    project: Path
    data: Path

    def commit_lock(self, *, blocking=True):
        # A publication can pin a mesh from any programme.
        return file_lock(self.data / ".body-review-publication.lock", blocking=blocking)


@dataclass(frozen=True)
class Programme(MeshStore):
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
    source_sha256: str | None = None

    def record(self):
        return dict(family=self.family, movie=str(self.movie), sha256=self.sha256,
                    parameter=str(self.parameter), parameter_sha256=self.parameter_sha256,
                    source=str(self.source), source_sha256=self.source_sha256, clock=list(self.clock),
                    excerpts=[[str(path), sha] for path, sha in self.excerpts])

    @classmethod
    def load(cls, row):
        return cls(row["family"], Path(row["movie"]), row["sha256"], Path(row["parameter"]),
                   row["parameter_sha256"], Path(row["source"]), tuple(row["clock"]),
                   tuple((Path(path), sha) for path, sha in row["excerpts"]), row.get("source_sha256"))

    def series(self):
        return self.family, self.source, self.clock, self.source_sha256 or (self.movie, self.sha256)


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
        foreign = foreign or not isinstance(scope, Programme) or (scene.get("event", scope.event), scene.get("programme", scope.programme)) != (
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
        named_cache = record.get("review", {}).get("three_d_cache") if isinstance(record.get("review"), dict) else None
        if named_cache:
            self.caches.add((runtime / named_cache).resolve())
        foreign = foreign or not isinstance(scope, Programme) or not (inside(path, scope.public) or scope.owns(path))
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


def live_references(scope, active=(), registrations=(), *, previews=False):
    pins = _Pins()
    pins.folders.update(active)
    records = set(registrations)
    bound = isinstance(scope, Programme)
    if bound:
        for viewer in scope.runtime.glob("viewer3d*.json"):
            pins.viewer(viewer, scope)
    for public in (scope.project / "events").glob("*/programmes/*"):
        if not public.is_dir() or not inside(public, scope.project):
            continue
        for config in public.glob("viewer3d*.json"):
            pins.viewer(config, scope, foreign=not bound or public != scope.public)
        for name in ("registration.json", "body_review_registration.json"):
            if (public / name).is_file():
                records.add(public / name)
        for launcher in public.glob("START_*.cmd"):
            command = launcher.read_text(encoding="utf8")
            for role, value in re.findall(r'-(Registration|Config|Index)\s+"([^"]+)"', command, re.I):
                path = public / re.sub(r"^%~dp0", "", value, flags=re.I).replace("\\", "/")
                if role.lower() == "config":
                    pins.viewer(path, scope, foreign=not bound or public != scope.public)
                elif role.lower() == "index":
                    selected = re.search(r'-Programme\s+"([^"]+)"', command, re.I)
                    if selected and path.is_file():
                        row = (read(path).get("programmes") or {}).get(selected[1])
                        if not isinstance(row, dict):
                            continue
                        if "current" in row:
                            records.add((path.parent / row["current"]).resolve())
                        event_data = scope.data / public.parents[1].relative_to(scope.project)
                        for cfg_key in ("replay_config", "motion_replay_config"):
                            if row.get(cfg_key):
                                viewer = (event_data / row[cfg_key]).resolve()
                                if viewer.is_file():
                                    pins.viewer(viewer, scope, foreign=not bound or public != scope.public)
                        if row.get("source_reprojection"):
                            pins.media.add((event_data / row["source_reprojection"]).resolve())
                else:
                    records.add(path)
        runtime = scope.data / public.relative_to(scope.project)
        for name in ("registration.json", "body_review_registration.json"):
            if inside(runtime / name, scope.data) and (runtime / name).is_file():
                records.add(runtime / name)
    for cont in (scope.project / "events").glob("*/body_fit_continuation.json"):
        if not cont.is_file() or not inside(cont, scope.project):
            continue
        try:
            doc = read(cont)
        except (OSError, ValueError):
            continue
        if doc.get("schema") != "rinkspace.body-fit-continuation.v1":
            continue
        event_name = cont.parent.name
        event_data = scope.data / "events" / event_name
        for prog_name, row in (doc.get("programmes") or {}).items():
            if not isinstance(row, dict):
                continue
            is_foreign = not bound or (event_name, prog_name) != (scope.event, scope.programme)
            for cfg_key in ("replay_config", "motion_replay_config"):
                if row.get(cfg_key):
                    viewer = (event_data / row[cfg_key]).resolve()
                    if inside(viewer, scope.data) and viewer.is_file():
                        pins.viewer(viewer, scope, foreign=is_foreign)
            if row.get("source_reprojection"):
                pins.media.add((event_data / row["source_reprojection"]).resolve())
    for record in records:
        pins.registration(record, scope)
    # An unpublished foreign replay can already be used as a comparison.
    # Inspect only viewer metadata. Foreign files are never retirement candidates.
    # Preview collection only touches the current programme and unbound scratch
    # meshes. Published launchers and their explicit comparisons are pinned above.
    for other in (() if previews else (scope.data / "events").glob("*/programmes/*")):
        history = other / "body_review_history.json"
        if inside(history, scope.data) and history.is_file():
            pins.media.update(Path(row["source"]).resolve() for row in read(history))
        if (bound and other == scope.runtime) or not other.is_dir() or not inside(other, scope.data):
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
            pins.viewer(config, scope, foreign=not bound or not scope.owns(folder))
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
            not re.fullmatch(r"segments|native_nodes_[0-9a-f]{64}|[\w-]+_[0-9a-f]{12}_[0-9a-f]{8}", directory.name)):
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


def _preview_binding(project, data, locations, scene):
    for location in locations:
        for base in (data / "events", project / "events"):
            if inside(location, base):
                parts = location.relative_to(base).parts
                if len(parts) >= 3 and parts[1] == "programmes":
                    return Programme(project, data, parts[0], parts[2])
    event, programme = scene.get("event"), scene.get("programme")
    if isinstance(event, str) and isinstance(programme, str):
        binding = Programme(project, data, event, programme)
        if binding.public.is_dir():
            return binding
    return MeshStore(project, data)


def _preview_entry(scope, meta, result, slot):
    """Read the baker's ownership without granting ownership of its external inputs."""
    saved_config = meta.get("source_config", str(result.parent / "viewer3d.json"))
    if not isinstance(saved_config, str):
        return None
    config = Path(saved_config)
    if not config.is_absolute() or not result.is_absolute():
        return None
    disposable = meta.get("cache_role") == "derived_viewer_mesh"
    try:
        if disposable:
            # These inputs may since have been overwritten, moved or deleted.
            binding = meta.get("programme_binding")
            if binding is not None:
                owner = Programme(scope.project, scope.data, binding["event"], binding["programme"])
                if owner != scope and (owner.public.is_dir() or owner.runtime.is_dir()):
                    return None
            return {}
        scene = read(config)
        if slot not in _slots(scene, scope.data):
            return None
        owner = _preview_binding(scope.project, scope.data, (config, result, scope.data / scene["source_run"]), scene)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if isinstance(owner, Programme) and owner != scope:
        return None
    return scene


def _obsolete_cache(scope, owners, pins, hashes, *, apply, previews=False, active=(), only=None, requested_config=None):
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
    @lru_cache(None)
    def current_path(config, variant_id):
        if requested_config is not None and config.resolve() == requested_config.resolve():
            for path in active:
                if path.name.rpartition("_")[0] == variant_id:
                    return path
        catalog = ResultCatalog(scope.project, data, config)
        return catalog.cache_path(variant_id)[0]

    shots = cache_root.iterdir() if previews else [cache_root / shot for shot in {slot[0] for slot in managed}]
    metadata_files = ((only / "metadata.json",) if only is not None else
                      (meta for shot in shots if shot.parent == cache_root and inside(shot, cache_root) and shot.is_dir()
                       for meta in shot.glob("*/metadata.json")))
    for metadata in metadata_files:
        path = metadata.parent
        if path in active or path.parent.parent != cache_root or not inside(metadata, cache_root) or not re.fullmatch(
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
        if not isinstance(variant_id, str) or not re.fullmatch(r"[\w-]+", variant_id):
            continue
        if previews:
            scene = _preview_entry(scope, meta, result, slot)
            if scene is None:
                continue
        elif slot not in managed or not scope.owns(result):
            continue
        references = pins() if callable(pins) else pins
        if path in references.caches:
            continue
        if previews and isinstance(scope, Programme) and scope.owns(result):
            # An unpublished viewer in a different programme can explicitly compare
            # this programme's result. Preserve the original cross-programme pins.
            references = pins(True)
            if path in references.caches:
                continue
        live = references.slots
        if slot in live and not any(p.parent != path for p in path.parent.glob(variant_id + "_*/metadata.json")):
            continue
        identity = meta.get("identity", {})
        if not isinstance(identity, dict) or not isinstance(identity.get("common"), dict):
            continue
        dependencies = identity["common"].get("files", {})
        disposable = previews and meta.get("cache_role") == "derived_viewer_mesh"
        if not isinstance(dependencies, dict) or not dependencies:
            continue
        if not disposable and not all(Path(file).is_file() for file in dependencies):
            continue
        if previews and not disposable and "base" in identity:
            base=meta["variant"].get("base")
            if not base or not (data / scene["source_run"] / base).is_file() or hashes(data / scene["source_run"] / base)!=identity["base"]:
                continue
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        name = variant_id + "_" + key
        if path.name.removeprefix(".retired_") != name:
            continue
        if not disposable and (not result.is_file() or identity.get("result") != hashes(result)) and not (
                previews and any(p.parent == path.parent and _complete_replacement(p, result, variant_id) for p in active)):
            continue
        if not previews and any(not peer.is_file() or peer == result or hashes(peer) == identity["result"]
                                for peer in references.shared_slots.get(slot[:2], ())):
            continue
        if previews and any(peer != result and peer.is_file() and hashes(peer) == identity.get("result")
                            for peer in references.shared_slots.get(slot[:2], ())):
            continue
        if slot in live:
            # A cache baked with an older renderer may still be the only
            # available replay. Retire it only after the live replacement exists.
            try:
                replacement = [current_path(config, variant_id) for config in live[slot]]
            except (OSError,ValueError,KeyError,AssertionError):
                continue
            if path in replacement or not all(_complete_replacement(p, result, variant_id) for p in replacement):
                continue
        # Only the baker's known files are disposable. Rename the whole entry
        # before unlinking so a busy Windows mapping cannot leave a half-cache.
        writer = path.parent / f".{name}.lock"
        with cache_use(path.parent, reclaim=True) if apply else nullcontext(True) as available:
            if not available:
                if previews:
                    _defer_mesh(path, scope)
                continue
            with cache_use(path.parent, entry=name, reclaim=True) if apply else nullcontext(True) as unused:
                if not unused:
                    if previews:
                        _defer_mesh(path, scope)
                    continue
                with file_lock(writer) if apply else nullcontext():
                    removed = _release_mesh_entry(path, name, apply)
                if removed:
                    yield path


def _defer_mesh(path, scope):
    marker = path / PENDING_MESH
    if inside(marker, path) and not marker.exists():
        owner = dict(project=str(scope.project))
        if isinstance(scope, Programme):
            owner.update(event=scope.event, programme=scope.programme)
        marker.write_text(json.dumps(owner), encoding="utf8")


def retry_released_mesh(path):
    marker = path / PENDING_MESH
    if not marker.is_file() or not inside(marker, path):
        return
    if path.parent.parent.name != "results3d" or path.parent.parent.parent.name != "cache":
        return
    data = path.parents[3]
    try:
        owner = read(marker)
        project = Path(owner["project"])
        scope = (Programme(project, data, owner["event"], owner["programme"]) if "programme" in owner
                 else MeshStore(project, data))
        with scope.commit_lock(blocking=False) as idle:
            if idle and marker.is_file():
                list(_obsolete_cache(scope, (), lambda include_foreign=False: live_references(scope, previews=not include_foreign),
                                     lru_cache(None)(digest), apply=True, previews=True, only=path))
    except (OSError, ValueError, KeyError):
        # Another reader or publisher may already have retired or reselected it.
        return


def _release_mesh_entry(path, name, apply):
    if not path.is_dir():
        return False
    files = list(path.iterdir())
    if any(f.name not in CACHE_FILES or not f.is_file() or not inside(f, path) for f in files):
        return False
    if apply:
        retired = path.with_name(".retired_" + name)
        try:
            if retired != path:
                if retired.exists():
                    return False
                path.rename(retired)
            for file in sorted(files, key=lambda p: p.name == "metadata.json"):
                (retired / file.name).unlink()
            retired.rmdir()
        except PermissionError:
            print("Mesh cache in use; retry on the next preview:", path, flush=True)
            return False
    return True


def preview_scope(catalog):
    """Every standard viewer cache has a lifecycle, including unbound scratch previews."""
    root = catalog.data_root / "cache/results3d"
    if catalog.cache_root.parent != root or not inside(catalog.cache_root, catalog.data_root):
        raise ValueError(f"Unexpected viewer cache root: {catalog.cache_root}")
    return _preview_binding(catalog.project, catalog.data_root,
                            (catalog.config_path.absolute(), catalog.root.absolute()), catalog.config)


def retire_interrupted_previews(scope):
    """Finish abandoned writes and removals inside the shared viewer cache."""
    cache_root=scope.data/"cache/results3d"
    if not inside(cache_root, scope.data):
        return
    for stage in cache_root.glob("*/.*_*"):
        match = re.fullmatch(r"\.(preparing|retired)_([\w-]+_[0-9a-f]{20})", stage.name)
        if not match or not inside(stage,cache_root) or not stage.is_dir():
            continue
        name = match[2]
        try:
            with file_lock(stage.parent/f".{name}.lock",blocking=False) as idle:
                if not idle or not stage.is_dir():
                    continue
                # These reserved staging directories were never published. A killed
                # scratch writer may have produced vertices before any metadata.
                files=list(stage.iterdir())
                allowed = STAGING_FILES if match[1] == "preparing" else CACHE_FILES
                if all(f.name in allowed and inside(f,stage) and f.is_file() for f in files):
                    for f in files:
                        f.unlink()
                    stage.rmdir()
        except OSError:
            continue


def retire_preview_meshes(scope, *, config=None, active=(), registrations=(), apply=True):
    """Collect recoverable programme meshes after a bake, including versions with no movie."""
    with scope.commit_lock() if apply else nullcontext():
        @lru_cache(None)
        def pins(include_foreign=False):
            result = live_references(scope, registrations=registrations, previews=not include_foreign)
            if config is not None:
                result.viewer(config, scope)
            return result

        for path in active:
            marker = path / PENDING_MESH
            if apply and inside(marker, scope.data / "cache/results3d"):
                marker.unlink(missing_ok=True)
        retired = list(_obsolete_cache(scope, (), pins, lru_cache(None)(digest), apply=apply, previews=True,
                                       active=active, requested_config=config))
        cache_root = scope.data / "cache/results3d"
        if apply and inside(cache_root, scope.data) and cache_root.is_dir():
            for shot in cache_root.iterdir():
                if inside(shot, cache_root) and shot.is_dir():
                    retire_orphan_locks(shot)
        return retired


def _mesh_entry_bytes(path: Path) -> int:
    total = 0
    for item in path.iterdir():
        if item.is_file() and inside(item, path):
            try:
                total += item.lstat().st_size
            except OSError:
                pass
    return total


def evict_results3d_lru(scope, *, max_gib: float = 12.0, active=(), apply: bool = True,
                        clean_interrupted: bool = True):
    """Enforce a soft LRU size cap on derived cache/results3d entries without disturbing live pins or open players."""
    cache_root = scope.data / "cache/results3d"
    if not inside(cache_root, scope.data) or not cache_root.is_dir():
        return []
    limit_bytes = max(0, int(float(max_gib) * (1 << 30)))
    active_set = {Path(p).resolve() for p in active}

    def _scan():
        entries = []
        total_bytes = 0
        for shot in cache_root.iterdir():
            if not inside(shot, cache_root) or not shot.is_dir():
                continue
            for entry in shot.iterdir():
                meta_path = entry / "metadata.json"
                if (not entry.is_dir() or not inside(entry, cache_root) or not meta_path.is_file()
                        or not re.fullmatch(r"(?:\.retired_)?[\w-]+_[0-9a-f]{20}", entry.name)):
                    continue
                try:
                    meta = read(meta_path)
                    mtime = meta_path.lstat().st_mtime
                except (OSError, ValueError):
                    continue
                if not isinstance(meta, dict) or not meta.get("no_new_pose_or_root_fit"):
                    continue
                size = _mesh_entry_bytes(entry)
                total_bytes += size
                entries.append((mtime, size, entry, meta))
        return entries, total_bytes

    if not clean_interrupted:
        _, fast_total = _scan()
        if fast_total <= limit_bytes:
            return []

    store_lock = MeshStore(scope.project, scope.data).commit_lock() if apply else nullcontext()
    with store_lock:
        if apply and clean_interrupted:
            retire_interrupted_previews(scope)
        entries, total_bytes = _scan()
        if total_bytes <= limit_bytes:
            return []
        if apply and not clean_interrupted:
            retire_interrupted_previews(scope)
        pins = live_references(scope, active=active_set)
        protected = set(active_set) | set(pins.caches)
        # Keep the newest complete cache for each live-pinned slot; older duplicate bakes remain evictable.
        newest_by_slot = {}
        for mtime, size, entry, meta in entries:
            variant_id = meta.get("variant", {}).get("id") if isinstance(meta.get("variant"), dict) else None
            src_result = meta.get("source_result")
            if isinstance(variant_id, str) and isinstance(src_result, str):
                slot = (entry.parent.name, variant_id, Path(src_result).resolve())
                if slot in pins.slots:
                    prev = newest_by_slot.get(slot)
                    if prev is None or mtime > prev[0]:
                        newest_by_slot[slot] = (mtime, entry)
        for _, entry in newest_by_slot.values():
            protected.add(entry)
        evicted = []
        for mtime, size, entry, meta in sorted(entries, key=lambda row: row[0]):
            if total_bytes <= limit_bytes:
                break
            if entry in protected:
                continue
            name = entry.name.removeprefix(".retired_")
            writer = entry.parent / f".{name}.lock"
            if apply:
                with cache_use(entry.parent, reclaim=True) as available:
                    if not available:
                        continue
                    with cache_use(entry.parent, entry=name, reclaim=True) as unused:
                        if not unused:
                            continue
                        with file_lock(writer, blocking=False) as idle:
                            if not idle:
                                continue
                            if _release_mesh_entry(entry, name, True):
                                evicted.append((entry, size))
                                total_bytes -= size
            else:
                if _release_mesh_entry(entry, name, False):
                    evicted.append((entry, size))
                    total_bytes -= size
        if apply:
            for shot in cache_root.iterdir():
                if inside(shot, cache_root) and shot.is_dir():
                    retire_orphan_locks(shot)
        return evicted


def rotate(scope, current, *, older=(), active=(), registrations=(), apply=True,
           segments=(), sidecars=(), indexes=(), _on_commit=None):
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
    if (not current.source.is_file() or (current.source_sha256 and hashes(current.source) != current.source_sha256) or hashes(current.movie) != current.sha256 or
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
        if _on_commit is not None:
            _on_commit()

    owners = set()
    retired = []
    for review in candidates.values():
        if not review.source_sha256 or review.series() not in latest:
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
