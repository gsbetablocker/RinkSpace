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

from rinkspace.storage_safety import busy, idle_tree, locked_above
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


LIVE_ROLES = ("working", "comparison", "frozen", "published")


def mesh_limit_gib():
    return float(os.environ.get("RINKSPACE_RESULTS3D_MAX_GIB", "10"))


class _Pins:
    def __init__(self):
        self.folders = set()
        self.media = set()
        self.slots = {}
        self.shared_slots = {}
        self.caches = set()
        self.parameters = set()
        self.hashes = set()
        self.programmes = set()
        self.files = set()
        self.rows = {}
        self.names = set()

    def protects(self, path):
        return (path in self.parameters or path in self.media or path in self.files
                or not self.folders.isdisjoint(path.parents))

    def packet(self, path, scope):
        self.parameters.add(path)
        # A flat body/ directory can contain many independent versions.
        if inside(path, scope.data) and path.parent.name not in ("body", "runs", "review"):
            self.folders.add(path.parent)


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
            self.parameters.add(slot[2])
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
        bases = [path.parent, runtime, scope.data]
        if "programmes" in path.parts:
            public = next((p for p in path.parents if p.parent.name == "programmes"), None)
            if public and inside(public, scope.project):
                bases += [scope.data / public.relative_to(scope.project), scope.data / "events" / public.parents[1].name]
        self.movies(record, bases)
        for value in [record.get("parameter"), *(a.get("path") for a in record.get("artifacts", []) if isinstance(a, dict))]:
            if isinstance(value, str) and value.endswith(".npz"):
                for base in bases:
                    path_value = (base / value).resolve()
                    if inside(path_value, scope.data) and path_value.is_file():
                        self.packet(path_value, scope)
        viewer = path.parent / record["viewer"] if record.get("viewer") else runtime / "viewer3d.json"
        if record.get("viewer") or viewer.is_file():
            self.viewer(viewer.resolve(), scope, foreign)
        if comparison and record.get("previous_registration"):
            previous = path.parent / record["previous_registration"]
            if ("previous_parameter_sha256" in record and
                    read(previous)["sha256"] != record["previous_parameter_sha256"]):
                raise ValueError(f"Comparison identity changed for {path}")
            self.registration(previous, scope, comparison=False, foreign=foreign)


def _db_roles(scope, pins):
    """Use the lightweight snapshot and any subsequent role decisions, never rescan trial data."""
    home = scope.data / "workbench/programmes"
    status = home / "status.json"
    rows = {(r["event"], r["programme"]): r for r in read(status)["programmes"]} if status.exists() else {}
    for file in sorted((home / "roles").glob("*/*/*.json")):
        decision = read(file)
        key = (decision["event"], decision["programme"])
        row = rows.setdefault(key, {})
        row.setdefault("decisions", {})[decision["role"]] = decision

    seen = set()
    for key, row in rows.items():
        versions = row.get("versions", {})
        selected = []
        for role in LIVE_ROLES:
            item = versions.get(role)
            decision = row.get("decisions", {}).get(role) or {}
            if decision.get("version"):
                item = dict(decision["version"], packet=decision.get("packet"))
            if item:
                selected.append(item)
        hashes = {v["sha256"] for v in selected if v.get("sha256")}
        pins.hashes.update(hashes)
        if not row.get("conflicts"):
            pins.programmes.add(key)
        # A published manifest can point to a historical registration by digest.
        matching = [v for v in [*versions.values(), *row.get("history", []), *row.get("candidates", [])]
                    if v and v.get("sha256") in hashes]
        for item in selected + matching:
            if item.get("name"):
                pins.names.add((*key, item["name"]))
            for value in (item.get("origin"), item.get("packet"), item.get("path")):
                if not value or value in seen:
                    continue
                seen.add(value)
                namespace, _, name = value.partition("/")
                if namespace not in ("repo", "data"):
                    continue
                root = scope.data if namespace == "data" else scope.project
                path = (root / name).resolve()
                if not inside(path, root):
                    raise ValueError(f"Invalid role location: {value}")
                if path.suffix == ".npz":
                    pins.packet(path, scope)
                elif path.suffix == ".mp4":
                    pins.media.add(path)
                elif path.suffix == ".json" and path.is_file():
                    if path.name.startswith("viewer3d"):
                        pins.viewer(path, scope)
                    else:
                        pins.registration(path, scope, comparison=False)
        row["_selected"] = hashes
    return rows


def live_references(scope, active=(), registrations=(), *, previews=False):
    """Permanent pins come from selected roles. Player leases are tested at reclamation."""
    pins = _Pins()
    pins.folders.update(active)
    rows = pins.rows = _db_roles(scope, pins)
    records = set(registrations)
    events = scope.project / "events"
    for cont in events.glob("*/body_fit_continuation.json"):
        if not inside(cont, scope.project):
            continue
        doc = read(cont)
        if doc.get("schema") != "rinkspace.body-fit-continuation.v1":
            continue
        event = cont.parent.name
        base = scope.data / "events" / event
        for programme, item in doc["programmes"].items():
            row = rows.get((event, programme))
            if row is None and (scope.data / "workbench/programmes/status.json").exists():
                continue
            if row is not None and item.get("sha256") not in row["_selected"]:
                continue
            if item.get("sha256"):
                pins.hashes.add(item["sha256"])
            if item.get("parameter"):
                pins.packet((base / item["parameter"]).resolve(), scope)
            pins.movies(item, (base, scope.data))
            if item.get("current"):
                record = (cont.parent / item["current"]).resolve()
                if record.is_file():
                    pins.registration(record, scope, comparison=False)
            for field, value in item.items():
                if field.endswith("replay_config") and value:
                    viewer = (base / value).resolve()
                    if inside(viewer, scope.data) and viewer.is_file():
                        pins.viewer(viewer, scope)

    # Pre-database installations can still have an explicit current registration
    # and its comparison. Never infer membership from a loose viewer or a trial.
    if not (scope.data / "workbench/programmes/status.json").exists():
        for public in events.glob("*/programmes/*"):
            if not inside(public, scope.project) or (public.parents[1].name, public.name) in rows:
                continue
            for name in ("registration.json", "body_review_registration.json"):
                if (public / name).is_file():
                    records.add(public / name)
            for launcher in public.glob("START_*.cmd"):
                command = launcher.read_text(encoding="utf8")
                for role, value in re.findall(r'-(Registration|Index)\s+"([^"]+)"', command, re.I):
                    path = (public / re.sub(r"^%~dp0", "", value, flags=re.I).replace("\\", "/")).resolve()
                    if not inside(path, scope.project) or not path.is_file():
                        continue
                    if role.lower() == "index":
                        index = read(path).get("programmes", {}).get(public.name, {})
                        if not index.get("current"):
                            continue
                        path = (path.parent / index["current"]).resolve()
                    records.add(path)
    for record in records:
        pins.registration(record, scope)
    for folder in list(pins.folders):
        if not inside(folder, scope.data):
            continue
        config = folder / "viewer3d.json"
        if config.is_file():
            pins.viewer(config, scope)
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


def review_slots(scope, pins, *, keep=2, records=None, discover=True):
    """Group receipt excerpts and legacy multi-track exports with their owning movie."""
    from rinkspace.ptz_storage import walk

    if keep < 0:
        raise ValueError("Negative review retention")

    if records is None:
        index = scope.runtime / "body_review_history.json"
        records = [BodyReview.load(r) for r in read(index)] if index.is_file() else []
    groups = {}
    known = set()
    registered = set()
    for review in records:
        pins.media.add(review.source)
        if not scope.owns(review.movie):
            continue
        group = {review.movie, *(p for p, _ in review.excerpts if scope.owns(p))}
        known.update(group)
        groups[review.movie] = group
        if review.parameter in pins.parameters or review.parameter_sha256 in pins.hashes:
            registered.add(review.movie)
    if discover and scope.runtime.is_dir():
        for path, info in walk(scope.runtime):
            if info is None or path in known or path.suffix.lower() != ".mp4":
                continue
            rel = path.relative_to(scope.runtime)
            dirs = [part.lower() for part in rel.parts[:-1]]
            if (not dirs or not any(re.match(r"^(?:review|comparison|body|runs|current_body)(?:_|$)", d)
                                    for d in dirs)
                    or any(d.startswith("pytest-") for d in dirs)
                    or set(dirs) & {"events", "segments", "source", "inputs", "raw", "original", "broadcast"}
                    or path.name.startswith(".") or path.stem.isdigit() or path.stem.lower().startswith(("original_", "raw_", "broadcast_"))
                    or re.search(r"(?:^|[._-])(source|original|broadcast|raw|full_source|render|pending|previous|incomplete)$",
                                 path.stem, re.I)):
                continue
            # Legacy motion and detail tracks of the same version occupy one slot.
            key = re.sub(r"_(motion|steps_3x|25hz|50hz)$", "", path.stem, flags=re.I)
            group = path.with_name(key + ".mp4")
            for i, part in enumerate(dirs):
                if part in {"review", "runs"} and i + 1 < len(dirs):
                    group = scope.runtime.joinpath(*rel.parts[:i + 2])
                    break
                if re.fullmatch(r"(?:trajectory|comparison|review)_v?\d+[\w.-]*", part):
                    group = scope.runtime.joinpath(*rel.parts[:i + 1])
                    break
            groups.setdefault(group, set()).add(path)
    versions = []
    for key, files in groups.items():
        files = {p for p in files if p.is_file() and scope.owns(p) and p.suffix.lower() == ".mp4"}
        if not files:
            continue
        if (key in registered or any(pins.protects(p) or
                any((scope.event, scope.programme, part) in pins.names
                    for part in p.relative_to(scope.runtime).parts) for p in files)):
            registered.add(key)
        versions.append((max(p.stat().st_mtime_ns for p in files), key, files))
    versions.sort(key=lambda row: (row[0], str(row[1])), reverse=True)
    retained, candidates = set(), set()
    for i, (_, key, files) in enumerate(versions):
        (retained if i < max(0, keep) or key in registered else candidates).update(files)
    return retained, candidates - retained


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
        live = references.slots
        if result in references.parameters and slot not in live:
            continue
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
                list(_obsolete_cache(scope, (), lambda: live_references(scope),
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
        def pins():
            result = live_references(scope, registrations=registrations)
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


def evict_results3d_lru(scope, *, max_gib: float | None = None, active=(), apply: bool = True,
                        clean_interrupted: bool = True, quiet_hours: float = 0):
    """Enforce the LRU size cap on derived cache/results3d entries without disturbing live pins or open players."""
    cache_root = scope.data / "cache/results3d"
    if not inside(cache_root, scope.data) or not cache_root.is_dir():
        return []
    max_gib = mesh_limit_gib() if max_gib is None else max_gib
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

    store_lock = scope.commit_lock(blocking=False) if apply else nullcontext(True)
    with store_lock as idle:
        if not idle:
            return []
        if apply and clean_interrupted and not quiet_hours:
            retire_interrupted_previews(scope)
        entries, total_bytes = _scan()
        if total_bytes <= limit_bytes:
            return []
        if apply and not clean_interrupted and not quiet_hours:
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
                if not all((entry / name).is_file() for name in MESH_ARRAYS):
                    continue
                identity = meta.get("identity")
                checksum = identity.get("result") if isinstance(identity, dict) else None
                if slot not in pins.slots and slot[2] not in pins.parameters:
                    if checksum not in pins.hashes:
                        continue
                    # Several historical paths may alias one selected content hash.
                    slot = (*slot[:2], checksum)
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
            if (busy(writer) or busy(entry.parent / ".readers.sqlite")
                    or (quiet_hours and locked_above(entry, cache_root))
                    or busy(entry.parent / f".{name}.readers.sqlite")
                    or not idle_tree(entry, hours=quiet_hours)):
                continue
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
        if apply and not quiet_hours:
            for shot in cache_root.iterdir():
                if inside(shot, cache_root) and shot.is_dir():
                    retire_orphan_locks(shot)
        return evicted


def rotate(scope, current, *, older=(), active=(), registrations=(), apply=True, keep_reviews=2,
           segments=(), sidecars=(), indexes=(), _on_commit=None):
    """Publish under commit_lock after the renderer has verified the complete movie.

    Persist the rolling slot decision in the receipt. Full films stay available
    until a verified archive can retire them.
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
    pins = live_references(scope, active, registrations)
    candidates = {review.movie: review for review in older if owned(review)}
    candidates.update((review.movie, review) for review in records)
    records = list(candidates.values())
    keep, cold = review_slots(scope, pins, records=records, discover=False, keep=keep_reviews)
    pins.media.update(keep)
    pins.media.add(current.movie)

    if apply:
        pending = index.with_suffix(".pending.json")
        if not scope.owns(pending):
            raise ValueError(f"Redirected review history {pending}")
        pending.write_text(json.dumps([dict(r.record(), cold_candidate=r.movie in cold and r != current)
                                       for r in records], indent=2), encoding="utf8")
        pending.replace(index)
        if _on_commit is not None:
            _on_commit()

    # Full films are retired only by a verified archive. Shards can be regenerated.
    owners = {r.movie.parent for r in records if r.movie in cold}
    retired = list(_obsolete_cache(scope, owners, pins, hashes, apply=apply))
    if apply:
        _release_segments(parts, pins.media)
    return retired
