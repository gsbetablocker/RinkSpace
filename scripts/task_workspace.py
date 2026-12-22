"""Create independent Git worktrees for research and web work. No commits or merges."""
from __future__ import annotations

import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rinkspace.experiments import Archive, SOURCE, git, sha, status
from rinkspace.experiment_runner import execute
from rinkspace.path_policy import windows_path_units
from rinkspace.storage import AssetStore, read_storage_mapping


def confined(parent, name):
    p = parent / name
    if Path(name).anchor or ".." in Path(name).parts or p.resolve() != p or not p.is_relative_to(parent):
        raise ValueError(f"Unexpected link or path outside workspace: {p}")
    return p


def locations(data, key):
    if not re.fullmatch(r"[1-9][0-9]{0,6}[a-z]?", key):
        raise ValueError("Use the card number with an optional lowercase route letter, e.g. 4a")
    return confined(data, "w/" + key), confined(data, "workbench/tasks/" + key)


def write_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def task_config(origin, home):
    config = read_storage_mapping(origin)
    # Preserve specific legacy remaps before translating the old checkout prefix.
    aliases = {**config.get("project_paths", {}), ".": "."}
    return dict(schema_version="rinkspace.storage.v1", data_root=str(home / "data"),
                legacy_root=str(origin), event_root=config.get("event_root", "."),
                project_paths=aliases, archive_vault=config.get("archive_vault", {}))


def selected(root, names, changes):
    """Copy only explicitly named, Git-visible text inputs; never an entire dirty tree."""
    result = {}
    for name in names:
        path = confined(root, name)
        if name not in changes or changes[name] not in (" M", "??"):
            raise ValueError(f"Expected a modified or new unstaged file in git status: {name}")
        if (path.suffix.lower() not in {".py", ".md", ".json", ".toml", ".yaml", ".yml",
                                      ".cpp", ".cu", ".h", ".hpp", ".cuh", ".ps1", ".js",
                                      ".mjs", ".ts", ".css", ".svg", ".xml", ".html", ".txt"}
                or any(x.startswith(".") and x != ".github" for x in Path(name).parts)
                or re.search(r"(?i)(^|[/._-])(credentials?|secrets?|tokens?|passwords?|private[_-]?key|api[_-]?key)([./_-]|$)", name)
                or not path.is_file()):
            raise ValueError(f"Not a selectable source file: {name}")
        result[name] = sha(path)
    return result


def verify_tree(tree, origin, branch):
    if (Path(git(tree, "rev-parse", "--show-toplevel")).resolve() != tree
            or git(tree, "branch", "--show-current") != branch
            or git(tree, "rev-parse", "--path-format=absolute", "--git-common-dir")
            != git(origin, "rev-parse", "--path-format=absolute", "--git-common-dir")):
        raise ValueError("Unexpected worktree, common directory or branch. Stop before writing.")


def requested_files(tracked, paths):
    """Literal repo-relative files or directories. Never interpret Git pathspecs."""
    result = set()
    for raw in paths:
        path = raw.replace("\\", "/").rstrip("/")
        found = {n for n in tracked if n == path or n.startswith(path + "/")}
        if not path or not found:
            raise ValueError(f"No tracked file or directory at this revision: {raw}")
        result.update(found)
    return result


def checkout_plan(origin, base, tracked, seeds, paths, full):
    requested = requested_files(tracked, paths)
    if full or origin != ROOT:
        return tracked
    # Event tools are executable source. The registry is consulted even on a cache miss.
    keep = {n for n in tracked if not n.startswith(("events/", "models/"))
            or Path(n).suffix.lower() in SOURCE}
    registry = "configs/packed_assets.json"
    if registry in tracked or registry in seeds:
        raw = ((origin / registry).read_bytes() if registry in seeds
               else git(origin, "show", base + ":" + registry, binary=True))
        for name in json.loads(raw).get("indexes", []):
            if name not in tracked and name not in seeds:
                raise ValueError(f"Missing packed asset index: {name}")
            keep.add(name)
    return (keep | requested | set(seeds)) & tracked


def git_paths(tree, names, *args):
    if names:
        # Literal UTF-8 paths, NUL separated, independent of Windows command length.
        git(tree, *args, "-z", "--stdin", input_bytes=("\0".join(sorted(names)) + "\0").encode())


def fill_lfs(tree, names):
    attrs = tree / ".gitattributes"
    if not names or not attrs.is_file() or "filter=lfs" not in attrs.read_text(encoding="utf-8"):
        return
    for line in git(tree, "lfs", "ls-files", "--long", "HEAD").splitlines():
        oid, _, name = line.split(" ", 2)
        if name in names:
            git(tree, "lfs", "checkout", "--", name)
            if sha(confined(tree, name)) != oid:
                raise ValueError(f"Missing or incorrect offline LFS data: {name}")


def checkout(tree, base, tracked, keep):
    # Only this worktree's index changes. Enabling sparse-checkout globally would
    # migrate the existing core.worktree setting of the external Git directory.
    git(tree, "read-tree", base)
    git_paths(tree, tracked - keep, "update-index", "--skip-worktree")
    git_paths(tree, keep, "checkout-index", "--index")
    fill_lfs(tree, keep)


def sync_index(tree):
    """Make a manually created file at an omitted path visible to status and snapshots."""
    entries = git(tree, "ls-files", "-t", "-z").split("\0")
    skipped = {e[2:] for e in entries if e.startswith("S ")}
    present = {n for n in skipped if os.path.lexists(tree / n)}
    for name in present:
        confined(tree, name)
    git_paths(tree, present, "update-index", "--no-skip-worktree")
    return skipped - present


def materialize(data, key, paths):
    tree, _, spec = binding(data, key)
    if not spec.get("lean"):
        raise ValueError("Expected a lightweight research workspace")
    tracked = set(filter(None, git(tree, "ls-files", "-z").split("\0")))
    wanted = requested_files(tracked, paths)
    pending = wanted & sync_index(tree)
    for name in pending:
        confined(tree, name)
    # checkout-index refuses to replace an existing path, even if it appeared
    # between the checks and checkout. Never use --force here.
    git_paths(tree, pending, "checkout-index", "--ignore-skip-worktree-bits")
    git_paths(tree, pending, "update-index", "--no-skip-worktree")
    fill_lfs(tree, pending)
    return dict(worktree=str(tree), added=len(pending),
                bytes_added=sum((tree / n).stat().st_size for n in pending))


def create(data, key, origin, card, paths, *, with_paths=(), full=False):
    tree, home = locations(data, key)
    branch = "codex/task-" + key
    if not re.fullmatch(r"[a-zA-Z0-9]{8}", card):
        raise ValueError("Expected the short Trello card ID after /c/")
    if tree.exists() or home.exists():
        raise ValueError("Route already reserved. Inspect it with check or choose another letter.")
    if origin.is_relative_to(data) or data.is_relative_to(origin):
        raise ValueError("Use the original checkout and a separate data root")
    if Path(git(origin, "rev-parse", "--show-toplevel")).resolve() != origin:
        raise ValueError("Expected the root of a Git checkout")
    if git(origin, "branch", "--list", branch):
        raise ValueError(f"Branch already exists: {branch}")
    base = git(origin, "rev-parse", "HEAD")
    seeds = selected(origin, paths, status(origin))
    tracked = set(filter(None, git(origin, "ls-tree", "-rz", "--name-only", base).split("\0")))
    keep = checkout_plan(origin, base, tracked, seeds, with_paths, full)
    for name in tracked | set(seeds):
        path = tree / name
        if windows_path_units(path.name) > 255 or (
                "onedrive" in str(tree).lower() and windows_path_units(str(path)) >= 260):
            raise ValueError(f"Use a shorter route or data path: {path}")
    common = Path(git(origin, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    for sub in ("logs/refs/heads/" + branch, "worktrees/" + key + "/logs/HEAD.lock"):
        if windows_path_units(str(common / sub)) >= 260:
            raise ValueError("Git metadata path too long")

    # Exclusive creation also reserves the output namespace across both repositories.
    home.mkdir(parents=True, exist_ok=False)
    for name in ("data", "out", "tmp"):
        (home / name).mkdir()
    spec = dict(card=card, origin=str(origin), base=base, branch=branch, inputs=seeds,
                lean=origin == ROOT and not full, with_paths=list(with_paths))
    write_json(home / "start.json", spec)
    tree.parent.mkdir(exist_ok=True)
    git(origin, "worktree", "add", "--quiet", "--no-checkout", "-b", branch, str(tree), base)
    verify_tree(tree, origin, branch)
    if git(tree, "rev-parse", "HEAD") != base:
        raise ValueError("Base changed during checkout")
    checkout(tree, base, tracked, keep)
    if status(tree):
        raise ValueError("Expected a clean worktree before importing changes")
    if origin == ROOT:
        write_json(confined(tree, "configs/storage.json"), task_config(origin, home))
        if Path(read_storage_mapping(tree)["data_root"]).resolve() != home / "data":
            raise ValueError("Incorrect output root")
    for name, expected in seeds.items():
        content = confined(origin, name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Input changed during creation: {name}")
        target = confined(tree, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        if sha(target) != expected or target.samefile(origin / name):
            raise ValueError(f"Source copy failed: {name}")
    if set(status(tree)) != set(seeds) or git(origin, "rev-parse", "HEAD") != base:
        raise ValueError("Unexpected delta during creation; inspect both worktrees")
    if selected(origin, paths, status(origin)) != seeds:
        raise ValueError("Inputs changed during creation")
    write_json(home / "ready.json", {"start_sha256": sha(home / "start.json")})
    return dict(inspect(data, key), omitted_files=len(tracked - keep))


def binding(data, key):
    tree, home = locations(data, key)
    ready = json.loads((home / "ready.json").read_bytes())
    if ready["start_sha256"] != sha(home / "start.json"):
        raise ValueError("Workspace binding changed")
    spec = json.loads((home / "start.json").read_bytes())
    origin = Path(spec["origin"])
    verify_tree(tree, origin, spec["branch"])
    for name in ("data", "out", "tmp"):
        if not confined(home, name).is_dir():
            raise ValueError(f"Missing task directory: {name}")
    if origin == ROOT:
        cfg = read_storage_mapping(tree)
        if Path(cfg["data_root"]).resolve() != home / "data":
            raise ValueError("Workspace data root changed")
    if spec.get("lean"):
        sync_index(tree)
    return tree, home, spec


def inspect(data, key):
    tree, home, spec = binding(data, key)
    origin = Path(spec["origin"])
    delta = status(tree)
    def changed_files(repo, local):
        # The working delta is already in status. A normal diff may refresh
        # the original checkout's index even with GIT_OPTIONAL_LOCKS=0.
        tracked = git(repo, "diff", "--cached", "--no-renames", "--name-only", "-z", spec["base"], "--")
        return set(filter(None, tracked.split("\0"))) | set(local)
    seeded = spec["inputs"]
    touched = changed_files(tree, delta)
    overlap = touched & changed_files(origin, status(origin))
    conflicts = [n for n in overlap | set(seeded) if n not in seeded or not (origin / n).is_file()
                 or sha(confined(origin, n)) != seeded[n]]
    revised = [n for n in seeded if not (tree / n).is_file()
               or sha(confined(tree, n)) != seeded[n]]
    return dict(card=spec["card"], worktree=str(tree), branch=spec["branch"], base=spec["base"],
                head=git(tree, "rev-parse", "HEAD"), origin_head=git(origin, "rev-parse", "HEAD"),
                data=str(home / "data"), output=str(home / "out"), changes=delta,
                review_paths=sorted(touched), origin_overlap=sorted(overlap),
                changed_since_import=sorted(revised), origin_changed=sorted(conflicts))


def web_assets(data, key):
    """Populate just the local replay versions in this checkout's catalogue."""
    tree, _, spec = binding(data, key)
    origin = Path(spec["origin"])
    catalog = confined(tree, "dist/data/catalog.json")
    if origin == ROOT or not catalog.is_file():
        raise ValueError("Expected a web checkout with a local catalogue")
    files = {}
    for row in json.loads(catalog.read_bytes()):
        slug, version = row["id"], row["version"]
        if not re.fullmatch(r"[a-z0-9-]+", slug) or not re.fullmatch(r"[a-f0-9]{12}", version):
            raise ValueError("Invalid programme directory")
        folder = confined(origin, f"dist/programs/{slug}/{version}")
        if not (folder / "manifest.json").is_file():
            raise ValueError(f"Missing local replay: {slug}/{version}")
        pattern = (r"manifest\.json|(?:cover|poster)\.webp|share\.png|"
                   r"(?:analysis|clock|rink|replay|report)\.[0-9a-f]{12}\.(?:bin|json|glb)")
        for entry in folder.iterdir():
            if (not re.fullmatch(pattern, entry.name)
                    or not entry.is_file()):
                continue
            name = entry.relative_to(origin).as_posix()
            source = confined(origin, name)
            target = confined(tree, name)
            if target.exists() and (target.samefile(source) or sha(target) != sha(source)):
                raise ValueError(f"Refusing to replace workspace asset: {name}")
            files[name] = sha(source)
    for name, expected in files.items():
        target = confined(tree, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(confined(origin, name).read_bytes())
        if sha(target) != expected:
            raise ValueError(f"Asset changed: {name}")
    return {"worktree": str(tree), "verified_assets": len(files)}


def run(data, key, command, **options):
    tree, home, spec = binding(data, key)
    if not command:
        raise ValueError("Missing task command")
    if command[0] == "python":
        command[0] = sys.executable
    env = dict(os.environ, RINKSPACE_DATA_ROOT=str(home / "data"), RINKSPACE_INPUT_ROOT=str(data),
               RINKSPACE_TASK_OUT=str(home / "out"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(tree / "src"), str(tree)]),
               TEMP=str(home / "tmp"), TMP=str(home / "tmp"), TMPDIR=str(home / "tmp"))
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(k, None)

    def launch():
        try:
            if (Path(command[0]).stem.lower() in {"pytest", "py.test"} or
                    (Path(command[0]).stem.lower().startswith("python") and
                     any(command[i:i + 2] == ["-m", "pytest"] for i in range(1, len(command))))):
                # pytest normally retains several runs of full fixture directories.
                # Keep these separate from explicit task outputs and user --basetemp.
                with tempfile.TemporaryDirectory(dir=home / "tmp", prefix="pt-") as tmp:
                    tmp_path = confined(home / "tmp", Path(tmp).name)
                    opts = env.get("PYTEST_ADDOPTS", "")
                    child = dict(env, TEMP=tmp, TMP=tmp, TMPDIR=tmp,
                                 PYTEST_ADDOPTS=f'{opts} -o "cache_dir={tmp_path.as_posix()}/cache"')
                    return subprocess.run(command, cwd=tree, env=child).returncode
            return subprocess.run(command, cwd=tree, env=env).returncode
        finally:
            if spec.get("lean"):
                sync_index(tree)

    if command[1:] in (["-V"], ["--version"]) or "--help" in command:
        return launch()
    from rinkspace.viewer3d.cache_use import file_lock

    # Keep the task's own activity marker outside the ancestry of its GC targets.
    running = confined(home, ".running")
    running.mkdir(exist_ok=True)
    marker = running / f"{uuid.uuid4().hex}.lock"
    try:
        with file_lock(marker):
            return execute(Archive(data), tree, key, spec["card"], command, env, launch, task_home=home, **options)
    finally:
        marker.unlink(missing_ok=True)


def add_commands(commands):
    sub = commands.add_parser("checkpoint", help="Save a worktree, main or website without a Git commit")
    sub.add_argument("key")
    sub = commands.add_parser("history", help="Newest first, across routes by default")
    sub.add_argument("key", nargs="?")
    for field in ("card", "programme", "workflow", "review", "state"):
        sub.add_argument("--" + field)
    sub.add_argument("--limit", type=int, default=20)
    for name in ("show", "verify", "restore", "review", "compare"):
        sub = commands.add_parser(name)
        sub.add_argument("id")
        if name == "verify":
            sub.add_argument("--live", action="store_true", help="Also check inputs at original paths")
        elif name == "restore":
            sub.add_argument("--source-only", action="store_true", help="Recover code without media dependencies")
        elif name == "review":
            sub.add_argument("decision", choices=("accepted", "rejected", "uncertain", "pending"))
            sub.add_argument("--note", required=True)
        elif name == "compare":
            sub.add_argument("second")


def experiment_command(data, args):
    archive = Archive(data)
    if args.action == "checkpoint":
        if args.key in ("main", "website"):
            binding_file = data / "workbench/trello.json"
            tree = Path(json.loads(binding_file.read_bytes())[
                "primary" if args.key == "main" else "website"]).resolve()
            if Path(git(tree, "rev-parse", "--show-toplevel")).resolve() != tree:
                raise ValueError("Unexpected repository root")
            card = None
        else:
            tree, _, spec = binding(data, args.key)
            card = spec["card"]
        return {"checkpoint": archive.checkpoint(tree, args.key, card)}
    if args.action == "history":
        fields = ["id", "started", "route", "card", "workflow", "programme", "purpose", "state",
                  "review", "baseline", "record_error", "checkpoint", "error", "missing_module",
                  "changed_inputs", "qa_passed", "disk"]
        records = archive.records(route=args.key, card=args.card, workflow=args.workflow,
                                  state=args.state, review=args.review, programme=args.programme)
        return [{k: item[k] for k in fields if item.get(k) not in (None, [])}
                for item in islice(records, args.limit)]
    if args.action == "compare":
        return archive.compare(args.id, args.second)
    if args.action == "review":
        return archive.review(args.id, args.decision, args.note)
    if args.action == "restore":
        return archive.restore(args.id, source_only=args.source_only)
    if args.action == "verify":
        return archive.verify(args.id, args.live)
    record = archive.read(args.id)
    snapshot = archive.source(record["source"])
    return dict(record, head=snapshot["head"], branch=snapshot["branch"], changes=snapshot["changes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for mode in ("create", "check", "run", "web-assets", "materialize"):
        sub = commands.add_parser(mode)
        sub.add_argument("key", help="Trello number and optional route letter")
        if mode == "create":
            sub.add_argument("--card", required=True, help="short ID for the same Trello card")
            sub.add_argument("--repo", type=Path, default=ROOT)
            sub.add_argument("--include", nargs="+", action="extend", default=[], metavar="PATH")
            scope = sub.add_mutually_exclusive_group()
            scope.add_argument("--with-path", nargs="+", action="extend", default=[], metavar="PATH",
                               help="Also check out these tracked files or directories")
            scope.add_argument("--full", action="store_true", help="Include all events and model data")
        if mode == "materialize":
            sub.add_argument("paths", nargs="+", metavar="PATH")
        if mode == "run":
            sub.add_argument("--allow-low-space", action="store_true", help="Explicitly bypass the high-cache space gate")
            sub.add_argument("--high-cache", action="store_true", help="Mark an opaque task as a high-cache job")
            sub.add_argument("--growth-gib", type=float, help="Warn on net growth over this many GiB (default 5)")
            sub.add_argument("--purpose")
            sub.add_argument("--baseline")
            sub.add_argument("--input", dest="inputs", action="append", default=[])
            sub.add_argument("--output", dest="outputs", action="append", default=[])
            sub.add_argument("command", nargs=argparse.REMAINDER)
    add_commands(commands)
    args = parser.parse_args()
    try:
        assets = AssetStore(ROOT)
        if not assets.configured or assets.data.is_relative_to(ROOT):
            raise ValueError("Configure an external RinkSpace data root first")
        data = assets.data
        if args.action == "run":
            return run(data, args.key, args.command, purpose=args.purpose, baseline=args.baseline,
                       inputs=args.inputs, outputs=args.outputs, allow_low_space=args.allow_low_space,
                       high_cache=args.high_cache, growth_gib=args.growth_gib)
        if args.action == "create":
            result = create(data, args.key, args.repo.resolve(), args.card, args.include,
                            with_paths=args.with_path, full=args.full)
        elif args.action == "materialize":
            result = materialize(data, args.key, args.paths)
        elif args.action == "web-assets":
            result = web_assets(data, args.key)
        elif args.action == "check":
            result = inspect(data, args.key)
            result["checkpoint"] = Archive(data).checkpoint(Path(result["worktree"]), args.key, result["card"])
        else:
            result = experiment_command(data, args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2 if args.action == "verify" and not result["valid"] else 0
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as err:
        print(f"task workspace: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
