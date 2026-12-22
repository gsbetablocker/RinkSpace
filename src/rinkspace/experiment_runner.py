"""Bind local workbench runs to their source, effective parameters and evidence."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys

from .experiments import Archive, excluded, sha, stamp, uid
from .storage import AssetStore


def redact(argv):
    """Do not copy credentials, inline scripts or shell environments into history."""
    result = []
    hidden = False
    for word in argv:
        flag = word.split("=", 1)[0].lower()
        sensitive = re.search(r"token|passwd|password|secret|api[-_]?key|authorization|credential|cookie", flag)
        if hidden or "://" in word or (sensitive and "=" in word):
            result.append("<redacted>")
        else:
            result.append(word)
        hidden = not hidden and "=" not in word and (sensitive or flag in {
            "-c", "/c", "-e", "-command", "-encodedcommand", "--eval", "--header", "-h",
        })
    return result


def options(argv):
    result = {}
    for i, arg in enumerate(argv):
        if arg.startswith("--"):
            flag, eq, val = arg.partition("=")
            if not eq:
                val = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else True
            result[flag[2:]] = val
    return result


def document(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def environment(env, command):
    runtime = shutil.which(command[0], path=env.get("PATH"))
    info = dict(controller=sys.executable, platform=platform.platform())
    if runtime:
        exe = Path(runtime)
        info.update(executable=str(exe), executable_sha256=sha(exe))
        if exe.samefile(sys.executable):
            info["python"] = sys.version
        elif exe.name.lower().startswith("python"):
            cfg = exe.parent.parent / "pyvenv.cfg"
            if cfg.is_file():
                for line in cfg.read_text(encoding="utf-8").splitlines():
                    if line.startswith("version = "):
                        info["python"] = line.split(" = ", 1)[1]
    packages = {}
    if "python" in info:
        site = exe.parent.parent / "Lib/site-packages"
        lookup = {"path": [str(site)]} if not exe.samefile(sys.executable) and site.is_dir() else {}
        wanted = {"numpy", "scipy", "opencv-python", "opencv-python-headless", "pillow",
                  "torch", "torchvision", "onnxruntime", "onnxruntime-gpu", "av", "pytest", "smplx"}
        for package in importlib.metadata.distributions(**lookup):
            name = (package.name or "").lower()
            if name in wanted:
                packages[name] = package.version
    keys = ("RINKSPACE_DATA_ROOT", "RINKSPACE_INPUT_ROOT", "RINKSPACE_TASK_OUT",
            "RINKSPACE_BODY_NATIVE_LIBRARY", "RINKSPACE_BODY_NATIVE_THREADS", "CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")
    return dict(info, packages=packages, settings={k: env[k] for k in keys if k in env})


def fingerprint(path):
    st = path.stat()
    return st.st_mtime_ns, st.st_size, st.st_ino


def files(path):
    if path.is_file():
        if not excluded(path.name):
            yield path
    elif path.is_dir():
        for p in path.rglob("*"):
            if (p.is_file() and not excluded(str(p.relative_to(path)))
                    and p.resolve().is_relative_to(path)):
                yield p


class Plan:
    """Resolve paths relative to the child process, including on pre-instrumentation branches."""

    def __init__(self, tree, argv, env, inputs=(), outputs=(), cwd=None):
        self.tree = tree
        self.cwd = cwd or tree
        self.argv = argv
        self.params = opt = options(argv)
        self.programme = opt.get("programme-id")
        self.paths = {}
        self.targets = []
        self.required = set()
        self.workflow = "command"
        module = argv[argv.index("-m") + 1] if "-m" in argv[:-1] else ""
        script = next((Path(w).name for w in argv[1:] if not w.startswith("-")), "")
        pipeline = (module.endswith(".exposure_ptz_pipeline") or module == "exposure_ptz_pipeline"
                    or script == "exposure_ptz_pipeline.py")
        analytics = (module == "rinkspace.programme_analytics" or script == "programme_analytics.py"
                     or "programme-analytics" in argv)
        fit = module.rsplit(".", 1)[-1] or Path(script).stem
        if fit in ("coupled_local_refiner", "coupled_body_skate_fit"):
            self.workflow = fit
            self.coupled(env)
        if pipeline or analytics:
            self.workflow = "exposure_ptz_pipeline" if pipeline else "programme-analytics"
            for key in ("motion", "events", "camera-registration", "camera-reg", "bundle", "public-index"):
                if isinstance(opt.get(key), str):
                    self.input(self.path(opt[key]))
            if isinstance(opt.get("events"), str) and not self.programme:
                self.programme = document(self.path(opt["events"])).get("programme_id")
            if isinstance(opt.get("public-index"), str):
                self.public(self.path(opt["public-index"]))
            if isinstance(opt.get("camera-reg") or opt.get("camera-registration"), str):
                self.camera(self.path(opt.get("camera-reg") or opt["camera-registration"]))
            if pipeline:
                self.pipeline(env)
            elif "judges-side-y-sign" not in opt:
                opt["judges-side-y-sign"] = "-1" if "programme-analytics" in argv and "motion" in opt else "auto"
        for key in ("output-dir", "out-dir", "out-json", "out-html"):
            if isinstance(opt.get(key), str):
                self.output(self.path(opt[key]))
        for name in inputs:
            self.input(self.path(name))
        for name in outputs:
            self.output(self.path(name))
        if self.workflow == "command" and not self.targets and env.get("RINKSPACE_TASK_OUT"):
            self.output(self.path(env["RINKSPACE_TASK_OUT"]))
        for k in ("RINKSPACE_BODY_NATIVE_LIBRARY", "RINKSPACE_NATIVE_LIBRARY"):
            if env.get(k):
                self.input(self.path(env[k]))
        for p in self.targets:
            if pipeline and opt.get("stage") != "all" and p.is_dir():
                for item in files(p):
                    if item.suffix in (".json", ".npz", ".npy"):
                        self.required.add(item)
                        self.paths[item] = self.paths[p] + "/" + item.relative_to(p).as_posix()

    def path(self, name):
        return (self.cwd / name).resolve()

    def input(self, path):
        if excluded(str(path)):
            raise ValueError(f"Excluded input path: {path.name}")
        if path.is_relative_to(self.tree):
            rel = "tree/" + path.relative_to(self.tree).as_posix()
        else:
            rel = "inputs/" + path.drive.replace(":", "") + "/" + path.relative_to(path.anchor).as_posix()
        self.paths[path] = rel
        self.required.add(path)

    def output(self, path):
        if path not in self.targets:
            self.paths[path] = "out/" + str(len(self.targets)) + "/" + path.name
            self.targets.append(path)

    def public(self, index):
        rows = document(index).get("programmes")
        row = rows.get(self.programme) if isinstance(rows, dict) else None
        if isinstance(row, dict):
            for key in ("current", "parameter", "events", "camera_registration", "camera_parameter"):
                if isinstance(row.get(key), str):
                    p = (index.parent / row[key]).resolve()
                    if p.is_relative_to(index.parent):
                        self.input(p)

    def camera(self, path):
        record = document(path)
        self.programme = self.programme or record.get("programme_id")
        for key in ("camera", "source"):
            row = record.get(key)
            if isinstance(row, dict):
                raw = row.get("path") or row.get("registered_path")
                if isinstance(raw, str):
                    self.input(self.path(raw))

        scope = path.with_name("rebuild_scope.json")
        if scope.is_file():
            self.input(scope)
        for key in ("snapshot", "structure", "native_library"):
            ref = record.get("geometry_binding", {}).get(key)
            if isinstance(ref, dict) and isinstance(ref.get("path"), str):
                self.input(self.path(ref["path"]))

    def coupled(self, env):
        """Capture indirect observations used by the selected refiner batches."""
        opt = self.params
        for key in ("registration", "bundle", "base-motion", "spec", "projection-test"):
            if isinstance(opt.get(key), str):
                p = self.path(opt[key])
                self.input(p)
                if key == "registration":
                    self.camera(p)
        for root in (env.get("RINKSPACE_DATA_ROOT"), env.get("RINKSPACE_INPUT_ROOT")):
            if root:
                store = AssetStore(self.tree, data_root=root)
                model = store.resolve("environments/body/GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz")
                if model.is_file():
                    self.input(model)
                    break
        if not all(isinstance(opt.get(k), str) for k in ("spec", "batch", "bundle")):
            return
        spec, bundle = self.path(opt["spec"]), self.path(opt["bundle"])
        selected = {i.strip() for i in opt["batch"].split(",")}
        shots, observations = set(), set()
        for batch in document(spec).get("batches", []):
            if opt["batch"].strip().lower() != "all" and batch.get("id") not in selected:
                continue
            observations.update(batch.get("observation_files", []))
            observations.update(i["packet"] for i in batch.get("reference_pose_priors", []) if i.get("packet"))
            shots.update(batch.get("enable_associated_face_shots", []))
            shots.update(i["shot"] for i in batch.get("restore_rtmw_lower_body_ranges", []) if i.get("shot"))
        seen = set()
        while observations:
            path = (spec.parent / observations.pop()).resolve()
            if path in seen or not path.is_relative_to(spec.parent):
                continue
            seen.add(path)
            self.input(path)
            if path.suffix == ".json":
                parent = document(path).get("inherits")
                if isinstance(parent, dict) and parent.get("file"):
                    observations.add(parent["file"])
        for path in (bundle.parent / "source").glob("*_pixels.npz"):
            self.input(path)
        if isinstance(opt.get("masks-dir"), str):
            masks = self.path(opt["masks-dir"])
            self.input(masks)
            self.required.discard(masks)  # Remap the argument, but capture only the requested shots.
        else:
            folders = [p / "exposed_lower_masks" for p in (spec.parent, *bundle.parents[:5])]
            masks = next((d for d in folders if (d / "shots").is_dir()), None)
        if masks:
            for shot in shots:
                if isinstance(shot, str) and re.fullmatch(r"[\w.-]+", shot) and shot not in (".", ".."):
                    path = masks / "shots" / shot / "rtmw133_associated.npz"
                    if path.is_file():
                        self.input(path)

    def pipeline(self, env):
        opt = self.params
        opt.setdefault("stage", "all")
        opt.setdefault("clearance-workers", "4")
        opt.setdefault("max-clearance-joint-deg", "15.0")
        opt.setdefault("allow-qa-fail", False)
        opt["crop-broadcast-clock"] = "no-crop-broadcast-clock" not in opt
        if isinstance(opt.get("inputs-dir"), str):
            path = self.path(opt["inputs-dir"])
            self.input(path)
        store = AssetStore(self.tree, data_root=env.get("RINKSPACE_DATA_ROOT"))
        for p in (store.resolve("models/cache/sam2.1-hiera-tiny"),
                  store.resolve("cache/pretrained/rtmw/rtmw_l_384x288.onnx"),
                  store.data / "cache/pretrained/rtmw/rtmw_l_384x288.onnx",
                  store.data / "build/body_foot_gpu/body_foot_cuda.dll"):
            if p.exists():
                self.input(p)

    def remap(self):
        result = {}
        for i, arg in enumerate(self.argv):
            value = arg.split("=", 1)[-1] if arg.startswith("-") else arg
            if not value.startswith("-") and value != "<redacted>":
                try:
                    path = self.path(value)
                except (OSError, ValueError):
                    continue
                if path in self.paths:
                    result[str(i)] = self.paths[path]
                elif path.is_relative_to(self.tree) and path.is_file() and path.suffix == ".py":
                    result[str(i)] = "tree/" + path.relative_to(self.tree).as_posix()
        return result

    def output_files(self):
        for root in self.targets:
            for p in files(root):
                if self.workflow == "programme-analytics" and root.is_dir() and p.name not in {
                        "analysis_report.json", "report.html"}:
                    continue
                name = self.paths[root].replace("out/", "results/", 1)
                if p != root:
                    name += "/" + p.relative_to(root).as_posix()
                yield p, name

    def capture(self, archive, record):
        record.update(inputs={}, outputs={}, missing=[], remap=self.remap(),
                      destinations=list(map(str, self.targets)))
        if any(archive.root.is_relative_to(p) for p in [*self.required, *self.targets]):
            raise ValueError("Narrow the input or output directory. It includes the experiment archive.")
        self.before = {p: fingerprint(p) for p, _ in self.output_files()}
        self.observed = {}
        for root in sorted(self.required):
            if not root.exists():
                record["missing"].append(str(root))
                continue
            for p in files(root):
                if (self.workflow == "exposure_ptz_pipeline" and isinstance(self.params.get("inputs-dir"), str)
                        and root == self.path(self.params["inputs-dir"])):
                    if not (p.name == "stature_seed_inputs.npz" or
                            (p.parent.name == "source" and p.name.endswith(("_pixels.npz", "_smplx_skates.npz")))):
                        continue
                name = self.paths[root]
                if p != root:
                    name += "/" + p.relative_to(root).as_posix()
                self.observed[p] = fingerprint(p)
                record["inputs"][str(p)] = dict(archive.freeze(p), restore=name)

    def collect(self, archive, record):
        record["changed_inputs"] = [str(p) for p, old in self.observed.items()
                                    if not p.is_file() or old != fingerprint(p)]
        for path, name in self.output_files():
            if self.before.get(path) == fingerprint(path):
                continue
            record["outputs"][str(path)] = dict(archive.freeze(path), restore=name)
            if self.workflow == "programme-analytics" and path.suffix == ".json":
                info = document(path).get("provenance", {})
                record["provenance"] = {k: info[k] for k in (
                    "programme_id", "parameter_sha256", "source_sha256", "camera_sha256",
                    "input_sha256", "source_pts_range", "time_base", "clock_policy") if k in info}
                record["programme"] = info.get("programme_id", self.programme)
            if path.name == "qa_gate.json":
                record["qa_passed"] = document(path).get("passed")


def execute(archive, tree, route, card, argv, env, call, *, purpose=None, baseline=None,
            inputs=(), outputs=(), cwd=None):
    command = redact(list(map(str, argv)))
    plan = Plan(tree, command, env, inputs, outputs, cwd=cwd)
    source = archive.snapshot(tree)
    if baseline:
        archive.read(baseline)
    elif plan.workflow != "command":
        prior = next((r for r in archive.records(workflow=plan.workflow, state="succeeded")
                      if r.get("card") == card and r.get("programme") == plan.programme
                      and not r.get("record_error") and not r.get("source_after")
                      and not r.get("changed_inputs") and not r.get("missing")), None)
        baseline = prior["id"] if prior else None
    item = dict(id=uid(), started=stamp(), pid=os.getpid(), state="preparing", source=source,
                route=route, card=card, tree=str(tree), cwd=str(plan.cwd), workflow=plan.workflow,
                purpose=purpose, programme=plan.programme, parameters=plan.params,
                argv=command, environment=environment(env, command), baseline=baseline)
    archive.save(item)
    print(f"RinkSpace experiment {item['id']}", file=sys.stderr, flush=True)
    try:
        plan.capture(archive, item)
        item["state"] = "running"
        archive.save(item)
        if plan.workflow != "command":
            env["RINKSPACE_EXPERIMENT_ID"] = item["id"]
        code = call()
        item.update(exit_code=code, state="succeeded" if code == 0 else "failed")
        return code
    except BaseException as exc:
        item["error"] = type(exc).__name__
        if isinstance(exc, ModuleNotFoundError):
            item["missing_module"] = exc.name
        if isinstance(exc, SystemExit):
            item["exit_code"] = exc.code if isinstance(exc.code, int) else 1
        item["state"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    finally:
        item["finished"] = stamp()
        try:
            if hasattr(plan, "before"):
                plan.collect(archive, item)
            after = archive.snapshot(tree)
            if after != source:
                item["source_after"] = after
                item["checkpoint"] = archive.checkpoint(tree, route, card, source=after)
        except Exception as exc:
            item["record_error"] = type(exc).__name__
            print(f"Incomplete experiment evidence: {exc}", file=sys.stderr)
        if item["state"] == "succeeded" and (plan.workflow != "command" or purpose):
            item["review"] = "pending"
        archive.save(item)


def local_cli(module, args, call):
    """Direct entry points opt in only in a locally bound checkout. Never write in a public clone."""
    if ("--help" in args or "-h" in args or os.environ.get("RINKSPACE_EXPERIMENT_ID")
            or os.environ.get("RINKSPACE_EXPERIMENTS") == "off"):
        return call()
    tree = Path(__file__).resolve().parents[2]
    if not (tree / ".git").exists():
        return call()
    data = AssetStore(tree).data
    route, card = "main", None
    if tree.parent.name == "w":
        data = tree.parent.parent
        route = tree.name
        home = data / "workbench/tasks" / route
        spec = document(home / "start.json")
        if not (home / "ready.json").is_file() or not spec.get("card"):
            return call()
        card = spec["card"]
    binding = document(data / "workbench/trello.json")
    if not binding.get("primary") or (route == "main" and Path(binding["primary"]).resolve() != tree):
        return call()
    return execute(Archive(data), tree, route, card, [sys.executable, "-m", module, *args],
                   os.environ.copy(), call, cwd=Path.cwd())
