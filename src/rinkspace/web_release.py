"""Private research-to-web receipts. Read and archive only. No deploy or Git writes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import os
import subprocess
import sys
import uuid
from zipfile import ZipFile

from .experiments import Archive, digest, git, publish, safe_path, sha, stamp
from .programme_db import Database, load
from .programme_publication import CATALOGUE, DATA, fetch, identity


def require(valid, message):
    if not valid:
        raise ValueError(message)


def public_bytes(raw, rules):
    """Use the website's declarative wording rules, without running code from a checkout."""
    def convert(v):
        if isinstance(v, dict):
            return {k: (rules["phase_method"].get(x, x) if k == "phase_method" and isinstance(x, str)
                        else convert(x)) for k, x in v.items()}
        if isinstance(v, list):
            return [convert(x) for x in v]
        if isinstance(v, str):
            for old, new in rules["replacements"]:
                v = v.replace(old, new)
        return v

    return (json.dumps(convert(raw), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def asset_names(manifest):
    """Enumerate only manifest-declared website assets. Never scan a checkout for upload."""
    paths = {"manifest.json": None}
    for key in ("analysis", "replay", "rink", "clock_table", "report", "poster", "cover", "share"):
        ref = manifest.get(key)
        if not ref:
            continue
        name = ref if isinstance(ref, str) else ref["path"]
        expected = manifest.get(key + "_sha256") if isinstance(ref, str) else ref["sha256"]
        require(re.fullmatch(r"[\w.-]+\.(bin|glb|webp|png|json)", name) and name not in paths,
                f"Invalid {key} asset")
        paths[name] = expected
    return paths


class Release:
    def __init__(self, archive, slug, version):
        self.archive = archive
        identity(dict(id=slug, version=version, manifest=f"programs/{slug}/{version}/manifest.json"))
        self.folder = f"web/dist/programs/{slug}/{version}/"
        self.items = {}
        self.data = dict(schema="rinkspace.web-release.v1", slug=slug, version=version, files=self.items)

    def add(self, name, path, expected=None):
        path = Path(path)
        require(path.is_file() and path.resolve() == path, f"Missing file or unexpected link: {path}")
        require(name not in self.items, f"Duplicate release path: {name}")
        item = self.archive.freeze(path, release_asset=True)
        require("reference" not in item, f"Cannot restore from a live reference: {name}")
        if expected:
            require(expected == item["sha256"], f"SHA-256 mismatch: {name}")
        self.items[name] = item
        return item["sha256"]

    def assets(self, directory, *, historical=False):
        manifest = load(directory / "manifest.json")
        require(manifest["programme"] == self.data["slug"] and manifest["version"] == self.data["version"]
                and manifest["version"] == manifest["parameter_sha256"][:12], "Manifest identity mismatch")
        for name, expected in asset_names(manifest).items():
            self.add(self.folder + name, directory / name, expected)
        self.data["identity"] = {k: manifest[k] for k in (
            "parameter_sha256", "camera_sha256", "source_result_sha256", "scene_sha256")}
        self.data["asset_id"] = digest(self.items)
        self.data["has_report"] = bool(manifest.get("report"))
        if not historical:
            for field in self.data["identity"].values():
                require(re.fullmatch("[a-f0-9]{64}", field), "Incomplete release identity")
            require(all(manifest.get(k) for k in ("report", "analysis", "replay", "rink")),
                    "Incomplete active web assets")
        return manifest

    def evidence(self, database, row, manifest, rules_path, *, bundle=None):
        event, key = row["event"], row["programme"]
        self.data.update(event=event, programme=key)
        loc = database.project / "events" / event / "programmes" / key
        runtime = database.data / "events" / event / "programmes" / key
        entry = row["evidence"]["人体登记"]
        reg = database.project / entry["path"].removeprefix("repo/")
        self.add("research/" + reg.name, reg, entry["sha256"])
        body = load(reg)
        motion = body["sha256"]
        require(body["programme_id"] == key and motion == manifest["parameter_sha256"]
                and body["camera_sha256"] == manifest["camera_sha256"], "Research version mismatch")
        require(not body.get("withdrawn"), "Withdrawn registration")

        def within(path, *roots):
            p = Path(path).resolve()
            require(any(p.is_relative_to(base) for base in roots), f"Wrong programme: {p.name}")
            return p

        def save(name, path, expected=None):
            return self.add("research/" + name, path, expected)

        save("motion.npz", within(body["parameter"], loc, runtime), motion)
        review = body["review"]
        raw_path = within(review["analysis_report_json"], runtime)
        hashes = body.get("checksums", {})
        report_sha = save("analysis_report.json", raw_path, hashes.get("analysis_report_json"))
        report = load(raw_path)
        prov = report["provenance"]
        scope = body.get("programme_scope") or body
        require(prov["programme_id"] == key and prov["parameter_sha256"] == motion
                and prov["camera_sha256"] == body["camera_sha256"]
                and prov["source_sha256"] == body["source"]["sha256"]
                and prov["time_base"] == body["source_time_base"]
                and prov["source_pts_range"] == scope["source_pts"], "Report input or clock mismatch")
        require(public_bytes(report, load(rules_path)) ==
                self.archive.unpack(self.items[self.folder + manifest["report"]["path"]]),
                "Public report differs from the registered analysis")
        self.add("web/scripts/public_report_rules.json", rules_path)
        self.data["report"] = dict(raw=report_sha, public=manifest["report"]["sha256"],
                                   policy=prov["clock_policy"], pts=prov["source_pts_range"],
                                   time_base=prov["time_base"], source=prov["source_sha256"])
        viewer = within(body.get("motion_viewer") or review["viewer3d"], runtime)
        view = load(viewer)
        selected = [v for v in view["variants"] if v["id"] == view["default_variant"]]
        require(len(selected) == 1 and selected[0]["parameter_sha256"] == motion, "Wrong viewer version")
        variant = selected[0]
        require(variant["result_sha256"] == manifest["source_result_sha256"], "Wrong source replay")
        save("viewer3d.json", viewer)
        save("player_motion.npz", within(variant["result"], runtime), variant["result_sha256"])
        for label, filename in (("相机登记", "camera.json"), ("相机参数", "camera.npz"),
                                ("相机锁", "camera_lock.json"), ("拟合登记", "fit.json"),
                                ("actions", "actions.json"), ("events", "events.json")):
            ref = row["evidence"].get(label)
            if ref:
                p = within(loc / Path(ref["path"]).name, loc)
                save(filename, p, ref["sha256"])
        require(self.items["research/camera.npz"]["sha256"] == manifest["camera_sha256"],
                "Camera packet mismatch")
        if body.get("annotation"):
            ann = within(loc / body["annotation"], loc)
            save("annotation.json", ann, body["annotation_sha256"])
            used = raw_path.parent / "events_review.json"
            used = used if used.is_file() else ann
            save("report_events.json", used, prov["annotation_sha256"])
            require(body["scene_sha256"] == manifest["scene_sha256"] == prov["scene_sha256"],
                    "Scene version mismatch")
            save("scene.json", within(body["scene"], loc.parents[1] / "scene"), body["scene_sha256"])
            if body.get("score"):
                save("score.npz", within(body["score"], runtime), body["score_sha256"])
            # These nearby working scripts are clues, never treated as the generator.
            for folder, names in (
                (raw_path.parent, ("report.py", "common.py")),
                (raw_path.parents[1] / "check", ("rr.py", "st_rr.py", "mkreport.py")),
                (Path(body["parameter"]).parent / "check", ("redo_rr.py", "redo_mkreport.py")),
            ):
                for filename in names:
                    if (folder / filename).is_file():
                        save("working_scripts/" + filename, within(folder / filename, runtime))
            for name in ("scope.json", "qa.json", "timer.npz"):
                if (raw_path.parent / name).is_file():
                    save(name, raw_path.parent / name)
        else:
            inputs = prov["input_sha256"]
            for label, name in (("camera_registration", "camera.json"), ("events", "events.json")):
                require(self.items["research/" + name]["sha256"] == inputs[label], f"Wrong {label}")
            if inputs.get("source_observations"):
                expected = inputs["source_observations"]
                choices = [within(bundle, runtime)] if bundle else sorted(runtime.glob("runs/*/inputs/*bundle*.npz"))
                observed = next((p for p in choices if database.hash(p) == expected), None)
                require(observed, "Missing registered source observations. Supply --bundle.")
                save("observations.npz", within(observed, runtime), expected)
            camera = load(loc / Path(row["evidence"]["相机登记"]["path"]).name)
            geometry = camera.get("geometry_binding", {})
            for label in ("snapshot", "structure"):
                if label in geometry:
                    ref = geometry[label]
                    save("field/" + Path(ref["path"]).name,
                         within(ref["path"], loc.parents[1] / "scene"), ref["sha256"])
            self.data["native_library"] = geometry.get("native_library", {}).get("sha256")
            index = loc.parents[1] / "public_results.json"
            if index.is_file() and key in load(index)["programmes"]:
                save("public_results.json", index)
        self.data["declared_base"] = prov.get("base_commit")
        self.data["declared_dirty"] = prov.get("working_tree")

    def cpu_package(self, directory):
        """Bind a local single-programme ZIP by its five frozen input files."""
        key = self.data["programme"]
        choices = list(Path(directory).resolve().glob(f"rinkspace-*-{key}.zip"))
        require(len(choices) == 1, f"Expected one CPU package for {key}")
        package = choices[0]
        checksum = sha(package)
        sums = (package.parent / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        require(f"{checksum}  {package.name}" in sums, "Wrong CPU package checksum")
        event = self.data["event"]
        with ZipFile(package) as src:
            meta = json.loads(src.read("RELEASE.json"))
            require(meta["schema"] == "rinkspace.programme-release.v1" and meta["event_id"] == event
                    and meta["programme_id"] == key and re.fullmatch(r"[a-f0-9]{40}", meta["commit"]),
                    "Wrong CPU package identity")
            folder = f"events/{event}/"
            index = json.loads(src.read(folder + "public_results.json"))["programmes"][key]
            for label, path in (("current", Path(index["current"]).name), ("parameter", "motion.npz"),
                                ("camera_parameter", "camera.npz"), ("camera_registration", "camera.json"),
                                ("events", "events.json")):
                name = folder + index[label]
                expected = self.items["research/" + path]
                require(src.getinfo(name).file_size == expected["size"] and
                        hashlib.sha256(src.read(name)).hexdigest() == meta["files_sha256"][name] == expected["sha256"],
                        f"Different CPU input: {label}")
            require(meta["motion_sha256"] == self.data["identity"]["parameter_sha256"]
                    and meta["camera_sha256"] == self.data["identity"]["camera_sha256"]
                    and meta["events_sha256"] == self.items["research/events.json"]["sha256"],
                    "CPU release metadata mismatch")
        self.add("cpu/" + package.name, package, checksum)
        self.data["cpu"] = dict(commit=meta["commit"], name=package.name, sha256=checksum, scope=meta["scope"])


def observation(read=fetch):
    """Hash actual public bytes. No requests depend on private registrations or paths."""
    catalog = read(CATALOGUE)
    rows = json.loads(catalog)
    require(isinstance(rows, list) and rows, "Empty public catalogue")
    files = {}

    def check(row):
        folder = identity(row)
        raw = read(DATA + folder + "manifest.json")
        manifest = json.loads(raw)
        require(manifest["version"] == row["version"] == manifest["parameter_sha256"][:12]
                and manifest["programme"] == row["id"], "Public identity mismatch")
        assets, mismatches = {}, []
        for name, expected in asset_names(manifest).items():
            blob = raw if name == "manifest.json" else read(DATA + folder + name)
            key = hashlib.sha256(blob).hexdigest()
            if expected and key != expected:
                mismatches.append(name)
            assets["web/dist/" + folder + name] = dict(size=len(blob), sha256=key)
        return row["id"], dict(version=row["version"], asset_id=digest(assets), assets=assets,
                               mismatches=mismatches, entry=row)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for slug, result in pool.map(check, rows):
            require(slug not in files, "Duplicate public entry")
            files[slug] = result
    return dict(observed=stamp(), catalogue=CATALOGUE, catalog_sha256=hashlib.sha256(catalog).hexdigest(),
                data_origin=DATA, items=files)


class Library:
    def __init__(self, database):
        self.db = database
        self.arc = Archive(database.data)
        self.home = safe_path(database.data, "workbench/releases")

    def save(self, release):
        key = digest(release.data)
        target = self.home / "records" / (key + ".json")
        if not target.exists():
            publish(target, release.data, immutable=True)
        return key

    def read(self, prefix):
        require(re.fullmatch("[0-9a-f]{12,64}", prefix), "Use at least 12 hex characters of release ID")
        names = list((self.home / "records").glob(prefix + "*.json"))
        require(len(names) == 1, "Missing or ambiguous release ID")
        doc = load(names[0])
        require(digest(doc) == names[0].stem, "Damaged release record")
        return names[0].stem, doc

    def receipts(self, group, key):
        for path in sorted((self.home / group / key).glob("*.json")):
            data = load(path)
            require(path.stem == digest(data), "Damaged " + group + " evidence")
            yield data

    def summaries(self, slug=None):
        result = []
        for path in sorted((self.home / "records").glob("*.json")):
            key, doc = self.read(path.stem)
            if slug and doc["slug"] != slug:
                continue
            verified = self.receipts("observations", key)
            runs = self.receipts("recomputed", key)
            result.append(dict(id=key, slug=doc["slug"], version=doc["version"],
                               kind=doc["kind"], asset_id=doc["asset_id"],
                               online_at=max((p["observed"] for p in verified), default=None),
                               matching_refs=sorted({p["commit"] for p in runs if p["equal"]}),
                               missing=doc.get("missing", []), report=doc["has_report"]))
        return sorted(result, key=lambda r: (r["slug"], r["version"], r["id"]))

    def link_motion(self, path):
        """Backfill old exports only by the complete registered motion hash."""
        self.db.writable()
        path = Path(path).resolve()
        roots = (self.db.project / "events", self.db.data / "events")
        require(path.suffix.lower() == ".npz" and any(path.is_relative_to(r) for r in roots),
                "Expected an event motion packet")
        key = sha(path)
        matches = []
        for row in self.summaries():
            _, doc = self.read(row["id"])
            if (doc["kind"] == "historical" and "research/motion.npz" not in doc["files"]
                    and doc["identity"]["parameter_sha256"] == key):
                matches.append(row["id"])
        require(matches, "No historical manifest matches this motion packet")
        packet = self.arc.freeze(path, release_asset=True)
        require(packet["sha256"] == key, "Motion changed while archiving")
        data = dict(packet=packet, source=str(path))
        publish(self.home / "motions" / key / (digest(data) + ".json"), data, immutable=True)
        return dict(motion=key, matched=matches)

    def extras(self, key, doc):
        # Some old builds have a cover / share image outside the manifest.
        prefix = f"web/dist/programs/{doc['slug']}/{doc['version']}/"
        files = {}
        for extra in self.receipts("supplemental", key):
            for name, obj in extra.items():
                require(name in {"cover.webp", "poster.webp", "share.png"} and prefix + name not in doc["files"],
                        "Invalid supplemental asset")
                path = prefix + name
                if path in files and files[path] != obj:
                    path = "alternates/" + obj["sha256"] + "/" + name
                files[path] = obj
        if doc["kind"] == "historical" and "research/motion.npz" not in doc["files"]:
            motion = doc["identity"]["parameter_sha256"]
            for evidence in self.receipts("motions", motion):
                require(evidence["packet"]["sha256"] == motion, "Historical motion mismatch")
                files["research/motion.npz"] = evidence["packet"]
        return files

    def verify(self, key, *, current=False):
        key, doc = self.read(key)
        if current:
            require(self.db.website, "Configure website in workbench/trello.json")
        prefix = f"web/dist/programs/{doc['slug']}/{doc['version']}/"
        assets = {}
        for name, obj in doc["files"].items():
            safe_path(self.home, name)
            self.arc.unpack(obj)
            if name.startswith(prefix):
                assets[name] = obj
                if current:
                    path = safe_path(Path(self.db.website).resolve(), name[4:])
                    require(path.is_file() and sha(path) == obj["sha256"], f"Web asset changed: {name}")
        require(digest(assets) == doc["asset_id"], "Release file list mismatch")
        if current:
            require(doc.get("catalogue"), "No catalogue for a historical folder")
            doc_web = Path(self.db.website)
            rows = json.loads((doc_web / "dist/data/catalog.json").read_bytes())
            require([r for r in rows if r["id"] == doc["slug"]] == [doc["catalogue"]],
                    "Programme catalogue entry changed")
            for name, obj in assets.items():
                if name.endswith(".json") and not name.split("/")[-1].startswith("clock."):
                    path = doc_web / "programs-meta" / doc["slug"] / Path(name).name
                    require(path.is_file() and sha(path) == obj["sha256"], f"Metadata changed: {path.name}")
        for source in doc.get("snapshots", {}).values():
            self.arc.source(source["id"])
        for proof in self.receipts("recomputed", key):
            self.arc.unpack(proof["code"])
            self.arc.unpack(proof["result"])
        for proof in self.receipts("observations", key):
            require(proof["assets"] == assets, "Public verification no longer matches")
        extras = self.extras(key, doc)
        for extra in extras.values():
            self.arc.unpack(extra)
        return dict(id=key, files=len(doc["files"]) + len(extras), asset_id=doc["asset_id"],
                    valid=True, missing=doc.get("missing", []),
                    motion="research/motion.npz" in doc["files"] or "research/motion.npz" in extras)

    def restore(self, prefix, sources=False):
        key, doc = self.read(prefix)
        self.verify(key)
        base = safe_path(self.home, "restored/" + uuid.uuid4().hex[:12])
        base.mkdir(parents=True)
        files = dict(doc["files"])
        files.update(self.extras(key, doc))
        if sources:
            for proof in self.receipts("recomputed", key):
                if proof["equal"]:
                    files["verified/" + proof["commit"] + ".zip"] = proof["code"]
            for repo, snapshot in doc.get("snapshots", {}).items():
                for name, item in self.arc.source(snapshot["id"])["files"].items():
                    if "reference" not in item:
                        files["capture/" + repo + "/" + name] = item
        for name, obj in files.items():
            target = safe_path(base, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(self.arc.unpack(obj))
            require(sha(target) == obj["sha256"], f"Restore failed: {name}")
        publish(base / "receipt.json", doc)
        if extra := self.extras(key, doc):
            publish(base / "supplemental.json", extra)
        if origins := self.origins(doc):
            publish(base / "website_history.json", origins)
        if doc.get("catalogue"):
            publish(base / "web/dist/data/catalog.json", [doc["catalogue"]])
        return dict(id=key, directory=str(base), files=len(files))

    def snapshot(self, repo, source=None):
        key = source or self.arc.snapshot(repo)
        info = self.arc.source(key)
        return dict(id=key, head=info["head"], dirty=bool(info["changes"]))

    def generator(self, release, experiment):
        """An unambiguous successful analytics run can supply the actual generator snapshot."""
        candidates = ([self.arc.read(experiment)] if experiment else
                      self.arc.records(workflow="programme-analytics", programme=release.data["programme"]))
        matches = [r for r in candidates
                   if r["state"] == "succeeded" and r.get("programme") == release.data["programme"]
                   and not any(r.get(f) for f in ("changed_inputs", "source_after", "record_error", "missing"))
                   and any(o["sha256"] == release.data["report"]["raw"] for o in r["outputs"].values())]
        if experiment:
            require(matches, "Experiment does not prove this report")
        if len(matches) == 1:
            run = matches[0]
            release.data.update(generator_experiment=run["id"], generator_environment=run.get("environment", {}))
            release.data["snapshots"] = dict(release.data["snapshots"], generator=self.snapshot(None, run["source"]))

    def capture(self, slug=None, *, bundle=None, experiment=None, cpu_dir=None):
        self.db.writable()
        require(self.db.website, "Configure website in workbench/trello.json")
        require(slug or not (bundle or experiment), "Select --slug when attaching inputs")
        web = Path(self.db.website).resolve()
        status = self.db.scan()
        require(not status["conflicts"], "; ".join(status["conflicts"]))
        rows = {r["website"]["local"]["id"]: r for r in status["programmes"] if "local" in r["website"]}
        catalog = json.loads((web / "dist/data/catalog.json").read_bytes())
        chosen = [x for x in catalog if not slug or x["id"] == slug]
        require(chosen, "Programme not in the website build")
        require(len({x["id"] for x in chosen}) == len(chosen), "Duplicate programme in website build")
        snapshots = dict(research=self.snapshot(self.db.project), website=self.snapshot(web))
        pending = []
        for item in chosen:
            row = rows[item["id"]]
            require(not row["conflicts"], "; ".join(row["conflicts"]))
            release = Release(self.arc, item["id"], item["version"])
            manifest = release.assets(web / "dist" / identity(item))
            release.evidence(self.db, row, manifest, web / "scripts/public_report_rules.json", bundle=bundle)
            release.data.update(kind="linked", catalogue=item, snapshots=snapshots,
                                generator_experiment=None)
            if cpu_dir and "research/public_results.json" in release.items:
                release.cpu_package(cpu_dir)
            self.generator(release, experiment)
            pending.append(release)
        if cpu_dir:
            require(any("cpu" in r.data for r in pending), "No public CPU package for selected programme")
        require(self.arc.snapshot(self.db.project) == snapshots["research"]["id"]
                and self.arc.snapshot(web) == snapshots["website"]["id"], "Checkout changed during capture")
        return [dict(slug=r.data["slug"], id=self.save(r), asset_id=r.data["asset_id"]) for r in pending]

    def history(self):
        """Keep non-current folders as historical evidence. Never infer deployment from local files."""
        self.db.writable()
        require(self.db.website, "Configure website in workbench/trello.json")
        web = Path(self.db.website).resolve()
        dist = web / "dist"
        rows = json.loads((dist / "data/catalog.json").read_bytes())
        active = {r["id"]: r["version"] for r in rows}
        programmes = self.db.scan()["programmes"]
        results = []
        for path in sorted((dist / "programs").glob("*/*/manifest.json")):
            slug, version = path.parents[1].name, path.parent.name
            if active.get(slug) == version:
                continue
            release = Release(self.arc, slug, version)
            manifest = release.assets(path.parent, historical=True)
            release.data.update(kind="historical", catalogue=None)
            for row in programmes:
                prior = next((v for v in row["history"] if v["sha256"] == manifest["parameter_sha256"]), None)
                if not prior:
                    continue
                root, rel = prior["packet"].split("/", 1)
                packet = (self.db.data if root == "data" else self.db.project) / rel
                if packet.is_file():
                    release.add("research/motion.npz", packet, prior["sha256"])
                    release.add("research/registration.json", self.db.project / prior["origin"].removeprefix("repo/"))
                    release.data.update(event=row["event"], programme=row["programme"])
                break
            key = self.save(release)
            extra = {name: self.arc.freeze(safe_path(path.parent, name))
                     for name in ("cover.webp", "poster.webp", "share.png")
                     if release.folder + name not in release.items and (path.parent / name).is_file()}
            if extra:
                publish(self.home / "supplemental" / key / (digest(extra) + ".json"), extra, immutable=True)
            results.append(dict(slug=slug, version=version, id=key,
                                report=release.data["has_report"], motion="programme" in release.data))
        return results

    def git_history(self):
        """Recover superseded manifests, including reports replaced at the same motion URL."""
        self.db.writable()
        web = Path(self.db.website)
        paths = ("dist/programs", "programs-meta")
        known, objects, manifests, motions, commits = {}, {}, {}, {}, {}
        for row in self.summaries():
            key, doc = self.read(row["id"])
            for path, obj in doc["files"].items():
                if path.startswith("web/dist/"):
                    objects[obj["sha256"]] = obj
                if path.endswith("/manifest.json"):
                    known[obj["sha256"]] = key
                if path == "research/motion.npz":
                    motions[obj["sha256"]] = obj

        blobs = {}

        def blob(oid):
            if oid not in blobs:
                item = self.arc.store_bytes(git(web, "cat-file", "blob", oid, binary=True))
                objects[item["sha256"]] = blobs[oid] = item
            return blobs[oid]

        for ref in git(web, "log", "--format=%H", "--", *paths).splitlines():
            tree = {}
            for line in git(web, "ls-tree", "-r", ref, *paths).splitlines():
                info, name = line.split("\t", 1)
                mode, kind, oid = info.split()
                if kind == "blob" and mode == "100644":
                    tree[name] = oid
            for name, oid in tree.items():
                if name.endswith("/manifest.json"):
                    manifests.setdefault(oid, (name, tree))
                    commits.setdefault(oid, []).append(ref)
                elif name.endswith(("/cover.webp", "/share.png")):
                    # Older Git trees contain checksummed art no longer in the current build.
                    blob(oid)

        results = []
        for oid, (path, tree) in manifests.items():
            item = blob(oid)
            fingerprint = item["sha256"]
            origin = dict(manifest=fingerprint, commits=commits[oid], path=path)
            publish(self.home / "website" / fingerprint / (digest(origin) + ".json"), origin, immutable=True)
            if fingerprint in known:
                continue
            data = json.loads(self.arc.unpack(item))
            release = Release(self.arc, data["programme"], data["version"])
            require(data["parameter_sha256"][:12] == data["version"], "Invalid historical motion identity")
            missing = []
            for name, expected in asset_names(data).items():
                sibling = path.rsplit("/", 1)[0] + "/" + name
                obj = blob(tree[sibling]) if sibling in tree else objects.get(expected)
                if not obj or (expected and obj["sha256"] != expected):
                    missing.append(name)
                    continue
                release.items[release.folder + name] = obj
            identity_fields = {k: data[k] for k in (
                "parameter_sha256", "camera_sha256", "source_result_sha256", "scene_sha256")}
            report = data.get("report")
            release.data.update(kind="historical", catalogue=None, identity=identity_fields,
                                asset_id=digest(release.items), missing=missing,
                                has_report=bool(report and report["path"] not in missing))
            motion = motions.get(data["parameter_sha256"])
            if motion:
                release.items["research/motion.npz"] = motion
            results.append(dict(slug=data["programme"], version=data["version"],
                                id=self.save(release), missing=missing))
        return results

    def origins(self, doc):
        manifest = next(v for n, v in doc["files"].items() if n.endswith("/manifest.json"))
        return list(self.receipts("website", manifest["sha256"]))

    def confirm(self, observed):
        """Keep the observed files separate from the linked local version, including stale images."""
        require(observed["catalogue"] == CATALOGUE and observed["data_origin"] == DATA, "Wrong origin")
        publish(self.home / "checks" / (digest(observed) + ".json"), observed, immutable=True)
        versions = self.summaries()
        result = []
        for slug, item in observed["items"].items():
            require(digest(item["assets"]) == item["asset_id"], "Observation digest mismatch")
            prefix = "web/dist/" + identity(item["entry"])
            require(item["entry"]["id"] == slug and item["entry"]["version"] == item["version"],
                    "Observation identity mismatch")
            matches, candidates = [], []
            for row in versions:
                if row["slug"] != slug or row["version"] != item["version"]:
                    continue
                key, doc = self.read(row["id"])
                assets = {n: obj for n, obj in doc["files"].items() if n.startswith(prefix)}
                delta = [n.removeprefix(prefix) for n in sorted(set(assets) | set(item["assets"]))
                         if assets.get(n) != item["assets"].get(n)]
                if doc.get("catalogue") != item["entry"]:
                    delta.append("catalogue")
                if delta or item["mismatches"]:
                    candidates.append(dict(id=key, different=delta))
                    continue
                self.verify(key)
                matches.append(key)
                receipt = dict(slug=slug, observed=observed["observed"], catalogue=observed["catalogue"],
                               catalog_sha256=observed["catalog_sha256"], data_origin=observed["data_origin"], **item)
                publish(self.home / "observations" / key / (digest(receipt) + ".json"), receipt, immutable=True)
            result.append(dict(slug=slug, matches=matches, mismatches=item["mismatches"], candidates=candidates))
        return result

    def recompute(self, prefix, ref):
        """Run a user-selected local commit on restored observation-based inputs."""
        from .experiment_runner import environment
        self.db.writable()
        require(re.fullmatch("[0-9a-f]{40}", ref) and
                git(self.db.project, "rev-parse", "--verify", ref + "^{commit}") == ref,
                "Supply the full SHA of a trusted local source commit")
        key, doc = self.read(prefix)
        inputs = ("motion.npz", "observations.npz", "camera.json", "events.json", "analysis_report.json")
        require(doc["kind"] == "linked" and all("research/" + n in doc["files"] for n in inputs),
                "No standard observation-based recipe. Restore this version for separate review.")
        base = Path(self.restore(key)["directory"])
        code, packet, output = base / "code", base / "research", base / "rerun"
        source = base / (ref + ".zip")
        # Per-shot cameras also read the sibling exposure list from the selected revision.
        scope = f"events/{doc['event']}/programmes/{doc['programme']}/rebuild_scope.json"
        safe_path(code, scope)
        extra = [scope] if git(self.db.project, "ls-tree", "--name-only", ref, "--", scope) == scope else []
        git(self.db.project, "archive", "--format=zip", "--output=" + str(source), ref,
            "src/rinkspace", "calibration", "configs/storage.defaults.json", "configs/path_aliases.json", *extra)
        with ZipFile(source) as z:
            for name in z.namelist():
                if name.endswith("/") or (name.startswith("calibration/") and not name.endswith(".py")):
                    continue
                target = packet / "rebuild_scope.json" if name == scope else safe_path(code, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(z.read(name))
        config = "environments/cudss-local.json"
        if (self.db.project / config).is_file():
            runtime = self.db.assets.resolve(self.db.project / load(self.db.project / config)["root"])
            publish(code / config, {"root": str(runtime)})
        env = dict(os.environ, RINKSPACE_DATA_ROOT=str(self.db.data), RINKSPACE_EXPERIMENTS="off",
                   PYTHONPATH=os.pathsep.join([str(code / "src"), str(code)]),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [sys.executable, "-B", "-m", "rinkspace", "programme-analytics",
                   "--motion", str(packet / "motion.npz"), "--events", str(packet / "events.json"),
                   "--camera-registration", str(packet / "camera.json"), "--bundle", str(packet / "observations.npz"),
                   "--programme-id", doc["programme"], "--output-dir", str(output)]
        run = subprocess.run(command, cwd=code, env=env, stdout=sys.stderr)
        require(run.returncode == 0, f"Recomputation failed. Retained inputs: {base}")
        result = output / "analysis_report.json"
        report = load(result)
        transformed = public_bytes(report, load(base / "web/scripts/public_report_rules.json"))
        folder = base / "web/dist" / identity(doc["catalogue"])
        expected = load(folder / load(folder / "manifest.json")["report"]["path"])
        raw_ok = digest(report) == digest(load(packet / "analysis_report.json"))
        web_ok = digest(json.loads(transformed)) == digest(expected)
        proof = dict(id=key, checked=stamp(), commit=ref, directory=str(base),
                     command=command, environment=environment(env, command),
                     code=self.arc.freeze(source), result=self.arc.freeze(result),
                     raw_json=raw_ok, public_json=web_ok, equal=raw_ok and web_ok,
                     raw_bytes=sha(result) == doc["report"]["raw"],
                     public_bytes=hashlib.sha256(transformed).hexdigest() == doc["report"]["public"])
        publish(self.home / "recomputed" / key / (digest(proof) + ".json"), proof, immutable=True)
        return proof


def add_parser(sub):
    parser = sub.add_parser("web-release", help="本机归档、核对和恢复节目发布版本")
    parser.add_argument("--web", type=Path, help="网站仓，默认使用本机绑定")
    actions = parser.add_subparsers(dest="release_action", required=True)
    capture = actions.add_parser("capture", help="保留当前构建和对应科研输入")
    capture.add_argument("--slug")
    capture.add_argument("--bundle", type=Path)
    capture.add_argument("--experiment")
    capture.add_argument("--cpu-dir", type=Path, help="已核验的 CPU 复算包和 SHA256SUMS 目录")
    history = actions.add_parser("history", help="归档本地目录里的非当前版本")
    history.add_argument("--git", action="store_true", help="同时检查网站本地 Git 历史中的清单与报告")
    motion = actions.add_parser("link-motion", help="按完整 SHA-256 为旧清单找回运动参数")
    motion.add_argument("files", nargs="+", type=Path)
    actions.add_parser("observe", help="只读核对官网目录及其全部资源")
    listing = actions.add_parser("list")
    listing.add_argument("--slug")
    listing.add_argument("--json", action="store_true")
    for action in ("show", "verify", "restore", "recompute"):
        command = actions.add_parser(action)
        command.add_argument("id", help="至少 12 位归档 ID")
        if action == "verify":
            command.add_argument("--current", action="store_true")
        if action == "restore":
            command.add_argument("--sources", action="store_true")
        if action == "recompute":
            command.add_argument("--ref", required=True, help="将运行此受信任本机提交中的代码，须填完整 SHA")


def run(args):
    lib = Library(Database(Path(__file__).resolve().parents[2], website=args.web))
    action = args.release_action
    ok = True
    if action in {"history", "observe", "restore", "capture", "recompute"}:
        lib.db.writable()
    if action == "list":
        result = lib.summaries(args.slug)
        if not args.json:
            for row in result:
                kind = "历史" if row["kind"] == "historical" else "已关联"
                report = "有报告" if row["report"] else "无报告"
                date = row["online_at"] or "无整套线上匹配"
                refs = ",".join(r[:10] for r in row["matching_refs"]) or "未验证复算"
                missing = "缺 " + ", ".join(row["missing"]) if row["missing"] else ""
                print(row["id"][:12], row["slug"], row["version"], kind, report, date, refs, missing)
            return 0
    elif action == "capture":
        result = lib.capture(args.slug, bundle=args.bundle, experiment=args.experiment, cpu_dir=args.cpu_dir)
    elif action == "history":
        result = lib.history()
        if args.git:
            result.extend(lib.git_history())
    elif action == "link-motion":
        result = [lib.link_motion(file) for file in args.files]
    elif action == "show":
        key, record = lib.read(args.id)
        result = dict(record, website_history=lib.origins(record), supplemental=lib.extras(key, record))
    elif action == "verify":
        result = lib.verify(args.id, current=args.current)
    elif action == "restore":
        result = lib.restore(args.id, sources=args.sources)
    elif action == "recompute":
        result = lib.recompute(args.id, args.ref)
        ok = result["equal"]
    elif action == "observe":
        result = lib.confirm(observation())
        ok = all(r["matches"] for r in result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 1
