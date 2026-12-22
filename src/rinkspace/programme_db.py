"""Programme database built from registrations, never from experiment success or file age."""
from __future__ import annotations

import json
from pathlib import Path
import re

from .experiments import publish, sha, stamp, uid
from .programme_publication import offline, online
from .storage import AssetStore

ROLES = ("working", "comparison", "frozen")
STAGES = ("shots", "camera", "body", "actions", "quality", "report", "website")
LABELS = ("分镜", "相机", "人体", "动作", "复核", "报告", "官网")


def load(path):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError(f"登记不是对象 · {path.name}")
    return doc


def version(name, checksum, origin):
    return dict(name=name, sha256=checksum, origin=origin)


def short(item):
    return item["name"] if item else "—"


def packet_name(path):
    return path.parent.name if path.name in ("coupled_motion.npz", "solver_motion.npz") else path.stem


def match_name(name, expected):
    return name == expected or (re.fullmatch(r"v\d+", name) and expected.startswith(name + "_"))


class Programme:
    def __init__(self, db, event, name):
        self.db = db
        self.directory = event / "programmes" / name
        self.runtime = db.data / self.directory.relative_to(db.project)
        self.event = event
        self.name = name
        self.issues, self.candidates, self.versions = [], [], {}
        self.evidence = {}
        self.history = []
        self.stages = dict.fromkeys(STAGES, "未登记")
        self.sources = set()
        self.camera = None
        self.parameter = None
        self.motion = None
        self.events = None
        self.designated_on = None

    def issue(self, message):
        if message not in self.issues:
            self.issues.append(message)

    def relative(self, path):
        for label, base in (("repo", self.db.project), ("data", self.db.data)):
            if path.is_relative_to(base):
                return label + "/" + path.relative_to(base).as_posix()
        raise ValueError(f"未登记的文件位置 · {path.name}")

    def resolve(self, text, base=None):
        """Absolute legacy registrations can point at the primary checkout from a task tree."""
        path = Path(text)
        if path.is_absolute():
            path = self.db.assets.resolve(path)
        else:
            path = (base or self.directory) / path
        path = path.resolve()
        if not (path.is_relative_to(self.directory) or path.is_relative_to(self.runtime)):
            raise ValueError(f"跨节目引用 · {text}")
        return path

    def check(self, label, path, expected=None):
        loc = self.relative(path)
        if not path.is_file():
            self.issue(f"{label}缺失 · {loc}")
            return None
        actual = self.db.hash(path)
        self.evidence[label] = dict(path=loc, sha256=actual)
        if expected and expected != actual:
            self.issue(f"{label}摘要不符 · {expected[:12]} → {actual[:12]} · {path.name}")
        return actual

    def document(self, label, path, expected=None):
        if not self.check(label, path, expected):
            return {}
        doc = load(path)
        if (doc.get("programme_id", self.name) != self.name
                or doc.get("event_id", self.event.name) != self.event.name):
            self.issue(f"{label}的赛事或节目 ID 不符 · {path.name}")
        src = doc.get("source")
        source = doc.get("source_sha256") or (src.get("sha256") if isinstance(src, dict) else None)
        if source:
            self.sources.add(source)
        return doc

    def candidate(self, name, path, label, expected=None):
        checksum = self.check(label + " " + name, path, expected)
        if checksum and checksum != self.motion and not any(c["sha256"] == checksum for c in self.candidates):
            self.candidates.append(version(name, checksum, self.relative(path)))

    def continuation(self, entry, active):
        if not entry:
            if active.get("body"):
                self.issue("节目已绑定人体，赛事续算索引缺项")
            return {}
        if entry.get("source_sha256"):
            self.sources.add(entry["source_sha256"])
        self.parameter = self.resolve(entry["parameter"], self.db.data / "events" / self.event.name)
        self.motion = entry.get("sha256")
        if not self.motion:
            self.issue("续算缺少参数摘要")
        checked = self.check("续算参数", self.parameter, self.motion)
        self.motion = self.motion or checked
        doc = {}
        name = packet_name(self.parameter)
        if entry.get("current"):
            record = self.resolve(entry["current"], self.event)
            doc = self.document("人体登记", record)
            des = doc.get("designation", {})
            self.designated_on = des.get("designated_on")
            name = des.get("run_version") or name
            self.versions["designation"] = version(name, doc.get("sha256"), self.relative(record))
            if doc.get("withdrawn"):
                self.issue("续算仍引用已撤回登记")
            if doc.get("status") == "frozen":
                self.versions["frozen"] = self.versions["designation"]
            for key, value in (("人体登记", doc.get("sha256")), ("指定记录", des.get("parameter_sha256")),
                               ("登记摘要", entry.get("registered_sha256"))):
                if value and value != self.motion:
                    self.issue(f"{key}与续算参数不一致 · {value[:12]}")
            if doc.get("parameter"):
                self.check("登记参数", self.resolve(doc["parameter"]), doc.get("sha256"))
            for key in ("local_refinement_spec", "fit_registration"):
                if doc.get(key):
                    label = {"local_refinement_spec": "精修配置", "fit_registration": "拟合登记"}[key]
                    self.check(label, self.resolve(doc[key]), doc.get(key + "_sha256"))
            for key, raw in doc.items():
                if key.endswith("_baseline_parameter") and raw:
                    path = self.resolve(raw)
                    digest = self.check("对照参数", path, doc.get(key[:-9] + "sha256"))
                    self.versions["comparison"] = version(packet_name(path) + "/" + path.stem,
                                                          digest, self.relative(path))
        if entry.get("replay_config"):
            self.check("续算回放", self.resolve(entry["replay_config"], self.db.data / "events" / self.event.name))
        self.versions["continuation"] = version(name, self.motion, self.relative(self.parameter))
        self.versions["working"] = self.versions["continuation"]
        self.stages["body"] = "暂定登记" if doc.get("status") == "provisional_final" else "工作中"
        if doc.get("accuracy_accepted") is True:
            self.stages["quality"] = "精度已验收"
        else:
            self.stages["quality"] = "待验收"
        self.evidence["accuracy_accepted"] = doc.get("accuracy_accepted")
        if active.get("body"):
            path = self.resolve(active["body"])
            work = self.document("工作登记", path, active.get("body_registration_sha256"))
            code = "v" + str(active["version"]) if active.get("version") else path.stem
            self.versions["working"] = version(code, active.get("body_sha256"), self.relative(path))
            if active.get("body_sha256") != self.motion:
                self.issue(f"节目入口 {code} 与续算 {name} 的人体摘要不一致")
            if path.stem.startswith("body_v") and path.stem != "body_" + code:
                self.issue("节目版本号与人体登记文件不一致")
            for key in ("events", "actions", "camera"):
                if work.get(key + "_sha256") and work[key + "_sha256"] != active.get(key + "_sha256"):
                    self.issue(f"工作登记与节目入口 {key} 摘要不同")
            for p in sorted(self.directory.glob("body_v[0-9]*.json")):
                v = load(p)
                if v.get("prior_registration") != path.name or p == path:
                    continue
                self.check("候选基线 " + p.stem, path, v.get("prior_registration_sha256"))
                for art in v.get("artifacts", []):
                    if Path(art["path"]).stem == p.stem and art["path"].endswith(".npz"):
                        self.candidate(p.stem, self.resolve(art["path"], self.db.data),
                                       "候选登记", art["sha256"])
        return doc

    def camera_and_shots(self, active, body, public):
        lock = active.get("camera_lock") or body.get("camera_lock")
        reg = body.get("camera_registration")
        if lock:
            frozen = self.document("相机锁", self.resolve(lock),
                                   active.get("camera_lock_sha256") or body.get("camera_lock_sha256"))
            reg = frozen.get("registration")
            if active.get("camera") and reg != active["camera"]:
                self.issue("相机锁与节目入口指向不同登记")
        elif active.get("camera"):
            reg = active["camera"]
        elif public.get("camera_registration"):
            reg = self.resolve(public["camera_registration"], self.event)
        elif not reg:
            paths = list(self.directory.glob("provisional_final_*.json"))
            if len(paths) == 1:
                reg = paths[0]
            elif len(paths) > 1:
                self.issue("多份相机登记，缺少明确入口")
        scope = self.directory / "rebuild_scope.json"
        if scope.exists():
            doc = load(scope)
            if doc.get("shots"):
                self.stages["shots"] = f"{len(doc['shots'])} 镜"
            if doc.get("status") == "camera_assignment_pending_user_review":
                self.stages["shots"] += "·待确认"
        if not reg:
            if self.motion:
                self.issue("人体续算缺少相机登记")
            return
        path = self.resolve(reg)
        if active.get("camera") and not lock and self.resolve(active["camera"]) != path:
            self.issue("节目相机与续算登记不符")
        camera = self.document("相机登记", path, frozen.get("registration_sha256") if lock else None)
        if not camera:
            return
        ref = camera.get("camera") or {}
        self.camera = ref.get("sha256") or camera.get("sha256")
        packet = ref.get("path") or camera.get("file") or camera.get("timeline")
        if packet:
            self.check("相机参数", self.resolve(packet), self.camera)
        shots = camera.get("shots") or camera.get("segments")
        if shots:
            self.stages["shots"] = f"{len(shots)} 镜"
        self.stages["camera"] = camera.get("version_id") or path.stem
        if camera.get("status") == "frozen":
            self.stages["camera"] += "·冻结"
        for checksum in [active.get("camera_sha256"), body.get("camera_sha256"),
                         frozen.get("sha256") if lock else None]:
            if checksum and self.camera != checksum:
                self.issue("人体或相机锁引用了另一版相机")

    def annotations(self, active, body, public):
        refs = {}
        for key in ("events", "actions"):
            name = active.get(key) or body.get(key)
            if name:
                refs[key] = (self.resolve(name), active.get(key + "_sha256") or body.get(key + "_sha256"))
        if public:
            refs["events"] = (self.resolve(public["events"], self.event), public["events_sha256"])
        if not refs:
            paths = [*self.directory.glob("body_events*.json"), *self.directory.glob("body_actions.json")]
            if len(paths) == 1:
                refs["events"] = (paths[0], None)
        for key, (path, checksum) in refs.items():
            doc = self.document(key, path, checksum)
            if doc.get("camera_sha256") and self.camera and self.camera != doc["camera_sha256"]:
                self.issue(f"动作与相机版本不符 · {path.name}")
            if key == "events" and doc:
                self.events = self.evidence[key]["sha256"]
            if doc:
                self.stages["actions"] = "已有标注"

    def readme(self):
        path = self.directory / "README.md"
        if not path.exists() or not self.motion:
            return
        current = short(self.versions["continuation"])
        for num, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            dated = re.match(r"^#+\s+(\d{4}-\d{2}-\d{2})", line)
            if dated and self.designated_on and dated[1] < self.designated_on:
                continue
            if re.search(r"前版|旧版|历史|曾用|上一版|已撤回|已替代|撤销", line):
                continue
            if "逐曝光主干复核" in line:
                claim = re.search(r"\x60([a-f0-9]{12,64})\x60.*?\x60(v[\w.-]+)\x60", line)
                if claim:
                    checksum, run = claim.groups()
                    p = self.runtime / "runs" / run / "coupled_motion.npz"
                    self.candidate(run, p, "复核候选")
                    if p.is_file() and not self.db.hash(p).startswith(checksum):
                        self.issue(f"README:{num} 复核候选摘要不符")
                continue
            if not re.search(r"仓库登记的轨迹|当前(?:人体|轨迹|工作|续算|正式|登记|版本|版)|续算入口|"
                             r"^#+ .*?(?:暂定最终版|原片复查版)|截至.+?登记为人体", line):
                continue
            if re.search("相机|网格|冰场|候选|对照|试算", line):
                continue
            claim = re.search(r"\x60([a-f0-9]{12,64})\x60", line)
            name = re.search(r"(?<![A-Za-z0-9_])(v\d+(?:_[a-zA-Z0-9_]+)?|glide\d+)(?![A-Za-z0-9_])", line)
            if claim and not self.motion.startswith(claim[1]):
                self.issue(f"README:{num} 当前摘要 {claim[1]} 与登记 {self.motion[:12]} 不一致")
            if name and not match_name(name[1], current.removeprefix("body_")):
                self.issue(f"README:{num} 声明 {name[1]}，续算为 {current}")

    def reports(self, active):
        if not self.motion:
            return
        if active.get("report"):
            path = self.resolve(active["report"], self.runtime)
            if self.check("节目报告", path):
                self.stages["report"] = "拟合报告"
        if active.get("qa"):
            path = self.resolve(active["qa"], self.runtime)
            qa = self.document("质量复核", path)
            if qa.get("body_sha256") and qa["body_sha256"] != self.motion:
                self.issue("QA 绑定其他人体版本")
            if qa.get("passed") is False:
                self.stages["quality"] = "QA 未过"
        if active.get("review"):
            self.check("复核说明", self.resolve(active["review"]), active.get("review_sha256"))
        # Bind reports to exact motion identifiers. Do not scan arbitrary analytics experiments.
        locations = []
        for item in [self.versions["continuation"], *self.candidates]:
            where = self.db.data / item["origin"].removeprefix("data/")
            locations.append((where.parent / "analysis_report/analysis_report.json", item))
            if where.stem != "coupled_motion":
                k = item["name"].removeprefix("body_")
                locations.append((self.runtime / "body/review" / k / "kinematics/analysis_report.json", item))
        for path, item in locations:
            if not path.exists():
                continue
            rep = self.document("分析报告 " + item["name"], path).get("provenance", {})
            if rep.get("parameter_sha256") != item["sha256"] or rep.get("programme_id") != self.name:
                self.issue(f"报告与所属节目版本不符 · {item['name']}")
                continue
            if item["sha256"] == self.motion:
                self.stages["report"] = "续算版报告"
                event_hash = rep.get("input_sha256", {}).get("events")
                if self.events and event_hash and self.events != event_hash:
                    self.issue("续算版的分析报告使用了不同动作标注")
            elif self.stages["report"] == "未登记":
                self.stages["report"] = "仅候选报告"

    def scan(self, entry, public, trial, reference):
        spec = self.directory / "programme.json"
        active = self.document("节目入口", spec) if spec.exists() else {}
        body = self.continuation(entry, active)
        shared = public if public.get("sha256") == self.motion else {}
        self.camera_and_shots(active, body, shared)
        self.annotations(active, body, shared)
        if len(self.sources) > 1:
            self.issue("人体、动作或相机引用的原片摘要不一致")
        if public:
            registered = self.resolve(public["current"], self.event)
            pub = self.document("公开登记", registered)
            self.versions["public"] = version(registered.stem, public["sha256"], self.relative(registered))
            self.check("公开参数", self.resolve(public["parameter"], self.event), public["sha256"])
            self.check("公开标注", self.resolve(public["events"], self.event), public["events_sha256"])
            self.check("公开相机参数", self.resolve(public["camera_parameter"], self.event),
                       pub.get("camera_sha256"))
            if pub.get("sha256") != public["sha256"]:
                self.issue("公开索引与公开登记摘要不符")
            for key, value in (("parameter_sha256", public["sha256"]), ("events_sha256", public["events_sha256"]),
                               ("camera_sha256", pub.get("camera_sha256"))):
                if reference.get(key) and value != reference[key]:
                    self.issue(f"公开复算基准 {key} 不一致")
        self.readme()
        for draft in self.directory.glob("refinement_v[0-9]*.json"):
            self.check("精修草稿 " + draft.stem, draft)
        for packet in sorted(self.runtime.glob("runs/*_deliverable/coupled_motion.npz")):
            self.candidate(packet_name(packet), packet, "局部试算")
        if trial:
            self.candidate("trial_b", self.resolve(trial["parameter"], self.db.data / "events" / self.event.name),
                           "另一方案", trial["sha256"])
        self.reports(active)

    def previous_versions(self):
        """Index earlier registrations, checking large historical packets only when selected."""
        seen = {self.motion, *(x["sha256"] for x in self.candidates)}
        for path in sorted(self.directory.glob("body_*.json")):
            if not re.fullmatch(r"body_(provisional_final_[\w.-]+|v\d+)", path.stem):
                continue
            doc = load(path)
            name = doc.get("designation", {}).get("run_version") or path.stem
            packet, checksum = doc.get("parameter"), doc.get("sha256")
            if not packet:
                for art in doc.get("artifacts", []):
                    if Path(art.get("path", "")).name == path.stem + ".npz":
                        packet, checksum = self.db.data / art["path"], art.get("sha256")
                        break
            if not packet or not checksum or checksum in seen:
                continue
            if doc.get("programme_id", doc.get("programme", self.name)) != self.name:
                self.issue(f"历史登记节目 ID 不符 · {path.name}")
                continue
            location = self.resolve(packet)
            self.history.append(dict(version(name, checksum, self.relative(path)),
                                     packet=self.relative(location), available=location.is_file()))
            seen.add(checksum)

    def website(self, site):
        entries = {}
        ids = set()
        known = {v["sha256"] for v in [*self.versions.values(), *self.candidates, *self.history]
                 if v.get("sha256")}
        for tag in ("local", "live", "head"):
            for slug, item in site.get(tag, {}).get("items", {}).items():
                if item["sha256"] in known or slug in ids or (
                        item.get("programme") == self.name and item.get("source") in self.sources):
                    if item.get("programme", self.name) != self.name:
                        self.issue(f"网站节目 ID 不一致 · {slug}")
                        continue
                    if tag in entries:
                        self.issue(f"同一节目在 {tag} 重复登记")
                    entries[tag] = item
                    ids.add(slug)
        if len(ids) > 1:
            self.issue("本地与官网节目名不同")
        for tag, item in entries.items():
            if item["sha256"] == self.motion:
                if item.get("camera") and self.camera and self.camera != item["camera"]:
                    self.issue(f"{tag} 的相机与同版人体不一致")
                if item.get("events") and self.events and self.events != item["events"]:
                    self.issue(f"{tag} 报告使用不同的动作标注")
                if self.stages["report"] == "未登记":
                    self.stages["report"] = "网站报告"
        if "live" in entries:
            item = entries["live"]
            self.versions["published"] = version(item["version"], item["sha256"], item["manifest"])
            self.stages["website"] = "已核对" if self.motion == item["sha256"] else "发布另版"
        elif "live" not in site:
            self.stages["website"] = "未核实"
        elif "local" in entries:
            self.stages["website"] = "仅本地"
        else:
            self.stages["website"] = "目录无"
        return entries

    def apply_roles(self):
        decisions = {}
        for file in sorted(self.db.role_dir(self.event.name, self.name).glob("*.json")):
            decision = load(file)
            role = decision["role"]
            if (role not in ROLES or decision["event"] != self.event.name or decision["programme"] != self.name):
                raise ValueError(f"角色记录身份不符 · {file.name}")
            decisions[role] = decision
        for role, decision in decisions.items():
            item = decision["version"]
            if not item:
                continue
            self.versions[role] = item
            root, path = decision["packet"].split("/", 1)
            self.check(f"{role} 指定参数", self.resolve(path, self.db.data if root == "data"
                                                    else self.db.project), item["sha256"])
        return decisions

    def row(self, site):
        web = self.website(site)
        decisions = self.apply_roles()
        return dict(event=self.event.name, programme=self.name, stages=self.stages, versions=self.versions,
                    candidates=self.candidates, history=self.history, conflicts=self.issues, website=web,
                    evidence=self.evidence, decisions=decisions)


class Database:
    def __init__(self, project, data=None, website=None):
        self.project = Path(project).resolve()
        self.assets = AssetStore(self.project, data_root=data)
        self.data = self.assets.data
        self.home = self.data / "workbench/programmes"
        self.cache = {}
        binding = self.data / "workbench/trello.json"
        config = load(binding) if binding.is_file() else {}
        self.primary = Path(config["primary"]).resolve() if config.get("primary") else self.project
        self.website = website or config.get("website")

    def hash(self, path):
        if path not in self.cache:
            before = path.stat()
            checksum = sha(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                raise ValueError(f"核对期间文件发生变化 · {path.name}")
            self.cache[path] = checksum
        return self.cache[path]

    def writable(self):
        if not self.assets.configured or self.data.is_relative_to(self.project) or self.project != self.primary:
            raise ValueError("请从正式主仓使用外部数据根写入节目库，任务树仅供独立核对")

    def role_dir(self, event, programme):
        if not all(re.fullmatch(r"[a-z0-9_-]+", k) for k in (event, programme)):
            raise ValueError("Invalid programme identity")
        return self.home / "roles" / event / programme

    def designate(self, row, role, query, reason):
        """An explicit, append-only management decision. Never edits continuation or publication."""
        self.writable()
        if role not in ROLES or not reason.strip():
            raise ValueError("指定角色必须给出依据")
        target = packet = None
        if query is not None:
            if not re.fullmatch("[0-9a-f]{12,64}", query):
                raise ValueError("请使用至少 12 位的运动参数 SHA-256")
            options = [*row["versions"].values(), *row["candidates"], *row["history"]]
            matches = {v["sha256"]: v for v in options if (v.get("sha256") or "").startswith(query)
                       and v["origin"].startswith(("repo/", "data/"))}
            if len(matches) != 1:
                raise ValueError("未找到唯一的本地节目版本")
            target = next(iter(matches.values()))
            packet = next((v["path"] for v in row["evidence"].values() if isinstance(v, dict)
                           and v.get("sha256") == target["sha256"] and v["path"].endswith(".npz")), None)
            packet = packet or target.get("packet")
            if not packet:
                raise ValueError("未核实参数文件，不能指定版本")
            owner = Programme(self, self.project / "events" / row["event"], row["programme"])
            base, relative = packet.split("/", 1)
            path = owner.resolve(relative, self.data if base == "data" else self.project)
            if not path.is_file() or sha(path) != target["sha256"]:
                raise ValueError("指定版本的参数文件缺失或发生变化")
        dest = self.role_dir(row["event"], row["programme"]) / (uid() + ".json")
        publish(dest, dict(event=row["event"], programme=row["programme"], role=role, version=target,
                           reason=reason, packet=packet, at=stamp()), immutable=True)

    def scan(self, live=None):
        self.cache.clear()
        issues, rows = [], []
        site = offline(self.website, issues)
        previous = self.home / "online.json"
        if live is None and previous.is_file():
            live = load(previous)
        if live:
            site["live"] = live
        events = self.project / "events"
        for event in sorted(p for p in events.iterdir() if p.is_dir()):
            def index(filename):
                path = event / filename
                if not path.exists():
                    return {}
                try:
                    values = load(path)["programmes"]
                    if not isinstance(values, dict):
                        raise ValueError("programmes 字段无效")
                    return values
                except (ValueError, KeyError, OSError) as err:
                    issues.append(f"{event.name}/{filename} · {err}")
                    return {}

            continuation = index("body_fit_continuation.json")
            public = index("public_results.json")
            trials = index("body_trial_b_index.json")
            reference = index("report_reference.json")
            folder = event / "programmes"
            names = {d.name for d in folder.glob("*") if d.is_dir() and not d.name.startswith(".")}
            for name in sorted(names | continuation.keys() | public.keys() | trials.keys() | reference.keys()):
                if not re.fullmatch(r"[a-z0-9_-]+", name):
                    issues.append(f"{event.name} · 异常节目 ID {name}")
                    continue
                item = Programme(self, event, name)
                try:
                    if name not in names:
                        item.issue("索引指向不存在的节目目录")
                    item.scan(continuation.get(name, {}), public.get(name, {}), trials.get(name, {}),
                              reference.get(name, {}))
                    item.previous_versions()
                except (ValueError, OSError, TypeError, KeyError, AttributeError) as err:
                    item.issue(f"登记无法核对 · {err}")
                rows.append(item.row(site))
        for tag, table in site.items():
            for slug in table["items"]:
                count = sum(r["website"].get(tag, {}).get("id") == slug for r in rows)
                if count != 1:
                    issues.append(f"{tag} · {slug} 匹配到 {count} 套节目")
        return dict(schema="rinkspace.programme-db.v1", generated=stamp(),
                    online_checked_at=(live or {}).get("checked_at"),
                    website_head=site.get("head", {}).get("commit"), programmes=rows, conflicts=issues)

    def refresh(self, probe=False):
        self.writable()
        live = online() if probe else None
        db = self.scan(live)
        if live:
            publish(self.home / "online.json", live)
        publish(self.home / "status.json", db)
        return db


def overview(doc, rows):
    """Short, evidence-only handover for the library card. No Trello writes."""
    def describe(items):
        count = lambda key: sum(key in r["versions"] for r in items)
        cameras = sum(r["stages"]["camera"] != "未登记" for r in items)
        publication = f"官网 {count('published')}" if doc["online_checked_at"] else "官网未核实"
        return (f"{len(items)} 套 · 相机 {cameras} · 人体续算 {count('continuation')} · "
                f"暂定登记 {count('designation')} · 公开复算 {count('public')} · {publication}")

    lines = [describe(rows)]
    if doc["online_checked_at"]:
        lines.append("官网核对时间 " + doc["online_checked_at"])
    if len({r["event"] for r in rows}) > 1:
        for event in sorted({r["event"] for r in rows}):
            group = [r for r in rows if r["event"] == event]
            lines.append(event + "  " + describe(group))
    for row in rows:
        name = row["event"] + "/" + row["programme"]
        if row["stages"]["website"] == "仅本地":
            lines.append(f"{name}  仅本地目录收录")
        if row["stages"]["website"] == "发布另版":
            lines.append(f"{name}  官网与续算版本不同")
        lines.extend(f"{name}  {s}" for s in row["conflicts"])
    lines.extend(doc["conflicts"])
    return "\n".join(lines)


def render(doc, rows):
    lines = ["官网最近核对 " + str(doc["online_checked_at"] or "无记录"),
             " | ".join(("赛事 / 节目", *LABELS, "续算", "另存候选"))]
    for row in rows:
        code = f"{row['event']} / {row['programme']}"
        items = [c["name"] for c in row["candidates"]]
        versions = row["versions"]
        lines.append(" | ".join([code, *(row["stages"][k] for k in STAGES),
                                short(versions.get("continuation")), "、".join(items) or "—"]))
        if len(rows) == 1:
            for key, label in (("working", "工作"), ("comparison", "对照"), ("frozen", "冻结"),
                               ("designation", "暂定登记"), ("public", "公开复算"), ("published", "官网")):
                v = versions.get(key)
                lines.append(f"  {label}  " + (f"{v['name']}  {(v['sha256'] or '')[:12]}  {v['origin']}" if v else "未指定"))
            for item in row["candidates"]:
                lines.append(f"  候选  {item['name']}  {item['sha256'][:12]}  {item['origin']}")
            if row["history"]:
                lines.append("  历史登记  " + "、".join(f"{v['name']} {v['sha256'][:12]}"
                                                for v in row["history"]))
        lines.extend("  ! " + s for s in row["conflicts"])
    lines.extend("! " + s for s in doc["conflicts"])
    return "\n".join(lines)


def add_parser(sub):
    p = sub.add_parser("programme-db", help="Cross-check programme, research and publication versions")
    p.add_argument("operation", choices=("status", "overview", "check", "refresh", "pin", "unpin"), nargs="?", default="status")
    p.add_argument("--event")
    p.add_argument("--programme")
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--sha256")
    p.add_argument("--reason")
    p.add_argument("--web", type=Path)
    p.add_argument("--online", action="store_true", help="Refresh public metadata and verify report hashes")
    p.add_argument("--json", action="store_true")


def run(args):
    db = Database(Path(__file__).resolve().parents[2], website=args.web)
    action = args.operation
    if args.online and action != "refresh":
        raise ValueError("--online 仅用于 refresh")
    doc = db.refresh(args.online) if action == "refresh" else db.scan()

    def selected(view):
        return [r for r in view["programmes"] if (not args.event or r["event"] == args.event)
                and (not args.programme or r["programme"] == args.programme)]

    rows = selected(doc)
    if not rows and (args.event or args.programme):
        raise ValueError("没有匹配的赛事或节目")
    if action in ("pin", "unpin"):
        if not (args.event and args.programme and args.role and args.reason and len(rows) == 1):
            raise ValueError("请指定唯一的 --event、--programme、--role、--reason")
        if bool(args.sha256) != (action == "pin"):
            raise ValueError("pin 需要 --sha256，unpin 请省略它")
        db.designate(rows[0], args.role, args.sha256, args.reason)
        doc = db.refresh()
        rows = selected(doc)
    doc["programmes"] = rows
    formatter = overview if action == "overview" else render
    print(json.dumps(doc, ensure_ascii=False, indent=2) if args.json else formatter(doc, rows))
    problems = doc["conflicts"] or any(r["conflicts"] for r in rows)
    return 1 if action == "check" and problems else 0
