"""Check the offline catalogue, local web HEAD and a dated public observation independently."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import build_opener, HTTPRedirectHandler, Request

from .experiments import git, sha, stamp

CATALOGUE = "https://rinksciencelab.org/data/catalog.json"
DATA = "https://data.rinksciencelab.org/"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(url):
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "RinkSpace-ProgrammeDB/1.0"})
    with build_opener(NoRedirect).open(request, timeout=20) as response:
        body = response.read(8 * 1024 * 1024 + 1)
    if len(body) > 8 * 1024 * 1024:
        raise ValueError("Unexpectedly large publication metadata")
    return body


def identity(row):
    slug, version = row["id"], row["version"]
    if not re.fullmatch("[a-z0-9-]+", slug) or not re.fullmatch("[0-9a-f]{12}", version):
        raise ValueError("Invalid catalogue identity")
    folder = f"programs/{slug}/{version}/"
    if row.get("manifest") not in ("./" + folder + "manifest.json", folder + "manifest.json"):
        raise ValueError(f"{slug} 目录与清单路径不符")
    return folder


def inspect(row, read, *, assets=False):
    """Require the immutable motion, camera and report to agree before matching any programme."""
    slug, version = row["id"], row["version"]
    folder = identity(row)
    manifest = json.loads(read(folder + "manifest.json"))
    motion = manifest["parameter_sha256"]
    if (manifest["programme"] != slug or manifest["version"] != version
            or not re.fullmatch("[0-9a-f]{64}", motion) or motion[:12] != version):
        raise ValueError(f"{slug} 清单与目录版本不符")
    report = manifest["report"]
    if not re.fullmatch(r"report\.[0-9a-f]{12}\.json", report["path"]):
        raise ValueError(f"{slug} 报告路径异常")
    raw = read(folder + report["path"])
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != report["sha256"] or report["path"] != f"report.{checksum[:12]}.json":
        raise ValueError(f"{slug} 报告摘要不符")
    info = json.loads(raw)["provenance"]
    if info["parameter_sha256"] != motion or info["camera_sha256"] != manifest["camera_sha256"]:
        raise ValueError(f"{slug} 报告与清单的运动或相机版本不符")
    if assets:
        for key in ("replay", "analysis", "clock_table", "rink"):
            ref = manifest.get(key)
            if not ref:
                continue
            if not re.fullmatch(r"[\w.-]+\.(?:glb|bin|json)", ref["path"]):
                raise ValueError(f"{slug} {key} 路径异常")
            if hashlib.sha256(read(folder + ref["path"])).hexdigest() != ref["sha256"]:
                raise ValueError(f"{slug} {key} 摘要不符")
    return dict(id=slug, version=version, programme=info["programme_id"], sha256=motion,
                camera=info["camera_sha256"], source=info.get("source_sha256"),
                events=info.get("input_sha256", {}).get("events"), report=checksum,
                manifest=folder + "manifest.json", replay=manifest["replay"]["sha256"])


def online(read=fetch):
    # Only public, catalogue-derived URLs on the fixed origins above. No local inputs.
    content = read(CATALOGUE)
    rows = json.loads(content)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty or invalid public catalogue")
    items = {}
    for row in rows:
        item = inspect(row, lambda name: read(DATA + name))
        if item["id"] in items:
            raise ValueError("Duplicate public programme")
        items[item["id"]] = item
    return dict(checked_at=stamp(), url=CATALOGUE, sha256=hashlib.sha256(content).hexdigest(),
                items=items)


def offline(web, errors):
    """A local build can be ahead of the committed catalogue. Neither is a deployment."""
    result = {}
    if not web:
        return result
    web = Path(web).resolve()
    try:
        head = git(web, "rev-parse", "HEAD")
        rows = json.loads(git(web, "show", head + ":dist/data/catalog.json"))
        result["head"] = dict(commit=head, items={})
        for row in rows:
            identity(row)
            slug = row["id"]
            if slug in result["head"]["items"]:
                raise ValueError("Duplicate HEAD slug")
            manifest = json.loads(git(web, "show", f"{head}:programs-meta/{slug}/manifest.json"))
            motion = manifest["parameter_sha256"]
            if (manifest["version"] != row["version"] or motion[:12] != row["version"]
                    or manifest["programme"] != slug):
                raise ValueError(f"{slug} HEAD 目录与清单不符")
            result["head"]["items"][slug] = dict(id=slug, version=row["version"], sha256=motion,
                report=manifest["report"]["sha256"], replay=manifest["replay"]["sha256"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as err:
        errors.append(f"网站 HEAD 无法核对 · {err}")
    try:
        dist = web / "dist"
        rows = json.loads((dist / "data/catalog.json").read_bytes())
        items = {}
        result["local"] = dict(items=items)
        for row in rows:
            try:
                def read(name):
                    path = (dist / name).resolve()
                    if not path.is_relative_to(dist):
                        raise ValueError("Asset outside dist")
                    return path.read_bytes()
                item = inspect(row, read, assets=True)
                slug = item["id"]
                if slug in items:
                    raise ValueError("重复条目")
                items[slug] = item
                meta = web / "programs-meta" / slug / "manifest.json"
                if sha(meta) != sha(dist / item["manifest"]):
                    raise ValueError("构建清单与 programs-meta 不一致")
                if sha(meta.parent / ("report." + item["report"][:12] + ".json")) != item["report"]:
                    raise ValueError("报告与 programs-meta 不一致")
            except (OSError, ValueError, KeyError, TypeError) as err:
                errors.append(f"本地网站 {row.get('id')} · {err}")
    except (OSError, ValueError, TypeError) as err:
        errors.append(f"本地目录无法核对 · {err}")
    return result
