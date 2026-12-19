"""Resolve read-only snapshots and preserve native timing and packet lineage."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

from rinkspace.storage import AssetStore


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(ref, base=Path(".")):
    path = (base / (ref.get("path") or ref["registered_path"])).resolve()
    if digest(path) != ref["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


@dataclass
class Camera:
    pts: np.ndarray
    rig: np.ndarray
    ctrl: np.ndarray
    time: np.ndarray
    first: float
    dt: float

    def project(self, core, index, world, jac=False, times=None):
        op = core.project_motion_xyz_jacobian if jac else core.project_motion
        return op(self.rig, self.ctrl, self.first, self.dt, 1080,
                  self.time[index] if times is None else times, world)

    def pose(self, core, times):
        return core.evaluate_motion_camera(self.rig, self.ctrl, self.first, self.dt, times)


def camera(z, work):
    k = work["shot"]
    tb = work["tb"]
    for name, want in [("source_sha256", work["source_sha256"]),
                       ("scene_values_sha256", work["field"]),
                       ("geometry_sha256", work["field"]),
                       ("layout_revision", work["geometry"]["layout_revision"])]:
        if name in z:
            require(str(z[name]) == want, (name, k, str(z[name]), want))
    if "native_time_base" in z:
        require(np.array_equal(z["native_time_base"], tb), k + " time base")
    if "time_base_num" in z:
        require([int(z["time_base_num"]), int(z["time_base_den"])] == tb, k + " time base")
    if "source_offsets" in z:
        j = list(z["shot_ids"]).index(k)
        u, v = z["source_offsets"][j:j + 2]
        x, y = z["control_offsets"][j:j + 2]
        rigs = z["rig_by_source_pts"][u:v]
        require((rigs == rigs[0]).all(), k + " mixed mount")
        c = Camera(z["source_pts"][u:v], rigs[0], z["controls"][x:y],
                   z["local_exposure_seconds"][u:v], z["first_control_time"][j], z["control_dt"][j])
    else:
        pts = z[k + "_pts"]
        t = next((z[k + suffix] for suffix in ("_times", "_exposure_times") if k + suffix in z), None)
        if t is None:
            t = (pts - pts[0]) * float(Fraction(*tb))
        if k + "_rig_id" in z:
            require(str(z[k + "_rig_id"]) == work["mount"], k + " camera ID")
        legacy = work["legacy"]
        c = Camera(pts, z[k + "_rig"], z[k + "_controls"], t,
                   float(z.get(k + "_first", legacy.get("first", np.nan))),
                   float(z.get(k + "_dt", legacy.get("dt", np.nan))))
    s = work["scope"]
    require(c.pts.dtype.kind in "iu" and len(c.pts) == s["native_frame_count"]
            and c.pts[0] == s["first_pts"] and c.pts[-1] == s["last_pts"]
            and np.all(np.diff(c.pts) == work["step"]), k + " native PTS")
    require(c.time.shape == c.pts.shape and np.all(np.diff(c.time) >= 0)
            and np.isfinite(c.dt + c.first) and c.dt > 0 and np.isfinite(c.ctrl).all()
            and np.isfinite(c.rig).all(), k + " spline")
    return c


def cameras(work):
    with np.load(work["camera"]) as z:
        c = camera(z, work)
    prev = alt = None
    if work.get("prior"):
        with np.load(work["prior"]) as z:
            prev = camera(z, work)
        require(np.array_equal(prev.pts, c.pts), "different PTS in A/B")
    if work.get("alternative"):
        with np.load(work["alternative"]) as z:
            require(np.array_equal(z["pts"], c.pts), "different PTS in candidate")
            alt = replace(c, rig=z["rig"], ctrl=z["ctrl"])
    return c, prev, alt


def packet_refs(r, job):
    if "binding" in r:
        inner = read(checked(r["binding"]))
        for key in ("camera", "source"):
            require(inner[key]["sha256"] == r[key]["sha256"], key + " wrapper")
        return inner["resume"]["curve_inputs"]["fit"]
    if "fit_observations" in r:
        return {k.rsplit("_", 1)[-1]: ref for k, ref in r["fit_observations"].items()}
    if "observations_by_shot" in r:
        return r["observations_by_shot"]
    if "per_shot_packets" in r.get("resume", {}):
        return {k: v["fit"] for k, v in r["resume"]["per_shot_packets"].items()}
    binding = checked(r["source_observations"])
    b = read(binding)
    require(b["source_sha256"] == r["source"]["sha256"], binding)
    return {k: {"path": str(binding.parent / (k + ".npz")), "sha256": sha}
            for k, sha in job["previous_packets"].items() if k in b["shots"]}


def packet_path(ref, index, name, k, source):
    if not Path(ref["path"]).is_file():
        rec = index.get((name, k, source, ref["sha256"]))
        if rec is None:
            return None
        ref = rec
    return str(checked(ref))


def plan(job_path, programme=None, shot=None, *, navigation_target=None):
    root = Path(job_path).resolve().parent
    spec = read(job_path)
    require(spec["schema"] == "rinkspace.ptz-audit/1", "invalid job")
    data = AssetStore(Path.cwd()).data / "events" / spec["event_id"]
    ref = read(root / spec["reference"]) if "reference" in spec and navigation_target is None else {}
    bind = ref.get("observation_admission", {})
    packets = read(checked(bind["source_index"]))["packets"] if "source_index" in bind else []
    index = {(v["programme"], v["shot"], v["source_sha256"], v["sha256"]): v for v in packets}
    gate = read(checked(bind["board_top_masks"])) if "board_top_masks" in bind else {}
    jobs = []
    for j in spec["programmes"]:
        path = root / j["registration"]
        name = path.parent.name
        if name == navigation_target or (programme and programme != name):
            continue
        r = read(path)
        require(r.get("programme_id", r.get("programme")) == name, path)
        src = r["source"]["sha256"]
        scope = read(path.parent / "rebuild_scope.json")
        clock = scope["source_clock"]
        g = r.get("geometry_binding") or r["scene"]
        for key in ("snapshot", "structure", "native_library"):
            checked(g[key])
        meta = dict(programme=name, event=spec["event_id"], registration=str(path),
                    registration_sha256=digest(path), source=str(checked(r["source"])),
                    source_sha256=src, camera=str(checked(r["camera"])),
                    camera_sha256=r["camera"]["sha256"], geometry=g, field=g["value_sha256"],
                    assets={h: dict(path=str(checked(v, root)), sha256=v["sha256"])
                            for h, v in spec.get("assets", {}).items()},
                    tb=[clock["time_base_num"], clock["time_base_den"]], step=clock["native_pts_step"],
                    metres=spec["metres_per_unit"], legacy=spec.get("legacy_spline", {}),
                    hud=spec.get("hud_xyxy", []), roles=r.get("fit_roles"),
                    epoch=j.get("mount_epoch"), mask=str(checked(j["mask"], data)) if j.get("mask") else None,
                    mask_sha256=j.get("mask", {}).get("sha256"))
        if r.get("schema") == "rinkspace.ptz-grid/1":
            meta["has_solved_station"] = True
        if navigation_target is not None:
            # Navigation needs calibrated views, never archived observations.
            for s in scope["shots"]:
                if s["id"] not in scope["required_shot_ids"]:
                    continue
                mount = scope.get("rig_bindings", {}).get(s["rig_id"], {})
                jobs.append(dict(meta, shot=s["id"], mount=s["rig_id"], scope=s["processing"],
                                 gates=[], epoch=meta["epoch"] or mount.get("installation_id") or "unknown/"+name))
            continue
        refs = packet_refs(r, j)
        if "previous" in j:
            prior = read(root / j["previous"])
            require(prior["source"]["sha256"] == src and
                    (prior.get("geometry_binding") or prior["scene"])["value_sha256"] == meta["field"],
                    "A/B needs identical source and geometry")
            meta.update(prior=str(checked(prior["camera"])), prior_sha256=prior["camera"]["sha256"],
                        prior_roles=prior.get("fit_roles"), prior_registration=j["previous"])
            old = packet_refs(prior, j)
        shots = {x["id"]: x for x in scope["shots"]}
        for k in scope["required_shot_ids"]:
            if shot and k != shot:
                continue
            s = shots[k]
            sha = refs[k]["sha256"]
            packet = packet_path(refs[k], index, name, k, src)
            require(packet, refs[k]["path"])
            w = dict(meta, shot=k, mount=s["rig_id"], scope=s["processing"], packet=packet,
                     packet_sha256=sha, relocated=not Path(refs[k]["path"]).is_file(),
                     gate_rows=[x["row"] for x in gate.get("excluded_programme_rows", [])
                                if x["source_packet_sha256"] == sha],
                     gates=[x for x in gate.get("exposures", []) if x["source_sha256"] == src
                            and s["processing"]["first_pts"] <= x["pts"] <= s["processing"]["last_pts"]])
            mount = scope.get("rig_bindings", {}).get(s["rig_id"], {})
            w["epoch"] = w["epoch"] or mount.get("installation_id") or "unknown/" + name
            if "prior" in w:
                other = old.get(k)
                w.update(old_packet_sha256=other and other["sha256"],
                         old_packet=other and packet_path(other, index, name, k, src))
            if "alternative" in j:
                a = j["alternative"]
                require((a["source_sha256"], a["field_sha256"], a["camera_sha256"]) ==
                        (src, w["field"], w["camera_sha256"]), "candidate provenance")
                f = checked(dict(path=k + ".npz", sha256=a["shots"][k]), data / a["folder"])
                w.update(alternative=str(f), alternative_sha256=a["shots"][k])
            jobs.append(w)
    require(jobs and len({(w["programme"], w["shot"]) for w in jobs}) == len(jobs), "empty/duplicate shots")
    return jobs


def frames(work, pts, *, bgr=False):
    """Yield exact native exposures. Never seek by float seconds or span a cut."""
    import av
    gates = {g["pts"]: g for g in work["gates"]}
    with av.open(work["source"]) as stream:
        vs = stream.streams.video[0]
        require(vs.time_base == Fraction(*work["tb"]), "source time base")
        vs.thread_type = "AUTO"
        vs.thread_count = 2
        stream.seek(int(pts[0]), stream=vs)
        i = 0
        for f in stream.decode(vs):
            if f.pts < pts[0]:
                continue
            require(f.pts == pts[i] and (f.width, f.height, f.format.name) == (1920, 1080, "yuv420p"),
                    f"decode {f.pts} vs {pts[i]}")
            gate = gates.get(f.pts)
            if gate:
                require(str(vs.time_base) == gate["time_base"] and
                        hashlib.sha256(f.to_ndarray(format="bgr24")).hexdigest() == gate["decoded_bgr_sha256"],
                        f"gate identity {f.pts}")
            if bgr:
                yield i, f.to_ndarray(format="bgr24"), gate
            else:
                yield i, [np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:p.height, :p.width]
                          for p in f.planes], gate
            i += 1
            if i == len(pts):
                return
        raise ValueError(f"source ended at {i}/{len(pts)}")
