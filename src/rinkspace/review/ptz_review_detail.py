"""Second-pass display assets. Sampled in the original shot clock, never used as evidence."""
from __future__ import annotations

from copy import copy
import json

import numpy as np

from . import ptz_review_audit as audit, ptz_review_guides as guides, ptz_verification as verify
from .ptz_audit import save_json
from .ptz_geometry import house_centers
from .ptz_inputs import digest, read, require


def artwork(f, job, label):
    """Handle partial words at picture boundaries using the event's named cuts."""
    from .ptz_print_groups import templates
    plate, name, part, _ = label.split("/")
    key = label.rsplit("/", 1)[0]
    known = verify.named_templates(f, job, [dict(reason="print", material=label)])
    if key in known:
        return known[key][0][0], 0.
    words, samples = templates(f, job["print_groups"])
    for panel, _, word, units in words:
        if (panel, word["name"]) != (plate, name):
            continue
        for k in ("tail", "last"):
            if word.get(k, {}).get("name") == part:
                target = word[k]
                xyz = np.vstack([samples[x[3]] for x in units[target["unit"]]])
                return xyz, float(np.mean(target["cuts"]))
    raise ValueError("unknown review target "+label)


def windows(row, f, job, cam, indices):
    """Follow the same visible limb or glyph, without consulting the measured displacement."""
    material = max(row["return_material"].split("|"), key=len).split(" ", 1)
    kind, label = material
    if kind == "ring_contour":
        key = next(k for k, p in f.paths.items() if p["label"] == label)
        xyz, cut = f.exact(key, np.arange(512)/512.), 0.
    elif kind == "print":
        xyz, cut = artwork(f, job, label)
    else:
        return []
    q = cam.project(f.core, np.repeat(indices,len(xyz)), np.tile(xyz,(len(indices),1)))
    uv = q["uv"].reshape(len(indices),-1,2)
    valid = (q["status"].reshape(uv.shape[:2])==0) & np.isfinite(uv).all(2)
    lo = np.where(valid[:,:,None], uv, np.inf).min(1)
    hi = np.where(valid[:,:,None], uv, -np.inf).max(1)
    lo[~valid.any(1)] = hi[~valid.any(1)] = 0.
    lo[:,0] += cut*(hi[:,0]-lo[:,0])
    focus = (row["focus_pts"]-row["start_pts"])//row["step"]
    visible = valid.any(1) & (hi>=0).all(1) & (lo<[1920,1080]).all(1)
    require(visible[focus], "target off screen at peak "+row["id"])
    x, y = ((lo+hi)*.5).T
    width, height = hi[focus]-lo[focus]
    if kind == "ring_contour" and width > 380:
        # Choose once so that a pan cannot flip the inset to the opposite side.
        left = abs(lo[focus,0]-960) < abs(hi[focus,0]-960)
        closest = np.where(valid,np.abs(uv[:,:,0]-(lo if left else hi)[:,0,None]),np.inf)
        tip = uv[np.arange(len(indices)),closest.argmin(1)]
        x, y = tip.T
        x = x + (65 if left else -65)
        width = 300
    size = int(np.clip(max(width+64, (height+32)*3), 240, 480) / 6)*6
    left = np.clip(np.rint(x-size/2), 0, 1920-size)
    top = np.clip(np.rint(y-size/6), 0, 1080-size//3)
    return [[int(left[i]),int(top[i]),size] if visible[i] else None for i in range(len(indices))]


def build(path, work, rows, reports):
    dest = work/"guides"
    dest.mkdir(exist_ok=True)
    info = {}
    for arm, report in reports.items():
        for _, job in audit.jobs(path, arm):
            n = job["scope"]["programme_id"]
            items = [r for r in rows if r["programme"] == n and r["queue"] == arm]
            if not items:
                continue
            expected = report["programmes"][n]
            original = audit.field(job)
            f = copy(original)
            removed = house_centers(original)
            f.paths = {k:p for (k,p),omit in zip(original.paths.items(), removed) if not omit}
            f.core.motion_projection_threads = 1
            scene = guides.paths(f,job["metres"])
            root = job["out"]/"automatic"
            summary = read(root/"summary.json")
            require(summary["camera"]["sha256"] == expected["camera"], "different camera set")
            shots = summary["shots"]
            require(job["field"] == expected["field"] and job["source_sha256"] == expected["source"],
                    "changed detail field or source")
            for row in items:
                k = row["shot"]
                shot = shots[k]
                file = root/shot["selected"]/(k+".npz")
                require(digest(file) == shot["final"]["camera"], "changed detail camera")
                cam = audit.replace_camera(file)
                pts = np.arange(row["start_pts"],row["end_pts"]+1,row["step"],dtype=np.int64)
                ix = np.searchsorted(cam.pts,pts)
                require(len(ix) == row["frames"] and np.array_equal(cam.pts[ix],pts), "detail clock")
                pose = cam.pose(f.core,cam.time)
                require(not pose["status"][ix].any(), "detail pose")
                frames = [guides.guide(f,cam,int(i),pose,scene) for i in ix]
                row["detail"] = windows(row, f, job, cam, ix)
                target = dest/(str(row["pair"])+".js")
                target.write_text("setGuide(%d,%d,%s);\n" % (pts[0],row["step"],json.dumps(frames)),
                                  encoding="ascii")
                row["guideFile"] = target.relative_to(work).as_posix()
                info[row["id"]] = dict(sha256=digest(target), file=row["guideFile"],
                    camera=shot["final"]["camera"], field=job["field"], frames=len(ix),
                    hidden_centers=int(removed.sum()), detail=len(row["detail"]))
    require(len(info)==len(rows), "missing second-pass targets")
    save_json(work/"detail.json",info)
