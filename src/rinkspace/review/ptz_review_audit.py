"""Read-only second opinion on a complete PTZ export. No fit, selection or write-back."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from ..session.ptz_reconstruct import prepare
from ..storage import AssetStore
from . import ptz_calibration_trial as trial, ptz_material_geometry as geo
from . import ptz_material_report as report, ptz_pixels, ptz_replay as replay
from . import ptz_ring_audit as ring, ptz_transfer_check as transfer
from .ptz_audit import save_json
from .ptz_comparison import replace_camera
from .ptz_geometry import field, on_ice
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file


def root(path, tag):
    event = Path(path).resolve().parent
    require(tag and Path(tag).name == tag and tag not in (".", ".."), "invalid review output")
    return AssetStore(Path.cwd()).data / "events" / event.name / "qa" / "ptz_review" / tag


def jobs(path, arm):
    path = Path(path).resolve()
    rule = read(path)
    require(rule["schema"] == "rinkspace.ptz-review/1", "review schema")
    for job in rule[arm]:
        cfg = path.parent / job["job"]
        spec = read(cfg)
        batch = spec["schema"] == "rinkspace.ptz-batch/1"
        for name in spec["programmes"] if batch else [None]:
            w = prepare(cfg, job["output"], name)
            w.update(closed=True, verified=True, solution="solution", source_ice=True,
                     calibrate_head=True, marking_depth_mm=0.)
            yield job, w


def verify(w):
    for k, _, c, *_ in ring.selected(w):
        scope = w["shots"][k]
        require(np.array_equal(c.pts, scope["pts"][scope["live"]]), "changed shot clock "+k)
    file = w["out"] / "automatic/summary.json"
    info = read(file)
    return dict(programme=info["programme"], source=w["source_sha256"], field=w["field"],
                camera=info["camera"]["sha256"], step=w["step"], tb=w["tb"], mask=digest(w["mask"]),
                summary=digest(file), issues=digest(file.parent/"issues.csv"), held_out=info["held_out"],
                raw={k: digest(w["out"]/(k+"_final_data.npz")) for k in info["shots"]})


def sensitivity(w, f, cam):
    # Bottom of the largest in-frame box is a test site only. No inferred blade contacts.
    boxes, stamps = ptz_pixels.people(w, cam.pts)
    sites, ids = [], []
    for i, group in enumerate(boxes):
        if not group or stamps[i] != cam.pts[i]:
            continue
        x, _, right, y = max(group, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        if 0 < x < right < 1919 and 0 < y < 1075:
            ids.append(i)
            sites.append([.5*(x+right), y])
    if not ids:
        return {}
    uv = np.asarray(sites)
    points = [on_ice(f.core, cam, np.asarray(ids), uv+delta)[0] for delta in ((0,0), (4,0), (0,4))]
    cm = [np.linalg.norm(p-points[0], axis=1)*w["metres"]*100 for p in points[1:]]
    return {i: dict(test_x=float(x), test_y=float(y), dx4_cm=float(dx), dy4_cm=float(dy))
            for i, (x, y), dx, dy in zip(ids, sites, *cm) if np.isfinite([dx,dy]).all()}


def measure(w, k, item, dest, sig):
    cv2.setNumThreads(1)
    f = field(w)
    f.core.motion_projection_threads = 1
    dest.mkdir(exist_ok=True, parents=True)
    source = w["out"] / "automatic" / item["selected"]
    camera = source / (k+".npz")
    cam = replace_camera(camera)
    raw = replay.arrays(w["out"]/(k+"_final_data.npz"))
    check = replay.reproject(f, raw, cam, replay.arrays(camera))
    samples = ptz_pixels.model_samples(cam, f)
    require(not samples["invalid"].any(), "invalid row or midpoint pose "+k)
    ledgers, grids = transfer.grid_measurements(w, f, k, item)
    require(np.array_equal([int(row["pts"]) for row in ledgers], cam.pts), "exposure clock "+k)
    sites = sensitivity(w, f, cam)
    for i, row in enumerate(ledgers):
        row.update(sites.get(i, {}), midpoint_px=samples["midpoint_px"][i])
    pixels = replay.arrays(source/(k+".pixels.npz"))
    readings = ring.record_shot(w, f, k, item["mount"], cam, pixels["bands"], pixels["band_labels"],
                                pixels["tip_pairs"], dest)
    geo.capture(w, k, f, cam, pixels, list(w["spec"]["wide_lines"]), dest/(k+".columns.npz"))
    columns = list(trial.at_columns(w, f, k, item, dest, dict(baseline=cam)))
    measured, confirmed = report.confirmed_columns(columns, cam.pts, "baseline")
    for row in columns:
        key = row["line"], row["panel"], row["pts"]
        row.update(valid=int(key in measured), dual=int(key in confirmed))
    anchors = [f.exact(key, np.linspace(0., 1., 13)) for key, p in f.paths.items()
               if p["layer"] == "advertisement" and p["kind"] == 8]
    ads = np.vstack(anchors) if anchors else np.empty((0,3))
    motion, patches = transfer.ad_motion(w, k, item, f, cam, ads)
    require([(r["pts"], r["next_pts"]) for r in motion] == list(zip(cam.pts,cam.pts[1:])),
            "missing native intervals "+k)
    windows = list(transfer.paired_windows(grids, w["step"]))
    for width in (False, True):
        for r in transfer.supported_windows(readings, w["step"], width=width):
            windows.append(dict(r, reason="ring_width" if width else "ring_contour"))
    for name, rows in (("grids",grids), ("exposures",ledgers), ("rings",readings),
                       ("columns",columns), ("motion",motion), ("patches",patches), ("windows",windows)):
        csv_file(dest/(name+".csv"), rows)
    stats = dict(exposures=len(ledgers), observations=len(check["err"]), intervals=len(motion),
                 test_sites=len(sites), dual=len(confirmed), columns=len(measured),
                 attempts=len(readings), grids=len(grids), patches=len(patches))
    files = {p.name:digest(p) for p in dest.iterdir() if p.suffix in {".csv",".npz"}}
    save_json(dest/"complete.json", dict(signature=sig, files=files, stats=stats))
    return stats


def verified(dest, sig):
    lock = read(dest/"complete.json")
    require(sig == lock["signature"] and all(digest(dest/name)==h for name,h in lock["files"].items()),
            "stale or changed audit "+str(dest))
    return lock["stats"]


def signature():
    from . import ptz_dual_grid, ptz_ring_replay, ptz_geometry, ptz_visual_check, ptz_rail_profiles
    return {m.__name__:digest(m.__file__) for m in
            (trial, geo, report, ptz_pixels, replay, ring, transfer, ptz_dual_grid,
             ptz_ring_replay, ptz_geometry, ptz_visual_check, ptz_rail_profiles)} | {"audit":digest(__file__)}


def acquire(path, output, arm, workers):
    out = root(path,output) / arm
    out.mkdir(parents=True, exist_ok=True)
    jobs_by_name = {}
    futures = {}
    with ProcessPoolExecutor(workers) as pool:
        for _, w in jobs(path, arm):
            n = w["scope"]["programme_id"]
            dest = out/n
            require(n not in jobs_by_name, "repeated programme")
            sig = dict(inputs=verify(w), methods=signature())
            jobs_by_name[n] = (w, sig)
            info = read(w["out"]/"automatic/summary.json")
            for k, item in info["shots"].items():
                if (dest/k/"complete.json").exists():
                    verified(dest/k, sig)
                else:
                    futures[pool.submit(measure, w, k, item, dest/k, sig)] = n,k
        for future in as_completed(futures):
            result = future.result()
            print(*futures[future],result["exposures"],"exposures checked",flush=True)
    for n, (w, sig) in jobs_by_name.items():
        require(verify(w) == sig["inputs"] and signature()==sig["methods"], "changed during review")
        stats = {k:verified(out/n/k, sig) for k in w["shots"]}
        save_json(out/n/"evidence.json", dict(signature=sig, shots=stats))
