"""Trace a declared automatic measurement chain and read its competing paint bands."""
from __future__ import annotations

import json
from pathlib import Path
from fractions import Fraction

import numpy as np

from . import ptz_ice_segments as reader
from .ptz_geometry import field
from .ptz_inputs import cameras, digest, frames, read, require
from .ptz_pixels import people
from .ptz_revision_page import load_file


def checks(root, spec):
    """Use native video + rational clock + PTS. Any matching edit protects that exposure."""
    paths = sorted(p for p in (root/spec["edits"]).glob("*.json") if not p.name.endswith(".regression.json"))
    seed = root/spec["seed_feedback"]
    cases = root/spec["cases"]
    require((root/spec["edits"]).is_dir(), "missing manual feedback directory")
    files = {str(p.relative_to(root)):digest(p) for p in [*paths, seed, cases]}
    history = [read(p) for p in paths]
    history.extend(json.loads(v) for v in seed.read_text(encoding="utf-8-sig").splitlines() if v.strip())
    protect = set()
    for entry in history:
        source = entry.get("provenance", {}).get("source") or {}
        if "pts" not in source:
            continue
        sha = source.get("video_sha256") or entry["scope"]["source_video_sha256"]
        tb = source.get("time_base")
        unit = Fraction(*tb) if isinstance(tb, list) else Fraction(tb)
        require(sha and type(source["pts"]) is int and unit > 0, "unbound source edit")
        protect.add((sha, source["pts"]*unit))
    marked = set()
    for v in [*read(cases)["cases"], *spec["protected"]]:
        for row in v.get("rows") or [None]:
            marked.add((v["packet_sha256"], int(v["pts"]), int(v.get("end", v["pts"])),
                        int(row) if row is not None else None))
    return files, protect, marked


def select(d, u, spec):
    """Only revisit the exact reader family that supplied the inherited review label."""
    require(all(np.array_equal(d[k], u[k]) for k in ("row", "index", "pts", "frame", "path", "original")),
            "observation overlay alignment")
    return np.flatnonzero((d["material"] == spec["producer"]["material"]) & u["disputed"]
                          & (d["source"] == "ice") & np.isin(u["reason"], ("stripe", "duplicate")))


def audit(w, labels, d, u, ids, spec, protect, marked, history):
    producer = spec["producer"]
    require(history["programme_id"] == w["programme"] and history["source"]["sha256"] == w["source_sha256"],
            "historical source mismatch")
    packet = Path(w["packet"])
    require(digest(packet) == w["packet_sha256"], "source packet changed")
    fields = ("source_row", "origin_row", "source_packet", "station_fixed", "baseline_display",
              "admission_reason", "material", "family", "path", "uv", "pts", "idx")
    with np.load(packet, allow_pickle=False) as z:
        rows = d["row"][ids]
        require((rows >= 0).all() and len(np.unique(rows)) == len(rows), "source row")
        raw = {k:z[k][rows] for k in fields}
        if "restored_admission_reason" in z:
            raw["restored"] = z["restored_admission_reason"][rows]
    require(np.array_equal(raw["pts"], d["pts"][ids]) and np.array_equal(raw["idx"], d["frame"][ids])
            and np.array_equal(raw["uv"], d["original"][ids]) and
            np.array_equal(raw["path"], [labels[p][0] for p in d["path"][ids]]), "unmatched native evidence")
    known = np.array([spec["families"].get(name) == labels[p][1]
                      for name, p in zip(raw["family"], d["path"][ids])])
    lineage = ((raw["material"] == producer["material"]) & (raw["source_packet"] >= 0)
               & (raw["source_row"] >= 0) & (raw["origin_row"] == producer["origin_base"]-raw["source_row"])
               & (raw["admission_reason"] == producer["admission"])
               & (raw.get("restored", raw["admission_reason"]) == producer["admission"])
               & ~raw["baseline_display"].astype(bool) & known)
    source_keys = np.c_[raw["source_packet"], raw["source_row"]]
    _, inverse, counts = np.unique(source_keys, axis=0, return_inverse=True, return_counts=True)
    lineage &= counts[inverse] == 1
    manual = np.array([(w["source_sha256"], int(t)*Fraction(*w["tb"])) in protect or
                       any(key == w["packet_sha256"] and lo <= t <= hi and row in (None, r)
                           for key, lo, hi, row in marked) for r, t in zip(rows, raw["pts"])])
    manual |= (history.get("user_visual_acceptance") is not False
               or read(Path(w["registration"])).get("user_visual_acceptance") is not False)
    bounded = (raw["station_fixed"].astype(bool) | d["fixed"][ids] | d["gate"][ids]
               | np.isfinite(d["radius"][ids]))
    require(u["locked"][ids].all() and (u["action"][ids] == "keep").all() and (u["scale"][ids] == 1).all(),
            "existing action or missing historical lock")
    return dict(ids=ids, lineage=lineage, manual=manual, bounded=bounded, auto=lineage & ~manual & ~bounded,
                **{k:raw[k] for k in ("family", "source_row", "source_packet", "origin_row", "admission_reason")})


def capture(item, spec, source):
    """Scan every visible section of both carriers, including the opposite half of a circle."""
    job, path, _, policy, _ = item
    w, _, qual, _, _, cfg, *_ = job[0][0]
    f, c = field(w), cameras(w)[0]
    d = load_file(path/"materials.npz")
    ids = source["ids"]
    require(np.array_equal(c.pts[d["frame"][ids]], d["pts"][ids]), "native frame clock")
    wanted = np.zeros(len(c.pts), bool)
    for j in np.unique(d["frame"][ids]):
        wanted[max(0, j-reader.HALO):j+reader.HALO+1] = True
    circle = [p for p, key in enumerate(f.keys) if f.paths[key]["label"] == spec["circle"]]
    require(len(circle) == 1 and f.paths[f.keys[circle[0]]]["kind"] == 1, "circle definition")
    geometry = reader.grid(f, w["metres"], policy, set(circle))
    boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as z:
        clock = z["timer_on"]
    seen, parts = np.zeros(len(wanted), bool), []
    for lo, hi in reader.intervals(wanted):
        for j, planes, gate in frames(w, c.pts[lo:hi]):
            i = lo+j
            if not wanted[i]:
                continue
            require(not seen[i], "repeated exposure")
            seen[i] = True
            exclude = w["hud"]+list(boxes[i])
            if clock[i]:
                exclude.append(cfg["timer_xyxy"])
            if gate:
                exclude.append(gate["xy_bounds"])
            sites = reader.stations(f, c, i, geometry, w["metres"])
            if not len(sites):
                continue
            sample = reader.measure(planes, sites, exclude)
            parts.append(dict(**sample, frame=np.full(len(sites), i, np.int32), path=sites[:, 0].astype(np.int32),
                              station=sites[:, 1], base=sites[:, 2:4], normal=sites[:, 4:6]))
    require(np.array_equal(seen, wanted), "missed source exposure")
    # Even a full occlusion must leave an explicit result for every nomination.
    if parts:
        samples = {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    else:
        samples = dict(frame=np.empty(0, int), path=np.empty(0, int), live=np.empty(0, bool),
                       uv=np.empty((0, 2)), base=np.empty((0, 2)), station=np.empty(0))
    return dict(pts=c.pts, sampled=seen, circle=circle[0], **source, **samples)
