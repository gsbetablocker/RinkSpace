"""Physical-response tables and same-exposure counterfactuals."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from . import ptz_depth_model as model, ptz_depth_edges as edges
from .ptz_audit import save_json
from .ptz_depth_samples import PARAMS, POSE
from .ptz_geometry import field
from .ptz_identity_page import read_rows
from .ptz_inputs import digest, read, require, camera
from .ptz_offset_model import by_frame, read_samples
from .ptz_offset_report import group, median
from .ptz_quality_replay import trial
from .ptz_report import csv_file
from .ptz_revision_page import load_file
from .ptz_signals import source_time
from ..session.ptz_depth import context

KEYS = ("programme", "shot", "mount")
SCOPES = (*KEYS, "contour")


def installation(w):
    return w["mount"]+"@"+w["epoch"]


def replay(job):
    w, src, _, path = context(job)
    with np.load(w["camera"]) as z:
        c = trial(camera(z, w), path)
    return model.Replay(field(w), c, w["metres"],
                        *(read_samples(src/(k+".npz")) for k in ("ice", "wall", "offsets")))


def exposure(w, d, i):
    pts = int(d["pts"][i])
    return dict({k:w[k] for k in KEYS}, frame=i, pts=pts, time=source_time(pts, w["tb"]),
                **dict(zip(POSE, d["pose"][i])))


def board(rail):
    if not len(rail):
        return dict(pairs=0)
    return dict(pairs=len(rail), top=median(rail[:, 3]), foot=median(rail[:, 4]), gap=median(rail[:, 5]),
                apparent_mm=median(rail[:, 6]), span=median(rail[:, 7]), wall_m=median(rail[:, 8]))


def compare(r, case, row):
    i, ids, z, eff, ptz, target, other = case
    h = model.solve_height(eff[target])
    row.update(height_mm=h, other_height_mm=model.solve_height(eff[other]), joint_height_mm=model.solve_height(
        eff[target | other]), pure_ptz=model.worst(z), with_height=model.worst(z, ("height",)),
        with_mount=model.worst(z, model.MOUNT), with_layers=model.worst(z, model.SURFACE),
        with_both=model.worst(z, model.VARIANTS["joint"]))
    if h is None:
        return
    fx = row["fx"]
    v = np.zeros(len(PARAMS))
    baseline, _, pitch = r.evaluate(i, ids, z, v, ptz, fx)
    v[model.HEIGHT] = np.clip(h, -200., 200.)
    result, move, angle = r.evaluate(i, ids, z, v, ptz, fx)
    wall = z[:, 1] < 4
    row.update(test_mm=v[model.HEIGHT], before=median(baseline[target]), after=median(result[target]),
               other_before=median(baseline[other]), other_after=median(result[other]),
               wall_before=max(abs(baseline[wall])), wall_after=max(abs(result[wall])),
               pitch_shift_deg=angle-pitch, ptz_max=max(abs(move)),
               check_px=max(abs(result-(eff[:, 0]-eff[:, 1:]@v))))


def collect_shot(job, labels, examples, tables, store, index):
    w, _, dest, _ = context(job)
    d = load_file(dest/"depth.npz")
    head = {k:w[k] for k in KEYS}
    tag = w["programme"]+"/"+w["shot"]
    epoch = installation(w)
    lookup = {(int(v["frame"]), labels.index(v["contour"])):v for v in examples if
              v["programme"] == w["programme"] and v["shot"] == w["shot"]}
    n = len(d["pts"])
    p = d["pose"]
    rail = d["rail"]
    rails = by_frame(rail[:, 0])
    for i, k in rails.items():
        tables["rails"].append(dict(exposure(w, d, i), **board(rail[k])))
    for v in edges.compare(d):
        i, m = v["frame"], v["material"]
        tables["edges"].append(dict(exposure(w, d, i), contour=labels[m], required=int(d["required"][i, m]), **v))
    transfer = np.full((n, 3), np.nan)
    used = 0
    runner = None
    for i, ids, z, eff, ptz, lever in model.valid_frames(d):
        transfer[i] = ptz[:, 1+model.HEIGHT]
        fam = z[:, 1].astype(int)
        m = (fam-4)//2
        good = (m < 0) | (lever <= 4.)
        if not (good & (m >= 0)).any():
            continue
        used += 1
        store.append((index, i, epoch, tag, p[i, 5], z[good], eff[good], ids[good]))
        info = exposure(w, d, i)
        pairs = rail[rails.get(i, [])]
        for j in np.unique(m[good & (m >= 0)]):
            hit = (m == j) & good
            peer = (m != j) & (m >= 0) & good
            cols = z[hit, 2]
            local = pairs[np.isin(pairs[:, 2]//320, cols)]
            target = int(d["required"][i, j])
            row = dict(info, contour=labels[j], required=target, cells=int(hit.sum()),
                       range_m=median(z[hit, 11]), rest=median(eff[hit, 0]),
                       height_mm=model.solve_height(eff[hit]), **board(local),
                       **{k+"_gain":median(eff[hit, 1+t]) for t, k in enumerate(PARAMS)})
            tables["readings"].append(row)
            if not target and (i, j) not in lookup:
                continue
            if runner is None:
                runner = replay(job)
            case = dict(row, epoch=epoch, other_cells=int(peer.sum()), other_m=median(z[peer, 11]),
                        other="|".join(labels[q] for q in np.unique(m[peer])),
                        other_gain=median(eff[peer, 1+model.HEIGHT]))
            compare(runner, (i, ids[good], z[good], eff[good], ptz, hit[good], peer[good]), case)
            tables["challenges"].append(case)
    for v in model.zoom_pairs(d, transfer, labels):
        tables["zoom_pairs"].append(dict(head, **v))
    tables["shots"].append(dict(head, epoch=epoch, exposures=n, stable=int(d["fit"][:, -1].sum()),
                 used=used, board_mm=d["height_mm"].item(), rail_pairs=len(rail), rail_frames=len(rails),
                 area=int(d["checked"].sum()), profiles=len(d["blue"]), required=int(d["required"].sum()),
                 **{name+suffix:np.percentile(p[:, t], pc) for t, name in enumerate(POSE)
                    for pc, suffix in ((0, "_min"), (50, "_mid"), (100, "_max"))}))


def stack(rows):
    length = [len(v[5]) for v in rows]
    frame = np.repeat(np.arange(len(rows)), length)
    programme = np.repeat([v[2]+"|"+v[3].split("/")[0] for v in rows], length)
    _, prog = np.unique(programme, return_inverse=True)
    del programme
    epoch = np.repeat([v[2] for v in rows], length)
    lf = np.repeat([v[4] for v in rows], length)
    fam = np.concatenate([v[5][:, 1] for v in rows])
    eff = np.vstack([v[6] for v in rows])
    return frame, prog, epoch, lf, fam, eff


def coefficients(offsets, centre, key):
    return dict(reference_f=np.exp(centre[key]),
                **{k:offsets[k] for k in model.SURFACE if k in offsets},
                **{k:offsets[key, k] for k in (*PARAMS, "octave") if (key, k) in offsets})


def pooled(rows, tables, labels, targets):
    grouped = defaultdict(list)
    chosen = {}
    for v in rows:
        grouped[v[2]].append(v)
    for scope, cases in [("all", rows), *sorted(grouped.items())]:
        data = stack(cases)
        for name, active in model.VARIANTS.items():
            if scope == "all" and name not in ("joint", "joint_zoom", "layers", "mount_zoom", "mount",
                                               "grounded", "rigid", "rigid_zoom"):
                continue
            offsets, centre, metrics, adjusted = model.fit_common(data, active)
            if scope == "all" and name in ("joint", "joint_zoom", "grounded", "rigid_zoom"):
                chosen[name] = (offsets, centre)
            head = dict(scope=scope, model=name, exposures=len(cases), blocks=len(np.unique(data[1])))
            tables["models"].append(dict(head, **metrics))
            for key in centre:
                tables["parameters"].append(dict(head, installation=key, **coefficients(offsets, centre, key)))
            frame, _, _, _, fam, eff = data
            mats = (fam.astype(int)-4)//2
            for tag, frames in targets.items():
                k = np.flatnonzero([v[3] == tag and v[1] in frames for v in cases])
                if not len(k):
                    continue
                use = np.isin(frame, k)
                for j in np.unique(mats[use & (mats >= 0)]):
                    sel = use & (mats == j)
                    which = by_frame(frame[sel])
                    def centre_px(a):
                        sub = a[sel]
                        return median([np.median(sub[idx]) for idx in which.values()])
                    tables["predictions"].append(dict(head, tag=tag, contour=labels[j], n=len(which),
                                        prior=centre_px(eff[:, 0]), after=centre_px(adjusted)))
    return chosen

def native(jobs, store, labels, tables, chosen):
    """Every variant uses exactly the same retained cells, including the nonlinear replay."""
    current = None
    for index, i, epoch, tag, lf, z, eff, ids in store:
        if current != index:
            current = index
            runner = replay(jobs[index])
            w, _, dest, _ = context(jobs[index])
            d = load_file(dest/"depth.npz")
        ptz = model.project_out(z)[1]
        info = exposure(w, d, i)
        wall = z[:, 1] < 4
        mat = (z[:, 1].astype(int)-4)//2
        choices = {"prior":np.zeros(len(PARAMS))}
        choices.update({k:model.physical(a, b, epoch, lf) for k, (a, b) in chosen.items()})
        for name, delta in choices.items():
            actual, move, angle = runner.evaluate(i, ids, z, delta, ptz, info["fx"])
            predicted = eff[:, 0]-eff[:, 1:]@delta
            require(np.isfinite(actual).all(), "nonfinite depth residual")
            record = dict(info, model=name, epoch=epoch, cells=len(z), wall_cells=int(wall.sum()),
                          wall_rms=np.sqrt(np.mean(actual[wall]**2)), ice_rms=np.sqrt(np.mean(actual[~wall]**2)),
                          rms=np.sqrt(np.mean(actual**2)), wall_max=max(abs(actual[wall])),
                          ice_max=max(abs(actual[~wall])), linear_error=max(abs(predicted-actual)),
                          pitch_after=angle, step=max(abs(move)), height_mm=delta[model.HEIGHT])
            tables["replay"].append(record)
            for j in np.unique(mat[~wall]):
                sel = mat == j
                tables["residuals"].append(dict({k:info[k] for k in (*KEYS, "frame", "pts", "time")},
                          model=name, contour=labels[j], required=int(d["required"][i, j]),
                          n=int(sel.sum()), distance_m=median(z[sel, 11]), signed=median(actual[sel]),
                          absolute=median(abs(actual[sel])), worst=max(abs(actual[sel]))))
    for key, chunk in group(tables["replay"], (*KEYS, "model")).items():
        tables["by_shot"].append(dict(zip((*KEYS, "model"), key), n=len(chunk),
            **{k:median([v[k] for v in chunk]) for k in ("rms", "wall_rms", "ice_rms", "wall_max", "ice_max")},
            worst=max(max(v["wall_max"], v["ice_max"]) for v in chunk),
            p95=np.percentile([v["rms"] for v in chunk], 95), beyond=sum(v["step"] > 20. for v in chunk),
            max_linear=max(v["linear_error"] for v in chunk)))
    for (name,), chunk in group(tables["replay"], ("model",)).items():
        # The same programme/installation, frame, cell weights as fit_common.
        groups = group(chunk, ("programme", "epoch"))
        summary = dict(model=name, n=len(chunk), blocks=len(groups))
        for label, part in (("wall", 1), ("ice", 0), ("all", None)):
            values = []
            for block in groups.values():
                total = 0.
                wt = 0.
                for v in block:
                    w = v["wall_cells"]/v["cells"]
                    weight = 1. if part is None else (w if part else 1.-w)
                    total += weight*v["rms" if part is None else label+"_rms"]**2
                    wt += weight
                values.append([total/len(block), wt/len(block)])
            a, b = np.sum(values, axis=0)
            summary[label+"_rms"] = np.sqrt(a/b)
        tables["native"].append(dict(summary, p95=np.percentile([v["rms"] for v in chunk], 95),
              worst=max(max(v["ice_max"], v["wall_max"]) for v in chunk),
              check_max=max(v["linear_error"] for v in chunk),
              check_p95=np.percentile([v["linear_error"] for v in chunk], 95),
              large_step=sum(v["step"] > 20. for v in chunk)))


def check_shared(jobs, cases, scope, tables):
    if not cases:
        return
    batch = [(v[2], v[5], v[4]) for v in cases]
    for name in ("height", "mount", "layers", "joint", "joint_zoom"):
        bound, moves, offsets, centre = model.shared_worst(batch, model.VARIANTS[name])
        head = dict(scope=scope, model=name, n=len(batch), worst=bound, max_step=abs(moves).max())
        for k in centre:
            tables["shared"].append(dict(head, installation=k, **coefficients(offsets, centre, k)))
        if name != "joint":
            continue
        current = None
        for v, move in zip(cases, moves):
            index, i, epoch, tag, lf, z, eff, ids = v
            if current != index:
                runner = replay(jobs[index])
                current = index
                w, _, dest, _ = context(jobs[index])
                d = load_file(dest/"depth.npz")
            delta = model.physical(offsets, centre, epoch, lf)
            # The minimax PTZ solution replaces the wall-only change.
            ptz = np.zeros((3, 1+len(PARAMS)))
            ptz[:, 0] = move
            actual, _, _ = runner.evaluate(i, ids, z, delta, ptz, d["pose"][i, 4])
            predicted = z[:, 7]-z[:, 8:11]@move-z[:, 13:]@delta
            wall = z[:, 1] < 4
            tables["shared_replay"].append(dict(exposure(w, d, i), scope=scope, model=name,
                   predicted=max(abs(predicted)), actual=max(abs(actual)), error=max(abs(actual-predicted)),
                   wall=max(abs(actual[wall])), ice=max(abs(actual[~wall]))))


def changes(rows):
    """A run ends at every missing exposure, cut, or loss of the paired criterion."""
    for key, series in group(rows, SCOPES).items():
        models = group(series, ("model",))
        ref = {v["frame"]:v for v in models.pop(("prior",))}
        for (name,), cases in models.items():
            require(len(ref) == len(cases) and {v["frame"] for v in cases} == set(ref)
                    and all(v["pts"] == ref[v["frame"]]["pts"] for v in cases), "unpaired replay")
            for side in ("worse", "better"):
                select = []
                for v in cases:
                    a, b = ref[v["frame"]]["absolute"], v["absolute"]
                    if side == "better":
                        a, b = b, a
                    if a <= 2. and b >= 4.:
                        select.append(v)
                if not select:
                    continue
                order = sorted(select, key=lambda v:v["frame"])
                frame = np.array([v["frame"] for v in order])
                for run in np.split(np.arange(len(order)), np.flatnonzero(np.diff(frame) != 1)+1):
                    if len(run) < 6:
                        continue
                    first, mid, last = (order[k] for k in (run[0], run[len(run)//2], run[-1]))
                    yield dict(zip(SCOPES, key), model=name, change=side, n=len(run),
                        start=first["time"], stop=last["time"], first_pts=first["pts"], last_pts=last["pts"],
                        first=first["frame"], last=last["frame"], frame=mid["frame"], pts=mid["pts"],
                        before=median([ref[frame[k]]["absolute"] for k in run]),
                        after=median([order[k]["absolute"] for k in run]))


def run_sites(d, a, spans, labels):
    """Use identical native slot IDs. Keep screen placement visible in any cross-shot comparison."""
    track = d["track"]
    size = len(labels)
    def identity(i, m, slot):
        return (i.astype(np.int64)*size+m.astype(np.int64))*256+slot.astype(np.int64)
    keys = identity(a["frame"], a["material"], a["slot"])
    query = identity(*track[:, :3].T)
    order = np.argsort(keys)
    ids = order[np.searchsorted(keys[order], query)]
    require(np.array_equal(keys[ids], query) and len(np.unique(keys)) == len(keys), "station binding")
    i = track[:, 0].astype(int)
    p = d["pose"][i]
    for v in spans:
        sel = np.flatnonzero((i >= v["first"]) & (i <= v["last"]) & (track[:, 1] == labels.index(v["contour"])))
        for slot, loc in by_frame(track[sel, 2]).items():
            if len(loc) < 3:
                continue
            j = sel[loc]
            yield dict({k:v[k] for k in (*SCOPES, "change", "first", "last", "first_pts", "last_pts")},
                       slot=slot, readings=len(j), x=median(a["uv"][ids[j], 0]), y=median(a["uv"][ids[j], 1]),
                       fx=median(p[j, 4]), pitch=median(p[j, 3]), height_mm=median(p[j, 2]*1000.),
                       rest=median(track[j, 3]))


def compare_runs(jobs, tables, labels):
    spans = [v for v in tables["runs"] if v["model"] == "joint_zoom"]
    per_shot = group(spans, ("programme", "shot"))
    for job in jobs:
        w, src, dest, _ = context(job)
        cases = per_shot.get((w["programme"], w["shot"]))
        if cases:
            for v in run_sites(load_file(dest/"depth.npz"), read_samples(src/"ice.npz"), cases, labels):
                tables["run_sites"].append(dict(v, epoch=installation(w)))
    series = group(tables["run_sites"], ("epoch", "contour", "change", "programme", "shot", "first"))
    for (epoch, label, side, prog, shot, first), a in series.items():
        if side != "worse":
            continue
        left = {v["slot"]:v for v in a}
        for (other, material, direction, name, k, start), b in series.items():
            if (other, material, direction) != (epoch, label, "better") or prog == name:
                continue
            right = {v["slot"]:v for v in b}
            slots = sorted(left.keys() & right.keys())
            if not slots:
                continue
            row = dict(epoch=epoch, contour=label, programme=prog, shot=shot, first=first, other=name,
                       other_shot=k, other_first=start, common=len(slots), slots=" ".join(map(str, slots)))
            for key in ("x", "y", "fx", "pitch", "height_mm", "rest"):
                row[key] = median([left[j][key] for j in slots])
                row["other_"+key] = median([right[j][key] for j in slots])
                row["diff_"+key] = median([right[j][key]-left[j][key] for j in slots])
            tables["run_pairs"].append(row)


def summarise(tables):
    for key, rows in group(tables["zoom_pairs"], SCOPES).items():
        tables["zoom"].append(dict(zip(SCOPES, key), stations=len(rows),
              positive=sum(v["diff_mm"] > 0 for v in rows),
              **{k:median([v[k] for v in rows]) for k in ("low", "high", "low_mm", "high_mm",
                                                         "diff_mm", "mm_octave", "actual_dz_mm")}))
    for key, rows in group(tables["edges"], (*SCOPES, "required", "side", "control")).items():
        paired = [v for v in rows if v["both"]]
        tables["channels"].append(dict(zip((*SCOPES, "required", "side", "control"), key),
             tested=len(rows), luma=sum(v["luma"] for v in rows), chroma=sum(v["chroma"] for v in rows),
             both=len(paired), y_all=median([v["y_px"] for v in rows]), c_all=median([v["c_px"] for v in rows]),
             y_px=median([v["y_px"] for v in paired]), c_px=median([v["c_px"] for v in paired]),
             difference=median([v["difference"] for v in paired]),
             abs_difference=median([abs(v["difference"]) for v in paired])))
    for key, rows in group(tables["readings"], (*SCOPES, "required")).items():
        tables["materials"].append(dict(zip((*SCOPES, "required"), key), n=len(rows),
             with_pairs=sum(v["pairs"] >= 2 for v in rows),
             **{k:median([v.get(k) for v in rows if k not in ("gap", "apparent_mm", "wall_m") or v["pairs"] >= 2])
                for k in ("rest", "range_m", "wall_m", "height_mm", "gap", "apparent_mm", "fx",
                          "z_m", "pitch_deg", "height_gain", "top_gain", "foot_gain", "ice_gain")}))
    for key, rows in group([v for v in tables["challenges"] if v["required"]], SCOPES).items():
        for mode in ("every", "simultaneous"):
            r = [v for v in rows if mode == "every" or v["other_cells"]]
            if not r:
                continue
            tables["targets"].append(dict(zip(SCOPES, key), mode=mode, n=len(r),
                **{k:median([v.get(k) for v in r]) for k in
                     ("height_mm", "other_height_mm", "before", "after", "other_before", "other_after",
                      "wall_before", "wall_after", "check_px", "pitch_shift_deg", "range_m", "other_m",
                      "pure_ptz", "with_height", "with_mount", "with_layers", "with_both")},
                **{k+"_fail":sum(v[k] > 2. for v in r)
                   for k in ("pure_ptz", "with_height", "with_mount", "with_layers", "with_both")}))


def collect(jobs, out):
    config = read(out/"bindings.json")
    src = Path(config["offsets"])
    require(config["manifest"] == digest(src/"manifest.json"), "offset data changed")
    meta, tables, store = {}, defaultdict(list), []
    examples = list(read_rows(src/"examples.csv"))
    labels = config["labels"]
    for index, job in enumerate(jobs):
        w, folder, dest, path = context(job)
        tag = w["programme"]+"/"+w["shot"]
        meta[tag] = dict(baseline=str(path), sha256=digest(path), depth=digest(dest/"depth.npz"))
        require(meta[tag]["depth"] == read(dest/"depth.json")["sha256"], "depth hash")
        collect_shot(job, labels, examples, tables, store, index)
    summarise(tables)
    targets = defaultdict(set)
    for v in tables["challenges"]:
        if v["required"]:
            targets[v["programme"]+"/"+v["shot"]].add(v["frame"])
    chosen = pooled(store, tables, labels, targets)
    native(jobs, store, labels, tables, chosen)
    tables["runs"].extend(changes(tables["residuals"]))
    compare_runs(jobs, tables, labels)
    for tag, frames in targets.items():
        selected = [v for v in store if v[3] == tag and v[1] in frames]
        check_shared(jobs, selected, tag, tables)
    for label in sorted({v["contour"] for v in examples}):
        selected = {(v["programme"]+"/"+v["shot"], int(v["frame"])) for v in examples if v["contour"] == label}
        check_shared(jobs, [v for v in store if (v[3], v[1]) in selected], label, tables)
    stats = {k:sum(v[k] for v in tables["shots"]) for k in
             ("exposures", "stable", "used", "rail_pairs", "rail_frames", "area", "profiles", "required")}
    stats.update(shots=len(jobs), zoom_pairs=len(tables["zoom_pairs"]), zoom_groups=len(tables["zoom"]))
    prev = read(src/"summary.json")
    require(stats["exposures"] == prev["exposures"] and stats["shots"] == prev["shots"] and
            stats["required"] == prev["targets"] and stats["stable"] == prev["stable_wall"], "cohort mismatch")
    for k, rows in tables.items():
        csv_file(out/(k+".csv"), rows)
    save_json(out/"summary.json", stats)
    return tables, stats, meta


def publish(jobs, out):
    from . import ptz_depth_page as page
    from ..session.ptz_segments import signature
    tables, stats, meta = collect(jobs, out)
    page.gallery(jobs, read(out/"bindings.json"), tables, out)
    csv_file(out/"examples.csv", tables["examples"])
    page.write(out, tables, stats)
    files = ["summary.json", "index.html", *(k+".csv" for k in tables),
             *(v[k] for v in tables["examples"] for k in ("image", "source"))]
    save_json(out/"manifest.json", dict(binding=digest(out/"bindings.json"), report_code=digest(Path(__file__)),
              dependencies=signature(model, edges, page), shots=meta, reports={k:digest(out/k) for k in files}))
    print(stats, flush=True)
