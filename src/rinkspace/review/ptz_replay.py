"""Paired zero-holdout replay of cold-start and refined camera states."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .ptz_admission import load_camera
from .ptz_audit import save_json
from .ptz_geometry import field, residuals
from .ptz_ice import ring_chord
from .ptz_inputs import digest, require
from .ptz_pixels import model_samples
from .ptz_reconstruction import seed_camera
from .ptz_report import csv_file
from ..session.ptz_experiment import save_arrays
from ..session.ptz_resection import flow_error, shot_flow, slow_sectors


def arrays(path):
    with np.load(path) as d:
        return {k:d[k] for k in d.files}


def packet(w, k):
    from .ptz_short_side import check_binding
    root = w["out"]
    packet_root = w.get("packet_dir", root)
    file = packet_root/(k+("_final_data.npz" if w.get("closed") else "_checked_data.npz"))
    a = arrays(file)
    if "patches_sha256" in a:
        require(str(a["patches_sha256"]) == digest(w["job"].parent/"ptz_ice_patches.json"),
                "changed patch policy")
    if "panels_sha256" in a:
        require(str(a["panels_sha256"]) == digest(root/(k+"_panels.npz")), "changed panel scans")
    if "side_sha256" in a or not w.get("closed"):
        check_binding(w, k, a)
    if "groups_sha256" in a:
        from .ptz_print_groups import check_groups
        check_groups(w, k, a)
    seed = seed_camera(w, k)
    name = w.get("solution", "refined")
    c = load_camera(w, k, seed, name)
    with np.load(root/name/(k+".npz")) as z:
        require(str(z["data_sha256"]) == digest(file), k+" stale camera")
        require(float(z.get("marking_depth_mm", 0.)) == w.get("marking_depth_mm", 0.),
                k+" optical plane mismatch")
    require(np.array_equal(a["pts"], c.pts[a["frame"]]) and str(a["source_sha256"]) == w["source_sha256"]
            and str(a["field_sha256"]) == w["field"] and a["keep"].all() and (a["weight"] > 0.).all(),
            "incomplete packet")
    return a, seed, c


def summary(value):
    v = np.abs(value)
    if not len(v):
        return dict(n=0)
    require(np.isfinite(v).all(), "non-finite residual")
    return dict(n=len(v), median=np.median(v), p95=np.percentile(v, 95), p99=np.percentile(v, 99),
                rms=np.sqrt(np.mean(v*v)), maximum=max(v))


def medians(frame, values, n):
    ordered = np.argsort(frame, kind="stable")
    ix = frame[ordered]
    counts = np.bincount(ix, minlength=n)
    runs = np.split(ordered, np.cumsum(counts)[:-1])
    return np.array([np.median(values[u]) if len(u) else np.nan for u in runs]), counts


def slow_drift(idx, pairs, diff, cadence, dt):
    """Signed disagreement over 100 ms in three image columns, in source pixels.

    A sector can drift while the median across the frame stays small. The
    local medians use adjacent background matches, not long material tracks.
    """
    n = len(cadence)
    speed, sector, support = slow_sectors(idx, pairs, cadence, dt)
    count = np.bincount(idx, minlength=n)
    bias = np.full((n, 3, 2), np.nan)
    for i, stop in enumerate(np.cumsum(count)):
        sl = slice(stop-count[i], stop)
        for col in np.flatnonzero(support[i] >= 8):
            bias[i, col] = np.median(diff[sl][sector[sl] == col], axis=0)
    steps = max(1, round(.1/dt))
    drift = np.full_like(bias, np.nan)
    if n >= steps:
        # Windows never span a cut, an abrupt step or a missing sector.
        windows = np.lib.stride_tricks.sliding_window_view(bias, steps, axis=0)
        drift[:n-steps+1] = windows.sum(axis=-1)
    return dict(slow_p75_speed=speed, slow_bias=bias, slow_support=support,
                slow_drift=drift, slow_steps=steps)


def motion(w, k, c, f):
    idx, pairs, cadence = shot_flow(w, k, c)
    # Independent of the sparse navigation subsampling. Use every surviving
    # forward/backward match in the consensus, including the worst intervals.
    errors, support = [], []
    for i in range(0, len(idx), 40000):
        sl = slice(i, i+40000)
        diff, _, ok = flow_error(f, c, idx[sl], pairs[sl])
        errors.append(diff)
        support.append(ok)
    valid = np.concatenate(support) if support else np.empty(0, bool)
    diff = np.concatenate(errors) if errors else np.empty((0, 2))
    err = np.linalg.norm(diff, axis=1)
    v, n = medians(idx[valid], err[valid], len(c.pts)-1)
    local = slow_drift(idx[valid], pairs[valid], diff[valid], cadence, c.time[1]-c.time[0])
    from .ptz_signals import sector_pulses
    local.update(sector_pulses(idx[valid],pairs[valid],diff[valid],len(c.pts)))
    return dict(flow_frame=idx, flow_valid=valid, flow_err=err, flow_median=v, flow_n=n, cadence=cadence,
                **local)


def spans(k, f, c, data, before, after):
    """Sustained disagreement, including shared biases of both reconstructions."""
    frame, pid = data["frame"], data["path"]
    n = len(c.pts)
    code = pid*n+frame
    order = np.argsort(code)
    keys, start, counts = np.unique(code[order], return_index=True, return_counts=True)
    use = counts >= 3
    keys, start, counts = keys[use], start[use], counts[use]
    both = np.abs(np.column_stack([before, after]))
    med = np.array([np.median(both[order[i:i+m]], axis=0) for i, m in zip(start, counts)]).reshape(-1, 2)
    windows = []
    for signal, mask in [("persistent", med[:, 1] >= 6.),
                         ("regression", (med[:, 0] <= 2.) & (med[:, 1] >= 4.)),
                         ("recovery", (med[:, 0] >= 4.) & (med[:, 1] <= 2.))]:
        ids = np.flatnonzero(mask)
        split = (np.diff(keys[ids]) != 1) | (np.diff(keys[ids]//n) != 0)
        for seq in np.split(ids, np.flatnonzero(split)+1):
            if len(seq) < 6:
                continue
            p = keys[seq[0]]//n
            key = f.keys[p]
            peak = seq[np.argmax(med[seq, 0 if signal == "recovery" else 1])]
            windows.append(dict(shot=k, flag=signal, path=key, name=f.paths[key]["label"], pid=p,
                                first_pts=c.pts[keys[seq[0]] % n], last_pts=c.pts[keys[seq[-1]] % n],
                                peak_pts=c.pts[keys[peak] % n], exposures=len(seq), observations=sum(counts[seq]),
                                before=np.median(med[seq, 0]), after=np.median(med[seq, 1]),
                                worst=np.max(med[seq, 1])))
    return windows


def information(a, clock):
    frame, uv, n = a["frame"], a["uv"], a["normal"]
    # Normalized image translation and dilation conditioning. This diagnostic
    # intentionally does not claim that a full intrinsic solution is observable.
    rows = np.c_[n, np.sum(n*(uv-[959.5, 539.5]), axis=1)/800.]
    h = np.zeros((len(clock), 3, 3))
    jac = rows*a["weight"][:, None]
    np.add.at(h, frame, jac[:, :, None]*jac[:, None, :])
    for j in np.flatnonzero(a["fixed"]):
        r = np.c_[np.eye(2), (uv[j]-[959.5, 539.5])/800.]
        h[frame[j]] += a["weight"][j]**2*(r.T@r)
    d = np.linalg.eigvalsh(h)
    return np.sqrt(np.maximum(0., d[:, 0])/np.maximum(d[:, -1], 1.e-12))


def reproject(f, a, c, z):
    """Recreate the saved residual from world geometry, without moving its station."""
    from .ptz_geometry import batches
    station = z["station"]
    err = np.empty(len(station))
    duv = np.empty((len(station), 2))
    for ii in batches(a):
        key = f.keys[a["path"][ii[0]]]
        xyz, derivative = f.at(key, station[ii])
        p = c.project(f.core, a["frame"][ii], xyz, jac=True)
        require((p["status"] == 0).all(), "failed row projection")
        tangent = np.einsum("nij,nj->ni", p["jacobian_xyz"], derivative)
        normal = np.c_[-tangent[:, 1], tangent[:, 0]]/np.linalg.norm(tangent, axis=1)[:, None]
        duv[ii] = a["uv"][ii]-p["uv"]
        err[ii] = np.where(a["fixed"][ii], np.linalg.norm(duv[ii], axis=1),
                           np.sum(duv[ii]*normal, axis=1))
    require(np.allclose(duv, z["duv"], atol=1.e-7, rtol=0.) and
            np.allclose(err, z["err"], atol=1.e-7, rtol=0.), "saved camera did not reproduce residuals")
    return dict(s=station, duv=duv, err=err)


def check(w, k, *, probe=None):
    """A selection trial uses precisely the replay checks, without publishing it."""
    if probe is None:
        a, seed, c = packet(w, k)
        f = field(w)
    else:
        a, seed, c, f = probe
    m = model_samples(c, f)
    require(not m["invalid"].any() and np.isfinite(m["midpoint_px"][:-1]).all(), "invalid exposure or interval")
    prev = residuals(f, a, seed, guard_print=w.get("closed", False))
    with np.load(w["out"]/w.get("solution", "refined")/(k+".npz")) as z:
        cur = reproject(f, a, c, z)
        history = {}
        if "registered_station" in z:
            from .ptz_inputs import plan
            job, = plan(w["job"], programme=w["scope"]["programme_id"], shot=k)
            require(job["packet_sha256"] == str(z["registered_packet_sha256"]), "changed registered packet")
            with np.load(job["packet"]) as src:
                ticks = src["pts"]
            frame0 = np.searchsorted(c.pts, ticks)
            require(np.isin(ticks, c.pts).all(), "registered clock")
            history = registered_counts(frame0, z["registered_err"], z.get("registered_edge_state"),
                                        len(c.pts))
        links = z["flow_links"] if "flow_links" in z else np.zeros(len(c.pts)-1, int)
        require(links.shape == (len(c.pts)-1,), "background prior clock")
        repeat = residuals(f, a, c, init=z["station"])
        discrepancy = np.abs(cur["err"]-repeat["err"])
        require(np.isfinite(discrepancy).all(), "invalid repeated station")
    require(np.isfinite(cur["err"]).all() and np.isfinite(prev["err"]).all(), k+" replay invalid")
    # Retain the unguarded four-step continuation as a sensitivity test.
    # Headline values always use the actual solved stations.
    dist = np.linalg.norm(cur["duv"], axis=1)
    mv = motion(w, k, c, f)
    if "side_sha256" in a and probe is None:
        from .ptz_short_side import save_review
        save_review(w, k, c, a, cur, mv["flow_median"], w["out"]/w["solution"]/(k+".npz"))
    frame, path = a["frame"], a["path"]
    records = spans(k, f, c, a, prev["err"], cur["err"])
    counts = np.bincount(frame, minlength=len(c.pts))
    groups = np.c_[np.isin(a["family"], [0, 1, 2, 6]), np.isin(a["family"], [3, 4]),
                   a["family"] == 5, a["family"] == 7]
    require(np.all(groups.sum(1) == 1) and counts.sum() == len(frame), "observation accounting")
    layers = np.stack([np.bincount(frame[use], minlength=len(c.pts)) for use in groups.T], axis=1)
    e = abs(cur["err"])
    ids = np.argsort(frame, kind="stable")
    chunks = np.split(ids, np.cumsum(counts)[:-1])
    upper = np.array([np.percentile(e[g], 95) if len(g) else np.nan for g in chunks])
    worst = np.array([g[e[g].argmax()] if len(g) else -1 for g in chunks])
    active = np.where(worst >= 0, path[worst], -1)
    pose = c.pose(f.core, c.time)
    require((pose["status"] == 0).all(), "exposure status")
    rank = information(a, c.pts)
    result = dict(pts=c.pts, count=counts, layers=layers, p95=upper, worst=worst, active=active,
                  ratio=rank, start=prev["err"], final=cur["err"], duv=cur["duv"], distance=dist,
                  station=cur["s"], station_repeat_change=discrepancy, mid=m["midpoint_px"],
                  ptz=m["ptz"], centre=m["centre"], fx=m["fx"], status=m["pose_status"],
                  camera_sha256=digest(w["out"]/w.get("solution", "refined")/(k+".npz")),
                  flow_links=links, **mv, **history)
    if probe is not None:
        return result, cur, records
    if "groups_sha256" in a:
        from .ptz_print_groups import save_review as review_groups
        result.update(review_groups(w, k, c, f, a, cur))
    save_arrays(w["out"]/"review"/(k+".npz"), **result)
    print(k, "replayed", len(c.pts), "intervals", len(mv["flow_median"]), "weak", (rank < .03).sum(),
          "P95", round(np.percentile(e, 95), 2), "flow max", round(np.nanmax(mv["flow_median"]), 2),
          "sustained", sum(v["flag"] == "persistent" for v in records), flush=True)
    return records


def replay(w, args):
    dest = w["out"]/"review"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(check, w, k) for k in ([args.shot] if args.shot else w["shots"])]
        rows = [row for future in jobs for row in future.result()]
    if not args.shot:
        csv_file(dest/"windows.csv", sorted(rows, key=lambda z: -z["exposures"]))


def registered_counts(frame, err, state, n):
    """Keep archive support and its unweighted errors separate from fresh readings."""
    require(len(frame) == len(err) and (state is None or len(state) == len(err)), "archive row count")
    count = np.bincount(frame, minlength=n)
    chunks = np.split(np.abs(err[np.argsort(frame)]), count.cumsum()[:-1])
    p95 = np.array([np.percentile(g, 95) if len(g) else np.nan for g in chunks])
    conflict = np.bincount(frame[state < 0], minlength=n) if state is not None else np.zeros(n, int)
    return dict(registered_count=count, registered_p95=p95, registered_reversed=conflict)


def table_rows(k, mount, f, a, r, tb):
    """One row per native exposure and one per in-shot interval."""
    frames, between = [], []
    trim = np.zeros(len(r["pts"]), int)
    ambiguous = np.zeros_like(trim)
    if "ring_ambiguous" in a:
        ambiguous = np.bincount(a["frame"][a["ring_ambiguous"]], minlength=len(trim))
    patches = np.zeros_like(trim)
    if "patch_ambiguous" in a:
        patches = np.bincount(a["frame"][a["patch_ambiguous"]], minlength=len(trim))
    motif = np.zeros_like(trim)
    if "fixed" in a:
        motif = np.bincount(a["frame"][a["fixed"] & (a["family"] == 5)], minlength=len(r["pts"]))
    if "trim_inferred" in a:
        trim = np.bincount(a["frame"][a["trim_inferred"]], minlength=len(r["pts"]))
    for i, t in enumerate(r["pts"]):
        ice, board, ink, inferred = r["layers"][i]
        shot = dict(shot=k, mount=mount, pts=t, time_num=tb[0], time_den=tb[1], seconds=t*tb[0]/tb[1])
        j = r["worst"][i]
        frames.append(dict(**shot, direct=ice+board+ink-trim[i]-motif[i], ice=ice, board=board, print=ink,
            inferred=inferred, trim_inferred=trim[i], motif=motif[i], ring_ambiguous=ambiguous[i],
            patch_ambiguous=patches[i],
            p95_px=r["p95"][i], weak=int(r["ratio"][i] < .03), ratio=r["ratio"][i],
            peak_px=abs(r["final"][j]) if j >= 0 else None, row=j,
            material=f.paths[f.keys[a["path"][j]]]["label"] if j >= 0 else "",
            x=a["uv"][j, 0] if j >= 0 else None, y=a["uv"][j, 1] if j >= 0 else None,
            pan_rad=r["ptz"][i, 0, 0], tilt_rad=r["ptz"][i, 0, 1], log_f=r["ptz"][i, 0, 2],
            fx_px=r["fx"][i], top_ok=int(r["status"][i, 1] == 0), bottom_ok=int(r["status"][i, 2] == 0)))
        if "registered_count" in r:
            frames[-1].update({key:r[key][i] for key in
                               ("registered_count", "registered_p95", "registered_reversed")})
        if "x_spread" in r:
            frames[-1].update({key:r[key][i] for key in ("x_spread", "x_weak", "x_left", "x_right",
                "x_spread_without_groups", "x_weak_without_groups", "print_hits")})
            frames[-1]["print_peak_x"] = r["print_peak_x"][i] if r["print_hits"][i] else None
        if i+1 < len(r["pts"]):
            nxt = r["pts"][i+1]
            between.append(dict(**shot, next_pts=nxt, midpoint_pts_num=int(t)+int(nxt), midpoint_pts_den=2,
                mid_pan_rad=r["ptz"][i, 3, 0], mid_tilt_rad=r["ptz"][i, 3, 1],
                mid_log_f=r["ptz"][i, 3, 2], model_curvature_px=r["mid"][i],
                model_ok=int(r["status"][i, 3] == 0), flow_n=r["flow_n"][i], flow_median_px=r["flow_median"][i],
                abrupt_image_step=int(r["cadence"][i])))
            if "slow_drift" in r:
                last = i+int(r["slow_steps"])
                between[-1].update(background_p75_px_s=r["slow_p75_speed"][i], prior_pairs=r["flow_links"][i],
                                   drift_end_pts=r["pts"][last] if last < len(r["pts"]) else None)
                for col, side in enumerate(("left", "centre", "right")):
                    dx, dy = r["slow_drift"][i, col]
                    between[-1][side+"_pairs"] = r["slow_support"][i, col]
                    between[-1][side+"_drift_x"] = dx
                    between[-1][side+"_drift_y"] = dy
                    between[-1][side+"_drift_px"] = np.hypot(dx, dy)
    return frames, between


def record(path):
    return dict(path=str(path.resolve()), sha256=digest(path))


def motion_report(w, f, intervals, result):
    """Report local drift and competing raw stroke assignments separately."""
    if not any("drift_end_pts" in row for row in intervals):
        return
    dest = w["out"]/"review"
    windows, peaks, checks = [], [], []
    for row in intervals:
        values = [row.get(side+"_drift_px", np.nan) for side in ("left", "centre", "right")]
        if np.isfinite(values).any():
            peak = np.nanmax(values)
            peaks.append(peak)
            if peak > 1.:
                windows.append(row)
    labels = np.unique([p["label"] for p in f.paths.values()])
    for k in w["shots"]:
        with np.load(w["out"]/(k+"_resolved.npz")) as z:
            if "ink_rechecks" not in z:
                continue
            pts = w["shots"][k]["pts"][w["shots"][k]["live"]]
            for i, group, left, right, old, new, n, m, agree, used in z["ink_rechecks"]:
                checks.append(dict(shot=k, pts=pts[int(i)], label=labels[int(group)],
                                   prior_pts=pts[int(left)], following_pts=pts[int(right)],
                                   initial_dx=old, alternative_dx=new, initial_n=int(n),
                                   alternative_n=int(m), matched_sites=int(agree), replaced=int(used)))
    result["slow_motion"] = dict(peak=summary(peaks), above_one_px=len(windows),
                                   prior_intervals=sum(int(row.get("prior_pairs", 0)>0 and
                                                           row["background_p75_px_s"] <= 200.) for row in intervals),
                                 rechecked=len(checks), replaced=sum(x["replaced"] for x in checks))
    result["moving_prior_intervals"] = sum(int(row.get("prior_pairs", 0)>0 and
                                                row["background_p75_px_s"] > 200.) for row in intervals)
    for name, rows in (("motion_alerts.csv", windows), ("ink_rechecks.csv", checks)):
        if rows:
            csv_file(dest/name, rows)
            result["evidence"][name] = record(dest/name)


def lineage(w, k, a):
    root = w["out"]
    names = ("track", "matches", "seed", "source", "panels", "identity", "ink", "checked_crossings",
             "checked_data", "resolved", "mixed", "final_data")
    hashes = {n:digest(root/(k+"_"+n+".npz")) for n in names}
    if "side_sha256" in a:
        hashes["side"] = digest(root/(k+"_side.npz"))
        require(hashes["side"] == str(a["side_sha256"]), "stale side data")
    def verify(name, **bindings):
        with np.load(root/(k+"_"+name+".npz")) as z:
            for key, val in bindings.items():
                require(str(z[key+"_sha256"]) == val, (k, name, key))
    mask = digest(w["mask"])
    verify("track", source=w["source_sha256"], mask=mask)
    verify("matches", track=hashes["track"], bank=digest(root/"references"/"index.json"))
    verify("seed", matches=hashes["matches"], config=w["config_sha256"])
    verify("source", seed=hashes["seed"], mask=mask, field=w["field"], source=w["source_sha256"])
    if "side" in hashes:
        verify("side", profiles=hashes["source"], source=w["source_sha256"], policy=w["short_side"]["sha256"])
        verify("checked_data", side=hashes["side"])
    verify("identity", profiles=hashes["source"], panel=hashes["panels"], camera=digest(root/"bundle"/(k+".npz")))
    verify("ink", profiles=hashes["source"])
    verify("resolved", data=hashes["checked_data"], camera=digest(root/"refined"/(k+".npz")))
    verify("mixed", data=hashes["checked_data"])
    verify("final_data", profiles=hashes["source"], mixture=hashes["mixed"], resolution=hashes["resolved"])
    grouped = np.zeros(len(a["frame"]), bool)
    if "groups_sha256" in a:
        from .ptz_print_groups import check_groups
        grouped = check_groups(w, k, a)
        hashes["groups"] = str(a["groups_sha256"])
        verify("final_data", groups=hashes["groups"])
    from .ptz_ice import extra_rows, check_columns
    grazing, flanks = [extra_rows(w, k, a, name) for name in ("grazing", "flanks")]
    columns = check_columns(w, k, field(w), a)
    extra_ice = grazing | flanks | columns
    broad = np.zeros(len(a["frame"]), bool)
    if "panels_sha256" in a:
        from .ptz_admission import panel_points
        verify("final_data", panels=hashes["panels"])
        broad = a["broad_panel"]
        points = panel_points(w, field(w), k, seed_camera(w, k), broad=True)
        require(all(np.array_equal(a[key][broad], val) for key, val in points.items() if key != "panel")
                and not a["fixed"][broad].any() and not np.intersect1d(
                    a["profile_index"][broad], a["profile_index"][~broad]).size, "changed broad panel")
    for name in ("grazing", "flanks", "columns"):
        if name+"_sha256" in a:
            hashes[name] = str(a[name+"_sha256"])
    with np.load(root/(k+"_resolved.npz")) as audit, np.load(root/(k+"_mixed.npz")) as exceptions:
        require(np.array_equal(audit["ink_sha256"], [digest(root/(h+"_ink.npz")) for h in w["shots"]]),
                "incompatible cross-shot polarity reference")
        live = audit["decision"] == 0
        live[exceptions["rows"]] = False
        n = live.sum()
        require(np.array_equal(np.flatnonzero(live), a["parent"][:n]) and (a["parent"][n:] == -1).all()
                and np.array_equal(a["profile_index"][~(grouped | extra_ice | broad)][n:], audit["new_profile_index"]),
                "lost or held out rows")
        info = dict(before_resolution=len(live), decision_counts=np.bincount(audit["decision"], minlength=8).tolist(),
                    mixed=len(exceptions["rows"]), added=len(a["frame"])-n, remeasured=live[audit["updated"]].sum())
    with np.load(root/(k+"_source.npz")) as z:
        info.update(profile_counts=z["counts"].sum(axis=0).tolist(), missing_mask=z["mask_missing"].sum())
        if "bracket_masks" in z:
            info["bracket_mask_pts"] = z["clock"][z["bracket_masks"][:, 0].astype(int)].tolist()
    info["fixed_motifs"] = int(((a["family"] == 5) & a["fixed"]).sum())
    info["grazing_stripes"] = int(grazing.sum())
    info["source_columns"] = int(columns.sum())
    info["ring_flanks"] = int(flanks.sum())
    info["print_groups"] = int(grouped.sum())
    info["broad_panels"] = int(broad.sum())
    info["patch_ambiguous"] = 0
    if "patches_sha256" in a:
        from .ptz_ice import patch_lines
        hashes["patches"] = digest(w["job"].parent/"ptz_ice_patches.json")
        verify("final_data", patches=hashes["patches"])
        cam = load_camera(w, k, seed_camera(w, k), "refined")
        with np.load(root/(k+"_checked_crossings.npz")) as arms, np.load(root/(k+"_checked_data.npz")) as original:
            patch = patch_lines(w, k, cam, original, arms["rows"], arms["offsets"])
        require(patch is not None and np.array_equal(a["patch_ambiguous"][:n], patch[0][live])
                and not a["patch_ambiguous"][n:].any(), "changed ice patch measurements")
        info["patch_ambiguous"] = int(a["patch_ambiguous"].sum())
    if "side" in hashes:
        info["trim_inferred"] = int(a["trim_inferred"].sum())
        require(not np.any(a["trim_inferred"] & (a["family"] != 3)), "trim material")
    with np.load(root/(k+"_seed.npz")) as z:
        info.update(context=len(z["pts"])-z["live"].sum(), anchors=len(z["anchors"]))
        info["mount_reference"] = (str(z["mount_reference"]) if "mount_reference" in z
                                   else w["spec"]["mount_seed"])
        if "rejected_anchors" in z:
            info["rejected_localization_pts"] = z["pts"][z["rejected_anchors"]].tolist()
    with np.load(root/(k+"_source.npz")) as z:
        if "extended" in z:
            ids = a["profile_index"]
            info["long_profiles"] = int(z["extended"][ids[ids >= 0]].sum())
    return dict(**info, files=hashes)


def archive_packet(root, k, f, a, r, *, optical_z=0.):
    """Interchange with ptz_inputs.rows, keeping the raw station and its solved counterpart."""
    dest = root/(k+".npz")
    tmp = dest.with_suffix(".partial")
    keys = np.asarray(f.keys)
    labels = np.array([f.paths[key]["label"] for key in f.keys])
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, path=keys[a["path"]], material=labels[a["path"]],
            optical_z=optical_z,
            geometry_sha256=a["field_sha256"], source_sha256=a["source_sha256"], eligible=a["keep"],
            station_fixed=a["fixed"], solved_station=r["station"], weight=a["weight"],
            **{key:a[key] for key in ("depth_bin", "trim_inferred", "side_sha256", "groups_sha256",
                                      "patch_ambiguous", "patches_sha256", "broad_panel", "panels_sha256",
                                      "ring_ambiguous", "grazing_sha256", "flanks_sha256", "columns_sha256") if key in a},
            **{name:a[name] for name in ("pts", "uv", "station", "radius", "family", "normal",
                                         "group", "crossing", "profile_index", "parent")})
    tmp.replace(dest)
    return record(dest)


def crossing_rows(k, f, a, r, c, scale):
    """Map the two-axis intersections to ice coordinates at their own exposure."""
    from .ptz_geometry import on_ice
    rows = np.flatnonzero(a["family"] == 7)
    if not len(rows):
        return []
    xy, _ = on_ice(f.core, c, a["frame"][rows], a["uv"][rows], plane=f.marking_plane)
    out = []
    for j, point in zip(rows, xy):
        p, other = f.keys[a["path"][j]], f.keys[a["crossing"][j]]
        world = f.exact(p, r["station"][j:j+1])[0, :2]
        err = (point-world)*scale*100.
        out.append(dict(shot=k, pts=a["pts"][j], row=j, first=f.paths[p]["label"],
            second=f.paths[other]["label"], inferred_u=a["uv"][j,0], inferred_v=a["uv"][j,1],
            dx_cm=err[0], dy_cm=err[1], distance_cm=np.linalg.norm(err), distance_px=r["distance"][j]))
    return out


def line_overlaps(w, k, f, c, a, r):
    """Repeat the material check after fitting, including the retained thin lines."""
    from .ptz_ice import line_chords
    records = []
    marked = a.get("ring_ambiguous", np.zeros(len(a["frame"]), bool))
    with np.load(w["out"]/(k+"_source.npz")) as z:
        for name, ii, count, width, ratio, conflict in line_chords(f, c, a, z["stats"]):
            for j, i in enumerate(ii):
                records.append(dict(shot=k, pts=a["pts"][i], row=i, profile=a["profile_index"][i],
                                    ring=name, line=f.paths[f.keys[a["path"][i]]]["label"],
                                    width_px=width[j], inside=count[j], x=a["uv"][i, 0], y=a["uv"][i, 1],
                                    error_px=r["final"][i], width_to_band=ratio[j],
                                    ambiguous_after=int(conflict[j]), reduced_in_fit=int(marked[i])))
    return records


def grazing_records(w, k, f, a, r):
    """Keep the actual local ground scale separate from the image residual."""
    from .ptz_ice import GRAZING_BASE, PROFILE_RANGE
    if "grazing_sha256" not in a:
        return []
    with np.load(w["out"]/(k+"_grazing.npz")) as z:
        index = z["selected"]
        raw = z["raw"][index]
    rows = np.flatnonzero((a["profile_index"] <= -GRAZING_BASE)
                          & (a["profile_index"] > -GRAZING_BASE-PROFILE_RANGE) & (a["family"] == 0))
    require(np.array_equal(-a["profile_index"][rows]-GRAZING_BASE, index), "stripe family")
    return [dict(shot=k, pts=a["pts"][i], row=i, line=f.paths[f.keys[a["path"][i]]]["label"],
                 x=a["uv"][i,0], y=a["uv"][i,1], contrast=q[10], width_px=q[9], hue=q[13],
                 cm_per_px_at_read=100*q[6], weight=a["weight"][i], error_px=r["final"][i])
            for i,q in zip(rows,raw)]


def fixed_ice_records(job, scene, c, packet, z, a):
    from .ptz_geometry import on_ice
    from .ptz_ice import GRAZING_BASE
    idx = z.get("registered_ground_rows", np.empty(0, int))
    if not len(idx):
        return []
    frame, uv = packet["frame"][idx], packet["uv"][idx]
    xy, inv = on_ice(scene.core, c, frame, uv)
    scale = 100.*job["metres"]
    support = (a["profile_index"] <= -GRAZING_BASE) & (a["family"] == 0)
    counts = np.bincount(a["frame"][support], minlength=len(c.pts))
    values = []
    for h, i in enumerate(idx):
        key = scene.keys[packet["path"][i]]
        require(packet["fixed"][i] and scene.paths[key]["layer"] == "ice", "registered fixed ice")
        target = scene.exact(key, np.array([packet["station"][i]]))[0,:2]
        delta = (xy[h]-target)*scale
        gain = np.linalg.norm(inv[h], 2)*scale if np.isfinite(inv[h]).all() else np.nan
        values.append(dict(shot=job["shot"], pts=c.pts[frame[h]], row=i, path=key,
                           x=uv[h,0], y=uv[h,1], target_x_m=target[0]*job["metres"],
                           target_y_m=target[1]*job["metres"], cm_per_px_max=gain,
                           dx_cm=delta[0], dy_cm=delta[1], distance_cm=np.linalg.norm(delta),
                           frame_grazing_count=counts[frame[h]]))
    return values


def registered_replay(job, c, a, z, ground=None):
    """Reproduce the additional source rows on their own frozen print edition."""
    from .ptz_geometry import rows
    require(job["packet_sha256"] == str(z["registered_packet_sha256"]) and
            job["registration_sha256"] == str(z["registered_registration_sha256"]) and
            job["source_sha256"] == str(a["source_sha256"]), "changed registered observations")
    scene = field(job)
    packet0 = rows(job["packet"], job, job["roles"], scene, c.pts)
    r = {h:z["registered_"+h] for h in ("station", "err", "duv", "weight")}
    require(packet0["keep"].all() and (packet0["path"] >= 0).all() and
            len(packet0["frame"]) == len(r["weight"]) and np.isfinite(r["weight"]).all() and
            (r["weight"] > 0).all(), "registered replay coverage")
    reproject(scene, packet0, c, r)
    if ground is not None:
        ground.extend(fixed_ice_records(job, scene, c, packet0, z, a))
    coverage = np.bincount(packet0["frame"], minlength=len(c.pts))
    primary = np.bincount(a["frame"], minlength=len(c.pts))
    return dict(packet=dict(path=job["packet"], sha256=job["packet_sha256"]),
                registration=dict(path=job["registration"], sha256=job["registration_sha256"]),
                geometry_sha256=job["field"], residual=summary(r["err"]),
                reversed_rows=int(np.sum(z.get("registered_edge_state", np.empty(0)) < 0)),
                ambiguous_lines=int(np.sum(z.get("registered_ring_ambiguous", ()))),
                ground_rows=len(z.get("registered_ground_rows", ())),
                fixed_rows=packet0["fixed"].sum(), missing_exposures=(coverage == 0).sum(),
                combined_missing_exposures=((primary+coverage) == 0).sum())


def report(w, args):
    from .ptz_inputs import checked, read
    require(not args.shot, "report all shared mounts together")
    root = w["out"]
    dest = root/"review"
    archive = root/"export"
    archive.mkdir(exist_ok=True)
    f = field(w)
    view = read(root/"references"/"index.json")
    require(view["job_sha256"] == digest(w["job"]), "reference job changed")
    frames, intervals, shots, rigs = [], [], {}, {}
    measurements, bindings, sources, crossings = [], {}, {}, []
    from .ptz_ice import flank_records, paired_flanks
    prior, registered, overlaps, flanks = {}, {}, [], []
    grazing, ground = [], []
    with np.load(checked(w["geometry"]["snapshot"])) as z:
        params = dict(scene_values=z["scene_values"], scene_values_sha256=w["field"],
                      marking_depth_mm=w.get("marking_depth_mm", 0.), metres_per_unit=w["metres"],
                      geometry_sha256=w["field"], source_sha256=w["source_sha256"],
                      layout_revision=w["geometry"]["layout_revision"], native_time_base=w["tb"],
                      time_base_num=w["tb"][0], time_base_den=w["tb"][1], shot_ids=list(w["shots"]))
    for k, shot in w["shots"].items():
        a, seed, c = packet(w, k)
        r = arrays(dest/(k+".npz"))
        require(str(r["camera_sha256"]) == digest(root/w["solution"]/(k+".npz")) and
                np.array_equal(c.pts, r["pts"]) and len(r["final"]) == len(a["frame"]), k+" stale replay")
        mount = shot["mount"]
        require(np.array_equal(rigs.setdefault(mount, c.rig), c.rig), k+" split installation")
        data = dict(pts=c.pts, times=c.time, rig_id=mount, rig=c.rig, controls=c.ctrl, first=c.first, dt=c.dt)
        params.update({k+"_"+name:v for name, v in data.items()})
        rows, pairs = table_rows(k, mount, f, a, r, w["tb"])
        frames.extend(rows)
        intervals.extend(pairs)
        crossings.extend(crossing_rows(k, f, a, r, c, w["metres"]))
        sources[k] = lineage(w, k, a)
        sources[k]["ambiguous_lines"] = int(np.sum(a.get("ring_ambiguous", ())))
        overlaps.extend(line_overlaps(w, k, f, c, a, r))
        flanks.extend(flank_records(w, k, f, c, a))
        grazing.extend(grazing_records(w, k, f, a, r))
        file = root/w["solution"]/(k+".npz")
        with np.load(file) as z:
            if "motion_decision" in z:
                before, trial = z["original_flow"], z["trial_flow"]
                accepted = str(z["motion_decision"]) == "apply"
                require(np.allclose(r["flow_median"], trial if accepted else before,
                                    equal_nan=True, atol=1.e-7, rtol=0.), k+" changed motion")
                sources[k]["motion"] = dict(decision=str(z["motion_decision"]),
                    original=summary(before[np.isfinite(before)]), trial=summary(trial[np.isfinite(trial)]),
                    pairs=int(z["motion_pairs"].sum()), jumps=int(z["motion_jumps"].sum()),
                    rechecked_intervals=len(z.get("recheck_indices", ())),
                    track_sha256=str(z["motion_track_sha256"]))
            if "head_mode" in z:
                sources[k].update(head_mode=str(z["head_mode"]), stripe_pairs=int(z["stripe_pairs"]))
            if "registered_station" in z:
                if not prior:
                    from .ptz_inputs import plan
                    prior = {item["shot"]:item for item in plan(w["job"], programme=w["scope"]["programme_id"])}
                registered[k] = registered_replay(prior[k], c, a, z, ground)
                registered[k]["solution"] = record(file)
        bindings[k] = archive_packet(archive, k, f, a, r,
                                     optical_z=-w.get("marking_depth_mm", 0.)*.001/w["metres"])
        measurements.append({name:r[name] for name in ("start", "final", "distance", "station_repeat_change")})
        measurements[-1]["family"] = a["family"]
        measurements[-1]["trim"] = a.get("trim_inferred", np.zeros(len(a["family"]), bool))
        measurements[-1]["motif"] = a["fixed"] & (a["family"] == 5)
        direct = np.bincount(a["frame"][(a["family"] != 7) & ~measurements[-1]["trim"]
                                        & ~measurements[-1]["motif"]], minlength=len(c.pts))
        peak = np.argmax(abs(r["final"]))
        pid = f.keys[a["path"][peak]]
        shots[k] = dict(mount=mount, exposures=len(rows), first_pts=c.pts[0], last_pts=c.pts[-1],
            intervals=len(pairs), counts=r["layers"].sum(axis=0).tolist(), weak=(r["ratio"] < .03).sum(),
            no_ice=(r["layers"][:, 0] == 0).sum(), no_direct=(direct == 0).sum(),
            start=summary(r["start"]), final=summary(r["final"]), distance=summary(r["distance"]),
            peak=dict(pts=a["pts"][peak], path=pid, material=f.paths[pid]["label"], row=peak,
                      xy=a["uv"][peak].tolist(), duv=r["duv"][peak].tolist()),
            flow_matches=r["flow_n"].sum(), failed_flow=(~r["flow_valid"]).sum(),
            camera_sha256=str(r["camera_sha256"]), replay_sha256=digest(dest/(k+".npz")))
        print("checked", k, len(rows), len(a["frame"]), flush=True)
    csv_file(dest/"exposures.csv", frames)
    csv_file(dest/"intervals.csv", intervals)
    all_data = {key:np.concatenate([d[key] for d in measurements]) for key in measurements[0]}
    fam = all_data["family"]
    metrics = {}
    for label, codes in [("all", range(8)), ("direct", range(7)), ("ice", [0,1,2,6]),
                         ("board", [3,4]), ("print", [5]), ("inferred", [7]),
                         ("trim_inferred", [3]), ("motif", [5])]:
        ok = np.isin(fam, list(codes))
        if label == "direct":
            ok &= ~(all_data["trim"] | all_data["motif"])
        elif label == "trim_inferred":
            ok &= all_data["trim"]
        elif label == "motif":
            ok &= all_data["motif"]
        metrics[label] = {key:summary(all_data[key][ok]) for key in ("start", "final", "distance")}
        metrics[label]["above_10px"] = (abs(all_data["final"][ok]) > 10.).sum()
    flow = np.array([v["flow_median_px"] for v in intervals])
    camera = archive/"camera.npz"
    with camera.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, **params)
    camera.with_suffix(".partial").replace(camera)
    result = dict(source_sha256=w["source_sha256"], geometry_sha256=w["field"], config_sha256=w["config_sha256"],
                  marking_depth_mm=w.get("marking_depth_mm", 0.),
                  scope_sha256=w["scope_sha256"], time_base=w["tb"], exposures=len(frames), intervals=len(intervals),
                  mounts=sorted(rigs), held_out=0, metrics=metrics, weak=sum(v["weak"] for v in frames),
                  flow=summary(flow[np.isfinite(flow)]), no_flow=(~np.isfinite(flow)).sum(), flow_above_2=(flow>2).sum(),
                  midpoint=summary([v["model_curvature_px"] for v in intervals]),
                  unguarded_station_change_above_001=(all_data["station_repeat_change"]>.01).sum(),
                  source_view_count=sum(v["count"] for v in view["views"]), asset_substitutes=f.replacements,
                  shots=shots, lineage=sources, camera=record(camera), observations_by_shot=bindings,
                  evidence={n:record(dest/n) for n in ("exposures.csv", "intervals.csv", "windows.csv")})
    if registered:
        require(list(registered) == list(w["shots"]), "partial registered replay")
        result["registered_observations"] = registered
    motion_report(w, f, intervals, result)
    for name, lines in (("grazing.csv", grazing), ("fixed_ice.csv", ground),
                        ("flank_pairs.csv", paired_flanks(flanks))):
        if lines:
            csv_file(dest/name, lines)
            result["evidence"][name] = record(dest/name)
    if flanks:
        csv_file(dest/"flanks.csv", flanks)
        result["evidence"]["flanks.csv"] = record(dest/"flanks.csv")
        result["flank_residual_px"] = summary([r["dx_px"] for r in flanks if r["used"]])
    if overlaps:
        csv_file(dest/"line_ring_overlap.csv", overlaps)
        result["evidence"]["line_ring_overlap.csv"] = record(dest/"line_ring_overlap.csv")
        result["line_ring_overlaps"] = len(overlaps)
        result["ambiguous_after"] = sum(r["ambiguous_after"] for r in overlaps)
        result["new_ambiguous_after"] = sum(r["ambiguous_after"] and not r["reduced_in_fit"] for r in overlaps)
    if crossings:
        csv_file(dest/"crossings.csv", crossings)
        result["evidence"]["crossings.csv"] = record(dest/"crossings.csv")
        distances = np.array([v["distance_cm"] for v in crossings])
        result["inferred_ice_cm"] = summary(distances[np.isfinite(distances)])
        result["invalid_ice_intersections"] = (~np.isfinite(distances)).sum()
    movie = dest/"projection.json"
    if movie.exists() and read(movie)["cameras"] == {k:v["camera_sha256"] for k, v in shots.items()}:
        require(read(movie)["sha256"] == digest(dest/"projection.mp4"), "movie changed")
        result["projection"] = record(movie)
    from .ptz_short_side import summarize
    summarize(w, result)
    from .ptz_print_groups import summarize as summarize_groups
    summarize_groups(w, result)
    from .ptz_reconstruction import gallery
    gallery(w, result)
    result["evidence"]["gallery"] = record(dest/"index.html")
    save_json(dest/"summary.json", result)
    print("paired measurements", metrics["all"], flush=True)
