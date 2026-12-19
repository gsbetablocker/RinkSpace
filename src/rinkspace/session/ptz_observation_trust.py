"""Bind contradictory image evidence to original scalar rows, separately from admission."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_audit import save_json
from .ptz_experiment import save_arrays


def conflicts(q, a, primary, bottom=None):
    """Only independent observations may attenuate a legacy ice row. Never stack penalties."""
    hits = {}
    for prefix, mask, reason in (
        ("", q["state"] == "stripe" if "state" in q else [], "stripe"),
        ("pair_", q.get("pair_off_centre", []), "flank"),
        ("", bottom["index"][bottom["flag"]] if bottom is not None else [], "rail"),
    ):
        if not len(mask):
            continue
        i = q[prefix + "index"][mask]
        require(
            np.all((i >= 0) & (i < primary))
            and all(np.array_equal(q[prefix + k][mask], a[k][i]) for k in ("row", "frame", "uv"))
            and (prefix or np.array_equal(q["path"][mask], a["path"][i])),
            "unbound original observation",
        )
        for j in i:
            hits.setdefault(int(j), reason)
    ix = np.array(sorted(hits), dtype=int)
    return ix, np.array([hits[i] for i in ix], dtype="U8")


def protection(a, ix, material, fixed):
    # A registered station can be an initial guess. Only explicit locks and
    # finite search radii restrict where the original measurement may move.
    explicit = np.array(
        [
            any(word in str(label).lower() for word in ("confirm", "manual", "user", "frozen", "protected"))
            for label in material
        ],
        dtype=bool,
    )
    return (
        explicit
        | fixed
        | a["fixed"][ix]
        | np.isfinite(a["radius"][ix])
        | a.get("gate_row", np.zeros(len(a["frame"]), bool))[ix]
    )


def prepare(ctx, job, lc, out, cfg, folder, workers):
    from ..review import ptz_material_recheck as mr, ptz_circle_views as cv
    from . import ptz_grazing_fit as gf

    args = gf.setup(ctx, lc, out, cfg)
    items = list(cv.items(ctx, job))
    proof = dict(
        schema="rinkspace.ice-confidence/1",
        recheck=digest(folder / "files.json"),
        profiles=digest(folder.parent / "files.json"),
        response=digest(out / "grazing/response/files.json"),
        fit=digest(args[2] / "replay.json"),
        packets={pg + "/" + k: w.get("packet_sha256", w["source_sha256"]) for pg, k, _, _, w, *_ in items},
    )
    if "paired_cap" in cfg.get("confidence", {}):
        from ..review import ptz_line_native as nt

        masks = read(out / "occlusion/files.json")
        primary_masks = {i[0]: i[4]["mask"] for i in items if i[3]}
        proof.update(
            local=dict(
                version=1,
                rings=cfg["rings"],
                hud=cfg["hud"],
                stripe=cfg["profile"]["cross"]["label"],
                masks=digest(out / "occlusion/files.json"),
                primary={pg: digest(mask) for pg, mask in primary_masks.items()},
            )
        )
    path = out / "grazing/confidence" / hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()[:12]
    path.mkdir(exist_ok=True, parents=True)
    book = path / "files.json"
    if (path / "inputs.json").exists():
        require(read(path / "inputs.json") == proof, "different confidence sources")
    else:
        save_json(path / "inputs.json", proof)
    known = read(book) if book.exists() else {}
    labels = read(folder / "files.json")
    pixels = read(folder.parent / "files.json")

    def one(item):
        name = item[0] + "/" + item[1] + ".npz"
        file = path / name
        require(digest(folder / name) == labels[name]["sha"], "changed ice evidence")
        if name in known:
            require(digest(file) == known[name], "changed confidence ledger")
            return name, known[name]
        q = arrays(folder / name)
        payload = {k: q[k] for k in ("source", "clock", "tb")}
        near = "state" in q and np.any((q["state"] == "unresolved") & (abs(q["rail_gap"]) < 2.0))
        if near or np.any(q.get("pair_off_centre", [])) or ("state" in q and np.any(q["state"] == "stripe")):
            _, c, z, a, _, _ = gf.load_fit(item, *args)
            n = int(z["primary"])
            require(
                np.array_equal(c.pts, q["clock"])
                and np.array_equal(q["tb"], z["tb"])
                and str(q["source"]) == str(z["source"])
                and np.array_equal(q["names"], z["labels"]),
                "wrong confidence clock or source",
            )
            bottom = None
            if near:
                require(digest(folder.parent / name) == pixels[name], "changed colour profiles")
                bottom = mr.bottom_evidence(q, arrays(folder.parent / name), a, n)
            i, reason = conflicts(q, a, n, bottom)
            if "local" in proof and np.any(q.get("pair_off_centre", [])):
                local = mr.local_profiles(nt.work_for(item, out, masks), a, z, q, cfg)
                payload.update({"local_" + k: v for k, v in local.items()})
                old = dict(zip(i, reason))
                for kind in ("flank", "paired"):
                    for j in local["index"][local[kind]]:
                        old.setdefault(j, kind)
                i = np.array(sorted(old), dtype=int)
                reason = np.array([old[j] for j in i], dtype="U8")
            require((z["layers"][a["path"][i]] == "ice").all(), "non-ice conflict")
            w = item[4]
            material = np.full(len(i), "primary")
            fixed = np.zeros(len(i), bool)
            if "packet" in w and len(i):
                require(digest(w["packet"]) == w["packet_sha256"], "changed registration packet")
                with np.load(w["packet"]) as packet:
                    rows = a["row"][i]
                    require(
                        np.array_equal(packet["pts"][rows], c.pts[a["frame"][i]])
                        and np.array_equal(packet["uv"][rows], a["uv"][i]),
                        "wrong registration row",
                    )
                    material = packet["material"][rows]
                    if "station_fixed" in packet:
                        fixed = packet["station_fixed"][rows].astype(bool)
            payload.update(
                index=i,
                reason=reason,
                material=material,
                locked=protection(a, i, material, fixed),
                reviewed=a.get("protected", np.zeros(n, bool))[i],
                label=z["labels"][a["path"][i]],
                weight=z["weight"][i],
                **{h: a[h][i] for h in ("frame", "uv", "row")},
            )
        file.parent.mkdir(exist_ok=True)
        save_arrays(file, **payload)
        return name, digest(file)

    with ThreadPoolExecutor(workers) as pool:
        for name, h in pool.map(one, items):
            if name not in known:
                known[name] = h
                save_json(book, known)
    require(set(known) == set(labels), "incomplete confidence ledger")
    return path


def precision(q, record, policy, *, guard=None, anchor=None):
    """Multipliers are precisions, not standard deviations or residual amplitudes."""
    reasons = ("stripe", "flank", "rail")
    cap = policy.get("paired_cap")
    keys = set(reasons)
    if cap is not None:
        require(guard is not None and anchor is not None and np.isfinite(cap) and cap >= 0, "invalid pair budget")
        keys.add("paired_cap")
    require(set(policy) == keys and all(0.0 < policy[k] <= 1.0 for k in reasons), "invalid confidence")
    require(
        str(q["source"]) == str(record["source"])
        and np.array_equal(q["pts"], record["clock"])
        and np.array_equal(q["tb"], record["tb"]),
        "foreign confidence evidence",
    )
    if "index" not in record or not len(record["index"]):
        return None
    i = record["index"]
    require(
        i.dtype.kind in "iu"
        and i.ndim == 1
        and np.all(i[1:] > i[:-1])
        and i[0] >= 0
        and i[-1] < int(q["primary"])
        and (q["family"][i] == 0).all()
        and np.array_equal(q["frame"][i], record["frame"])
        and np.array_equal(q["weight"][i], record["weight"])
        and (record["weight"] > 0).all()
        and record["locked"].dtype.kind == "b"
        and record["locked"].shape == record["reason"].shape == i.shape
        and np.isin(record["reason"], reasons if cap is None else (*reasons, "paired")).all(),
        "changed confidence address",
    )
    scale = np.ones(len(q["weight"]))
    for key in reasons:
        scale[i[(record["reason"] == key) & ~record["locked"]]] = policy[key]
    if cap is not None and np.any(record["reason"] == "paired"):
        # Budget from this exposure's downweighted flank terms only. Reuse it
        # on the Huber part of verified paired edges, never their motion prior.
        w = record["weight"] ** 2
        e = q["err"][i]
        base = w * huber_weight(e)
        extra = penalty(e, guard)
        before = base + extra + w * anchor
        after = (base + extra * np.minimum(1.0, w) + w * anchor) * scale[i]
        frame = record["frame"]
        free = (record["reason"] == "flank") & (scale[i] < 1)
        eligible = (record["reason"] == "paired") & ~record["locked"]
        released = np.bincount(frame, weights=(before - after) * free)
        supported = np.bincount(frame, weights=base * eligible)
        boost = np.minimum(cap, released / np.maximum(supported, 1.0e-12))
        scale[i[eligible]] += boost[frame[eligible]]
    return scale


def huber_weight(residual, inherited=True):
    return np.minimum(1.0, np.where(inherited, 2.2, 3.5) / np.maximum(abs(residual), 1.0e-5))


def penalty(e, guard):
    return guard * (np.minimum(1.0, abs(e) / 4.0) ** 2 / (1 + (e / 8.0) ** 4))


def contributions(weight, huber, trust, guard, factor):
    """Keep the old density cap on contested rows, including their additive guard."""
    if factor is None:
        return weight * huber, guard, weight * trust
    cap = np.where(factor < 1.0, np.minimum(weight, 1.0), 1.0)
    lower = np.minimum(factor, 1.0)
    return weight * huber * factor, guard * cap * lower, weight * trust * lower


def report(ctx, out, dest, reference):
    """Publish per-row linearized precision and unweighted replay of the original material."""
    from ..review.ptz_report import csv_file
    from ..review import ptz_material_recheck as mr

    inputs = read(dest / "inputs.json")
    policy = inputs["config"]["confidence"]
    root = out / "grazing"
    ledger = root / "confidence" / inputs["confidence"]
    require(digest(ledger / "files.json") == inputs["confidence_digest"], "changed precision manifest")
    config = inputs["config"]
    rows = []
    local = []
    shots = []
    for name, sha in read(ledger / "files.json").items():
        require(digest(ledger / name) == sha, "wrong precision ledger")
        d = arrays(ledger / name)
        pg, shot = name[:-4].split("/")
        with np.load(root / "response" / name) as z:
            q = {k: z[k] for k in ("primary", "frame", "family", "pts", "tb", "weight", "source", "err")}
        factor = precision(q, d, policy, guard=config["profile"]["guard"], anchor=config["fit"]["anchor"])
        n = int(q["primary"])
        with np.load(reference / "replay" / name) as a, np.load(dest / "replay" / name) as b:
            require(
                all(np.array_equal(v["pts"], q["pts"]) and np.array_equal(v["tb"], q["tb"]) for v in (a, b))
                and np.array_equal(a["previous"], b["previous"]),
                "unmatched legacy replay",
            )
            old, new = a["err"][:n], b["err"][:n]
        ice = q["family"][:n] == 0
        changed = np.zeros(n, bool) if factor is None else factor[:n] != 1
        record = dict(programme=pg, shot=shot, primary=n, affected=int(changed.sum()))
        for group, mask in (("affected", changed), ("other_ice", ice & ~changed), ("other", ~changed)):
            for tag, errors in (("reference", old), ("candidate", new)):
                record[group + "_" + tag + "_p95"] = (
                    float(np.percentile(abs(errors[mask]), 95)) if mask.any() else ""
                )
        shots.append(record)
        if factor is None:
            continue
        if "local_index" in d:
            local.extend(mr.local_replay(ctx, out, dest, reference, name, d, factor, config))
        i = d["index"]
        e = q["err"][i]
        weight = q["weight"][i] ** 2
        huber = huber_weight(e)
        guard = penalty(e, config["profile"]["guard"])
        columns = {}
        for tag, scale in (("before", None), ("after", factor[i])):
            raw, extra, hold = contributions(weight, huber, config["fit"]["anchor"], guard, scale)
            require((raw > 0).all() and np.isfinite(raw + extra + hold).all(), "nonpositive original contribution")
            columns.update({tag + "_huber": raw, tag + "_guard": extra, tag + "_anchor": hold})
        for j, at in enumerate(i):
            rows.append(
                dict(
                    programme=pg,
                    shot=shot,
                    pts=q["pts"][d["frame"][j]],
                    tb_num=q["tb"][0],
                    tb_den=q["tb"][1],
                    index=at,
                    row=d["row"][j],
                    x=d["uv"][j, 0],
                    y=d["uv"][j, 1],
                    label=d["label"][j],
                    material=d["material"][j],
                    reason=d["reason"][j],
                    reviewed=int(d["reviewed"][j]),
                    locked=int(d["locked"][j]),
                    nominal=d["weight"][j],
                    factor=factor[at],
                    initial=e[j],
                    **{k: v[j] for k, v in columns.items()},
                    reference_raw=old[at],
                    candidate_raw=new[at],
                )
            )
    csv_file(dest / "weights.csv", rows)
    if local:
        csv_file(dest / "weight_pixels.csv", local)
    csv_file(dest / "weight_shots.csv", shots)
