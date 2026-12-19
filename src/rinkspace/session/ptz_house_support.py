"""Account for correlated ice profiles and test whether grazing tips can anchor a shared position."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d

from ..review import ptz_house_anchors as anchors, ptz_house_edges as edges, ptz_house_print as paint
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from . import ptz_house_fit as house, ptz_house_local as local, ptz_opening_fit as opening


def peaks(data, first, last):
    """Signed maximum with quadratic interpolation. Index 16 is the original measurement."""
    j = data[..., first:last].argmax(-1)+first
    a, b, c = np.take_along_axis(data, j[..., None]+[-1, 0, 1], axis=-1).transpose(2, 0, 1)
    sub = np.clip(.5*(c-a)/np.maximum(2*b-a-c, 1.e-6), -.5, .5)
    return j-16+sub, b


def verify(image, boxes, uv, normal, polarity):
    """Read three parallel native profiles. A stripe requires two flanks, a ring one signed edge."""
    if not len(uv) or boxes is None:
        return np.zeros((len(uv), 4))
    t = normal[:, ::-1]*[-1., 1.]
    h = 17.*abs(normal)+4.*abs(t)
    clear = (~edges.footprint(uv, h, boxes) & (uv-h >= 0.).all(1) &
             (uv+h < np.array(image.shape[::-1])-1.).all(1))
    xy = uv[:, None, None]+np.array([-3., 0., 3.])[None, :, None, None]*t[:, None, None]
    xy = xy+np.arange(-16, 17)[None, None, :, None]*normal[:, None, None]
    src = cv2.remap(image, xy.reshape(-1, 33, 2).astype(np.float32), None, cv2.INTER_LINEAR)
    p = src.reshape(len(uv), 3, 33).astype(float)
    grad = gaussian_filter1d(p, 1.35, axis=2, order=1)
    left, down = peaks(-grad, 4, 16)
    right, up = peaks(grad, 17, 29)
    edge, slope = peaks(grad*polarity[:, None, None], 11, 22)
    stripe = polarity[:, None] == 0
    loc = np.where(stripe, (left+right)*.5, edge)
    amp = np.where(stripe, np.minimum(down, up), slope)
    dip = np.minimum(p[:, :, :4].mean(2), p[:, :, -4:].mean(2))-p[:, :, 15:18].mean(2)
    valid = (abs(loc) <= 3.) & np.where(stripe, (amp >= .65) & (dip >= 4.) & (right-left < 23.),
                                        amp >= 1.4)
    center = np.median(loc, axis=1)
    ok = clear & valid[:, 1] & ((valid & (abs(loc-center[:, None]) <= 1.5)).sum(1) >= 2)
    return np.c_[clear, ok, center, np.median(amp, axis=1)]


def profiles(v, g, c, caps):
    """Revisit all pre-screened end exposures, including failures of the two-tip tests."""
    idx = caps["idx"]
    a = anchors.surrounding(v, g, c, idx, caps["base"])
    paths = list(g.paths.values())
    active = ~(a["target"] | a["inferred"] | a["archive"] | a["region"]) & (a["family"] == "ice")
    eligible = np.array([p["kind"] == 0 or (p["kind"] == 1 and
                         p["label"].partition(":")[2] in ("outer", "middle")) for p in paths])
    ii = np.flatnonzero(active & eligible[a["path"]] & (np.linalg.norm(a["normal"], axis=1) > .99))
    data = {k:value[ii] for k, value in a.items()}
    n = len(ii)
    ring = np.array([p["kind"] == 1 for p in paths])[data["path"]]
    sign = np.zeros(n)
    if ring.any():
        center = np.array([paths[i]["parameters"][:3] for i in data["path"][ring]])
        proj = c.project(g.core, data["frame"][ring], center)
        require(not proj["status"].any(), "cannot orient nearby ice arcs")
        inward = np.sum(data["normal"][ring]*(proj["uv"]-data["base"][ring]), axis=1)
        sign[ring] = np.sign(inward)*[1. if paths[i]["label"].endswith(":middle") else -1.
                                     for i in data["path"][ring]]
        require((sign[ring] != 0.).all(), "undefined ring normal")
    signal = np.zeros((n, 4))
    seen = []
    for j, image, boxes in local.native(v, c, idx):
        take = data["frame"] == j
        signal[take] = verify(image, boxes, data["uv"][take], data["normal"][take], sign[take])
        seen.append(j)
    require(np.array_equal(seen, idx), "incomplete native support replay")
    return dict(data, signal=signal, ring=ring)


def correlation(y, weight, group, verified, scale):
    """Eliminate a signed path error with finite variance, preserving all raw rows.

    A line has a shared position error. A circle has a shared radial error whose
    projected normal response varies around the arc. Opposite arcs retain their
    differential information. The same pixels are never added a second time.
    """
    w = weight*np.where(verified, 1., .25)
    z = w*scale
    total = np.bincount(group, weights=z*scale)
    prior = 1./2.**2
    offset = np.bincount(group, weights=z*y)/(prior+total)
    U = sparse.csr_matrix((z/np.sqrt(prior+total[group]), (group, np.arange(len(y)))),
                          shape=(len(total), len(y)))
    return w, U, offset


def adjust_ice(v, g, c, B, block, data):
    """Replace only the selected part of the original robust anchor normal."""
    frame, pid = data["frame"], data["path"]
    if not len(frame):
        return block
    mask = data["ring"]
    keys = np.stack([frame, pid], axis=-1)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    uv, t, ctrl, _, jac = house.response(c, g, frame, data["xyz"], np.zeros(len(frame), bool), v.w["metres"])
    require(np.allclose(uv, data["base"], atol=1.e-6, rtol=0.), "inconsistent anchor projection")
    normal = data["normal"]
    ptz = np.einsum("ij,ijk->ik", normal, ctrl)
    J = house.local_design(c, t, ptz, B)
    y = np.sum(normal*(data["uv"]-uv), axis=1)
    weight = data["weight"]**2/np.hypot(1., y*data["weight"]/2.)
    scale = np.ones(len(frame))
    if mask.any():
        paths = list(g.paths.values())
        par = np.array([paths[i]["parameters"][:4] for i in pid[mask]])
        radius = (data["xyz"][mask]-par[:, :3])/par[:, 3:4]
        scale[mask] = np.einsum("ni,nij,nj->n", normal[mask], jac[mask], radius)
        rms = np.sqrt(np.bincount(group, weights=scale**2)/np.bincount(group))
        scale /= np.maximum(rms[group], 1.e-6)
    w, U, bias = correlation(y, weight, group, data["signal"][:, 1] > 0, scale)
    WJ = J.T.multiply(w-weight).tocsr()
    L = U@J
    H, grad = list(block["H"]), block["g"].copy()
    H[0] = H[0]+sparse.block_diag((WJ@J-L.T@L, sparse.csr_matrix((7, 7))), format="csr")
    grad[0, :J.shape[1]] -= WJ@y-L.T@(U@y)
    data.update(scale=scale, offset=bias[group]*scale, weight_ratio=w/weight)
    return dict(block, H=H, g=grad)


def reliable(records, checks, pairs, programmes):
    """Use only support, sampling stability and image matches. Never use a trial's sign or score."""
    reasons = {}
    nearby, across = defaultdict(set), defaultdict(set)
    for key, row in records.items():
        a = checks[key]
        require(int(a["pts"]) == int(row["pts"]), "different support clock")
        tol = float(row["tol"])
        if not int(row["use"]):
            reason = "old_failed"
        elif not int(row["full"]):
            reason = "partial"
        elif int(a["methods"]) != 6 or not (float(row["span"]) <= 1.5*tol):
            reason = "profiles"
        elif (int(a["transverse"]) < 2 or not a["gain"] or not (float(a["gain"]) <= 2*tol)):
            reason = "camera"
        else:
            reason = "unconfirmed"
        reasons[key] = reason
    for row in pairs:
        a = row["first"], int(row["frame_a"])
        b = row["second"], int(row["frame_b"])
        require(int(records[a]["pts"]) == int(row["pts_a"]) and
                int(records[b]["pts"]) == int(row["pts_b"]), "different paired clock")
        if (reasons[a] != "unconfirmed" or reasons[b] != "unconfirmed" or not int(row["rigid3"])
                or abs(float(row["raw_cm"])-float(row["methods_prediction"])) > 3.):
            continue
        if a[0] == b[0] and 2 <= abs(b[1]-a[1]) <= 8:
            nearby[a].add(b)
            nearby[b].add(a)
        if programmes[a[0]] != programmes[b[0]]:
            across[a].add(b)
            across[b].add(a)
    labels = {}
    for key, reason in reasons.items():
        if len(nearby[key]) >= 3:
            reason = "shared" if len(across[key]) >= 3 else "relative"
        labels[key] = dict(name=key[0], frame=key[1], pts=int(records[key]["pts"]), reason=reason,
                           local_matches=len(nearby[key]), cross_matches=len(across[key]))
    return labels


def horizontal_filter(frame, rx, sigma, reasons):
    """Whiten local measurements with an unknown common fractional displacement in each run."""
    # Weak absolute observations keep finite precision. A relative run has one
    # poorly determined mean but retains its native precision for differences.
    relative = np.flatnonzero(reasons == "relative")
    weak = (reasons != "shared") & (reasons != "relative")
    extra = .03*rx
    W = np.diag(np.where(weak, 1./np.hypot(sigma, extra), 1./sigma))
    for ii in np.split(relative, np.flatnonzero(np.diff(frame[relative]) > 8)+1):
        if not len(ii):
            continue
        d = extra[ii]/sigma[ii]
        u = d/np.linalg.norm(d)
        W[ii] -= (1.-1./np.sqrt(1.+d@d))*np.outer(u, u@W[ii])
    return sparse.csr_matrix(W)


def legacy_tips(v, g, c, B, block, labels):
    """Condition the older foreshortened absolute x factors too, retaining y and same-side motion."""
    raw = house.readings(v, g, c)
    flat = arrays(edges.edge_file(v))
    if not len(flat.get("index_flat", ())):
        return block, []
    ix = flat["index_flat"]
    require(np.array_equal(raw[ix], flat["original"], equal_nan=True), "changed original tips")
    optics = paint.acquire(v, g, c, raw, house.optics_root(v))
    H, grad = list(block["H"]), block["g"].copy()
    factors = iter(house.contour_rows(c, g, raw, B, v.w["metres"], flat, optics, True))
    rows = []
    links = flat.get("links", np.empty((0, 9)))
    def replace_precision(J, y, w, fraction):
        require(len(fraction) == len(w) and np.all((fraction > 0.) & (fraction <= 1.)), "bad tip precision")
        d = J.T.multiply(w*(fraction-1.)).tocsr()
        H[2] = H[2]+d@J
        grad[2] -= d@y
    for pid in np.unique(raw[:, 1]):
        take = np.flatnonzero(raw[:, 1] == pid)
        if len(links):
            pairs = ix[links[:, :2].astype(int)]
            keep = raw[pairs[:, 0], 1] == pid
            if keep.any():
                A, y, w = next(factors)
                # Opposite-side links carry an absolute abscissa, even though they cancel width.
                same_side = links[keep, 2] == links[keep, 3]
                radius = raw[pairs[keep], 9].mean(1)
                fraction = np.where(same_side, 1., 1./(1.+w*(.03*radius)**2))
                replace_precision(A, y, w, fraction)
        A, y, w = next(factors)
        frac = np.ones(len(y))
        for i in np.flatnonzero(np.isin(take, ix)):
            j = int(raw[take[i], 0])
            level = labels.get((v.name, j), {}).get("reason", "unavailable")
            if level != "shared":
                frac[2*i] = 1./(1.+w[2*i]*(.03*raw[take[i], 9])**2)
            rows.append(dict(name=v.name, frame=j, pts=c.pts[j], path=int(pid), reason=level,
                             before=w[2*i], after=w[2*i]*frac[2*i]))
        replace_precision(A, y, w, frac)
    require(next(factors, None) is None and len(rows) == len(ix), "missing legacy tips")
    return dict(block, H=H, g=grad), rows


def build(v, extra, labels):
    s, caps = extra
    block = local.equations(v, house.equations(v), s, None)
    if v.mount != "end":
        return block, None, [], extra
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    B = house.basis(c, v.settings["step_seconds"])
    block, old = legacy_tips(v, g, c, B, block, labels)
    if not len(caps["idx"]):
        return block, None, old, extra
    data = profiles(v, g, c, caps)
    block = adjust_ice(v, g, c, B, block, data)
    keep, _, _ = local.cap_targets(caps)
    levels = np.array([labels[v.name, j]["reason"] for j in caps["idx"][keep]])
    if len(levels):
        J, y, sigma = local.cap_design(v, g, c, caps, B)
        W = horizontal_filter(caps["idx"][keep], caps["base"][keep, 2], sigma, levels)
        block = opening.add_information(block, [(W@J, W@y)], np.zeros(B.shape[1]+7))
    # Never turn an ungrounded mean back into a strong absolute camera target
    # in window repair. All original cap windows are still scored at replay.
    gate = np.zeros(len(keep), bool)
    gate[keep] = levels == "shared"
    guarded = dict(caps, status=np.where(gate, caps["status"], 0)) if gate.any() else None
    print(v.name, "support", len(data["row"]), "legacy", len(old), flush=True)
    return block, data, old, (s, guarded)


def contrast(v, data, candidate, root):
    """Keep signed distances on original pixels separate from fitted nuisance terms."""
    if data is None or not len(data["row"]):
        return {}, []
    g, prior = local.trial(v, root/"joint")
    g.core.motion_projection_threads = 1
    def evaluate(c):
        pred = c.project(g.core, data["frame"], data["xyz"])
        require(not pred["status"].any(), "invalid support camera")
        return anchors.norm_errors(data, pred["uv"])
    base = anchors.norm_errors(data, data["base"])
    old, now = evaluate(prior), evaluate(candidate)
    codes, ids = np.unique(data["path"], return_inverse=True)
    labels = [list(g.paths.values())[k]["label"] for k in codes]
    signal = data["signal"]
    source = {k:data[k] for k in ("row", "frame", "path", "uv", "normal", "signal", "scale", "offset",
                                   "weight_ratio", "weight")}
    source.update(pts=candidate.pts[data["frame"]], base=base, previous=old, joint=now,
                  label=labels, pid=codes)
    rows = []
    for i, label in enumerate(labels):
        ii = ids.ravel() == i
        ok = ii & (signal[:, 1] == 1)
        result = dict(name=v.name, path=label, n=int(ii.sum()), clear=int(signal[ii, 0].sum()),
                      verified=int(ok.sum()))
        for key, values in (("base", base), ("previous", old), ("joint", now)):
            result[key+"_p95"] = np.percentile(abs(values[ii]), 95)
            if ok.any():
                result[key+"_verified"] = np.median(abs((values[ok]+signal[ok, 2])))
        rows.append(result)
    return {v.name+"_"+k:val for k, val in source.items()}, rows


def fit(views, ref, root, out, pool, evidence, extra, labels, key):
    dest = out/"joint"
    parameters = dest/"parameters"
    parameters.mkdir(parents=True, exist_ok=True)
    local.bind(dest/"inputs.json", key)
    if (dest/"fit.json").exists():
        return
    results = list(pool.map(lambda v:build(v, extra[v.name], labels), views))
    blocks, raw, old, guarded = zip(*results, strict=True)
    initial = read(ref/"fit.json")["delta_cm"]
    delta, updated, _, history = opening.merged(views, blocks, evidence, initial, pool, scope="fixed")
    require(np.array_equal(delta[3:], np.zeros(4)), "changed support radius")
    print("support fixed radii", delta, flush=True)

    def write(v, block, data, windows):
        choice, costs, support = local.select(v, delta, block, windows)
        shot = house.write_trial(v, delta, parameters, choice)
        print(v.name, shot["mode"], len(costs), flush=True)
        return shot, costs, support, contrast(v, data, choice[0], root)

    shots, proposals, materials, source, checks = {}, [], [], {}, []
    solved = pool.map(write, views, updated, raw, guarded)
    for v, (shot, costs, support, (data, summary)) in zip(views, solved, strict=True):
        shots[v.name] = shot
        proposals.extend(costs)
        materials.extend(support)
        source.update(data)
        checks.extend(summary)
    house.save(out/"profiles.npz", **source)
    notes = {"profiles.npz":digest(out/"profiles.npz")}
    for name, rows in (("iterations", history), ("proposals", proposals), ("anchors", materials),
                       ("support", checks), ("horizontal", list(labels.values())),
                       ("legacy", [r for batch in old for r in batch])):
        path = out/(name+".csv")
        csv_file(path, rows)
        notes[path.name] = digest(path)
    save_json(dest/"fit.json", dict(inputs=digest(dest/"inputs.json"), delta_cm=delta.tolist(),
                                    shots=shots, notes=notes))


def run(args):
    views, ref = local.view_pool(args)
    root, source, _, index, _ = anchors.audit_inputs(views, ref)
    manifest = read(source/"summary.json")
    parent = read(root/"summary.json")
    require(manifest["inputs"]["code"] == digest(Path(anchors.__file__))
            and manifest["inputs"]["parent"] == digest(root/"blue"/"summary.json")
            and manifest["inputs"]["local"] == digest(Path(local.__file__))
            and parent["inputs"] == digest(root/"inputs.json")
            and all(digest(source/k) == sha for k, sha in manifest["hashes"].items())
            and all(digest(root/k) == sha for k, sha in parent["hashes"].items())
            and all(digest(root/k) == sha for k, sha in read(root/"inputs.json")["measurements"].items()),
            "different anchor or local evidence")
    previous = root/"joint"
    require(digest(previous/"fit.json") == read(previous/"summary.json")["hashes"]["fit.json"] and
            all(digest(previous/"parameters"/(name+".npz")) == shot["sha256"]
                for name, shot in read(previous/"fit.json")["shots"].items()), "changed comparison cameras")
    checks = {(r["name"], int(r["frame"])):r for r in anchors.table(source/"evidence.csv")}
    pairs = anchors.table(source/"pairs.csv") if "pairs.csv" in manifest["hashes"] else []
    labels = reliable(index, checks, pairs, {v.name:v.pg for v in views})
    out = (root.parent/"support").resolve()
    require(out.parent == root.parent and out.name == "support", "invalid support output")
    out.mkdir(exist_ok=True)
    key = dict(code=digest(Path(__file__)), parent=digest(source/"summary.json"),
               experiment=digest(ref/"inputs.json"), controls=digest(root/"summary.json"),
               opening=digest(Path(opening.__file__)))
    local.bind(out/"inputs.json", key)
    with ThreadPoolExecutor(args.workers) as pool:
        evidence, extra = local.collect(views, ref, pool)
        fit(views, ref, root, out, pool, evidence, extra, labels, key)
        local.execute(views, ref, out, pool, key, evidence, extra)
    print("verified support replay", read(out/"summary.json")["exposures"], flush=True)
    return 0
