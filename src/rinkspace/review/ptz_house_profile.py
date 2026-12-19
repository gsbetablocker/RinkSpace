"""Same-exposure checks of longitudinal blue-band position at grazing angles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import ptz_house_aperture as ap, ptz_house_edges as edges, ptz_house_print as hp
from .ptz_audit import save_json
from .ptz_geometry import field
from .ptz_inputs import digest, read, require
from .ptz_report import csv_file
from ..session import ptz_house_local as local


def profile_windows(x, a):
    """Rectangles are exclusions in the original native coordinate system."""
    return {
        "whole":[],
        "arcs":[[0., 0., x-.84*a, 1080.], [x+.84*a, 0., 1920., 1080.]],
        "tips":[[x-.78*a, 0., x+.78*a, 1080.]],
        "central":[[0., 0., x-.76*a, 1080.], [x+.76*a, 0., 1920., 1080.]],
    }


def fit_regions(image, boxes, mid, q):
    """Neutral initialization. Partition sensitivity is checked even below the legacy height cut."""
    x, y, a, b, k = q
    initial = np.r_[np.zeros(7), q, np.zeros(6), max(7., .024*a), 2., 14.]
    result = {}
    for label, rects in profile_windows(x, a).items():
        fit = hp.fit_print(image, list(boxes)+rects, initial, mid, True)
        if fit is None:
            result[label+"_ok"] = 0
            continue
        p, mad, se, ok, _ = fit
        result.update({label+"_"+key:val for key, val in dict(dx=p[0], dy=p[1], bx=p[6], by=p[7],
                       slope=p[13], mad=mad, se=se[0], ok=ok).items()})
        if label == "whole" and ok:
            for mode in ("common", "separate"):
                alt = decouple(image, boxes, q, mid, p, free_contrast=mode == "separate")
                result.update({mode+"_"+key:value for key, value in alt.items()})
    return result


def decouple(image, boxes, outer, inner, initial, *, free_contrast):
    """Allow a relative horizontal displacement with common or separate contrast gradients."""
    cx, cy, a, b, k = outer
    height = int(1.5*b+abs(k)+5)
    x = np.arange(max(1, int(cx-1.35*a)), min(1919, int(cx+1.35*a)), max(1, int(a/35)))
    y = np.arange(max(1, int(cy-height)), min(1079, int(cy+height)), max(1, int(b/14)))
    u = (x[:, None]-cx)/a
    r = np.hypot(u, (y-cy-k*u)/b)
    raw = image[y, x[:, None]].astype(float)
    mask = (raw > 106.) & (raw < 244.) & (r > .47) & (r < 1.33)
    for left, top, right, bottom in boxes:
        mask &= ~((x[:, None] >= left-2) & (x[:, None] <= right+2) & (y >= top-2) & (y <= bottom+2))
    require(mask.sum() >= 160, "changed profile mask")
    high = np.array([max(.24*a, 45.), 15., .18, .21, 11., .30, max(60., .19*a), 10.,
                     245., 30., 30., 65., 65., 16., 16., .15*a, 16. if free_contrast else .00001])
    low = -high
    low[[5, 6, 7, 8, 11, 12]] = [-.57, max(.015*a, 1.), .65, 108., 3., .01]
    prior = np.eye(17)[[13, 14, 16]]*.65

    def evaluate(p, jac=False):
        # The inner disk is the positive component of the negative blue band.
        xx, yy, rx, ry, sy = inner
        v = (y-cy-k*u)/b
        shape = (xx+p[0]+p[15], yy+p[1], rx*(1+p[2]+p[5]), ry*(1+p[3]+p[5]), sy+p[4]*rx/a)
        ink, deriv = hp.disk(x, y, shape, p[6], p[7], jac)
        pair = (outer, inner+np.r_[p[15], np.zeros(4)])
        if not jac:
            values = hp.blurred(p[:15], x, y, pair)+ink*u*p[16]
            return np.r_[(values-raw)[mask], prior@p]
        A = hp.blurred(p[:15], x, y, pair, True)
        for h, j, scale in ((0, 0, 1.), (1, 1, 1.), (2, 2, rx), (3, 3, ry),
                            (4, 4, rx/a), (6, 5, 1.), (7, 6, 1.)):
            A[:, :, h] += p[16]*u*scale*deriv[j]
        A[:, :, 5] += p[16]*u*(rx*deriv[2]+ry*deriv[3])
        extra = deriv[0]*(p[12]+u*(p[13]+p[16])+v*p[14])
        return np.vstack([np.c_[A[mask], extra[mask], (ink*u)[mask]], prior])

    fit = least_squares(evaluate, np.r_[initial, 0., 0.], jac=lambda p:evaluate(p, True), bounds=(low, high),
                        loss="soft_l1", x_scale="jac", f_scale=2., max_nfev=32, ftol=3.e-5)
    p = fit.x
    mad = np.median(abs(fit.fun[:-3]))
    return dict(dx=p[0], inner=p[0]+p[15], diff=p[15], mad=mad, gradient=p[13], extra=p[16],
                ok=int(fit.success and abs(p[15]) < .14*a and abs(p[13]) < 15.9 and abs(p[16]) < 15.9))


def profile_shot(v, root):
    if v.mount != "end":
        return []
    data = local.cache_caps(v, root)
    idx = data["idx"][data["status"] == 3]
    if not len(idx):
        return []
    keep, _, _ = local.cap_targets(data)
    g, c = field(v.w), v.camera()
    g.core.motion_projection_threads = 1
    ids = local.paths(v, g)[-2:]
    original = {j:[ap.conic(r) for r in rr] for j, rr in ap.projected(g, c, idx, ids)}
    alt, cam = local.trial(v, root/"joint")
    alt.core.motion_projection_threads = 1
    trial = {j:[ap.conic(r) for r in rr] for j, rr in ap.projected(alt, cam, idx, ids)}
    result = []
    for j, image, boxes in local.native(v, c, idx):
        i = np.searchsorted(data["idx"], j)
        mid, q = original[j]
        inner, outer = trial[j]
        require(boxes is not None and np.allclose(q, data["base"][i]), "changed rim or mask")
        x, y, a, b, k = q
        full = not edges.footprint(np.array([[x, y]]), np.array([1.34*a, 1.5*b+abs(k)+6]), boxes)[0]
        row = dict(name=v.name, frame=j, pts=c.pts[j], use=int(keep[i]), clear=int(full),
                   a=a, b=b, outer_shift=outer[0]-x, inner_shift=inner[0]-mid[0])
        row.update(fit_regions(image, boxes, mid, q))
        result.append(row)
    require(len(result) == len(idx), "missing masked comparisons")
    return result


def run(args):
    result = local.run(args)
    if result:
        return result
    views, ref = local.view_pool(args)
    root = ref/"opening_joint"/"separation"/"local"
    out = root/"profiles.csv"
    key = dict(parent=digest(root/"summary.json"), implementation=digest(Path(__file__)),
               print_fit=digest(Path(hp.__file__)))
    receipt = root/"profiles.json"
    if receipt.exists():
        meta = read(receipt)
        require(meta["inputs"] == key and meta["sha"] == digest(out), "different band profile comparison")
        return 0
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [r for batch in pool.map(lambda v:profile_shot(v, root), views) for r in batch]
    csv_file(out, rows)
    save_json(receipt, dict(inputs=key, views=len({r["name"] for r in rows}), exposures=len(rows), sha=digest(out)))
    print("blue-band partition checks", len(rows), flush=True)
    return 0
