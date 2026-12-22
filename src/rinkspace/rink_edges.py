"""Read oriented subpixel contours of luminous panels and blue board feet."""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


def read_board_profiles(
    bgr: np.ndarray,
    guide: np.ndarray,
    normal: np.ndarray,
    role: Literal["lit_top", "blue_foot", "back_top"],
    *,
    radius: int = 7,
    excluded: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Search native pixels along oriented normals. A guide is never a reading.

    Orient lit_top from background to panel, blue_foot from blue strip to ice,
    and back_top from the occluding rail to ice. The latter is a distinct
    silhouette. True mask pixels have no material evidence. The returned sigma
    is a heuristic normal-direction error scale. The caller retains source
    binding and must check visibility and identity before using any candidate.

    Coordinates are (u, v) in pixels, with (0, 0) at the upper left pixel
    centre. A raw candidate is kept even on weak or ambiguous peaks. Inspect
    use and reason. Out-of-view, masked and missing candidates have NaN UV.
    normal_step_px measures the signed displacement from the guide.
    """
    weights = {"lit_top": [.62, .38, 0.], "blue_foot": [0., .65, .35],
               "back_top": [.25, .55, .20]}
    if role not in weights:
        raise ValueError("Unknown edge role")
    if (bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8
            or min(bgr.shape[:2]) == 0 or max(bgr.shape[:2]) >= 32767):
        raise ValueError("Expected native uint8 BGR")
    if not isinstance(radius, int) or not 2 <= radius <= 512:
        raise ValueError("Invalid search radius")
    if excluded is not None and (excluded.shape != bgr.shape[:2] or excluded.dtype != bool):
        raise ValueError("Invalid exclusion mask")
    uv = np.asarray(guide, dtype=float)
    n = np.asarray(normal, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or n.shape != uv.shape:
        raise ValueError("Expected matching (n, 2) guides and normals")
    lengths = np.linalg.norm(n, axis=1)
    if not (np.isfinite(uv).all() and np.isfinite(lengths).all() and np.all(lengths > 0)):
        raise ValueError("Nonfinite guide or invalid normal")
    n = n / lengths[:, None]
    tangent = np.column_stack((-n[:, 1], n[:, 0]))
    step = 0.25
    x = np.arange(-radius - 4, radius + 4 + step, step)
    offsets = np.arange(-3, 4)
    if len(uv) * len(offsets) >= 32767:
        raise ValueError("Split the profile batch to stay in OpenCV remap bounds")
    src = (uv[:, None, None] + n[:, None, None] * x[None, None, :, None]
           + tangent[:, None, None] * offsets[None, :, None, None])
    grid = src.reshape(-1, len(x), 2).astype(np.float32)
    invalid = ((src[..., 0] < 0) | (src[..., 0] > bgr.shape[1] - 1)
               | (src[..., 1] < 0) | (src[..., 1] > bgr.shape[0] - 1)).any((1, 2))
    shape = (len(uv), len(offsets), len(x))
    if excluded is not None and len(grid):
        mask = cv2.remap(excluded.astype(np.float32), grid, None, cv2.INTER_LINEAR)
        invalid |= np.any(mask.reshape(shape) > 0, axis=(1, 2))
    if len(grid):
        samples = cv2.remap(bgr, grid, None, cv2.INTER_LINEAR)
        samples = samples.reshape(*shape, 3).astype(np.float32)
    else:
        samples = np.empty((*shape, 3), dtype=np.float32)
    # Seven tangent samples measure local spread. Trim extreme values to
    # suppress isolated letters and specular highlights.
    response = samples @ np.asarray(weights[role], np.float32)
    slope = gaussian_filter1d(response, .68 / step, axis=-1, order=1) / step
    g = np.sort(slope, axis=1)[:, 1:-1].mean(1)
    means = np.sort(samples, axis=1)[:, 1:-1].mean(1)
    before = np.roll(means, 6, axis=1)
    after = np.roll(means, -7, axis=1)
    peak = (g == maximum_filter1d(g, 7, axis=1)) & (np.abs(x) <= radius)
    score = np.where(peak, g, 0.)
    if role == "blue_foot":
        # Suppress the second rise at the end of a reflected strip.
        blue = before[:, :, 0] - before[:, :, 2]
        green = after[:, :, 1]
        score *= np.clip((blue - 12.) / 50., 0., 1.) * np.clip(green / 128., 0., 1.)
    elif role == "lit_top":
        score *= np.clip((after[:, :, 0] - 55.) / 65., 0., 1.)
        score *= np.clip((154. - before[:, :, 0]) / 78., 0., 1.)
    # Prefer the first material entry if lettering creates another peak.
    rank = score * np.exp(-.085 * x)
    idx = np.arange(len(uv))
    j = rank.argmax(axis=1)
    found = rank[idx, j] > 0
    j = np.where(found, j, len(x) // 2)
    maximum = g[idx, j]
    a, b = g[idx, j - 1], g[idx, j + 1]
    shift = np.clip(.5 * (b - a) / np.maximum(2 * maximum - a - b, 1.e-6), -.5, .5)
    delta = x[j] + step * shift
    close = np.abs(x - delta[:, None]) <= 1.75
    local = np.where(close[:, None], slope, -np.inf)
    profile_peaks = x[local.argmax(axis=2)]
    support = np.sum((local.max(axis=2) >= np.maximum(6., maximum * .28)[:, None]) &
                     (np.abs(profile_peaks - delta[:, None]) <= .90), axis=1)
    spread = np.median(np.abs(profile_peaks - delta[:, None]), axis=1)
    other = np.where(np.abs(x[None] - delta[:, None]) > 2., score, 0.).max(axis=1)
    strength = score[idx, j]
    ambiguity = other / np.maximum(1., strength)
    # Floors allow for subsampling and radiometric displacement.
    floor = {"lit_top": .42, "blue_foot": .38, "back_top": .90}[role]
    sigma = np.sqrt(floor**2 + (9. / np.maximum(maximum, 1.))**2 +
                    spread**2 + (.30 * np.minimum(ambiguity, 3.))**2)
    candidate = uv + delta[:, None] * n
    candidate[~found | invalid] = np.nan
    reason = np.select(
        [invalid, ~found, np.abs(delta) > radius - .25, strength < 11.,
         support < 5, ambiguity > 1.09, spread > .57],
        ["masked_or_outside", "no_peak", "window_edge", "weak", "incoherent",
         "ambiguous", "wide"], default="ok")
    return dict(uv=candidate, normal=n, sigma_px=sigma, use=reason == "ok",
                reason=reason, support=support, tangent_spread_px=spread,
                normal_step_px=delta, strength=strength, ambiguity=ambiguity,
                bgr_before=before[idx, j], bgr_after=after[idx, j])


def contour_support_count(
    normal_step_px: np.ndarray,
    valid: np.ndarray,
    *,
    radius: int = 5,
    max_delta_px: float = 1.1,
    drift_px_per_sample: float = .08,
) -> np.ndarray:
    """Count nearby consistent readings along one regularly sampled guide.

    Supply one contiguous contour at a time, including gaps as invalid samples.
    This tests continuity independently of any predicted line's absolute offset.
    """
    step = np.asarray(normal_step_px, dtype=float)
    ok = np.asarray(valid, dtype=bool)
    if step.ndim != 1 or ok.shape != step.shape:
        raise ValueError("Expected matching vectors of steps and validity flags")
    if not isinstance(radius, int) or radius < 1:
        raise ValueError("Expected positive integer radius")
    if not (max_delta_px >= 0 and drift_px_per_sample >= 0):
        raise ValueError("Expected nonnegative tolerances")
    if not np.isfinite(step[ok]).all():
        raise ValueError("Nonfinite step at a valid sample")
    count = np.zeros(len(step), dtype=np.int32)
    for lag in range(1, min(len(step), radius + 1)):
        agree = np.abs(step[lag:] - step[:-lag]) <= max_delta_px + drift_px_per_sample * lag
        agree &= ok[lag:] & ok[:-lag]
        count[lag:] += agree
        count[:-lag] += agree
    return count


_REREAD_SCALE = np.arange(-9., 9.01, .25)


def _strip(bgr, uv, normal, radius):
    # Bounded batch size in refine_board_profiles keeps remap below 32767 rows.
    x = _REREAD_SCALE
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    t = np.arange(-radius, radius+1)
    grid = (uv[:, None, None] + x[None, None, :, None]*normal[:, None, None]
            + t[None, :, None, None]*tangent[:, None, None])
    a = cv2.remap(bgr, grid.reshape(-1, len(x), 2).astype(np.float32), None,
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return a.reshape(len(uv), len(t), len(x), 3)


def _sample_strip(a, x):
    grid = _REREAD_SCALE
    j = np.clip(np.searchsorted(grid, x), 1, len(grid)-1)
    i = np.arange(len(a))
    return a[i, j-1] + (a[i, j]-a[i, j-1])*((x-grid[j-1])/.25)


def _strip_peak(a, keep):
    i = np.arange(len(a))
    j = np.argmax(np.where(keep, a, -np.inf), axis=1)
    left, peak, right = a[i, j-1], a[i, j], a[i, j+1]
    step = (right-left)/np.maximum(2*peak-right-left, 1.e-6)
    return j, _REREAD_SCALE[j] + .125*np.clip(step, -1., 1.), peak


def _top_flanks(strip, radius):
    x = _REREAD_SCALE
    mid = strip.shape[1]//2
    raw = strip[:, mid-radius:mid+radius+1]
    t = np.arange(-radius, radius+1)
    a = raw @ np.array([.62, .38, 0.], np.float32)
    g = gaussian_filter1d(a, .7/.25, order=1, axis=-1)/.25
    bg = np.median(a[:, :, abs(x+5.5) < 1.75], axis=2)
    panel = np.median(a[:, :, abs(x-4.5) < 1.75], axis=2)
    green = np.median(raw[:, :, abs(x-4) < 1.75, 1], axis=2)
    # Bright lettering can obscure the first rise. Vote with unsaturated
    # neighbouring profiles. Each profile has at most one vote per position.
    norm = np.max(g[:, :, abs(x) < 4.6], axis=2)
    use = ((bg < 99) & (panel > 90) & (panel-bg > 45) & (panel < 215)
           & (green < 165) & (abs(t) >= 4) & (norm > 12))
    votes = np.clip(g/np.maximum(norm, 10)[:, :, None], 0., 1.)*use[:, :, None]
    count = use.sum(axis=1)
    pooled = votes.sum(axis=1)/np.maximum(1, count)[:, None]
    j, shift, peak = _strip_peak(pooled, abs(x) < 4.5)
    support = votes[np.arange(len(a)), :, j] > .7
    centre = np.median(a[:, abs(t) < 4], axis=1)
    return dict(shift=shift, peak=peak, count=count,
                left=support[:, t < 0].sum(axis=1), right=support[:, t > 0].sum(axis=1),
                onset=_sample_strip(centre, shift+1.)-_sample_strip(centre, shift-1.),
                level=_sample_strip(centre, shift-.8),
                bright=np.median(green[:, abs(t) < 4], axis=1))


def _top_reread(strip, incidence, reviewed):
    a, b, c = (_top_flanks(strip, radius) for radius in (18, 31, 43))

    def supported(p, count, side, peak):
        return ((p["count"] >= count) & (p["left"] >= side)
                & (p["right"] >= side) & (p["peak"] > peak))

    ab = abs(a["shift"]-b["shift"]) < .25
    bc = abs(c["shift"]-b["shift"]) < .25
    plain = (supported(a, 8, 2, .7) & supported(b, 10, 3, .77) & supported(c, 12, 3, .7)
             & ab & bc & (b["onset"] > 14) & (b["level"] < 150)
             & (abs(b["shift"]) > .45) & (abs(b["shift"]) < 3.5))
    glyph = ((b["peak"] > .68) & (c["peak"] > .68) & (b["left"]+b["right"] >= 10)
             & (c["left"] >= 4) & (c["right"] >= 4) & bc & (b["bright"] > 185)
             & (b["shift"] < -.6) & (b["onset"] > 25) & (b["level"] < 115))
    rim = ((b["shift"] > .85) & (c["shift"] > .85) & (b["shift"] < 3)
           & (b["bright"] < 160) & (c["peak"] > .7) & (b["peak"] > .65)
           & (c["left"] >= 5) & (c["right"] >= 5) & bc)
    # A manually checked trace can have a blocked flank, but a single
    # remaining column would give a misleadingly perfect normalized vote.
    visual = (reviewed & (abs(b["shift"]-c["shift"]) < .5) & (b["peak"] > .62)
              & (c["peak"] > .59) & (abs(b["shift"]) > .65)
              & (b["left"]+b["right"] >= 4) & (c["left"]+c["right"] >= 8))
    safe = incidence >= .40
    source = np.select([visual, safe & rim, safe & glyph, safe & plain],
                       ["verified_rail", "rim_flanks", "saturated_glyph", "three_aperture"],
                       default="retained")
    centre = np.median([a["shift"], b["shift"], c["shift"]], axis=0)
    shift = np.where(source == "three_aperture", centre, .5*(b["shift"]+c["shift"]))
    return np.where(source == "retained", 0., shift), source


def _foot_reread(strip, reviewed):
    # Reflections can also produce this profile. A visible break in the
    # material trace must be independently confirmed before switching peaks.
    b, g, r = np.median(strip, axis=1).transpose(2, 0, 1)
    x = _REREAD_SCALE
    v = gaussian_filter1d(g*.65+r*.35, .6/.25, order=1, axis=1)/.25
    _, d, peak = _strip_peak(v, (x >= 2.) & (x <= 6.))
    a, z = _sample_strip(g, d-1.5), _sample_strip(g, d+1.5)
    valid = (reviewed & (d > 2.15) & (d < 5.8) & (peak > 11) & (z > 160)
             & (z-a > 23) & (_sample_strip(b-r, d-1.5) > 39)
             & (_sample_strip(b-r, d+1.5) < 55) & (_sample_strip(g, d+3.) > 150)
             & (_sample_strip(g, np.full_like(d, 1.5)) < 158))
    return np.where(valid, d, 0.), np.where(valid, "verified_second_rise", "retained")


def refine_board_profiles(
    bgr: np.ndarray, uv: np.ndarray, normal: np.ndarray,
    role: Literal["lit_top", "blue_foot", "back_top"], *,
    incidence: np.ndarray, reviewed: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Reread accepted, oriented material edges in the native exposure.

    incidence is the horizontal viewing cosine with the outward wall normal.
    reviewed marks independently inspected interrupted traces, either the
    luminous rim behind a foreground feature or a double rise at the foot.
    Leave it unset for automatic operation. Grazing angles and back silhouettes
    retain their original reading unless a reviewed front trace has support.
    No target model positions, residuals, or replacement weights are used.
    """
    u, n, inc = (np.asarray(a, float) for a in (uv, normal, incidence))
    if (role not in ("lit_top", "blue_foot", "back_top")
            or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8
            or min(bgr.shape[:2]) < 1 or max(bgr.shape[:2]) >= 32767
            or u.ndim != 2 or u.shape[1] != 2 or n.shape != u.shape or inc.shape != (len(u),)):
        raise ValueError("Invalid material edge inputs")
    valid = np.zeros(len(u), bool) if reviewed is None else np.asarray(reviewed)
    lengths = np.linalg.norm(n, axis=1)
    if (valid.shape != inc.shape or valid.dtype != np.bool_ or not np.isfinite(inc).all()
            or (abs(inc) > 1.+1.e-8).any() or not np.isfinite(u).all()
            or (u < 0).any() or (u >= bgr.shape[1::-1]).any()
            or not np.isfinite(lengths).all() or (lengths <= 0).any()):
        raise ValueError("Invalid observation, normal, incidence, or review mask")
    n = n/lengths[:, None]
    source = np.full(len(u), "retained", dtype="U24")
    shift = np.zeros(len(u))
    if role != "back_top":
        # Extrapolating a rail beyond the frame would overcount repeated
        # boundary pixels as independent support. Require the whole patch.
        radius = 43 if role == "lit_top" else 4
        extent = np.abs(n[:, ::-1])*radius + np.abs(n)*_REREAD_SCALE[-1]
        interior = ((u >= extent) & (u+extent <= np.array(bgr.shape[1::-1])-1)).all(1)
        eligible = np.flatnonzero(interior & (valid | ((role == "lit_top") & (inc >= .40))))
        for start in range(0, len(eligible), 96):
            sl = eligible[start:start+96]
            raw = _strip(bgr, u[sl], n[sl], radius)
            if role == "lit_top":
                shift[sl], source[sl] = _top_reread(raw, inc[sl], valid[sl])
            else:
                shift[sl], source[sl] = _foot_reread(raw, valid[sl])
    return dict(uv=u+shift[:, None]*n, shift_px=shift, source=source)

