"""Subpixel correspondence of stationary artwork through an ice-plane prior.

Keep both the measured UV and the rejected trials. Coordinates in rectified
images are intermediate search coordinates, never new observations.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq

from .rink_bundle import inverse_jacobian, project, unproject
from .rink_optics import plane_rays, project_optical


def register_artwork(density, alpha, box, *, padding=14):
    """Map an artwork's pixel centres into an orthophoto of ink density.

    The approximate destination box has exclusive right and bottom bounds.
    Each part has its own affine registration. No physical size or square
    source pixels are assumed. Return a homogeneous matrix and the final ECC.
    """
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    pad = min(padding, 8 if h < 160 else 14)
    if (density.ndim != 2 or alpha.ndim != 2 or not alpha.size
            or min(w, h) < 8 or min(x, y) < pad or pad < 1
            or right + pad > density.shape[1] or bottom + pad > density.shape[0]):
        raise ValueError("Invalid artwork or orthophoto search region")
    target = np.ascontiguousarray(density[y-pad:bottom+pad, x-pad:right+pad], dtype='f')
    resized = cv2.resize(alpha.astype('f'), (w, h), interpolation=cv2.INTER_AREA)
    template = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if (not np.isfinite(target).all() or not np.isfinite(template).all()
            or np.ptp(target) == 0 or np.ptp(template) == 0):
        raise ValueError("Registration needs finite, non-flat images")
    mat = np.eye(2, 3, dtype='f')
    for sigma in (3.6, 1.65):
        a = cv2.GaussianBlur(template, (0, 0), sigma)
        b = cv2.GaussianBlur(target, (0, 0), sigma * .52)
        try:
            score, mat = cv2.findTransformECC(
                a, b, mat, cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1.e-7), None, 3)
        except cv2.error as exc:
            raise ValueError("Artwork registration did not converge") from exc
    if not np.isfinite(mat).all() or np.linalg.det(mat[:, :2]) <= 0 or not np.isfinite(score):
        raise ValueError("Invalid artwork transform")
    sx, sy = w / alpha.shape[1], h / alpha.shape[0]
    scale = np.array([[sx, 0, pad + .5*(sx-1)], [0, sy, pad + .5*(sy-1)], [0, 0, 1]])
    origin = np.array([[1, 0, x-pad], [0, 1, y-pad], [0, 0, 1]])
    return origin @ np.vstack([mat, [0, 0, 1]]) @ scale, score


@dataclass(frozen=True)
class Patch:
    bounds: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    ppm: float

    def xy(self, pixels):
        u, v = np.asarray(pixels, dtype=float).T
        return np.column_stack((self.bounds[0] + u/self.ppm, self.bounds[3] - v/self.ppm))

    def render(self, image, camera):
        x0, y0, x1, y1 = self.bounds
        w, h = round((x1-x0)*self.ppm), round((y1-y0)*self.ppm)
        y, x = np.indices((h, w))
        xy = self.xy(np.column_stack((x.ravel(), y.ravel())))
        uv = project(camera, xy).reshape(h, w, 2).astype(np.float32)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid = ((uv >= 3) & (uv < np.array(image.shape[::-1])-3)).all(axis=2)
        img = cv2.remap(image.astype(np.float32), uv, None, cv2.INTER_CUBIC)
        return img, valid


def _peak(response):
    """Local quadratic maximum with full xy cross term."""
    _, ncc, _, (x, y) = cv2.minMaxLoc(response)
    if min(x, y, response.shape[1]-1-x, response.shape[0]-1-y) < 1:
        return np.array([x, y], float), ncc, False
    z = response[y-1:y+2, x-1:x+2].astype(float)
    dx, dy = (z[1, 2]-z[1, 0])*.5, (z[2, 1]-z[0, 1])*.5
    dxy = (z[2, 2]+z[0, 0]-z[2, 0]-z[0, 2])*.25
    h = np.array([[z[1, 0]+z[1, 2]-2*ncc, dxy], [dxy, z[0, 1]+z[2, 1]-2*ncc]])
    ev = np.linalg.eigvalsh(h)
    if ev[1] > -1e-6 or ev[1]/ev[0] < .015:
        return np.array([x, y], float), ncc, False
    step = np.linalg.solve(h, [-dx, -dy])
    return np.array([x, y])+step, ncc, bool(np.max(np.abs(step)) < 1.2)


def _match(a, b, p, radius, search):
    w = (2*radius+1,)*2
    ref = cv2.getRectSubPix(a, w, tuple(p))
    tgt = cv2.getRectSubPix(b, (w[0]+2*search,)*2, tuple(p))
    peak, ncc, ok = _peak(cv2.matchTemplate(tgt, ref, cv2.TM_CCOEFF_NORMED))
    return p+peak-search, ncc, ok


def correlate(patch, first, second, cam_a, cam_b, *, radius_m=.64, search_m=.75,
              blur_m=.072, spacing_m=.45, ncc_min=.86, cycle_m=.05, region=None):
    """Independent local matches with a reverse, larger-window cycle check.

    Input images should be masked for TV graphics and time-varying foreground.
    Returns one row per tested corner, including rejected/ambiguous trials.
    """
    (a, va), (b, vb) = first, second
    scale = patch.ppm
    w = round(scale*radius_m)
    n = round(scale*search_m)
    rev = round(w*1.3)
    if min(w, n) < 2:
        raise ValueError("Insufficient rectification resolution")
    kernel = np.ones((2*(rev+2*n+3)+1,)*2, np.uint8)
    mask = cv2.erode((va & vb).astype(np.uint8), kernel, borderValue=0)
    if region is not None:
        mask &= np.asarray(region, np.uint8)
    def prepare(img):
        x = cv2.GaussianBlur(img, (0, 0), blur_m*scale)
        return x-cv2.GaussianBlur(x, (0, 0), .38*scale)
    aa, bb = prepare(a), prepare(b)
    corners = cv2.goodFeaturesToTrack(aa, 500, .005, spacing_m*scale, mask=mask,
                                      blockSize=max(5, w//2))
    if corners is None:
        return np.empty((0, 10))
    us, vs, extra = [], [], []
    for (p,) in corners:
        v, f, ok = _match(aa, bb, p, w, n)
        back, g, good = _match(bb, aa, v, rev, n)
        cycle = float(np.linalg.norm(back-p)/scale)
        use = ok and good and min(f, g) >= ncc_min and cycle < cycle_m
        us.append(p)
        vs.append(v)
        extra.append([f, g, cycle, float(ok), float(good), float(use)])
    return np.column_stack((project(cam_a, patch.xy(us)), project(cam_b, patch.xy(vs)), extra))


@dataclass(frozen=True)
class TextureWindow:
    """Sampling in the shared local coordinate system of two image footprints.

    The Cholesky factor of the summed ray covariances, plus an isotropic
    floor in metres, converts grid displacements to physical displacements.
    Step and filter widths refer to this coordinate system. Radius, search
    and padding are integer grid sample counts.
    """
    radius: int = 25
    search: int = 8
    padding: int = 3
    step: float = .29
    floor_m: float = .112
    blur: float = .20
    background: float = 4.3
    ncc_min: float = .89
    curvature_min: float = .016
    contrast_min: float = 3.
    cycle_px: float = 1.25
    visible_min: float = .992

    def __post_init__(self):
        sizes = self.radius, self.search, self.padding
        widths = self.step, self.floor_m, self.blur, self.background, self.cycle_px
        if (any(not isinstance(n, int) or n < 1 for n in sizes)
                or self.radius < 2 or self.search < 2 or 2*sum(sizes)+1 >= 32767
                or not all(np.isfinite(v) and v > 0 for v in widths)
                or not 0 <= self.visible_min <= 1 or not -1 <= self.ncc_min <= 1
                or not 0 <= self.curvature_min < np.inf
                or not 0 <= self.contrast_min < np.inf):
            raise ValueError("Invalid texture window")


DETAIL_WINDOW = TextureWindow(43, 12, 5, .14, .14, .13, 2.55, .886)
PARTIAL_WINDOW = TextureWindow(29, 10, 3, .166, .085, .16, 2.55, .886)


@dataclass(frozen=True)
class TextureReadings:
    """One result per input pair, in input order. Inspect status before use."""
    uv: np.ndarray          # N x 4, fixed first UV and remeasured second UV
    ncc: np.ndarray         # N x 2, interpolated forward and reverse peaks
    curvature: np.ndarray   # weaker principal curvature of the two peaks
    contrast: np.ndarray    # smaller of the two filtered patch standard deviations
    visible: np.ndarray     # fraction inside both images
    cycle_px: np.ndarray    # N x 2, disagreement expressed in each native image
    status: np.ndarray

    @property
    def accepted(self):
        return self.status == 'ok'


def _rays(camera, uv, z):
    if len(camera) == 11:
        return unproject(camera, uv, z), inverse_jacobian(camera, uv, z)
    xy, jac, _, _ = plane_rays(camera, uv, z, derivatives=True)
    return xy, jac


def _native(camera, xy, z):
    return (project if len(camera) == 11 else project_optical)(camera, xy, z)


def _sample(image, camera, xy, offsets, width, z):
    uv = _native(camera, (xy[:, None] + offsets).reshape(-1, 2), z)
    h, w = image.shape
    valid = ((uv > 1) & (uv < (w-2, h-2))).all(1)
    patch = cv2.remap(image, uv.reshape(-1, width, 2).astype('f'), None,
                      cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return patch.reshape(-1, width, width).astype('f'), valid.reshape(-1, width, width)


@lru_cache(maxsize=12)
def _window_grid(window):
    n = window.radius + window.search + window.padding
    y, x = np.mgrid[-n:n+1, -n:n+1].astype('f')
    grid = window.step*np.column_stack((x.ravel(), y.ravel()))
    fx = rfftfreq(2*n+1, d=window.step).astype('f')[None, :]
    fy = fftfreq(2*n+1, d=window.step).astype('f')[:, None]

    def gaussian(sigma):
        variance = np.float32(sigma**2)
        return np.exp((-2*np.pi*np.pi)*(variance*fx*fx+variance*fy*fy))
    return grid, gaussian(window.background), gaussian(window.blur)


def _bandpass(patches, background, blur):
    shape = patches.shape[1:]
    signal = patches-irfft2(rfft2(patches)*background, s=shape)
    return irfft2(rfft2(signal)*blur, s=shape)


def _stationary_peak(response):
    """Fit peak height, displacement and the smaller curvature for a 2D peak."""
    h, w = response.shape
    _, val, _, (x, y) = cv2.minMaxLoc(response)
    if min(x, y, w-x-1, h-y-1) < 1:
        return np.full(4, np.nan)
    p = response[y-1:y+2, x-1:x+2]
    dx, dy = .5*(p[1, 2]-p[1, 0]), .5*(p[2, 1]-p[0, 1])
    a = 2*val-p[1, 2]-p[1, 0]
    b = 2*val-p[2, 1]-p[0, 1]
    c = .25*(p[0, 2]+p[2, 0]-p[2, 2]-p[0, 0])
    det = a*b-c*c
    if det <= 1.e-10 or a <= 0:
        return np.full(4, np.nan)
    ex, ey = (b*dx-c*dy)/det, (a*dy-c*dx)/det
    if max(abs(ex), abs(ey)) > 1.5:
        return np.full(4, np.nan)
    curvature = .5*(a+b-np.sqrt((a-b)**2+4*c*c))
    return np.array([x+ex-w//2, y+ey-h//2, val+.5*(dx*ex+dy*ey), curvature])


def _read_chunk(first, second, ca, cb, uv, window, z):
    x, ja = _rays(ca, uv[:, :2], z)
    y, jb = _rays(cb, uv[:, 2:], z)
    invalid = ~np.isfinite(np.column_stack((x, y))).all(1)
    cov = ja @ ja.transpose(0, 2, 1) + jb @ jb.transpose(0, 2, 1)
    cov += np.eye(2)*(window.floor_m**2)
    invalid |= ~np.isfinite(cov).all((1, 2))
    cov[invalid] = np.eye(2)
    basis = np.linalg.cholesky(cov)
    grid, background, blur = _window_grid(window)
    offsets = grid[None] @ basis.transpose(0, 2, 1)
    r, s, p = window.radius, window.search, window.padding
    n = r+s+p
    a, ma = _sample(first, ca, x, offsets, 2*n+1, z)
    b, mb = _sample(second, cb, y, offsets, 2*n+1, z)
    a, b = _bandpass(a, background, blur), _bandpass(b, background, blur)
    zone, tile = slice(n-r, n+r+1), slice(p, -p)
    interior = slice(n-r-1, n+r+2)
    visible = (ma & mb)[:, interior, interior].mean((1, 2))
    contrast = np.minimum(a[:, zone, zone].std((1, 2)), b[:, zone, zone].std((1, 2)))

    def direction(ref, target):
        return np.array([_stationary_peak(cv2.matchTemplate(q[tile, tile], t[zone, zone],
                                                            cv2.TM_CCOEFF_NORMED))
                         for t, q in zip(ref, target, strict=True)], dtype=float)
    f, g = direction(a, b), direction(b, a)
    delta = (basis @ ((f[:, :2]-g[:, :2])*(.5*window.step))[:, :, None])[:, :, 0]
    back = (basis @ ((f[:, :2]+g[:, :2])*window.step)[:, :, None])[:, :, 0]
    target = _native(cb, y+delta, z)
    ncc = np.column_stack((f[:, 2], g[:, 2]))
    curvature = np.minimum(f[:, 3], g[:, 3])/window.step**2
    cycle = np.column_stack([np.linalg.norm(_native(c, point+back, z)-seed, axis=1)
                             for c, point, seed in [(ca, x, uv[:, :2]), (cb, y, uv[:, 2:])]])
    status = np.full(len(uv), 'ok', dtype='U24')
    status[(cycle > window.cycle_px).any(1)] = 'forward_backward'
    status[curvature < window.curvature_min] = 'aperture'
    status[ncc.min(1) < window.ncc_min] = 'weak_correlation'
    status[contrast < window.contrast_min] = 'flat'
    status[~np.isfinite(f+g).all(1)] = 'no_inner_peak'
    within = ((target > 0) & (target < np.array(second.shape[::-1])-1)).all(1)
    status[~within & np.isfinite(target).all(1)] = 'out_of_bounds'
    status[visible < window.visible_min] = 'truncated'
    status[invalid | ((status == 'ok') & ~np.isfinite(np.c_[target, cycle]).all(1))] = 'invalid_ray'
    return np.column_stack((uv[:, :2], target, ncc, curvature, contrast, visible, cycle)), status


def remeasure_pairs(first, second, cam_a, cam_b, uv, *, window=TextureWindow(),
                    z=0., allowed=None, batch_size=64):
    """Remeasure proposed native UV pairs with bidirectional local image searches.

    Inputs are single-channel uint8 or float32 frames, an N x 4 array of UV
    seeds and q11 or q16 cameras. A false entry in allowed marks a known
    occlusion. Each image patch is sampled around its *own* seed. The common
    local grid accounts for the two projected pixel footprints at height z.
    No world coordinate discrepancy is used as a quality criterion.
    """
    images = tuple(np.asarray(x) for x in (first, second))
    if any(im.ndim != 2 or im.dtype not in (np.uint8, np.float32)
           or min(im.shape) < 5 or max(im.shape) >= 32767 for im in images):
        raise ValueError("Expected native single-channel uint8 or float32 images")
    cameras = tuple(np.asarray(x, dtype=float) for x in (cam_a, cam_b))
    if any(c.shape not in ((11,), (16,)) or c[6] <= 0 or not np.isfinite(c).all()
           for c in cameras):
        raise ValueError("Expected two finite q11 or q16 cameras with positive focal lengths")
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 4 or not np.isfinite(uv).all():
        raise ValueError("Expected finite N x 4 native UV pairs")
    if not np.isfinite(z) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Invalid plane height or batch size")
    mask = np.ones(len(uv), bool) if allowed is None else np.asarray(allowed, dtype=bool)
    if mask.shape != (len(uv),):
        raise ValueError("Expected one visibility flag per candidate")
    width = 2*(window.radius+window.search+window.padding)+1
    batch = min(batch_size, 32766//width)
    values = np.empty((len(uv), 11))
    status = np.empty(len(uv), dtype='U24')
    for start in range(0, len(uv), batch):
        part = slice(start, start+batch)
        values[part], status[part] = _read_chunk(*images, *cameras, uv[part], window, z)
    status[~mask] = 'occlusion'
    return TextureReadings(values[:, :4], values[:, 4:6], values[:, 6], values[:, 7],
                           values[:, 8], values[:, 9:11], status)
