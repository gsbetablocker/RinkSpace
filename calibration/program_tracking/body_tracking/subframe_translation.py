"""Local rink-space translation controls between unchanged native exposures."""

import numpy as np
from scipy.interpolate import make_interp_spline


class SubframeTranslation:
    def __init__(self, native_seconds, shifts_m):
        times = np.asarray(native_seconds, float)
        shifts = np.asarray(shifts_m, float)
        if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                or (np.diff(times) <= 0).any() or shifts.shape != (4 * (len(times) - 1) + 1, 3)
                or not np.isfinite(shifts).all() or np.any(shifts[::4] != 0.)):
            raise ValueError("Subframe translation must preserve every native exposure")
        fine = np.r_[(times[:-1, None] + np.diff(times)[:, None] * [0., .25, .50, .75]).ravel(), times[-1]]
        active = np.flatnonzero(np.any(shifts != 0., axis=1))
        intervals = np.split(active, np.flatnonzero(np.diff(active) > 4) + 1)
        zero = np.zeros(3)
        boundary = ([(1, zero), (2, zero)], [(1, zero), (2, zero)])
        self.curves = []
        for rows in intervals:
            if not len(rows):
                continue
            lo = rows[0] // 4 * 4
            hi = (rows[-1] // 4 + 1) * 4
            use = slice(lo, hi + 1)
            spline = make_interp_spline(fine[use], shifts[use], k=5, bc_type=boundary)
            self.curves.append((fine[lo], fine[hi], spline))
        self.native = times

    def __call__(self, times, order=0):
        t = np.atleast_1d(np.asarray(times, float))
        result = np.zeros((len(t), 3))
        for lo, hi, spline in self.curves:
            inside = (t > lo) & (t < hi)
            result[inside] = spline(t[inside], nu=order)
        if order == 0:
            # The same NTSC or PTS clock can arrive through a relative subtraction.
            right = np.searchsorted(self.native, t).clip(0, len(self.native) - 1)
            left = np.maximum(right - 1, 0)
            at_exposure = (np.minimum(abs(t-self.native[right]), abs(t-self.native[left])) <= 1e-10)
            result[at_exposure] = 0.
        return result
