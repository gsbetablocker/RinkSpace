"""Sample an exposure-resolved, possibly layered, optical camera registration."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def motion_normal_equations(count, first, last, jac_first, jac_last, residual, weight):
    """Sparse H and gradient for pairs of projections within one shot.

    The residual is projected displacement minus measured image displacement.
    Supply projection Jacobians, without a sign change at the first endpoint.
    Each row belongs to a pair of *distinct* exposure states. Repeated source
    presentations must first be mapped to their shared exposure.
    """
    from scipy import sparse

    a, b = np.asarray(first), np.asarray(last)
    ja, jb = np.asarray(jac_first, float), np.asarray(jac_last, float)
    e, w = np.asarray(residual, float), np.asarray(weight, float)
    if (count < 1 or a.ndim != 1 or a.shape != b.shape or a.dtype.kind not in 'iu'
            or b.dtype.kind not in 'iu' or np.any(a < 0) or np.any(b >= count)
            or np.any(a >= b)):
        raise ValueError("Expected ordered exposure pairs within the shot")
    if (ja.ndim != 3 or ja.shape != jb.shape or ja.shape[0] != len(a)
            or ja.shape[:2] != e.shape or w.shape != a.shape or np.any(w < 0)
            or not all(np.isfinite(x).all() for x in (ja, jb, e, w))):
        raise ValueError("Invalid motion residuals, weights or Jacobians")
    width = ja.shape[-1]
    shape = (count * width,) * 2
    if not len(a):
        return sparse.csr_matrix(shape), np.zeros(shape[0])
    # Sum each block over all correspondences for the same pair before
    # inserting it into the sparse system.
    order = np.lexsort((b, a))
    a, b, ja, jb, e, w = (x[order] for x in (a, b, ja, jb, e, w))
    starts = np.r_[0, np.flatnonzero((a[1:] != a[:-1]) | (b[1:] != b[:-1])) + 1]
    left, right = a[starts], b[starts]
    diag = np.zeros((count, width, width))
    grad = np.zeros((count, width))

    def block(x, y):
        return np.add.reduceat(np.einsum('nij,nik,n->njk', x, y, w), starts, axis=0)

    for ids, j, sign in ((left, ja, -1), (right, jb, 1)):
        np.add.at(diag, ids, block(j, j))
        np.add.at(grad, ids, sign * block(j, e[:, :, None])[:, :, 0])
    offsets = np.r_[0, np.cumsum(np.bincount(left.astype(np.int64), minlength=count))]
    upper = sparse.bsr_matrix((-block(ja, jb), right, offsets), shape=shape)
    h = sparse.bsr_matrix((diag, np.arange(count), np.arange(count + 1)), shape=shape)
    return (h + upper + upper.T).tocsr(), grad.ravel()


def interpolate_q16(first, last, fraction):
    """Interpolate within one shot. Brown terms are blended at fixed pixel radius."""
    a, b = np.asarray(first, float), np.asarray(last, float)
    if a.shape != b.shape or not a.ndim or a.shape[-1] != 16:
        raise ValueError("Expected matching q16 arrays")
    t = np.broadcast_to(np.asarray(fraction, float), a.shape[:-1])[..., None]
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and (a[..., 6] > 0).all() and (b[..., 6] > 0).all()
            and ((t >= 0) & (t <= 1)).all()):
        raise ValueError("Invalid camera or interpolation fraction")
    out = a + t * (b - a)
    if not out.size:
        return out
    r0 = Rotation.from_rotvec(a[..., 3:6].reshape(-1, 3))
    r1 = Rotation.from_rotvec(b[..., 3:6].reshape(-1, 3))
    step = Rotation.from_rotvec((r1 * r0.inv()).as_rotvec() * t.reshape(-1, 1))
    out[..., 3:6] = (step * r0).as_rotvec().reshape(a.shape[:-1] + (3,))
    out[..., 6] = a[..., 6] * (b[..., 6] / a[..., 6]) ** t[..., 0]
    for i, power in ((7, 2), (8, 4), (11, 6), (12, 1), (13, 1)):
        left = a[..., i] * (out[..., 6] / a[..., 6]) ** power
        right = b[..., i] * (out[..., 6] / b[..., 6]) ** power
        out[..., i] = left + t[..., 0] * (right - left)
    out = np.where((t == 0) | np.all(a == b, axis=-1, keepdims=True), a, out)
    return np.where(t == 1, b, out)


@dataclass(frozen=True)
class MotionAxis:
    """Physical state indices, independent of presentation and shot order.

    time_ns is strictly increasing. order sorts *all* original layer rows
    stably, and sample_rows drops only repeated presentations of the same
    shot exposure. Simultaneous views still provide separate observations
    of a single body state. Camera parameters remain per shot.
    """

    time_ns: np.ndarray
    row_to_state: np.ndarray
    order: np.ndarray
    sample_rows: np.ndarray

    @property
    def seconds(self):
        t = self.time_ns / 1_000_000_000.
        if np.any(t[1:] <= t[:-1]):
            raise ValueError("Motion times are too close to represent in seconds")
        return t

    def to_layers(self, states):
        """Gather a state-valued result back to the original layer rows."""
        values = np.asarray(states)
        if not values.ndim or len(values) != len(self.time_ns):
            raise ValueError("Expected one value per distinct motion state")
        return values[self.row_to_state]


@dataclass(frozen=True, kw_only=True)
class _MotionColumns:
    # Keep the original seven positional columns (and old column enumerators)
    # unchanged. Legacy archives may omit this entire group.
    motion_tick: np.ndarray | None = None
    motion_rate: np.ndarray | None = None
    delay_ms: np.ndarray | None = None

    @property
    def has_motion_clock(self) -> bool:
        return self.motion_tick is not None

    @property
    def motion_ns(self) -> np.ndarray:
        """Per-layer action times, rounded once to ns, in presentation order.

        motion_rate is samples per second [numerator, denominator]. A positive
        delay means the displayed action was captured earlier. Absolute origin
        is that of the registered tick sequence. No PTS fallback is implied.
        """
        if not self.has_motion_clock:
            raise ValueError("No registered motion clock for this camera")
        num, den = map(int, self.motion_rate)
        period = Fraction(den * 1_000_000_000, num)
        try:
            return np.fromiter(
                (round(int(t) * period) - int(delay) * 1_000_000
                 for t, delay in zip(self.motion_tick, self.delay_ms)),
                dtype=np.int64, count=len(self.motion_tick))
        except OverflowError as exc:
            raise ValueError("Motion times exceed int64 nanoseconds") from exc


@dataclass(frozen=True)
class ExposureCamera(_MotionColumns):
    """One row per visible layer. PTS and time_base always refer to playback."""

    frame: np.ndarray
    pts: np.ndarray
    time_base: np.ndarray
    exposure_frame: np.ndarray
    shot: np.ndarray
    weight: np.ndarray
    c: np.ndarray

    @classmethod
    def load(cls, path: Path) -> ExposureCamera:
        with np.load(path, allow_pickle=False) as f:
            return cls.from_mapping(f)

    @classmethod
    def from_mapping(cls, arrays) -> ExposureCamera:
        """Accept camera fields from a larger registration without loading extras."""
        columns = {name: arrays[name] for name in cls.__annotations__}
        for name in _MotionColumns.__annotations__:
            if name in arrays:
                columns[name] = arrays[name]
        return cls(**columns)

    def __post_init__(self):
        n = len(self.frame)
        if (not n or self.c.shape != (n, 16) or self.time_base.shape != (2,)
                or np.any(self.time_base <= 0)
                or any(x.shape != (n,) for x in (self.frame, self.pts, self.shot,
                                                  self.weight, self.exposure_frame))):
            raise ValueError("Invalid exposure table dimensions")
        if any(x.dtype.kind not in "iu" for x in
               (self.frame, self.pts, self.time_base, self.exposure_frame)):
            raise ValueError("Use integer frame numbers and source PTS")
        if not np.isfinite(self.c).all() or np.any(self.c[:, 6] <= 0):
            raise ValueError("Invalid camera")
        df = np.diff(self.frame.astype(np.int64))
        dt = np.diff(self.pts.astype(np.int64))
        if (np.any((df < 0) | (df > 1)) or np.any(dt[df == 0] != 0)
                or np.any(dt[df == 1] <= 0)):
            raise ValueError("Missing frame or inconsistent PTS")
        starts = np.r_[0, np.flatnonzero(df) + 1]
        sums = np.add.reduceat(self.weight, starts)
        if np.any(self.weight <= 0) or not np.allclose(sums, 1., rtol=0, atol=1.e-7):
            raise ValueError("Invalid layer weights")
        if np.any((df == 0) & (np.diff(self.exposure_frame) != 0)):
            raise ValueError("Inconsistent exposure identity across layers")
        if any(getattr(self, key) is not None for key in _MotionColumns.__annotations__):
            for v, shape in ((self.motion_tick, (n,)), (self.motion_rate, (2,)),
                             (self.delay_ms, (n,))):
                if not isinstance(v, np.ndarray) or v.shape != shape or v.dtype.kind not in "iu":
                    raise ValueError("Expected integer motion_tick, motion_rate and delay_ms")
            if (self.motion_tick.dtype != np.int64 or self.delay_ms.dtype != np.int64
                    or np.any(self.motion_rate <= 0)):
                raise ValueError("Expected int64 ticks and delays and a positive motion rate")
            tick = self.motion_tick
            same = self.exposure_frame[1:] == self.exposure_frame[:-1]
            if np.any(tick[1:] < tick[:-1]) or np.any((tick[1:] == tick[:-1]) != same):
                raise ValueError("Motion ticks must increase once per distinct exposure")
            times = self.motion_ns
        for s in np.unique(self.shot):
            rows = np.flatnonzero(self.shot == s)
            if np.any(np.diff(self.frame[rows].astype(np.int64)) != 1):
                raise ValueError("Duplicate or discontinuous shot")
            ref = self.exposure_frame[rows]
            if (ref[0] != self.frame[rows[0]] or
                    np.any((ref[1:] != self.frame[rows[1:]]) & (ref[1:] != ref[:-1]))):
                raise ValueError("Unknown exposure reference")
            repeated = ref[1:] == ref[:-1]
            if np.any(self.c[rows[1:][repeated]] != self.c[rows[:-1][repeated]]):
                raise ValueError("Repeated exposure has conflicting cameras")
            if self.has_motion_clock:
                if np.any(self.delay_ms[rows] != self.delay_ms[rows[0]]):
                    raise ValueError("Motion delay must be constant within a shot")
                t = times[rows]
                if np.any((t[1:] <= t[:-1]) & ~repeated):
                    raise ValueError("Distinct shot exposures need increasing action times")

    def rows_at(self, pts: int) -> np.ndarray:
        """Return every layer of an exact native timestamp, without nearest snapping."""
        if not isinstance(pts, (int, np.integer)):
            raise TypeError("Expected integer PTS")
        start = np.searchsorted(self.pts, pts)
        stop = np.searchsorted(self.pts, pts, side="right")
        if start == stop:
            raise KeyError(pts)
        return np.arange(start, stop)

    def midpoints(self):
        """Return endpoint row indices, doubled native PTS and q16 within each shot."""
        groups = [np.flatnonzero(self.shot == s) for s in np.unique(self.shot)]
        i = np.concatenate([g[:-1] for g in groups])
        j = np.concatenate([g[1:] for g in groups])
        return (i, j, self.pts[i].astype(np.int64) + self.pts[j],
                interpolate_q16(self.c[i], self.c[j], .5))

    def motion_axis(self) -> MotionAxis:
        """Use this ordered, unique axis for fit variables and time derivatives."""
        t = self.motion_ns
        order = np.argsort(t, kind="stable")
        unique, inverse = np.unique(t, return_inverse=True)
        samples = order[self.frame[order] == self.exposure_frame[order]]
        return MotionAxis(unique, inverse.reshape(-1), order, samples)

    def motion_midpoints(self):
        """Return layer indices, doubled action ns and q16 at true shot midpoints.

        A repeated presentation adds no interval. Never interpolate between
        shots, even when two cameras cover overlapping physical times.
        """
        t = self.motion_ns
        first = self.frame == self.exposure_frame
        groups = [np.flatnonzero(first & (self.shot == s)) for s in np.unique(self.shot)]
        i = np.concatenate([g[:-1] for g in groups])
        j = np.concatenate([g[1:] for g in groups])
        try:
            twice = np.fromiter((int(t[a]) + int(t[b]) for a, b in zip(i, j)),
                                dtype=np.int64, count=len(i))
        except OverflowError as exc:
            raise ValueError("Doubled motion midpoint exceeds int64") from exc
        return i, j, twice, interpolate_q16(self.c[i], self.c[j], .5)
