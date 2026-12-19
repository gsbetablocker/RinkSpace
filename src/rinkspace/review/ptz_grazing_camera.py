"""Experimental relative-depth diagnostic for a calibrated, continuous PTZ camera.

A smooth response shared by a parent installation is evaluated on the PTZ
control net. It is an equivalent centre displacement, not a measured motion of
the head. The solver never assigns an independent displacement to a frame, a
shot, the board or an individual marking. Camera coordinates stay in scene units.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import BSpline

from .ptz_inputs import Camera, require


def weights(x, centres, width):
    require(width > 0, "positive kernel width")
    logits = -0.5 * ((x[:, None] - np.asarray(centres)) / width) ** 2
    a = np.exp(logits - logits.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def chart(ctrl, grid):
    """Partition of unity on (pan, log focal). No dependence on frame index."""
    p = weights(ctrl[:, 0], grid["pan"], grid["pan_width"])
    z = weights(ctrl[:, 2], grid["zoom"], grid["zoom_width"])
    return (p[:, :, None] * z[:, None, :]).reshape(len(p), -1)


@dataclass
class ResponseCamera(Camera):
    vertical: np.ndarray

    @cached_property
    def _height(self):
        require(
            self.vertical.shape == (len(self.ctrl),) and np.isfinite(self.vertical).all(),
            "invalid centre response",
        )
        return BSpline(np.arange(-2, len(self.ctrl) + 2, dtype=float), self.vertical, 3, extrapolate=False)

    def pose(self, core, times):
        result = super().pose(core, times)
        result["centre"][:, 2] += self._height((np.atleast_1d(times) - self.first) / self.dt)
        return result

    def project(self, core, index, world, jac=False, times=None):
        """Iterate the extra scalar translation around the native row root.

        If P is the implicit native projection, v = P_y(X - ez*h(t(v))).
        Correct the entire XYZ Jacobian by the scalar implicit denominator.
        Native status and a separate outer convergence test must both pass.
        """
        if not len(world):
            return super().project(core, index, world, jac, times)
        ref = self.time[index] if times is None else np.broadcast_to(times, (len(world),))
        xyz = np.array(world, dtype=float, copy=True)
        tau = self.rig[37]
        k = (ref - self.first) / self.dt
        scale = tau / (1079.0 * self.dt)
        shift = self._height(k)
        for step in range(8):
            xyz[:, 2] = world[:, 2] - shift
            q = super().project(core, index, xyz, True, times)
            u = k + (q["row"] - 539.5) * scale
            actual = self._height(u)
            gap = actual - shift
            if np.all((q["status"] != 0) | (abs(gap) < 2.0e-13)):
                break
            shift = actual
        J = q["jacobian_xyz"]
        dz = self._height(u, nu=1) * scale
        outer = J[:, 1, 2] * dz
        bad = ~np.isfinite(gap + outer) | (abs(gap) > 2.0e-12) | (abs(outer) > 0.25)
        q["status"][(q["status"] == 0) & bad] = -1
        q["response_error"] = gap
        q["response_slope"] = outer
        if jac:
            factor = dz / np.where(bad, 1.0, 1.0 + outer)
            J -= J[:, :, 2:] * J[:, 1:2, :] * factor[:, None, None]
        else:
            q.pop("jacobian_xyz")
        return q


def adjusted(c, grid, coefficients, metres):
    if not len(coefficients) or not np.any(coefficients):
        return c
    value = (chart(c.ctrl, grid) @ coefficients) * (0.01 / metres)
    return ResponseCamera(c.pts, c.rig, c.ctrl, c.time, c.first, c.dt, value)
