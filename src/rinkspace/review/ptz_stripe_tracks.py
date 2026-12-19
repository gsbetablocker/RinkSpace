"""Re-read the same physical stations on a native, shot-local exposure grid."""
from __future__ import annotations

import numpy as np

from . import ptz_ice_segments as reader
from .ptz_geometry import field
from .ptz_ice_segments import HALO
from .ptz_inputs import cameras, frames, require
from .ptz_pixels import people

REASONS = ("missing_trace", "incomplete_arms")
CENTRE = 36
OFFSETS = np.arange(-CENTRE, CENTRE+1)*10.


def window(frame, size):
    times = frame[:, None]+np.arange(-HALO, HALO+1)
    times[(times < 0) | (times >= size)] = -1
    return times


def sites(f, c, frame, paths, station):
    """Space the probes in pixels at nomination time, then retain fixed field coordinates."""
    ends = np.empty((len(frame), 2, 3))
    for p in np.unique(paths):
        path = f.paths[f.keys[p]]
        require(path["kind"] == 0 and path["layer"] == "ice", "straight ice carrier required")
        ends[paths == p] = np.reshape(path["parameters"], (2, 3))
    direction = ends[:, 1]-ends[:, 0]
    xyz = ends[:, 0]+station[:, None]*direction
    centre = c.project(f.core, frame, xyz, jac=True)
    slope = np.einsum("ijk,ik->ij", centre["jacobian_xyz"], direction)
    speed = np.linalg.norm(slope, axis=1)
    require(not centre["status"].any() and (speed > 1.).all(), "invalid stripe projection")
    s = station[:, None]+OFFSETS/speed[:, None]
    world = ends[:, None, 0]+np.clip(s, 0., 1.)[:, :, None]*direction[:, None]
    return s, world, direction


def capture(job, prior, positions, offset=0.):
    """Only direct YUV profiles are observations. No filling missing times or masked pixels."""
    w, _, qual, _, _, cfg, *_ = job[0][0]
    c, f = cameras(w)[0], field(w)
    rows, path, frame, station = (prior[k][positions] for k in ("row", "rival", "frame", "station"))
    require(np.array_equal(c.pts[frame], prior["pts"][positions]), "native exposure mismatch")
    times = window(frame, len(c.pts))
    wanted = np.zeros(len(c.pts), bool)
    wanted[times[times >= 0]] = True
    s, world, direction = sites(f, c, frame, path, station)
    boxes, _ = people(w, c.pts)
    with np.load(qual/"profiles.npz") as z:
        timer = z["timer_on"]
    seen = np.zeros_like(wanted)
    data = {}
    for lo, hi in reader.intervals(wanted):
        for j, planes, gate in frames(w, c.pts[lo:hi]):
            i = lo+j
            if not wanted[i]:
                continue
            require(not seen[i], "duplicate exposure")
            seen[i] = True
            ii, tt = np.nonzero(times == i)
            pos = world[ii].reshape(-1, 3)
            result = c.project(f.core, np.full(len(pos), i), pos, jac=True)
            valid = ((result["status"] == 0) & (s[ii].ravel() >= 0.) & (s[ii].ravel() <= 1.))
            along = np.einsum("ijk,ik->ij", result["jacobian_xyz"], np.repeat(direction[ii], len(OFFSETS), 0))
            normals = along[:, ::-1]*[-1., 1.]/np.maximum(1.e-9, np.linalg.norm(along, axis=1)[:, None])
            base = result["uv"].copy()
            base[~valid], normals[~valid] = -1., 0.
            base += offset*normals
            exclude = w["hud"]+list(boxes[i])
            if timer[i]:
                exclude.append(cfg["timer_xyxy"])
            if gate:
                exclude.append(gate["xy_bounds"])
            sample = reader.measure(planes, np.c_[np.zeros((len(pos), 2)), base, normals], exclude)
            sample.update(base=base, normal=normals, projected=valid)
            for k, a in sample.items():
                shape = (len(OFFSETS),)+a.shape[1:]
                if k not in data:
                    data[k] = np.zeros(times.shape+shape, a.dtype)
                data[k][ii, tt] = a.reshape((len(ii),)+shape)
    require(np.array_equal(wanted, seen) and not data["live"][times < 0].any(), "incomplete exposure grid")
    return dict(pts=c.pts, sampled=seen, positions=positions, row=rows, path=path, times=times,
                s=s, offset=offset, **data)
