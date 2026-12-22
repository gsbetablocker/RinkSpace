"""Real, non-uniform rigid sweeps and bounded exposure/midpoint surface inspection."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np

from rinkspace.local_refinement.contracts import spans, require
from .local_refinement_verify import grid_plan
from .programme_world_motion import ProgrammeMotion


def lattice(ns, domain=None):
    """Emit each shared endpoint once, keeping the exact local denominator per interval."""
    plan = grid_plan([int(x) for x in ns], domain)
    for component in plan["ranges"]:
        lo, hi = component["start"], component["end"]
        intervals = np.arange(lo, hi + 1)
        widths = ns[intervals + 1] - ns[intervals]
        n = (widths + 99999) // 100000
        prefix = np.r_[0, n.cumsum()]
        yield intervals, n, prefix


def rigid_sweep(camera, packet, domain=None, *, batch=620, progress=None):
    from . import programme_clearance as clearance

    motion = ProgrammeMotion.from_exposures(camera, packet)
    ns = packet["motion_state_ns"]
    plan = grid_plan(ns.tolist(), domain)
    hits = []
    count = 0
    low = float("inf")
    start = perf_counter()
    for intervals, n, prefix in lattice(ns, domain):

        def source(index):
            k = min(int(prefix.searchsorted(index, side="right")) - 1, len(n) - 1)
            i = int(intervals[k])
            return dict(
                left_state=i, right_state=i + 1, numerator=int(index - prefix[k]), denominator=int(n[k])
            )

        def stream():
            for pos in range(0, int(prefix[-1]) + 1, batch):
                ticks = np.arange(pos, min(pos + batch, int(prefix[-1]) + 1))
                group = np.minimum(prefix.searchsorted(ticks, side="right") - 1, len(n) - 1)
                local = ticks - prefix[group]
                left = intervals[group]
                fraction = local / n[group]
                sample = left + fraction
                t = motion.times[left] + fraction * (motion.times[left + 1] - motion.times[left])
                state = motion(t)
                joints = state["joints"][:, :22]
                yield ticks, (
                    joints,
                    joints[:, 7:9],
                    state["rotations"][:, 7:9],
                    clearance.mesh_samples(packet, sample),
                )
                if progress and pos // batch % 100 == 0:
                    progress(count + len(ticks) + pos, plan["expected_samples"])

        # Ordinals keep the public crossing detector continuous at changes of density.
        result = clearance.checks(stream(), 1, own_boot=True)
        low = min(low, result["low"])
        count += result["n"]
        for name, values in result["hits"].items():
            if values:
                hits.append(
                    dict(kind=name, count=len(values), first=source(values[0]), last=source(values[-1]))
                )
    require(count == plan["expected_samples"], "missing rigid sample")
    return dict(
        plan,
        unique_samples=count,
        own_boot=True,
        minimum_solid_height_mm=low * 1000,
        hard_hit_count=sum(v["count"] for v in hits),
        hits=hits,
        elapsed_s=perf_counter() - start,
    )


class IndexedSurface:
    def __init__(self, vertices, ids, n):
        self.vertices = vertices
        self.mapping = {int(s): j for j, s in enumerate(ids)}
        self.shape = (n, *vertices.shape[1:])

    def __getitem__(self, k):
        return self.vertices[self.mapping[int(k)]]


def surface_sweep(camera, packet, domain, root, identity, *, device="cpu", batch=48, progress=None):
    from .exposure_body_review import surface_hot_cache
    from .programme_world_surface_review import exposure_surface_check, interval_ticks
    from .programme_world_contacts import layered_witnesses

    start = perf_counter()
    n = len(packet["motion_state_ns"])
    values = sorted(set(range(n - 1) if domain is None else domain))
    require(values and 0 <= values[0] <= values[-1] < n - 1, "surface domain")
    curves = {}
    # This directory is owned by this call. A failed scan cannot alias an older skin.
    with tempfile.TemporaryDirectory(dir=root, prefix="surface-") as scratch:
        marker = Path(scratch) / "identity"
        marker.write_text(identity, encoding="ascii")
        for name, frac in (("exposure", 0.0), ("midpoint", 0.5)):
            ids = np.array(values if frac else sorted(set(values) | {k + 1 for k in values}))
            ticks = interval_ticks(packet, ids, frac)
            path = surface_hot_cache(
                camera, packet, marker, scratch, max_slots=2, batch=batch, sample_ns=ticks, device=device
            )
            mm = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                view = IndexedSurface(mm, ids, n - int(frac > 0))
                if progress:
                    progress(name, len(ids))
                result = exposure_surface_check(
                    camera, packet, view, indices=ids, fraction=frac, parameter_sha256=identity
                )
                require(
                    len(result["state"]) == len(ids) and np.isfinite(result["skin_floor"]).all(),
                    "surface coverage",
                )
                summary = dict(
                    n=len(ids),
                    crossings=int(result["counts"].sum()),
                    max_mm=0.0,
                    open_flags=0,
                    peak=None,
                    topology=result["topology_sha256"],
                    contacts=[],
                )
                if summary["crossings"]:
                    witness = layered_witnesses(camera, packet, view, result)
                    dist = witness["depth"] * 1000
                    require(np.isfinite(dist).all(), "surface distance")
                    summary["open_flags"] = len(witness["open_patch_flags"])
                    chosen = {}
                    for i, d in enumerate(dist):
                        state = int(witness["state"][i])
                        parts = [str(witness["parts"][u]) for u in witness["groups"][i]]
                        code = (state, tuple(sorted(parts)))
                        if code not in chosen or d > chosen[code]["mm"]:
                            chosen[code] = dict(state=state, parts=parts, mm=float(d))
                    summary["contacts"] = list(chosen.values())
                    if chosen:
                        summary["peak"] = max(chosen.values(), key=lambda x: x["mm"])
                        summary["max_mm"] = summary["peak"]["mm"]
                curves[name] = summary
            finally:
                mm._mmap.close()
    return dict(curves, elapsed_s=perf_counter() - start)


def surface_gate(surface, policy):
    return [kind for kind in ("exposure", "midpoint") if surface[kind]["max_mm"] > policy["soft_mm"]]


def screening(camera, packet, domain, policy, folder, identity, device):
    from . import programme_clearance as clearance

    start = perf_counter()
    hits = []
    low = float("inf")
    for part in spans(domain):
        result = clearance.exposure_checks(
            camera, packet, policy["screen_steps"], start=part["start"], stop=part["end"] + 1
        )
        low = min(low, result["low"] * 1000)
        hits.extend(
            dict(name=key, count=len(indices), first=float(indices[0]))
            for key, indices in result["hits"].items()
            if indices
        )
    surface = surface_sweep(camera, packet, domain, folder, identity, device=device)
    failures = surface_gate(surface, policy)
    if hits:
        failures.append("rigid")
    if low < policy["floor_mm"]:
        failures.append("ice")
    return dict(low_mm=low, hits=hits, surface=surface, failures=failures, elapsed_s=perf_counter() - start)


def palm_guard(camera, parent, packet, domain, root, side, *, device="cpu"):
    """Bound movement on the actual two hand meshes, including intermediate times."""
    from .exposure_body_review import SMPLX_MODEL, surface_hot_cache
    from .programme_grasp import palm_skin
    from rinkspace.local_refinement.workflow import _array_digest

    clock = parent["motion_state_ns"]
    ids = np.array(sorted(domain))
    require(len(ids) and ids.min() >= 0 and ids.max() + 1 < len(clock), "palm guard domain")
    ticks = np.unique(np.r_[clock[ids], clock[ids + 1], clock[ids] + np.diff(clock)[ids] // 2])
    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        template = model["v_template"] + model["shapedirs"][:, :, :10] @ parent["betas"]
        hands = [palm_skin(template, parent["rest"], b, model["weights"]) for b in range(2)]
    result = dict(samples=len(ticks), side=side)
    with tempfile.TemporaryDirectory(dir=root, prefix="palm-") as tmp:
        meshes = []
        try:
            for i, obj in enumerate([parent, packet]):
                ref = Path(tmp) / str(i)
                ref.write_text(_array_digest(obj), encoding="ascii")
                file = surface_hot_cache(camera, obj, ref, tmp, max_slots=2, sample_ns=ticks, device=device)
                meshes.append(np.load(file, mmap_mode="r", allow_pickle=False))
            for b, (ix, labels, palms, _) in enumerate(hands):
                diff = np.linalg.norm(meshes[0][:, ix] - meshes[1][:, ix], axis=-1) * 1000
                require(np.isfinite(diff).all(), "nonfinite hand surface")
                fingers = (labels >= 25 + 15 * b) & (labels < 40 + 15 * b)
                result["LR"[b]] = dict(
                    palm_mm=float(diff[:, palms].max()),
                    fingers_mm=float(diff[:, fingers].max()),
                    max_mm=float(diff.max()),
                    peak_ns=int(ticks[diff.max(1).argmax()]),
                    vertices=len(ix),
                )
        finally:
            for mesh in meshes:
                mesh._mmap.close()
    return result
