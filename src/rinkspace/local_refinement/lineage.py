"""Verify pinned, immutable local-refine inputs by replay, never import archived code."""

from pathlib import Path
from .ledger import open_run
from .contracts import require
from .workflow import _array_digest


def reconstruct(origin):
    from .execution import replay
    from calibration.program_tracking.body_tracking.local_refinement_splice import load_packet

    prior = origin["run"]
    run = open_run(Path(prior["path"]), archived=prior)
    require(
        run["binding"]["parent_sha256"] == origin["base_sha256"]
        and Path(run["binding"]["parent"]).resolve() == Path(origin["base"]).resolve(),
        "unexpected ancestor",
    )
    _, result, _, patch, stamp = replay(run)
    packet = origin["packet"]
    require(
        patch["output"]["sha256"] == packet["sha256"]
        and origin["digest"] == stamp
        and _array_digest(load_packet(packet["path"], packet["sha256"])) == stamp,
        "unrelated child",
    )
    return result


def attach(binding, origin, data_root):
    require(
        binding["replay_allowed"]
        and binding["parent_sha256"] == origin["base_sha256"]
        and Path(binding["parent"]).resolve() == Path(origin["base"]).resolve(),
        "wrong registration",
    )
    packet = origin["packet"]
    data_path = Path(packet["path"]).resolve().relative_to(data_root.resolve())
    old = open_run(Path(origin["run"]["path"]), archived=origin["run"])
    for key in ("camera", "adapter", "counts", "time_base", "packet_axis"):
        require(binding[key] == old["binding"][key], "ancestor binding changed")
    reconstruct(origin)
    for item in (packet, origin["run"], origin["fk"]):
        binding["inputs"][str(Path(item["path"]).resolve())] = item["sha256"]
    binding.update(
        parent=packet["path"], parent_sha256=packet["sha256"], data_path=data_path.as_posix(), lineage=origin
    )
