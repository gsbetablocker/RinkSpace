"""Open a registered programme trajectory on its original clock, in rink metres.

Both native representations keep their saved interpolation and complete footwear geometry.
The two shoes are ordered by anatomical side, left then right. Each landmark belongs
to the physical boot or runner. The collar is the structural opening of the boot.
Clothing coverage only affects which materials can be observed in the source image.
The runner centreline retains the material samples of the athlete's own assembly.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from rinkspace.io import sha256
from rinkspace.public_results import SCHEMA as PUBLIC_SCHEMA, public_result
from rinkspace.storage import AssetStore
from .body_clock import source_seconds, time_base
from .footwear_layout import OBSERVATION_LAYOUT, SKATE_NODE_NAMES
from .programme_world_motion import ProgrammeMotion


PROJECT = Path(__file__).resolve().parents[3]


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def programme_registration(index, programme, *, registered_reference=False):
    """Resolve the same programme and parameter identity used by the replay launcher."""
    index = Path(index).resolve()
    row = _read(index)["programmes"][programme]
    return _registration(index, programme, row, registered_reference)


def _registration(index, programme, row, registered_reference):
    path = index.parent / row["current"]
    record = _read(path)
    expected = row.get("registered_sha256", row["sha256"]) if registered_reference else row["sha256"]
    if (record.get("programme_id", record.get("programme")) != programme
            or record["sha256"] != expected):
        raise ValueError(f"Index and programme registration disagree: {programme}")
    return path, record


def indexed_parameter(index, programme):
    """Resolve and verify the *playing* parameter, including an activated continuation."""
    index = Path(index).resolve()
    document = _read(index)
    if document.get("schema") == PUBLIC_SCHEMA:
        result = public_result(index, programme)
        # Do not dereference absolute provenance paths from a different workstation.
        record = dict(result.record, parameters=str(result.motion), runtime_parameters=None)
        return result.registration, record, result.motion
    row = document["programmes"][programme]
    continuation = document.get("schema") == "rinkspace.body-fit-continuation.v1"
    path, record = _registration(index, programme, row, continuation)
    store = AssetStore(PROJECT)
    if not continuation:
        parameter = store.resolve(record.get("parameters") or record["parameter"], base=path.parent)
        if sha256(parameter) != record["sha256"]:
            raise ValueError(f"Changed registered body parameters: {parameter}")
        return path, record, parameter

    parameter = checked_working_parameter(store.data / "events" / index.parent.name, row, record, programme)
    return path, record, parameter


def checked_working_parameter(event_data, row, record, programme):
    """Check the native parameter and any working update against its registered reference."""
    parameter = (event_data / row["parameter"]).resolve()
    if (row["registered_sha256"] != record["sha256"] or row["source_sha256"] != record["source"]["sha256"]
            or sha256(parameter) != row["sha256"]):
        raise ValueError(f"Working trajectory does not match its source or checked result: {programme}")
    if row["sha256"] != record["sha256"]:
        receipt = _read(event_data / row["fit_report"])
        if (receipt.get("registered_reference_sha256") != record["sha256"]
                or receipt.get("parameter_sha256") != row["sha256"]
                or receipt.get("status") != "candidate_for_source_review"):
            raise ValueError(f"Working trajectory differs from the checked fit: {programme}")
    return parameter


def trajectory_kind(archive):
    """Identify the saved state without converting its body, skate geometry or curves."""
    fields = set(archive.files)
    if {"local_quaternion", "pelvis_world_m"} <= fields:
        return "world"
    if {"absolute_position_controls", "absolute_rotation_controls"} <= fields:
        return "absolute"
    if "metadata" in fields:
        from .mounted_checkpoint import SCHEMA
        if json.loads(str(archive["metadata"])).get("schema") == SCHEMA:
            return "mounted"
    raise ValueError("Unsupported body trajectory representation")


class RegisteredMotion:
    """One programme binding for fitting and replay. Times are absolute source seconds."""

    @classmethod
    def from_index(cls, index, programme):
        path, record, parameter = indexed_parameter(index, programme)
        return cls(path, record, candidate=parameter)

    @classmethod
    def from_registration(cls, path, *, candidate=None):
        """An explicit candidate shares the registered source, camera and exposure clock."""
        path = Path(path).resolve()
        return cls(path, _read(path), candidate=candidate)

    def __init__(self, path, record, *, candidate=None):
        self.registration = path
        self.record = record
        self.programme = record.get("programme_id") or record["programme"]
        store = AssetStore(PROJECT)
        registered = store.resolve(record.get("parameters") or record["parameter"], base=path.parent)
        parameter = registered if candidate is None else Path(candidate).resolve()
        if parameter.is_dir():
            parameter = parameter / "candidate.npz"
        self.parameter = parameter
        self.parameter_sha256 = sha256(parameter)
        registered_paths = [registered]
        if record.get("runtime_parameters"):
            registered_paths.append(store.resolve(record["runtime_parameters"], base=path.parent))
        if parameter in registered_paths and self.parameter_sha256 != record["sha256"]:
            raise ValueError(f"Changed registered body parameters: {parameter}")
        mounted_checkpoint = None
        with np.load(parameter, allow_pickle=False) as archive:
            kind = trajectory_kind(archive)
            self._mounted = kind != "world"
            if kind == "world":
                self.native = ProgrammeMotion(dict(archive))
            elif kind == "mounted":
                mounted_checkpoint = dict(archive)
        if mounted_checkpoint is not None:
            from .mounted_checkpoint import open_packet
            metadata = json.loads(str(mounted_checkpoint["metadata"]))
            self.native = open_packet(mounted_checkpoint, programme=self.programme)
            packet = self.native.ref.p
            source_hash = metadata["source_sha256"]
            camera_hash = metadata["camera_sha256"]
        elif self._mounted:
            from .mounted_programme_motion import MountedProgrammeMotion

            runtime = store.resolve(record["runtime"], base=path.parent)
            inputs = record.get("model", {})
            if parameter != registered and parameter.parent != runtime:
                evidence, modes = parameter.parent / "source.json", parameter.parent / "modes.npz"
            else:
                def asset(key, name):
                    identity = inputs.get(key)
                    if not identity:
                        return runtime / name
                    result = store.resolve(identity["path"], base=runtime, must_exist=True)
                    if sha256(result) != identity["sha256"]:
                        raise ValueError(f"Changed registered {key}: {result}")
                    return result

                evidence = asset("candidate_source", "source.json")
                modes = asset("rig_modes", "modes.npz")
            # The programme owns its prepared reference, including its compact body and rig.
            programme_dir = next((p for p in path.parents if p.name == self.programme
                                  and p.parent.name == "programmes"), None)
            if programme_dir is None:
                raise ValueError(f"Cannot locate programme's prepared body from {path}")
            data_programme = store.data / "events" / programme_dir.parent.parent.name / "programmes" / self.programme
            attachment = _read(evidence).get("native_preparation", {})
            if "prepared" in attachment:
                prepared = store.resolve(attachment["prepared"], base=evidence.parent, must_exist=True)
                for name, key in (("input.npz", "input_sha256"), ("initial.npz", "initial_sha256"),
                                  ("fixed_binding.npz", "fixed_binding_sha256")):
                    if sha256(prepared/name) != attachment[key]:
                        raise ValueError(f"Changed native programme preparation: {prepared/name}")
            elif (evidence.parent/"input.npz").is_file() and "native_preparation" in _read(evidence):
                prepared = evidence.parent
            else:
                prepared = store.resolve(data_programme / "source_work/body_prepared", must_exist=True)
            self.native = MountedProgrammeMotion(prepared, evidence, parameter, modes)
            packet = self.native.ref.p
            source_hash = self.native.ref.source_document["source_sha256"]
            camera_hash = self.native.camera_info["state_sha256"]
        else:
            packet = self.native.packet
            source_hash = str(packet["source_sha256"])
            camera_hash = str(packet["camera_sha256"])
        registered_camera = record.get("camera_sha256")
        if not registered_camera and isinstance(record.get("camera"), dict):
            registered_camera = record["camera"].get("sha256")
        if (source_hash != record["source"]["sha256"] or
                (registered_camera and camera_hash != registered_camera)):
            raise ValueError(f"Body trajectory source or camera differs from {path}")
        self.pts = np.asarray(packet["pts"])
        self.time_base = time_base(packet)
        if (self.time_base != time_base(record) or self.pts.ndim != 1 or self.pts.dtype.kind not in "iu"
                or len(self.pts) != record["frames"] or len(self.pts) < 2
                or self.pts[[0, -1]].tolist() != record["source_pts"]
                or np.any(self.pts[1:] <= self.pts[:-1])):
            raise ValueError(f"Body trajectory does not match the registered source clock: {path}")
        if candidate is not None and not self._mounted and parameter not in registered_paths:
            with np.load(registered, allow_pickle=False) as original:
                if "pts" in original.files and not np.array_equal(self.pts, original["pts"]):
                    raise ValueError(f"Candidate exposure timestamps differ from {registered}")
        self.times = source_seconds(packet)
        self.camera_sha256 = camera_hash
        self.source_sha256 = source_hash

    def _seconds(self, seconds):
        times = np.atleast_1d(np.asarray(seconds, dtype=float))
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or np.any(times < self.times[0]) or np.any(times > self.times[-1])):
            raise ValueError(f"Expected source seconds within [{self.times[0]}, {self.times[-1]}]")
        return times

    def pose(self, seconds):
        """Return world positions and orientations of the 22 body joints used by the fitter."""
        times = self._seconds(seconds)
        if self._mounted:
            return self.native.pose(times)
        state = self.native(times)
        return state["joints"][:, :22], state["rotations"][:, :22]

    def pose_and_blade_edges(self, seconds):
        """Return the body pose and both physical edges of each runner in rink metres."""
        times = self._seconds(seconds)
        if self._mounted:
            return self.native.pose_and_blade_edges(times)
        joints, rotations = self.pose(times)
        edges = self.native.packet["skate_edge_local_m"]
        world = joints[:, [7, 8], None, None] + np.einsum(
            "nfij,fekj->nfeki", rotations[:, [7, 8]], edges)
        return joints, rotations, world

    def __call__(self, seconds):
        """Return all joints, world rotations, six nodes per shoe, runner centreline and COM."""
        times = self._seconds(seconds)
        if self._mounted:
            return self.native.kinematics(times)
        state = self.native(times)
        if "skate_edge_local_m" in self.native.packet:
            line = self.native.packet["skate_edge_local_m"].mean(axis=1)
            ankles = [7, 8]
            state["blade_centerline"] = state["joints"][:, ankles, None] + np.einsum(
                "nfij,fkj->nfki", state["rotations"][:, ankles], line)
        # Older world packets only register the six nodes. Do not invent an edge curve.
        return state

    def at_pts(self, pts):
        """Integer source ticks may address native exposures or the times between them."""
        ticks = np.asarray(pts)
        if ticks.dtype.kind not in "iu":
            raise ValueError("Expected integer source PTS")
        return self(source_seconds({"time_base": self.time_base}, ticks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("programme")
    parser.add_argument("--pts", nargs="+", type=int)
    args = parser.parse_args()
    motion = RegisteredMotion.from_index(args.index, args.programme)
    result = dict(programme=motion.programme, parameter_sha256=motion.parameter_sha256,
                  source_sha256=motion.source_sha256, camera_sha256=motion.camera_sha256,
                  time_base=motion.time_base, source_pts=motion.pts[[0, -1]].tolist(),
                  exposures=len(motion.pts))
    if args.pts:
        state = motion.at_pts(args.pts)
        result.update(sample_pts=args.pts, com_m=state["com"].tolist(),
                      foot_order=OBSERVATION_LAYOUT.sides, shoe_node_names=SKATE_NODE_NAMES,
                      shoe_nodes_m=state["skates"].tolist())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
