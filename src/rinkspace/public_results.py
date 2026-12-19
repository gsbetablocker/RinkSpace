"""Portable result bindings. Never substitute a workstation's active run."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path, PureWindowsPath

import numpy as np

SCHEMA = "rinkspace.public-results.v1"


def _document(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or PureWindowsPath(name).anchor or ".." in PureWindowsPath(name).parts:
        raise ValueError(f"Expected a relative result path: {name}")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside the result directory: {name}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing public result file: {path}. Check the sparse checkout selection.")
    return path


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def _interval(value, label, *, integer=False):
    pair = np.asarray(value)
    kinds = "iu" if integer else "iuf"
    if (pair.shape != (2,) or pair.dtype.kind not in kinds or not np.isfinite(pair).all()
            or pair[0] > pair[1]):
        raise ValueError(f"Invalid {label} interval")
    return pair


def _time_base(value):
    pair = np.asarray(value)
    if pair.shape != (2,) or pair.dtype.kind not in "iu" or np.any(pair <= 0):
        raise ValueError("Expected two positive integers for time_base")
    return pair.tolist()


def validate_inputs(packet, events: dict, programme: str | None = None, *, registration=None):
    """Validate identities before any clock conversion or metric computation.

    Synthetic packets can omit source identities. Published motion and annotation
    files must share the same source. Older annotations use programme/time_base.
    """
    if not isinstance(events, dict):
        raise ValueError("Expected an event annotation object")
    ticks = np.asarray(packet["pts"])
    if (ticks.ndim != 1 or ticks.dtype.kind not in "iu" or len(ticks) < 2
            or np.any(ticks[1:] <= ticks[:-1])):
        raise ValueError("Expected strictly increasing integer source PTS")
    tb = _time_base(packet["time_base"])
    source = str(packet.get("source_sha256", ""))
    if ("source_sha256" in events or (source and events)) and events.get("source_sha256") != source:
        raise ValueError("Annotation source_sha256 does not match motion source_sha256")
    ids = {str(value) for value in (programme, packet.get("programme_id"),
                                    events.get("programme_id"), events.get("programme")) if value is not None}
    if len(ids) > 1:
        raise ValueError("Conflicting programme IDs in motion, annotations or requested programme")
    for key in ("source_time_base", "time_base"):
        if key in events and _time_base(events[key]) != tb:
            raise ValueError(f"Annotation {key} does not match motion time_base")

    if registration is not None:
        if not source or registration["source"]["sha256"] != source:
            raise ValueError("Registration source_sha256 does not match motion")
        if registration["camera_sha256"] != str(packet["camera_sha256"]):
            raise ValueError("Registration camera_sha256 does not match motion")
        if (_time_base(registration["source_time_base"]) != tb
                or registration["frames"] != len(ticks)
                or registration["source_pts"] != ticks[[0, -1]].tolist()):
            raise ValueError("Motion does not match the registered source clock")

    # Synthetic inputs without a source use open-ended segmentation masks.
    if not source and registration is None:
        return

    # Only ranges consumed by the report. Ancillary review windows may extend
    # beyond the body fit. Retain fractional source seconds between exposures.
    for group in ("flights", "rotations", "spin_holds", "step_sequences"):
        rows = events.get(group, [])
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Expected a list of annotations for {group}")
        for row in rows:
            for key, pts_key in (("range", "pts_range"), ("takeoff", "takeoff_pts"), ("landing", "landing_pts")):
                if key not in row and pts_key not in row:
                    continue
                real = None
                if key in row:
                    real = _interval(row[key], key).astype(float) * tb[1] / tb[0]
                    if real[0] < int(ticks[0]) - 1e-6 or real[1] > int(ticks[-1]) + 1e-6:
                        raise ValueError(f"{group}.{key} outside motion source PTS")
                if pts_key in row:
                    span = _interval(row[pts_key], pts_key, integer=True)
                    if span[0] < ticks[0] or span[1] > ticks[-1]:
                        raise ValueError(f"{group}.{pts_key} outside motion source PTS")
                    if real is not None and np.any(np.abs(real - span) > 0.5):
                        raise ValueError(f"{group}.{pts_key} disagrees with source seconds")


@dataclass(frozen=True)
class PublicResult:
    registration: Path
    record: dict
    motion: Path
    events: Path
    camera: Path
    events_sha256: str


def public_result(index: Path, programme: str) -> PublicResult:
    """Check one published result using files relative to the event index only."""
    index = Path(index).resolve()
    document = _document(index)
    if document.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}. A workstation continuation index is not a public snapshot.")
    if programme not in document["programmes"]:
        raise ValueError(f"Unknown programme {programme}. Available: {', '.join(document['programmes'])}")
    row = document["programmes"][programme]
    registration = _file(index.parent, row["current"])
    record = _document(registration)
    if (record["programme_id"] != programme or record.get("withdrawn")
            or record["sha256"] != row["sha256"]
            or record["designation"]["parameter_sha256"] != row["sha256"]):
        raise ValueError(f"Invalid or withdrawn programme registration: {registration}")

    motion = _file(index.parent, row["parameter"])
    events = _file(index.parent, row["events"])
    camera_record = _document(_file(index.parent, row["camera_registration"]))
    camera = _file(index.parent, row["camera_parameter"])
    if (camera_record["programme_id"] != programme
            or camera_record["source"]["sha256"] != record["source"]["sha256"]
            or camera_record["camera"]["sha256"] != record["camera_sha256"]):
        raise ValueError(f"Camera registration does not match {programme}")
    _verify(camera, record["camera_sha256"])
    _verify(motion, row["sha256"])
    _verify(events, row["events_sha256"])
    annotations = _document(events)
    if not annotations.get("source_sha256"):
        raise ValueError("Missing annotation source_sha256")
    with np.load(motion, allow_pickle=False) as archive:
        validate_inputs(archive, annotations, programme, registration=record)
    return PublicResult(registration, record, motion, events, camera, row["events_sha256"])
