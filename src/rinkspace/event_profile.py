"""Explicit, project-relative event bindings for geometry, units and replay.

Legacy no-argument callers use the repository's frozen selector. A wheel or a
sparse report checkout can operate without any configured event.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath

PROJECT = Path(__file__).resolve().parents[2]
CURRENT_POLICY = "rinkspace.curve_measurement.v3"


def _under(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or PureWindowsPath(name).anchor or ".." in PureWindowsPath(name).parts:
        raise ValueError(f"Expected a relative profile path, got {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Profile path leaves its root: {name}")
    return path


@dataclass(frozen=True)
class EventProfile:
    directory: Path
    measurement_policy_id: str
    metric_scale: Path | None
    viewer_config: Path | None
    viewer_identity: Path | None

    @property
    def event_id(self) -> str:
        return self.directory.name

    @property
    def project(self) -> Path:
        return self.directory.parent.parent

    @classmethod
    def load(cls, path: str | Path) -> EventProfile:
        path = Path(path).resolve(strict=True)
        root = path.parent
        doc = json.loads(path.read_bytes())
        if (doc.get("schema") != "rinkspace.event-profile.v1" or root.parent.name != "events"
                or doc.get("event_id") != root.name):
            raise ValueError(f"Event profile does not match its event directory: {path}")
        policy = doc.get("measurement_policy_id", CURRENT_POLICY)
        if policy != CURRENT_POLICY and (path != _LEGACY_PATH or not isinstance(policy, str) or not policy):
            raise ValueError("Unknown measurement policy for this event")

        def optional(key):
            return _under(root, doc[key]) if key in doc else None

        viewer, identity = optional("viewer_config"), optional("viewer_identity")
        if identity is not None and (viewer is None or identity.parent != viewer.parent):
            raise ValueError("Viewer identity must belong to the configured programme")
        if viewer is not None and viewer.parent.parent != root / "programmes":
            raise ValueError("Viewer config must belong to an event programme")
        return cls(root, policy, optional("metric_scale"), viewer, identity)


# Keep original source paths and IDs for callers predating event profiles.
_SELECTOR = PROJECT / "configs/legacy_event.json"
_binding = json.loads(_SELECTOR.read_bytes()) if _SELECTOR.is_file() else {}
_LEGACY_PATH = _under(PROJECT, _binding["profile"]) if _binding else None
LEGACY_SCALE = _under(PROJECT, _binding["metric_scale"]) if _binding else None
LEGACY = EventProfile.load(_LEGACY_PATH) if _LEGACY_PATH and _LEGACY_PATH.is_file() else None


def resolve_profile(profile: EventProfile | str | Path | None) -> EventProfile:
    if profile is not None:
        return profile if isinstance(profile, EventProfile) else EventProfile.load(profile)
    if LEGACY is None:
        raise ValueError("Supply an event profile or check out the legacy profile from configs/legacy_event.json")
    return LEGACY
