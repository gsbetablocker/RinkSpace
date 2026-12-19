"""Event isolation without a registered film, athlete, GPU or viewer window."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.domain.field_model import build_model
from rinkspace.domain.measurement import (
    POLICY_ID, MeasurementPolicyError, assess_measurement_binding, validate_scene_measurements,
)
from rinkspace.event_profile import CURRENT_POLICY, EventProfile, resolve_profile
from rinkspace.metric_scale import DEFAULT_SCALE, AssumedMetricScale, build_uniform_scale_manifest
from rinkspace.viewer3d.data import ResultCatalog, uses_legacy_presentation


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf8")
    return path


@pytest.fixture
def other(tmp_path):
    event = tmp_path / "events" / "second_rink"
    return write(event / "profile.json", {
        "schema": "rinkspace.event-profile.v1", "event_id": event.name,
        "metric_scale": "model_constraints/scale.json",
        "viewer_config": "programmes/sample/view.json",
    })


def test_legacy_identifiers_and_paths_are_preserved():
    legacy = resolve_profile(None)
    assert legacy.event_id == "ankara_2026"
    assert legacy.measurement_policy_id == POLICY_ID == "ankara_2026.curve_measurement.user_20261024.v3"
    assert DEFAULT_SCALE == legacy.project / "configs/rink_model/ankara_2026_metric_scale_assumed_v1.json"
    home = legacy.directory / "programmes/okada_mei_sp"
    assert legacy.viewer_config == home / "viewer3d_s01.json"
    assert legacy.viewer_identity == home / "body_s01_joint_candidate_20261029.npz"


def test_legacy_viewer_layout_does_not_follow_a_programme_to_another_event(other):
    old = resolve_profile(None)
    catalog = SimpleNamespace(config={"programme": old.viewer_config.parent.name})
    assert uses_legacy_presentation(catalog)
    catalog.config["event"] = "second_rink"
    assert not uses_legacy_presentation(catalog)
    del catalog.config["event"]
    catalog.profile = EventProfile.load(other)
    assert not uses_legacy_presentation(catalog)


def test_an_explicit_viewer_config_cannot_borrow_a_foreign_warning_table():
    catalog = ResultCatalog.__new__(ResultCatalog)
    catalog.profile = None
    catalog.config = dict(event="second_rink", programme=resolve_profile(None).viewer_config.parent.name)
    with pytest.raises(ValueError, match="different event"):
        catalog.source_identity()


def test_explicit_event_owns_policy_and_geometry(other):
    event = EventProfile.load(other)
    assert event.measurement_policy_id == CURRENT_POLICY != POLICY_ID
    result = assess_measurement_binding("ice.F1", "contour", policy_id=event.measurement_policy_id)
    assert result["measurement_compatible"] and result["policy_id"] == CURRENT_POLICY
    scene = dict(measurement_policy_id=CURRENT_POLICY, paths=[
        dict(id="line", label="ice.C", measurement="centreline", measurement_policy_id=CURRENT_POLICY)])
    assert validate_scene_measurements(scene)["policy_id"] == CURRENT_POLICY
    scene["paths"][0]["measurement_policy_id"] = POLICY_ID
    with pytest.raises(MeasurementPolicyError, match="policy"):
        validate_scene_measurements(scene)
    write(other.parent / "model.json", {})
    other_rink = write(other.parent / "curling.json", dict(scene_id="another.curling_lane"))
    with pytest.raises(ValueError, match="different event"):
        build_model(other.parent, other_rink, profile=event)


def test_explicit_scale_is_bound_to_the_other_scene(other):
    event = EventProfile.load(other)
    scene = write(other.parent / "native.json", {
        "ice_boundary": {"points_xyz": [[0, 0, 0], [2, 1, 0]]},
        "coordinate_system": {"unit": "custom", "id": "second_rink.local"},
    })
    reference = write(other.parent / "design.json", {"length": 56, "width": 28})
    record = build_uniform_scale_manifest(scene, reference, scale_id="fixture", reference_dimensions_m=(56, 28))
    write(event.metric_scale, record)
    assert AssumedMetricScale.load(profile=event, scene_path=scene).metres_per_scene_unit == 28
    with pytest.raises(ValueError, match="not bound"):
        AssumedMetricScale.load(profile=event, scene_path=reference)
    with pytest.raises(ValueError, match="or an event"):
        AssumedMetricScale.load(DEFAULT_SCALE, profile=event)


def test_viewer_uses_only_configured_programme(other, tmp_path):
    event = EventProfile.load(other)
    data = tmp_path / "data"
    run = data / "demo"
    run.mkdir(parents=True)
    np.savez(run / "input.npz", pts=[40, 50], time_base=[1, 500], metres_per_scene_unit=1.,
             warnings=np.array([True, False]))
    np.savez(run / "camera_snapshot.npz", board=[30., 15.])
    (tmp_path / "model.npz").write_bytes(b"fixture")
    config = dict(event="second_rink", programme="sample", source_run="demo", variants=[],
                  shot="example", model_asset="model.npz", source_identity_field="warnings")
    write(event.viewer_config, config)
    catalog = ResultCatalog(data_root=data, profile=other)
    assert catalog.config_path == event.viewer_config and catalog.time_base == (1, 500)
    np.testing.assert_array_equal(catalog.source_identity()[0], [True, False])
    del catalog.config["source_identity_field"]
    with pytest.raises(ValueError, match="viewer_identity"):
        catalog.source_identity()
    write(event.viewer_config, dict(config, programme="different"))
    with pytest.raises(ValueError, match="programme"):
        ResultCatalog(data_root=data, profile=other)


@pytest.mark.parametrize("override", [
    {"event_id": "another"}, {"metric_scale": "../other/x"}, {"viewer_config": "C:/external"},
    {"viewer_identity": "programmes/another/flags.npz"}, {"measurement_policy_id": "unknown"},
])
def test_reject_foreign_bindings(other, override):
    write(other, {**json.loads(other.read_bytes()), **override})
    with pytest.raises(ValueError):
        EventProfile.load(other)
