"""The native observation reader runs independently of the GPU solver."""
import json

import numpy as np
import pytest

from calibration.program_tracking.body_tracking.refinement_inputs import parse_programme_observation_files


def read_rows(root, files=(), observations=None):
    pair = np.zeros((2, 3))
    return parse_programme_observation_files(
        root, list(files), observations or {}, np.array([100, 356, 612]), "film", {100, 612},
        {"crown": np.array([0., 0., .1])}, pair, pair,
        np.zeros((2, 3, 3)), np.zeros((2, 6, 3)), np.zeros((2, 4, 3)),
    )


def test_native_selection_preserves_original_indices_uv_and_joint_conventions(tmp_path):
    rows = read_rows(tmp_path, observations={
        "body_points": [{"pts": p, "material": "left_knee", "uv": [p, 20]} for p in [100, 356, 612]],
        "skate_points": [{"pts": 612, "foot": "right", "heel_uv": [32, 4], "sigma_px": 2.5}],
    })
    np.testing.assert_array_equal(rows["body_pts"], [[0, 4, 0, 0, 0, 100, 20, 11],
                                                      [2, 4, 0, 0, 0, 612, 20, 11]])
    np.testing.assert_array_equal(rows["skate_pts"], [[2, 1, 0, 0, 0, 32, 4, 2.5]])
    assert rows["skate_pts"].dtype == np.float32


@pytest.mark.parametrize("payload,reason", [({"source_sha256": "another"}, "Source SHA"),
                                            ({"time_base": [1, 100]}, "time_base")])
def test_reader_rejects_wrong_source_and_unsupported_legacy_time_base(tmp_path, payload, reason):
    (tmp_path / "points.json").write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError, match=reason):
        read_rows(tmp_path, ["points.json"])
