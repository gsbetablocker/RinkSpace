import numpy as np
import pytest

from rinkspace.rink_edges import (
    contour_support_count, read_board_profiles, refine_board_profiles,
)


def panel():
    frame = np.full((100, 190, 3), (18, 5, 3), np.uint8)
    frame[40:] = (185, 85, 35)
    return frame


def test_board_read_uses_native_step_and_exclusion_mask():
    image = panel()
    mask = np.zeros(image.shape[:2], bool)
    mask[42, 109] = True
    result = read_board_profiles(image, [[90, 43], [110, 40], [1, 43]],
                                 [[0, 2]]*3, "lit_top", excluded=mask)
    np.testing.assert_allclose(result["uv"][0], [90, 39.5], atol=.01)
    assert np.isnan(result["uv"][1:]).all()
    assert result["use"].tolist() == [True, False, False]
    assert result["support"][0] == 7
    assert result["reason"][1:].tolist() == ["masked_or_outside"]*2


def test_contour_support_ignores_gaps_and_isolated_steps():
    steps = [1., 1.1, np.nan, .9, 4.]
    valid = [True, True, False, True, True]
    assert contour_support_count(steps, valid, radius=2).tolist() == [1, 2, 0, 1, 0]
    with pytest.raises(ValueError):
        contour_support_count(steps, [True]*5)


def test_neighbouring_strips_resolve_material_onset_behind_letter():
    image = panel()
    image[43:, 86:95] = 255
    uv = np.tile([90., 42.5], (105, 1))
    incidence = np.ones(len(uv))
    incidence[2] = .2
    uv[99, 0] = 21.
    result = refine_board_profiles(image, uv, [[0., 3.]]*len(uv),
                                   "lit_top", incidence=incidence)
    kept = np.isin(np.arange(len(uv)), [2, 99])
    assert (result["source"][kept] == "retained").all()
    assert (result["source"][~kept] == "saturated_glyph").all()
    np.testing.assert_array_equal(result["uv"][kept], uv[kept])
    np.testing.assert_allclose(result["uv"][~kept, 1], 39.5, atol=.01)
    np.testing.assert_array_equal(result["uv"][:, 0], uv[:, 0])
    np.testing.assert_array_equal(uv[:, 1], 42.5)


def test_reviewed_foot_needs_second_rise_and_material_transition():
    image = panel()
    image[:40] = (150, 75, 60)
    image[40:44] = (194, 136, 127)
    image[44:] = (230, 192, 192)
    image[44:, 125:] = image[43, 0]
    result = refine_board_profiles(
        image, [[90, 39.5], [90, 39.5], [140, 39.5]], [[0, 1]]*3, "blue_foot",
        incidence=[.3]*3, reviewed=[True, False, True],
    )
    np.testing.assert_allclose(result["shift_px"], [4., 0., 0.], atol=.01)
    assert result["source"].tolist() == ["verified_second_rise", "retained", "retained"]


def test_unsupported_review_and_back_silhouette_are_preserved():
    image = panel()
    image[43:, 86:95] = 255
    one_column = np.zeros_like(image)
    one_column[:, 100] = image[:, 100]
    for frame, role in [(image, "back_top"), (np.zeros_like(image), "lit_top"),
                        (one_column, "lit_top")]:
        result = refine_board_profiles(frame, [[90., 42.5]], [[0., 1.]], role,
                                       incidence=[.86], reviewed=[True])
        np.testing.assert_array_equal(result["uv"], [[90., 42.5]])
        assert result["source"].tolist() == ["retained"]
    result = refine_board_profiles(image, np.empty((0, 2)), np.empty((0, 2)),
                                   "lit_top", incidence=[])
    assert result["uv"].shape == (0, 2)


def test_steep_trace_needs_vertical_tangent_coverage():
    image = panel().transpose(1, 0, 2).copy()
    result = refine_board_profiles(image, [[42., 25.], [42., 80.]],
                                   [[1., 0.]]*2, "lit_top", incidence=[1.]*2,
                                   reviewed=[True]*2)
    np.testing.assert_allclose(result["shift_px"], [0., -2.5], atol=.01)


@pytest.mark.parametrize("inc, normal, review", [
    ([1.01], [[0., 1.]], None), ([.8], [[0., 0.]], None),
    ([np.nan], [[0., 1.]], None), ([.8], [[0., 1.]], [1]),
    ([.8], [[0., 1.]], [True, False]),
])
def test_reread_rejects_unusable_inputs(inc, normal, review):
    with pytest.raises(ValueError):
        refine_board_profiles(panel(), [[90, 41]], normal, "lit_top",
                              incidence=inc, reviewed=review)
