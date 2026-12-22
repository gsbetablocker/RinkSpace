import numpy as np

from rinkspace.review.exposure_review import (
    SUB, OpticalOverlay, draw_observations, visible_runs,
)


def test_clipping_retains_crossings_and_never_bridges_bad_vertices():
    uv = np.array([[-5, 2], [15, 4], [np.nan, 3], [3.125, 7], [4, 4], [5, 7]])
    runs = list(visible_runs(uv, (10, 10)))
    assert len(runs) == 2
    np.testing.assert_array_equal(runs[0], uv[:2] * SUB)
    np.testing.assert_array_equal(runs[1], uv[3:] * SUB)
    assert not list(visible_runs(uv[:2] + [0, 90], (10, 10)))


def test_observations_respect_image_bounds_and_panel_stride():
    canvas = np.zeros((120, 270, 3), np.uint8)
    measurements = np.array([[1., 45.], [52., 70.], [201., 55.], [64., -5.], [np.nan, 0.]])
    assert draw_observations(canvas[:, :200], measurements) == 2
    assert canvas[:, :200].any()
    assert not canvas[:, 200:].any()


def test_projection_and_label_state():
    image = np.zeros((120, 200, 3), np.uint8)
    q = np.zeros(16)
    q[6], q[9], q[10] = 100., 100., 60.
    line = np.array([[-.5, 0., 1.], [.5, 0., 1.]])
    proj = OpticalOverlay([("ice", line, None)], [("A", line[0], line[1])])
    assert proj.draw(image, q, set()) == {"ice": 1, "labels": 0}
    assert image[60, 100].any()
    assert not image[40, 100].any()
    assert proj.draw(image, q, {"A"})["labels"] == 1
    q[2] = 3.
    assert proj.draw(image, q, {"A"}) == {"ice": 0, "labels": 0}


def test_low_angle_print_correction_leaves_other_layers_and_source_unchanged():
    image = np.zeros((200, 320, 3), np.uint8)
    q = np.zeros(16)
    q[2:4] = [0.5, np.pi / 2]
    q[6:11] = [1000., 0., 0., 160., 100.]
    left = np.array([[-1., 10., -.04], [-.3, 10., -.04]])
    right = left * [-1., 1., 1.]
    overlay = OpticalOverlay([("ice", left, None), ("board", right, None)], [])
    xyz = overlay.xyz.copy()
    calibrated = image.copy()
    overlay.draw(image, q, set())
    overlay.draw(calibrated, q, set(), print_depth_scale=.2)
    assert image[:, :160].any() and not np.array_equal(image[:, :160], calibrated[:, :160])
    assert image[:, 160:].any()
    np.testing.assert_array_equal(image[:, 160:], calibrated[:, 160:])
    np.testing.assert_array_equal(overlay.xyz, xyz)


def test_long_closing_chord_gets_the_lens_curvature():
    from rinkspace.rink_optics import project_optical

    camera = np.zeros(16)
    camera[6:11] = [450., .25, .04, 340., 250.]
    # A very long closing segment whose two endpoints fall outside the frame.
    world = np.array([[6., 1., 5.], [6., 2., 5.], [-6., 1., 5.], [6., 1., 5.]])
    overlay = OpticalOverlay([("ice", world, None)], [])
    mid = np.array([[0., 1., 5.]])
    u, v = np.rint(project_optical(camera, mid)[0]).astype(int)
    old_y = project_optical(camera, world[-2:])[:, 1].mean()
    assert old_y - v > 20
    canvas = np.zeros((500, 680, 3), np.uint8)
    overlay.draw(canvas, camera, set())
    assert canvas[v, u].any()
    assert not canvas[round(old_y), u].any()


def test_grid_follows_rounded_contact_and_lip_without_seam():
    from rinkspace.rink_bundle import boundary
    from rinkspace.rink_optics import LipProfile
    from rinkspace.review.exposure_review import metric_grid

    length = 60.
    shape = np.array([30., 8., 1.2, -.04, -.01])
    lip = LipProfile([[-6., 0.], [0., -.05], [6., 0.]], -1)
    paths = metric_grid(length, shape, lip)
    posts = []
    for kind, points, normals in paths:
        if kind.startswith("ice"):
            assert normals is None and np.all(points[:, 2] == 0)
            delta, _ = boundary(points[:, :2], shape, length, 0)
            np.testing.assert_allclose(delta[[0, -1]], 0., atol=1.e-10)
            assert delta.max() < 1.e-10
        elif np.ptp(points[:, 2]) > 0.:
            posts.append(points[0, :2])
            assert points[0, 2] == 0 and points[-1, 2] == shape[2]
            normal = normals[0]
            np.testing.assert_allclose(np.linalg.norm(normal), 1., atol=1.e-12)
            shift = shape[3] + lip.offset(*points[0, :2])
            np.testing.assert_allclose(points[-1, :2], points[0, :2] - shift * normal)
    gaps = np.linalg.norm(np.roll(posts, -1, axis=0) - posts, axis=1)
    assert np.all((.48 < gaps) & (gaps < .52))


def test_display_grid_changes_only_calibrated_face_interior():
    from rinkspace.review.exposure_review import metric_grid

    shape = np.array([30., 8., 1.2, -.04, -.01])

    def depth(foot, z, original):
        return np.where(foot[:, 1] == -15., -.035, original)

    old = metric_grid(60., shape)
    new = metric_grid(60., shape, face_offset=depth)
    for (kind, base, _), (_, points, _) in zip(old, new, strict=True):
        if kind.startswith("ice") or np.ptp(points[:, 2]) > 0:
            np.testing.assert_array_equal(points[[0, -1]], base[[0, -1]])
        if kind.startswith("ice") or base[0, 1] >= 0 and np.ptp(points[:, 2]) > 0:
            np.testing.assert_array_equal(points, base)
    centre = min((p for name, p, _ in new if name.startswith("wall")
                  and np.ptp(p[:, 2]) > 0 and p[0, 1] == -15.), key=lambda p: abs(p[0, 0]))
    np.testing.assert_allclose(centre[1:-1, 1], -14.965)
    band = next(p for _, p, _ in new if np.all(p[:, 2] == .6))
    np.testing.assert_allclose(band[len(band)//2, 1], -14.965)


def test_grid_pen_lifts_and_wall_backface():
    from rinkspace.review.exposure_review import GridOverlay

    c = np.zeros(16)
    c[6], c[9], c[10] = 100., 100., 60.
    first = np.array([[-.5, -.4, 1.], [-.5, .4, 1.]])
    second = first + [1., 0., 0.]
    behind = first + [.5, .1, 0.]
    grid = GridOverlay([("ice_minor", first, None), ("ice_minor", second, None),
                        ("wall_major", behind, np.array([[0., -1.], [0., 1.]]))])
    canvas = np.zeros((120, 200, 3), np.uint8)
    shown = grid.draw(canvas, c)
    assert shown["ice_minor"] == 2
    assert shown["wall_major"] == 0
    assert not canvas[:, 100].any()
