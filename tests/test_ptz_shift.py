"""Source review and pre-elimination camera constraints on small synthetic measurements."""

from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_shift as review
from rinkspace.review import ptz_quality as pq
from rinkspace.session import ptz_shift as fit
from rinkspace.session import ptz_parallax as pa
from rinkspace.review.ptz_inputs import Camera


def test_only_same_exposure_centres_are_paired():
    records = [
        dict(shot="a", label="first", pts="17"),
        dict(shot="a", label="second", pts="18"),
        dict(shot="b", label="second", pts="17"),
    ]
    assert fit.paired(records).shape == (0, 2)
    records.append(dict(shot="a", label="second", pts="17"))
    assert fit.paired(records).tolist() == [[0, 3]]
    with pytest.raises(ValueError, match="duplicate centre"):
        fit.paired(records + [records[-1]])


def test_pair_support_is_native_and_keeps_isolated_frames():
    v = fit.pair_support([6, 5, 7, 4, 12, 18, 19])
    np.testing.assert_allclose(v, [1.0, 1.0, 1.0, 1.0, 1.0 / 16.0, 0.25, 0.25])
    with pytest.raises(ValueError, match="duplicate pair"):
        fit.pair_support([12, 13, 12])


def test_common_offset_and_separation_are_independent_directions():
    b = sparse.csr_matrix([[1.0, 1.0], [0.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
    pair = np.array([[0, 1]])
    for y, k in (([7, 7], 0), ([7, -7], 1)):
        xy = np.column_stack((y, [0, 0]))
        h, g = fit.ring_system(xy, b, pair, [31])
        assert abs(g[1 - k]) < 1.0e-8 and g[k] > 0.0
        np.testing.assert_allclose(np.linalg.solve(h.toarray(), g), np.eye(2)[k] * 7.0, atol=1.0e-10)
        h2, g2 = fit.ring_system(xy, b, pair[:, ::-1], [31])
        np.testing.assert_allclose(h2.toarray(), h.toarray())
        np.testing.assert_allclose(g2, g)
    h, g = fit.ring_system(np.empty((0, 2)), sparse.csr_matrix((0, 6)), np.empty((0, 2), int), [])
    assert h.shape == (6, 6) and not g.any()


def test_bounded_installation_holds_readout():
    n = len(pa.CAMERA)
    h = dict(H=np.eye(n), g=np.full(n, 1.0e6))
    step = fit.shared_step([h, h])
    assert np.max(abs(step)) <= 0.5
    assert step[pa.CAMERA.index("readout")] == 0.0
    assert np.count_nonzero(step) == n - 1


def test_knot_colours_cover_both_rolling_shutter_extremes():
    n = len(pa.CAMERA)
    frame = np.arange(6)
    rig = np.zeros(43)
    rig[:9] = np.eye(3).ravel()
    rig[9:12] = [0, 0, 1]
    rig[12:15] = [1, 0, 0]
    rig[37] = 0.015
    c = Camera(frame * 256, rig, np.zeros((12, 3)), frame * 0.02, -0.06, 0.02)
    b = SimpleNamespace(c=c, mag=np.ones_like(c.ctrl) * 2, units=np.ones(n))

    def fun(cam):
        return cam.ctrl[frame + 1, 0] + cam.ctrl[frame + 5, 1] * 3 + cam.rig[15]

    _, J = fit.local_jacobian(b, c, np.zeros(n), frame, fun)
    delta = np.random.default_rng(7).normal(size=c.ctrl.shape)
    np.testing.assert_allclose(J[:, : delta.size] @ delta.ravel(), fun(replace(c, ctrl=delta / b.mag)))
    assert not J[:, delta.size + pa.CAMERA.index("readout")].nnz


def profile(kind, scale, sign=1, shift=1.7):
    x = pq.GRID * scale - shift
    y = 180.0 - 26.0 * np.exp(-0.5 * (x / 3.0) ** 2) if kind == pq.LINE else 157.0 + sign * 18.0 * np.tanh(x / 2.0)
    return review.strip_reading(np.tile(y.round().astype(np.uint8), (1, 3, 1)), np.array([kind]), scale)


@pytest.mark.parametrize("kind,sign", [(pq.LINE, 1), (pq.RISE, 1), (pq.FALL, -1)])
def test_independent_scales_return_source_pixel_offsets(kind, sign):
    a, b = (profile(kind, z, sign) for z in (0.70, 1.05))
    assert review.agree_strips(a, b, np.array([kind == pq.LINE]))[1][0]
    for v in (a, b):
        assert v[0][0, 0] == pytest.approx(1.7, abs=0.25)


def test_wrong_polarity_changed_peak_and_mask_are_not_confirmed():
    a = profile(pq.RISE, 0.70)
    b = profile(pq.RISE, 1.05, sign=-1)
    assert not review.agree_strips(a, b, np.array([False]))[1][0]
    b = profile(pq.RISE, 1.05, shift=5.0)
    supported, used = review.agree_strips(a, b, np.array([False]))
    assert supported[0] and not used[0]
    y = np.full((50, 80), 180, np.uint8)
    xy = np.array([[[12.0, 12.0], [25.0, 10.0], [50.0, 12.0], [-1.0, 10.0]]])
    assert review.sample(y, xy, [(24, 10, 26, 13)]).tolist() == [[180, 0, 180, 0]]


def example():
    frame = np.repeat(np.arange(7), 5)
    z = dict(
        primary=len(frame),
        frame=frame,
        path=frame * 0,
        pts=np.arange(7) * 256 + 33,
        layers=np.array(["ice"]),
        labels=np.array(["ring"]),
        rebound=np.zeros(len(frame), bool),
    )
    a = dict(normal=np.tile([0.0, 1.0], (len(frame), 1)), fixed=np.zeros(len(frame), bool))
    return z, a


def test_persistent_groups_never_cross_a_missing_exposure_or_include_reassigned_rows():
    z, a = example()
    error = np.full(len(z["frame"]), 7.0)
    z["rebound"][0] = True
    r = review.persistent_rows("pg", "s", z, a, error)
    assert len(r) == 7 and r[0]["n"] == 4 and r[-1]["last"] == z["pts"][-1]
    grouped = review.ice_groups(r, r, r, r)["pg", "s"]
    assert len(grouped) == 7 and all(t["persistent"] for t in grouped.values())
    idx, gid = review.region_indices(dict(z, **a), z["pts"], sorted(grouped), grouped, [0])
    assert len(idx) == 34 and np.sum(gid == 0) == 4 and 0 not in idx
    error[15:20] = 0.0
    assert not review.persistent_rows("pg", "s", z, a, error)
    with pytest.raises(ValueError, match="source address"):
        review.region_indices(dict(z, **a), z["pts"], [(34, 0, "y")], grouped, [0])


def test_usable_measurements_are_separate_from_failed_reads():
    rows = [
        dict(status="insufficient"),
        dict(status="disagree"),
        dict(status="consistent", change=2.1, vs_registered=-2.0),
        dict(status="consistent", change=-2.0, vs_registered=3.0),
    ]
    assert review.stats_for(rows) == dict(
        total=4, insufficient=1, disagree=1, consistent=2, better=1, worse=1, vs_registered=1
    )


def test_constant_row_intersection_respects_branch_and_native_frame():
    class Model:
        keys = ["line"]
        paths = {"line": {"kind": 0}}

        @staticmethod
        def at(key, t):
            line = np.column_stack((10.0 * t, 100.0 * t, t * 0))
            return line, np.tile([10.0, 100.0, 0.0], (len(t), 1))

        core = None

    class Projection:
        def project(self, core, frame, xyz, jac):
            return dict(
                status=np.zeros(len(frame), int),
                uv=xyz[:, :2] + np.column_stack((frame, np.zeros(len(frame)))),
                jacobian_xyz=np.tile(np.eye(3)[:2], (len(frame), 1, 1)),
            )

    a = dict(
        path=np.zeros(3, int),
        frame=np.array([9, 5, 3]),
        station=np.array([0.45, 0.45, 0.95]),
        radius=np.array([0.1, 0.01, 0.2]),
    )
    e = review.horizontal_offset(Model(), Projection(), a, np.array([[17.0, 50.0], [12.0, 50.0], [13.0, 120.0]]))
    assert e[0] == pytest.approx(3.0)
    assert np.isnan(e[1:]).all()


def test_two_windows_reject_a_changed_width_even_when_centres_agree():
    v = np.zeros((1, 6))
    v[0, 2] = 5.0
    flags = [np.ones(1, bool) for i in range(3)]
    w = v.copy()
    w[:, 2] = 12.0
    ok, used = review.agree_strips([v, *flags], [w, *flags], np.ones(1, bool))
    assert ok[0] and not used[0]


def test_persistent_summary_keeps_failed_and_prior_only_entries_out_of_count():
    key = dict(programme="pg", shot="cut", path=4, label="lane", axis="y", first=0, last=2)
    raw = [dict(key, variant="joint", pts=i) for i in range(3)] + [dict(key, variant="prior", pts=3)]
    ice = [dict(key, pts=i, status="consistent", prior=4.0, joint=5.0 + i, x=2.0, y=3.0) for i in (0, 2)]
    ice.append(dict(key, pts=1, status="insufficient"))
    (result,) = review.persistent_review(raw, ice)
    assert (result["exposures"], result["usable"], result["high"], result["pts"]) == (3, 2, 1, 2)
    assert result["joint"] == pytest.approx(6.0)


def test_same_frame_shift_is_not_a_gap():
    rows = []
    for t, pair in ((256, (3, 7)), (512, (-6, -4))):
        for side, x in zip(["a", "b"], pair):
            rows.append(
                dict(
                    programme="pg",
                    shot="shot",
                    mount="lateral",
                    variant="joint",
                    method="shape",
                    role="target",
                    pts=t,
                    label=side + ":inner",
                    dx=x,
                    dw=0.0,
                )
            )
    table = {r["metric"]: r for r in review.lateral(rows, ["a", "b"], {("pg", "shot")})}
    assert table["common"]["p50"] == 5.0 and table["gap"]["p50"] == 3.0
    assert table["dx"]["n"] == 4 and table["common"]["n"] == 2


def test_signed_conflicts_are_joined_by_exact_exposure_with_one_vote_per_frame():
    key = dict(programme="one", shot="s", pts="8192")
    pair = dict(key, variant="joint", method="shape", first_dx=3, second_dx=7, gap=4)
    edge = dict(key, pts=8192, label="logo", joint=-4.0)
    lines = [dict(edge, status="disagree"), dict(edge, pts=8193, status="consistent")]
    edges = [
        edge,
        dict(edge, joint=-2.0),
        dict(edge, programme="two", joint=28.0),
        dict(edge, shot="t", joint=43.0),
    ]
    pairs = [pair, dict(pair, pts=8194, first_dx=4.0, second_dx=-6.0), dict(pair, method="flank")]
    rows, data = review.synchronous(pairs, edges, lines, {("one", "s")})
    assert len(rows) == 2 and len(data) == 1
    assert rows[0]["edge"] == -3 and rows[0]["minus_edge"] == 8
    assert rows[1]["line_n"] == 0 and "edge" not in rows[1]
    assert (data[0]["pairs"], data[0]["edges"], data[0]["lines"], data[0]["opposite"]) == (2, 1, 0, 1)
    assert data[0]["common"] == 5
    with pytest.raises(ValueError, match="duplicate simultaneous"):
        review.synchronous([pair, pair], edges, lines, {("one", "s")})
