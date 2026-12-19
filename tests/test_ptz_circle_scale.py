"""Native field isolation, scale controls and same-source angular comparisons."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
from rinkspace.review import ptz_circle_scale as cs
from rinkspace.session import ptz_circle_fit as fit, ptz_parallax as pa, ptz_experiment as ex


@pytest.mark.parametrize("h", range(4))
def test_front_row_displacement_preserves_neighbours_and_rear(h):
    labels = ["stripe:centreline", "house:outer", "house:middle"]
    raw = dict(
        shared_geometry_options=1023,
        shared_layout=[None] * 155,
        paths=[
            dict(label=s, generated_code=code, measurement="centreline")
            for s, code in zip(labels, [409, 103 + 4 * h, 102 + 4 * h])
        ],
    )
    v = np.ones(161)
    v[1] = 0.25
    v[9] = 0.115
    D = fit.directions(raw, v, labels, 60.0)
    assert D.shape == (161, 7)
    col = D[:, 4]
    d = col[45:]
    rows = np.array([v[9] * (d[:j].sum() - 0.5 * d[:3].sum()) + (0.25 - 1.5 * v[9]) * d[3] for j in range(4)])
    np.testing.assert_allclose(rows * 6000, np.eye(4)[h], atol=1e-10)
    np.testing.assert_allclose(rows + v[9] * d[12:16], 0.0, atol=1e-10)
    np.testing.assert_allclose(rows + v[15] * col[153:157], 0.0, atol=1e-10)
    assert D[45 + 16 + 4 * h + 3, 5] * v[10] * 6000 == pytest.approx(1.0)
    assert D[45 + 16 + 4 * h + 2, 6] * v[10] * v[13] * 6000 == pytest.approx(1.0)
    assert not D[45 + 16 + 4 * h + 1].any()


def test_historical_scene_padding_preserves_old_moves(monkeypatch):
    monkeypatch.setattr(pa, "revised_field", lambda f, core, raw, v: v)
    s = pa.RingDirections(np.zeros(22), np.eye(22), None, {}, "stripe", ("curve", "house"))
    for n in (12, 15, 22):
        d = np.arange(n)
        np.testing.assert_array_equal(s.shifted(NS(f=None, core=None), d), np.r_[d, np.zeros(22 - n)])
    with pytest.raises(ValueError):
        s.shifted(NS(f=None, core=None), np.zeros(19))


def test_scale_requires_pair_and_parent():
    with pytest.raises(ValueError, match="scale requires"):
        ex.run(NS(workers=1, stage="scale"))
    with pytest.raises(ValueError, match="--circle-from"):
        ex.run(NS(workers=1, stage="fit", circle_from="test"))


def test_thresholds_have_opposite_signed_shifts():
    raw = np.zeros((2, 2, 5, cs.cv.pq.W), np.uint8)
    for j, (off, scale) in enumerate(((-2.0, 1.0), (2.0, 1.2))):
        x = off + scale * cs.cv.pq.GRID
        raw[:, j, :3] = 170 + 30 * np.array([1.0, -1.0])[:, None, None] * np.tanh((x - 3.0) / 2.0)
    q = cs.level_offsets(raw, np.array([1.0, -1.0]))
    np.testing.assert_allclose(q[:, 1], 3.0, atol=0.1)
    assert q[0, 0] < q[0, 1] < q[0, 2]
    assert q[1, 0] > q[1, 1] > q[1, 2]


def test_estimate_directional_scale_with_a_free_diameter_and_a_translated_centre():
    deg = np.arange(120) * np.pi / 60
    u = np.c_[np.cos(deg), np.sin(deg)]
    a = np.recarray(
        len(u),
        dtype=[
            ("pg", "U1"),
            ("shot", "U1"),
            ("mount", "U4"),
            ("pts", "i8"),
            ("ring", int),
            ("sector", int),
            ("label", "U1"),
            ("nxy", float, (2,)),
        ],
    )
    a.pg = "s"
    a.shot = "k"
    a.mount = "main"
    a.ring = 1
    a.sector = np.arange(len(a))
    a.nxy = u
    a.pts = 12800
    a.label = "r"
    # A constant radius and a centre offset do not contribute to the directional component.
    cm = 1.5 + u @ [7.0, 2.0] - 6.0 * 2 * u[:, 0] ** 2
    result = cs.rotational_response(a, cm[:, None], [0.0, 2.0], np.tile([1.0, 0.0], (120, 1)))
    assert len(result) == 1 and result[0]["pairs"] == 60
    assert result[0][0]["transverse_cm"] == pytest.approx(3.0)
    assert result[0][0]["sight_pct"] == pytest.approx(-6.0)
    a.pts[60:] += 1
    assert not cs.rotational_response(a, cm[:, None], [0.0, 2.0], np.tile([1.0, 0.0], (120, 1)))


def test_diagnostic_perturbation_keeps_original_control_and_spline_phase():
    from rinkspace.review.ptz_inputs import Camera

    clock = np.arange(14) * 0.02
    c = Camera(np.arange(14), np.zeros(43), np.arange(60.0).reshape(-1, 3), clock, -0.06, 0.02)
    fi = np.array([7, 7, 1, 6])
    step = np.tile([1.0, 2.0, 3.0], (4, 1))
    q, idx = cs.perturbed(c, fi, step, c.rig)
    np.testing.assert_array_equal(q.pts[idx], fi)
    p = (c.time[fi] - c.first) / c.dt
    t = (q.time[idx] - q.first) / q.dt
    for j in range(-1, 3):
        np.testing.assert_allclose(
            q.ctrl[t.round().astype(int) + j], c.ctrl[p.round().astype(int) + j] + step * 0.001
        )
    assert c.ctrl[0, 0] == 0.0
    step[1, 0] += 1.0
    with pytest.raises(ValueError):
        cs.perturbed(c, fi, step, c.rig)


def test_circle_errors_do_not_train_anchor_only_head():
    v = np.recarray(
        80,
        dtype=[
            ("pg", "U1"),
            ("shot", "U1"),
            ("pts", int),
            ("kind", int),
            ("ring", int),
            ("J", float, (32,)),
            ("px", float, (4,)),
        ],
    )
    v.pg = "p"
    v.shot = "k"
    v.pts = np.repeat([1, 2], 40)
    v.kind = np.arange(len(v)) % 2
    v.ring = 0
    v.J = np.random.default_rng(1).normal(size=v.J.shape)
    v.px = 0.0
    v.px[v.kind == 1] = 5.0
    for circles in (False, True):
        move, *_ = cs.fit_response(v, [1, 2], circles=circles)
        assert bool(np.any(move)) == circles


def test_centre_of_band_needs_four_edges_and_two_distinct_exposures():
    a = np.recarray(
        16,
        dtype=[
            ("pg", "U1"),
            ("shot", "U1"),
            ("pts", int),
            ("mount", "U4"),
            ("sector", int),
            ("ring", int),
            ("alt_cm", float, (4,)),
        ],
    )
    a.pg = "g"
    a.shot = "k"
    a.pts = np.repeat(np.arange(4) * 256, 4)
    a.mount = np.repeat(["main", "end"], 8)
    a.sector = np.tile([1, 61, 1, 61], 4)
    a.ring = np.tile([1, 1, 2, 2], 4)
    # Opposite edge errors cancel in the band centre. A radial shift of 5 cm changes the diameter by 10.
    a.alt_cm[:] = 0
    a.alt_cm[8:] = 5 + np.where(a.ring[8:, None] == 1, 1.0, -1.0) * np.arange(1, 5)
    frames, pairs = cs.band_pairs(a)
    assert len(frames) == 4 and len(pairs) == 1
    assert pairs[0]["diameter_35_cm"] == pairs[0]["diameter_peak_cm"] == 10.0
    assert pairs[0]["width_50_cm"] == 4.0
    a.alt_cm[-1, 2] = np.nan
    assert cs.band_pairs(a)[1] == []
    assert cs.band_pairs(a[:0]) == ([], [])


def test_tighter_prior_uses_same_field_and_does_not_change_the_objective_inputs():
    loose = fit.options()
    firm = fit.options("conservative")
    for h in ("limits", "iterations", "mass", "transverse", "margin"):
        assert loose[h] == firm[h]
    assert firm["field"] > loose["field"] and firm["cap"] < loose["cap"]
    with pytest.raises(ValueError, match="--circle-prior requires"):
        ex.run(NS(workers=1, stage="fit", circle_prior="conservative"))


def test_keep_legacy_station_search_radius(monkeypatch):
    from rinkspace.review import ptz_geometry

    f = NS(keys=["k"], paths={"k": dict(label="edge", layer="board")})
    c = NS(pts=np.array([256]))
    source = dict(
        frame=np.array([0]),
        path=np.array([0]),
        fixed=np.array([False]),
        uv=np.array([[17.0, 25.0]]),
        keep=np.array([True]),
        station=np.array([0.5]),
        row=np.array([0]),
        radius=np.array([np.inf]),
    )
    monkeypatch.setattr(ptz_geometry, "rows", lambda *args: source)

    def read(field, sample, camera):
        assert np.isinf(sample["radius"][0]) and sample["station"][0] == 0.5
        return dict(
            err=np.array([1.0]), normal=np.array([[1.0, 0.0]]), xyz=np.zeros((1, 3)), duv=np.array([[1.0, 0.0]])
        )

    monkeypatch.setattr(ptz_geometry, "residuals", read)
    w = dict(packet={}, roles={})
    readings = cs.packet(None, "p", "s", False, w, f, c, [0])
    np.testing.assert_array_equal(readings["uv"], [[16.0, 25.0]])


def test_neighbour_control_needs_same_world_station_in_each_camera_and_same_exposure_as_arc():
    x = np.recarray(
        16,
        dtype=[
            ("pg", "U1"),
            ("shot", "U1"),
            ("pts", int),
            ("mount", "U4"),
            ("sector", int),
            ("label", "U5"),
            ("kind", int),
            ("ring", int),
            ("nxy", float, (2,)),
            ("offset", float, (2,)),
        ],
    )
    x.pg = "p"
    x.shot = "s"
    x.mount = np.repeat(["main", "end"], 8)
    x.pts = np.repeat(np.arange(4) * 256, 4)
    x.label = np.tile(["arc", "line", "line", "line"], 4)
    x.kind = x.label == "arc"
    x.ring = x.kind - 1
    x.sector = 0
    x.offset[:] = 0
    x.offset[:, 1] = np.tile([0, 0.2, 0.4, 0.6], 4)
    x.nxy[:] = [1.0, 0.0]
    x.nxy[x.kind == 0, 0] = -1.0
    values = np.zeros((16, 1))
    values[8:, 0] = np.tile([12.0, -10.0, -10.0, -10.0], 2)

    def compare():
        return cs.neighbouring_lines(x, 15.0, 2.0, values)

    n, v = compare()["p", "arc", 0, "line"]
    assert n == 3
    np.testing.assert_allclose(v[:, 0], [12, 10, 2])
    x.offset[-1, 1] = 0.8
    assert not compare()
    x.offset[-1, 1] = 0.6
    x.pts[-1] += 1
    assert not compare()
    x.pts[-1] -= 1
    x.nxy[-1] = [0.0, 1.0]
    assert not compare()
