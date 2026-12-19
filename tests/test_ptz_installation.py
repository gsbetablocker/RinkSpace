"""Crown transects, print axes, and their joint camera control."""

from types import SimpleNamespace
import numpy as np
import pytest
from rinkspace.review import ptz_cap_review as cr
from rinkspace.session import ptz_installation as pi, ptz_grazing_fit as gf


def test_lower_shoulder_is_independent_of_the_coloured_silhouette():
    u = cr.rail.U
    y = np.repeat(np.where(u[None, None, :] < 12, 68, 180), 3, axis=1)
    edges, good = cr.shoulder(y, np.array([12.0]))
    assert good.all()
    assert edges[0] == pytest.approx(11.5)
    y[0, 0] = np.where(u < 16, 60, 195)
    assert not cr.shoulder(y, np.array([12.0]))[1].any()
    assert not cr.shoulder(np.full_like(y, 112), np.array([12.0]))[1].any()


def test_course_consensus_uses_programmes_not_number_of_points_and_closes_at_seam():
    opts = dict(spacing_m=4, max_cm=1.25, min_programmes=2, min_samples=2, spread_cm=0.8, face_cm=5.0)
    samples = {
        "a": (np.full(800, 0.2), np.full(800, 3.5)),
        "b": (np.array([39.0, 39.5]), np.array([0.9, 1.1])),
        "c": (np.array([0.5, 0.6]), np.array([0.85, 0.95])),
    }
    p = cr.course_fit(samples, 40.0, opts)
    assert p["height_cm"][0] == pytest.approx(0.95)
    assert p["height_cm"][0] == p["height_cm"][-1]
    assert p["height_cm"][4] == 0.0
    assert not any(cr.course_fit(dict(a=samples["a"], c=samples["c"]), 40.0, opts)["height_cm"])


def test_no_interpolation_through_an_unobserved_board_section():
    opts = dict(
        spacing_m=4.0, max_cm=1.3, min_programmes=2, min_samples=2, spread_cm=0.8, face_cm=5.0, taper_m=1.0
    )
    samples = {name: (np.array([1.5, 2.0, 3.0]), np.ones(3)) for name in ["a", "b"]}
    p = cr.course_fit(samples, 40.0, opts)
    h = cr.correction(p, np.array([38.0, 39.9, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 6.0]), 1.0)
    assert np.allclose(h, [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0])


class Board:
    def board_points(self, board, s, z):
        return np.column_stack((np.cos(s), np.sin(s), z))


def test_edge_pairing_cannot_match_nearby_stations_or_one_outside_sample():
    s = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.001, 1.001, 2.0, 2.0, 2.0])
    x = np.array([800.0, 810.0, 1650.0, 1750.0, 1870.0, 100.0, 110.0, 810.0, 830.0, 1650.0])
    e = np.array([0.4, 0.6, -0.4, -0.6, -0.8, 4.0, 4.0, 2.0, 2.0, 6.0])[:, None]
    groups = dict(cr.matched_stations(s, x, np.ones(len(s), bool), e))
    assert not len(groups["left"])
    assert np.allclose(groups["right"], [[-1.1]])


def test_centred_print_axes_include_corner_rotation_and_shared_log_size():
    f = SimpleNamespace(core=Board(), board=None)
    base = np.r_[np.log([0.081, 0.012]), 0.9, 0.014, 3.139, 2.4, 0.011, 3.146]
    tags = np.array(["p", "q", "other"])
    f.placement = (tags[:2], base, base)
    spec = dict(labels=["p", "q"], native=base)
    sz = np.array(
        [pi.placed(np.array([0.12, 0.67]), base, 2), pi.placed(np.array([0.84, 0.3]), base, 5), [0.0, 0.1]]
    )
    xyz = f.core.board_points(None, sz[:, 0], sz[:, 1])
    xyz[1, :2] *= 0.999997
    J = np.arange(18, dtype=float).reshape(3, 6)
    gradient = pi.columns(f, spec, tags, xyz, J)
    assert np.all(gradient[2] == 0) and np.all(gradient[0, 5:] == 0) and np.all(gradient[1, 2:5] == 0)
    for col, v in enumerate(pi.basis(base, 60.0).T):

        def shift(eps):
            f.placement = tags[:2], base, base + v * eps
            return pi.words(f, tags, xyz)

        delta = (shift(1.0e-4) - shift(-1.0e-4)) * 60.0 * 100.0 / 0.0002
        assert np.allclose(gradient[:, col], -(J[:, 3:] * delta).sum(1), atol=2.0e-5)
    assert np.array_equal(shift(1.0)[2], xyz[2])


def test_rms_bound_blocks_a_trade_against_an_already_aligned_edge():
    # Both materials favour x moving positively in the total loss. One
    # border has already exhausted its own error allowance.
    A = np.array([[1.0, 0.0, 0.5]])
    step = pi.bounded(np.eye(2), np.array([1.0, 2.0]), [A.T @ A], 0.02)
    assert np.allclose(step, [0.02, 2.0], atol=1.0e-5)
    with pytest.raises(ValueError):
        pi.bounded(np.eye(2), np.array([1.0, 2.0]), [A.T @ A], -0.02)


def test_print_schur_complement_keeps_ring_and_installation_independent():
    prior = dict(rig=1.0, plane=1.0, profile=1.0, carrier=1.0, response=1.0)
    n = 6 + 2 + 4 + 8
    x = np.random.default_rng(18).normal(size=(72, n + 1))
    r = dict(
        group="a",
        H=x.T @ x,
        x=np.eye(n, n + 1),
        profile=np.array([0, 12]),
        arc_prior=np.ones(4),
        installation_prior=np.ones(8),
    )
    system = {"a": r}
    H, b = gf.solve(system, prior=prior, reduced_print=True)
    joint = gf.solve(system, prior=prior)["a"]
    assert np.allclose(joint[-1][-8:], np.linalg.solve(H, b))
    fixed = gf.solve(system, prior=prior, panel_step=joint[-1][-8:])["a"]
    for a, h in zip(joint, fixed, strict=True):
        assert np.allclose(a, h)
    r["screened"] = np.arange(8) * 0.01
    ring = gf.solve(system, prior=prior, freeze_ring=True)["a"]
    assert np.array_equal(ring[-1][-8:], r["screened"]) and not ring[-1][:4].any()
    locked = gf.solve(system, prior=prior, active=gf.RIG + gf.PLANE + ("profile",))["a"]
    assert not locked[-1][-8:].any() and locked[-1][:4].any()


def test_overlay_preserves_native_rows_and_rejects_mismatched_evidence(tmp_path):
    from rinkspace.review.ptz_audit import save_json
    from rinkspace.review.ptz_inputs import digest

    joint, trial = tmp_path / "joint", tmp_path / "trial"
    (joint / "p").mkdir(parents=True)
    (trial / "fit/p").mkdir(parents=True)
    packet = joint / "p/s_packet.npz"
    fit = trial / "fit/p/s.npz"
    uv = np.array([[28.0, 40.0], [14.0, 68.0]])
    common = dict(primary=2, frame=[0, 1, 1], fixed=[False, True, False])
    np.savez(packet, path=[0, 0, 1], uv=np.vstack([uv, [50.0, 60.0]]), keep=[True] * 3, grid="grid", **common)
    save_json(joint / "evidence.json", {"p/s_packet.npz": digest(packet)})
    np.savez(
        fit,
        source="video",
        origin="camera",
        pts=[9, 23],
        tb=[1, 100],
        weight=[1.0, 1.0, 1.0],
        pid=[0, 1, 0],
        material_ids=[1, 2],
        material_before=[0, 1],
        material_after=[1, 0],
        **common,
    )
    base = ({"p": dict(grid_hash="grid")}, None, None, None, None, joint)
    opts = (base, {}, trial, {"p/s.npz": digest(fit)})
    cam = SimpleNamespace(pts=np.array([9, 23]))
    item = ("p", "s", "m", True, dict(source_sha256="video", tb=[1, 100]), None, cam, "camera")
    z, actual = gf.primary_view(item, *opts)
    assert np.array_equal(actual, uv) and np.array_equal(z["pid"][:2], [0, 1])
    cam.pts[1] += 1
    with pytest.raises(ValueError, match="address"):
        gf.primary_view(item, *opts)
    cam.pts[1] -= 1
    packet.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed joint"):
        gf.primary_view(item, *opts)
