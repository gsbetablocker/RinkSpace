import numpy as np
import pytest
from rinkspace.review import ptz_comparison as comp, ptz_verification as verify, ptz_ring_check as ring


def test_positive_control_and_missing_paired_read():
    t = 41 + np.arange(4) * 128
    contours = np.zeros((4, len(ring.BAND_COLUMNS)))
    contours[:, 0] = np.arange(4)
    contours[:3, ring.BAND_COLUMNS.index("dx")] = 10.0
    q = dict(
        pts=t,
        band_labels=["house"],
        bands=contours,
        tip_pairs=np.array([[0, 0, 9, 11, 8, 12], [3, 0, -1, 1, -2, 2]]),
    )
    case = dict(
        material="house",
        programme="p",
        pts=t[0],
        dx="10",
        chord="10",
        tip_alarm="True",
        contour_alarm="True",
        band="10",
    )
    quiet = dict(case, pts=t[3], dx="0", chord="0", tip_alarm="False", contour_alarm="False", band="0")
    records = comp.fixed_labels("s", q, [case, quiet, dict(case, pts=t[1])])
    assert [r["passed"] for r in records] == [True, True, False]
    assert records[2]["independent"] and not records[2]["match"]


def test_severe_comparison_never_bridges_a_missing_exposure():
    old = {("rail_offset", "bottom", p): (3.0, 4.0) for p in (3, 6, 12, 15)}
    new = {k: (4.5, 4.0) for k in old}
    assert comp.severe_local(old, new, 3) == []
    old["rail_offset", "bottom", 9] = (2.99, 4.0)
    new["rail_offset", "bottom", 9] = (4.15, 4.0)
    assert comp.severe_local(old, new, 3)[0]["exposures"] == 5
    with pytest.raises(ValueError):
        comp.severe_local(old, {k: (4.5, 5.0) for k in new}, 3)


def test_frozen_job_refuses_both_qa_and_performance_reuse(tmp_path):
    jobs = {"p": ({"out": tmp_path / "p" / "prev"},)}
    base = tmp_path / "qa" / "prev"
    for tag in ("../bad", ".", None, ""):
        with pytest.raises(ValueError):
            comp.fresh_paths(base, jobs, tag)
    qa, targets = comp.fresh_paths(base, jobs, "r1")
    qa.mkdir(parents=True)
    with pytest.raises(ValueError):
        comp.fresh_paths(base, jobs, "r1")
    (targets["p"].parent / "r2").mkdir(parents=True)
    with pytest.raises(ValueError):
        comp.fresh_paths(base, jobs, "r2")


@pytest.mark.parametrize(
    "reading,state",
    [
        ((None, None, None), "pending"),
        ((5.0, 5.0, None), "pending"),
        ((5.0, 5.0, -5.0), "conflict"),
        ((5.0, 5.0, 5.0), "confirmed_open"),
        ((0.1, 0.1, 0.0), "false_alarm"),
    ],
)
def test_word_disagreement_must_repeat(reading, state):
    t = 41 + np.arange(5) * 128
    row = dict(reason="print", material="print/1/dx", first_pts=t[1], last_pts=t[3])
    limits = {"alarm_px": 4.0}
    assert verify.adjudicate(row, t, lambda *a: reading, limits)["state"] == state
    result = verify.adjudicate(row, t, lambda i, *a: reading if i != 2 else (None, None, None), limits)
    assert result["state"] == "pending"


def test_fit_signal_cannot_certify_a_false_alarm():
    t = 41 + np.arange(5) * 128
    row = dict(reason="fit", material="line/persistent", first_pts=t[1], last_pts=t[3])
    assert verify.adjudicate(row, t, lambda *a: (0.0, 0.0, 0.0), {})["state"] == "pending"


def test_merge_visits_by_source_and_verdict():
    a = dict(
        reason="print",
        material="p/1/dx",
        programme="p",
        shot="s",
        first_pts=5,
        last_pts=9,
        peak_pts=9,
        peak_px=-6,
        state="pending",
    )
    visits = verify.merge_visits(
        [
            a,
            dict(a, material="p/2/dx"),
            dict(a, shot="r"),
            dict(a, state="conflict"),
            dict(a, first_pts=13, last_pts=13, peak_pts=13),
        ],
        2,
    )
    assert len(visits) == 4
    assert sum(k["windows"] for k in visits) == 5


def test_surface_repairs_never_credit_unreadable_sources():
    rows = [
        dict(reason="ring_tips", status="lost"),
        dict(reason="rail_offset", status="resolved"),
        dict(reason="ice_offset", status="partial"),
        dict(reason="print", status="unscored"),
    ]
    metrics = comp.window_metrics(rows)
    assert metrics["surface"]["resolved_rate"] == pytest.approx(1 / 3)
    assert metrics["scored"] == 3 and metrics["lost"] == 1


def test_snapshot_uses_own_source_bytes(tmp_path):
    source = tmp_path / "code"
    source.mkdir()
    p = source / "cli.py"
    p.write_bytes(b"example=1")
    dest = tmp_path / "artifacts" / "run"
    captured = comp.snapshot_package(source, dest)
    p.write_bytes(b"example=2")
    assert (captured / p.name).read_bytes() == b"example=1"
    with pytest.raises(FileExistsError):
        comp.snapshot_package(source, dest)
