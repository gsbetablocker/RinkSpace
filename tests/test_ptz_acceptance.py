"""Clock-level regression. The full source pass runs through ptz-reconstruct benchmark."""

from pathlib import Path

import numpy as np
import pytest

from rinkspace.review import ptz_acceptance as testbed
from rinkspace.review import ptz_visual_check as visual
from rinkspace.review.ptz_inputs import read


def test_historical_s10_is_pinned_and_not_conditional_on_fit_rows():
    e = Path(__file__).parents[1] / "events" / "ankara_2026"
    cfg = read(e / "ptz_acceptance.json")
    case = cfg["shots"]["s10"]
    assert cfg["output"] == "fit_1213d"
    assert cfg["tb"] == [1, 12800] and cfg["step"] == 256
    assert case["camera_sha256"] == "79e90c4c6309cd657daebccdf29c3a0a2de05bb41f8ab2a2778eecb4c53d86ce"
    targets = case["targets"]["ice.F2:outer"]
    assert len(targets) == 16 and all(t[3] for t in targets)
    assert [row[0] for row in targets] == [
        2168064,
        2213888,
        2214144,
        2214912,
        2215168,
        2215424,
        2216448,
        2216704,
        2216960,
        2217216,
        2217472,
        2217728,
        2217984,
        2218240,
        2218752,
        2219008,
    ]
    assert round(float(np.median([row[1] for row in targets])), 2) == -18.55
    houses, sha = visual.house_policy(dict(job=e / "ptz_audit.json", field=cfg["field"]))
    assert "ice.F2" in houses and sha
    with pytest.raises(ValueError):
        visual.house_policy(dict(job=e / "ptz_audit.json", field="foreign"))


def test_no_credit_for_different_material_or_tip_fallback_in_contour_gate():
    window = dict(shot="s", level="check", material="B", first_pts=256, last_pts=512, reason="ring_contour")
    spec = dict(
        step=256,
        shots={"s": dict(targets={"A": [[256, -17, -16, 1], [512, 0, 0, 0]]})},
        required=[dict(shot="s", material="A", old_clear=1, old_hits=0, positives=1, minimum_hits=1)],
    )
    frames = {("s", 256): ("clear", "check"), ("s", 512): ("weak", "weak")}
    q, _ = testbed.score(spec, [window], [window], frames, [])
    assert q["totals"]["misses"] == 1 and q["totals"]["false_positive_rate"] is None
    windows = [dict(window, material="A", reason="ring_tips")]
    readings = [dict(shot="s", pts=256, material="A", decision="measured", dx_px=-14)]
    q, _ = testbed.score(spec, [], windows, frames, readings)
    assert q["failed"] and q["totals"]["false_positives"] == 1 and q["totals"]["tips_only"] == 1
    readings.append(dict(shot="s", pts=512, material="A", decision="measured", dx_px=0))
    q, _ = testbed.score(spec, [], [dict(window, material="A", last_pts=256)], frames, readings)
    assert not q["failed"]
    with pytest.raises(ValueError, match="PTS"):
        testbed.score(spec, [], [], {}, readings)


def test_two_tips_must_agree_with_chord_and_direction():
    q = dict(
        band_labels=["A"],
        tip_pairs=[
            [0, 0, -13, -7, -10, -11],
            [1, 0, -15, 1, -20, -19],
            [2, 0, -14, -9, 14, 9],
            [3, 0, -14, -8, -7, -7],
        ],
    )
    assert list(visual.confirmed_tips(q)) == [(0, "A", -10.0)]
