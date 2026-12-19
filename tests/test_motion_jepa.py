"""Offline regression tests, including two-sided and causal leakage probes."""
from importlib.util import find_spec
import unittest

import numpy as np

from experiments.motion_windows import (CASES, LENGTH, Programme, bridge, features, interval,
                                         sample, states, starts, world)
from experiments.motion_report import aggregate, score_case


def mock_clip(corrupt=None):
    rng = np.random.default_rng(43)
    n = LENGTH
    pts = np.arange(n) * 256 + 1024
    points = rng.standard_normal((n, 22, 3))
    shoe = rng.standard_normal((n, 2, 3))
    rot = np.tile(np.eye(3), (n, 2, 1, 1))
    if corrupt:
        lo, hi = interval(corrupt)
        if corrupt.startswith("future"):
            points[lo:hi] += rng.standard_normal(points[lo:hi].shape)
        for side, skip in enumerate(("right", "left")):
            if not corrupt.startswith(skip):
                points[lo:hi, [4+side, 7+side, 10+side]] += 1e3
                shoe[lo:hi, side] += 1e3
                rot[lo:hi, side, :2] *= -1
    state, basis = features(points, shoe, rot)
    return Programme({}, np.array([0]), state, points[:, 0], basis, shoe, pts, np.zeros(n), np.zeros(n))


class WindowTests(unittest.TestCase):
    def test_macro_does_not_overweight_long_shots_or_cancel_seeds(self):
        errors = np.array([[10, 10, 40], [20, 20, 60]], float)[:, :, None, None]
        stats = aggregate(errors, np.array([0, 0, 1]))
        self.assertEqual(stats["mean"], 32.5)
        self.assertEqual(stats["by_fold"], [15, 50])
        self.assertEqual(stats["by_seed"], [25, 40])
        self.assertEqual(stats["pooled"], 160 / 6)

    def test_single_side_score_ignores_visible_foot(self):
        p = mock_clip()
        case = "left_15"
        methods = ["world", "pelvis", "direct", "direct_long", "frozen", "tuned"]
        meta = dict(clock=dict(time_base=[1, 12800]), test_windows=1, shots=["s01"],
                    label="test", programme="mock")
        config = dict(seeds=[1, 2], programmes=[meta], methods=methods)
        y = np.zeros((1, 15, 2, 3))
        refs = [dict(start=p.start, pts=p.pts, shot=p.shot.astype(int), element=np.full(LENGTH, ""),
                     left_15_target=y, left_15_delta=y)]
        outputs = {}
        for seed, offset in [(1, -.01), (2, .01)]:
            pred = np.zeros((len(CASES), 1, max(CASES.values()), 2, 3))
            pred[..., 0, 0] = offset
            pred[..., 1, 1] = 10.
            outputs[seed, 0] = {method: pred for method in methods[2:]}
        scores, rows = score_case(config, case, refs, outputs)
        self.assertAlmostEqual(scores["methods"]["tuned"]["mean"], 10.)
        self.assertAlmostEqual(rows[0]["direct"], 10.)
        self.assertEqual(rows[0]["first_pts"], p.pts[42])
        self.assertEqual(rows[0]["last_pts"], p.pts[56])

    def test_clock_gaps_and_cuts(self):
        sid = np.arange(500) // 250
        bad = np.zeros(500, dtype=bool)
        bad[200] = True
        ix = starts(bad, sid)
        self.assertIn(100, ix)
        self.assertIn(250, ix)
        self.assertIn(400, ix)
        self.assertFalse(np.any((ix <= 200) & (ix+LENGTH > 200)))
        self.assertFalse(np.any((ix < 250) & (ix+LENGTH > 250)))
        self.assertTrue((np.diff(ix[ix % LENGTH == 0]) >= LENGTH).all())

    def test_constant_velocity_bridges(self):
        y = np.arange(LENGTH)[None, :, None, None] * .54 + .02
        for key in CASES:
            lo, hi = interval(key)
            np.testing.assert_allclose(bridge(y, lo, hi), y[:, lo:hi], atol=1e-10)

    def test_no_target_in_conditioning(self):
        p = mock_clip()
        for key in CASES:
            with self.subTest(case=key):
                a, b = sample(p, key), sample(mock_clip(key), key)
                for field in ("base", "axes", "cue", "delta", "scale"):
                    np.testing.assert_array_equal(a[field], b[field])
                self.assertGreater(np.abs(a["target"] - b["target"]).max(), 100)
                lo, hi = interval(key)
                y = a["base"] + world(a["target"], a["axes"])
                np.testing.assert_allclose(y[0], p.shoe[lo:hi], atol=1e-12)


@unittest.skipUnless(find_spec("torch"), "GPU runtime includes torch")
class TrainingTests(unittest.TestCase):
    def test_disjoint_folds(self):
        from experiments.motion_jepa import split
        owner = np.repeat(np.arange(5), 3)
        grid = np.arange(15) % 3 == 1
        all_test = []
        for i in range(5):
            train, test = split(owner, grid, i)
            self.assertNotIn(i, owner[train])
            self.assertEqual(set(owner[test]), {i})
            self.assertEqual(len(train), 12)
            all_test.extend(test)
        np.testing.assert_array_equal(all_test, np.flatnonzero(grid))

    def test_no_target_in_student(self):
        import torch
        from experiments.motion_jepa import Windows, Encoder, decode, head
        torch.set_num_threads(1)
        torch.manual_seed(0)
        enc, dec = Encoder(states(mock_clip()).shape[2]+3).eval(), head(8).eval()
        for i, key in enumerate(CASES):
            with self.subTest(case=key), torch.no_grad():
                data = Windows([mock_clip(), mock_clip(key)], torch.device("cpu"))
                full, x, query, valid, cue, delta, target, scale = data.batch(torch.arange(2), torch.tensor([i, i]))
                self.assertFalse(torch.equal(full[0], full[1]))
                self.assertFalse(torch.equal(target[0], target[1]))
                self.assertEqual(valid[0].sum(), CASES[key]*(1 if key.startswith(("left", "right")) else 2))
                for tensor in (x, query, valid, cue, delta, scale):
                    self.assertTrue(torch.equal(tensor[0], tensor[1]))
                pred = decode(dec, enc(x, query), cue, delta, scale)
                torch.testing.assert_close(pred[0], pred[1])


if __name__ == "__main__":
    unittest.main()
