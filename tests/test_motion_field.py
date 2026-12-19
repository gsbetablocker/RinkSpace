"""Checks on timing, side assignment and summary denominators for the field test."""

from importlib.util import find_spec
import unittest

import numpy as np

from experiments.motion_field_report import METHODS, SCORES, check_identity, positions
from experiments.motion_windows import interval


def mock_observations(n=220):
    rtm = np.full((n, 23, 3), [500.0, 660.0, 5.0])
    rtm[:, 16, 0] += 50
    return dict(
        pts=256 * np.arange(n) + 512,
        rtm=rtm,
        px_per_m=np.full(n, 100.0),
        mask_valid=np.ones(n, bool),
        shot_ids=np.zeros(n, int),
        boots_offscreen_mask=np.zeros(n, bool),
        stream_drop_mask=np.zeros(n, bool),
    )


@unittest.skipUnless(find_spec("torch"), "Use the body runtime for predictor tests")
class FieldTests(unittest.TestCase):
    def test_bracket_real_episode_and_hide_both_reappearance_frames(self):
        from experiments.motion_field import episodes

        for length in (1, 2, 10, 11, 24, 25):
            with self.subTest(length=length):
                obs = mock_observations()
                end = 95 + length
                obs["rtm"][95:end, 16, 0] = 502
                cases = episodes(obs)
                if length in (1, 25):
                    self.assertFalse(cases)
                    continue
                self.assertEqual(len(cases), 1)
                case = cases[0]
                self.assertEqual(case["pts"], obs["pts"][end])
                self.assertEqual(case["return_frame"], end)
                self.assertEqual(case["case"], "both_15" if length <= 10 else "both_30")
                lo, hi = interval(case["case"])
                self.assertLessEqual(case["start"] + lo, 95)
                self.assertGreater(case["start"] + hi, end + 2)

    def test_invalid_crossing_context(self):
        from experiments.motion_field import episodes

        for reason in ("cut", "stream_drop_mask", "boots_offscreen_mask", "only_one_clear"):
            with self.subTest(reason=reason):
                obs = mock_observations()
                obs["rtm"][96:103, 16, 0] = 501
                self.assertEqual(len(episodes(obs)), 1)
                if reason == "cut":
                    obs["shot_ids"][80:] = 1
                elif reason == "only_one_clear":
                    obs["rtm"][104, 16, 2] = 0
                else:
                    obs[reason][130] = True
                self.assertEqual(episodes(obs), [])

    def test_assignment_needs_duration_separation_and_valid_frames(self):
        from experiments.motion_field import swap_decision

        xyz = np.zeros((13, 2, 3))
        xyz[:, 1, 0] = 0.4
        xyz[8:11, 1, 0] = 0.14
        proposal = xyz[:, ::-1].copy()
        eligible = np.ones(len(xyz), bool)
        eligible[[2, 6]] = False
        choice, gain = swap_decision(xyz, proposal, eligible)
        np.testing.assert_array_equal(np.flatnonzero(choice), [3, 4, 5])
        np.testing.assert_allclose(gain, xyz[:, 1, 0])
        self.assertFalse(swap_decision(xyz, xyz, eligible)[0].any())

    def test_order_is_ignored_for_position_only(self):
        from experiments.motion_field import unordered

        pair = np.array([[[4.0, 3.0], [20.0, 33.0]]])
        self.assertEqual(unordered(pair[:, ::-1], pair)[0], 0)
        self.assertAlmostEqual(unordered(pair[:, ::-1] + [3, 4], pair)[0], 5)


class FieldReportTests(unittest.TestCase):
    def test_no_zero_imputation_or_skipping_zero_error(self):
        a = {"read_" + m: "0" for m in SCORES}
        b = {"read_" + m: "" for m in SCORES}
        c = {"read_" + m: "6" for m in SCORES}
        c["read_net"] = "2"
        stats = positions([a, b, c], "read")
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["current"]["mean"], 3)
        self.assertEqual(stats["net"]["mean"], 1)
        self.assertEqual(stats["net"]["wins"], 1)

    def test_conflicts_are_paired_and_undecided_separate(self):
        z = dict(
            pts=np.arange(4) * 256,
            eligible=np.ones(4, bool),
            readable=np.array([True, True, False, True]),
            oppose=np.array([True, False, False, True]),
            agree=np.array([False, True, False, False]),
        )
        stats = dict(frames=4, eligible=4, readable=3, before=2)
        for k in METHODS:
            z[k + "_swap"] = np.array([True, True, True, False])
            stats[k] = dict(proposals=3, resolved=1, introduced=1, undecided=1, after=2)
        check_identity(z, stats)
        stats["net"]["after"] = 1
        with self.assertRaisesRegex(ValueError, "Wrong assignment"):
            check_identity(z, stats)
        stats["net"]["after"] = 2
        z["pts"][-1] += 256
        with self.assertRaisesRegex(ValueError, "Bad PTS"):
            check_identity(z, stats)


if __name__ == "__main__":
    unittest.main()
