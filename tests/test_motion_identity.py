"""Regression checks for the read-only foot-identity alarm."""

from importlib.util import find_spec
import unittest

import numpy as np


def data(n=12):
    return dict(
        r=np.ones(n, int),
        y=np.ones(n, int),
        heights=np.tile([0.0, 0.10], (n, 1)),
        support=np.tile([0.8, 0.2], (n, 1)),
        blocked=np.zeros(n, bool),
        shot=np.zeros(n, int),
        gains=dict(net=np.full(n, np.nan), pelvis=np.full(n, np.nan)),
    )


@unittest.skipUnless(find_spec("torch"), "Use the body CUDA environment")
class DetectorChecks(unittest.TestCase):
    def test_review_categories_are_disjoint(self):
        from experiments.motion_identity_report import classify

        d = np.array([45, -11])
        self.assertEqual(classify("R", d, False)[0], "likely_fp")
        self.assertEqual(classify("L", d, False)[0], "suspect")
        self.assertEqual(classify("U", d, False)[0], "unclear")
        self.assertEqual(classify("?", d, False)[0], "unclear")
        self.assertEqual(classify("L", d, True)[0], "known")

    def test_only_entire_stable_holds_are_deprioritized(self):
        from experiments.motion_identity_report import stable_hold

        x = data()
        side = np.zeros(12, int)
        heights, support = x["heights"], x["support"]
        self.assertTrue(stable_hold(side, heights, support))
        side[-1] = -1
        self.assertFalse(stable_hold(side, heights, support))
        side[-1] = 0
        support[0, 0] = .2
        self.assertFalse(stable_hold(side, heights, support))
        support[0, 0] = .8
        heights[2, 1] = .02
        self.assertFalse(stable_hold(side, heights, support))

    def test_projected_pair_requires_visibility_separation_and_match(self):
        from experiments.motion_identity import visual_vote

        pose = np.zeros((5, 17, 3))
        uv = np.tile([[280.0, 720.0], [390.0, 700.0]], (5, 1, 1))
        pose[:, 15:17, :2] = uv[:, ::-1]
        pose[0, 15:17, :2] = uv[0]
        pose[2, 15:17, :2] += 200
        pose[3, 16, :2] = pose[3, 15, :2]
        pose[:, 15:17, 2] = 0.85
        pose[4, 15, 2] = 0.1
        votes, _ = visual_vote(uv, pose, np.full(5, 300.0), 0.60)
        np.testing.assert_array_equal(votes, [-1, 1, 0, 0, 0])

    def test_physical_and_inferred_support_must_coincide(self):
        from experiments.motion_identity import decisions

        x = data()
        self.assertTrue(decisions(**x)["alert"].all())
        x["support"][:] = [0.07, 0.8]
        self.assertFalse(decisions(**x)["alert"].any())
        x["heights"][:] = [0.20, 0.20]
        self.assertFalse(decisions(**x)["alert"].any())

    def test_continuity_with_one_detector_only(self):
        from experiments.motion_identity import decisions

        x = data()
        x["y"][:] = 0
        x["gains"]["net"][:] = 0.09
        self.assertFalse(decisions(**x)["alert"].any())
        x["gains"]["pelvis"][:] = 0.06
        self.assertTrue(decisions(**x)["alert"].all())

    def test_bridge_does_not_count_as_direct_hit(self):
        from experiments.motion_identity import decisions

        x = data(7)
        x["r"][3] = x["y"][3] = 0
        m = decisions(**x)
        self.assertEqual(m["direct"].sum(), 6)
        self.assertEqual(m["alert"].sum(), 7)
        x["blocked"][3] = True
        self.assertFalse(decisions(**x)["alert"].any())
        x["blocked"][3] = False
        x["r"][3] = x["y"][3] = -1
        self.assertFalse(decisions(**x)["alert"].any())

    def test_cuts_and_gaps(self):
        from experiments.motion_identity import decisions, related

        x = data(8)
        x["shot"][4:] = 1
        self.assertFalse(decisions(**x)["alert"].any())
        x = data(12)
        x["r"][4:8] = x["y"][4:8] = 0
        self.assertFalse(decisions(**x)["alert"].any())
        self.assertEqual(len(related(np.ones(6, bool), np.zeros(6, bool), np.arange(6) // 3)), 2)

    def test_edge_minimum_and_support_columns(self):
        from experiments.motion_identity import ice_contact

        packet = dict(
            skate_world_rotation=np.tile(np.eye(3), (1, 2, 1, 1)),
            skate_edge_local_m=np.zeros((2, 2, 4, 3)),
            skate_world_origin_m=np.full((1, 2, 3), 0.12),
            contact_state_names=np.array(["left_support", "both_support", "airborne", "right_support"]),
            contact_state_probabilities=np.array([[0.1, 0.2, 0.3, 0.4]]),
        )
        packet["skate_edge_local_m"][0, 1, 2, 2] = -0.13
        h, p = ice_contact(packet, np.array([0]))
        np.testing.assert_allclose(h, [[-0.01, 0.12]])
        np.testing.assert_allclose(p, [[0.3, 0.6]])


if __name__ == "__main__":
    unittest.main()
