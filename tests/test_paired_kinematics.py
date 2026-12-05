import unittest

import numpy as np


class PairedKinematicsTests(unittest.TestCase):
    def test_quarter_clock_uses_each_actual_exposure_gap(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import quarter_clock
        native = np.array([1., 1.02, 1.06])
        times = quarter_clock(native)
        np.testing.assert_array_equal(times[::4], native)
        np.testing.assert_allclose(times[1:4], [1.005, 1.01, 1.015])
        np.testing.assert_allclose(times[5:8], [1.03, 1.04, 1.05])

    def test_sagittal_bend_distinguishes_extension_from_flexion(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import sagittal_bend
        upper = np.array([[0., -1., 0.]]*2)
        lower = np.array([[0., 0., -1.], [0., 0., 1.]])
        np.testing.assert_allclose(sagittal_bend(upper, lower, [[1., 0., 0.]]*2), [90., -90.])


    def test_cut_uses_immediate_before_across_after_steps(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import cut_steps
        pts = np.array([20, 40, 62, 80, 100]); xyz = np.zeros((5, 3)); xyz[:, 0] = [0, 1, 4, 8, 9]
        rows = cut_steps(2, pts, pts / 1000, {'com': xyz})
        self.assertEqual([r['pts'] for r in rows], [[20, 40], [40, 62], [62, 80]])
        self.assertEqual([r['com']['delta_m'][0] for r in rows], [1, 3, 4])
        self.assertAlmostEqual(rows[1]['com']['speed_m_s'], 3 / .022)

    def test_missing_interior_exposure_is_not_accepted_as_full_shot(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import shot_slices
        scope = {'required_shot_count': 1, 'required_shot_ids': ['x'], 'shots': [{'id': 'x', 'processing':
            {'first_pts': 1, 'last_pts': 5, 'native_frame_count': 3, 'stop_pts_exclusive': 6}}]}
        with self.assertRaisesRegex(ValueError, 'coverage'):
            shot_slices(np.array([1, 5]), scope)

    def test_open_collar_is_not_a_solid_lid(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import Cavity
        yz = np.array([[-1., -1], [-1., 2], [-.5, 2], [0., 1], [1., .5], [1., -1], [0., -1.1]])
        profile = np.vstack([np.c_[np.full(7, side), yz] for side in (-.5, .5)])
        excess = Cavity(profile)(np.array([[[0., 0., 0.], [0., 2., 0.]],
                                           [[.52, -.5, 0.], [0., -.4, 0.]],
                                           [[0., -1.1, 0.], [0., -.4, 0.]]]))
        np.testing.assert_allclose(excess, [0., .02, .1], atol=1.e-9)


    def test_subframe_root_motion_is_visible_when_all_native_poses_match(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import sample_motion, quarter_clock
        from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
        t = np.arange(3) * .02; q = np.zeros((3,55,4)); q[...,3] = 1
        rest = np.zeros((55,3)); rest[:,1] = -np.arange(55)*.03
        parents = np.r_[-1, np.zeros(54, int)]; parents[[4,5,7,8]] = [1,2,4,5]
        mount = np.zeros((2,6,3)); mount[:,1,2] = .1; mount[:,3,2] = -.1; mount[:,5,2] = .1
        p = dict(pts=np.arange(3), time_base=np.array([1,50]), local_quaternion=q, pelvis_world_m=np.zeros((3,3)),
                 rest=rest, parents=parents, mount_local_m=mount, mass_ids=np.array([0]), mass_offsets=np.zeros((1,3)),
                 mass_fraction=np.ones(1))
        dense = quarter_clock(t)
        old = sample_motion(ProgrammeMotion(p), dense)
        new = sample_motion(ProgrammeMotion(dict(p, pelvis_midpoint_offset_m=np.array([[0.,0.,.02],[0.,0.,0.]]))), dense)
        np.testing.assert_allclose(new['rail'][::4], old['rail'][::4], atol=1.e-13)
        self.assertAlmostEqual(new['com'][2,2]-old['com'][2,2], .02)
        self.assertGreater(new['rail_velocity'][1, 0, 2, 2], 1.)


    def test_paired_tails_expose_difference_even_if_marginal_max_is_equal(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import paired_stats
        r = paired_stats(np.array([2., 0., 1.]), np.array([0., 2., 1.]), np.array([5., 7., 9.]))
        self.assertEqual(r['a']['max'], r['b']['max'])
        self.assertEqual(r['b_minus_a']['max'], 2.)
        self.assertEqual(r['b_minus_a']['max_s'], 7.)

    def test_missing_values_are_reported_in_the_same_pairs(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import paired_stats
        r = paired_stats(np.array([2., np.nan, 1.]), np.array([0., 9., 1.]), np.array([5., 7., 9.]))
        self.assertEqual(r['pairs'], 2)
        self.assertEqual(r['eligible'], 3)
        self.assertEqual(r['b']['max'], 1.)


    def test_jump_uses_identical_fixed_transition_times_for_both_models(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import flight_measure
        class Ballistic:
            def __call__(self, t):
                t = np.asarray(t); h = 2.*t - .5*9.80665*t*t
                return dict(com=np.c_[3*t, 0*t, h], skates=np.zeros((len(t),2,6,3)))
        t = np.linspace(.01,.39,13); out=flight_measure(Ballistic(),t)
        self.assertAlmostEqual(out['ballistic_max_m'], 0., places=12)
        self.assertAlmostEqual(out['com_range_xy_m'], 1.14)


    def test_cut_kink_uses_velocity_vectors_not_just_equal_speed_norms(self):
        from calibration.program_tracking.body_tracking.paired_kinematics import cut_velocity_kinks
        p = np.arange(5); rows = [{'role': k, 'source_s':[float(i),float(i+1)], 'com':{'delta_m':[x,0.,0.]}}
            for i,(k,x) in enumerate(zip(['before','across','after'],[1.,-1.,1.]))]
        d = cut_velocity_kinks(rows)['com']
        np.testing.assert_allclose(d['velocity_jump_m_s'], [2.,2.]); self.assertAlmostEqual(d['turn_deg'][0],180.)


if __name__ == '__main__':
    unittest.main()
