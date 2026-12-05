import unittest
import numpy as np


class QualityArmTests(unittest.TestCase):
    def test_reserved_endpoints_are_closed_and_bound_to_shot(self):
        from calibration.program_tracking.body_tracking import quality_arm as arm
        pts = np.array([100, 104, 108, 112, 116]); shots = np.array(['a'] * 4 + ['b'])
        window = dict(shot='a', protect_first_pts=104, protect_last_pts=112)
        np.testing.assert_array_equal(arm.reserved_mask(pts, shots, [window]), [0,1,1,1,0])
        with self.assertRaises(ValueError):
            arm.reserved_mask(pts, shots, [dict(window,protect_last_pts=116)])

    def test_two_link_moves_toward_observation_not_toward_a_smoother_pose(self):
        from calibration.program_tracking.body_tracking import quality_arm as arm
        n = 35
        chain = np.broadcast_to([[0.,0,0],[.28,0,0],[.31,.25,0]],(n,3,3))
        rot = np.broadcast_to(np.eye(3),(n,2,3,3))
        jac = np.broadcast_to([[400.,0,0],[0,400.,0]],(n,2,2,3))
        uv = chain[:,1:,:2]*400
        residual = np.zeros_like(uv); residual[...,1] = 12
        weight = np.ones((n,2)); lock = np.zeros(n,bool); lock[:6] = True
        step, _ = arm.two_link_step(chain,rot,jac,residual,weight,lock)
        self.assertTrue(np.all(step[:6] == 0))
        from scipy.spatial.transform import Rotation as R
        A, B = R.from_rotvec(step[20]).as_matrix()
        elbow = chain[20,0] + A @ (chain[20,1]-chain[20,0])
        wrist = elbow + A @ B @ (chain[20,2]-chain[20,1])
        new = np.array([elbow,wrist])[:,:2]*400
        self.assertLess(np.linalg.norm(new-(uv[20]+residual[20])), .75*np.linalg.norm(residual[20]))
        base,_ = arm.two_link_step(chain,rot,jac,residual*0,weight,lock)
        self.assertTrue(np.all(base == 0))

    def test_ambiguous_or_excluded_pixels_cannot_drive_the_arm(self):
        from calibration.program_tracking.body_tracking import quality_arm as arm
        n = 17; uv = np.zeros((n,55,2)); wh = np.zeros((n,133,3)); raw = np.zeros((n,17,3))
        for s in [0,1]:
            for j in [0,1,2]:
                pos = np.array([300+280*s+60*j,350+25*j]); uv[:,16+2*j+s] = pos
                for data,c in [(raw,.99),(wh,4.)]: data[:,5+2*j+s]=np.r_[pos+[0,8],c]
            wh[:,91+21*s]=wh[:,9+s]
        skip = np.zeros(n,bool); skip[8] = True
        p,w,_ = arm.source_sites(uv,wh,raw,0,skip)
        self.assertTrue((w[5] > 0).all()); self.assertTrue((w[8] == 0).all())
        wh[:,9,:2]=wh[:,10,:2]; p,w,_ = arm.source_sites(uv,wh,raw,0,skip)
        self.assertTrue(np.all(w[:,1] == 0))

if __name__ == '__main__':
    unittest.main()
