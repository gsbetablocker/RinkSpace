import unittest
from unittest.mock import patch

import numpy as np

from calibration.program_tracking.body_tracking import programme_skate_assembly
from calibration.program_tracking.body_tracking.programme_skate_assembly import assembly


class ProgrammeSkateAssemblyTests(unittest.TestCase):
    def test_clothing_coverage_preserves_both_complete_skates(self):
        foot = np.array([[0., .06, 0.], [0., -.08, .17], [0., -.08, -.06],
                         [0., -.125, -.09], [0., -.133, .045], [0., -.12, .19]])
        seed = {"mount_local_m": np.stack((foot, foot * .98))}
        section = np.array([[-.065, -.03, .03, -.08], [.03, -.04, .04, -.08],
                            [.17, -.025, .025, -.08]])
        foot_surface = (np.stack((section, section * .98)), np.full((2, 3), -.04))
        with patch.object(programme_skate_assembly, "_neutral_foot_sections", return_value=foot_surface):
            bare = programme_skate_assembly.complete_equipment(seed)
            for coverage in ("tights_over_cuff", "fully_covered"):
                with self.subTest(coverage=coverage):
                    covered = programme_skate_assembly.complete_equipment(dict(seed, skate_appearance=coverage))
                    for field in ("skate_dimensions_m", "mount_local_m", "skate_mesh_local_m",
                                  "skate_mesh_faces", "skate_mesh_parts", "skate_cavity_local_m",
                                  "skate_cavity_faces", "skate_edge_local_m"):
                        np.testing.assert_array_equal(covered[field], bare[field])

    def test_asymmetric_anatomical_last_does_not_bend_or_taper_steel(self):
        mount=np.array([[.015,.06,0],[.015,-.08,.17],[.015,-.08,-.06],
                        [.015,-.125,-.09],[.015,-.133,.045],[.015,-.120,.19]])
        shell=np.zeros((2,14,3))
        shell[:,:7,0]=-.045
        shell[:,7:,0]=.060
        stations=np.array([[-.08,-.045,.045,-.074],[0,-.03,.055,-.075],[.19,-.002,.06,-.079]])
        base=dict(mount_local_m=np.stack((mount,mount)),boot_shell_local_m=shell,
                  anatomical_skate_sections=np.stack((stations,stations)))
        result=assembly(base,[.245,.096,.15,.05,.026,.012])
        faces=result['skate_mesh_faces']
        ids=np.unique(faces[np.isin(result['skate_mesh_parts'],['toe_pick_head','steel_runner'])])
        for side,mesh in enumerate(result['skate_mesh_local_m']):
            steel=mesh[ids,0]
            self.assertAlmostEqual(float(np.ptp(steel)),.0038,places=7)
            self.assertAlmostEqual(float((steel.max()+steel.min())/2),mount[4,0],places=7)
            self.assertAlmostEqual(float(result['mount_local_m'][side,5,2]-result['mount_local_m'][side,3,2]),.283,places=6)

