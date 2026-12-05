import importlib.util
import numpy as np


def test_lobe_does_not_invent_unseen_exit_or_facing_from_source_pixels():
    name='calibration.program_tracking.body_tracking.quality_action_review'
    assert importlib.util.find_spec(name), 'missing paired turn geometry'
    from calibration.program_tracking.body_tracking.quality_action_review import lobe_geometry
    t=np.array([3.,3.1,3.2,3.3,3.4]);u=t-t.mean();xy=np.stack([u,u*u],axis=1);axis=np.tile([1.,0.],(len(t),1))
    measures=lobe_geometry(t,xy,axis,3.5)
    assert measures[1] is None and measures[0]['facing_cos']>.99
    np.testing.assert_allclose(measures[0]['curvature_m_inv'],2.,atol=1e-9)
    rev=lobe_geometry(t,xy,-axis,3.5);assert rev[0]['facing_cos']<-.99
