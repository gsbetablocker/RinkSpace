import importlib.util
import numpy as np
import pytest


def test_scoped_joint_composition_refuses_to_truncate_a_correction_or_override_another_one():
    name='calibration.program_tracking.body_tracking.quality_component_merge'
    assert importlib.util.find_spec(name), 'no exact local component composition'
    from calibration.program_tracking.body_tracking.quality_component_merge import compose_joints
    base=np.zeros((20,5,4));base[:,:,3]=1;branch=base.copy();branch[7:11,2]=[.6,0,0,.8]
    assembled=base.copy();assembled[:,3]=[0,.6,0,.8];win=np.zeros(20,bool);win[5:13]=True
    out,changed=compose_joints(base,assembled,branch,[2],win)
    np.testing.assert_array_equal(out[:,3],assembled[:,3]);np.testing.assert_array_equal(out[:,2],branch[:,2]);assert changed.sum()==4
    with pytest.raises(ValueError,match='cut'):compose_joints(base,assembled,branch,[2],np.arange(20)<9)
    assembled[6,2]=branch[7,2]
    with pytest.raises(ValueError,match='overlap'):compose_joints(base,assembled,branch,[2],win)
