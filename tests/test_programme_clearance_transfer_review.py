import importlib.util

import numpy as np


def test_same_total_different_foot_and_time_is_not_nonregression():
    module='calibration.program_tracking.body_tracking.programme_rigid_clearance_review'
    assert importlib.util.find_spec(module), 'missing paired union and foot-specific accounting'
    from calibration.program_tracking.body_tracking.programme_rigid_clearance_review import paired_levels
    a=np.array([[-.03,.1],[-.04,-.07],[.1,.1]])
    b=np.array([[.01,.1],[.1,-.035],[.1,-.03]])
    result=paired_levels(a,b,np.array([10.,10.02,10.04]))
    assert result['20mm']['any']=={'before':2,'after':2,'new':1,'resolved':1}
    assert result['20mm']['left']['resolved']==2
    assert result['20mm']['right']['new']==1
    assert result['after']['right']['worst_source_s']==10.02


def test_quality_parent_can_change_only_bound_vertical_root_not_the_horizontal_path():
    import pytest
    from calibration.program_tracking.body_tracking import programme_rigid_clearance_review as review
    assert hasattr(review,'validate_motion_parent')
    a=dict(pelvis_world_m=np.zeros((6,3)));b: dict=dict(a,pelvis_world_m=a['pelvis_world_m'].copy(),quality_baseline_sha256='parent',quality_mass_policy='reference_z_on_source_supports')
    b['pelvis_world_m'][3,2]=.001
    review.validate_motion_parent(a,b,'parent')
    b['pelvis_world_m'][3,0]=.01
    with pytest.raises(ValueError):review.validate_motion_parent(a,b,'parent')
    with pytest.raises(ValueError):review.validate_motion_parent(a,b,'other')
