import numpy as np
from importlib import import_module, util

MOD='calibration.program_tracking.body_tracking.quality_leg_followup'

def test_photo_supported_window_tapers_to_exact_zero_outside_evidence():
    assert util.find_spec(MOD) is not None, 'need continuous paired foot proposal'
    t=np.arange(31)*.02
    g=import_module(MOD).source_support(t,[.30],.14,.06)
    assert g[15]==1 and g[0]==0 and g[-1]==0
    assert 0<g[10]<1 and np.all((g>=0)&(g<=1))


def test_feasibility_does_not_lower_a_near_floor_or_already_penetrated_foot():
    assert util.find_spec(MOD) is not None
    base=np.array([-.042,-.0198,.13,-.001])
    floor=import_module(MOD).lower_allowance(base)
    assert np.all(floor<=base+1e-12)
    assert floor[0]>=base[0]-.001 and floor[1]>-.02
