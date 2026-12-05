import numpy as np
import pytest

from rinkspace.viewer3d.data import ExposureClock


@pytest.mark.parametrize("rate,speed,duration", [(25,1.,4.), (50,1.,2.), (25,.5,8.)])
def test_source_exposures_and_wall_duration(rate, speed, duration):
    pts=np.int64(2**60)+np.arange(101)*4
    clock=ExposureClock(pts,(1,rate*4))
    assert clock.nominal_rate==rate
    assert clock.index(duration,speed)==100


def test_variable_exposures_seek_pause_speed_and_last_exposure_hold():
    clock=ExposureClock([2100,2120,2200,2220],(1,1000))
    assert [clock.index(t,1) for t in (0,.019,.020,.099,.100,.119,.120,.139)]==[0,0,1,1,2,2,3,3]
    clock.reset(1,12.)
    assert clock.index(12.15,.5)==1
    assert clock.index(12.17,.5)==2
    clock.reset(3,20.)
    assert clock.index(20.021,1)==0
