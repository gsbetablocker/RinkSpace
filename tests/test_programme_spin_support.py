import numpy as np

from calibration.program_tracking.body_tracking.programme_spin_support import _boot_asymmetry, _supported_heights


def test_profile_direction_reverses_when_the_same_leather_is_mirrored():
    photo=np.full((125,171,3),135,np.uint8)
    photo[30:75,78:96]=[125,155,168]
    photo[72:88,72:130]=[170,194,203]
    photo[86:92,70:125]=[95,102,113]
    x,y=84.,30.
    direct=_boot_asymmetry(photo,[x,y],64.)
    mirrored=_boot_asymmetry(photo[:,::-1],[photo.shape[1]-1-x,y],64.)
    assert np.linalg.norm(direct)>1.
    np.testing.assert_allclose(mirrored,-direct,atol=1e-7)


def test_supported_mass_obeys_gravity_under_a_reach_limit_at_irregular_exposures():
    t=np.array([27.0,27.02,27.04,27.065,27.08,27.10,27.12])
    z=np.array([.90,.91,.99,.91,.92,.92,.90])
    cap=np.array([.93,.93,1.,.905,.95,.95,.93])
    fitted=_supported_heights(t,z,cap)
    assert np.all(fitted<=np.minimum(z,cap)+1e-12)
    slope=np.diff(fitted+.5*9.80665*(t-t[0])**2)/np.diff(t)
    assert np.diff(slope).min()>-1e-11
    uniform=np.full(len(t),.86)
    np.testing.assert_allclose(_supported_heights(t,uniform,cap),uniform)


def test_supported_turn_preserves_one_sided_airborne_acceleration(tmp_path):
    import json

    from calibration.program_tracking.body_tracking.action_clip_input import _sha256
    from calibration.program_tracking.body_tracking.programme_spin_support import continuous_support_load
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion

    ticks=round(53*12800)+np.arange(111)*256
    t=ticks/12800
    spin=tmp_path/'support.json'
    spin.write_text(json.dumps(dict(source_sha256='film',time_base=[1,12800],
                                     spins=[dict(ground=[dict(range=[54.12,54.64])])])),encoding='utf8')
    q=np.zeros((len(t),9,4));q[:,:,3]=1
    clock=np.arange(ticks[0],ticks[-1]+1,32)
    delta=np.zeros((len(clock),3))
    accel=np.zeros((len(clock)-1,2,3))
    # A sharp contact correction, on the original 53.300 s knot, has
    # different physical curvature on its two sides.
    i=np.searchsorted(clock,round(53.30*12800))
    accel[i-1,1]=[12.,-7.,-45.]
    accel[i,0]=[-16.,23.,38.]
    quat_delta=np.zeros((len(clock),1,4))
    path=tmp_path/'air.npz'
    np.savez(path,source_sha256='film',pts=ticks,time_base=[1,12800],support_load_reads_sha256=_sha256(spin),
             parents=[-1,0,0,0,1,2,3,4,5],rest=np.zeros((9,3)),local_quaternion=q,
             pelvis_world_m=np.column_stack((t*0,t*0,1+.004*np.cos(23*t))),
             pelvis_velocity_offset_m_s=np.zeros((len(t),3)),mass_ids=[0],mass_offsets=[[0.,0.,0.]],
             mass_fraction=[1.],mount_local_m=np.zeros((2,6,3)),contact_curve_pts=clock,contact_curve_joints=[4],
             contact_curve_quat_delta=quat_delta,contact_curve_quat_rate=quat_delta,
             contact_curve_root_delta=delta,contact_curve_root_rate=delta,contact_curve_root_acceleration=accel)
    np.savez(tmp_path/'air_phase.npz',pts=ticks)
    before=ProgrammeMotion(path)
    after=ProgrammeMotion(continuous_support_load(tmp_path,path,spin,'with_spin'))
    times=53.30+np.array([-1.e-8,1.e-8])
    np.testing.assert_allclose(after.com_acceleration(times),before.com_acceleration(times),atol=2.e-7)
def test_rocker_velocity_matches_the_interpolated_horizontal_shift():
    import numpy as np
    from scipy.interpolate import CubicHermiteSpline
    from calibration.program_tracking.body_tracking.programme_spin_support import rocker_velocity_operator

    t = np.array([0., .020, .042, .063, .081])
    shift = np.column_stack((np.sin(17*t), np.cos(31*t)))
    query = np.unique(np.r_[np.linspace(t[0], t[-1], 23), t])
    curve = CubicHermiteSpline(t, shift, np.gradient(shift, t, axis=0))
    np.testing.assert_allclose(rocker_velocity_operator(t, query)@shift, curve(query, 1), atol=1e-12)


