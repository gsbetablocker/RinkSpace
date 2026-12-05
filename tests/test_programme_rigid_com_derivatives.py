import numpy as np
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.programme_visible_rocker import lifted_chord_seed
from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion


def test_chained_flight_observations_preserve_ambiguous_contacts(tmp_path):
    import json
    import pytest
    from calibration.program_tracking.body_tracking.action_clip_input import _sha256
    from calibration.program_tracking.body_tracking.programme_height_support import floor_observations, filmed_flights

    film=dict(source_sha256='test source',time_base=[1,50])
    primary=tmp_path/'primary.json'
    primary.write_text(json.dumps(dict(film,flights=[])))
    earlier=tmp_path/'first.json'
    flight=dict(off=[.10,.12],on=[.20,.22],source_pts=[5,6,10,11])
    ambiguous=dict(shot='s01',range=[.32,.36])
    base=dict(film,base_airborne_sha256=_sha256(primary),ground=[])
    earlier.write_text(json.dumps(dict(base,flights=[flight],exclude_glide_inference=[ambiguous])))
    latest=tmp_path/'next.json'
    latest.write_text(json.dumps(dict(base,flights=[],previous_floor_file=earlier.name,previous_floor_sha256=_sha256(earlier))))
    packet=dict(time_base=[1,50],pts=np.arange(30),filmed_floor_reads_sha256=_sha256(latest))
    assert floor_observations(latest)['exclude_glide_inference']==[ambiguous]
    assert filmed_flights(primary,latest,packet)==[flight]
    with pytest.raises(ValueError,match='native exposures'):
        filmed_flights(primary,latest,dict(packet,pts=np.arange(0,30,2)))
    earlier.write_text(earlier.read_text()+' ')
    with pytest.raises(ValueError,match='earlier filmed glide readings changed'):
        floor_observations(latest)


def test_ballistic_mass_preserves_articulated_subframe_curve_and_support(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from calibration.program_tracking.body_tracking import programme_flight_contact_fit as flight
    from calibration.program_tracking.body_tracking.action_clip_input import _sha256

    clock = np.arange(0, 256*17, 256)
    t = clock/12800
    parents = np.array([-1,0,0,0,1,2,3,4,5])
    rest = np.zeros((9,3))
    for i,parent in enumerate(parents[1:], 1):
        rest[i] = rest[parent]+[.04*(-1)**i,.02,-.17]
    q = np.zeros((len(t),9,4))
    q[:,:,3] = 1.
    local_clock = np.arange(clock[2], clock[-3]+1, 128)
    delta = np.zeros((len(local_clock),1,4))
    delta[1:-1:2,0,0] = .006
    zero = np.zeros((len(local_clock),3))
    reads = tmp_path/'flight.json'
    reads.write_text(json.dumps(dict(source_sha256='film',time_base=[1,12800],
        flights=[dict(name='jump',shot='s01',off=[.04,.08],on=[.22,.28])])),encoding='utf8')
    path = tmp_path/'motion.npz'
    np.savez(path, pts=clock,time_base=[1,12800],source_sha256='film',camera_sha256='camera',
        ballistic_reads_sha256=_sha256(reads),parents=parents,rest=rest,local_quaternion=q,
        pelvis_world_m=np.column_stack((t,2*t,np.sin(2*t))),pelvis_velocity_offset_m_s=np.zeros((len(t),3)),
        mass_ids=[0,7,8],mass_offsets=np.zeros((3,3)),mass_fraction=[.7,.15,.15],mount_local_m=np.zeros((2,6,3)),
        contact_curve_pts=local_clock,contact_curve_joints=[4],contact_curve_quat_delta=delta,
        contact_curve_quat_rate=np.zeros_like(delta),contact_curve_root_delta=zero,contact_curve_root_rate=zero)
    np.savez(tmp_path/'motion_phase.npz',pts=clock)
    camera=SimpleNamespace(shot_ids=np.repeat('s01',len(clock)))
    monkeypatch.setattr(flight,'calibration',lambda _:({'source':{'sha256':'film'},'camera':{'sha256':'camera'}},clock,None,camera))
    before = ProgrammeMotion(path)
    after = ProgrammeMotion(flight.conserve_subframe_mass(None,tmp_path,path,reads,'candidate'))
    times = np.arange(.081,.219,.0007)
    np.testing.assert_allclose(after.rot(times),before.rot(times),atol=1e-12)
    np.testing.assert_allclose(after.com_acceleration(times),np.tile([0,0,-9.80665],(len(times),1)),atol=.005)
    support=np.array([.015,.04,.28,.31])
    for derivative in (0,1):
        np.testing.assert_allclose(after.xyz(support,derivative),before.xyz(support,derivative),atol=1e-9)
    np.testing.assert_allclose(after.xyz(t),after.packet['pelvis_world_m'],atol=1e-10)


def test_heading_change_reproduces_contact_velocity_at_a_moving_ankle():
    from calibration.program_tracking.body_tracking.programme_glide_contact import heading_velocity_terms
    ankle=np.array([[.4,.7,.12]])
    velocity=np.array([[1.2,.6,0.]])
    lever=np.array([[[-.03,-.08,-.085],[.06,.015,-.091],[.18,.11,-.08]]])
    stations=np.array([[.1,.75,.15]])
    beta, rate, original_rate=.49,-.83,.51
    def skate(t):
        turn=Rotation.from_rotvec([0.,0.,beta+(original_rate+rate)*t]).as_matrix()
        return ankle[:,None]+velocity[:,None]*t+lever@turn.T
    native_velocity=(velocity[:,None]+np.cross([0.,0.,original_rate],lever))[:,:,:2]
    along,across,internal,radius=heading_velocity_terms(
        ankle[:,None]+lever,stations,ankle,velocity[:,:2],(native_velocity*stations[:,:,None]).sum(1))
    expected=np.cos(beta)*across-np.sin(beta)*along+internal+rate*radius
    h=1e-6
    finite=(((skate(h)-skate(-h))[:,:,:2]*stations[:,:,None]).sum(1))/(2*h)
    axis=skate(0)[:,-1,:2]-skate(0)[:,0,:2]
    axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    np.testing.assert_allclose(expected,axis[:,0]*finite[:,1]-axis[:,1]*finite[:,0],atol=1e-9)


def test_planted_knee_keeps_the_global_ankle_and_skate_after_pelvis_motion():
    from calibration.program_tracking.body_tracking.programme_world_ik import planted_leg
    from calibration.program_tracking.body_tracking.programme_world_motion import evaluate_fk
    parents=np.array([-1,0,0,0,1,2,3,4,5])
    rest=np.array([[0,0,0],[-.1,0,0],[.1,0,0],[0,0,.2],[-.1,0,-.4],[.1,0,-.4],
                   [0,0,.4],[-.1,0,-.78],[.1,0,-.78]])
    packet=dict(rest=rest,parents=parents,mass_ids=[0],mass_fraction=[1],mass_offsets=np.zeros((1,3)))
    local=np.tile(np.eye(3),(3,len(parents),1,1));root=np.zeros((3,3))
    local[:,0]=Rotation.from_rotvec([[0,0,.3],[0,0,-.4],[0,0,.75]]).as_matrix()
    local[:,4]=Rotation.from_rotvec([[.5,.04,0],[.65,-.03,.01],[.8,.02,0]]).as_matrix()
    local[:,5]=Rotation.from_rotvec([[.9,0,0],[.55,0,0],[.67,0,0]]).as_matrix()
    mount=np.broadcast_to(np.arange(18).reshape(1,6,3)*.01,(2,6,3))
    joints,rot,gear,_=evaluate_fk(root,local,packet,mount)
    shift=np.array([[0,0,-.006],[.008,.003,.002],[.003,0,.004]])
    candidate=local.copy()
    for side in (0,1):
        for key,value in zip((side+1,side+4,side+7),planted_leg(local,rot,joints,rest,side,shift),strict=True):
            candidate[:,key]=value
    after,R,skates,_=evaluate_fk(root+shift,candidate,packet,mount)
    np.testing.assert_allclose(after[:,[7,8]],joints[:,[7,8]],atol=1e-10)
    np.testing.assert_allclose(R[:,[7,8]],rot[:,[7,8]],atol=1e-10)
    np.testing.assert_allclose(skates,gear,atol=1e-10)

    # A straightening leg can give up horizontal reach while keeping its
    # steel on precisely the same plane.
    long_shift=np.tile([.55,0.,0.],(len(root),1))
    for key,value in zip((1,4,7),planted_leg(local,rot,joints,rest,0,long_shift,preserve_target_height=True),strict=True):
        candidate[:,key]=value
    extended,_,steel,_=evaluate_fk(root+long_shift,candidate,packet,mount)
    np.testing.assert_allclose(steel[:,0,:,2],gear[:,0,:,2],atol=1e-9)
    assert np.linalg.norm(extended[:,7,:2]-joints[:,7,:2],axis=1).min()>.01


def test_submillimetre_support_correction_stays_on_the_existing_knee_branch():
    from calibration.program_tracking.body_tracking.programme_world_ik import planted_leg
    from calibration.program_tracking.body_tracking.programme_world_motion import evaluate_fk

    parents=np.array([-1,0,0,0,1,2,3,4,5])
    rest=np.array([[0,0,0],[-.1,0,0],[.1,0,0],[0,0,.2],[-.1,0,-.4],
                   [.1,0,-.4],[0,0,.4],[-.1,0,-.78],[.1,0,-.78]])
    packet=dict(rest=rest,parents=parents,mass_ids=[0],mass_fraction=[1],mass_offsets=np.zeros((1,3)))
    local=np.tile(np.eye(3),(2,len(parents),1,1))
    local[:,4]=Rotation.from_rotvec([-.15,0,0]).as_matrix()
    root=np.zeros((2,3));mount=np.zeros((2,6,3))
    joints,world,_,_=evaluate_fk(root,local,packet,mount)
    shift=np.array([[0.,0.,.0002],[0.,0.,.0002]])
    changes=planted_leg(local,world,joints,rest,0,shift,keep_knee_branch=[True,False])
    for joint,change in zip((1,4,7),changes,strict=True):
        local[:,joint]=change
    pose,_,_,_=evaluate_fk(root+shift,local,packet,mount)
    np.testing.assert_allclose(pose[:,7],joints[:,7],atol=1e-10)
    assert np.linalg.norm(pose[0,4]-joints[0,4])<.003
    assert np.linalg.norm(pose[1,4]-joints[1,4])>.025


def test_articulated_com_and_root_between_native_exposures():
    # Feet carry off-axis masses. The rotating root and child joints produce
    # both tangential and centripetal acceleration even at constant root speed.
    t=np.array([.02,.041,.063,.084,.105,.125])
    parents=np.array([-1,0,0,0,1,2,3,4,5])
    bones=len(parents);rest=np.zeros((bones,3))
    for i in range(1,bones):
        rest[i]=rest[parents[i]]+[.05*(-1)**i,.02,-.15]
    rv=np.zeros((len(t),bones,3));rv[:,0,2]=3*t
    rv[:,1,1]=4*t;rv[:,4,0]=4*t**2;rv[:,8,2]=-1.5*t
    root=np.column_stack((t,2*t,-.6*t*t))
    offsets=np.zeros_like(root);offsets[2,2]=.03
    mid=np.zeros_like(root[1:]);mid[2,2]=.0008
    packet=dict(pts=np.rint(t*1000).astype(int),time_base=[1,1000],
                pelvis_world_m=root,pelvis_velocity_offset_m_s=offsets,pelvis_midpoint_offset_m=mid,
                local_quaternion=Rotation.from_rotvec(rv.reshape(-1,3)).as_quat().reshape(len(t),bones,4),
                rest=rest,parents=parents,mount_local_m=np.zeros((2,6,3)),mass_ids=[0,7,8],
                mass_offsets=np.array([[.01,0,.10],[0,.03,-.04],[.04,.12,-.02]]),mass_fraction=[.80,.1,.1])
    f=ProgrammeMotion(packet)
    np.testing.assert_allclose(f.xyz(t),root,atol=1e-12)
    np.testing.assert_allclose(f.xyz(t,1),np.gradient(root,t,axis=0,edge_order=2)+offsets,atol=1e-10)
    baseline=ProgrammeMotion({k:v for k,v in packet.items() if k!='pelvis_midpoint_offset_m'})
    from calibration.program_tracking.body_tracking.programme_gravity import translation_matrices
    fractions=np.array([.001,.25,.5,.75,.999])
    pos,acc=translation_matrices(t,fractions)
    controls=np.r_[root[:,2],np.gradient(root,t,axis=0,edge_order=2)[:,2]+offsets[:,2],mid[:,2]]
    grid=(t[:-1,None]+np.diff(t)[:,None]*fractions).ravel()
    np.testing.assert_allclose(pos@controls,f.xyz(grid)[:,2],atol=1e-12)
    np.testing.assert_allclose(acc@controls,f.xyz(grid,2)[:,2],atol=1e-9)
    centres=(t[:-1]+t[1:])*.5
    np.testing.assert_allclose(f.xyz(centres)-baseline.xyz(centres),mid,atol=1e-12)
    sample=t[:-1]+.37*np.diff(t);h=1.e-5
    finite=(f(sample-h)['com']-2*f(sample)['com']+f(sample+h)['com'])/(h*h)
    np.testing.assert_allclose(f.com_acceleration(sample),finite,atol=3e-5)
    quarters=np.zeros((len(t)-1,2,3))
    quarters[1]=[[.0001,-.0002,.0003],[-.0003,.0001,.0002]]
    amended=ProgrammeMotion(dict(packet,pelvis_quarter_offset_m=quarters))
    pos,acc=translation_matrices(t,fractions,quarters=True)
    all_controls=np.r_[controls,quarters[:,0,2],quarters[:,1,2]]
    np.testing.assert_allclose(pos@all_controls,amended.xyz(grid)[:,2],atol=1e-12)
    np.testing.assert_allclose(acc@all_controls,amended.xyz(grid,2)[:,2],atol=1e-9)
    np.testing.assert_allclose(amended.xyz(t),f.xyz(t),atol=1e-12)
    np.testing.assert_allclose(amended.xyz(t,1),f.xyz(t,1),atol=1e-10)
    np.testing.assert_allclose(amended.xyz(.5*(t[1:]+t[:-1])),f.xyz(.5*(t[1:]+t[:-1])),atol=1e-12)
    for k,fraction in enumerate((.25,.75)):
        qtime=t[:-1]+fraction*np.diff(t)
        np.testing.assert_allclose(amended.xyz(qtime)-f.xyz(qtime),quarters[:,k],atol=1e-12)
    finite=(amended(sample-h)['com']-2*amended(sample)['com']+amended(sample+h)['com'])/(h*h)
    np.testing.assert_allclose(amended.com_acceleration(sample),finite,atol=1e-4)


def test_shortening_blade_chord_preserves_native_reprojection_and_rigid_length():
    times=np.arange(12)*.02;n=len(times)
    camera=np.broadcast_to([[500.,0.,0.],[0.,0.,500.]],(n,2,3))
    rest=np.zeros((6,3));rest[5,0]=.25
    rotations=np.broadcast_to(np.eye(3),(n,3,3))
    theta=np.linspace(.6,1.36,n)
    true_direction=np.column_stack((np.cos(theta),np.sin(theta)*.96,np.sin(theta)*.28))
    observed=(camera@(.25*true_direction[:,:,None])).squeeze(2)
    pairs=np.stack((np.zeros_like(observed),observed),1)
    readings=[(i,{'ends_uv':pair[::-1] if i%2 else pair}) for i,pair in enumerate(pairs)]
    readings.append(readings[3])
    lifted=lifted_chord_seed(times,readings,camera,rest,rotations,rotations,np.ones(n))
    chord=lifted@(rest[5]-rest[3]);reprojected=(camera@chord[:,:,None]).squeeze(2)
    error=np.minimum(np.linalg.norm(reprojected-observed,axis=1),np.linalg.norm(reprojected+observed,axis=1))
    np.testing.assert_allclose(np.linalg.norm(chord,axis=1),.25)
    np.testing.assert_allclose(error,0.,atol=1e-8)


def test_named_knee_interpolation_follows_pan_and_uses_only_fitting_points():
    from calibration.program_tracking.body_tracking.programme_source_knees import _targets
    t=np.arange(5)*.02
    pts=np.arange(5)*256
    centre=np.array([[0.,5.],[9.,8.],[37.,11.],[70.,18.],[80.,27.]])
    pair=np.array([[9.,10.],[15.,18.]])
    reads=[dict(pts=pts[0],role='fit',uv=(pair+centre[0]).tolist()),
           dict(pts=pts[2],role='fit',uv=(pair[:1]+centre[2]).tolist()),
           dict(pts=pts[3],role='check',uv=[[999,999],[998,998]]),
           dict(pts=pts[4],role='fit',uv=(pair+centre[4]).tolist())]
    result=_targets(reads,'uv',t,pts,True,centre)
    for i,locations,_ in result:
        np.testing.assert_allclose(locations-centre[i],pair[:len(locations)])
    assert {i for i,_,_ in result}==set(range(5))


def test_local_mass_height_repair_preserves_native_clock_and_off_axis_foot_mass():
    from calibration.program_tracking.body_tracking.programme_source_knees import _match_mass_height
    n=14;parents=np.array([-1,0,0,0,1,2,3,4,5]);rest=np.zeros((len(parents),3))
    for i in range(1,len(parents)):
        rest[i]=rest[parents[i]]+[.05*(-1)**i,.02,-.15]
    rotations=np.zeros((n,len(parents),3));t=np.arange(n)*.02
    root=np.column_stack((t,2*t,.4*t-.6*t*t))
    packet=dict(pts=np.arange(n)*256,time_base=[1,12800],pelvis_world_m=root,
                local_quaternion=Rotation.from_rotvec(rotations.reshape(-1,3)).as_quat().reshape(n,-1,4),
                rest=rest,parents=parents,mount_local_m=np.zeros((2,6,3)),mass_ids=np.array([0,7,8]),
                mass_fraction=np.array([.8,.1,.1]),mass_offsets=np.array([[.01,0,.10],[0,.03,-.04],[.04,.12,-.02]]))
    ref=ProgrammeMotion(packet)
    rotations[5:9,1,1]=[.01,.04,.05,.013]
    new=dict(packet,pelvis_world_m=root.copy(),
             local_quaternion=Rotation.from_rotvec(rotations.reshape(-1,3)).as_quat().reshape(n,-1,4))
    changed=np.any(rotations!=0,axis=(1,2))
    _match_mass_height(ref,new,changed)
    model=ProgrammeMotion(new);sub=t[:-1]+.37*np.diff(t)
    np.testing.assert_allclose(model(t)['com'][:,2],ref(t)['com'][:,2],atol=1e-12)
    np.testing.assert_allclose(model.com_acceleration(sub)[:,2],ref.com_acceleration(sub)[:,2],atol=.005)
    np.testing.assert_array_equal(new['pelvis_world_m'][:,:2],root[:,:2])


def test_local_contact_quintic_reproduces_one_sided_acceleration_at_native_join():
    from scipy.interpolate import CubicHermiteSpline
    from calibration.program_tracking.body_tracking.programme_world_motion import _ContactCurve

    # Two different contact corrections join at a native exposure at t=1.
    t=np.arange(0.,2.01,.25)
    u=t%1.
    scale=np.where(t<1.,1.,3.)
    position=scale*u**2*(1-u)**2
    velocity=scale*2*u*(1-u)*(1-2*u)
    local=np.stack((t[:-1]%1.,t[:-1]%1.+.25),axis=1)
    acceleration=scale[:-1,None]*(2.-12.*local+12.*local**2)
    base=CubicHermiteSpline(t,t,np.ones_like(t))
    curve=_ContactCurve(base,t,position,velocity,acceleration=acceleration)
    np.testing.assert_allclose(curve([-.2,0.,1.,2.,2.2]),[-.2,0.,1.,2.,2.2])
    np.testing.assert_allclose(curve([-.2,0.,1.,2.,2.2],1),1.)
    np.testing.assert_allclose(curve([1.-1e-9,1.+1e-9],2),[2.,6.],atol=1e-7)
    between=t[:-1]+.13
    phase=between%1.
    np.testing.assert_allclose(curve(between),between+scale[:-1]*phase**2*(1-phase)**2)


def test_contact_midpoint_preserves_native_value_velocity_and_one_sided_acceleration():
    from scipy.interpolate import CubicHermiteSpline
    from calibration.program_tracking.body_tracking.programme_world_motion import _ContactCurve

    t = np.array([0., .018, .039, .060])
    zero = np.zeros_like(t)
    base = CubicHermiteSpline(t, zero, zero)
    acceleration = np.array([[1., 2.], [-1., 5.], [3., -2.]])
    original = _ContactCurve(base, t, zero, zero, acceleration=acceleration)
    shifts = np.array([.001, -.002, .0005])
    amended = _ContactCurve(base, t, zero, zero, acceleration=acceleration, midpoint=shifts)
    middle = (t[:-1] + t[1:]) / 2
    np.testing.assert_allclose(amended(middle) - original(middle), shifts, atol=1e-14)
    np.testing.assert_allclose(amended(t), zero, atol=1e-14)
    np.testing.assert_allclose(amended(t, 1), zero, atol=1e-14)
    np.testing.assert_allclose(amended(np.nextafter(t[:-1], t[1:]), 2), acceleration[:, 0], atol=1e-10)
    np.testing.assert_allclose(amended(np.nextafter(t[1:], t[:-1]), 2), acceleration[:, 1], atol=1e-10)


def test_horizontal_mass_curve_keeps_rigid_pose_and_exact_mass_derivatives():
    t = np.arange(9) * .02
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5])
    rest = np.zeros((9, 3))
    rest[[4, 5], 2] = -.4
    rest[[7, 8], 2] = -.8
    angles = np.zeros((len(t), 9, 3))
    angles[:, 4, 0] = .4 * np.sin(27*t)
    root = np.column_stack((t, -t, 1.+t**2))
    base = dict(pts=np.arange(len(t)), time_base=np.array([1, 50]), parents=parents, rest=rest,
                local_quaternion=Rotation.from_rotvec(angles.reshape(-1, 3)).as_quat().reshape(len(t), 9, 4),
                pelvis_world_m=root, mount_local_m=np.zeros((2, 6, 3)), mass_ids=[0, 7, 8],
                mass_fraction=np.array([.6, .25, .15]), mass_offsets=np.zeros((3, 3)))
    original = ProgrammeMotion(base)
    target = np.column_stack((2*t+t*t, .7-3*t))
    sub=np.arange(4*(len(t)-1)+1)
    correction=np.zeros((len(sub),7,4))
    correction[1::4,0,0]=.003
    revised=ProgrammeMotion(dict(base,pts=4*base['pts'],time_base=[1,200],stance_ik_curve_pts=sub,
                        stance_ik_curve_joints=[0,1,2,4,5,7,8],stance_ik_curve_delta=correction,
                        stance_ik_curve_rate=np.zeros_like(correction)))
    np.testing.assert_allclose(revised(t)['skates'],original(t)['skates'],atol=1e-12)
    subtime=t[2]+.0031
    finite=(revised([subtime+1e-6])['skates']-revised([subtime-1e-6])['skates'])/2e-6
    np.testing.assert_allclose(revised.velocities([subtime])[-1],finite,atol=3e-7)
    rate = np.column_stack((2+2*t, np.full_like(t, -3.)))
    root = root.copy()
    root[:, :2] += target-original(t)['com'][:, :2]
    fitted = ProgrammeMotion(dict(base, pelvis_world_m=root, mass_plane_position_m=target,
                                  mass_plane_velocity_m_s=rate))
    np.testing.assert_allclose(fitted.xyz(t), root, atol=1e-13)
    u = t[:-1]+.007
    pos, vel = fitted.com_position_velocity(u)
    np.testing.assert_allclose(pos[:, :2], np.column_stack((2*u+u*u, .7-3*u)), atol=1e-12)
    np.testing.assert_allclose(vel[:, :2], np.column_stack((2+2*u, np.full_like(u, -3.))), atol=1e-12)
    np.testing.assert_allclose(fitted.com_acceleration(u)[:, :2], np.tile([2., 0.], (len(u), 1)), atol=1e-10)
    np.testing.assert_allclose(fitted(u)['skates'][..., 2], original(u)['skates'][..., 2], atol=1e-12)
    np.testing.assert_allclose(fitted.xyz(u, 1), (fitted.xyz(u+1e-6)-fitted.xyz(u-1e-6))/2e-6, atol=1e-8)

    # An articulated body may share a measured vertical mass curve on just
    # one span. Position, velocity and acceleration must all see the same arc.
    ids=np.arange(2,7)
    target_z=.9+t+.5*t*t
    vertical=ProgrammeMotion(dict(fitted.packet,mass_height_pts=ids,
        mass_height_position_m=target_z[ids],mass_height_velocity_m_s=1+t[ids],
        mass_height_acceleration_m_s2=np.ones((len(ids)-1,2))))
    span=u[2:6]
    pos,vel=vertical.com_position_velocity(span)
    np.testing.assert_allclose(pos[:,2],.9+span+.5*span**2,atol=1e-12)
    np.testing.assert_allclose(vel[:,2],1+span,atol=1e-11)
    np.testing.assert_allclose(vertical.com_acceleration(span)[:,2],1.,atol=1e-9)
    np.testing.assert_allclose(vertical(u[:2])['skates'],fitted(u[:2])['skates'],atol=1e-12)

    held=dict(base,local_quaternion=base['local_quaternion'].copy(),pelvis_world_m=base['pelvis_world_m'].copy(),
              fixed_pose_from_pts=5)
    held['local_quaternion'][5:]=held['local_quaternion'][5]
    held['pelvis_world_m'][5:]=held['pelvis_world_m'][5]
    stationary=ProgrammeMotion(held)
    repeated=np.array([t[5],t[5]+.003,t[5]+.013,t[-1]])
    result=stationary(repeated)
    for key in ('joints','skates','com'):
        np.testing.assert_allclose(result[key],np.broadcast_to(result[key][0],result[key].shape),atol=1e-13)
    np.testing.assert_allclose(stationary.velocities(repeated)[-1],0.,atol=1e-12)

    # Changing the mass offset inside a rigid boot can shift the last height
    # knot slightly relative to the old static pelvis. Replay and baking both
    # need that corrected pelvis for the remainder of the filmed hold.
    from calibration.program_tracking.body_tracking.programme_mass_height import synchronize_native_root
    pos=stationary(t)['com'];height=pos[:6,2].copy();height[-1]+=.0003
    held.update(mass_plane_position_m=pos[:,:2],mass_plane_velocity_m_s=np.zeros((len(t),2)),
                mass_height_pts=np.arange(6),mass_height_position_m=height,
                mass_height_velocity_m_s=np.zeros(6),mass_height_acceleration_m_s2=np.zeros((5,2)))
    synchronize_native_root(held)
    joined=ProgrammeMotion(held)
    np.testing.assert_allclose(joined(repeated)['com'][:,2],height[-1],atol=1e-12)
    np.testing.assert_allclose(joined.xyz(t),held['pelvis_world_m'],atol=1e-12)


def test_support_mass_fit_preserves_common_glide_with_free_or_flight_boundaries():
    from calibration.program_tracking.body_tracking.programme_horizontal_mass import support_path

    t = np.arange(25) * .02
    velocity = np.array([1.5, -.4])
    line = np.array([2., 1.]) + t[:, None] * velocity
    camera = np.broadcast_to(100*np.eye(2), (len(t), 2, 2))
    normals = np.tile([0., 1.], (len(t)-1, 1))
    glides = (normals, np.full(len(normals), velocity[1]), np.ones(len(normals)))
    for start, end in [(None, velocity), (velocity, velocity), (velocity, None)]:
        xy, rate = support_path(t, line, camera, start, end, glides=glides)
        np.testing.assert_allclose(xy, line, atol=1e-8)
        np.testing.assert_allclose(rate, np.tile(velocity, (len(t), 1)), atol=1e-7)


def test_supported_runner_can_travel_along_steel_without_a_sideways_impulse():
    from calibration.program_tracking.body_tracking.programme_horizontal_mass import smooth_runner_travel

    t=np.arange(241)*.005
    travel=np.column_stack((.08+.35*t,.07*np.exp(-((t-.60)/.045)**2)))
    rail=np.tile([.21,0.],(len(t),1))
    xy=smooth_runner_travel(t,travel,rail,np.zeros_like(t))
    np.testing.assert_allclose(xy[:,0],travel[:,0],atol=1.e-8)
    assert np.max(abs(np.diff(xy[:,1])/np.diff(t)))<.16


def test_height_support_checks_interior_acceleration_extrema():
    from scipy.interpolate import BPoly
    from calibration.program_tracking.body_tracking.programme_height_support import acceleration_controls, minima

    # This five-millisecond join dipped below gravity between native samples.
    controls = np.array([[-3.4591, 11.1448, -26.9062, -4.1937],
                         [2., -1., -1., 2.], [-3., -1., 1., 3.]])
    widths = np.array([.005, .013, .02])
    for curve, width in zip(controls, widths):
        acc = BPoly(curve[:, None], [0., width])
        speed = acc.antiderivative()
        height = speed.antiderivative()
        times = [0., width]
        recovered = acceleration_controls(height(times), speed(times), acc(times)[None], np.array([width]))
        np.testing.assert_allclose(recovered[0], curve, atol=1e-12)
        expected = acc(np.linspace(0., width, 10001)).min()
        np.testing.assert_allclose(minima(recovered)[0], expected, atol=1e-6)
