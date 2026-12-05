import importlib.util
import numpy as np


def test_route_partitions_full_native_clock_and_protects_hermite_joins():
    name='calibration.program_tracking.body_tracking.programme_quality_gate'
    assert importlib.util.find_spec(name), 'no full-clock quality gate'
    from calibration.program_tracking.body_tracking.programme_quality_gate import route_cells
    t=np.arange(90)*.02;pts=np.arange(90)*256
    rows=[dict(first_pts=int(pts[20]),last_pts=int(pts[40]))]
    shots=np.where(np.arange(90)<30,'s1','s2')
    cells,gain=route_cells(pts,t,shots,rows,{'flights':[]})
    np.testing.assert_array_equal(np.concatenate([np.arange(a,b) for a,b,_ in cells]),np.arange(90))
    assert [(a,b) for a,b,kind in cells if kind=='flagged']==[(20,41)]
    for a,b,_ in cells:
        assert not np.any(gain[a:a+2]) and not np.any(gain[b-2:b])
    assert max(gain[20:41])==1


def test_supported_spin_compensates_articulation_without_realigning_foot_horizontally():
    from scipy.spatial.transform import Rotation
    from calibration.program_tracking.body_tracking import programme_quality_gate as gate
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
    assert hasattr(gate,'model_with_support_mass'), 'missing continuous support compensation'
    ticks=256*np.arange(50);t=ticks/12800
    q=np.zeros((len(t),9,4));q[:,:,3]=1
    p=dict(pts=ticks,time_base=[1,12800],parents=np.array([-1,0,0,0,1,2,3,4,5]),
           rest=np.zeros((9,3)),mount_local_m=np.zeros((2,6,3)),mass_ids=np.array([0,4]),mass_offsets=np.array([[0,0,0],[0,.13,-.1]]),
           mass_fraction=np.array([.6,.4]),local_quaternion=q,pelvis_world_m=np.zeros((len(t),3)))
    m=ProgrammeMotion(p);edit=q.copy();edit[:,4]=Rotation.from_rotvec(np.column_stack((.1*np.cos(33*t),t*0,t*0))).as_quat()
    result=gate.model_with_support_mass(m,edit,[dict(range=[.3,.65])]);times=np.arange(.32,.64,.001)
    assert np.max(abs(ProgrammeMotion(dict(p,local_quaternion=edit)).com_acceleration(times)[:,2]))>3
    assert np.max(abs(result.com_acceleration(times)[:,2]-m.com_acceleration(times)[:,2]))<.035
    np.testing.assert_array_equal(result.packet['pelvis_world_m'][:,:2],p['pelvis_world_m'][:,:2]);assert result.packet['pelvis_world_m'][0,2]==0
    np.testing.assert_array_equal(p['pelvis_world_m'],np.zeros((len(t),3)))


def test_reserved_pairs_do_not_leak_from_either_endpoint_or_cross_view():
    name='calibration.program_tracking.body_tracking.programme_quality_evidence'
    assert importlib.util.find_spec(name), 'missing exposure/flow protection'
    from calibration.program_tracking.body_tracking.programme_quality_evidence import visible_edges
    ok=np.array([True,True,False,True,True,True]);shots=np.array(['a','a','a','a','b','b'])
    np.testing.assert_array_equal(visible_edges(ok,shots),[False,True,False,False,False,True])


def test_per_block_gate_does_not_trade_a_visible_boot_or_missing_evidence_for_floor_gain():
    from calibration.program_tracking.body_tracking import programme_quality_gate as gate
    assert hasattr(gate,'source_guard')
    ii=np.arange(8);a={'dev_boot_left':(ii,np.full(8,7.))};b={'dev_boot_left':(ii,np.full(8,30.))}
    row=gate.source_guard(a,b,0,8,'legs',[True,False]);assert row['veto'] and row['supported']
    row=gate.source_guard({}, {},0,8,'legs',[True,False]);assert not row['supported']
    row=gate.source_guard(a,a,0,8,'legs',[True,True]);assert not row['supported']
    row=gate.source_guard(a,a,0,8,'legs',[True,False]);assert not row['veto'] and row['supported']


def test_other_end_of_block_does_not_certify_unseen_moving_shoe():
    from calibration.program_tracking.body_tracking.programme_quality_gate import source_guard
    a={'manual_cut_left_steel':(np.array([2]),np.array([1.]))};active=np.zeros((80,2),bool);active[50:65,0]=True
    result=source_guard(a,a,0,80,'legs',[True,False],active=active,times=np.arange(80)*.02)
    assert not result['supported'] and result['local_evidence_fraction'][0]==0


def test_previous_passing_leg_block_not_tapered_twice_or_applied_to_other_blocks():
    from calibration.program_tracking.body_tracking import programme_quality_gate as gate
    assert hasattr(gate,'restore_qualified_leg_cells')
    q=np.zeros((18,24,4));q[:,:,-1]=1;p=q.copy();p[4:8,1]=[.6,0,0,.8];p[14,1]=[.8,0,0,.6]
    out=gate.restore_qualified_leg_cells(q,p,[(0,10,'flagged'),(10,18,'remainder')],[True,False])
    np.testing.assert_array_equal(out[:10,1],p[:10,1]);np.testing.assert_array_equal(out[10:],q[10:]);np.testing.assert_array_equal(out[:,:,1:3],q[:,:,1:3])
