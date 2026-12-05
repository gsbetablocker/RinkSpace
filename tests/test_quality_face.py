"""Only explicitly saved facial rotations affect a player result; no shared cache is used."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_tagged_export_roundtrips_face_into_baked_vertices(tmp_path):
    from test_viewer_integrity import DATA, PREPARE, MatrixSurface, fullbody_catalog, replace_npz
    from calibration.program_tracking.body_tracking import face_state
    c = fullbody_catalog(tmp_path); p = c.root/'result.npz'
    local=np.tile(np.eye(3),(3,55,1,1)); local[:,22]=Rotation.from_rotvec([.28,0,0]).as_matrix()
    assert hasattr(face_state,'player_face_fields'), 'export must carry the parameter face'
    assert face_state.player_face_fields({},local)=={}
    for marker in ({'quality_face_schema':face_state.SCHEMA}, {'jaw_photo_sha256':['0'*64]}):
        fields=face_state.player_face_fields(marker,local)
        np.testing.assert_array_equal(fields['face_local_R_mid'],local[:,22:25])
    replace_npz(p, **fields)
    class FaceSurface(MatrixSurface):
        def forward_rotations(self, local_R, *, face_local_R):
            np.testing.assert_array_equal(face_local_R,local[:,22:25])
            return super().forward_rotations(local_R)
    s=FaceSurface(); path=PREPARE.prepare_variant(c,'fixture',s)
    seq=DATA.CachedSequence(path); np.testing.assert_array_equal(seq.state['face_local_R_mid'],local[:,22:25])
    assert seq.meta['identity']['face_pose']==face_state.SCHEMA
    replace_npz(p,face_local_R_mid=-local[:,22:25]);
    with pytest.raises(ValueError): c.parameters('fixture')
    saved=DATA.load_npz(p); del saved['face_local_R_mid']; np.savez(p,**saved)
    with pytest.raises(ValueError,match='face_local_R_mid'): c.cache_path('fixture')


def test_measurements_do_not_cross_shots_or_use_protected_or_invisible_pixels():
    from calibration.program_tracking.body_tracking import programme_distal_motion as jaw
    assert hasattr(jaw,'shot_jaw'), 'need separated direct, temporal and prior states'
    t=np.arange(60)*.02; shot=np.repeat(['a','b'],30); w=np.ones(60); total=w*.42
    allowed=np.arange(60)<30; allowed[11]=False; total[11]=1.e6
    a,role,support=jaw.shot_jaw(t,shot,total,w,allowed)
    assert .35 < a[11] < .42 and role[11]=='temporal' and role[10]=='visible'
    np.testing.assert_array_equal(role[30:],np.repeat('prior',30)); np.testing.assert_allclose(a[30:],.085,atol=1e-14)
    assert not np.any(support[30:])
    p=np.zeros((4,133,3)); p[:,:,2]=3; p[:,:,0:2]=[400,200]
    for k,xy in {36:(384,180),45:(416,180),48:(392,203),54:(408,203)}.items():p[:,23+k,:2]=xy
    p[2,23+62,:2]=np.nan; p[3,23+62,0]=-4
    got=jaw.lip_visibility(p,np.array([.8,-.5,.8,.8]))
    np.testing.assert_array_equal(got,[True,False,False,False])


def test_tagged_jaw_hermite_tangent_does_not_pull_motion_across_camera_change():
    from calibration.program_tracking.body_tracking.programme_world_motion import ProgrammeMotion
    t=np.arange(12)*256; q=np.tile([0.,0.,0.,1.],(12,55,1)); q[6:,22]=Rotation.from_rotvec([.45,0,0]).as_quat()
    p=dict(pts=t,time_base=[1,12800],local_quaternion=q,pelvis_world_m=np.zeros((12,3)),
           quality_face_schema='rinkspace.native55-face.v1',quality_face_cut_pts=t[[6]])
    m=ProgrammeMotion(p)
    np.testing.assert_allclose(m.rot([.09,.13])[:,22],q[[5,6],22],atol=1e-14,rtol=0)
    with pytest.raises(ValueError): ProgrammeMotion(dict(p,quality_face_cut_pts=[int(t[6])+1]))
