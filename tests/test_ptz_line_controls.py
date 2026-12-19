"""Source-only controls and the immutable identity of a paint sample."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rinkspace.review import ptz_line_controls as lc, ptz_line_native as nt, ptz_line_report as rt
from rinkspace.session import ptz_line_fit as lf
from rinkspace.review import ptz_line_replay as lr


def test_line_orientation_separates_translation_from_clockwise_rotation():
    x=np.linspace(-500.,500.,101)
    n=np.tile([0.,1.],(len(x),1))
    uv=np.c_[x+800.,np.full(len(x),734.)]
    y=2.3+.031*np.pi/180*x
    y[50]+=90.
    v,r,_,span=lc.orientation(uv,n,y)
    assert (v,r,span)==pytest.approx((2.3,.031,1000.),abs=.01)
    assert lc.orientation(uv+[200.,-50.],n,y)==pytest.approx(lc.orientation(uv,n,y))


def test_remote_bands_only_qualify_for_direction():
    m=np.ones((6,2,6))*10.
    m[:,:,2]=4.
    m[2,:,1]=7.
    m[3,1,0]+=1.
    q=dict(used=np.ones(6,bool),index=np.arange(6),measurements=m,cm=np.zeros(6),
           covered=np.array([0,0,0,0,1,0],bool),nearest=np.full(6,18.),
           clean=np.array([1,0,0,0,0,0],bool))
    _,direct,angle=lc.cuts(dict(gain=np.array([.2,.1,.1,.1,.2,.04])),q)
    assert np.flatnonzero(direct).tolist()==[0]
    assert np.flatnonzero(angle).tolist()==[1]


def test_opposite_sectors_do_not_cross_clock_or_path():
    frame=np.array([2,2,3,3,4,6,6])
    label=np.array([1,1,1,2,2,0,0])
    sector=np.array([5,65,7,67,7,45,105])
    i,j=rt.sector_pairs(frame,label,sector,label==0)
    np.testing.assert_array_equal(i,[0,5,6])
    np.testing.assert_array_equal(j,[1,5,6])
    with pytest.raises(ValueError,match="repeated"):
        rt.sector_pairs(frame,label,sector%60,label==0)


def test_no_repeated_votes_across_one_frame_gap_or_label_boundary():
    f=np.repeat([1,2,4,5,6,7,9,0],3)
    path=np.repeat([1,1,1,1,2,2,2,3],3)
    uv=np.tile([[18.,100.],[32.,100.],[45.,100.]],(8,1))
    uv[9:12]=uv[10]
    ident=np.repeat([2,2,2,2,2,3,3,3],3)
    rep=nt.repeated(f,path,uv,ident,10)
    np.testing.assert_array_equal(np.flatnonzero(rep),np.arange(6))


def profiles():
    a=np.full((4,2,5,49),190,np.uint8)
    for k,(bias,step) in enumerate(((-2.,1.),(2.,1.2))):
        r=(np.arange(49)-24.)*step+bias
        a[0,k,:3,:]=190.-60.*np.clip(9.-abs(r),0.,1.)
        a[1,k,:3,:]=190.-60.*(r<8.)
        a[2,k,:3,:]=190.-60.*(abs(r-6)<8.)
        a[3,k,:3,:]=190.-60.*(abs(r)<(6. if k else 12.))
        a[0,k,3]=128.
        a[0,k,4]=130.+np.round(12.*np.tanh((r-1.)/2.))
    return a


def test_two_flanks_need_two_polarities_and_two_windows():
    edges,ok=nt.stripe_flanks(profiles())
    assert ok.tolist()==[True,False,False,False]
    assert edges[0].mean(0)==pytest.approx([-8.5,8.5],abs=.45)


def test_colour_does_not_fabricate_a_measurement_on_flat_chroma():
    y,amp=nt.chroma_crossings(profiles(),np.zeros(4))
    assert y[0]==pytest.approx(1.,abs=.2) and amp[0]>10.
    assert np.isnan(y[1:]).all()


def test_identity_alignment_retains_protection_and_positive_mass():
    c=NS(pts=np.array([300,556]))
    frame=np.repeat(np.arange(2),3)
    a=dict(row=np.array([2,5,8,9,13,14]),frame=frame,path=np.zeros(6,int),uv=np.arange(12.).reshape(6,2)*7,
           radius=np.full(6,np.inf),weight=np.ones(6),fixed=np.zeros(6,bool))
    a["fixed"][0]=True
    a["radius"][1]=0.
    a["protected"]=lf.protected_material(["x","x","review_signed","x","source_verified_width_centre","x"])
    b=NS(a=a,n_current=6,base_error=np.full(6,5.))
    z=dict(row=a["row"][[4,1]],pts=c.pts[[1,0]],original=a["uv"][[4,1]],path=a["path"][:2],
           frame=np.array([1,0]),locked=np.zeros(2,bool),action=np.array(["replace","soft"]))
    np.testing.assert_array_equal(nt.prior_addresses(a,c,z),[4,1])
    d=dict(index=np.arange(6),house=np.ones(6,int),ridge=np.zeros(6,bool),path=a["path"],frame=frame,
           uv=a["uv"],residual=b.base_error)
    old=a["uv"].copy()
    q=nt.identity_weights(b,c,dict(reweighted=np.array([3])),d,z)
    np.testing.assert_array_equal(q["index"],[4,5])
    np.testing.assert_array_equal(a["weight"],[1.,1.,1.,1.,.05,.05])
    np.testing.assert_array_equal(q["reason"],[6,4])
    np.testing.assert_array_equal(a["uv"],old)
    with pytest.raises(ValueError,match="identity change"):
        lf.apply_identity(b,c,q)
    with pytest.raises(ValueError,match="misaligned"):
        nt.prior_addresses(a,c,dict(z,pts=z["pts"]+1))


def test_upright_requires_both_corners_and_one_exposure():
    a=dict(kind=np.full(6,lr.CORNER),label=np.full(6,"panel"),base=np.ones(6),
           id=np.repeat([2,3,2],2),frame=np.repeat([0,0,1],2),
           uv=np.repeat([[15.,180.],[10.,50.],[15.,160.]],2,axis=0),
           xyz=np.repeat([[0.,0.,0.],[.00002,0.,.05],[0.,0.,0.]],2,axis=0))
    np.testing.assert_array_equal(nt.uprights(a,10.),[[0,2]])
    a["frame"][2:4]=2
    assert nt.uprights(a,10.).shape==(0,2)


def test_optical_height_round_trip_includes_slope_in_the_inverse_and_ignores_contact():
    from rinkspace.review.ptz_geometry import marking_surface,on_ice

    class Camera:
        time=np.arange(4)*.02
        rig=np.zeros(43)
        def pose(self,core,t):
            n=len(t)
            zero=np.zeros(n)
            return dict(cx=zero,cy=zero,fx=zero+800.,fy=zero+800.,p1=zero,p2=zero,k1=zero,k2=zero,
                        centre=np.tile([0.,0.,4.],(n,1)),rotation=np.tile(np.diag([1.,-1.,-1.]),(n,1,1)),status=zero)
        def project(self,core,index,xyz,jac=True):
            w=4.-xyz[:,2]
            xy=xyz[:,:2]*[800.,-800.]/w[:,None]
            J=np.tile(np.diag([800.,-800.]),(len(w),1,1))
            J=np.concatenate([J,xy[:,:,None]],axis=2)/w[:,None,None]
            return dict(uv=xy,jacobian_xyz=J,status=np.zeros(len(w)))
    c=Camera()
    plane=np.array([-.003,-.008/15.])
    xyz=np.array([[2.,3.,0.],[-8.,-10.,0.],[4.,13.,0.]])
    frames=np.arange(3)
    uv=c.project(None,frames,marking_surface(xyz,plane))["uv"]
    xy,J=on_ice(None,c,frames,uv,plane=plane)
    np.testing.assert_allclose(xy,xyz[:,:2],atol=1.e-12)
    assert not xyz[:,2].any()
    assert np.max(abs(on_ice(None,c,frames,uv)[0]-xy))>.01
    for j in (0,1):
        d=np.eye(2)[j]*.01
        plus=on_ice(None,c,frames,uv+d,plane=plane)[0]
        minus=on_ice(None,c,frames,uv-d,plane=plane)[0]
        np.testing.assert_allclose(J[:,:,j],(plus-minus)/.02,atol=1.e-10)


def test_motion_chart_for_material_plane_leaves_the_board_untouched():
    from rinkspace.session import ptz_bundle as ba
    from scipy.spatial.transform import Rotation
    rig=np.zeros(43)
    rig[:9]=Rotation.from_rotvec([.3,.7,.1]).as_matrix().ravel()
    rig[9:12]=[0.,.6,.8]
    rig[15:18]=[-5.,1.,.3]
    D=ba.marking_chart(rig,[.01,.01/15.])
    xyz=np.array([1.,4.,0.])
    R=rig[:9].reshape(3,3)
    for j,dz in enumerate([.01,.01*4/15.]):
        pan=ba.pan_basis(rig[9:12]).T@D[3:5,j]
        np.testing.assert_allclose(np.cross(D[:3,j],R@rig[9:12])+R@pan,0.,atol=1.e-13)
        dy=np.cross(D[:3,j],R@(xyz-rig[15:18]))-R@D[6:9,j]
        np.testing.assert_allclose(dy,R[:,2]*dz,atol=1.e-13)
    f=NS(keys=["a","b"],paths=dict(a={"layer":"ice"},b={"layer":"board"}),marking_plane=np.zeros(2))
    a=dict(row=np.arange(7),path=np.array([1,0,1,0,0,0,1]))
    i=list(ba.geometry_batches(f,a,2,D))
    np.testing.assert_array_equal(np.sort(np.concatenate([k for k,_ in i])),a["row"])
    for k,paint in i:assert np.all(a["path"][k]==int(not paint))
    f.marking_plane[1]=.1
    with pytest.raises(ValueError,match="flat"):list(ba.geometry_batches(f,a,2,D))


def test_extra_plane_has_no_native_board_or_xy_columns_and_requires_finite_limits():
    from rinkspace.session.ptz_parallax import RingDirections
    sc=RingDirections(np.ones(6),np.eye(6)[:,:2],np.empty((0,12)),{"paths":[]})
    cfg={"paint":{"plane":dict(centre_cm=.6,per_15m_cm=1.4)}}
    ex=lf.expanded(sc,2.,cfg)
    assert ex.directions.shape==(6,4) and not ex.directions[:,-2:].any()
    np.testing.assert_allclose(ex.plane(np.array([3.,4.,-.2,-1.])),[-.001,-.01/15])
    assert list(lf.paint_layout(cfg["paint"]))==[("plane","ice",[.6,1.4])]
    for bad in ({"centre_cm":.6},{"centre_cm":1.,"per_15m_cm":np.nan}):
        with pytest.raises(ValueError):list(lf.paint_layout(dict(plane=bad)))


def test_plane_profile_separates_local_position_and_radius_from_height():
    from rinkspace.review.ptz_marking_plane import profile
    rng=np.random.default_rng(321)
    true=np.array([-.3,.24,-.82])
    groups={}
    for i in range(4):
        n=250
        A=rng.normal(size=(n,5))
        B=rng.normal(size=(n,3))
        e=-B@true+A@rng.normal(size=5)
        groups[i]=dict(A=A,B=B,e=e,weight=np.ones(n),pg=np.arange(n)%2,
                       mount=np.zeros(n) if i==0 else np.arange(n)%3)
    z,table=profile(groups,(0,1,2),programme=1,balanced=True,ridge=0.)
    assert set(table)=={1,2,3}
    np.testing.assert_allclose(z,true,atol=1.e-5)
    assert all(np.max(abs(x["fit"]))<.0001 for x in table.values())
