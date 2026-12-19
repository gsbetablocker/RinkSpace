"""Panel photometry and the immutable, positive-weight observation ledger."""
import numpy as np
import pytest

from rinkspace.review import ptz_panel_rows as pr


def panel(n=1):
    y=pr.Y
    gap=(y>=-17)&(y<-10)
    edge=(y>=-10)&(y<1)
    # The ink is redder than the plate but has a different blue difference.
    a=np.stack([np.select([gap,edge,y>=1],[222,160,190],71),
                np.select([gap,edge,y>=1],[128,103,126],132),
                np.select([gap,edge,y>=1],[126,130,129],194)])
    return np.tile(a.astype(np.uint8),(n,3,1,1))


def test_scan_finds_the_two_different_edges_and_rejects_a_single_contaminated_section():
    z=panel(5)
    z[1,1,0]=192
    z[2,:,1:3]=128
    z[3,0]=np.roll(z[3,0],6,axis=1)
    z[4,:,:,pr.Y<-10]=129
    a,keep=pr.boundaries(z)
    np.testing.assert_array_equal(keep,[True,False,False,False,False])
    np.testing.assert_allclose(a[0,:2],[-17.5,.5],atol=.25)
    assert pr.boundaries(panel(0))[0].shape==(0,7)


def address():
    n=15
    x=np.arange(n)
    frame=x//3
    y=np.array([-18.]*6+[-78.]*6+[-18.]*3)
    f=np.array([13,31,49,67,85])
    return dict(take=x,along=pr.X,offset=pr.Y,clock=f,frame=frame,pts=f[frame],path=(x>=6).astype(int),
                uv=np.c_[20.*x,300.+y],index=x+22,row=x+55,flags=np.full(n,3),kind=1+((x>=6)&(x<12)),
                y=np.full(n,300.),locked=x==2,limit=np.where(x==3,4.,np.inf),weight=np.ones(n),raw=panel(n))


def test_multi_exposure_is_required_and_a_bounded_or_historical_point_cannot_be_softened():
    a=address()
    r=pr.read_packet(a)
    np.testing.assert_array_equal(np.flatnonzero(r["confirmed"]),np.arange(12))
    np.testing.assert_array_equal(np.flatnonzero(r["soft"]),[0,1,4,5])
    old=dict(clock=a["clock"],index=np.array([27]),blocked=np.empty(0,int),
             factor=np.array([.15]),reason=np.array([2],np.uint8),before=np.ones(1))
    for k in ("row","path","frame","pts","uv"):
        old[k]=a[k][[5]]
    out=pr.merge(a,r,old,np.array([23]))
    np.testing.assert_array_equal(out["index"],[22,26,27])
    np.testing.assert_array_equal(out["reason"],[16,16,2])
    np.testing.assert_array_equal(out["factor"],[.10,.10,.15])
    assert (out["before"]*out["factor"]>0.).all()
    np.testing.assert_array_equal(a["uv"][[0,4,5]],out["uv"])
    assert out["panel_lock"][[1,2,3,5]].all()
    assert not out["panel_used"][6:].any()
    assert np.all(a["weight"]==1)
    with pytest.raises(ValueError):
        pr.merge(a,r,{**old,"clock":old["clock"]+1},[])
    with pytest.raises(ValueError):
        pr.read_packet(dict(a,flags=np.ones(len(a["take"]))))


def test_unsupported_capture_is_explicit():
    a=address()
    z=pr.read_packet(dict(a,take=np.empty(0,int),raw=panel(0),flags=np.ones(len(a["index"]))))
    assert z["readings"].shape==(0,7)
    assert not z["clear"].any()


def test_panel_widths_require_two_real_opposite_edges_at_one_pts():
    u=dict(programme="a",shot="s01",pts=77,frame=3,mount="main",label="panel",
           x=130.,sign=-1,pid=24,supported=10,blur=15.,dual_before=1.,adaptive_after=-1.)
    v=dict(u,x=470.,sign=1,pid=25,blur=17.,dual_before=-2.,adaptive_after=-.8)
    a=pr.panel_widths([v,u])
    assert len(a)==1 and a[0]["left"]==24 and a[0]["right"]==25
    assert a[0]["blur"]==16. and a[0]["dual_before"]==-3. and a[0]["adaptive_after"]==pytest.approx(.2)
    for kw in (dict(sign=-1),dict(pts=78),dict(programme="b"),dict(pid=24),dict(supported=4),dict(x=190.)):
        assert not pr.panel_widths([u,dict(v,**kw)])
    assert not pr.panel_widths([u,v,v])


def test_blur_uses_the_measured_span_and_falls_back_in_flat_regions():
    from rinkspace.review import ptz_balance as pb
    x=np.arange(-42.,43.)
    f=np.clip(.5+x/30.,0.,1.)
    raw=np.array([40.+160.*f,200.-160.*f,30.+170.*f**1.4,np.ones(len(x))*110.])
    a=pb.blur_midpoints(raw,np.array([0.,0.,3.,2.]),np.array([24.,24.,24.,15.]))
    assert a["supported"].tolist()==[True,True,True,False]
    np.testing.assert_allclose(a["adaptive"][:2],0.,atol=.05)
    assert a["adaptive"][3]==2.
    assert abs(a["adaptive"][2])<abs(a["half"][2])
    b=pb.blur_midpoints(raw[:1],np.array([.5]),np.array([5.]))
    assert b["adaptive"][0]==.5


@pytest.mark.parametrize("blue",[True,False])
def test_visible_bands_reject_two_possible_colours_and_local_occlusion(blue):
    from rinkspace.review import ptz_rail_profiles as ra
    raw=np.full((4,3,3,len(ra.U)),128.,np.float32)
    raw[:,:,0]=215.
    marker=(ra.U>=-4)&(ra.U<=4)
    for j in range(3):
        band=np.tile(marker,(3,1))
        if j==1:band|=(ra.U>=21)&(ra.U<=29)
        if j==2:band[2]=np.roll(marker,4)
        raw[j,:,0][band]=60. if blue else 165.
        raw[j,:,1][band]=170. if blue else 92.
    d=ra.detector(raw,blue,np.full(len(raw),200.))
    assert d["valid"].tolist()==[True,False,False,False]
    assert d["dual"].tolist()==[False,True,False,False]
    np.testing.assert_allclose(d["values"][0,:3],[-4.5,4.5,9.],atol=.1)
    assert d["spread"][2]>3.


def test_band_phase_only_depends_on_width_and_scale():
    from rinkspace.review import ptz_rail_profiles as ra
    p=dict(side=np.array([1,0,1,1]),width=np.array([6.,6.,6.,30.]),g=np.full(4,2.))
    d=ra.band_correction(p,np.array([0.,0.,2.,2.]),np.array([5.,6.]))
    np.testing.assert_allclose(d,[0.,.5,-2.,-3.2])
    assert np.isfinite(d).all()


def test_a_raised_kick_plate_needs_both_rims_and_independent_groups():
    from rinkspace.review import ptz_rail_profiles as ra
    # Two samples with equal camera translation and different visible widths.
    packet=dict(code=np.array([0,1,2,3,5]),shift=np.array([4.,4.,-1.,1.,.2]),
                width=np.array([5.,6.,5.,4.,3.]),height=np.array([200.,200.,190.,190.,230.]))
    top,y=ra.paired_rails(packet)
    np.testing.assert_array_equal(top,[0,2])
    np.testing.assert_allclose(y[:,2:5],[[0.,6.,6.],[2.,4.,6.]])
    samples=[]
    for k,v in enumerate((y[0],y[1],y[0],y[0])):
        for t in range(8):samples.append([k,200+t*7,*v])
    # Repeated hits in a single exposure can never give a station enough support.
    a=np.asarray(samples+[[4,200,*y[1]]]*30)
    g={(pg,m):[a] for pg in ("pg_a","pg_b","pg_c") for m in ("main","end")}
    model,_,rows=ra.pooled_rails(g)
    assert [r["supported"] for r in rows]==[0,1,0,0]
    assert np.count_nonzero(model["rise"])==1
    assert np.all(ra.height_at(model,[-.1,19.])==0.)
    for subset in ({k:v for k,v in g.items() if k[1]=="main"},{k:v for k,v in g.items() if k[0]!="pg_c"}):
        assert not ra.pooled_rails(subset)[0]["rise"].any()
    a[a[:,0]==1,5]=6.
    assert not ra.pooled_rails(g)[0]["rise"].any()
