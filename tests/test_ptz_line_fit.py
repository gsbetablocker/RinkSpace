"""A common scene, native support and finite spatial and temporal corrections."""
import json

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_line_report as rt,ptz_line_audit as la,ptz_line_replay as lr
from rinkspace.review.ptz_inputs import digest
from rinkspace.session import ptz_line_solve as ls,ptz_line_fit as lf,ptz_joint as pj
from rinkspace.session.ptz_experiment import eliminate


def test_only_relative_orientation_is_observed_on_a_remote_line():
    x=np.arange(8,dtype=float)*80.
    uv=np.c_[x,x*0.+400.]
    y=-.0004*x+5.
    z=dict(uv=uv,n=np.tile([0.,1.],(len(x),1)),base=y,angle=np.ones(8,bool))
    M,j=ls.angles(z,np.repeat([0,1],4))
    assert j.tolist()==[0,4]
    np.testing.assert_allclose(M@y,[-.4,-.4],atol=1e-10)
    np.testing.assert_allclose(M@(y+np.repeat([31.,-49.],4)),M@y,atol=1e-10)


def test_opposite_normalization_is_in_metric_units():
    z=dict(label=np.array(["sample:outer"]*4),kind=np.full(4,lr.ARC),id=np.array([0,60,1,61]),
           jac=np.array([[1.,0],[0.,.25],[0.,.8],[1.,0]]))
    M,w=ls.opposite(z,np.array([0,0,1,2]),np.ones(4,bool))
    assert M.shape==(1,4) and w==pytest.approx([1./3])
    np.testing.assert_allclose(M.toarray(),[[.2,.8,0.,0.]])
    assert (M@[2.,-.5,10.,10.])[0]==pytest.approx(0.)
    M,_=ls.opposite(z,np.zeros(4,int),np.array([0,1,1,0],bool))
    assert M.shape==(0,4)


def test_complete_band_requires_two_opposites_same_sector_same_exposure():
    frame=np.array([2]*4+[3]*3+[4]*5+[5]*4)
    label=np.array([1,2,2,1, 1,2,2, 1,1,2,2,1, 4,4,5,5])
    sector=np.array([0,60,0,60, 2,62,2, 1,61,2,62,62, 5,65,6,66])
    result=rt.band_groups(frame,label,sector)
    np.testing.assert_array_equal(result,[[0,3,2,1]])


def test_coincident_views_cannot_use_a_repeated_address_or_a_different_programme():
    a=np.rec.fromarrays([np.array(["p","p","p","q","p"]),np.array(["main","main","end","end","end"]),
                        np.zeros(5,int),np.array(["r"]*5),np.array([3.,4.,5.,6.,4.]),np.arange(5.),np.ones(5)],
                       names="pg,mount,sector,label,before,after,branch")
    rows=list(rt.compare_views(a))
    assert len(rows)==1 and rows[0]["scope"]=="native"
    assert rows[0]["before"]==pytest.approx(1.)
    assert list(rt.compare_views(a[:-1]))==[]


def test_consensus_removes_shared_radius_or_common_bias():
    parts={}
    for i,shift in enumerate((1.,4.,7.)):
        parts[i]=dict(ray=dict(key=np.array([0]),weight=np.array([3.]),R=sparse.eye(1,format="csr"),
                            initial=np.array([shift]),e=np.array([shift]),size=1))
    ls.consensus(parts,{},dict(robust_cm=3.))
    before=np.array([q["crossg"][0] for q in parts.values()])
    assert before.sum()==pytest.approx(0.) and before[0]<0.<before[-1]
    for q in parts.values():
        q["ray"]["e"]+=25.
        q["ray"]["initial"]+=25.
    ls.consensus(parts,{},dict(robust_cm=3.))
    np.testing.assert_allclose(before,[q["crossg"][0] for q in parts.values()],atol=1.e-10)


def test_shifted_schur_coordinates_include_cross_terms_for_two_origins():
    rng=np.random.default_rng(379)
    n=pj.NC+34
    Q={}
    blocks={}
    expected=np.zeros((n+4,n+4))
    grad=np.zeros(n+4)
    opt=dict(ls.options(),cap=4.,mount=.1,field=.2)
    for i in range(2):
        delta=np.r_[np.zeros(pj.NC),rng.normal(size=34)*.1]
        blocks[i]=dict(pg="shared",mount="test",delta=delta)
        A=rng.normal(size=(n+2,n+2))*.05
        H=A.T@A+np.eye(n+2)*2.
        g=rng.normal(size=n+2)*.15
        Q[i]=eliminate(sparse.csr_matrix(H),g,2)
        idx=np.r_[i*2:i*2+2,4:n+4]
        expected[np.ix_(idx,idx)]+=H
        grad[idx]+=g-H@np.r_[0.,0.,delta]
    expected[4:,4:]+=np.diag(np.r_[np.full(pj.NC,.1),np.full(34,.2)])
    free=np.delete(np.arange(n+4),4+ls.pa.CAMERA.index("readout"))
    solution=np.zeros(n+4)
    solution[free]=np.linalg.solve(expected[np.ix_(free,free)],-grad[free])
    step,state=ls.solve(blocks,Q,opt)
    np.testing.assert_allclose(state,solution[-34:],atol=1.e-10)
    for i in range(2):
        np.testing.assert_allclose(step[i][:2],solution[2*i:2*i+2],atol=1.e-10)
        np.testing.assert_allclose(step[i][2:]+blocks[i]["delta"],solution[4:],atol=1.e-10)


def test_barriers_use_registered_edge_even_if_readout_was_changed():
    q=dict(tag=np.array([8,5,10,3]),reference=np.array([-.35,-3.,3.,1.]),
           e=np.array([-6.,1.,2.,4.]),ge=np.array([10.,10.]),go=np.array([1.,-4.]))
    opt=dict(ls.options(),lower_guard=40.,lower_margin=.125,wall_guard=2.,guard=300.,barrier=700.)
    cap,g=ls.edge_penalty(q,opt)
    assert g.tolist()==[42.,2.,2.,0.]
    assert cap[0]==pytest.approx(.475)
    assert cap[2]==pytest.approx(3.45)
    [(first,_),(second,_)]=ls.barriers(q,opt)
    np.testing.assert_allclose(first,[2.4,4.45])
    np.testing.assert_allclose(second,[3.1,4.75])


def test_motion_chart_affine_offset_is_included_in_normal():
    q=dict(nv=2,nc=34,H=sparse.eye(2+pj.NC+34),g=np.zeros(2+pj.NC+34),P=sparse.eye(2),local=np.empty(0),
           primary=True,F=sparse.eye(2),fg=np.array([3.,-4.]))
    H,g=ls.quadratic(q,dict(ls.options(),tracking=5.,motion=0.,control=0.))
    np.testing.assert_allclose(H.diagonal()[:2],6.)
    np.testing.assert_allclose(g[:2],[15.,-20.])


def test_grouped_percentile_does_not_insert_exposures_or_silently_drop_frames():
    frame=np.array([2,2,0,3,0,2,2,3,2])
    x=np.array([3.,1.,5.,0.,2.,4.,6.,-1.,12.])
    for q in (0.,.5,.95,1.):
        y=la.grouped_percentile(frame,x,5,q)
        ids=[0,2,3]
        np.testing.assert_allclose(y[ids],[np.quantile(x[frame==i],q) for i in ids])
        assert np.isnan(y[[1,4]]).all()
    assert np.isnan(la.grouped_percentile(frame[:0],x[:0],3,.5)).all()


def test_export_readback_checks_both_scene_and_clock(tmp_path):
    scene=tmp_path/"scene.npz"
    np.savez(scene,scene_values=np.ones(404))
    camera=tmp_path/"test.npz"
    np.savez(camera,pts=[1024,1280],time=[0.,.04],tb=[1,12800],rig=np.zeros(43),
             ctrl=np.zeros((8,3)),first=-.04,dt=.02)
    f=dict(schema="rinkspace.line-parameters/1",files={camera.name:digest(camera)},scene=digest(scene))
    (tmp_path/"cameras.json").write_text(json.dumps(f),encoding="utf-8")
    c,tb,v=la.open_camera(tmp_path,camera.name)
    assert v.shape==(404,) and tb.tolist()==[1,12800]
    np.testing.assert_array_equal(c.pts,[1024,1280])
    np.testing.assert_array_equal(c.time,[0.,.04])
    scene.write_bytes(b"changed")
    with pytest.raises(ValueError,match="scene"):la.open_camera(tmp_path,camera.name)


def test_recipe_binds_the_origin_and_disallows_reusing_an_unfitted_identity():
    stage=dict(neighbours=True,options=ls.options())
    recipe=dict(schema="rinkspace.line-recipe/1",name="test",origin="metered",rounds=[stage])
    assert lf.recipe_parameters(recipe)==([stage],False,"metered")
    assert lf.recipe_parameters(dict(recipe,origin="unified"))==([stage],True,"unified")
    for changed in (dict(name="../other"),dict(rounds=[dict(stage,identity=True)]),
                    dict(rounds=[stage,dict(stage,identity=True),stage])):
        with pytest.raises(ValueError):lf.recipe_parameters(dict(recipe,**changed))


def test_simultaneous_requires_two_distinct_outer_contours_and_a_resolved_centreline():
    label=np.array(["a:centreline","b:outer","c:outer","c:middle"])
    frame=np.repeat(np.arange(3),12)
    code=np.tile(np.repeat(np.arange(4),3),3)
    code[18:21]=1
    ok=np.ones_like(code,bool)
    ok[-6]=False
    same=ls.coincident(frame,code,label,ok)
    np.testing.assert_array_equal(np.flatnonzero(same),np.arange(9))
    assert not ls.coincident(frame,code,label,ok,minimum=4).any()


def test_guard_converts_measured_blur_to_normal_uncertainty_only():
    idx=np.array([0,1,1,1,2,3])
    v=np.array([.8,1.,0.,.5,1.,1.])
    ink=np.array([True,True,True,True,False,True])
    scale=ls.guard_scale(idx,v,ink,np.array([1,1,2,3]),np.array([10.,30.,40.,80.]),.05)
    np.testing.assert_allclose(scale,[1.,1./np.sqrt(2.),1.,1./np.sqrt(1.25),1.,.4])
    with pytest.raises(ValueError):ls.guard_scale(idx,v,ink,np.array([1]),np.array([np.nan]),.05)


def test_background_measurement_has_no_fake_zero_on_a_missing_interval(monkeypatch):
    from types import SimpleNamespace
    c=SimpleNamespace(pts=np.arange(4)*512)
    inside=np.zeros((49,10))
    inside[:,9]=1
    inside[20:,0]=2
    v=np.zeros((3,6))
    v[:,4]=[20,0,29]
    v[:,5]=[3,0,5]
    data=dict(pts=c.pts,checked=np.arange(3),capture=inside,velocity=v,visible=np.ones(3,bool))
    def flow(f,c,i,uv,*,classify):
        assert classify
        return np.c_[i+1.,np.zeros(len(i))],None,np.ones(len(i),bool),np.zeros(len(i),np.uint8)
    monkeypatch.setattr(la,"flow_error",flow)
    ans=la.track_statistics(None,c,data)
    np.testing.assert_allclose(ans["median"],[1.,np.nan,3.])
    assert np.isnan(ans["change"]).all()
    with pytest.raises(ValueError):la.track_statistics(None,c,dict(data,checked=np.array([0,2])))
    with pytest.raises(ValueError):la.track_statistics(None,c,dict(data,pts=c.pts+1))


@pytest.mark.parametrize("mode,expected",[("flat",[0.,0.]),("constant",[1.,0.]),("slope",[0.,-.6]),("free",[1.,-.6])])
def test_plane_controls_use_the_same_quadratic_and_absolute_origin(mode,expected):
    opt=dict(ls.options(),field=0.,mount=0.,paint=dict(plane=dict(centre_cm=3.,per_15m_cm=2.)),plane_mode=mode)
    n=pj.NC+36
    delta=np.zeros(n)
    delta[-2:]=[.75,.3]
    q={0:dict(mount="main",pg="pg",delta=delta)}
    H=np.eye(n+2)
    g=np.zeros(n+2)
    g[-2:]=[-.25,.9]
    reduced={0:eliminate(sparse.csr_matrix(H),g,2)}
    step,x=ls.solve(q,reduced,opt)
    np.testing.assert_allclose(x[-2:],expected,atol=1.e-10)
    np.testing.assert_allclose(step[0][-2:]+delta[-2:],expected,atol=1.e-10)
    with pytest.raises(ValueError):
        ls.solve(q,reduced,dict(opt,plane_mode="both"))
    with pytest.raises(ValueError):
        ls.solve(q,reduced,dict(opt,paint={}))
