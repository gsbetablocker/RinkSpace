"""Original-clock exposure, material and range diagnostics."""

from types import SimpleNamespace
import json

import numpy as np
import pytest
from scipy import sparse

from rinkspace.review import ptz_line_audit as la, ptz_line_native as nt, ptz_line_replay as lr
from rinkspace.session import ptz_line_fit as lf, ptz_line_solve as ls, ptz_resection as rs


def test_floor_and_extension_are_classified_without_changing_old_rays():
    board=np.array([30.,15.,8.,8.,2.,1.1])
    # +Z in the camera points along world +X.
    R=np.array([[0,1.,0],[0,0,-1.],[1.,0,0]])
    pose=dict(centre=np.array([[0.,0.,2.],[0.,0.,2.],[0.,0.,2.],[32.,0.,2.]]),
              rotation=np.broadcast_to(R,(4,3,3)),cx=0.,cy=0.,fx=1.,fy=1.,k1=0.,k2=0.,p1=0.,p2=0.)
    uv=np.array([[0.,.2],[0.,.04],[0.,0.],[0.,.05]])
    old=rs.navigation_xyz(board,pose,uv)
    xyz,kind=rs.navigation_xyz(board,pose,uv,classify=True)
    np.testing.assert_array_equal(xyz,old)
    np.testing.assert_array_equal(kind,[0,0,1,2])
    assert xyz[0,2]==pytest.approx(0.)
    assert 0.<xyz[1,2]<1.1
    assert xyz[3,0]==pytest.approx(32.6)
    physical,classes=rs.navigation_xyz(board,pose,uv,classify=True,free_ray=True)
    np.testing.assert_array_equal(classes,kind)
    np.testing.assert_array_equal(physical[:3],xyz[:3])
    assert physical[3,0]>1.e6
    np.testing.assert_array_equal(rs.navigation_xyz(board,pose,uv,free_ray=kind==2),physical)
    with pytest.raises(ValueError):rs.navigation_xyz(board,pose,uv,free_ray=kind)


def test_reclassifying_a_ray_uses_the_same_angular_support_on_both_sides(monkeypatch):
    c=SimpleNamespace(pts=np.array([600,700]))
    raw=np.zeros((67,10))
    raw[:,1]=np.arange(len(raw))
    raw[:,9]=1.
    raw[[5,23,33],9]=0.
    velocity=np.zeros((1,6))
    velocity[:,4:6]=[64.,7.]
    rec=dict(pts=c.pts,checked=np.arange(1),capture=raw,velocity=velocity,visible=np.ones(1,bool))
    used=[]
    def simulated(f,c,i,pairs,*,classify=False,free_ray=False):
        x=pairs[:,0]
        take=x<(31 if f==1 else 36)
        kind=np.where(take,2,np.where(x>55,1,0)).astype(np.uint8)
        if classify:
            return np.c_[np.full(len(i),7.+f),np.zeros(len(i))],None,np.ones(len(i),bool),kind
        assert free_ray.all()
        used.append(x)
        return np.c_[np.full(len(i),.2*f),np.zeros(len(i))],None,np.ones(len(i),bool)
    monkeypatch.setattr(la,"flow_error",simulated)
    a,b,q=la.range_metrics(1,c,2,c,rec)
    np.testing.assert_array_equal(used[0],used[1])
    assert len(used[0])==q["unknown"][0]==33
    assert q["switched"][0]==4
    assert q["surface"][0]+q["extension"][0]+q["unknown"][0]==64
    assert a["median"][0]==8 and b["median"][0]==9
    assert a["angular"][0]==pytest.approx(.2) and b["angular"][0]==pytest.approx(.4)
    assert np.isnan(a["extension"][0]) and np.isnan(b["extension"][0])
    assert a["surface"][0]==8. and b["surface"][0]==9.


def test_four_raw_images_required_to_merge_two_presentations(monkeypatch):
    c=SimpleNamespace(pts=np.array([896,1152,1408,1664]))
    w=dict(tb=(1,12800),source_sha256="x")
    motion=np.zeros((3,6))
    motion[:,0]=[14.,0.,28.]
    motion[:,4:]=[129.,10.]
    rec=dict(pts=c.pts,tb=np.asarray(w["tb"]),source="x",observed=np.ones(3,bool),
             possible=np.ones(3,bool),ref=np.full((3,4),10.),velocity=motion)
    def run(pixels):
        def video(a,pts):
            np.testing.assert_array_equal(pts,c.pts)
            for t,p in zip(pts,pixels):
                yield t,(np.full((5,7),p,np.uint8),),None
        monkeypatch.setattr(nt,"frames",video)
        return nt.repeats(w,c,rec)
    result,proof,hashes=run([6,40,40,48])
    np.testing.assert_array_equal(result,[False,True,False])
    assert proof.shape==(1,8) and hashes.shape==(1,4)
    assert hashes[0,1]==hashes[0,2] and hashes[0,0]!=hashes[0,1]
    for p in ([6,40,42,48],[40]*4,[39,40,40,52]):
        repeat,check,_=run(p)
        assert not repeat.any() and check[0,-1]==0.
    motion[1,4]=79
    assert not run([6,40,40,48])[0].any()
    with pytest.raises(ValueError):nt.repeats(dict(w,tb=(1,6400)),c,rec)


def test_arc_history_and_material_conflicts_keep_exact_rows(tmp_path):
    path="sample.npz"
    trial=tmp_path/"trial"
    direct=trial/"direct"
    direct.mkdir(parents=True)
    pts=np.array([401,497,593,689])
    frame=np.tile(np.arange(4),2)
    names=np.array(["A","B"])
    z=dict(pts=pts,frame=frame,pid=np.repeat([0,1],4),labels=names,
           err=np.full(8,7.),primary=8)
    proof={}
    for name in ("native","neighbours"):
        f=tmp_path/name
        f.mkdir()
        ids=np.arange(4) if name=="native" else np.empty(0,int)
        np.savez(f/path,base=np.full(len(ids),9.),kind=np.full(len(ids),lr.HISTORY),
                 confirmed=np.ones(len(ids),bool),id=ids,frame=frame[ids],
                 label=names[z["pid"][ids]],shift=np.full(len(ids),-1.))
        proof[name+"_error"]=np.full(len(ids),8.5)
        proof[name+"_proof"]=la.digest(f/path)
    np.savez(direct/path,**proof)
    mask=dict(index=np.array([4,5,6]),reason=np.array([4,8,4]))
    spans=[dict(pid=i,name=h,first_pts=401,last_pts=689,observations=4,flag="persistent")
           for i,h in enumerate(names)]
    a,b=la.interval_support(tmp_path,trial,path,z,mask,spans)
    assert a["category"]=="supported_arc_residual" and a["confirmed_arcs"]==4
    assert a["revised_arc_p50"]==7.5
    assert b["category"]=="other_material" and b["conflicts"]==3
    spans[1]["observations"]=3
    with pytest.raises(ValueError): list(la.interval_support(tmp_path,trial,path,z,mask,spans))


def test_additional_geometry_has_no_effect_on_independent_panel_rows(tmp_path):
    values=dict(delta=np.array([.1]),scene="base",observed=np.array([2.,3.]),
                reference=np.array([1.,2.]),mass=np.array([.7,.2]),ink=np.array([True,False]))
    lf.store_matrix(values,"R",sparse.eye(2,format="csr"))
    np.savez(tmp_path/"v.npz",**values)
    (tmp_path/"files.json").write_text(json.dumps({"v.npz":la.digest(tmp_path/"v.npz")}))
    q=dict(scene="base",source_delta=values["delta"],extra=3,R=sparse.csr_matrix((0,5)),
           e=np.empty(0),tag=np.empty(0,int))
    ls.attach_panels({"v.npz":q},tmp_path)
    np.testing.assert_array_equal(q["tag"],[11,12])
    np.testing.assert_array_equal(q["R"].toarray(),np.eye(2,5))
    np.testing.assert_array_equal(q["mass"],[.7,.2])
    assert not q["simultaneous"].any()
    with pytest.raises(ValueError):ls.attach_panels({"v.npz":dict(q,scene="other")},tmp_path)
