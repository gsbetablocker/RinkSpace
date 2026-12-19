"""Adversarial image examples for the long-line audit. All times are native integers."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_lane_policy as policy
from rinkspace.review.ptz_lane_report import episodes
from rinkspace.review.ptz_lanes import H, START, OFFSETS, CHORD, path_scan


def sample():
    shape = (1,2*H+1,START+len(OFFSETS))
    base = np.zeros(shape+(2,))
    base[:] = [550.,400.]
    base[:,:,1:4,1] += [-18.,18.,20.]
    base[:,:,START:,0] += OFFSETS
    n = np.zeros_like(base)
    n[...,1] = 1.
    n[:,:,3] = [.18,np.sqrt(1.-.18**2)]
    x = np.arange(-24,25)
    v = np.rint(175.-20.*np.exp(-(x/3.3)**2)).astype(np.uint8)
    raw = np.broadcast_to(v,shape+(5,49)).copy()
    raw[:,:,1:4] = 175
    return dict(base=base,normal=n,raw=raw,safe=np.ones(shape,bool),strong=np.ones(shape,bool),
        live=np.ones(shape,bool),score=np.tile([0.,18.,6.,0.,0.,0.],shape+(1,)),
        color=np.tile([1.,0.],shape+(1,)),family=np.array(["blue"],"U12"),
        error=np.array([[20.,20.]]),old_gap=np.array([[20.,20.]]),alt_gap=np.array([[.1,.3]]),
        alt_station=np.array([.37]),runner_up=np.array([23.]),times=np.arange(2*H+1)[None])


def test_line_identity_requires_remote_direction_and_native_pixel():
    a = sample()
    z = policy.evaluate(a)
    assert z["verdict"].item()=="carrier" and z["trace"].all()
    assert z["minus"].item()!="carrier" and z["plus"].item()!="carrier"
    a["normal"][:,:,3] = [0.,1.]
    assert policy.evaluate(a)["verdict"].item()=="weak_time"


@pytest.mark.parametrize("cut",[H,slice(0,H),slice(H+1,None)])
def test_time_cannot_be_inferred(cut):
    a = sample()
    a["safe"][:,cut,0] = False
    assert policy.evaluate(a)["verdict"].item()!="carrier"


def test_mask_blocks_remote_evidence():
    a = sample()
    mid = START+len(OFFSETS)//2
    a["safe"][:,:,[mid-2,mid+2]] = False
    assert not policy.evaluate(a)["trend"].any()


def test_second_choice_and_colour_conflicts_veto_line():
    a = sample()
    a["runner_up"][:] = 2.
    assert policy.evaluate(a)["verdict"].item()=="ambiguous_path"
    a["runner_up"][:] = 22.
    a["color"][:] = [0.,1.]
    assert policy.evaluate(a)["verdict"].item()=="wrong_tint"


def test_a_spot_needs_two_visible_ends_and_never_supplies_a_line():
    a = sample()
    a["family"][:] = "spot"
    a["color"][:] = [0.,1.]
    assert policy.evaluate(a)["verdict"].item()!="finite_spot"
    a["raw"][:,:,START:][:,:,abs(CHORD)>.32] = 175
    assert policy.evaluate(a)["verdict"].item()=="finite_spot"
    a["safe"][:,:,START+10] = False
    assert not policy.evaluate(a)["spot"].any()


def test_blue_fill_requires_a_width_change_on_both_sides_of_the_sample():
    a = sample()
    a["family"][:] = "area"
    a["color"][:] = [2.,0.]
    a["score"][...,2] = 15.
    for j in range(a["raw"].shape[2]):
        half = 7 if j<START+len(OFFSETS)//2 else 12
        a["raw"][:,:,j,:,:] = 175
        a["raw"][:,:,j,:,24-half:25+half] = 154
    z = policy.profiles(a)
    assert policy.measure(a,z)["area"].all()
    a["raw"][:,:,START:] = a["raw"][:,:,START:START+1]
    assert not policy.measure(a,z)["area"].any()


def test_path_distance_stops_at_the_physical_endpoint():
    f = SimpleNamespace(keys=[0],paths=[dict(kind=0)],core=None,
                        at=lambda key,t:(np.c_[100*t,0*t,0*t],None))
    c = SimpleNamespace(project=lambda core,i,p:dict(uv=p[:,:2],status=np.zeros(len(p),int)))
    distance,station = path_scan(f,c,np.array([1,1]),np.array([[50.,3.],[110.,0.]]),[0])
    assert np.allclose(distance[:,0],[3.,10.]) and np.allclose(station[:,0],[.5,1.])


@pytest.mark.parametrize("mode",["locked","soft","absent","control","eligible"])
def test_prior_row_and_control_guards(mode,monkeypatch):
    a = sample()
    pixel = a["base"][:,H,0]
    clock = np.arange(2*H+1)*256
    a.update(uv=pixel,frame=np.array([H]),rival=np.array([2]),index=np.array([0]),ids=np.array([-1 if mode=="absent" else 0]),
             row=np.array([4]),clock=clock,pts=clock[[H]],locked=np.array([mode=="locked"]),
             prior_action=np.array([mode if mode in ("soft","absent") else "keep"]))
    before = dict(row=a["row"],action=a["prior_action"],scale=np.array([.05 if mode=="soft" else 1.]),
        weight=np.ones(1),original=pixel.copy(),uv=pixel.copy(),target=np.array([1]),station=np.array([.5]),
        reason=np.array(["unresolved"],"U28"),proposed=pixel.copy(),disputed=np.zeros(1,bool),duplicate_distance=np.zeros(1))
    shot = SimpleNamespace(c=SimpleNamespace(pts=clock),pixel=pixel,weight=np.ones(1),n=1)
    e = dict(row=a["row"],path=np.array([1]),frame=a["frame"],uv=pixel)
    if mode=="control":
        result=policy.evaluate(a)
        result["minus"][:]="carrier"
        monkeypatch.setattr(policy,"evaluate",lambda data:result)
    z,new=policy.assess(shot,e,before,a)
    assert (z["action"].item()=="replace")== (mode=="eligible")
    assert new["target"].item()==(2 if mode=="eligible" else 1)
    assert before["target"].item()==1 and np.array_equal(new["uv"],pixel) and new["scale"].item()>0


def test_episode_ledger_retains_single_large_errors_and_respects_native_gaps():
    targets,rows = [],[]
    for i,p,state,error in [(0,2,"alert",18.),(1,2,"residual",19.),(3,2,"quiet",.2),(3,1,"residual",20.)]:
        base = dict(programme="p",shot="a",pid=p,pts=i*983+45,frame=i,label="ice")
        targets.append(dict(base,time=str(i),status=state))
        rows.append(dict(base,trial_anchor=error,weight=.05 if i==0 else 1.,row=i,locked=0,
                         image="crop",verdict="weak_pixel",family="house"))
    result = episodes(targets,rows)
    assert len(result)==3
    seq = next(v for v in result if v["exposures"]==2)
    assert seq["residual"]==seq["alert"]==seq["above_soft_floor"]==seq["attenuated"]==1
    assert rows[1]["status"]=="residual" and rows[0]["episode"]==rows[1]["episode"]!=rows[2]["episode"]
    assert rows[2]["episode"]!=rows[3]["episode"]


def test_duplicate_groups_fail_closed():
    group = dict(programme="p",shot="s",pid=2,pts=1,frame=0)
    with pytest.raises(ValueError):
        episodes([group,group],[])
