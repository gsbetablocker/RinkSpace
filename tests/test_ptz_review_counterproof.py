"""Regression cases for retracting only a fully disproved ring-centre warning."""
import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_review_counterproof as proof


def picture(dx=0, width=0):
    y, x = np.indices((120, 480))
    radius = np.hypot((x-240-dx)/(160+width/2), (y-60)/22.)
    image = np.where((radius<1.) & (radius>.35), 151., 183.)
    pic = cv2.GaussianBlur(image, (0, 0), 3., sigmaY=1.25).astype(np.uint8)
    return pic, np.array([[240.,60.,160.,22.,0.],[240.,60.,56.,7.7,0.]])


def test_null_can_win_on_both_halves_with_free_diameter():
    shape = proof.read_columns(*picture(width=-4))
    assert shape["profile"]=="quiet"
    assert abs(shape["column_dx"])<.5 and shape["min_ratio"]>=2.


@pytest.mark.parametrize("dx",[-14,-8,8,13])
def test_shift_must_not_be_cleared(dx):
    row = proof.read_columns(*picture(dx))
    assert row["profile"]!="quiet"
    assert row["column_dx"]==pytest.approx(dx,abs=.8)


def test_missing_blanked_or_diameter_change_only():
    image,cones = picture()
    image[:,:240] = 0
    assert proof.read_columns(image,cones)["profile"]=="coverage"
    assert proof.read_columns(None,None)["profile"]=="missing"
    assert proof.read_columns(*picture(width=24))["profile"]!="quiet"


def test_block_influence_prevents_clearance():
    h = np.linspace(-.82,.82,250)
    y = 22.**2*(1.-(h/1.01)**2)
    assert proof.profile(h,y,160,22)["profile"]=="quiet"
    y[h>.7] += 75.
    assert proof.profile(h,y,160,22)["profile"]!="quiet"


def reading(**changes):
    r = dict(stage="verified",status="direct",clear=1,pts=40,prior_source=38,next_source=42,
             dx=0,check_dx=0,prior_dx=0,next_dx=0,dy=0,dx_consistent=1,width_consistent=1,
             width=0,check_width=0,prior_width=0,next_width=0,left_tip=15,right_tip=16)
    return dict(r, **changes)


@pytest.mark.parametrize("edit", [dict(dx=2.01),dict(next_dx=3.),dict(prior_dx=np.nan),
                                  dict(width=-12),dict(width_consistent=0),dict(dy=-3),
                                  dict(clear=0),dict(stage="prior_missing"),dict(status="split")])
def test_refuse_unreliable_readings(edit):
    assert proof.gates(reading(**edit),dict(profile="quiet"),dict(chord_dx=0),[],"ring_contour",2)


def test_prior_conflict_and_tips():
    def blocked(prior,other,reason="ring_contour"):
        return proof.gates(reading(),dict(profile="quiet"),prior,other,reason,2)
    chord = dict(chord_dx=.6)
    assert not blocked(chord,[])
    assert blocked({},[])
    assert blocked(chord,[dict(x0=8.)])
    assert blocked(chord,[dict(x0=1.,x1=-4.)])
    assert blocked(chord,[dict(arc=6.)])
    assert blocked(chord,[],"ring_tips")
    assert blocked(chord,[],"ring_width")


def visit():
    return dict(programme="p",shot="s",first_pts=2,last_pts=6,step=2,exposures=3,
                question="reread_missing",protected=0,confirmed=0,reproduced=0,support=0,triggers=1)


def test_counterproof_is_per_address_and_per_complete_visit():
    r = dict(programme="p",shot="s",case_start=2,case_end=6,first_pts=2,last_pts=6,
             requested=3,material="m",reason="ring_contour",outcome="threshold",
             opposite=0,audit_source="original")
    points = [dict(pts=i,material="m",reason="ring_contour",blocked="") for i in (2,4,6)]
    ok = proof.alarm_result(r,points,2)
    assert proof.classify(visit(),[ok],False)["counter"]=="false_alarm"
    assert proof.classify(visit(),[ok],True)["counter"]=="review"
    for edit in (dict(protected=1),dict(support=1),dict(confirmed=1),dict(question="identity")):
        assert proof.classify(dict(visit(),**edit),[ok],False)["counter"]=="review"
    with pytest.raises(ValueError):
        proof.alarm_result(r, points[1:], 2)
    with pytest.raises(ValueError):
        proof.alarm_result(r, [points[0],dict(points[1],material="other"),points[2]], 2)
    points[1]["blocked"] = "width"
    fail = proof.alarm_result(r,points,2)
    assert proof.classify(dict(visit(),triggers=2),[ok,fail],False)["counter"]=="review"


def test_no_implicit_support_or_loss_of_guards():
    r = visit()
    cases = {proof.address(r):dict(counter="false_alarm")}
    ev = {("p","s",t):dict(guard="0",verdict="review",queued=1) for t in (2,4,6)}
    ev["p","s",2]["guard"] = "1"
    with pytest.raises(ValueError):
        proof.update([r],ev,cases)
    ev["p","s",2]["guard"] = "0"
    assert proof.update([r],ev,cases)==([],[r])
    assert all(r["verdict"]=="unknown" and not r["queued"] for r in ev.values())


def test_block_other_observations_on_the_same_exposure():
    issue = dict(first_pts=2,last_pts=6,reason="ring_contour",material="m")
    ev = {i:dict(direct={("ring_contour","m")},independent=set(),supported=set(),weak=set(),
                 question=set(),disputed=set(),row={"gaps":""},motion=["below"]) for i in (2,4,6)}
    assert not proof.locked(visit(),[issue],ev,set())
    assert proof.locked(visit(),[issue],ev,{6})
    ev[4]["direct"].add(("flow",""))
    assert proof.locked(visit(),[issue],ev,set())
