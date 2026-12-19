"""Synthetic and provenance tests for two-sided photo tracking on the frozen review path."""
import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_review_arcs as arcs, ptz_review_tracking as source
from rinkspace.review import ptz_review_tracked as decision, ptz_review_desk as desk
from rinkspace.review.ptz_audit import save_json
from rinkspace.review.ptz_inputs import digest


def synthetic(dx=15,blur=4.,radius=180,dy=0,scale=1.):
    a,b = 180*scale,30*scale
    ab = np.array([[340.,110.,a,b,0.],[340.,109.,.66*a,.66*b,0.]])
    image = np.full((220,680),190,np.uint8)
    for row,color in zip(ab,[157,188]):
        cv2.ellipse(image,(int(row[0]+dx),int(row[1]+dy)),(round(row[2]*radius/180.),round(row[3])),
                    0,0,360,color,-1,cv2.LINE_AA)
    return cv2.GaussianBlur(image,(0,0),blur,sigmaY=1.7),ab


def frame(i,dx=15,**opt):
    return arcs.prepare(i,*synthetic(dx=dx,**opt))


@pytest.mark.parametrize("dx,scale",[(17,1.),(-12,1.6),(1,1.)])
def test_signed_image_edges(dx,scale):
    e = frame(10,dx,scale=scale).edge
    assert e["status"]=="direct" and e["clear"]
    for h in ("dx","check_dx"):
        assert e[h]==pytest.approx(dx,abs=.3)


def test_both_lobes_are_tracked_across_zoom_in_both_directions():
    seq = {20:frame(20,12),22:frame(22,15,scale=1.05),24:frame(24,18,scale=1.1)}
    log = []
    row = arcs.verify(seq,22,2,8,log)
    assert row["stage"]=="verified" and [r["source"] for r in log]==[20,24]
    assert row["prior_dx"]==pytest.approx(15,abs=.2)
    assert row["next_dx"]==pytest.approx(15,abs=.2)
    assert all(r["left_cycle"]<.1 and r["right_cycle"]<.1 for r in log)
    # The transferred position must not use the target fit as its own motion.
    seq[22].edge["dx"] = 2
    bad = arcs.verify(seq,22,2,8,[])
    assert bad["stage"]=="horizontal_conflict"
    assert bad["prior_dx"]==row["prior_dx"] and bad["next_dx"]==row["next_dx"]


def test_width_and_shift_have_separate_measurements():
    expanded = frame(10,0,radius=194).edge
    assert expanded["status"]=="direct"
    assert abs(expanded["dx"])<.2 and expanded["width"]==pytest.approx(28,abs=1.)
    assert abs(expanded["check_dx"])<.2 and expanded["check_width"]==pytest.approx(28,abs=1.)


def test_no_interpolation_through_mask_or_missing_future():
    seq = {20:frame(20),22:frame(22)}
    assert arcs.verify(seq,22,2,8,[])["stage"]=="next_missing"
    seq[24] = frame(24)
    image,ab = synthetic()
    image[:,:340] = 0
    seq[22] = arcs.prepare(22,image,ab)
    assert arcs.verify(seq,22,2,8,[])["stage"]=="no_edges"
    seq[22] = None
    assert arcs.verify(seq,22,2,8,[])["stage"]=="unavailable"


def test_cycle_inconsistency_is_rejected(monkeypatch):
    monkeypatch.setattr(arcs,"register",lambda a,b,side:(.03,0,.95,.12,.75))
    hit = arcs.link(frame(2),frame(4))
    assert hit["stage"]=="left_ambiguous" and hit["left_cycle"]>2


def sample(t,**params):
    row = dict(pts=t,material="band",dx=-11,check_dx=-10,prior_dx=-12,next_dx=-10,
               dx_consistent=1,left_tip=16,right_tip=19,width=0,check_width=0,prior_width=0,
               next_width=0,width_consistent=1,prior_source=t-2,next_source=t+2,status="direct",
               stage="verified",scale="fine")
    return dict(row,**params)


def trigger(**kwargs):
    return dict(dict(first_pts=22,last_pts=26,reason="ring_contour",material="band",
                     peak_px=-19,peak_pts=22,source_row=1,audit_source="original"),**kwargs)


def test_consistent_run_cannot_skip_a_frame_or_change_the_alarm():
    ix = {(t,"band"):sample(t) for t in (22,24,26)}
    assert decision.judge(trigger(),ix,2)["outcome"]=="reject"
    assert decision.judge(trigger(reason="ring_width"),ix,2)["outcome"]=="threshold"
    assert decision.judge(trigger(peak_px=19),ix,2)["outcome"]=="conflict"
    ix[24,"band"] = sample(24,next_dx=-7.99)
    assert decision.judge(trigger(),ix,2)["outcome"]=="threshold"
    ix[24,"band"] = sample(24,stage="prior_missing")
    assert decision.judge(trigger(),ix,2)["outcome"]=="tracking"
    ix[24,"band"] = sample(24,material="another")
    with pytest.raises(ValueError):
        decision.judge(trigger(),ix,2)


def test_gates_require_native_anchor_positions_and_flanks():
    for t in (24,27,42):
        with pytest.raises(ValueError):
            decision.point(sample(24,next_source=t),"ring_contour",2)
    assert decision.point(sample(24,left_tip=0),"ring_tips",2) is None
    assert decision.point(sample(24,stage="scale_conflict"),"ring_contour",2) is None
    assert decision.point(sample(24,width_consistent=0),"ring_width",2) is None


def test_partial_or_protected_visits_stay_whole():
    r = dict(question="unsupported_geometry",peak_pts=22)
    ok = dict(trigger(),outcome="reject",fine_run=3,minimum=3,limit=8)
    bad = dict(ok,outcome="threshold",peak_pts=24)
    assert decision.classify(r,[ok],False)["action"]=="reject"
    partial = decision.classify(r,[ok,bad],False)
    assert partial["action"]=="review" and partial["ring_focus"]==24
    for note in ("historical_change","opposed|unsupported_geometry","reread_conflict","identity"):
        assert decision.classify(dict(r,question=note),[ok],False)["action"]=="review"
    assert decision.classify(r,[ok],True)["action"]=="review"


def test_only_requested_cases_are_eligible():
    v = dict(kind="decision",material="ring_width h|ring_contour g")
    assert source.selected(v)
    assert not source.selected(dict(v,kind="sample_single"))
    assert not source.selected(dict(v,material="ring_tips h|flow"))


def test_verified_guide_chain(tmp_path):
    for name in ("a","b","c"):
        (tmp_path/name/"arm").mkdir(parents=True)
        save_json(tmp_path/name/"rules.json",{})
    prev = {}
    for name in ("a","b","c"):
        folder = tmp_path/name/"arm"
        meta = dict(safety=True,rules=digest(folder.parent/"rules.json"),**prev)
        save_json(folder/"results.json",meta)
        prev = dict(parent_name=name,parent=digest(folder/"results.json"))
    assert [p.parent.name for p,_ in desk.ancestry(folder,meta)]==["b","a"]
    save_json(tmp_path/"a"/"arm"/"results.json",{})
    with pytest.raises(ValueError):
        list(desk.ancestry(folder,meta))
