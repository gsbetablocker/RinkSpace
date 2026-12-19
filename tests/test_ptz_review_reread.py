"""Secondary evidence may preserve a veto, contradict an alarm, or require a full visit."""

import cv2
import numpy as np
import pytest

from rinkspace.review import ptz_review_decisions as d, ptz_review_shapes as shape
from rinkspace.review import ptz_review_reread as rd, ptz_review_queue as queue


def verdict(data, reason="ring_contour", material="paint", limit=8, minimum=3, peak=11, sector=None):
    r = dict(reason=reason,material=material,peak_px=peak,first_pts=120,last_pts=120+2*(len(data)-1),peak_pts=120)
    records = [dict(reason=reason,material=material,pts=120+2*i,limit=limit,minimum=minimum,**v)
               for i,v in enumerate(data)]
    return d.decide(r,records,2,sector)


def test_signed_runs_and_conflict():
    assert verdict([dict(arc=10)]*3)["outcome"]=="reject"
    assert verdict([dict(arc=10)]*3,peak=-11)["outcome"]=="conflict"
    assert verdict([dict(arc=10),{},dict(arc=10),dict(arc=9)])["longest"]==2
    assert verdict([dict(arc=10),dict(x0=10,x1=10),dict(arc=10)])["outcome"]=="border"
    assert verdict([dict(arc=10,area=1)]*3)["outcome"]=="conflict"
    assert verdict([dict(arc=10,area=12)]*3,reason="ring_width")["outcome"]=="missing"
    assert verdict([dict(x0=8,x1=12)]*4)["outcome"]=="border"
    assert verdict([dict(x0=9)]*4)["outcome"]=="missing"
    assert verdict([dict(arc=1,area=1)]*3)["outcome"]=="border"


def test_new_slope_pair_breaks_run():
    a = dict(x0=-3,x1=-2.9,pair="a/b")
    b = dict(a,pair="a/c")
    assert verdict([a]*4+[b]*4,"short_side","motif_slope",2,6,-4)["longest"]==4


def test_measurements_must_belong_to_same_original_alarm():
    r = dict(reason="print",material="ink",first_pts=11,last_pts=11,peak_pts=11,peak_px=-3.5)
    q = dict(reason="print",material="ink",pts=11,limit=3,minimum=1)
    for bad in (dict(q,pts=10),dict(q,material="elsewhere"),dict(q,reason="flow")):
        with pytest.raises(ValueError):
            d.decide(r,[bad],2)


def test_change_needs_native_image_pair_and_full_coverage():
    def check(records):
        return verdict(records,"print","ad/word/run/change_dx",3,1,-3.2)["outcome"]
    weak = dict(blur0=-.9,blur1=-.7)
    both = dict(weak,photo0=-.6,photo1=-.8)
    assert check([weak])=="border"
    assert check([both])=="false_alarm"
    assert check([dict(both,x0=4)])!="false_alarm"
    assert check([both,{}])!="false_alarm"
    assert check([dict(both,photo1=1.6)])=="border"
    assert check([dict(blur0=-3,blur1=-3)])=="border"
    assert check([dict(blur0=-3.1,blur1=-3.2)])=="reject"


def test_zero_reversal_not_clear_and_drift_requires_same_sector():
    def rev(q):
        return verdict([q],"reversal","left.x",.9,1,1.3)["outcome"]
    assert rev(dict(x0=0,x1=0,dense_x0=0,dense_x1=0))=="border"
    assert rev(dict(dense_x0=1,dense_x1=1.1))=="reject"
    data = [dict(dense_s1_0=1.3,dense_s1_1=1.1)]
    assert verdict(data,"drift","",1,1,1.1,sector=0)["outcome"]=="missing"
    assert verdict(data,"drift","",1,1,1.1,sector=1)["outcome"]=="reject"


def test_protected_and_partial_case_returns_original_context():
    a = dict(outcome="reject",reason="print",material="ink")
    b = dict(outcome="missing",reason="ring_contour",material="far")
    c = dict(a,outcome="false_alarm")
    assert d.classify([a,c])[0]=="reject"
    assert d.classify([c])[0]=="false_alarm"
    assert d.classify([c],protected=True)[0]=="review"
    with pytest.raises(ValueError):
        d.classify([])
    r = dict(programme="p",shot="k",first_pts=20,last_pts=60,start_pts=12,end_pts=72,
             exposures=21,frames=31,step=2,tb_num=1,tb_den=100,veto=21)
    result = d.outcome(r,[a,b],False)
    assert result["action"]=="review" and result["confirmed"]==1
    visit = d.return_visit(result)
    assert rd.address(r)==rd.address(visit)
    assert queue.workload([r])==queue.workload([visit])
    assert visit["material"]=="ring_contour far" and visit["question"]=="reread_missing"


def test_actual_image_registration_and_masks():
    rng = np.random.default_rng(260)
    a = cv2.GaussianBlur(rng.integers(0,256,(200,256),dtype="uint8"),(5,5),1)
    p = np.array([[50.,50],[148,50],[148,105],[50,105],[70,70],[90,70],[110,90]])
    # Projected drift of 12px, observed drift of 16px.
    b = np.roll(a,16,axis=1)
    first,last = (a,p,[]),(b,p+[12,0],[])
    assert d.register(first,last)[0]==pytest.approx(4,abs=.08)
    assert d.register(last,first)[0]==pytest.approx(-4,abs=.08)
    assert d.register((a,p,[[60,60,65,80]]),last) is None


def test_blurred_ink_splits_follow_photographic_shift():
    letters = [np.array([[x,350],[x+18,350],[x+18,381],[x+28,381],[x+28,390],[x,390]],float)
               for x in [240,279,329,365]]
    image = np.full((1080,1920),210,np.uint8)
    cv2.fillPoly(image,[np.int32(p+[6,-2]) for p in letters],40)
    q = shape.ink_edges(letters,cv2.blur(image,(13,1)),[],False)
    for j in range(2):
        assert q[f"bx{j}"]==pytest.approx(6,abs=.4)
        assert q[f"by{j}"]==pytest.approx(-2,abs=.4)
    assert not shape.ink_edges(letters,image,[[310,350,390,433]],False)


def test_desk_locates_unresolved_peak_not_already_confirmed_peak(tmp_path):
    from rinkspace.review import ptz_review_desk as desk
    work = tmp_path/"sample"
    work.mkdir()
    d.save_json(tmp_path/"rules.json",{})
    row = dict(programme="p",shot="k",first_pts=10,last_pts=14,peak_pts=10,start_pts=2,end_pts=20,
               step=2,tb_num=1,tb_den=20,exposures=3,frames=10,support=0,urgent=0,source=str(work/"raw"))
    def load(peak):
        a = dict(programme="p",shot="k",case_start=10,case_end=14,peak_pts=10,peak_px=9,limit=4)
        d.csv_file(work/"before.csv",[dict(row,kind="original")])
        d.csv_file(work/"after.csv",[dict(row,kind="returned")])
        d.csv_file(work/"verdicts.csv",[dict(a,outcome="reject"),dict(a,outcome="missing",peak_pts=peak)])
        d.save_json(work/"results.json",dict(safety=True,rules=d.digest(tmp_path/"rules.json"),
                    outputs={p.name:d.digest(p) for p in work.glob("*.csv")}))
        return desk.catalog(work)[0]
    modes = load(14)
    assert modes["after"][0]["focus_pts"]==14
    assert modes["before"][0]["peak_pts"]==10 and "focus_pts" not in modes["before"][0]
    assert desk.key(modes["before"][0])==desk.key(modes["after"][0])
    with pytest.raises(ValueError):
        load(13)


def test_reject_changed_reading_or_rules(tmp_path):
    path = tmp_path/"readings.csv"
    d.csv_file(path,[dict(seq=0,pts=40,x0=9)])
    signature = dict(method="x")
    d.save_json(tmp_path/"done.json",dict(meta=signature,files={path.name:d.digest(path)}))
    rd.verified(tmp_path,signature)
    with pytest.raises(ValueError):
        rd.verified(tmp_path,dict(method="y"))
    d.csv_file(path,[dict(seq=0,pts=40,x0=1)])
    with pytest.raises(ValueError):
        rd.verified(tmp_path,signature)
