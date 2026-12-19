"""Review routing is evaluated on frozen visits. No source video is required here."""

import pytest

from rinkspace.review import ptz_review_desk as desk
from rinkspace.review import ptz_review_queue as q
from rinkspace.review import ptz_review_audit as audit
from rinkspace.review.ptz_report import csv_file


def test_gaps_and_clocks():
    assert q.groups([8,10,12,18,18],2)==[[8,10,12],[18]]
    with pytest.raises(ValueError):
        q.span(dict(first_pts=5,last_pts=8),2)


@pytest.mark.parametrize("values,expect",[
    ((8,9,""),(True,False)), ((8,-8,9),(True,True)), ((8,1,1),(False,True)),
    ((None,9,7),(False,False)), ((-12,"","nan"),(False,False)), ((8,2,None),(False,False)),
])
def test_sided_measurement(values,expect):
    assert q.support(values,8)==expect


def fixture(folder, status="clear", gap=""):
    ts = [100+i*2 for i in range(12)]
    csv_file(folder/"exposures.csv", [dict(pts=t,status=status,gaps=gap,alarms="",mount="long",
                                          observations=70,dy4_cm=.8) for t in ts])
    csv_file(folder/"motion.csv", [dict(pts=a,next_pts=b,state="below",preferred_state="below",
                                        texture_state="below",alarm=0) for a,b in zip(ts,ts[1:])])
    csv_file(folder/"grids.csv", [dict(pts=t,reason="rail_offset",material="bottom",primary=0,
                                       first=0,second=1,limit=4) for t in ts])
    for name in ("rings","columns","windows"):
        csv_file(folder/(name+".csv"),[])
    return ts


def issue(a,b,**kw):
    obj = dict(shot="k",programme="p",level="check",evidence="measured",reason="ring_contour",
               material="paint",first_pts=a,last_pts=b,peak_pts=a,severity=2.4)
    return dict(obj,**kw)


def test_unread_never_accepted(tmp_path):
    fixture(tmp_path,gap="missing")
    ev,_ = q.assess(tmp_path,[],[],[],[],2)
    assert all(x["decision"]=="unknown" for x in ev.values())


def test_no_automatic_pass_on_an_unresolved_alert(tmp_path):
    fixture(tmp_path)
    r = issue(100,102)
    ev,_ = q.assess(tmp_path,[r],[],[],[],2)
    assert ev[100]["decision"]=="veto" and not ev[100]["supported"]
    assert ev[104]["decision"]=="supported"
    rows = list(q.audit_rows("p",{"k":ev},[r],"original",2))
    assert rows[0]["veto"]==2


def test_old_control_is_not_a_new_detection(tmp_path):
    fixture(tmp_path)
    flag = dict(positive="True",material="paint",pts=106)
    ev,_=q.assess(tmp_path,[issue(100,112,material="other")],[],[],[flag],2)
    assert flag["detected"]==0
    assert "historical_change" in ev[106]["question"] and not ev[104]["supported"]
    assert "unsupported_geometry" in ev[104]["question"]


def test_double_reference_on_matching_material_only(tmp_path):
    ts=fixture(tmp_path)
    csv_file(tmp_path/"columns.csv",[dict(valid=1,pts=t,dual=1,line="line",panel="ink",
                                          ice_top=-5,ice_ad=-7,ice=-6,rail=-1,print=1) for t in ts[:5]])
    row=issue(100,108,reason="ice_vs_blue",material="line/centre")
    ev,_=q.assess(tmp_path,[row],[],[],[],2)
    assert not ev[102]["question"] and ev[102]["supported"]
    assert q.challenge({"k":ev},dict(row,min_dual=5,panel="ink"),2)["passed"]
    assert not q.challenge({"k":ev},dict(row,min_dual=5,panel="other"),2)["passed"]
    ev,_=q.assess(tmp_path,[dict(row,material="another/centre")],[],[],[],2)
    assert "unsupported_geometry" in ev[102]["question"]


def test_conflicting_remeasurements_escalate(tmp_path):
    ts=fixture(tmp_path)
    csv_file(tmp_path/"grids.csv",[dict(pts=t,reason="rail_offset",material="top",primary=-6,
                                        first=4,second=-5,limit=4) for t in ts[:5]])
    ev,_=q.assess(tmp_path,[],[],[],[],2)
    assert "opposed" in ev[102]["question"] and ev[102]["decision"]=="review"


def test_full_original_visits_separate_and_context_charged(tmp_path):
    fixture(tmp_path)
    rows=[issue(100,104),issue(108,112)]
    ev,_=q.assess(tmp_path,rows,[],[dict(issue(116,116),change="lost")],[],2)
    for t in q.baseline(ev,2,rows):
        ev[t]["baseline"]=True
    a,b=q.queues("p",{"k":ev},dict(step=2,tb=[1,20],source="clip"))
    assert [r["exposures"] for r in a]==[3,3]
    assert sum(r["kind"]=="decision" for r in b)==2
    assert 116 in q.coverage(b,2)
    assert q.workload(a)["playback"]>q.workload(a)["unique"]
    assert a[0]["start_pts"]==100
    with pytest.raises(ValueError):
        q.baseline(ev,2,rows[:1])


def test_stale_signature_rejected(tmp_path):
    (tmp_path/"complete.json").write_text('{"signature": {"m":100},"files":{},"stats":{}}')
    with pytest.raises(ValueError):
        audit.verified(tmp_path,{"m":101})


def test_pilot_never_proves_actual_time():
    rows = [dict(programme="p",shot="k",first_pts=i,last_pts=i,frames=30,step=2,tb_num=1,tb_den=100)
            for i in range(40)]
    modes=desk.sets(*[[dict(r,id=arm+"-"+str(i),arm=arm) for i,r in enumerate(rows[:n])]
                      for arm,n in (("before",40),("after",18))])
    assert len(modes["pilot"])==16 and len(set(desk.key(r) for r in modes["pilot"]))==16
    def log(mode):
        return [dict(mode=mode,id=r["id"],elapsed_ms=1200,complete_view=True,answer="uncertain")
                for r in modes[mode]]
    assert desk.summarize(modes,[])["measured_reduction"] is None
    partial = desk.summarize(modes,log("pilot"))
    assert partial["measured_reduction"] is None
    assert partial["modes"]["pilot"]["projected_reduction"]==pytest.approx(.55)
    full=desk.summarize(modes,log("before")+log("after"))
    assert full["half_human_time"]
    with pytest.raises(ValueError):
        desk.summarize(modes,[dict(log("after")[0],elapsed_ms=15)])
    with pytest.raises(ValueError):
        desk.summarize(modes,[dict(log("after")[0],complete_view=False)])
    with pytest.raises(ValueError):
        desk.summarize(modes,[log("after")[0],dict(log("after")[0],answer="match")])
