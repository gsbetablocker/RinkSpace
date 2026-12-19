"""Whole-visit proof, coverage and foreground timing contracts."""

import pytest

from rinkspace.review import ptz_review_returns as rt, ptz_review_desk as desk


def alarm(h="rail_offset",n=5):
    return dict(programme="p",shot="s",case_start=100,case_end=100+2*(n-1),
                first_pts=100,last_pts=100+2*(n-1),peak_pts=100,outcome="missing",sector="",
                reason=h,material="edge",limit=4,minimum=5,peak_px=-4.6)


def observations_for(a,times,values):
    return [dict(reason=a["reason"],material=a["material"],pts=t,x0=values[0],x1=values[1],
                 limit=a["limit"],minimum=a["minimum"]) for t in times]


def check(a,values=(-4.8,-4.6),times=None):
    group = range(a["first_pts"],a["last_pts"]+1,2)
    old = observations_for(a,group,("",""))
    return observations_for(a,group if times is None else times,values),old


def test_alternate_alarm_needs_adjacent_hits_through_original():
    a = alarm(n=1)
    new,old = check(a,times=range(92,110,2))
    assert rt.judge(a,new,old,2,{},{})["result"]=="confirmed"
    new[4]["x0"] = -3.99
    assert rt.judge(a,new,old,2,{},{})["result"]!="confirmed"
    new,old = check(a,times=range(100,112,2))
    new[0]["x0"] = ""
    assert rt.judge(a,new,old,2,{},{})["result"]!="confirmed"


@pytest.mark.parametrize("values", [(-4.02,""),(-4.1,-3.95),(-7.1,-4.1),(4.5,4.6)])
def test_partial_disagreement_or_reverse_is_not_a_veto(values):
    a = alarm()
    assert rt.judge(a,*check(a,values),2,{},{})["result"]!="confirmed"


def test_cannot_bridge_missing_ticks_or_change_material():
    a = alarm()
    new,old = check(a)
    with pytest.raises(ValueError):
        rt.judge(a,new[1:],old,2,{},{})
    new[0]["material"] = "other"
    with pytest.raises(ValueError):
        rt.judge(a,new,old,2,{},{})


def test_conflict_or_strong_quiet_prior_cannot_be_outvoted():
    a = alarm()
    new,old = check(a)
    assert rt.judge(dict(a,outcome="conflict"),new,old,2,{},{})["result"]=="conflict"
    old[1].update(x0=.3,x1=-.3)
    assert rt.judge(a,new,old,2,{},{})["result"]=="conflict"


def test_rim_cannot_confirm_without_direct_target():
    a = dict(alarm("ring_contour",3),limit=8,minimum=3,peak_px=-11)
    new,old = check(a,("",""))
    rims = {(t,"edge"):dict(x0=-11,x1=-10) for t in (100,102,104)}
    target = {key:dict(status="direct",dx=-10,check_dx=-9) for key in rims}
    assert rt.judge(a,new,old,2,target,rims)["result"]=="confirmed"
    target[102,"edge"]["status"] = "one_side"
    assert rt.judge(a,new,old,2,target,rims)["result"]!="confirmed"
    target[102,"edge"].update(status="direct",dx=-7.99)
    assert rt.judge(a,new,old,2,target,rims)["result"]!="confirmed"


def test_exact_print_origin_and_strict_threshold():
    a = dict(alarm("print",1),minimum=1)
    new,old = check(a,(-4,-4))
    new[0]["start"] = old[0]["start"] = 94
    assert rt.judge(a,new,old,2,{},{})["result"]=="border"
    new[0].update(start=92,x0=-5,x1=-5)
    with pytest.raises(ValueError):
        rt.judge(a,new,old,2,{},{})


def test_no_partial_removal_or_guard_loss():
    task = dict(alarm(),protected="0",question="reread_border",unresolved=2)
    yes = dict(alarm(),result="confirmed")
    for state in ("conflict","missing","border"):
        assert rt.classify(task,[yes,dict(yes,result=state)],False)==state
    assert rt.classify(task,[yes,yes],True)=="protected"
    assert rt.classify(dict(task,protected="1"),[yes,yes],False)=="protected"
    with pytest.raises(ValueError):
        rt.classify(task,[yes],False)
    with pytest.raises(ValueError):
        rt.classify(task,[yes,dict(yes,case_end=110)],False)


def clocks():
    tasks = dict(id="a",kind="returned",start_pts=256,end_pts=12800,frames=50,step=256,tb_num=1,tb_den=12800)
    parts = [dict(phase=phase,ms=value,pts=t) for phase,value,t in (
        ("switch",25,256),("start_seek",40,256),("play",1000,256),
        ("decision",250,None),("cue_seek",70,512),("decision",320,512),
        ("replay_seek",50,256),("replay",1000,256),("decision",80,None))]
    answer = dict(id="a",mode="after",elapsed_ms=sum(p["ms"] for p in parts),
                  segments=parts,answer="uncertain",complete_view=True)
    return dict(before=[],after=[tasks],pilot=[]),answer


def test_action_and_visit_clocks_do_not_double_count():
    modes,answer = clocks()
    result = desk.summarize(modes,[answer,answer])
    after = result["modes"]["after"]
    phases = after["returned_foreground"]["phases"]
    assert phases["decision"]["actions"]==3 and phases["decision"]["mean_visit_ms"]==650
    assert phases["cue_seek"]["median_action_ms"]==70
    assert phases["replay"]["total_s"]==1.
    assert after["elapsed_s"]==pytest.approx(sum(x["total_s"] for x in phases.values()))
    assert result["measured_reduction"] is None


@pytest.mark.parametrize("bad",[dict(ms=-1),dict(ms=90),dict(pts=511),dict(phase="background")])
def test_invalid_time_log_is_never_attributed_to_user(bad):
    modes,answer = clocks()
    answer["segments"][4].update(bad)
    with pytest.raises(ValueError):
        desk.summarize(modes,[answer])
