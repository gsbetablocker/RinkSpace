"""Native playback and proof boundaries for mixed-material review."""
import pytest

from rinkspace.review import ptz_review_materials as mat, ptz_review_cost as cost
from rinkspace.review import ptz_review_desk as desk


def visit(**fields):
    task = dict(programme="p", shot="s", first_pts=100, last_pts=199, step=1, tb_num=1, tb_den=20,
                start_pts=94, end_pts=209, peak_pts=144, frames=116, kind="decision",
                material="print A", signals="print A", question="unsupported_geometry")
    task.update(fields)
    return task


def item(label, a, b, result="confirmed"):
    return dict(programme="p", shot="s", case_start=100, case_end=199, first_pts=a, last_pts=b,
                peak_pts=b, peak_px=12, limit=8, reason="print", material=label, result=result)


def ledger_for(items):
    events,ledger = {},{}
    for t in range(100,200):
        issues = {(x["reason"],x["material"]) for x in items if x["first_pts"]<=t<=x["last_pts"]}
        events[t] = dict(question={"unsupported_geometry"} if issues else set(),
                         disputed=issues,supported=set(),peak=1,row={})
        ledger["p","s",t] = dict(verdict="review" if issues else "veto",guard=0,required=0)
    return events,ledger


def test_select_by_playback_and_materials():
    assert mat.selected(visit(frames=40))
    assert not mat.selected(visit(frames=39))
    assert mat.selected(visit(frames=39,signals="print A|print B"))
    assert mat.selected(visit(frames=39,material="print A|drift"))
    assert not mat.selected(visit(material="drift"))
    assert not mat.selected(visit(kind="sample"))
    assert mat.order(visit(frames=40)) < mat.order(visit(frames=45,tb_den=25))
    assert mat.order(visit(material="print A|print B")) < mat.order(visit())


def test_overlap_and_noncontiguous_pending_preserve_one_visit():
    main = [item("A",105,185),item("B",115,125,"pending"),item("C",175,178,"conflict")]
    events,ledger = ledger_for(main)
    row,case = cost.process(visit(),events,ledger,main,[],set())
    assert row["review_material"]=="print B|print C"
    assert (row["start_pts"],row["end_pts"],row["review_focus"])==(105,188,125)
    assert row["needed"]==15 and row["frames"]==84 and case["action_now"]=="focus"
    assert ledger["p","s",116]["verdict"]=="review" and ledger["p","s",144]["verdict"]=="veto"
    assert desk.key(row)==desk.key(visit())


@pytest.mark.parametrize("status",["pending","conflict"])
def test_supplemental_failure_retained_even_if_another_signal_explains_veto(status):
    main = [item("A",130,135)]
    extra = [item("B",145,164),item("C",148,157,status)]
    events,ledger = ledger_for(main)
    row,_ = cost.process(visit(),events,ledger,main,extra,{150})
    assert (row["first_pts"],row["last_pts"],row["needed"])==(148,157,10)
    assert row["review_material"]=="print C"
    assert all(ledger["p","s",t]["required"] for t in range(148,158))


def test_missing_veto_without_any_reading_never_disappears():
    main = [item("A",130,155)]
    row,_ = cost.process(visit(),*ledger_for(main),main,[],{100,198})
    assert (row["start_pts"],row["end_pts"],row["needed"])==(94,208,2)


def test_reject_only_with_all_proofs():
    main = [item("A",130,155)]
    events,ledger = ledger_for(main)
    row,case = cost.process(visit(),events,ledger,main,[item("B",170,190)],{177})
    assert row is None and case["action_now"]=="reject"
    assert all(r["verdict"]=="veto" for r in ledger.values())


@pytest.mark.parametrize("condition",["guard","identity","unaccounted","motion_conflict"])
def test_no_erasure_of_unrelated_questions(condition):
    main = [item("A",130,155)]
    events,ledger = ledger_for(main)
    if condition=="guard":
        ledger["p","s",145]["guard"] = 1
    elif condition=="unaccounted":
        events[145]["disputed"].add(("print","other"))
    else:
        events[145]["question"].add(condition)
    row,_ = cost.process(visit(),events,ledger,main,[],set())
    assert row["first_pts"]<=145<=row["last_pts"] and ledger["p","s",145]["verdict"]=="review"
    if condition=="guard":
        assert (row["first_pts"],row["last_pts"])==(100,199)


def test_returned_conflict_stays_full():
    main = [item("A",100,199)]
    task = visit(kind="returned",question="reread_conflict",protected=0,unresolved=1)
    row,_ = cost.process(task,*ledger_for(main),main,[],set())
    assert row["frames"]==task["frames"] and row["needed"]==100


def test_reject_foreign_record():
    main = [dict(item("A",130,155),shot="other")]
    with pytest.raises(ValueError,match="mixed material"):
        cost.process(visit(),*ledger_for(main),main,[],set())


@pytest.mark.parametrize("reason",["ring_width","ring_shift","ring_tips"])
def test_single_contour_cannot_confirm_endpoint_or_width(reason):
    a = dict(item("R",100,102),reason=reason)
    assert cost.combine(a,dict(outcome="reject"),{}, {},1)[0]=="pending"
    assert cost.combine(a,dict(outcome="conflict"),dict(outcome="reject"),{},1)[0]=="conflict"
    if reason=="ring_shift":
        direct,targets = mat.requests({mat.ref(a):visit(ring_question="")},[a])
        assert not direct and targets=={(t,"R") for t in (100,101,102)}


def test_target_disagreement_blocks_reflection_confirmation():
    a = dict(item("R",100,102),reason="ring_contour")
    proof = dict(outcome="reject",method="arc",from_pts=100,to_pts=102)
    obs = {(t,"R"):dict(status="direct",dx=10,check_dx=9) for t in range(100,103)}
    assert cost.combine(a,proof,{},obs,1)[0]=="confirmed"
    obs[101,"R"]["check_dx"] = 7
    assert cost.combine(a,proof,{},obs,1)[0]=="pending"
