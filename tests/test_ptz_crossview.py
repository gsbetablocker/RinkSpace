"""Cross-programme evidence may restrict a read, never provide its missing pixels."""
from types import SimpleNamespace

import numpy as np
import pytest

from rinkspace.review import ptz_crossview as sampler, ptz_crossview_policy as policy
from rinkspace.review import ptz_crossview_report as report
from rinkspace.review.ptz_crossview import C, H, FAR, DISTANCE


def vote(name, through=True, broken=False, q=True, pair=(2,5)):
    return dict(programme=name, p=pair[0], q=pair[1], evidence=dict(through=through, broken=broken, q=q,
                stations=np.ones((2, len(DISTANCE)), int).tolist()))


def test_no_self_reference_no_frame_or_mount_double_count():
    refs = [vote("target"), vote("other"), vote("other"), vote("elsewhere", pair=(2,6))]
    data = policy.consensus(refs, "target", (2,5))
    assert data["through"] == data["cross"] == ["other"]
    assert set(data["stations"]) == {1}


def test_conflicting_programme_is_never_positive():
    refs = [vote("one"), vote("one", False, True), vote("two", q=False)]
    data = policy.consensus(refs, "target", (2,5))
    assert data["through"] == ["two"] and data["broken"] == ["one"]
    assert data["cross"] == ["one"] and set(data["stations"]) == {1}


def test_one_reference_per_mount_is_deterministic():
    def view(i, mount="a"):
        return dict(programme="one", shot="s", mount=mount, p=2, q=5, pts=i, score=10.)
    rows = [view(12),view(8),view(12,"b")]
    assert [v["pts"] for v in sampler.choose(rows)] == [8,12]
    assert [v["chosen"] for v in rows] == [0,1,1]


def test_same_physical_origin_requires_an_actual_crossing():
    f = SimpleNamespace(keys=[0,1], paths=[dict(kind=0,layer="ice",parameters=ab) for ab in
            ([0,0,0,1,0,0], [.4,-1,0,.4,1,0])])
    ab, s, xy = sampler.material(f, (0,1))
    assert np.allclose(xy, [.4,0,0]) and np.allclose(s,[.4,.5])
    f.paths[1]["parameters"] = [.4,-1,1,.4,1,1]
    with pytest.raises(ValueError):
        sampler.material(f,(0,1))


def synthetic():
    n = 2*H+1
    stations = np.r_[np.arange(-C,C+1)*10., DISTANCE*130.]
    shape = (2,n,len(stations))
    base = np.zeros(shape+(2,))
    normal = np.broadcast_to([[0.,1.]], shape+(2,)).copy()
    normal[1] = [-.23, np.sqrt(1.-.23**2)]
    base[:] = normal[...,::-1]*[1.,-1.]*stations[None,None,:,None]
    base += [640., 412.]
    y = np.rint(217.-19.*np.exp(-((np.arange(49)-24.)/3.)**2)).astype(np.uint8)
    raw = np.broadcast_to(y, shape+(5,49)).copy()
    raw[1] = 217
    a = dict(pts=np.arange(n)*256, path=np.array([2,5]), cases=np.array([[H*256,2,5]]),
             times=np.tile(np.arange(n),(2,1)), base=base, normal=normal, raw=raw, uv=base.copy(),
             safe=np.ones(shape,bool), projected=np.ones(shape,bool), strong=np.ones(shape,bool),
             live=np.ones(shape,bool), score=np.tile([0.,18.,5.,0.,0.,0.], shape+(1,)),
             color=np.tile([1.,0.], shape+(1,)), s=np.tile(.5+stations/7800.,(2,1)), offset=np.array(0.))
    b = {k:a[k][:1,:,:FAR].copy() for k in ("raw","normal","base","uv","safe","live","color","score")}
    b["s"] = a["s"][:1,:FAR].copy()
    return a, b


def decide(a,b,refs=None):
    if refs is None:
        refs = [vote(k) for k in "abc"]
    evidence = policy.consensus(refs, "target", (2,5))
    return policy.observe(a, policy.read_bands(a,True), b, b["uv"][:,H,C], np.array([0]),
                          [evidence], np.array([False]), np.array([False]))["verdict"][0]


def test_real_local_stations_and_independent_programmes_are_both_needed():
    a,b = synthetic()
    assert decide(a,b) == "stripe"
    assert decide(a,b,[vote("a"), vote("b"), vote("target")]) == "few_views"
    assert decide(a,b,[vote("a"), vote("b",q=False), vote("c",q=False)]) == "few_views"
    refs = [vote(k) for k in "abc"]
    refs[0]["evidence"]["stations"][0][24] = 0
    assert decide(a,b,refs) == "unconfirmed_station"
    assert decide(a,b,refs+[vote("d",False,True),vote("e",False,True)]) == "repeated_break"


@pytest.mark.parametrize("part", [H,slice(H+1,None),slice(0,H)])
def test_other_programmes_never_replace_missing_native_times(part):
    a,b = synthetic()
    b["live"][0,part,C] = False
    assert decide(a,b) != "stripe"


def test_central_mask_cannot_be_skipped():
    a,b = synthetic()
    a["safe"][0,H,FAR+26] = False
    assert decide(a,b) == "broken_edges"


def test_interruption_requires_visible_flanks_and_an_unmasked_centre():
    a,_ = synthetic()
    z = policy.read_bands(a)
    assert policy.reference(a,z,0)["through"]
    z["local_good"][0,:,20:31] = False
    assert policy.reference(a,z,0)["broken"]
    a["safe"][0,:,FAR+24] = False
    assert not policy.reference(a,z,0)["broken"]


def test_clipped_remote_support_is_not_a_crossing_or_reference():
    a,b = synthetic()
    a["safe"][0,:,:C] = False
    z = policy.read_bands(a,True)
    assert z["clipped"][0,H] and not z["accepted"][0]
    with pytest.raises(ValueError):
        policy.reference(a,z,0)
    a["strong"][0] = False
    assert decide(a,b) == "missing_stripe"


def test_native_alignment_checks_planes_and_masks():
    a,b = synthetic()
    old = dict(a,group=np.array([0]))
    for k in ("base","normal","raw","projected","safe","live","color","score","uv","strong"):
        old[k] = a[k][[0,1,0],:,:FAR].copy()
    old.update(row=np.array([-1,-2,2]),s=a["s"][[0,1,0],:FAR],path=np.array([2,5,2]),
               times=a["times"][[0,1,0]])
    assert policy.align(a,old,np.array([0]),np.array([0]))["row"][0] == 2
    old["raw"][1,H,C,0,24] -= 1
    with pytest.raises(ValueError):
        policy.align(a,old,np.array([0]),np.array([0]))


def test_missing_or_out_of_range_station_cannot_borrow_nearby_votes():
    data = policy.consensus([vote(k) for k in "abcd"], "target", (2,5))
    for x in (np.nan, -1., 1.):
        assert policy.reference_decision(data, x)[0] == "unconfirmed_station"
    assert policy.reference_decision(data, DISTANCE[0]) == ("", 4)


def test_report_separates_local_and_foreign_restrictions():
    refs = [vote(k) for k in "abc"] + [vote("target"),vote("a")]
    result = report.sensitivity(refs,"target",(2,5),0., "stripe", True)
    assert result["single_removals"] == 3 and result["sensitive_to"] == "a b c"
    refs.append(vote("d"))
    assert report.sensitivity(refs,"target",(2,5),0., "stripe", True)["flips"] == 0
    assert report.sensitivity(refs,"target",(2,5),0., "weak_time", False)["flips"] == 0
    with pytest.raises(ValueError):
        report.sensitivity(refs,"target",(2,5),0., "weak_time", True)
    refs.extend([vote(k,False,True) for k in "ef"])
    assert report.sensitivity(refs,"target",(2,5),0., "stripe", False)["sensitive_to"] == "e f"


def test_report_distinguishes_clipping_from_a_mask():
    a,b = synthetic()
    a["inside"] = a["projected"].copy()
    a["inside"][0,H,:C] = False
    a["safe"][0,H,:FAR] = False
    counts = report.arm_counts(a, policy.read_bands(a), 0)
    assert counts["minus_inside"] == 0 and counts["minus_projected"] == 30
    assert counts["plus_inside"] == 30 and counts["plus_safe"] == counts["plus_direct"] == 0


def test_report_retains_review_source_for_a_newly_severe_row(tmp_path, monkeypatch):
    src = tmp_path/"prior"
    src.mkdir()
    origin = tmp_path/"original"
    for name in ("summary.json", "matched_alerts.csv", "history_targets.csv", "pending.csv"):
        (src/name).write_text(name)
    def check(tables, groups, ledger, focus, out):
        assert (ledger/"pending.csv").read_text() == "pending.csv"
        assert report.read(ledger/"bindings.json")["review"] == str(origin)
        return ledger
    monkeypatch.setattr(report.prior, "summarize", check)
    ledger = report.summarize({}, {}, src, origin, set(), tmp_path)
    assert not ledger.exists() and not (src/"bindings.json").exists()
