"""Independent local evidence for crossing identity and ring tangency."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from rinkspace.review import ptz_ring_controls as image
from rinkspace.session import ptz_ring_controls as cc


def crossing(n=6):
    x = np.tile(image.OFF, (n, 1))
    y = 400.+np.stack([.16*x, -.06*x], 1)
    delta = np.array([3., -2.])[None,:,None]
    centre = y+delta
    p = y[...,None]+image.Y
    lum = 175.-sum(amp*np.exp(-.5*((p-centre[:,k,None,:,None])/2.)**2)
                   for k,amp in enumerate((9., 7.)))
    return dict(x=x, y=y, raw=np.rint(lum*len(image.FAN)).astype("uint16"),
                safe=np.ones_like(y, bool), rival=np.full_like(y, 60.),
                frame=np.arange(n), centre=np.zeros((n, 2)), branch=np.zeros(n))


def test_two_world_intersections_are_kept_separate():
    seeds = image.intersection_seeds([-5., 0., 0., 5., 0.], [0., 0., 0., 2.])
    np.testing.assert_allclose(seeds, [[.3, .5], [.7, 0.]])


def test_crossing_darkness_cannot_be_used_twice():
    q = cc.track(crossing())
    assert q.live.all()
    np.testing.assert_allclose(q.fit[0,:,0], [3., -2.], atol=.15)
    assert np.all(q.direct.sum(2) > 12)
    assert not q.direct[:,:,14].any()
    assert q.inferred[:,:,14].all()
    assert not np.any(q.direct & q.inferred)


def test_third_material_missing_arm_and_temporal_veto():
    w = crossing()
    w["rival"][:,0,-7:] = 3.
    w["safe"][:,1,15:] = False
    r = cc.track(w)
    assert r.live[:,0].all() and not r.direct[:,0,-7:].any()
    assert not r.live[:,1].any()
    assert not cc.track(crossing(2)).live.any()
    w = crossing()
    w["branch"] = np.arange(6)
    assert not cc.track(w).live.any()


def make_tip(width=1100., height=110., dx=-13., dy=2., sigma=2., n=6):
    j = np.arange(n).repeat(2)
    side = np.tile([-1, 1], n)
    x = 960.+side*width/2
    step = np.clip(.14*width/48, 1.25, 4.)
    pitch = np.clip(height/85., .6, 2.8)
    ends = np.c_[j, side, j*0., x, np.tile([740., 750.], n), j*0+width, j*0+height, j*0+step, j*0+pitch]
    u = image.U*step
    v = image.V*pitch
    raw = []
    for s in side:
        d = (1.+2.*(u-s*dx)/width)**2 + (2.*(v[:,None]-dy)/height)**2
        values = gaussian_filter(np.where(d <= 1., 152., 182.), (sigma/pitch, 5./step))
        raw.append(np.rint(values).astype("uint8"))
    return dict(raw=np.stack(raw), ends=ends, status=np.full(len(j), 2), pts=256*j+512, pid=3)


@pytest.mark.parametrize("w,h", [(600.,23.), (900.,33.), (1100.,110.), (1600.,62.)])
@pytest.mark.parametrize("dx", [-17., 0., 19.])
def test_horizontal_measurements_do_not_follow_the_crop_centre(w, h, dx):
    r = cc.ends(make_tip(w,h,dx))
    assert (r.reason == "check").all()
    np.testing.assert_allclose(r.dx, dx, atol=1.6)
    np.testing.assert_allclose(r.chord, dx, atol=3.5)
    np.testing.assert_allclose(r.dx.reshape(-1,2).mean(1), dx, atol=.6)


def test_false_edges_masks_and_unobserved_tips():
    z = make_tip()
    z["raw"][0] = 0
    z["raw"][1] = 180
    z["raw"][2] = np.where(image.U < 6., 160, 185)
    z["raw"][3,:,30:] = 0
    z["status"][4:6] = [0, 1]
    assert not (cc.ends(z).reason[:6] == "check").any()


def test_no_borrowing_across_exposures_or_through_rivals(monkeypatch):
    z = make_tip()
    z["status"][[0,3]] = 0
    def competitor(g,c,j,xy,paths):
        return np.where((j == 2) & (xy[:,0] < 960.), 5., 60.), np.zeros(len(j), int)
    monkeypatch.setattr(image.tr.edges, "other_ice", competitor)
    c = NS(pts=z["pts"][::2])
    r = cc.certify(None, c, z, cc.ends(z))
    assert r.reason[4] == "rival"
    np.testing.assert_equal(r.pairs, [[6,7], [8,9], [10,11]])
    assert r.ok[1] and r.ok[2]
    z["pts"][0] += 1
    with pytest.raises(ValueError, match="clock"):
        cc.certify(None, c, z, cc.ends(z))


def test_large_tail_losses_cannot_hide_in_joint_improvement():
    limits = {"flow_px":.1, "material_px":.25}
    prior = dict(trial="prior", tip_abs=10., centre_abs=5.)
    trial = dict(trial="joint", tip_abs=9., centre_abs=4., material_growth=.1, direct_growth=.3,
                 flow_growth=0., lost=0)
    assert cc.screen([prior,trial], limits) == "prior"
    assert cc.screen([prior,dict(trial,direct_growth=.2,lost=1)], limits) == "prior"
    assert cc.screen([prior,dict(trial,direct_growth=.2)], limits) == "joint"


def test_local_segment_requires_resolved_pixels_on_both_sides_of_column():
    w = crossing()
    w["safe"][:,0,:14] = False
    w["station"] = .3+w["y"]*0.
    w["source"] = np.zeros((6,1), int)
    h = np.flatnonzero(image.OFF == 128.)[0]
    w["x"] = np.c_[w["x"], w["x"][:,h]]
    for key in ("y", "raw", "safe", "station", "rival"):
        w[key] = np.concatenate([w[key], w[key][:,:,h:h+1]], axis=2)
    r = cc.track(w)
    assert not r.live[:,0].any()
    assert (cc.recover_columns(w, r, 40.) >= 2).all()
    w["station"][:,0,-1] += .03
    assert not cc.recover_columns(w, r, 40.).any()
    w["station"][:,0,-1] -= .03
    w["safe"][:,0,h+1:-1] = False
    assert not cc.recover_columns(w, cc.track(w), 40.).any()


def test_shift_both_search_windows_and_return_to_original_coordinates(monkeypatch):
    def no_rival(g,c,j,xy,paths):
        return np.full(len(j), 50.), np.zeros(len(j), int)
    monkeypatch.setattr(image.tr.edges, "other_ice", no_rival)
    z = make_tip(width=900.,height=33.,dx=15.)
    result = cc.certify(None, NS(pts=z["pts"][::2]), z, cc.ends(z))
    assert result.ok.all()
    assert np.max(result.recenter) < 1.


def test_protected_controls_stop_a_new_apparent_camera_gain():
    ref = dict(trial="prior", centre_abs=10., span_abs=3.)
    step = dict(trial="joint", centre_abs=9., span_abs=3.05, material_growth=.05,
                direct_growth=.05, flow_growth=.01, lost=0)
    assert cc.screen([ref,step], dict(flow_px=.1, material_px=.25), ("span_abs",)) == "prior"


def test_direction_uses_measurement_sign_and_joint_constraints():
    direct = dict(mount="a", centre_err=-7., centre_x=1., centre_y=0., centre_z=0., centre_r=0.,
                  diameter_err=2., diameter_x=0., diameter_y=0., diameter_z=0., diameter_r=1.)
    step = cc.directions([direct])
    assert step[0] < 0. and step[3] > 0.


def test_stage_writes_reusable_signature_and_guards_selection(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder = root/"opening_joint"/"separation"
    prior, out = folder/"ice_contact", folder/"ring_controls"
    prior.mkdir(parents=True)
    cc.save_json(root/"ptz_ring_scale.json", dict(ring="ring"))
    cc.save_json(root/"ptz_ring_controls.json", dict(schema="rinkspace.ptz-ring-controls/1",
                 arc="arc", cross_examples=[], tip_examples=[]))
    cc.save_json(root/"ptz_ice_contact.json", dict(near="line", depth_mount="d", parity_mount="p"))
    cc.save_json(root/"ptz_exposure_clock.json", dict(limits=dict(material_px=.25)))
    cc.save_json(root/"ptz_panel_depth.json", {})
    cc.save_json(prior/"summary.json", dict(parameters_mm=dict(balanced_2=[0.]*4)))
    for name in ("rivals", "far", "selection"):
        cc.csv_file(prior/(name+".csv"), [dict(name="shot", trial="prior")])
    args = NS(spec=root/"spec.json", workers=1)
    monkeypatch.setattr(cc.base, "context", lambda *a:None)
    monkeypatch.setattr(cc, "proposals", lambda *a:{})
    monkeypatch.setattr(cc, "totals_for", lambda *a:{})
    monkeypatch.setattr(cc.ring.lens, "selected_camera", lambda *a:"restored")
    def fake_scan(v, path, *a):
        for item in ("ends", "junctions"):
            (path/item/"shot.npz").write_bytes(b"scan")
    monkeypatch.setattr(cc, "measure", fake_scan)
    monkeypatch.setattr(cc, "record", lambda *a:None)
    monkeypatch.setattr(cc, "process", lambda *a:NS(info={"evaluated":1}, trials=[dict(trial="prior")],
                                                    cams={}, data=[], flow=[]))
    v = NS(name="shot", pg="test", mount="b")
    assert cc.execute(args, [v], root) == 0
    assert cc.candidate_camera(v, out) == "restored"
    monkeypatch.setattr(cc, "measure", lambda *a:pytest.fail("cache skipped"))
    assert cc.execute(args, [v], root) == 0
    (out/"selection.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cc.candidate_camera(v, out)
    with pytest.raises(ValueError, match="changed"):
        cc.execute(args, [v], root)
