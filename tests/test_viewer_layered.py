"""No-window checks for the dual-clock route through the existing player."""
import numpy as np
import pytest

from rinkspace.viewer3d.layered import clock_samples, _assessed_layers
from rinkspace.viewer3d.prepare import _apply_saved_lining
from rinkspace.viewer3d.source import body_overlay_primitives, read_body_overlay
from test_exposure_camera import timed
from test_viewer_variant_transaction import SwitchFixture


def test_motion_lead_keeps_fitted_source_ids_and_marks_only_inferred_samples():
    camera = timed()
    args = dict(origin_ns=340_000_000, first_fitted_ns=400_000_000,
                last_fitted_ns=440_000_000, lead_step_ns=20_000_000)
    full = clock_samples(camera, 'motion')
    clip = clock_samples(camera, 'motion', motion_window=args)
    np.testing.assert_array_equal(clip['pts'], np.array([340,360,380,400,440])*1_000_000)
    for key in ('source_frame','source_row','source_pts','motion_state'):
        np.testing.assert_array_equal(clip[key][:3], [-1]*3)
        np.testing.assert_array_equal(clip[key][3:], full[key][1:3])
    with pytest.raises(ValueError):
        clock_samples(camera, 'source', motion_window=args)
    with pytest.raises(ValueError):
        clock_samples(camera, 'motion', motion_window=dict(args, last_fitted_ns=430_000_000))
    with pytest.raises(ValueError):
        clock_samples(camera, 'motion', motion_window=dict(args, lead_step_ns=0))


def test_layered_clock_keeps_repeats_and_does_not_invent_video_pts():
    camera = timed()
    source = clock_samples(camera, 'source')
    np.testing.assert_array_equal(source['source_frame'], [8,9,10,11])
    np.testing.assert_array_equal(source['pts'], [267,300,334,367])
    np.testing.assert_array_equal(source['motion_ns'], np.array([400,380,380,480])*1_000_000)
    np.testing.assert_array_equal(source['delay_ms'], [0,60,60,0])
    motion = clock_samples(camera, 'motion')
    np.testing.assert_array_equal(motion['pts'], np.array([380,400,440,480])*1_000_000)
    from dataclasses import replace
    camera = replace(camera, motion_tick=np.array([10,11,11,11,11,14], dtype=np.int64))
    motion = clock_samples(camera, 'motion')
    mask = motion['motion_state'] < 0
    np.testing.assert_array_equal(motion['motion_ns'][mask], np.arange(450,560,10)*1_000_000)
    assert (motion['source_pts'][mask] == -1).all()
    assert (motion['source_frame'][mask] == -1).all()
    np.testing.assert_array_equal(motion['source_pts'][~mask], [300,267,300,367])


def test_dual_clock_view_uses_fitted_velocity_and_registered_rink_orientation(tmp_path):
    (tmp_path/'metadata.json').write_text('{}')
    fixture = SwitchFixture(tmp_path, trajectory_reference='com')
    player = fixture.player
    player.catalog.config['rink_up_y'] = -1
    velocity = np.array([[.1,.2,.3],[.1,.2,.3],[.4,.5,.6]])
    player.catalog.packet = dict(motion_ns=np.array([100,100,110]), motion_velocity=velocity)
    fixture.switch(player,'new')
    np.testing.assert_array_equal(player.com_velocity, velocity)
    player.set_view('top')
    np.testing.assert_array_equal(fixture.camera.up, [0,-1,0])


def test_assessed_layers_keep_corrected_slots_and_require_exact_layer_order(tmp_path):
    camera = timed()
    axis = camera.motion_axis()
    path = tmp_path/'score.npz'
    raw = np.arange(6*17*3).reshape(6,17,3)
    corrected = raw.copy()
    corrected[2,[13,14,15,16]] = raw[2,[14,13,16,15]]
    payload = dict(layer_frame=camera.frame, layer_pts=camera.pts, layer_shot=camera.shot,
                   layer_state=axis.row_to_state, motion_ns=axis.time_ns, obs=corrected,
                   prediction=np.zeros((6,23,2)))
    np.savez(path, **payload)
    ledger, uv = _assessed_layers(camera, path)
    np.testing.assert_array_equal(ledger['whole'], corrected)
    assert uv.shape == (6,17,2)
    payload['layer_shot'] = camera.shot[[0,2,1,3,4,5]]
    np.savez(path, **payload)
    with pytest.raises(AssertionError):
        _assessed_layers(camera, path)


def test_projected_edges_and_dissolve_use_each_layer(tmp_path):
    uv = np.zeros((2,17,2))
    blades = np.zeros((2,2,2,64,2))
    pts = np.array([300,334])
    np.savez(tmp_path/'result.npz', source_pts=pts, source_uv_native=uv,
             source_observation_objective_use=np.ones((2,17), bool),
             source_body_model_joint_ids=np.broadcast_to(np.arange(17), (2,17)),
             COCO_uv=uv, source_observation_ledger_sha256='abc', source_q16=np.ones((2,16)),
             blade_uv=blades, other_frame=np.array([1]), other_uv=uv[:1]+2.,
             other_use=np.ones((1,17),bool), other_COCO=uv[:1]+3., other_blade=blades[:1]+4.,
             other_shot=['B'], other_weight=[.25], other_q16=np.ones((1,16)))
    overlay = read_body_overlay(tmp_path/'result.npz', pts)
    for index, count in [(0,4),(1,8)]:
        parts = body_overlay_primitives(overlay,index,show_model=True)
        edges = [p for p in parts if p['evidence_kind']=='model_edge_projection']
        assert len(edges)==count
        for item in edges:
            assert np.all(item['points']==(4. if item.get('secondary_shot')=='B' else 0.))
    assert len(body_overlay_primitives(overlay,1,show_model=False))==34


def test_saved_lining_is_ankle_rigid_and_blends_only_saved_vertices():
    vertices = np.zeros((1,4,3))
    saved = dict(lining_vertex=np.array([0,2]), lining_side=np.array([0,1]),
                 lining_local_m=np.ones((2,3)), lining_mix=np.array([1.,.25]),
                 skate_ankle_origin=np.array([[[1.,2.,3.],[3.,4.,5.]]]),
                 skate_ankle_rotation=np.broadcast_to(np.eye(3),(1,2,3,3)))
    _apply_saved_lining(vertices,saved,slice(None),2.)
    np.testing.assert_allclose(vertices[0],[[4.,6.,8.],[0.,0.,0.],[2.,2.5,3.],[0.,0.,0.]])
    saved['lining_mix'][0] = 1.1
    with pytest.raises(ValueError,match='lining'):
        _apply_saved_lining(vertices,saved,slice(None),1.)
