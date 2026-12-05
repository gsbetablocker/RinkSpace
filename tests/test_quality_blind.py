import numpy as np
import pytest


def test_ruler_reads_native_midpoint_not_including_cuff():
    from calibration.program_tracking.body_tracking.quality_blind import native_read
    # Half-size display, right-hand panel; native crop width is 200 pixels.
    row = native_read('sole', [150, 30, 164, 34, 9], [500, 100, 700, 420], .5, 1)
    assert row == {'status': 'point', 'uv': [532., 120.], 'radius_px': 9.,
                   'outline_ends_uv': [[518., 116.], [546., 124.]]}
    assert native_read('knee', 'occluded', [0, 0, 5, 5], 1., 0)['status'] == 'missing'
    box = [44, 50, 65, 72]
    assert native_read('sole', {'box': box}, [0, 0, 5, 5], 1., 0) == {'status': 'box', 'uvxy_bounds': box}


def pt(x, y, r=2):
    return dict(status='point', uv=[x, y], radius_px=r)


def tr(id_, side, first, last):
    return dict(id=id_, kind='sole', side=side, reads=[first, last])


def test_assignment_is_anchored_once_even_if_second_pair_swaps():
    from calibration.program_tracking.body_tracking.quality_blind import score
    tracks = [tr('fA','unknown',pt(0,0),pt(105,0)), tr('fB','unknown',pt(100,0),pt(5,0))]
    w = dict(shot='s01',read_pts=[256,1280],tracks=tracks)
    pred = {'sole':np.array([[[0,0],[100,0]], [[5,0],[105,0]]])}
    result = score([w], {'s01':pred})
    assert [row['error_px'] for row in result['pairs']] == [100, 100]
    assert [row['excess_px'] for row in result['pairs']] == [96, 96]
    assert len(result['positions']) == 4
    assert result['pairs'][0]['pts'] == [256,1280]


def test_named_side_weak_interval_differences_and_missing_denominators():
    from calibration.program_tracking.body_tracking.quality_blind import score
    box = dict(status='box', uvxy_bounds=[30,16,40,24]); absent = dict(status='missing',reason='not visible')
    tracks = [tr('fA','right',pt(10,20),box),tr('fB','left',absent,absent)]
    w = dict(shot='s02',read_pts=[100,120],tracks=tracks)
    pred = {'sole':np.array([[[10,20],[50,20]], [[34,20],[79,20]]])}
    result = score([w],{'s02':pred}); a,b = result['pairs']
    assert a['status'] == 'box' and a['model_side'] == 'right'
    assert a['delta_bounds'] == [18.,-6.,32.,6.] and a['excess_px'] == 0
    assert 'error_px' not in a  # weak bound has no measured centre
    assert b['status'] == 'missing' and b['missing_reasons'] == ['not visible','not visible']
    assert result['positions'][0]['error_px'] == 40 and result['positions'][1]['excess_px'] == 39
    assert result['denominators']['positions'] == {'point':1,'box':1,'missing':2}
    assert result['denominators']['pairs'] == {'point':0,'box':1,'missing':1}


def test_shoe_pixel_prediction_uses_two_sole_endpoints_only():
    from calibration.program_tracking.body_tracking.quality_blind import image_proxies
    uv = np.zeros((2,67,2)); uv[:,55:,1]=700
    for side in (0,1):
        start=55+side*6
        uv[:,start,0]=9000; uv[:,start+1,0]=10;uv[:,start+2,0]=50;uv[:,start+3:,1]=680
    assert (image_proxies(uv)['sole'][...,0] == 30).all()


def test_finish_requires_frozen_hash_before_any_loading(tmp_path):
    from calibration.program_tracking.body_tracking.quality_blind import checked_bytes
    p=tmp_path/'fixture.npz'; p.write_bytes(b'not a valid archive')
    with pytest.raises(ValueError, match='SHA-256'):
        checked_bytes(p,'1'*64)


def test_projection_uses_original_pts_and_never_borrows_across_a_cut():
    from calibration.program_tracking.body_tracking.quality_blind import frame_indices
    pts=np.array([20,40,60,80]); shots=np.array(['s1','s1','s2','s2'])
    assert frame_indices(pts,shots,[dict(shot='s1',read_pts=[20,40])]).tolist()==[0,1]
    for bad in ([40,60],[21,40],[20,100],[20.,40.]):
        with pytest.raises(ValueError):
            frame_indices(pts,shots,[dict(shot='s1',read_pts=bad)])


def test_manifest_fails_closed_before_reading_a_parameter(tmp_path):
    from calibration.program_tracking.body_tracking.quality_blind import evaluate
    p = tmp_path/'broken.json'; p.write_text('{}')
    with pytest.raises(ValueError, match='SHA-256'):
        evaluate(p, '1'*64, tmp_path/'not_read.npz', '0'*64, tmp_path/'not_read.json')
