import os
from pathlib import Path

import numpy as np
import pytest


def test_source_clock_rejects_snapping_and_cross_cut_flow():
    from calibration.program_tracking.body_tracking.paired_film import FilmClock
    clock = FilmClock([17, 21, 25, 35], [1, 20], ['a', 'a', 'b', 'b'])
    assert clock.index(21, 'a') == 1
    assert clock.seconds(35) == 1.75
    assert clock.window('0.85', '1.25') == (17, 25)
    assert clock.transition(17, 21) == (0, 1)
    for a, b in [(21, 25), (17, 25), (25, 21)]:
        with pytest.raises(ValueError):
            clock.transition(a, b)
    for pt in [20, 21.0, True, 36]:
        with pytest.raises(ValueError):
            clock.index(pt)
    with pytest.raises(ValueError):
        clock.index(21, 'b')
    with pytest.raises(ValueError):
        clock.window('0.86', '1.25')


def test_unordered_matching_pairs_by_source_not_predicted_identity():
    from calibration.program_tracking.body_tracking.paired_film import measure
    row = dict(op='unordered', pts=70, keys=['L', 'R'], source=[[13, 0], [0, 0]])
    a = {70: dict(L=[0, 1], R=[10, 0])}
    b = {70: dict(L=[12, 0], R=[0, 0])}
    assert [(r['key'], r['error_px']) for r in measure(row, a)] == [('R', 3), ('L', 1)]
    assert [(r['key'], r['error_px']) for r in measure(row, b)] == [('L', 1), ('R', 0)]
    with pytest.raises(ValueError):
        measure(dict(row, source=[[1, 0], [2, 0], [3, 0]]), a)


def test_flow_is_vector_error_and_visible_fragment_is_not_endpoint_error():
    from calibration.program_tracking.body_tracking.paired_film import measure
    uv = {70: dict(X=[1, 2], rail=[[0, 0], [5, 0], [10, 0]]), 72: dict(X=[1, 7])}
    flow = dict(op='flow', keys=['X'], pts=70, end_pts=72, source=[0, -5])
    assert measure(flow, uv)[0]['error_px'] == 10
    rail = dict(op='rail', keys=['rail'], pts=70, source=[[4, 2], [6, 4]])
    assert measure(rail, uv)[0]['error_px'] == 3


@pytest.mark.parametrize('edit', [{'source_sha256': 'other'}, {'camera_sha256': 'other'},
                                  {'pts': [13, 19, 25]}, {'pts': [13., 20., 25.]},
                                  {'time_base': [2, 25]}])
def test_both_motions_must_match_film(edit):
    from calibration.program_tracking.body_tracking.paired_film import FilmClock, bind_packet
    c = FilmClock([13, 20, 25], [1, 10], ['a', 'a', 'b'])
    packet = dict(source_sha256='film', camera_sha256='cam', pts=c.pts, time_base=c.time_base)
    bind_packet(packet, c, 'film', 'cam')
    with pytest.raises(ValueError):
        bind_packet(dict(packet, **edit), c, 'film', 'cam')


def test_empty_material_remains_in_shot_denominator():
    from calibration.program_tracking.body_tracking.paired_film import FilmClock, read_marks
    clock = FilmClock([10, 20, 30], [1, 5], ['a', 'b', 'b'])
    rows, records = read_marks('source_checks', {'samples': [
        dict(pts=10, shot='a', boot_centres=[], wrists=[[0, 1]]),
        dict(pts=30, shot='b', boot_centres=[[4, 4]], wrists=[])]}, clock)
    assert [r['landmark'] for r in rows] == ['wrists', 'boot_centres']
    assert records == [{'shot': 'a', 'pts': 10, 'boot_centres': 0, 'wrists': 1},
                       {'shot': 'b', 'pts': 30, 'boot_centres': 1, 'wrists': 0}]


def test_roundoff_is_not_a_film_improvement_and_is_not_erased_from_raw_delta():
    from calibration.program_tracking.body_tracking.paired_film import paired_stats
    stats = paired_stats([dict(pts=11, baseline={'error_px': 2.0}, candidate={'error_px': 2.0-1.e-12})])
    assert stats['tied'] == 1 and stats['improved'] == 0
    assert stats['paired_delta_px']['min'] < 0


@pytest.mark.skipif(not os.getenv('PAIRED_FILM_CASE'), reason='local original film not configured')
def test_registered_459_to_463_regression():
    from calibration.program_tracking.body_tracking.paired_film import compare
    case = Path(os.environ['PAIRED_FILM_CASE'])
    world = case.parent / 'full_world'
    r = compare(case, world / 'world_jin459.npz', world / 'world_jin463.npz')
    def group(dataset, landmark, mode, scope='all_reads', role='check'):
        return next(m for m in r['by_metric'] if
                    (m['dataset'], m['landmark'], m['mode'], m['scope'], m['role']) ==
                    (dataset, landmark, mode, scope, role))
    for g, n, before, after in [
            (group('cut', 'loaded_steel', 'native_pose'), 11, 9.74813, 6.26788),
            (group('flow', 'left_steel', 'native_pose'), 13, 1.27237, 3.50786),
            (group('source_checks', 'boot_centres', 'moving_body', 'outside', 'source_check'),
             43, 12.9999, 12.9999),
            (group('source_checks', 'wrists', 'moving_body', 'outside', 'source_check'),
             39, 13.8821, 13.8821)]:
        assert g['n'] == n
        np.testing.assert_allclose([g['baseline_px']['p50'], g['candidate_px']['p50']],
                                   [before, after], rtol=0, atol=.001)
    assert len(r['source_checks_by_shot']) == 24
    assert r['source_clock']['exposures'] == 8422
    assert r['source_clock']['window_exposures'] == 61
