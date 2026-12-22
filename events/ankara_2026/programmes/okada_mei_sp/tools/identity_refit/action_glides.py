"""Refine source-reviewed single-foot glides on the saved programme spline."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acceleration_refit import Programme, Window
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from source_joint_refit import log, save
from source_review import digest
from action_grasp import GraspWindow


def run(parent, prepared, observations, shared, review, output):
    output.mkdir(parents=True, exist_ok=True)
    document = json.loads(review.read_text(encoding='utf8'))
    programme = review.parents[1]
    registered = json.loads((programme / 'rebuild_scope.json').read_text(encoding='utf8'))
    if document['source_sha256'] != registered['source']['sha256'] or document['time_base'] != [1, 12800]:
        raise ValueError('Action observations refer to a different source clock')
    identity = digest(parent / 'candidate.npz')
    parent_record = json.loads((review.parent / (document['parent'] + '.json')).read_text(encoding='utf8'))
    if identity != parent_record['verification']['candidate_sha256']:
        raise ValueError('Action review parent differs from loaded parameters')
    log(output, 'source_action_start', parent=identity, source_review=str(review), observations=len(document['rows']))
    args = SimpleNamespace(parent=parent, prepared=prepared, observations=observations, shared=shared,
                           programme=programme, work=output, follow=parent / 'candidate.npz', impulses=False,
                           coupled=False, boot_check=False, physics_hz=200, review_path=review)
    p = Programme(args)
    source = json.loads((parent / 'source.json').read_text(encoding='utf8'))
    source['action_glide_review'] = dict(path=str(review), sha256=digest(review), parent=identity)
    (output / 'source.json').write_text(json.dumps(source, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    parent_curve = p.full
    positions = parent_curve.position_controls.copy()
    rotations = parent_curve.rotation_controls.copy()
    used = set()
    for seq, entry in enumerate(document['intervals']):
        foot = entry['foot']
        core = (p.clock >= entry['first']) & (p.clock <= entry['last'])
        shot = np.unique(p.cam.shot_ids[np.searchsorted(p.pts,p.clock[core],side='right')-1])
        if len(shot) != 1:
            raise ValueError('Split source action at cut')
        p.support[core] = False
        p.support[core, foot] = True
        # Free controls taper on both sides of the observed phase. Each trial starts at the parent.
        spec = dict(first=entry['first'] - 6656, last=entry['last'] + 6656, joints=[], feet=[foot], com=True)
        win = Window(p, spec)
        win.support_height_weight = 3800.
        win.slip_weight = 18. if entry['mode'] == 'travelling_turn' else 85.
        win.weights_pos *= .09
        win.knee_pixel_weight = 5.
        win.factor_scales = {'previous_projection': 6., 'observed_body': 2., 'observed_steel_box': entry.get('steel_pixel_weight',28.),
                             'observed_steel_mid': 3., 'observed_outline_0': 3., 'observed_outline_1': 3.,
                             'outline_guard_0': 9., 'outline_guard_1': 9.}
        # Keep parent accelerations, including real pivots and the free-leg swing.
        base = win.original.reshape(win.n, -1)
        win.acc_target = win.d2 @ base
        win.jerk_target = win.d3 @ base
        win.weights_acc *= 2.
        win.weights_jerk *= 2.
        ids = win.ix[win.active]
        if used.intersection(ids):
            raise ValueError('Overlapping action windows require a joint solve')
        used.update(ids)
        log(output, 'source_action', window=seq, action=entry['action'], source_pts=[entry['first'],entry['last']],
            foot=foot, knots=len(ids), variables=win.size)
        result = win.fit(output, seq)
        positions[ids] = result.position_controls[win.active]
        rotations[ids] = result.rotation_controls[win.active]
    for seq,entry in enumerate(document.get('grasps',[]),start=len(document['intervals'])):
        win = GraspWindow(p, entry)
        ids = win.ix[win.active]
        if used.intersection(ids):
            raise ValueError('Grasp and support windows overlap')
        used.update(ids)
        log(output,'source_grasp',window=seq,source_pts=[entry['first'],entry['last']],arm=entry['hand'])
        result = win.fit(output,seq)
        rotations[ids] = result.rotation_controls[win.active]
    curve = AbsoluteMotionCurve(parent_curve.knots, positions, rotations, parent_curve.edge_reference_quaternion)
    curve.check_continuous_edge_update(parent_curve)
    changed = np.any(positions != parent_curve.position_controls, axis=1)
    changed |= np.any(rotations != parent_curve.rotation_controls, axis=(1,2,3))
    support = parent_curve.basis_sparse(p.ref.times)[:,changed]
    support.eliminate_zeros()
    edits = np.asarray(support.getnnz(axis=1)>0)
    first = np.flatnonzero(edits & ~np.r_[False, edits[:-1]])
    last = np.flatnonzero(edits & ~np.r_[edits[1:], False])
    ranges = [[int(p.pts[a]),int(p.pts[b])] for a,b in zip(first,last,strict=True)]
    provenance = dict(stage='source_action_glides', parent_sha256=identity, review_sha256=digest(review),changed_ranges_pts=ranges,
                      physics_hz=p.hz, active_knots=len(used), windows=len(document['intervals']),
                      camera='s14_boards_1118', ice='lane4_side_1118', mode='fixed',
                      nominal_cm=100*p.ref.body.scale*np.ptp(p.ref.binding.surface.shaped[:,1]))
    save(output, 'candidate.npz', p.packet, curve, p.ref, provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent','prepared','observations','shared','review','output'):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    run(**vars(parser.parse_args()))

