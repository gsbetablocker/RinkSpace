"""Re-read lower limbs, then select load and runner contacts on the motion clock.

No pose solution, fitted heights, contact curves or old support weights enter
this layer. Multi-view exposures keep their own pixels and share one decision.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import logsumexp

from rinkspace.ptz_storage import link_or_copy
from rinkspace.rink_optics import plane_rays
from rinkspace.storage import AssetStore

from . import exposure_image_tracks as im
from .exposure_action_trial import interval, verified


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf8')


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def boundary(gray, box, side):
    """One visible extremity of a partially covered boot, never a blade."""
    x0, y0, x1, y1 = box
    if not (2 <= x0 < x1 <= gray.shape[1]-2 and 0 <= y0 < y1 <= gray.shape[0]):
        raise ValueError('Boundary outside image')
    x = np.arange(x0, x1)
    gradient = (gray[y0:y1, x-2].astype(float)-gray[y0:y1, x+2])*side
    best = gradient.argmax(1)
    good = (gradient.max(1) >= 10.) & (best != 0) & (best != len(x)-1)
    if good.sum() < (y1-y0)*.5:
        raise ValueError('Indistinct partial boundary')
    return np.where(good, x[best], np.nan)


def stripe(gray, edge, scale, center):
    """Look for steel away from the boot, not a strong line on the sole.

    Use interior stations, compare both sides, and keep the normal distance
    separate from the unknown extent. No extrapolation from a narrow line.
    """
    d = edge[1]-edge[0]
    length = im.norm(d)
    if not np.isfinite(length) or length < max(.047*scale, 18):
        return np.zeros(4)
    u = d/length
    v = np.array([-u[1], u[0]])
    if (center-edge[0]) @ v > 0:
        v = -v
    step = np.clip(.0024*scale, 1., 2.4)
    line = np.linspace(edge[0], edge[1], 19)[2:-2]
    grid = line[None]+np.arange(-7, 10)[:, None, None]*step*v
    if (grid.min() < 0 or (grid >= gray.shape[::-1]).any()):
        return np.zeros(4)
    pix = cv2.remap(gray, grid.astype('f'), None, cv2.INTER_LINEAR).astype(float)
    ridge = .5*(pix[4:-2]+pix[:-6])-pix[2:-4]
    med = np.median(ridge, 1)
    uniform = np.minimum((ridge > 3).mean(1), (ridge < -3).mean(1))
    quality = np.abs(med)*(1.-uniform)*np.exp(-.045*np.arange(-5, 6)**2)
    k = quality.argmax()
    cover = (ridge[k]*np.sign(med[k]) > 3).mean()
    # Record a second lower ridge as a conflict, not as proof of ice contact.
    other = np.abs(med[k+3:]).max(initial=0.)/(np.abs(med[k])+3.)
    return (med[k], cover, (k-5)*step, other)


def measure(src, y, plan, folder):
    """Re-open original PTS. Cache measurements only, never image arrays."""
    edges = {}
    for r in plan['edges']:
        i, = interval(y, r)
        edges.setdefault(i, []).append(r)
    profile = np.zeros((src.n, 2, 4), 'f')
    border = np.full((src.n, 2, 4), np.nan, 'f')
    scans = []
    for i, image in enumerate(src.images()):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for g in range(2):
            if y['motion_origin'][i, g] in (1, 2):
                profile[i, g] = stripe(gray, y['motion_blade'][i, g],
                                       src.height[i], y['motion_center'][i, g])
        for r in edges.get(i, []):
            g = 'LR'.index(r['foot'])
            side = r['side']
            x0, y0, x1, y1 = r['box']
            x = boundary(gray, r['box'], side)
            border[i, g] = [np.nanmedian(x), y0, y1, side]
            scans.extend((i, g, k+y0, value, side) for k, value in enumerate(x) if np.isfinite(value))
    if i+1 != src.n:
        raise ValueError('Missing exposure')
    np.savez_compressed(folder/'profiles.npz', **src.stamps, profiles=profile, border=border,
                        scans=np.asarray(scans, float).reshape(-1, 5),
                        edge_plan=json.dumps(plan['edges']), tracks=plan['baseline_sha256'])


def refine_chain(src, detector, y):
    """Use six real pose responses. Reassociate against the full knee/ankle
    chain, including the joint hidden by the other boot. Keep uncertain votes
    separate from visible steel and never fill from the opposite leg.
    """
    _, candidates = im.fuse(detector)
    legs = im.legs_from(candidates)
    h = src.height[:, None, None]
    xy = y['body'][:, 13:17, :2].reshape(src.n, 2, 2, 2).transpose(0, 2, 1, 3)
    layout = src.saved('layout')['person']
    ref = np.where(np.isfinite(xy), xy, im.legs_from(layout)[:, :, :2, :2])
    # The independent boot location and the two thigh directions resolve
    # detector label flips. A merged boot has no owner-specific centroid.
    c = y['motion_center'].copy()
    c[y['merged'] | (y['center_origin'] > 0).any(1)] = np.nan
    def distance(q):
        e = im.norm(q[..., :2, :2]-ref[:, None])
        k = np.nan_to_num(e/(h[..., None]*.045+2.), nan=1.3).clip(0, 3.5)
        d = im.norm(im.leg_centers(q)-c[:, None])
        return (k.sum(-1)+np.nan_to_num(d/(h*.07), nan=.9).clip(0, 3.)).sum(2)
    flip = distance(legs[:, :, ::-1])+.32 < distance(legs)
    legs = np.where(flip[..., None, None, None], legs[:, :, ::-1], legs)
    votes = legs[..., :2, :].transpose(0, 1, 3, 2, 4).reshape(src.n, -1, 4, 3)
    p = votes[..., :2]
    weak = votes[..., 2:] <= .33
    med = np.nanmedian(np.where(weak & ~weak.all(1, keepdims=True), np.nan, p), 1)
    keep = (im.norm(p-med[:, None]) < (.024*h+2.)) & (votes[..., 2] > .36)
    count = keep.sum(1)
    wt = votes[..., 2]*keep
    uv = (p*wt[..., None]).sum(1)/np.maximum(wt.sum(1)[..., None], 1.e-9)
    pos = y['body'][:, 13:17]
    origin = y['joint'][:, 13:17]
    ref = ref.transpose(0, 2, 1, 3).reshape(src.n, 4, 2)
    reliable = ((count >= 4) & (im.norm(uv-ref) < .057*h[:, 0]+3.) &
                ((origin == 0) | (origin == 3)))
    # A coincident ankle cannot be recovered by voting twice on one blob.
    valid = (im.norm(uv[:, 2]-uv[:, 3]) > .039*src.height+3.)
    reliable[:, 2:] &= valid[:, None] & (y['boot'] != 4) & ~y['merged'][:, None]
    reliable[:, 2:] &= (im.norm(uv[:, 2:]-y['motion_center']) < .146*h[:, 0])
    reliable &= (uv >= 1.).all(-1) & (uv < [1919., 1079.]).all(-1)
    pos[reliable, :2] = uv[reliable]
    pos[reliable, 2] = .42
    origin[reliable] = 2
    y.update(chain_recovered=reliable, chain_votes=count.astype('b'), chain_uv=uv.astype('f'))


def ice_features(src, y):
    """Test a temporary zero-height hypothesis for each real image sample.

    A disagreeing ground velocity or a runner much longer on the ice than
    in the image is evidence against flat glide. A turn, pick or grazing
    view must not be rejected by this test.
    """
    scale = src.height[:, None]
    edge = y['motion_blade'].astype(float)
    traced = np.isin(y['motion_origin'], [1, 2]) & ~y['merged'][:, None]
    uv = y['motion_center'].astype(float) + np.array([0., .052])*scale[..., None]
    uv = np.where(traced[..., None], edge.mean(2), uv)
    valid = (y['center_origin'] == 0) & (y['boot'] <= 2) & (y['boot'] > 0)
    valid &= ~y['merged'][:, None] & np.isfinite(uv).all(-1)
    q = src.t.c[src.s]
    xy = np.full_like(uv, np.nan)
    uncertainty = np.full(traced.shape, np.inf)
    length = np.full_like(uncertainty, np.nan)
    for i in np.flatnonzero((traced | valid).any(1)):
        points = np.concatenate([uv[i], uv[i]+[0, 3], edge[i].reshape(4, 2)])
        usable = np.isfinite(points).all(1)
        world = np.full_like(points, np.nan)
        world[usable] = plane_rays(q[i], points[usable], z=0.)
        xy[i] = world[:2]
        uncertainty[i] = im.norm(world[2:4]-world[:2])
        length[i] = im.norm(world[4::2]-world[5::2])
    # Distance from the constant-velocity interpolant over 160 ms.
    err = np.zeros_like(uncertainty)
    reliable = (traced | valid) & (uncertainty < .23) & np.isfinite(xy).all(-1)
    j = np.arange(2, src.n-2)
    j = j[(src.shot[j-2] == src.shot[j+2]) & (y['span'][j-2] == y['span'][j+2])]
    cloud = np.stack([reliable[j+k] for k in (-2, 0, 2)])
    noise = uncertainty[j]+.5*(uncertainty[j-2]+uncertainty[j+2])
    drift = im.norm(xy[j]-.5*(xy[j-2]+xy[j+2]))
    err[j] = np.where(cloud.all(0), np.clip((drift-.063)/(.075+noise), 0., 3.), 0.)
    # Ankle/cuff and blade are independent vertical references. Roll and
    # perspective can easily reverse the vertical order of the two feet.
    ankle = y['body'][:, 15:17, :2].astype(float)
    present = (valid | traced) & np.isfinite(uv).all(-1)
    dy = np.where(present, uv[..., 1], ankle[..., 1]+.105*scale)
    span = np.clip((dy-dy[:, ::-1])/scale, -.5, .5)
    margin = np.where(q[:, 2:3] > 4., .14, .066)
    rel = np.nan_to_num(np.maximum(-span-margin, 0.)*14.)
    # Flat blades have a plausible ground extent. An isolated gradient or
    # non-flat runner is insufficient to force the other skate onto the ice.
    profile = y['profiles']
    signal = np.minimum(abs(profile[..., 0])/9., 1.)*profile[..., 1]
    shorten = np.maximum(0., length-.34)/(.09+uncertainty*2)
    steep = np.where(traced & reliable, np.clip(shorten, 0., 2.), 0.)
    moving = np.isin(y['phase'], ['turn','pivot','spin','grip','landing','takeoff'])[:, None]
    quality = np.where(traced, .52+.48*signal, np.where(valid, .55, .22))
    conflict = (err*.72 + steep*.68)*np.where(moving | y['pick'], .18, 1.)*quality
    # A clear rise and fall between two ground readings is a swing even
    # when the apparent lowest point still belongs to this boot.
    rise = np.zeros_like(err)
    for k in (3, 5):
        j = np.arange(k, src.n-k)
        j = j[(src.shot[j-k] == src.shot[j+k]) & (y['span'][j-k] == y['span'][j+k])]
        delta = dy-dy[:, ::-1]
        peak = (.5*(delta[j-k]+delta[j+k])-delta[j])/scale[j]
        rise[j] = np.maximum(rise[j], np.nan_to_num((peak-.03)*16).clip(0., 2.2))
    y.update(ice_proxy=xy.astype('f'), ray_sigma=uncertainty.astype('f'),
             image_rise=rise.astype('f'), ice_conflict=conflict.astype('f'),
             ice_extent=length.astype('f'), profile_strength=signal.astype('f'))
    return rel+conflict+.85*rise, present


# Anatomical left, right, both, neither. The latter is reserved for reviewed
# flight and knee supports. Relative costs are uncalibrated evidence scores.
STATES = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype='b')


def state_path(cost, penalty):
    """Minimum cost path and forward/backward scores per motion instant."""
    n = len(cost)
    if not np.isfinite(cost.min(1)).all():
        raise ValueError('Conflicting camera or contact readings')
    trans = np.abs(STATES[:, None]-STATES[None]).sum(-1)*penalty[:, None, None]
    seq = im.viterbi(cost, trans, np.arange(n) == 0)
    forward, backward = -cost.copy(), np.zeros_like(cost)
    # Only four states. Reduce in log space for full programmes.
    for i in range(1, n):
        forward[i] += np.logaddexp.reduce(forward[i-1, :, None]-trans[i-1], axis=0)
    for i in range(n-2, -1, -1):
        backward[i] = np.logaddexp.reduce((backward[i+1]-cost[i+1])[None]-trans[i], axis=1)
    val = forward+backward
    score = np.exp(val-logsumexp(val, 1, keepdims=True))
    return seq, score


def decode(y, conflict, present, decisions):
    """Aggregate all sensors before assigning support. Never copy v6 weights."""
    idx = y['motion_index']
    n = int(idx.max()+1)
    cnt = np.bincount(idx)
    if np.any(cnt == 0):
        raise ValueError('Missing motion state')
    hints = y['role_hint'].copy()
    phase = y['phase']
    stance = (hints == 1)
    air = phase == 'flight'
    knee = (phase == 'knee_slide') | y['knee'].any(1)
    hold = y['held']
    # No old height-based labels. Spin, grip and landing intervals carry
    # more support information than generic crossover and transfer spans.
    stable = np.isin(phase, ['single_arc', 'spiral', 'spin', 'grip', 'landing'])
    prior = np.where(stable, 2.55, 1.08)[:, None]
    on = np.where(hints == 0, prior, 0.) + np.minimum(conflict, 6.)
    off = stance*prior
    cost = (STATES[None]*on[:, None]+(1-STATES[None])*off[:, None]).sum(-1)
    cost[:, 2] += np.where((phase == 'double_arc') | stance.all(1), -.52, .82)
    cost[:, 3] += np.where(air | knee, 0., np.inf)
    forbidden = hold | air[:, None]
    required = y['contact'] | hold[:, ::-1]
    cost[((STATES[None]*forbidden[:, None]).any(2) |
          ((1-STATES[None])*required[:, None]).any(2))] = np.inf
    cost[knee, :] = np.where((STATES[None] == y['contact'][knee, None]).all(2), 0., np.inf)
    joint = np.zeros((n, 4))
    np.add.at(joint, idx, cost/cnt[idx, None])
    reviewed = np.zeros(n, bool)
    recorded = np.full((n, 2), -1, 'b')
    primary = np.full(n, '', 'U5')
    reason = np.full(n, '', 'U40')
    for d in decisions:
        at = np.unique(idx[interval(y, d)])
        if np.any(reviewed[at]) or not np.all(np.diff(at) == 1):
            raise ValueError('Overlapping decisions or clock discontinuity')
        code = d['contact']
        target = np.array([{'?':-1, '0':0, '1':1}[v] for v in code])
        if target.shape != (2,) or not np.any(target == 1):
            raise ValueError('Invalid contact decision')
        who = d['load']
        if who not in ('L','R','?','both') or (
                who in ('L','R') and target['LR'.index(who)] != 1) or (
                who == 'both' and not np.all(target == 1)):
            raise ValueError('Load on non-contact')
        mask = ((STATES != target) & (target >= 0)).any(1)
        joint[np.ix_(at, mask)] = np.inf
        recorded[at], primary[at], reason[at], reviewed[at] = target, who, d['action'], True
    penalty = np.zeros(n)
    np.maximum.at(penalty, idx, np.where(stable, 1.65, 1.22))
    gap = np.zeros(n, bool)
    np.logical_or.at(gap, idx, air | knee)
    penalty = np.minimum(penalty[1:], penalty[:-1])
    penalty[gap[1:] | gap[:-1]] = 0.
    seq, scores = state_path(joint, penalty)
    p = scores @ STATES
    contact = np.where(p >= .79, 1, np.where(p <= .21, 0, -1)).astype('b')
    forced = np.zeros(n, bool)
    np.logical_or.at(forced, idx, gap[idx] | hold.any(1))
    # Without visible evidence or an action cue, do not settle a long
    # occlusion from the duration model alone.
    evidence = np.zeros((n, 2), bool)
    np.logical_or.at(evidence, idx, present | (hints != -1))
    missing = ~evidence.copy()
    missing[1:-1] &= (~evidence[:-2] & ~evidence[2:])
    contact[missing & ~forced[:, None]] = -1
    # A likely load on one leg says little about a light touch by the other.
    # In particular the duration prior must not manufacture lifts.
    lift_signal = np.zeros_like(contact, bool)
    np.logical_or.at(lift_signal, idx, (hints == 0) | (conflict > .55))
    contact[(contact == 0) & ~lift_signal] = -1
    # Reject unconfirmed one-tick changes inside a continuous run.
    isolated = (contact[:-2] == contact[2:]) & (contact[1:-1] != contact[2:])
    contact[1:-1][isolated & ~gap[1:-1, None]] = -1
    contact[reviewed] = recorded[reviewed]
    contact[forced] = STATES[seq[forced]]
    contact[idx[knee]] = np.where(y['contact'][knee], 1, -1)
    for i in np.flatnonzero(~reviewed):
        l, r = contact[i]
        primary[i] = ('none' if gap[i] else 'both' if l == r == 1 else
                      'L' if l == 1 else 'R' if r == 1 else '?')
    y.update(prior_role=hints, role_hint=contact[idx], load_side=primary[idx],
             contact_score=p[idx].astype('f'), contact_path=STATES[seq[idx]],
             reviewed_contact=reviewed[idx], contact_note=reason[idx])
    change = np.any(y['role_hint'][1:] != y['role_hint'][:-1], 1)
    y['phase_break'][1:] |= change | (reason[idx[1:]] != reason[idx[:-1]])
    return contact, primary, reviewed


def set_flights(y, events):
    """The brackets are last touch / first clear and last clear / first touch."""
    airborne = np.zeros(len(y['pts']), bool)
    bracket = np.zeros_like(airborne)
    for seg in events['flights']:
        a, b = seg['takeoff_pts']
        c, d = seg['landing_pts']
        ix = np.searchsorted(y['pts'], [a, b, c, d])
        np.testing.assert_array_equal(y['pts'][ix], [a, b, c, d])
        if not (a < b <= c < d and ix[1]-ix[0] == ix[3]-ix[2] == 1):
            raise ValueError('Unresolved flight bracket')
        airborne[ix[1]:ix[2]+1] = True
        bracket[ix[1:3]] = True
        for i, foot in zip(ix[[0, 3]], (seg['takeoff_foot'], seg['landing_foot'])):
            y['role_hint'][i] = [int(s == foot) for s in 'LR']
    if np.any((y['phase']=='flight') & ~airborne):
        raise ValueError('Unmatched flight label')
    y['phase'][airborne] = 'flight'
    y['phase_cn'][airborne] = '腾空'
    y['role_hint'][airborne] = 0
    y['pick'][airborne] = False
    y['flight_bracket'] = bracket


def export(src, y, dst, review):
    # Keep PTS order in the image table. The motion table is strictly unique,
    # including intervals that have simultaneous cameras.
    ii = y['motion_index']
    state, first, count = np.unique(ii, return_index=True, return_counts=True)
    for key in ('motion_ns','role_hint','load_side','contact_path','contact_score'):
        np.testing.assert_array_equal(y[key][first][ii], y[key])
    np.testing.assert_array_equal(state, np.arange(len(state)))
    np.testing.assert_array_equal(src.t.motion_axis().time_ns, y['motion_ns'][first])
    np.testing.assert_array_equal(y['body'][:, :13], src.saved('tracks')['body'][:, :13])
    if np.any(y['role_hint'][y['held']] != 0) or np.any(y['role_hint'][y['phase']=='flight'] != 0):
        raise ValueError('Ground on held or airborne skate')
    def item(i):
        return dict(frame=int(src.frame[i]), pts=int(src.pts[i]), shot=src.shot[i],
                    state=int(ii[i]), motion_ns=int(y['motion_ns'][i]), phase=y['phase'][i],
                    decision=y['contact_note'][i], load=y['load_side'][i],
                    left=int(y['role_hint'][i, 0]), right=int(y['role_hint'][i, 1]),
                    source=y['decision_source'][i])
    csv_write(review/'states.csv', [dict(**item(i), views=int(k)) for i,k in zip(first,count)])
    rows = []
    for i,g in np.ndindex(len(ii), 2):
        rows.append(dict(**item(i), foot='LR'[g], prior=int(y['prior_role'][i,g]),
                         prior_image=int(y['a2_role'][i,g]), score=round(float(y['contact_score'][i,g]), 4),
                         visibility=y['boot_codes'][y['boot'][i,g]],
                         blade=y['origin_codes'][y['motion_origin'][i,g]],
                         order_decision=int(y['order_decision'][i,g]),
                         ordered=int(y['motion_ordered'][i,g]),
                         point_review=int(y['partial_runner'][i,g]),
                         stale_point=int(y['retired_point'][i,g]),
                         contact=int(y['role_hint'][i,g]), mode=y['contact_kind'][i,g],
                         ankle_votes=int(y['chain_votes'][i,2+g]),
                         ankle_recovered=int(y['chain_recovered'][i,2+g]),
                         knee_recovered=int(y['chain_recovered'][i,g]),
                         ground_conflict=round(float(y['ice_conflict'][i,g]), 3),
                         image_rise=round(float(y['image_rise'][i,g]), 3),
                         ridge=round(float(y['profile_strength'][i,g]), 3),
                         uncertain_edge=int(y['profile_alert'][i,g])))
    csv_write(review/'feet.csv', rows)
    # Compact action runs. Crossing a camera cut only changes the image source.
    breaks = np.r_[True, (src.shot[1:] != src.shot[:-1])]
    for key in ('contact_note', 'phase', 'load_side','decision_source'):
        breaks[1:] |= y[key][1:] != y[key][:-1]
    breaks[1:] |= np.any(y['role_hint'][1:] != y['role_hint'][:-1], 1)
    at = np.flatnonzero(breaks)
    runs = [dict(**item(i), end_frame=int(src.frame[k]), end_pts=int(src.pts[k]), count=int(k-i+1))
            for i,k in zip(at, np.r_[at[1:],len(ii)]-1)]
    csv_write(review/'runs.csv', runs)
    csv_write(review/'unresolved.csv', [r for r in runs if r['load']=='?'] or
              [dict(load='no unresolved states')])
    scores = dict(zip(*np.unique(y['load_side'][first], return_counts=True)))
    audit = dict(views=len(ii), states=len(state), simultaneous=int((count>1).sum()),
                 orders={str(k):int(np.sum(y['order_decision']==k)) for k in [1,2,3]},
                 retired_points=int(y['retired_point'].sum()),
                 partial_runner=int(y['partial_runner'].sum()),
                 load={str(k):int(v) for k,v in scores.items()},
                 unknown_load=int((y['load_side'][first]=='?').sum()),
                 uncertain_second=int(((y['role_hint'][first]==-1).any(1) &
                    np.isin(y['load_side'][first], ['L','R'])).sum()),
                 manual=int(y['reviewed_contact'][first].sum()),
                 flight=int((y['phase'][first]=='flight').sum()),
                 flight_bounds=int(y['flight_bracket'][first].sum()),
                 grip=int(y['held'][first].any(1).sum()),
                 knee=int((y['phase'][first]=='knee_slide').sum()),
                 recovered_joint=y['chain_recovered'].sum(0).tolist(),
                 scanlines=len(y['scans']), alert=int(y['profile_alert'].sum()),
                 profile_checks=int(np.isin(y['motion_origin'], [1,2]).sum()),
                 changes_from_a2=int((y['a2_role'][first]!=y['role_hint'][first]).any(1).sum()),
                 runs=len(at), whole_body_solution_used=False)
    write(review/'audit.json', audit)
    for file in ('layout.npz','evidence.npz'):
        link_or_copy(src.out/file, dst.out/file, replace=True, verify=True)
    dst.save('tracks', **{k:v for k,v in y.items() if k not in src.stamps})
    return audit


def review_points(y, readings):
    """Use a bounded image location for an end-on skate. Keep A2 intact."""
    rad = y['point_radius']
    y['partial_runner'] = np.zeros_like(rad, bool)
    y['a2_motion_origin'] = y['motion_origin'].copy()
    for row in readings:
        i, = interval(y,row)
        g = 'LR'.index(row['foot'])
        point = np.asarray(row['xy'],float)
        radius = float(row['radius'])
        if (y['motion_origin'][i,g] not in (0,2) or y['merged'][i] or
                y['read_radius'][i,g] or not (0 < radius <= 20) or
                point.shape != (2,) or not ((point>=0) & (point<[1920,1080])).all()):
            raise ValueError('Review ambiguous runner measurement')
        y['partial_runner'][i,g] = True
        y['read_point'][i,g] = y['support_point'][i,g] = point
        y['read_radius'][i,g] = rad[i,g] = radius
        y['motion_origin'][i,g] = 0
        y['motion_blade'][i,g] = np.nan
        y['motion_ordered'][i,g] = False


def retire_inferred_points(y):
    """A propagated centre is conditional on the support used to make it."""
    stale = (y['role_hint']!=1) & (y['point_radius']>0) & (y['read_radius']==0)
    y['retired_point'] = stale
    y['point_radius'][stale] = 0
    y['support_point'][stale] = np.nan


def apply_plan(src, y, plan, profiles, detector, events):
    y.update(a2_role=y['role_hint'].copy(), a2_phase=y['phase'].copy())
    for k in ('profiles','border','scans'):
        y[k] = profiles[k]
    refine_chain(src, detector, y)
    split_outlines(y, plan.get('overlap', []))
    set_flights(y, events)
    for turn in plan.get('turns', []):
        ids = interval(y,turn)
        if not np.isin(y['phase'][ids],['push','transfer','crossover','steps','turn','double_arc']).all():
            raise ValueError('Unexpected action under reviewed turn')
        y['phase'][ids] = 'turn'
        y['phase_cn'][ids] = '快速转体'
    review_points(y,plan.get('points',[]))
    conflict, present = ice_features(src, y)
    decode(y, conflict, present, plan['decisions'])
    retire_inferred_points(y)
    contact = y['role_hint']
    uncertain = np.isin(y['motion_origin'],[1,2]) & (
        (y['profile_strength'] < .20) | (y['profiles'][...,3] > 1.4) |
        (np.abs(y['profiles'][...,2]) > .0075*src.height[:,None]))
    y['profile_alert'] = uncertain
    y['decision_source'] = np.select(
        [y['reviewed_contact'], y['phase']=='flight', y['held'].any(1),
         y['phase']=='knee_slide', y['load_side']=='?'],
        ['review','air','grasp','knee','unclear'], default='sequence')
    pivot = np.isin(y['phase'], ['pivot','turn','spin','grip'])[:,None]
    y['contact_kind'] = np.select(
        [y['held'], y['knee'], y['phase'][:,None]=='flight', contact<0, contact==0,
         y['pick'], pivot], ['held','knee','air','unclear','free','pick_possible','turn'],
        default='glide')
    y['phase_break'][1:] |= (y['phase'][1:] != y['phase'][:-1])
    # Tangents produced under a superseded stance cannot be motion evidence.
    stale_arc = np.isin(y['motion_origin'], [5,8]) & (contact!=1)
    y['motion_origin'][stale_arc] = 0
    y['motion_blade'][stale_arc] = np.nan
    y['motion_ordered'][stale_arc] = False
    resolve_order(y,plan.get('direction',[]))
    return y


def resolve_order(y, decisions):
    """Keep both steel locations when the image cannot determine the toe."""
    y['a2_ordered'] = y['motion_ordered'].copy()
    y['order_decision'] = np.zeros_like(y['motion_origin'])
    unclear = (y['direction_score']<.30) & ~y['manual_check'] & y['motion_ordered']
    y['motion_ordered'][unclear] = False
    y['order_decision'][unclear] = 1
    for row in decisions:
        ids = interval(y,row)
        g = 'LR'.index(row['foot'])
        if row['mode']=='unresolved':
            y['motion_ordered'][ids,g] = False
            y['order_decision'][ids,g] = 2
        elif row['mode']=='toe_left':
            if not np.isin(y['motion_origin'][ids,g],[1,2]).all():
                raise ValueError('Check visible span before ordering endpoints')
            line = y['motion_blade'][ids,g]
            swap = line[:,1,0] > line[:,0,0]
            y['motion_blade'][ids[swap],g] = line[swap,::-1]
            y['motion_ordered'][ids,g] = True
            y['order_decision'][ids,g] = 3
        else:
            raise ValueError('Unknown endpoint evidence')


def split_outlines(y, overlap):
    """Discard shared boundary pixels, then add only the visible far edge.

    Do not close the truncated contour or invent a centroid for a partly
    hidden boot. The original polygons remain in the sealed input layer.
    """
    y['a2_boot'] = y['boot'].copy()
    y['exterior'] = np.full((*y['boot'].shape,3), np.nan, 'f')
    if not overlap:
        return
    pieces = np.split(y['outline'], y['counts'].ravel().cumsum()[:-1])
    for rec in overlap:
        i, = interval(y, rec)
        g = 'LR'.index(rec['back'])
        edge = y['scans']
        keep = (edge[:, 0]==i) & (edge[:, 1]==g)
        if not keep.any():
            raise ValueError('Occluded foot has no observed boundary')
        y['exterior'][i,g] = rec['exterior']
        if 'shared_box' not in rec:
            continue
        x0,v0,x1,v1 = rec['shared_box']
        k = 2*i+1-g
        pts = pieces[k]
        shared = ((pts[:,0]>=x0)&(pts[:,0]<=x1)&(pts[:,1]>=v0)&(pts[:,1]<=v1))
        if not shared.any() or shared.all() or y['boot'][i,g] != 3:
            raise ValueError('Review ownership of merged contour')
        # Break at a discarded sample so no segment runs across the gap.
        start = np.flatnonzero(shared)[0]
        order = np.roll(np.arange(len(pts)), -start)
        idx = order[~shared[order]]
        if not np.all((np.diff(idx)%len(pts)) == 1):
            raise ValueError('Need individual open boundaries')
        pieces[k] = pts[idx]
        pieces[2*i+g] = edge[keep][:,[3,2]].astype(pts.dtype)
        y['boot'][i] = 2
    y['outline'] = np.concatenate(pieces)
    y['counts'][:] = np.array([len(row) for row in pieces]).reshape(y['counts'].shape)


def run(binding, *, measure_again=False, film=False):
    folder = binding.resolve().parent
    plan = read(binding)
    data = AssetStore(Path.cwd()).data
    prog = data/folder.relative_to(Path.cwd())
    base = read(verified(folder/plan['baseline'], plan['baseline_sha256']))
    original = base['baseline']
    det = read(verified(folder/original['path'], original['sha256']))
    camera = verified(folder/base['camera'], base['camera_binding_sha256'])
    events = read(verified(folder/plan['actions'], plan['actions_sha256']))
    for key in ('programme_id', 'camera_sha256', 'source_sha256'):
        if not (events[key] == base[key] == plan[key] == det[key]):
            raise ValueError('Mismatched ' + key)
    obs = prog/plan['pose_input']
    src = im.Source(camera, obs, data/base['data_relative'])
    if src.rec['sha256'] != base['camera_sha256']:
        raise ValueError('Stale camera')
    detector = im.Source(camera, obs, data/det['data_relative'])
    dst = im.Source(camera, obs, prog/plan['work'])
    review = prog/plan['review']
    review.mkdir(parents=True, exist_ok=True)
    output = folder/plan['file']
    if dst.out.resolve() in (src.out.resolve(),detector.out.resolve()) or output.resolve() in (
            (folder/plan['baseline']).resolve(), (folder/original['path']).resolve(), binding.resolve()):
        raise ValueError('Refusing to overwrite baseline')
    verified(src.out/'tracks.npz', base['sha256'])
    y = src.saved('tracks')
    profiles = dst.out/'profiles.npz'
    if measure_again or not profiles.exists():
        verified(src.video, plan['source_sha256'])
        measure(src, y, plan, dst.out)
    local = dst.saved('profiles')
    if local['edge_plan'] != json.dumps(plan['edges']) or local['tracks'] != plan['baseline_sha256']:
        raise ValueError('Re-measure changed input')
    apply_plan(src, y, plan, local, detector, events)
    y['contact_review_sha256'] = im.digest(binding)
    audit = export(src, y, dst, review)
    print(audit, flush=True)
    reg = {k:base[k] for k in ('schema','event_id','programme_id','source','source_sha256',
          'camera','camera_sha256','camera_binding_sha256','time_base','frame_range','pts_range',
          'presentations','exposures','motion_states','motion_rate','delay_ms','coordinates')}
    reg.update(stage='A3',status='lower_body_contact_review',holdout=0, use_fitted_3d=False,
               baseline=dict(path=plan['baseline'],sha256=plan['baseline_sha256']),
               plan=dict(path=binding.name,sha256=im.digest(binding)), module=im.digest(Path(__file__)),
               profiles=im.digest(profiles), detector=im.digest(detector.out/'detector.npz'),
               data_relative=dst.out.relative_to(data).as_posix(), file='tracks.npz',
               sha256=im.digest(dst.out/'tracks.npz'), review_relative=review.relative_to(data).as_posix(),
               audit=audit, contact_codes={'1':'contact','0':'clear','-1':'unresolved'},
               load_codes={'L':'left','R':'right','both':'two contacts, split unknown',
                           'none':'flight or knee','?':'undetermined'})
    write(output, reg)
    if film:
        im.film(dst, review, plan['name'], data/plan['audio'])
        im.validate_film(dst, review, plan['name'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--measure', action='store_true')
    parser.add_argument('--film', action='store_true')
    args = parser.parse_args()
    run(args.plan, measure_again=args.measure, film=args.film)
