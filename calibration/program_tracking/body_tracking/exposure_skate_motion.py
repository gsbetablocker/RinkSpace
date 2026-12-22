"""Action-conditioned 2D skate observations on the original exposure clock.

Only image measurements may produce a measured segment. Predictions are separate
arrays, with explicit origins and uncertainty. No fitted body parameters enter.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve_banded
from rinkspace.rink_optics import plane_rays, project_optical
from rinkspace.ptz_storage import link_or_copy
from . import exposure_image_tracks as im
from .exposure_image_tracks import digest, norm, runs

# Names also describe the extra columns in the diagnostic export.
PROFILE = ('relief', 'coverage', 'inside', 'stripe', 'end_response', 'normal_shift',
           'neighbor', 'polarity', 'end_contrast', 'valid', 'rim_drop', 'rival')


def source_pair(args, dst):
    base = im.Source(args.camera, args.obs, args.baseline)
    if base.out.resolve() == dst.out.resolve():
        raise ValueError('The first pass is read only')
    stamp = json.loads(args.motion_plan.read_text('utf-8-sig')) if args.motion_plan.is_file() else None
    if stamp is not None:
        if (stamp['source_sha256'] != base.rec['source_sha256'] or
                stamp['camera_sha256'] != base.rec['sha256'] or
                stamp['events_sha256'] != digest(args.events) or
                stamp['tracks_sha256'] != digest(base.out/'tracks.npz')):
            raise ValueError('Action/source mismatch')
    return base, stamp


def profiles(grey, heat, axes, center, other, h):
    """Sample both flanks and both ends of each finite candidate, in native pixels.

    The inward direction points at the white boot. A dark sole with no outside
    separation and a bright mirror on the ice are competing edges. Retain their
    scores even when neither is good enough to use.
    """
    v = axes[:, 1]-axes[:, 0]
    length = norm(v)
    u = v/np.maximum(1., length[:, None])
    mid = axes.mean(1)
    normal = np.stack([-u[:, 1], u[:, 0]], 1)
    normal *= np.where(((center-mid)*normal).sum(1)>0, -1., 1.)[:, None]
    width = np.clip(h*.005, 1.4, 4.)
    steps = np.linspace(-3.8, 3.8, 39, dtype='f')*width
    sample = np.linspace(-.18, 1.18, 35, dtype='f')
    spine = axes[:, :1] + v[:, None]*sample[None, :, None]
    grid = spine[:, None]+normal[:, None, None]*steps[None, :, None, None]
    coords = grid.reshape(-1, len(sample), 2).astype('f')
    def field(channel):
        return im.sample(heat[channel], (coords-.5)*.5).reshape(grid.shape[:-1])
    raw = im.sample(grey, coords).reshape(grid.shape[:-1]).astype('f')
    # A ridge must be distinct on *both* flanks. A single transition is
    # common at the sole. Ignore single-post reflections and isolated marks.
    lo, middle, hi = raw[:, :-12], raw[:, 6:-6], raw[:, 12:]
    left, right = lo-middle, hi-middle
    ridge = np.minimum(left, right)*.72 + (left+right)*.14
    bright = np.minimum(-left, -right)*.72-(left+right)*.14
    strip = slice(6, -6)
    def trim(arr):
        return np.sort(arr[:, :, strip], axis=-1)[:, :, 4:-4].mean(-1)
    dark, light = trim(ridge), trim(bright)
    sign = light*.75 > dark
    strength = np.where(sign, light*.75, dark)
    response = np.where(sign[:, :, None], bright, ridge)
    coverage = (response[:, :, strip] > 3.5).mean(2)
    stripe = field(5)[:, 6:-6, strip].mean(2)
    # Channel 0 includes the steel. A fall *outside* the runner is useful,
    # a high foreground value *on* a true blade is entirely normal.
    fg = field(0)[:, :, strip].mean(2)
    inside = fg[:, 6:-6]
    rim = fg[:, :-12] - fg[:, 12:]
    other_mask = norm(grid[:, 6:-6, strip]-other) + .015*h < norm(grid[:, 6:-6, strip]-center)
    neighbor = other_mask.mean(2)*(norm(center-other)<.29*h)
    shift = steps[6:-6]
    # A broad white region at both sides of a proposed end is a weak cue.
    ends = np.stack([field(3)[:, 6:-6, 3:8].max(-1),
                     field(4)[:, 6:-6, -8:-3].max(-1)], -1).min(-1)
    clr = np.stack([np.maximum(response[:, :, :4], 0).mean(-1),
                    np.maximum(response[:, :, -4:], 0).mean(-1)], -1).mean(-1)
    contrast = strength-clr
    cost = (np.minimum(strength, 24)*.62 + 5*coverage + 10*stripe +
            1.8*ends + 3*inside + 3*rim - 8*neighbor - 2.1*np.abs(shift/width)
            + np.clip(contrast, -8, 8)*.22)
    ids = np.arange(len(axes)), cost.argmax(1)
    inside_patch = (axes.min((1, 2))>2) & (axes.max((1, 2))<189) & (length>5)
    off = shift[ids[1]]
    other_edge = np.abs(shift-off[:, None]) > 1.45*width
    rival = np.max(np.where(other_edge, cost, -100), axis=1) - cost[ids]
    info = np.column_stack([strength[ids], coverage[ids], inside[ids], stripe[ids],
                            ends[ids], off, neighbor[ids], sign[ids], contrast[ids], inside_patch,
                            rim[ids], rival])
    aligned = axes+off[:, None, None]*normal[:, None]
    # Search *along* the finite runner too. Tangential error is invisible
    # to a distance to an infinite line. A free end should exhibit a drop
    # in both the ridge and the runner response on its outer side.
    extent = np.arange(-23.,24.,dtype='f')
    line = aligned[:, :, None]+extent[None,None,:,None]*u[:,None,None]
    extended = aligned.copy()
    for g in (0,1):
        e = line[:,g]
        ends = im.sample(heat[g+3],(e-.5)*.5)
        runner = im.sample(heat[5],(e-.5)*.5)
        t = normal[:,None]*width
        y = im.sample(grey,e).astype(float)
        d = np.where(sign[ids],-1.,1.)[:,None]
        depth = np.minimum((im.sample(grey,e+t)-y)*d,(im.sample(grey,e-t)-y)*d)
        evidence = np.clip(depth/16.,-.3,1.) + 1.6*runner
        # Require support for several pixels at either side of each endpoint.
        sm = cv2.blur(evidence,(5,1))
        drop = (sm[:,8:]-sm[:,:-8])*(1-2*g)
        along = extent[4:-4]
        objective = (drop+2.4*ends[:,4:-4]-.4*(along[None]/(.019*h+1))**2)
        objective[np.abs(along)[None,:] > np.minimum(length[:,None]*.36,.04*h)] = -np.inf
        best = objective.argmax(1)
        move = np.where(objective[ids[0],best] > objective[:,len(along)//2]+.32,along[best],0.)
        extended[:,g] += move[:,None]*u
    return aligned, info, extended


def measure(base, dst):
    """Compare direct, local, extended and original segments before doing any inference."""
    tr, ob, data, alt = (base.saved(k) for k in ('tracks','evidence','layout','extent'))
    z = np.stack([tr['blade'], ob['blade'], alt['cloud'], data['reads']], 2)
    reverse = (norm(z-z[:, :, :1]).sum(-1) >
               norm(z[..., ::-1, :]-z[:, :, :1]).sum(-1))
    reverse[:, :, 3] = False
    z[reverse] = z[reverse][:, ::-1]
    valid = np.isfinite(z).all((-1, -2))
    out = np.full_like(z, np.nan, dtype='f')
    shifted = out.copy()
    meta = np.zeros((*z.shape[:3], len(PROFILE)), 'f')
    count = 0
    for block, start in im.detail_blocks(base):
        assert start == count
        for j, grey in enumerate(block['grey']):
            i = start+j
            for g in (0, 1):
                ok = valid[i, g]
                if not ok.any():
                    continue
                origin = data['origin'][i, g]
                heat = block['heat'][j, g].astype('f')/255.
                zz, info, along = profiles(grey[g], heat, z[i, g, ok]-origin,
                                    ob['center'][i, g]-origin, ob['center'][i, 1-g]-origin, base.height[i])
                out[i, g, ok] = zz+origin
                shifted[i, g, ok] = along+origin
                meta[i, g, ok] = info
        count += len(block['grey'])
    if count != base.n:
        raise ValueError('Incomplete source patches')
    dst.save('material', candidates=out, extended=shifted, score=meta, fields=PROFILE,
             parent=digest(base.out/'tracks.npz'), evidence=digest(base.out/'evidence.npz'))
    print('Profiles', count, valid.sum())


# Only the long quiet arcs use the planar tangent. Even on double support
# the left and right runners may be at different depths and have different yaw.
PHASE_NAMES = {
    'opening':'开场', 'finish':'收势', 'single_arc':'单足弧线', 'double_arc':'双足弧线',
    'transfer':'换重心', 'push':'蹬冰', 'crossover':'交叉步', 'turn':'快速转体', 'pivot':'转向',
    'spiral':'单足展姿', 'spin':'旋转', 'grip':'抓刀旋转', 'steps':'步法衔接',
    'takeoff':'起跳准备', 'flight':'腾空', 'landing':'落冰', 'knee_slide':'膝滑', 'rise':'起身'}
ORIGIN = ('none', 'direct', 'weak_image', 'bidirectional_flow', 'bracket',
          'arc_tangent', 'hand_relative', 'same_phase', 'paired_arc')
REASON = ('profile', 'shared', 'endpoint_conflict', 'flow', 'leg_conflict',
          'manual_review', 'short_projection', 'edge_competition', 'reacquired',
          'hidden', 'hand_conflict', 'neighbor_conflict')


def phases(src, events, plan, prior):
    """Source labels are interval hints, not inferred from the existing 3D fit."""
    np.testing.assert_array_equal(src.t.time_base, plan['time_base'])
    n = src.n
    phase = np.full(n, '', 'U12')
    span = np.full(n, -1, 'i')
    role = prior['stance_hint'].astype('b')*2-1
    knee = np.zeros_like(role, bool)
    contact, pick = knee.copy(), knee.copy()
    for j,row in enumerate(plan['segments']):
        a,b = row['frame_range']
        where = np.searchsorted(src.t.frame,[a,b])
        np.testing.assert_array_equal(src.t.frame[where], [a,b])
        np.testing.assert_array_equal(src.t.pts[where], row['pts_range'])
        mask = (src.frame>=a)&(src.frame<=b)
        if np.any(span[mask]>=0) or row['phase'] not in PHASE_NAMES:
            raise ValueError('bad action interval')
        phase[mask] = row['phase']
        span[mask] = j
        feet = row['support']
        if feet == '?':
            role[mask] = -1
        elif feet != '-':
            role[mask] = [1 if g in feet else 0 for g in 'LR']
    if np.any(span<0):
        raise ValueError('action gap')
    def interval(r):
        a,b = r['frame_range']
        return (src.frame>=a)&(src.frame<=b)
    for r in events.get('stance_review', []):
        g = 'LR'.index(r['support'])
        role[interval(r)] = [1-g, g]
    for r in events.get('blade_modes', []):
        g = 'LR'.index(r['side'])
        pick[interval(r),g] = r['mode']=='allow_pick'
    for r in events.get('ice_contacts', []):
        if r['part'] in ('knee','blade'):
            out = knee if r['part']=='knee' else contact
            out[interval(r),'LR'.index(r['side'])] = True
    kneeling = (phase=='knee_slide') | knee.any(1)
    role[kneeling] = np.where(contact[kneeling],1,-1)
    for r in events.get('flights', []):
        for key,label in [('takeoff','takeoff'), ('landing','landing')]:
            a,b = r[key+'_pts']
            m = (src.pts>=a)&(src.pts<=b)
            phase[m] = label
            role[m] = -1
            if key=='landing':
                role[m,'LR'.index(r['landing_foot'])] = 1
    role[prior['spin'].any(1)] = prior['spin'][prior['spin'].any(1)]
    phase[prior['spin'].any(1)] = 'spin'
    phase[prior['grip'].any(1)] = 'grip'
    role[prior['grip']] = 0
    phase[prior['flight']] = 'flight'
    role[prior['flight']] = 0
    pick[prior['flight']] = False
    # Avoid smoothing through any shot, change of load or action boundary.
    border = src.cut.copy()
    border[1:] |= ((span[1:]!=span[:-1])|(phase[1:]!=phase[:-1])|
                   (role[1:]!=role[:-1]).any(1)|(pick[1:]!=pick[:-1]).any(1))
    merged = np.zeros(n,bool)
    for r in plan.get('merged',[]):
        merged[interval(r)] = True
    border[1:] |= merged[1:]!=merged[:-1]
    rim = np.full((n,2),np.nan,'f')
    for row in plan.get('rim_guides',[]):
        i,g = np.searchsorted(src.frame,row['frame']),'LR'.index(row['side'])
        if src.frame[i]!=row['frame'] or src.pts[i]!=row['pts'] or role[i,g]!=1:
            raise ValueError('invalid rim reference')
        rim[i,g] = row['rim_y']
    return dict(phase=phase, span=span, phase_break=border, knee=knee, contact=contact, merged=merged,
                rim_guide=rim,
                pick=pick, role_hint=role, held=prior['grip'])


def smooth_path(y, w, scale, stiffness):
    """Robust constant-velocity residual, not a constant heading or speed."""
    y = np.nan_to_num(y)
    m = len(y)
    weights = w.copy()
    for _ in range(4):
        band = np.zeros((5,m))
        band[2] = weights+1e-10
        for i,u in enumerate((1.,-2.,1.)):
            for j,v in enumerate((1.,-2.,1.)):
                band[2+i-j,j:j+m-2] += stiffness*u*v
        est = solve_banded((2,2),band,weights[:,None]*y)
        weights = w / np.sqrt(1+(norm(y-est)/scale)**2)
    return est


def planar_arcs(src, tr, act):
    """Local ice-plane proxy for loaded feet only. No pose or path feedback.

    Fit the direction over a short continuous arc in rink coordinates. At
    grazing views depth is ill-conditioned: use image observations only.
    Short projections can locate the foot without identifying the toe end.
    """
    proxy = np.full_like(tr['blade'], np.nan)
    blade, center, status = tr['blade'], tr['center'], tr['steel']
    h = src.height
    q = src.t.c[src.s]
    offsets = np.r_[0,tr['counts'].ravel().cumsum()]
    direct = np.isin(status,[1,4])
    ready = np.isin(tr['boot'],[1,2])
    curve = np.isin(act['phase'],['single_arc','double_arc','spiral']) & ~act['merged']
    for g in (0,1):
        active = curve & (act['role_hint'][:,g]==1) & ~act['pick'][:,g]
        for a,b in runs(active,act['phase_break']):
            if b-a<5:
                continue
            local = act['rim_guide'][a:b+1,g]
            ids = np.flatnonzero(np.isfinite(local))
            xy = np.full((b-a+1,2), np.nan)
            w = np.zeros(len(xy))
            for k,i in enumerate(range(a,b+1)):
                if not ready[i,g]:
                    continue
                uv = center[i,g] + [0., .0465*h[i]]
                if status[i,g] and norm(uv-blade[i,g].mean(0)) < .058*h[i]:
                    t = .93 if direct[i,g] else .46
                    uv = (1-t)*uv + t*blade[i,g].mean(0)
                guided = False
                if not direct[i,g]:
                    if len(ids)>1 and ids[0]<=k<=ids[-1] and np.min(abs(ids-k))<=2:
                        # Constrain only the ordinate, not the length or yaw.
                        uv[1] = np.interp(k,ids,local[ids])
                        guided = True
                    else:
                        j = 2*i+g
                        rim = tr['outline'][offsets[j]:offsets[j+1]]
                        if len(rim)>=8:
                            foot = np.percentile(rim[:,1],95)-.008*h[i]
                            gap = foot-uv[1]
                            if -.016*h[i] < gap < .036*h[i]:
                                uv[1] += .60*gap
                # Propagate three pixels of image error into the depth estimate.
                pos = plane_rays(q[i],uv+np.array([[0.,0.],[0.,3.]]),z=0.)[:,:2]
                if not np.isfinite(pos).all():
                    continue
                err = norm(pos[0]-pos[1])
                if err>.38:
                    continue
                xy[k] = pos[0]
                w[k] = (1. if direct[i,g] or guided else .38) / (1+(err/.14)**2)
            if (w>0).sum()<5:
                continue
            path = smooth_path(xy,w,.10,1.6 if len(ids) else 5.)
            speed = np.gradient(path,axis=0)
            for k,i in enumerate(range(a,b+1)):
                if norm(speed[k])<.053 or not ready[i,g] or not w[k]:
                    continue
                if norm(path[k]-xy[k])>.33 or (w[max(0,k-4):k+5]>0).sum()<4:
                    continue
                tangent = speed[k]/norm(speed[k])
                p = project_optical(q[i],path[k]+np.outer([-.122,.122],tangent),z=0.)
                if np.isfinite(p).all() and norm(p.mean(0)-center[i,g])<.094*h[i]:
                    proxy[i,g] = p
    return proxy


def finite(z):
    return np.isfinite(z).all((-1,-2))


def delta(a,b):
    return norm(a-b).max(-1)


def apply_checks(src,tr,plan,marks):
    """Retain superseded measurements in the bound parent, never overwrite them."""
    checks = np.zeros_like(tr['steel'], bool)
    sigma = np.full(checks.shape, np.nan,'f')
    for row in plan['checks']:
        i = int(np.searchsorted(src.frame,row['exposure']))
        r = int(np.searchsorted(src.t.frame,row['frame']))
        g = 'LR'.index(row['side'])
        if (src.t.frame[r]!=row['frame'] or src.t.pts[r]!=row['pts'] or
                src.t.exposure_frame[r]!=src.frame[i] or checks[i,g]):
            raise ValueError('check/exposure mismatch')
        checks[i,g] = True
        marks[i,g,5] = True
        mode = row['action']
        if mode=='hidden':
            tr['flags'][i,g] = mode
            tr['steel'][i,g] = 0
            tr['boot'][i,g] = 3
            tr['center'][i,g] = tr['blade'][i,g] = np.nan
            tr['direction_ambiguous'][i,g] = False
            if tr['joint'][i,15+g]!=4:
                tr['joint'][i,15+g] = 0
                tr['body'][i,15+g,:2] = np.nan
                tr['body'][i,15+g,2] = 0
        elif mode=='overlap':
            if tr['steel'][i,g]:
                tr['steel'][i,g] = 2
            tr['flags'][i,g] = 'partial'
            marks[i,g,1] = True
        else:
            if mode not in ('visible','partial') or tr['boot'][i,g] not in (1,2):
                raise ValueError('not a detected boot')
            z = np.asarray(row['uv'],float)
            tr['review'][i,g] = z
            tr['blade'][i,g] = z
            tr['steel'][i,g] = 4 if mode=='visible' else 2
            tr['flags'][i,g] = 'review' if mode=='visible' else 'partial'
            tr['direction_ambiguous'][i,g] = False
            sigma[i,g] = float(row['sigma_px'])
    tr['read_point'] = np.full_like(tr['center'],np.nan)
    tr['read_radius'] = np.zeros_like(sigma)
    tr['anatomy_adjusted'] = np.zeros_like(checks)
    for r in plan.get('anatomy',[]):
        i,g = np.searchsorted(src.frame,r['frame']),'LR'.index(r['side'])
        if src.frame[i]!=r['frame'] or src.pts[i]!=r['pts'] or checks[i,g]:
            raise ValueError('invalid anatomical review')
        marks[i,g,5] = True
        tr['anatomy_adjusted'][i,g] = True
        for key,uv in r['joints'].items():
            k = int(key)
            tr['body'][i,k] = [*(uv or [np.nan,np.nan]),0]
            tr['joint'][i,k] = (3 if key in r.get('estimated',[]) else 4) if uv else 0
        center = r['center']
        if center is None:
            continue
        checks[i,g] = True
        hidden = center=='hidden'
        tr['flags'][i,g] = 'hidden' if hidden else 'partial'
        tr['boot'][i,g] = 3 if hidden else 2
        tr['center'][i,g] = np.nan if hidden else center
        if hidden:
            tr['joint'][i,15+g] = 0
            tr['body'][i,15+g] = [np.nan,np.nan,0]
        tr['steel'][i,g] = 0
        tr['blade'][i,g] = np.nan
        tr['direction_ambiguous'][i,g] = False
    for r in plan.get('points',[]):
        i,g = np.searchsorted(src.frame,r['frame']),'LR'.index(r['side'])
        if src.frame[i]!=r['frame'] or src.pts[i]!=r['pts'] or checks[i,g]:
            raise ValueError('invalid point check')
        checks[i,g] = marks[i,g,5] = True
        tr['read_point'][i,g] = r['xy']
        tr['read_radius'][i,g] = r['radius']
        tr['steel'][i,g] = 0
        tr['blade'][i,g] = np.nan
        tr['direction_ambiguous'][i,g] = False
        tr['flags'][i,g] = 'no_axis'
    return checks, sigma


def update_flow(tr,cut):
    """A rejected previous or following anchor cannot certify the current shoe."""
    pred = tr['flow_prediction']
    f = tr['flow_quality']
    direct = np.isin(tr['steel'],[1,4])
    for k,offset in enumerate((-1,1)):
        good = np.roll(direct,-offset,axis=0)
        good[cut if k==0 else np.r_[cut[1:],True]] = False
        # LK was measured around the first pass endpoints.
        good &= ~np.roll(tr['manual_check'],-offset,axis=0)
        f[:,:,k][~good] = 0
        pred[:,:,k][~good] = np.nan
    tr['flow_residual'] = delta(pred,tr['blade'][:,:,None])
    tr['steel'][(tr['steel']==3)&(f.min(2)<.46)] = 2


def review_material(src,tr,layout,mat,marks):
    """Review *all* preliminary detections before any motion bridging."""
    s,z,c = tr['steel'],tr['blade'],tr['center']
    b = tr['boot']
    h = src.height[:,None]
    auto = (s==1)|(s==2)
    free = auto&~tr['manual_check']&~np.isin(tr['flags'],['short','partial','no_axis'])
    mask = np.isin(b,[1,2])
    reacq = mask & ~np.roll(mask,1,axis=0)&~src.cut[:,None]
    marks[:,:,8] = reacq
    marks[:,:,9] = b==3
    marks[tr['merged'],:,1] = True
    score = mat['score'][:,:,0]
    relief,cover,fg,line,end,shift,other,_,diff,ok,rim,rival = score.transpose(2,0,1)
    length = norm(z[:,:,1]-z[:,:,0])
    marks[:,:,0] = free & ((cover<.30)|(fg<.35)|(line<.42)|(relief<.4)|
                       ((diff<-.3)&(end<.50))|(ok<.5))
    marks[:,:,7] = free & ((other>.24)|((rival>-1.7)&(np.abs(shift)>.004*h))|
                              ((np.abs(shift)>.010*h)&(diff<3))|(rim<-.1))
    marks[:,:,6] = (s>0)&(length<.055*h)
    old = layout['reads']
    marks[:,:,2] = (delta(old,z)>np.maximum(12.,.031*h))&free
    marks[:,:,3] = (tr['flow_conflict']|((tr['flow_quality']>.55)&
                         (tr['flow_residual']>np.maximum(10.,.027*h)[:,:,None])).any(2))&free
    gap = norm(c[:,0]-c[:,1])
    sep = norm(z[:,0].mean(1)-z[:,1].mean(1))
    shared = (gap<.17*h[:,0])&(sep<.052*h[:,0])&(s>0).all(1)
    bad = (score[:,:,3]+score[:,:,4]+.4*(b==1)+2*(s==4)).argmin(1)
    marks[np.where(shared)[0],bad[shared],1] = True
    wrist = np.full_like(c,np.nan)
    for i,g in zip(*np.where(tr['held'])):
        hand = np.flatnonzero(tr['hand_foot'][i]==g)
        if len(hand):
            xy = tr['body'][i,9+hand,:2]
            k = np.where(np.isfinite(xy[:,0]),norm(xy-c[i,g]),np.inf).argmin()
            wrist[i,g] = xy[k]
    tr['grip_wrist'] = wrist
    marks[:,:,10] = tr['held'] & (norm(c-wrist)>.17*h)
    ankle = tr['body'][:,15:17,:2]
    own = norm(ankle-c)
    other = norm(ankle[:,::-1]-c)
    marks[:,:,4] = ((own>.124*h)|((own>.083*h)&(other+.036*h<own)))&mask
    marks[:,:,4] |= reacq&(own>.092*h)
    marks[:,:,4] |= (tr['phase']=='crossover')[:,None]&(other+.030*h<own)&mask
    # The detector may lock on the top of the sole during a close pass.
    # Test a normal displacement plus two *independent* longitudinal ones.
    alt = mat['extended']
    choices = np.concatenate([z[:,:,None],mat['candidates'],alt],axis=2)
    ref = tr['flow_prediction']
    quality = tr['flow_quality']
    changed = np.zeros_like(s)
    for i,g in zip(*np.where(free)):
        if marks[i,g,1] or marks[i,g,4] or marks[i,g,10]:
            continue
        v = choices[i,g]
        local = v[0]
        valid = finite(v)
        scale = np.clip(h[i,0]*.016,4.,13.)
        valid &= (delta(v,local)<2.7*scale)&(norm(v[:,1]-v[:,0])>.027*h[i,0])
        data = mat['score'][i,g,[0,0,1,2,3,0,1,2,3]]
        valid &= (data[:,9]>0)&(data[:,6]<.23)
        # Changes get support from the original pixels and, when available,
        # visible points tracked in either direction. The arc is not a reading.
        costs = (.64*delta(v,local)/scale - .075*np.clip(data[:,0],0,18)
                 -.52*data[:,1]-.9*data[:,3]-.46*data[:,4]+.6*(data[:,8]<0))
        costs[0] += min(.7,abs(shift[i,g])/scale)*float(relief[i,g]>3)
        for k in (0,1):
            if quality[i,g,k]>.46:
                costs += np.minimum(3.,delta(v,ref[i,g,k])/scale)*.87
        costs[5:] -= .19*((data[5:,0]>3)&(data[5:,4]>.3))
        if valid.any():
            k = np.argmin(np.where(valid,costs,np.inf))
            # Very short corrections on well supported segments frequently
            # follow the opposite specular edge. Require temporal agreement.
            confident = s[i,g]==1
            flow = ref[i,g][quality[i,g]>.46]
            if confident and k:
                if len(flow):
                    if np.mean(delta(v[k],flow))+.20>=np.mean(delta(local,flow)):
                        continue
                    if (delta(v[k],flow)>delta(local,flow)+.004*h[i,0]).any():
                        continue
                elif costs[k]+.42>=costs[0] or diff[i,g]<3:
                    continue
            if k and costs[k]+.11<costs[0] and delta(v[k],local)>.65:
                z[i,g] = v[k]
                changed[i,g] = k
    tr['choice'] = changed
    bad = marks[:,:,[0,1,2,3,4,7,10]].any(2)
    s[(s==1)&bad] = 2
    update_flow(tr,src.cut)
    # Additional observations may rescue a weak edge only when two distinct
    # temporal neighbors and the native finite segment all agree.
    good = ((s==2)&free&~bad&~marks[:,:,6]&~tr['direction_ambiguous']&
            (b==1)&(tr['counts'].reshape(s.shape)>0)&(end>.41)&(cover>.53)&
            (relief>5)&(line>.61)&(diff>2)&(rival<-2)&(quality.min(2)>.54)&
            (tr['flow_residual'].max(2)<np.maximum(5.,.015*h)))
    s[good] = 1
    tr['promoted'] = good
    return bad


def bridge_centers(src,tr,marks):
    """Bridge in body-relative coordinates with distinct tracks through a pass.

    The second skate is a moving reference only for supported double arcs.
    Neither left/right order nor the support identity is set from image x.
    """
    c = tr['center']
    h = src.height[:,None]
    hip = tr['body'][:,11:13,:2].mean(1)
    seen = np.isin(tr['boot'],[1,2])
    loc = np.where(seen[...,None],c,np.nan)
    signal = np.zeros_like(tr['boot'])
    for g in (0,1):
        for first,last in runs(~seen[:,g], tr['phase_break']):
            a,b = first-1,last+1
            if a<0 or b>=src.n or tr['phase_break'][first] or tr['phase_break'][b]:
                continue
            kind = tr['phase'][first]
            cap = {'double_arc':8, 'single_arc':5, 'crossover':5, 'push':3,
                   'spiral':3, 'grip':1, 'spin':1, 'turn':1, 'pivot':1}.get(kind,2)
            if (b-a-1>cap or np.any(tr['boot'][first:b,g]==4) or tr['held'][first,g]
                    or np.any(marks[[a,b],g,4]) or tr['pick'][first,g] or tr['merged'][first]):
                continue
            paired = kind=='double_arc' and seen[a:b+1,1-g].all()
            root = c[:,1-g] if paired else hip
            rel = (c[:,g]-root)/h
            step = (rel[b]-rel[a])/(b-a)
            if not np.isfinite(root[a:b+1]).all() or norm(step)>.145:
                continue
            velocities = []
            for k,d in ((a,-1),(b,1)):
                v = step
                if 0<=k+d<src.n and not tr['phase_break'][max(k,k+d)] and seen[k+d,g]:
                    diff = d*(rel[k+d]-rel[k])
                    if norm(diff-step)<.083:
                        v = .7*diff+.3*step
                velocities.append(v)
            f = np.arange(1,b-a)[:,None]/(b-a)
            val = ((1-f)*rel[a]+f*rel[b]+(b-a)*f*(1-f)*
                   ((1-f)*(velocities[0]-step)-f*(velocities[1]-step)))
            if paired:
                # A partial rim at either end must not generate a large
                # vertical excursion *between* two skating feet.
                val[:,1] = (1-f[:,0])*rel[a,1]+f[:,0]*rel[b,1]
            xy = root[first:b]+h[first:b]*val
            ankle = tr['body'][first:b,g+15,:2]
            if np.any(norm(xy-ankle)>.145*h[first:b,0]):
                continue
            loc[first:b,g] = xy
            signal[first:b,g] = 8 if paired else 4
    return loc,signal


def sign_agreement(z,p):
    v = z[...,1,:]-z[...,0,:]
    u = p[...,1,:]-p[...,0,:]
    return np.sum(v*u,-1)/np.maximum(norm(v)*norm(u),1.)


def motion_tracks(src,tr,marks,bad):
    h = src.height
    loc,center_origin = bridge_centers(src,tr,marks)
    proxy = planar_arcs(src,tr,tr)
    s, z, b = tr['steel'],tr['blade'],tr['boot']
    span = norm(z[:,:,1]-z[:,:,0])
    sep = norm(loc[:,0]-loc[:,1])
    direct = np.isin(s,[1,4])
    weak = (s==2)&(~bad|tr['manual_check'])&~marks[:,:,1]
    # Only use direction from identifiable finite runners. A short, nearly
    # end-on runner can predict a midpoint even if neither end is assignable.
    usable = direct | (weak & ~tr['direction_ambiguous'] & ~marks[:,:,6]) | (s==3)
    soft = np.full_like(z, np.nan)
    source = np.zeros_like(s)
    ordered = np.zeros_like(s,bool)
    span_id = np.cumsum(tr['phase_break'])
    for g in (0,1):
        for a,bx in runs(finite(proxy[:,g]),tr['phase_break']):
            part = slice(a,bx+1)
            agree = sign_agreement(z[part,g],proxy[part,g])
            valid = usable[part,g] & (span[part,g]>.068*h[part]) & (abs(agree)>.68)
            weights = np.where(direct[part,g],1.,.35)
            vote = (weights[valid]*np.sign(agree[valid])).sum()
            if vote<0:
                proxy[part,g] = proxy[part,g,::-1].copy()
            ordered[part,g] = abs(vote)>max(1.4,.62*weights[valid].sum())
        for i in np.flatnonzero(np.isfinite(loc[:,g,0])):
            kind = tr['phase'][i]
            speed_turn = kind in ('turn','pivot','flight','takeoff','landing','spin','grip')
            p = proxy[i,g]
            hero = direct[i,g]
            credible = weak[i,g]
            view = z[i,g]
            proxy_ok = finite(p)
            # Independent image, neighboring exposure and plane estimates.
            # Do not extend an end-on observation to a full side-view length.
            if proxy_ok:
                near_end = norm(p[0]-p[1])<.064*h[i]
                if ((near_end and not hero) or (not credible and not hero and s[i,g]!=3)):
                    if (not tr['manual_check'][i,g] and not marks[i,g,4] and
                            not (sep[i]<.05*h[i] and tr['phase'][i]=='double_arc')):
                        soft[i,g] = p
                        source[i,g] = 5
                        ordered[i,g] &= not near_end
            if hero:
                soft[i,g], source[i,g] = view, 1
                ordered[i,g] = True
            elif s[i,g]==3 and not source[i,g]:
                soft[i,g], source[i,g] = view, 3
                ordered[i,g] = not tr['direction_ambiguous'][i,g]
            elif credible and not source[i,g]:
                soft[i,g], source[i,g] = view, 2
                ordered[i,g] = usable[i,g]
            if hero or tr['manual_check'][i,g] or marks[i,g,1] or tr['pick'][i,g]:
                continue
            # Interpolate offsets measured in a moving frame, anchored at
            # the wrist for a held blade and the boot on all other actions.
            cap = 1 if speed_turn else (6 if kind=='double_arc' else 4)
            if tr['held'][i,g]:
                cap = 2
            def find(direction):
                for step in range(1,cap+1):
                    j = i+direction*step
                    if j<0 or j>=src.n or span_id[j]!=span_id[i]:
                        break
                    if usable[j,g]:
                        return j
            a = find(-1)
            end = find(1)
            if a is None or end is None or end-a>cap+1:
                continue
            if not (direct[a,g] or direct[end,g] or tr['manual_check'][[a,end],g].any()):
                continue
            if sign_agreement(z[a,g],z[end,g])<(.60 if speed_turn else .52):
                continue
            ids = [a,i,end]
            anchor = loc[ids,g].copy()
            held = tr['held'][i,g]
            if held:
                wr = tr['grip_wrist'][ids,g]
                if not np.all(norm(wr-anchor)<.14*h[ids]):
                    continue
                anchor = .55*anchor+.45*wr
            scale = h[ids]
            d = (z[ids,g]-anchor[:,None,:])/scale[:,None,None]
            if delta(d[0],d[2])>(.078 if speed_turn else .121):
                continue
            t = (i-a)/(end-a)
            estimate = anchor[1]+scale[1]*((1-t)*d[0]+t*d[2])
            if proxy_ok and norm(estimate.mean(0)-p.mean(0))>.042*h[i]:
                continue
            if (source[i,g] in (3,5) or norm(estimate.mean(0)-loc[i,g])>.114*h[i]):
                continue
            if credible and delta(view,estimate)<.023*h[i]:
                soft[i,g] = .70*view+.30*estimate
                continue
            if credible and speed_turn:
                continue
            if credible and delta(view,estimate)>.048*h[i]:
                marks[i,g,11] = True
            if (not credible or marks[i,g,11] or tr['direction_ambiguous'][i,g]):
                if (marks[i,g,4] or marks[i,g,10] or
                        (kind=='crossover' and sep[i]<.042*h[i] and not center_origin[i,g])):
                    continue
                soft[i,g],source[i,g] = estimate, (6 if held else center_origin[i,g] or 4)
                ordered[i,g] = True
    # Endpoints can be ambiguous even for a line with good local contrast.
    # Never report an ordered axis at a projected reversal if one of
    # the estimates is weak. Its geometry still describes a visible line.
    flip = (sign_agreement(soft[1:],soft[:-1])<-.6)&~src.cut[1:,None]
    ordered[1:] &= ~flip | direct[1:]
    ordered[:-1] &= ~flip | direct[:-1]
    tr.update(motion_center=loc, center_origin=center_origin, motion_blade=soft,
              motion_origin=source, motion_ordered=ordered&(source>0), arc_proxy=proxy,
              origin_codes=ORIGIN)

def recover(src, tr, mat, marks):
    """Test fresh local detections, with no cascading from previous estimates."""
    s,z,c = tr['steel'],tr['blade'],tr['center']
    line,source = tr['motion_blade'],tr['motion_origin']
    h = src.height
    usable = np.isin(s,[1,4]) | ((s==3)&(source==3))
    quality = mat['score']
    candidates = mat['extended']
    reacquired = marks[:,:,8]
    hand = tr['grip_wrist']
    # Side-specific reacquisition checks. A nearby *other* shoe is never
    # an automatic anchor even if tracking confidence is high.
    for i,g in zip(*np.where(np.isin(tr['boot'],[1,2]) & np.isin(source,[0,2,5]))):
        if (tr['manual_check'][i,g] or tr['flags'][i,g] in ('short','no_axis','hidden')
                or marks[i,g,[1,4,10]].any()):
            continue
        u = c[i,g]
        a = tr['body'][i,g+15,:2]
        g2 = 1-g
        if norm(u-c[i,g2])<.074*h[i]:
            continue
        if reacquired[i,g] and (not np.isfinite(a).all() or norm(a-u)>.1*h[i]):
            continue
        votes = []
        # Never use a query as a reference, or cross an action change.
        for d in (-1,1):
            k = i+d
            if 0<=k<src.n and not tr['phase_break'][max(k,i)] and usable[k,g]:
                w = tr['flow_quality'][i,g,(d+1)//2]
                if w>.48:
                    votes.append(tr['flow_prediction'][i,g,(d+1)//2])
        best = None
        for j,v in enumerate(candidates[i,g]):
            relief,cover,fg,stripe,end,shift,near,bright,diff,valid,rim,rival = quality[i,g,j]
            if not valid or near>.12 or stripe<.38 or cover<.35 or end<.22:
                continue
            if (relief<2 or diff<.35 or fg<.46 or rim<-.12 or rival>-.6):
                continue
            span = norm(v[1]-v[0])
            if not (.026*h[i]<span<.23*h[i] and .014*h[i]<norm(v.mean(0)-u)<.106*h[i]):
                continue
            gap = np.clip(h[i]*.023,6,15)
            if votes:
                errs = [np.mean([delta(seg,w) for w in votes]) for seg in (v,v[::-1])]
                if min(errs)>gap:
                    continue
                if errs[1]<errs[0]:
                    v = v[::-1]
            elif tr['held'][i,g] and norm(hand[i,g]-v.mean(0))<.112*h[i]:
                if end<.33 or cover<.49 or stripe<.52:
                    continue
            elif j==3 and end>.39 and cover>.54 and stripe>.53:
                pass
            else:
                continue
            if source[i,g]==5 and min(delta(v,line[i,g]),delta(v[::-1],line[i,g]))>gap:
                continue
            cost = 1.2*cover+stripe+end-.08*near+.04*min(relief,18.)
            if best is None or cost>best[0]:
                best = cost,v
        if best is not None and source[i,g]!=2:
            line[i,g] = best[1]
            source[i,g] = 2
            tr['motion_ordered'][i,g] = False
            tr['recovery'][i,g] = True


def held_templates(base,tr,layout,marks):
    """Match held boots to the same rotation phase on *another* revolution.

    Require local texture, wrist, visible boot and arm/ankle geometry.
    Keep only image-supported translations. A match is a prediction,
    never an additional direct measurement or a synthetic wrist.
    """
    selected = tr['held'] & np.isin(tr['boot'],[1,2]) & ~marks[:,:,[1,4,10]].any(2)
    h = base.height
    w = tr['grip_wrist']
    c = tr['center']
    selected &= norm(w-c)<.14*h[:,None]
    source = tr['motion_origin']
    line = tr['motion_blade']
    photos = {}
    refs = (np.isin(source,[1,2]) & selected & ~tr['direction_ambiguous'])
    for path in sorted((base.out/'detail').glob('?????_?????.npz')):
        start,stop = map(int,path.stem.split('_'))
        if not selected[start:stop+1].any():
            continue
        with np.load(path,allow_pickle=False) as block:
            grey = block['grey']
            np.testing.assert_array_equal(block['rows'],base.s[start:start+len(grey)])
            for k,g in zip(*np.where(selected[start:start+len(grey)])):
                i = start+k
                xy = c[i,g]-layout['origin'][i,g]
                scale = 48./np.clip(h[i]*.23,48,145)
                aff = np.array([[scale,0,31.5-scale*xy[0]],[0,scale,31.5-scale*xy[1]]])
                photos[i,g] = cv2.warpAffine(grey[k,g],aff,(64,64),borderMode=cv2.BORDER_REFLECT),scale
    group = np.cumsum(tr['phase_break'])
    for i,g in zip(*np.where(selected & (source==0))):
        q,scale = photos[i,g]
        best = None
        for k in np.flatnonzero(refs[:,g]&(group==group[i])):
            if not 7<=abs(k-i)<=46 or not .73<h[k]/h[i]<1.38:
                continue
            if norm((w[k,g]-c[k,g])/h[k]-(w[i,g]-c[i,g])/h[i])>.060:
                continue
            p,factor = photos[k,g]
            if p.std()<7 or q.std()<7:
                continue
            a = cv2.matchTemplate(q,p[7:-7,7:-7],cv2.TM_CCOEFF_NORMED)
            b = cv2.matchTemplate(p,q[7:-7,7:-7],cv2.TM_CCOEFF_NORMED)
            _,corr,_,xy = cv2.minMaxLoc(a)
            _,rev,_,yx = cv2.minMaxLoc(b)
            if min(corr,rev)<.72 or norm(np.add(xy,yx)-14)>2.8:
                continue
            pred = c[i,g]+((line[k,g]-c[k,g])*factor+np.asarray(xy)-7)/scale
            if norm(pred.mean(0)-w[i,g])>.115*h[i] or norm(pred.mean(0)-c[i,g])>.105*h[i]:
                continue
            if best is None or corr+rev>best[0]:
                best = corr+rev,k,pred
        if best is not None:
            tr['template_frame'][i,g] = base.frame[best[1]]
            source[i,g],line[i,g] = 7,best[2]
            tr['motion_ordered'][i,g] = False


def contact_points(src,tr,marks,evidence):
    """A useful weaker output for edge-on views or missing endpoints.

    Project only a location with a scale. Do not stretch it into an axis.
    A rapid pivot needs a nearby corroborating observation on each side.
    """
    position = np.full_like(tr['center'],np.nan)
    size = np.zeros_like(tr['steel'],dtype='f')
    z,c = tr['motion_blade'],tr['motion_center']
    h = src.height
    group = np.cumsum(tr['phase_break'])
    refs = np.isin(tr['motion_origin'],[1,2,3,5])
    for i,g in zip(*np.where((tr['motion_origin']==0)&(tr['role_hint']==1))):
        if not np.isfinite(c[i,g]).all() or tr['pick'][i,g] or marks[i,g,[4,10]].any():
            continue
        kind = tr['phase'][i]
        if kind in ('knee_slide','takeoff','landing','flight','opening','transfer'):
            continue
        quiet = kind in ('single_arc','double_arc','spiral','push','crossover')
        radius = 7 if quiet else 3
        rows = np.arange(max(0,i-radius),min(src.n,i+radius+1))
        rows = rows[refs[rows,g]&(group[rows]==group[i])]
        if len(rows)<2 or (not quiet and not (rows.min()<i<rows.max())):
            continue
        offset = (z[rows,g].mean(1)-c[rows,g])/h[rows,None]
        dy = np.median(offset[:,1])
        if not .013<dy<.098 or np.median(np.abs(offset[:,1]-dy))>.018:
            continue
        position[i,g] = c[i,g] + np.array([np.clip(np.median(offset[:,0]),-.025,.025),dy])*h[i]
        size[i,g] = max(4.,h[i]*(.035 if tr['center_origin'][i,g] else .021))
    # In sustained support the blade often vanishes under the boot, including
    # in overhead views. A qualified lower rim and local stripe can still give
    # a broad position. Its uncertainty includes the width of the obscured rim.
    offset = np.r_[0,np.cumsum(tr['counts'])]
    for i,g in zip(*np.where((tr['motion_origin']==0)&(tr['role_hint']==1)&
                              (tr['boot']==1)&(size==0)&~tr['pick'])):
        if (tr['merged'][i] or marks[i,g,[1,4,10]].any() or tr['held'][i,g]
                or tr['phase'][i] in ('knee_slide','opening','flight','takeoff')):
            continue
        idx = 2*i+g
        p = tr['outline'][offset[idx]:offset[idx+1]]
        if len(p)<6 or evidence['strength'][i,g,5]<.38:
            continue
        rim = p[p[:,1]>=p[:,1].max()-max(2.,.012*h[i])].mean(0)
        spot = evidence['blade'][i,g].mean(0)
        if (norm(rim-spot)<.078*h[i] and norm(rim-c[i,g])<.17*h[i]
                and rim[1]>c[i,g,1] and np.isfinite(spot).all()):
            position[i,g] = .60*rim+.40*spot
            size[i,g] = max(.04*h[i],5.,norm(rim-spot)*.85)
    size[tr['merged']] = 0
    position[tr['merged']] = np.nan
    read = tr['read_radius']>0
    size[read] = tr['read_radius'][read]
    position[read] = tr['read_point'][read]
    tr.update(support_point=position, point_radius=size)

def pair_metrics(src,before,tr,review):
    """Same exposures, same previous LK observations, same comparison set.

    The LK samples are internal consistency checks. They are not independent
    manual labels and supply no absolute pose accuracy.
    """
    def stats(x):
        return dict(n=int(len(x)),p50_p95=np.percentile(x,[50,95]).round(3).tolist() if len(x) else [])
    def common(mask):
        p = before['flow_prediction']
        pre,post = before['blade'],tr['blade']
        ok = mask[:,:,None] & (before['flow_quality']>.55)&finite(p)
        def errors(w):
            r = w[:,:,None]-p
            u = p[:,:,:,1]-p[:,:,:,0]
            u = u/np.maximum(1.,norm(u)[...,None])
            along = abs((r*u[...,None,:]).sum(-1)).max(-1)
            normal = abs((r*np.stack([-u[...,1],u[...,0]],-1)[...,None,:]).sum(-1)).max(-1)
            return dict(end=stats(norm(r).max(-1)[ok]),along=stats(along[ok]),normal=stats(normal[ok]))
        return dict(before=errors(pre),after=errors(post))
    same = np.isin(before['steel'],[1,4]) & np.isin(tr['steel'],[1,4])
    return dict(direct=common(same),unchanged_set=common((before['steel']>0)&(tr['steel']>0)))


def verify_motion(src,tr):
    code = tr['motion_origin']
    np.testing.assert_array_equal(finite(tr['motion_blade']),code>0)
    np.testing.assert_array_equal(code==1,np.isin(tr['steel'],[1,4]))
    np.testing.assert_array_equal(tr['phase_break'][src.cut],True)
    assert not np.any((tr['role_hint']==1)&tr['knee']&~tr['contact'])
    assert not np.any((tr['role_hint']!=0)&(tr['phase']=='flight')[:,None])
    assert not np.any((tr['point_radius']>0)&(code>0))
    assert not np.any((tr['point_radius']>0)&(tr['read_radius']==0)&(tr['role_hint']!=1))
    assert not np.any(code[tr['merged']])
    assert not np.any((code==5)&(tr['role_hint']!=1))
    assert not np.any((code==5)&~np.isin(tr['phase'],['single_arc','double_arc','spiral'])[:,None])
    assert not np.any((tr['boot']==4)&(code>0))
    assert not np.any((tr['steel']>0)&np.isin(tr['boot'],[0,3,4,5]))
    group = np.cumsum(tr['phase_break'])
    for i,g in zip(*np.where(code==7)):
        k = np.searchsorted(src.frame,tr['template_frame'][i,g])
        assert group[i]==group[k] and tr['held'][i,g] and code[k,g] in (1,2)
    assert not np.any((code==1)&tr['direction_ambiguous'])


def export_motion(src,before,tr,mat,review):
    review.mkdir(parents=True,exist_ok=True)
    verify_motion(src,tr)
    direct = np.isin(tr['steel'],[1,4])
    was = np.isin(before['steel'],[1,4])
    code = tr['motion_origin']
    seen = np.isin(tr['boot'],[1,2])
    reacq = tr['reasons'][:,:,8]
    number = lambda v: round(float(v),2) if np.isfinite(v) else ''
    stamp = lambda i: im.timecode(src.pts[i],src.t.time_base)
    def hist(m):
        return {k:int((m==j).sum()) for j,k in enumerate(ORIGIN)}
    weak = (code==0)&(tr['point_radius']==0)
    def sums(mask):
        return dict(n=int(mask.sum()),before=int(was[mask].sum()),direct=int(direct[mask].sum()),
                    downgrades=int((was[mask]&~direct[mask]).sum()),source=hist(code[mask]),
                    positions=int((tr['point_radius'][mask]>0).sum()),
                    center_inferred=int((tr['center_origin'][mask]>0).sum()),
                    no_line_or_point=int(weak[mask].sum()),seen=int(seen[mask].sum()))
    meta = dict(schema='skate-motion.1',full=sums(code>=0),gripped=sums(tr['held']),
                support=sums(tr['role_hint']==1),reacquired=sums(reacq),
                by_action={k:sums(np.broadcast_to((tr['phase']==k)[:,None],code.shape))
                           for k in np.unique(tr['phase'])},
                shots={k:sums(np.broadcast_to((src.shot==k)[:,None],code.shape)) for k in np.unique(src.shot)},
                pairs=pair_metrics(src,before,tr,review),
                changed=int((tr['choice']>0).sum()),reviewed=int(tr['manual_check'].sum()),
                reasons=dict(zip(REASON,map(int,tr['reasons'].sum((0,1))))),
                re_detect=int(tr['recovery'].sum()),tracks=digest(src.out/'tracks.npz'))
    with (review/'motion.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['frame','time','pts','motion_ns','shot','side','phase','support_hint','knee',
                    'held','boot','A_steel','A2_steel','source','ordered','reason','template_frame',
                    'point_radius','point_x','point_y','center_x','center_y','center_inferred',
                    'end_a_x','end_a_y','end_b_x','end_b_y','manual_sigma','candidate']+list(PROFILE))
        for i,g in np.ndindex(code.shape):
            reasons = '|'.join(name for k,name in enumerate(REASON) if tr['reasons'][i,g,k])
            w.writerow([src.frame[i],stamp(i),src.pts[i],tr['motion_ns'][i],src.shot[i],'LR'[g],
                        tr['phase'][i],tr['role_hint'][i,g],int(tr['knee'][i,g]),int(tr['held'][i,g]),
                        im.BOOT[tr['boot'][i,g]],im.STEEL[before['steel'][i,g]],im.STEEL[tr['steel'][i,g]],
                        ORIGIN[code[i,g]],int(tr['motion_ordered'][i,g]),reasons,tr['template_frame'][i,g],
                        number(tr['point_radius'][i,g]),*map(number,tr['support_point'][i,g]),
                        *map(number,tr['motion_center'][i,g]),int(tr['center_origin'][i,g]>0),
                        *map(number,tr['motion_blade'][i,g].ravel()),number(tr['read_sigma'][i,g]),
                        tr['choice'][i,g],*map(number,mat['score'][i,g,0])])
    with (review/'gaps.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['start','end','first','last','side','phase','support_hint','exposures','visible_boot'])
        rows = []
        for g in (0,1):
            for a,b in runs(weak[:,g],tr['phase_break']):
                rows.append([stamp(a),stamp(b),src.frame[a],src.frame[b],'LR'[g],tr['phase'][a],
                             tr['role_hint'][a,g],b-a+1,int(seen[a:b+1,g].sum())])
        w.writerows(sorted(rows))
    (review/'motion.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n','utf8')
    print(meta['full'],meta['pairs'],flush=True)


def enhance(base,src,events,plan,review):
    if not plan or review is None:
        raise ValueError('specify a phase plan and a review directory')
    before, layout, evidence = (base.saved(k) for k in ('tracks','layout','evidence'))
    mat = src.saved('material')
    if (mat['parent']!=digest(base.out/'tracks.npz') or
            mat['evidence']!=digest(base.out/'evidence.npz') or
            str(before['evidence'])!=str(mat['evidence']) or
            str(layout['events'])!=digest(events) or list(mat['fields'])!=list(PROFILE)):
        raise ValueError('stale local observations')
    spec = json.loads(events.read_text('utf-8-sig'))
    prior = im.hints(base,events)
    tr = {k:v.copy() for k,v in before.items()}
    tr.update(phases(src,spec,plan,prior))
    _,_,role = im.audit_qualifications(base)
    tr['role_hint'][role>=0] = role[role>=0]
    tr['phase_break'][1:] |= (tr['role_hint'][1:]!=tr['role_hint'][:-1]).any(1)
    shape = tr['steel'].shape
    marks = np.zeros((*shape,len(REASON)),bool)
    tr['manual_check'],tr['read_sigma'] = apply_checks(src,tr,plan,marks)
    draw_boot = tr['boot'].copy()
    draw_boot[tr['anatomy_adjusted']&tr['manual_check']] = 0
    tr['counts'],tr['outline'] = im.qualified_outlines(src,evidence,draw_boot,tr['center'])
    bad = review_material(src,tr,layout,mat,marks)
    motion_tracks(src,tr,marks,bad)
    tr['recovery'] = np.zeros(shape,bool)
    tr['template_frame'] = np.full(shape,-1,'i')
    recover(src,tr,mat,marks)
    held_templates(base,tr,layout,marks)
    contact_points(src,tr,marks,evidence)
    tr.update(reasons=marks,reason_names=REASON,baseline=mat['parent'],
              phase_cn=np.array([PHASE_NAMES[k] for k in tr['phase']]),
              material=digest(src.out/'material.npz'),
              motion_plan=json.dumps(plan,sort_keys=True,ensure_ascii=False))
    verify_motion(src,tr)
    # Layout and evidence form an immutable pair with the original feature
    # hashes. Keep corrected contacts in the new track, not this raw layout.
    for name in ('layout.npz','evidence.npz'):
        link_or_copy(base.out/name,src.out/name,replace=True,verify=True)
    src.save('tracks',**{k:v for k,v in tr.items() if k not in src.stamps})
    im.export_audit(src,review)
    export_motion(src,before,tr,mat,review)


