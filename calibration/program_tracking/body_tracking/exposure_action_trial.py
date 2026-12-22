"""Short action-conditioned passes of the registered exposure body/boot solver.

One anatomical identity per chain. Observations live on camera rows, unknowns
on the shared motion clock. No event or athlete defaults are selected here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rinkspace.storage import AssetStore
from rinkspace.rink_optics import project_optical

from . import exposure_body_fit as ef
from . import exposure_programme_refinement as rf
from . import programme_joint_support as js
from . import programme_world_motion as wm
from .programme_source_steel import registered_web


def verified(path, expected):
    if rf.digest(path) != expected:
        raise ValueError(f"Stale trial reference {path}")
    return path


def aligned(track, y):
    ax = track.motion_axis()
    rows = np.sort(np.asarray(ax.sample_rows))
    for key, expected in (
        ("rows", rows), ("pts", track.pts[rows]), ("frame", track.frame[rows]),
        ("time_base", track.time_base), ("shot", track.shot[rows]),
        ("motion_index", ax.row_to_state[rows]), ("motion_ns", ax.time_ns[ax.row_to_state[rows]]),
    ):
        np.testing.assert_array_equal(y[key], expected, err_msg=key)
    return rows, ax.row_to_state[rows]


def interval(y, seg):
    lo, hi = seg["frame_range"]
    ends = np.searchsorted(y["frame"], [lo, hi])
    if (hi < lo or ends[1] >= len(y["frame"]) or
            y["frame"][ends].tolist() != [lo, hi] or y["pts"][ends].tolist() != seg["pts_range"]):
        raise ValueError("Interval is not bound to two native exposures")
    return np.arange(ends[0], ends[1]+1)


def window_ids(y, plan, n):
    result = np.full(n, -1, dtype=int)
    if not plan["windows"] or n < 5:
        raise ValueError("No trial windows")
    for k, seg in enumerate(plan["windows"]):
        ii = np.unique(y["motion_index"][interval(y, seg)])
        if (len(ii) < 5 or ii[0]<0 or ii[-1]>=n or
                np.any(result[ii] != -1) or np.any(np.diff(ii) != 1)):
            raise ValueError("Need separate contiguous motion windows")
        result[ii] = k
    return result


def rig_marks(packet):
    """Locations in the installed boot basis, relative to the solver pivot.

    The first and last *rocker* stations are below the steel web. The boot
    locator is an approximate low volume centre, never an ankle measurement.
    """
    basis, anchor, _ = js._geometry(packet)
    edge = packet["skate_edge_local_m"].mean(1) @ basis + anchor[:, None]
    web = registered_web(packet, [.5])[0][0]
    locator = (edge[:, 0] + edge[:, -1])*.5
    locator[:, 2] = .075
    return np.stack((edge[:, 0], edge[:, -1], locator, edge[:, edge.shape[1]//2]), 1) - web


def observations(t, z, sc, y, plan, index, old, motion):
    rows, ii = aligned(t, y)
    primary = ef.primary(t)
    # All images mapping to one instant contribute. The primary selects
    # action labels only, never ownership of a secondary image.
    which = np.searchsorted(rows, primary)
    np.testing.assert_array_equal(rows[which], primary)
    live = index >= 0
    if np.any(z["air"][live]):
        raise ValueError("Use the flight solver for airborne windows")
    ctl = np.zeros((len(index), 2))
    carries, wrists = [], []
    for k, seg in enumerate(plan["windows"]):
        ids = np.flatnonzero(index == k)
        ramp = np.minimum(np.arange(len(ids))+1, np.arange(len(ids), 0, -1))
        ctl[ids] = np.minimum(1., ramp[:, None]/5)**2 * seg.get("gain", 1.)
        for grip in plan.get("carries", []):
            if grip["window"] != seg["name"]:
                continue
            a, b = "LR".index(grip["hand"]), "LR".index(grip["foot"])
            use = np.flatnonzero(y["hand_foot"][which[ids], a] == b)
            if not len(use) or np.any(np.diff(use) != 1):
                raise ValueError("Expected one matching grip inside its approach and release")
            wrists.extend((i, b, a) for i in ids)
            ns = z["motion_state_ns"][ids[[0,-1]]+[-2,2]]
            carries.append(dict(hand=grip["hand"], foot=grip["foot"], span_ns=ns.tolist()))
    held = y["held"][which] & live[:,None]
    targets = np.asarray(wrists, int).reshape(-1, 3)
    if len(targets):
        held[tuple(targets[:, :2].T)] = False
    if np.any(held):
        raise ValueError("Unconstrained hand on held shoe")
    phase = y["phase"][which]
    role = y["role_hint"][which]
    paired = phase == "double_arc"
    arc = np.isin(phase, ("single_arc", "spiral", "double_arc"))[:,None] & (role == 1)
    pivot = np.isin(phase, ("spin", "grip", "pivot", "turn", "transfer"))
    crowded = np.isin(phase, ("transfer", "crossover", "double_arc")) | y["merged"][which]
    constrained = np.zeros_like(ctl, bool)
    for seg in plan.get("ground", []):
        ids = ii[interval(y, seg)]
        g = "LR".index(seg["foot"])
        if not np.all(live[ids] & (role[ids,g] == 1) & ~y["knee"][which[ids],g]):
            raise ValueError("Ground inference disagrees with the reviewed support")
        constrained[ids,g] = True
    height = motion["height_mm"]
    lift = np.zeros_like(ctl)
    for seg in plan.get("lift", []):
        ids = ii[interval(y, seg)]
        g = "LR".index(seg["foot"])
        if not (np.all(live[ids]) and np.all(role[ids,g] == 0) and seg["min_mm"] > 3):
            raise ValueError("Expected reviewed free skate")
        lift[ids,g] = np.maximum(height[ids,g], seg["min_mm"])
    ground = live[:,None] & ((height <= 1.) | constrained | (arc & (height <= 4.)))
    ground[lift>0] = False
    support = z["fitted_support"].copy()
    support[lift>0] = 0.
    support[constrained] = .72
    weight = np.where(arc, 1., np.where(np.isin(phase,["spin","grip"])[:,None],.04,.85))
    accel = np.where(arc, .74, np.where(pivot[:,None], .014, .13))
    gain = np.where(arc, .68, np.where(pivot[:,None], .05, .22))
    # No extrapolation of an arc into a pivot or over a camera change.
    glide = np.minimum(weight[:-1], weight[1:]) * motion["pair"][:,None]
    glide[y["phase_break"][which[1:]]] *= .80
    accel[1:-1] *= (~(y["phase_break"][which[1:-1]] | y["phase_break"][which[2:]]))[:,None]
    depth = np.where(crowded[:,None], 33., 20.) * np.ones_like(ctl)
    depth[y["merged"][which]] = 75.
    depth[paired] = 25.
    joint_gain = np.ones_like(old["joint_gain"])
    joint_gain[:,13:17] = .58
    joint_gain[rows,13:17] *= np.where(y["joint"][:,13:17] == 4, .12, 1.)
    mode = np.zeros_like(y["motion_origin"])
    for seg in plan.get("reread", []):
        ids = interval(y,seg)
        for foot in seg["foot"]:
            mode[ids,"LR".index(foot)] = {"other_foot":1,"unordered":2,"pitch":3}[seg["mode"]]
    stable = ((height <= 2.) & live[:,None])
    protect = np.zeros_like(stable)
    for entry in plan.get("rolling", []):
        lo,hi = entry["frame_range"]
        protect[(t.frame[primary]>=lo-1)&(t.frame[primary]<=hi+1),"LR".index(entry["foot"])] = True
    pack = dict(ground=ground, lift_mm=lift, support=support, control=ctl, mode=mode,
                stable=stable,protect=protect,
                joint_gain=joint_gain, acceleration_weight=accel, angular_gain=gain,
                glide_weight=glide, depth_precision=depth,
                shin_precision=np.broadcast_to([11., 14., 9.], (*ctl.shape,3)).copy(),
                wrist_targets=targets, reach_margin_m=.002,
                pts=t.pts[primary], motion_ns=z["motion_state_ns"], live=live)
    # Keep the original material points with their normals. Limit leverage of
    # the old correspondence at merged boots and superseded manual readings.
    use = live[old["flat"]//2]
    for k in ("material","sensor","row","origin","flat","weight"):
        pack[k] = old[k][use].copy()
    sf = old["shank_flat"]
    for k in ("shank_sensor", "shank_flat"):
        pack[k] = old[k][live[sf//2]]
    for k in ("old_index","side","reliable","source_sha256","camera_sha256","assembly_sha256"):
        pack[k] = old[k]
    for k in ("source_sha256", "camera_sha256", "assembly_sha256"):
        np.testing.assert_array_equal(old[k], z[k])
    i, g = np.divmod(pack["flat"], 2)
    j = which[i]
    pack["weight"] *= np.where(y["merged"][j], .02, np.where(y["manual_check"][j,g], .25, .55))
    pack["weight"][mode[j,g]==3] *= .2
    if plan.get("renew_contacts", False):
        checked = y["reviewed_contact"][which] & live
        # An action extends through the entry/exit of the checked interval.
        # A sequence decision must also be allowed to displace the old
        # stance. Never put a load on an entirely unresolved pair.
        review = live & (role == 1).any(1)
        pack['sequence_contact'] = review & ~checked
        if np.any(review & (held.any(1) | y["knee"][which].any(1))):
            raise ValueError("Use a coupled grasp/knee solve in these intervals")
        # Contact is per foot. A light second touch and a load-bearing
        # stance have different confidence even though both meet the ice.
        new_on = review[:,None] & (role == 1)
        raised = review[:,None] & (role == 0)
        release = review[:,None] & ~new_on
        if np.any(new_on & (lift>0)) or np.any(release & constrained):
            raise ValueError("Superseded contact still pinned")
        pack['release_floor'] = release
        # During an overlap the other skate may still skim the ice. Keep a
        # weak kinematic cue without supplying a height or load as evidence.
        pack['possible_contact'] = release & (role == -1) & (height < 3.)
        pack['fix_pelvis'] = np.asarray(True)
        # Reserve clearance for the outsole as the rocker moves onto the
        # pick between two independent exposures. Still sweep the real mesh.
        pack['sole_margin_m'] = .002
        ground[review] = new_on[review]
        # This is a trial minimum, never a measured height. Do not raise
        # an unobserved skate or reset the height of a clearly high swing.
        low = raised & (height < 8.) & (lift==0)
        lift[low] = 8.
        support[review] = 0.
        support[new_on] = .74
        dual = new_on.all(1)
        side = y['load_side'][which]
        support[dual] = .34
        for side_id, letter in enumerate('LR'):
            support[dual & (side==letter),side_id] = .74
            support[dual & (side==letter),1-side_id] = .18
        support[review & ~checked] *= .72
        pack["stable"][review] = new_on[review] & (height[review]<3.)
        replace = (new_on & (height>3.)) | (raised & (height<3.))
        pack["depth_precision"][replace] = 8.
        pack["weight"][replace[i,g] | y["profile_alert"][j,g]] *= .12
        pack["joint_gain"][rows,13:17] *= np.where(y["chain_recovered"],.08,1.)
        pack["reassigned"] = replace
    return pack, carries


def action_loss(t, z, sc, y, observations, device):
    """Sensor, anatomical and action terms on the live, differentiable FK."""
    import torch
    def T(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.float32)

    def I(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.long)

    def mv(r, x):
        return (r @ x.unsqueeze(-1)).squeeze(-1)

    def cost(d, w):
        return ((torch.sqrt(1.+d.square()/16.)-1.)*32.*w).sum()

    rows, ii = aligned(t, y)
    ix = np.flatnonzero(observations["live"][ii])
    state, row = I(ii[ix]), I(rows[ix,None,None])
    origin = y["motion_origin"][ix].copy()
    mode = observations["mode"][ix]
    origin[mode==1] = 0
    merged = y["merged"][ix]
    origin[merged] = 0
    marks = T(rig_marks(z))
    loc = y["motion_center"][ix]
    segment = y["motion_blade"][ix]
    # Use a direction only when an image can resolve one. Inferred edges
    # constrain position weakly. A foreshortened blade can reverse in 2D.
    length = rf.norm(segment[:,:,1]-segment[:,:,0])
    visible = np.isin(origin,[1,2]) & (length > 20.)
    order_ok = visible & y["motion_ordered"][ix] & (mode!=2)
    if 'reassigned' in observations:
        order_ok &= ((y['direction_score'][ix] >= .60) | y['manual_check'][ix] |
                     (y['order_decision'][ix] == 3))
    ordered = T(order_ok)
    direct = origin == 1
    weak = origin == 2
    sigma = np.nan_to_num(y["read_sigma"][ix],nan=4.)
    precise = np.where(direct, 4./sigma**2, np.where(weak, .019, 0.))
    if 'reassigned' in observations:
        precise *= np.where(direct, 3.2, 1.4)
        precise[y['profile_alert'][ix]] *= .20
        precise[observations['reassigned'][ii[ix]] & direct] *= 1.6
    edge_w = T(precise*visible*np.where(mode==3,5.,1.2))
    mid_w = T(np.where(visible, 0., np.choose(origin,[0.,.14,.026,.009,.004,.004,.004,.004,.004])))
    line = T(np.nan_to_num(segment))
    point = T(np.nan_to_num(y["support_point"][ix]))
    rad = y["point_radius"][ix]
    # The observed bottom of an end-on runner can locate the shoe even
    # when the two ends and their identity are indeterminate.
    point_gain = np.where(y['partial_runner'][ix], 28., 2.) if 'partial_runner' in y else 2.
    point_w = T(np.where((rad>0)&~merged[:,None], point_gain/np.maximum(4.,rad)**2, 0.))
    ctr = T(np.nan_to_num(loc))
    cw = np.where(y["center_origin"][ix] > 0, .001,
                  np.where(y["boot"][ix] == 1, .010, .003))
    cw *= np.where(direct, .32, 1.)
    cw[~np.isfinite(loc).all(-1) | merged[:,None] | (mode==1)] = 0.
    center_w = T(cw)
    rim = y["rim_guide"][ix]
    rim_y, rim_w = T(np.nan_to_num(rim)), T(np.isfinite(rim)*.16)
    xy = y["body"][ix, 11:17, :2]
    joints = y["joint"][ix, 11:17]
    reliability = np.choose(joints, [0., .012, .020, .002, .055])
    reliability[:,4:] *= .45
    if 'reassigned' in observations:
        reliability[:,2:] += y['chain_recovered'][ix]*.055
    reliability[~np.isfinite(xy).all(-1)] = 0.
    joint_w, goal = T(reliability), T(np.nan_to_num(xy))
    # Shoulder, elbow and wrist reach are enforced by solve_support. Use the
    # actual wrist offset on this skate for the photographed wrist residual.
    src, hand = np.nonzero(y["hand_foot"][ix] >= 0)
    g = y["hand_foot"][ix[src],hand]
    hi = ii[ix[src]]
    rel = sc["joint"][hi,20+hand] - sc["joint"][hi,7+g]
    wrist_offset = T(js._mv(sc["shoe_R"][hi,g].transpose(0,2,1),rel))
    aim = y["grip_wrist"][ix[src],g]
    wrist_w = T(np.isfinite(aim).all(-1)*np.where(y["joint"][ix[src],9+hand]==4,.055,.014))
    wrist_target = T(np.nan_to_num(aim))
    wi, wg, wr = I(hi), I(g), I(rows[ix[src]])
    # Within the same load phase, suppress rapid movement of one runner
    # relative to the other on a two-foot arc. Never freeze foot separation.
    arc = np.isin(y["phase"], ["single_arc","spiral","double_arc"])
    steady = arc[:, None] & (y["role_hint"]==1) & observations["live"][ii,None]
    continuous = ~y["phase_break"][1:-1] & ~y["phase_break"][2:]
    arc3 = steady[:-2]&steady[1:-1]&steady[2:]&continuous[:,None]
    select = np.flatnonzero(arc3.any(1))
    trio = I(ii[select[:,None]+np.arange(3)])
    w_arc, w_pair = T(arc3[select]), T(arc3[select].all(1))
    body_row = I(rows[ix,None])
    # A straight arm can reach a knot and be too short at the next half
    # exposure. Constrain corrections at the dense contact clock as well.
    ticks = z["motion_state_ns"]
    samples = z["contact_curve_ns"]
    a = np.searchsorted(ticks, samples, side="right")-1
    ids = np.flatnonzero((a>=0)&(a<len(ticks)-1)&np.isin(a,wi.cpu().numpy()))
    tm = samples[ids]
    a = a[ids]
    g = y["hand_foot"][np.searchsorted(rows,ef.primary(t)[a])]
    hand, foot = g.argmax(1), g.max(1)
    pose = (wm.ProgrammeMotion.from_exposures(t,z)(tm/1.e9) if len(tm) else
            {"joints":sc["joint"][:0], "rotations":sc["rotation"][:0]})
    ix0 = np.arange(len(tm))
    J, R = pose["joints"], pose["rotations"]
    shoulder = J[ix0,16+hand]
    elbow = J[ix0,18+hand]
    wrist = J[ix0,20+hand]
    arm = rf.norm(elbow-shoulder)+rf.norm(wrist-elbow)
    local = js._mv((R[ix0,7+foot]@z["shoe_mount_basis"][foot]).transpose(0,2,1),
                   wrist-J[ix0,7+foot])
    a2 = a[:,None]+np.arange(2)
    aa, gg = I(a2), I(foot[:,None])
    rel0 = T(wrist-shoulder)
    length0 = T(arm)
    offset = T(local[:,None])
    alpha = (tm-ticks[a])/(ticks[a+1]-ticks[a])
    blend = T(np.stack([1.-alpha,alpha],1)[...,None])
    ankle0 = sc["joint"][a2,7+foot[:,None]]
    oldreach = T(ankle0 + js._mv(sc["shoe_R"][a2,foot[:,None]],local[:,None])
                 - sc["joint"][a2,1])
    # Keep a separating plane between the two rigid shoes at crossings.
    # Use a fixed plane normal from the parent, but let either shoe rotate.
    close = np.flatnonzero(observations["live"] &
                           (rf.norm(sc["joint"][:,7]-sc["joint"][:,8]) < .34))
    shell = js.assembly.exposed_boot_vertices(z,close)
    oldgear = sc["joint"][close,7:9,None] + shell @ sc["rotation"][close,7:9].swapaxes(-1,-2)
    directions, gaps = rf.separating_axes(oldgear)
    shell_local = T(shell @ z["shoe_mount_basis"])
    normals = T(directions)
    clearance = T(np.minimum(.008,gaps+.0008))
    close = I(close)
    parent_R = T(sc["shoe_R"])
    parent_A = T(sc["joint"][:,7:9])
    steady_pair = observations["stable"][1:] & observations["stable"][:-1]
    lock = observations["protect"]
    precision = T(np.where(lock,420.,np.where(observations["stable"],31.,15.)))
    angular = T(np.where(lock,24.,0.))
    linked = T(steady_pair & (observations["glide_weight"]>0))
    contour = None
    if 'reassigned' in observations and len(y.get("scans", [])):
        samples = y["scans"]
        samples = samples[observations["live"][ii[samples[:,0].astype(int)]]]
        if len(samples):
            owner, row_sel = np.unique(samples[:,:2].astype(int), axis=0, return_inverse=True)
            image_id, foot = owner.T
            pose = ii[image_id]
            faces = z['skate_mesh_faces'][np.isin(z['skate_mesh_parts'],['upper','heel_block','outsole'])]
            lines = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
            lines = np.unique(np.sort(lines,axis=1),axis=0)
            ids, pairs = np.unique(lines.flatten(), return_inverse=True)
            local = js.assembly.exposed_boot_vertices(z,pose)[np.arange(len(foot)),foot][:,ids]
            local = T(local @ z["shoe_mount_basis"][foot])
            ps, gs = I(pose), I(foot)
            row_id = I(rows[image_id,None])
            a, b = I(pairs.reshape(-1,2).T)
            ys, xs, sign = T(samples[:,2:].T[:,:,None])
            sel = I(row_sel.reshape(-1))
            outer = y['exterior'][image_id,foot]
            active_side = np.isfinite(outer).all(1)
            outside = T(np.nan_to_num(outer))
            limit = T(y['border'][image_id,foot,0,None])
            facing = T(y['border'][image_id,foot,3,None])
            active_side = T(active_side[:,None])
            web = z['skate_mesh_faces'][np.isin(z['skate_mesh_parts'],['steel_runner','toe_pick_head'])]
            bottom = z['skate_mesh_local_m'][foot][:,np.unique(web)]
            bottom = T(bottom @ z['shoe_mount_basis'][foot])

            def contour(project, ankle, rotation):
                # Compare the silhouette at the actual measured scanline.
                # Hidden tips have no pixel targets and no assumed yaw.
                shell = ankle[ps,gs,None]+local @ rotation[ps,gs].transpose(-1,-2)
                image = project(shell,row_id)
                uv = image[sel]
                p, q = uv[:,a], uv[:,b]
                start, stop = p[...,1], q[...,1]
                hit = (start < ys) != (stop < ys)
                den = torch.where(hit, stop-start, torch.ones_like(start))
                x = p[...,0]+(ys-start)*(q[...,0]-p[...,0])/den
                ext = torch.where(hit, sign*x, -1.e5).amax(1,keepdim=True)
                # A missing row is a missing silhouette. Penalize distance
                # to the measured point until there is an intersection.
                xy = torch.cat([xs,ys],1)
                alt = torch.linalg.vector_norm(uv-xy[:,None],dim=-1).amin(1,keepdim=True)
                match = cost(torch.where(hit.any(1,keepdim=True),ext-sign*xs,alt), .36)
                # Clear background to one side excludes the entire far boot,
                # but supplies no positive point on an invisible runner.
                metal = ankle[ps,gs,None]+bottom @ rotation[ps,gs].transpose(-1,-2)
                u, v = torch.cat([image,project(metal,row_id)],1).unbind(-1)
                w = torch.sigmoid((v-outside[:,0:1])*.65)*torch.sigmoid((outside[:,1:2]-v)*.65)
                over = ((u-limit)*facing-outside[:,2:3]).clamp_min(0)
                return match+cost((over*w*active_side).amax(1), 3.)

    def loss(project, hip, knee, ankle, center, rotation):
        r, c = rotation[state], center[state]
        uv = project(c[:,:,None] + marks @ r.transpose(-1,-2),row)
        blade, boot, mid = uv[:,:,:2], uv[:,:,2], uv[:,:,3]
        d = (blade-line).square().sum(-1).sum(-1)
        reversed_d = (blade.flip(2)-line).square().sum(-1).sum(-1)
        flip = (ordered==0)&(reversed_d < d)
        err = torch.where(flip[...,None,None], blade.flip(2), blade)-line
        point_error = blade.mean(2)-line.mean(2)
        terms = [cost(err,edge_w[...,None,None]),cost(point_error,mid_w[...,None]),
                 cost(mid-point,point_w[...,None]),cost(boot-ctr,center_w[...,None]),
                 cost(blade[:,:,:,1].amax(-1)-rim_y,rim_w)]
        chains = torch.cat([hip[state],knee[state],ankle[state]],1)
        terms.append(cost(project(chains,body_row)-goal,joint_w[...,None]))
        if contour is not None:
            terms.append(contour(project, ankle, rotation))
        w = ankle[wi,wg] + mv(rotation[wi,wg], wrist_offset)
        terms.append(cost(project(w,wr)-wrist_target,wrist_w[:,None]))
        change = ankle[aa,gg] + mv(rotation[aa,gg],offset) - hip[aa,0]-oldreach
        dist = torch.linalg.vector_norm(rel0+(change*blend).sum(1),dim=-1)
        terms.append(((dist-length0+.002).clamp_min(0)/.00045).square().sum())
        local_dir = mv(rotation[close].transpose(-1,-2),normals[:,None,:])
        offsets = mv(shell_local, local_dir)
        separation = ((ankle[close,1]-ankle[close,0])*normals).sum(-1)
        separation = separation+offsets[:,1].amin(-1)-offsets[:,0].amax(-1)
        terms.append(((clearance-separation).clamp_min(0)/.00055).square().sum())
        delta_a = ankle-parent_A
        terms.append(((delta_a*precision[...,None]).square()).sum() +
                     ((rotation-parent_R)*angular[...,None,None]).square().sum())
        terms.append((torch.diff(delta_a,dim=0).square().sum(-1)*linked).sum()/.004**2)
        acc = torch.diff(center[trio],n=2,dim=1)[:,0]
        terms.append(cost(acc/.009,w_arc[...,None]) +
                     cost((acc[:,0]-acc[:,1])/.010,w_pair[:,None]))
        return terms
    return loss


class Trial:
    def __init__(self, binding):
        self.binding = binding
        plan = self.plan = rf.read(binding)
        folder = binding.parent.resolve()
        data = AssetStore(Path.cwd()).data
        root = data / folder.relative_to(Path.cwd())
        self.work, self.review = root/plan["work"], root/plan["review"]
        self.work.mkdir(parents=True, exist_ok=True)
        self.review.mkdir(parents=True, exist_ok=True)
        parent = rf.read(verified(folder/plan["parent"],plan["parent_sha256"]))
        tracks = rf.read(verified(folder/plan["tracks"],plan["tracks_sha256"]))
        self.actions = verified(folder/plan["actions"],plan["actions_sha256"])
        self.lock = verified(folder/plan["camera"],parent["camera_lock_sha256"])
        _, self.t = ef.frozen_camera(self.lock)
        if (parent["programme"] != plan["programme_id"] or tracks["programme_id"] != parent["programme"]
                or tracks["camera_binding_sha256"] != parent["camera_lock_sha256"]
                or plan["time_base"] != self.t.time_base.tolist()):
            raise ValueError("Mismatched programme or clock")
        self.y = rf.load(verified(data/tracks["data_relative"]/tracks["file"], tracks["sha256"]))
        self.rows, self.ii = aligned(self.t, self.y)
        files = parent["artifacts"]
        self.parent = verified(data/files[0]["path"], files[0]["sha256"])
        self.z = rf.load(self.parent)
        self.sc = rf.load(verified(data/files[1]["path"], files[1]["sha256"]))
        ev = plan["evidence"]
        self.old = rf.load(verified(self.parent.parent/ev["file"],ev["sha256"]))
        for key in ("source_sha256", "camera_sha256"):
            if not str(self.z[key]) == str(self.y[key]) == parent[key] == tracks[key]:
                raise ValueError("Trial input mismatch " + key)
        self.ns = self.t.motion_axis().time_ns
        np.testing.assert_array_equal(self.z["motion_state_ns"], self.ns)
        self.index = window_ids(self.y, plan, len(self.ns))
        self.live = self.index >= 0
        print(self.work, len(plan["windows"]), self.live.sum(), self.live[self.ii].sum(), flush=True)

    def fit(self, steps, device):
        base = rf.blade_motion(self.t, self.z, subdivisions=1)
        obs, carries = observations(self.t,self.z,self.sc,self.y,self.plan,self.index,self.old,base)
        factors = action_loss(self.t, self.z, self.sc, self.y, obs, device)
        result = js.solve_support(self.t,self.z,self.z,self.sc,base,obs,np.zeros_like(obs["support"]),
                                  control=obs["control"],iterations=steps,device=device,action_factors=factors)
        for key in ("live","motion_ns","support","assembly_sha256","camera_sha256","source_sha256"):
            result[key] = obs[key]
        if 'fix_pelvis' in obs:
            result['fix_pelvis'] = obs['fix_pelvis']
        result.update(parent=rf.digest(self.parent),binding=rf.digest(self.binding),
                      carries=json.dumps(carries),steps=steps)
        np.savez(self.work/"update.npz",**result)
        np.savez(self.work/"factors.npz",**obs)
        print("active", self.live.sum(), "ground",obs["ground"].sum(),
              "wrist",len(obs["wrist_targets"]),flush=True)

    def replay(self, subdivisions=24, *, adjust=None, smooth=True, contacts=(), separations=(),
               free_root_gain=1., directional_reach=False, rolling_glides=()):
        z, t, ns = self.z, self.t, self.ns
        r = rf.load(self.work/"update.npz")
        if str(r["parent"]) != rf.digest(self.parent) or str(r["binding"]) != rf.digest(self.binding):
            raise ValueError("Mismatched solver step")
        np.testing.assert_array_equal(r["live"],self.live)
        # Test how much of the pelvis correction is needed to reach the
        # photographed blades. A carried wrist also constrains the trunk.
        if not 0. <= free_root_gain <= 1.:
            raise ValueError("Invalid pelvis correction gain")
        free = self.live.copy()
        for grip in json.loads(str(r["carries"])):
            a,b = grip["span_ns"]
            free[(ns>=a)&(ns<=b)] = False
        r["root_delta"][free] *= free_root_gain
        if adjust:
            scale = np.ones(len(ns))
            for part in adjust:
                ids = self.ii[interval(self.y,part)]
                flat = (np.arange(len(ns)) >= ids.min()) & (np.arange(len(ns)) <= ids.max())
                if (not 0 <= part["scale"] <= 1 or not np.all(self.live[flat]) or
                        not np.isfinite(part["fade"]) or part["fade"]<=0):
                    raise ValueError("Invalid trust region")
                dist = np.maximum(0,np.maximum(ids.min()-np.arange(len(ns)),np.arange(len(ns))-ids.max()))
                taper = .5+.5*np.cos(np.pi*np.minimum(1,dist/float(part["fade"])))
                scale = np.minimum(scale,1.-(1.-part["scale"])*taper)
            for key in ("center_delta","rotation","root_delta"):
                r[key] *= scale.reshape(-1,*([1]*(r[key].ndim-1)))
            knee = self.sc["joint"][:,4:6]
            r["knee_guide"] = knee+(r["knee_guide"]-knee)*scale[:,None,None]
            r["live"] &= scale > 0
        if contacts:
            floor = np.full_like(r["support"],-1.,dtype=float)
            for record in contacts:
                indices = self.ii[interval(self.y,record)]
                foot = "LR".index(record["foot"])
                values = np.asarray(record["clearance_mm"],float)
                if (len(indices)!=len(values) or not np.all(r["live"][indices]) or
                        not np.all(np.isfinite(values)&(values>=0))):
                    raise ValueError("Bad reviewed clearance")
                floor[indices,foot] = values*.001
                r["support"][indices,foot] = np.where(values>0,0.,.72)
            r["floor_height"] = floor
        x = js.reacquire_support(t,z,r)
        for carry in json.loads(str(r["carries"])):
            x = rf.carry_grasp(t,z,x,**carry)
        for key in ("local_quaternion", "pelvis_world_m"):
            np.testing.assert_allclose(x[key][~r["live"]],z[key][~r["live"]],rtol=0.,atol=1.e-12)
            x[key][~r["live"]] = z[key][~r["live"]]
        frames = t.frame[ef.primary(t)]
        renewed = self.plan.get("renew_contacts",False)
        if smooth:
            kin = rf.blade_motion(t,x,subdivisions=1)
            # A transfer may keep both blades very close to the ice. Let
            # either skate glide without imposing contact or changing pitch.
            ground = abs(kin["height_mm"]) < (3. if renewed else 1.3)
            protected = np.zeros_like(ground)
            for win in self.plan["rolling"]:
                lo,hi = win["frame_range"]
                protected[(frames>=lo)&(frames<=hi),"LR".index(win["foot"])] = True
            use = (ground[1:] & ground[:-1] & kin["pair"][:,None] &
                   (r["live"][:-1]&r["live"][1:])[:,None] &
                   (rf.norm(kin["turn_deg"]) < (75 if renewed else 32)) &
                   ~(protected[1:] | protected[:-1]))
            for _ in range(4 if renewed else 2):
                delta = rf.glide_offsets(t,x,use,protected,max_mm=8.,damping=.055,smooth=.055,
                                         directional_reach=directional_reach)
                x = rf.offset_ankles(t,x,delta)
        # Collision checks apply even in a position-only contact probe.
        for record in separations:
            ids = self.ii[interval(self.y,record)]
            span = int(record["fade"])
            if (span<=0 or span!=record["fade"] or ids.min()<span or ids.max()+span>=len(ns)
                    or not np.all(r["live"][ids.min()-span:ids.max()+span+1])
                    or not np.isfinite(record["offset_mm"]) or record["offset_mm"]<0):
                raise ValueError("Invalid separation or fade outside trial")
            x = separate_shoes(t,x,ids,record)
        if smooth:
            for _ in range(2):
                x = rf.glide_tangents(t,x,use,samples=4,reg=.0018,limit=2.,reviewed=use)
        # Correct only the intervention and its Hermite neighbours. Retain
        # the parent's full-resolution contact curves in all other spans.
        from scipy.ndimage import binary_dilation
        expanded = binary_dilation(r["live"],iterations=3)
        change = expanded[:-1] & expanded[1:]
        x = ef.between_exposure_clearance(t,x,sub=subdivisions,margin_m=.000001,intervals=change)
        x = restore_intervals(z,x,change)
        rolling = []
        for turn in self.plan.get("rolling",[]):
            a,b = turn["frame_range"]
            window = r["live"][(frames>=a)&(frames<=b)]
            if window.any() and not window.all():
                raise ValueError("Cannot split a rolling support interval")
            if window.all():
                rolling.append(turn)
        # Unlike a pre-protected parent pivot these turns have new contact
        # positions. Fit their intervening path only after the knot solve.
        for turn in rolling_glides:
            ids = interval(self.y,turn)
            g = 'LR'.index(turn["foot"])
            if (not renewed or not smooth or not np.all(r["live"][self.ii[ids]]) or
                    np.any(self.y["role_hint"][ids,g]==0) or
                    np.any(self.y["role_hint"][ids[1:-1],g]!=1)):
                raise ValueError("Expected a continuous reviewed glide")
            rolling.append(turn)
        if rolling:
            x = rf.rolling_support(t,x,rolling,subdivisions)
        x["clearance_substeps"] = np.asarray(subdivisions)
        for k in ("solution_recipe_sha256","fitted_sha256","detail_binding_sha256"):
            x.pop(k,None)
        x["trial_source_sha256"] = r["parent"]
        x["trial_plan_sha256"] = r["binding"]
        x["trial_update_sha256"] = rf.digest(self.work/"update.npz")
        x["trial_scale_json"] = json.dumps(adjust or [],sort_keys=True)
        x["trial_free_root_gain"] = np.asarray(free_root_gain)
        x["trial_directional_reach"] = np.asarray(directional_reach)
        x["trial_contact_json"] = json.dumps([contacts,separations],sort_keys=True)
        if renewed:
            x["trial_rolling_glides_json"] = json.dumps(rolling_glides,sort_keys=True)
            x["trial_smooth"] = np.asarray(smooth)
        x["trial_edited"] = r["live"]
        return x


def separate_shoes(t,x,ids,record):
    """Separate a pair along a measured support plane without lifting either blade."""
    st = wm.ProgrammeMotion.from_exposures(t,x)(x["motion_state_ns"][ids]/1e9)
    mesh = js.assembly.exposed_boot_vertices(x,ids)
    gear = (st["joints"][:,7:9,None]+mesh@st["rotations"][:,7:9].swapaxes(-1,-2))
    normal = rf.separating_axes(gear)[0].mean(0)[:2]
    if rf.norm(normal)<.25:
        raise ValueError("Unresolved horizontal separating direction")
    g = "LR".index(record["foot"])
    delta = np.zeros((len(x["motion_state_ns"]),2,3))
    width = float(record["fade"])
    distance = np.maximum(0,np.maximum(ids.min()-np.arange(len(delta)),np.arange(len(delta))-ids.max()))
    strength = .5+.5*np.cos(np.pi*np.minimum(1,distance/width))
    delta[:,g,:2] = (strength*record["offset_mm"]*.001*(2*g-1))[:,None]*normal/rf.norm(normal)
    return rf.offset_ankles(t,x,delta)


def restore_intervals(parent, candidate, change):
    """Splice stance corrections only at unmodified, shared motion knots."""
    ns = parent["motion_state_ns"]
    np.testing.assert_array_equal(ns,candidate["motion_state_ns"])
    if change.dtype.kind != 'b' or change.shape != (len(ns)-1,) or len(ns)<2:
        raise ValueError("One boolean per motion interval is required")
    keep = np.r_[False,change] & np.r_[change,False]

    def select(packet, new):
        t = packet.get("stance_ik_curve_ns", ns)
        if not np.all(np.isin(ns,t)) or t.min()<ns[0] or t.max()>ns[-1] or np.any(t[1:]<=t[:-1]):
            raise ValueError("Inconsistent stance knot clock")
        p = np.searchsorted(ns,t)
        use = np.where(t==ns[p],keep[p],change[p-1])
        return t,use==new

    t0,u0 = select(parent,False)
    t1,u1 = select(candidate,True)
    both = np.r_[t0[u0],t1[u1]]
    ids = np.argsort(both)
    if np.any(np.diff(both[ids])<=0):
        raise ValueError("Duplicate contact knot")
    out = dict(candidate,stance_ik_curve_ns=both[ids])
    for name in ("stance_ik_curve_delta","stance_ik_curve_rate"):
        a = parent[name][u0] if name in parent else np.zeros((u0.sum(),6,4))
        b = candidate[name][u1] if name in candidate else np.zeros((u1.sum(),6,4))
        out[name] = np.concatenate((a,b))[ids]
    return out


def sweep(trial, path, subdivisions, workers):
    """Check knots, interpolated mount and adjacent unedited intervals."""
    from concurrent.futures import ProcessPoolExecutor
    from scipy.ndimage import binary_dilation
    use = binary_dilation(trial.live,iterations=5)
    ranges = np.flatnonzero(np.diff(np.r_[False,use,False])).reshape(-1,2)
    jobs = []
    for a,b in ranges:
        for i in range(a,b-1,55):
            jobs.append((trial.lock,path,int(i),int(min(b-1,i+55)),subdivisions))
    count = 0
    low, failures = np.inf, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(rf.check_range,*job) for job in jobs]
        for task in pending:
            res = task.result()
            count += res["n"]-1
            low = min(low,res["low"])
            for key, values in res["hits"].items():
                failures.setdefault(key,[]).extend(values)
    out = dict(sha256=rf.digest(path),ranges=ranges.tolist(),subdivisions=subdivisions,
               count=int(count+len(ranges)),low_mm=float(1000*low),hits=failures)
    (trial.review/"geometry.json").write_text(json.dumps(out,indent=2),"utf8")
    print("sweep",out["count"],low*1000,[(k,len(v)) for k,v in failures.items()])
    if failures:
        raise ValueError("Review physical sweep failures")


def render(trial,path):
    """Full frames, with preview status on changed and unchanged sections."""
    import av
    from fractions import Fraction
    from . import exposure_body_review as rev
    data = AssetStore(Path.cwd()).data
    t = trial.t
    cfg = rf.read(trial.actions)
    prev = rf.read(trial.binding.parent/trial.plan["parent"])
    mix = next(item for item in prev["artifacts"] if item["path"].endswith("_display_mix.json"))
    alpha = {int(k):v for k,v in rf.read(verified(data/mix["path"],mix["sha256"])).items()}
    x = rf.load(path)
    verified(path,rf.read(trial.review/"geometry.json")["sha256"])
    source = verified(data/cfg["analysis_stream"],cfg["source_sha256"])
    with av.open(str(source)) as container:
        source_rate = container.streams.video[0].guessed_rate
    if not source_rate:
        raise ValueError("Expected the native stream rate for presentation output")
    target = rev.surface_hot_cache(t,x,path,data/"cache"/"body_surfaces")
    notes = {}
    trajectory = rf.load(trial.work/(path.stem+"_traj.npz"))
    inferred = trajectory.get("lower_body_inferred", np.zeros(len(trial.live),bool))
    for frame,k in zip(t.frame,t.motion_axis().row_to_state):
        notes[int(frame)] = ("B  /  "+trial.plan["windows"][trial.index[k]]["name"].replace("_"," ").upper()
                             if x["trial_edited"][k] else "BASE")
        if inferred[k]:
            notes[int(frame)] += " / LEGS INFERRED"
    rev.render(t,x,np.load(target,mmap_mode="r"),source,trial.work/"render.mp4",
               rate=source_rate,notes=notes,trajectory=trajectory,
               overlay_opacity=alpha,motion_pair=(trial.work/"marked.mp4",trial.work/"clean.mp4",
                                                  Fraction(*map(int,t.motion_rate))))


def compare(trial, path):
    """Audit a common set of native observations, including disputed A2 readings."""
    import csv
    t, y, z, ii, rows = trial.t, trial.y, trial.z, trial.ii, trial.rows
    x = rf.load(path)
    scores = [trial.sc, rf.load(path.with_name(path.stem+"_score.npz"))]
    kin = [rf.blade_motion(t, u, subdivisions=4) for u in (z,x)]
    np.testing.assert_array_equal(scores[0]["obs"],scores[1]["obs"])
    np.testing.assert_array_equal(x["trial_plan_sha256"],rf.digest(trial.binding))
    for key in ("shoe_mount_basis","shoe_anchor_local_m","skate_mesh_local_m","skate_edge_local_m"):
        np.testing.assert_array_equal(z[key],x[key])
    for key in ("joint","rotation"):
        np.testing.assert_allclose(scores[0][key][~trial.live],scores[1][key][~trial.live],atol=1.e-10,rtol=0)
    direct = y["motion_origin"] == 1
    ref = y["motion_blade"]
    direction = ref[:,:,1]-ref[:,:,0]
    length = rf.norm(direction)
    unit = direction/np.maximum(length[...,None],1.e-8)
    segment = z["skate_edge_local_m"].mean(1)[:,[0,-1]]
    def residual(sc):
        xyz = sc["joint"][:,7:9,None]+segment @ sc["rotation"][:,7:9].swapaxes(-1,-2)
        pr = np.array([project_optical(t.c[r], xyz[k].reshape(-1,3)).reshape(2,2,2)
                       for r,k in zip(rows,ii)])
        delta, alt = pr-ref, pr[:,:,::-1]-ref
        flip = ~y["motion_ordered"] & ((alt**2).sum((-1,-2))<(delta**2).sum((-1,-2)))
        delta = np.where(flip[...,None,None],alt,delta)
        center = delta.mean(2)
        return rf.norm(delta), np.abs((center*unit).sum(-1)), rf.norm(center)
    err = [residual(sc) for sc in scores]
    def summary(d):
        a = d[np.isfinite(d)]
        if not len(a):
            return {"n":0}
        return dict(n=int(len(a)),p50=float(np.median(a)),p95=float(np.percentile(a,95)),
                    mean=float(a.mean()),max=float(a.max()),sum=float(a.sum()),
                    gt5=int((a>5).sum()),gt20=int((a>20).sum()))
    def grounded(m):
        g = np.abs(m["height_mm"]) < 3.
        return g[1:] & g[:-1] & (np.abs(m["mid_height_mm"]) < 3.)
    def measure(states):
        mask = states[ii,None] & direct
        pair = (states[1:] & states[:-1] & kin[0]["pair"])[:,None]
        common = pair & grounded(kin[0]) & grounded(kin[1])
        smooth = common & (rf.norm(kin[0]["turn_deg"]) < 10.) & (kin[0]["delta_mm"][:,:,1] > 40.)
        triple = smooth[1:] & smooth[:-1]
        body = states[ii,None] & (scores[0]["obs"][rows,:,2]>.45)
        out = {}
        for label, m, sc, (edge, along, ctr) in zip(("parent","trial"), kin, scores, err):
            out[label] = dict(edge_px=summary(edge[mask]), along_px=summary(along[mask & (length>20)]),
                              center_px=summary(ctr[mask]), body_px=summary(sc["associated_error"][rows][body]),
                              lower_px=summary(sc["associated_error"][rows,11:][body[:,11:]]),
                              side_mm=summary(m["side_sum_mm"][common]),
                              glide_mm=summary(m["side_sum_mm"][smooth]),
                              own_side_mm=summary(m["side_sum_mm"][pair & grounded(m)]),
                              departure_mm=summary(m["departure_mm"][:,:,1][triple]),
                              ankle_deg=summary(m["ankle_departure_deg"][triple]))
        out["states"] = int(states.sum())
        out["edited"] = int(x["trial_edited"][states].sum())
        a,b = [point[0][mask] for point in err]
        out.update(improved4=int((b<a-4).sum()),worse4=int((b>a+4).sum()))
        return out
    groups = {}
    for i, w in enumerate(trial.plan["windows"]):
        groups[w["name"]] = measure(trial.index==i)
    out = dict(sha256=rf.digest(path),parent_sha256=rf.digest(trial.parent),
               windows=groups,total=measure(trial.live))
    (trial.review/"comparison.json").write_text(json.dumps(out,indent=2,allow_nan=False),"utf8")
    mode = rf.load(trial.work/"factors.npz")["mode"]
    with (trial.review/"foot_check.csv").open("w",newline="",encoding="utf-8-sig") as f:
        keys = ["name","frame","pts","motion_ns","foot","origin","mode","edited","ordered"]
        keys += [label+"_"+key for label in ("parent","trial") for key in
                 ("end0_px","end1_px","along_px","center_px","height_mm","next_side_mm")]
        writer = csv.writer(f)
        writer.writerow(keys)
        for r,g in zip(*np.nonzero(np.broadcast_to(trial.live[ii,None],direct.shape))):
            k = ii[r]
            line = [trial.plan["windows"][trial.index[k]]["name"],y["frame"][r],y["pts"][r],trial.ns[k],
                    "LR"[g],y["motion_origin"][r,g],mode[r,g],int(x["trial_edited"][k]),
                    int(y["motion_ordered"][r,g])]
            for m, (edge, along, ctr) in zip(kin,err):
                line.extend([*edge[r,g],along[r,g],ctr[r,g]] if direct[r,g] else [""]*4)
                line.append(m["height_mm"][k,g])
                line.append(m["side_sum_mm"][k,g] if k<len(m["pair"]) and m["pair"][k] else "")
            writer.writerow(line)
    print("trial comparison",out["total"]["states"],out["total"]["edited"])


def runner_reach(camera, hip, length, ends, uv):
    """Necessary reach test, independent of depth, pitch and toe ordering.

    A physical endpoint cannot be farther from the hip than thigh + shin +
    its distance to the ankle. Use a full line (even more permissive than a
    ray) and allow the two endpoints to choose independent depths. Positive
    excess contradicts at least one input. Negative excess proves nothing.
    """
    from rinkspace.rink_optics import plane_rays
    origin = camera[:3]
    uv = np.asarray(uv,float)
    radii = length + rf.norm(ends)
    angle = np.arange(32) * (2*np.pi/32)
    delta = np.vstack([np.zeros(2),5.*np.stack([np.cos(angle),np.sin(angle)],1)])
    points = (uv[:,None]+delta).reshape(-1,2)
    xy = plane_rays(camera,points,z=origin[2]-1.)
    ray = np.column_stack([xy-origin[:2],-np.ones(len(xy))])
    up = ~np.isfinite(ray).all(1)
    if up.any():
        ray[up,:2] = plane_rays(camera,points[up],z=origin[2]+1.)-origin[:2]
        ray[up,2] = 1.
    if not np.isfinite(ray).all():
        raise ValueError("Cannot invert camera at runner endpoint")
    distance = rf.norm(np.cross(hip-origin,ray/rf.norm(ray)[:,None])).reshape(2,-1)
    def excess(d):
        return 1000*min((d-radii).max(),(d[::-1]-radii).max())
    return excess(distance[:,0]),excess(distance.min(1))


def reach_audit(trial, candidate):
    """Check all directly located segments, including unedited windows."""
    import csv
    y, ii = trial.y, trial.ii
    mo = wm.ProgrammeMotion.from_exposures(trial.t,candidate)
    joint = mo(mo.times)['joints']
    hip, knee, ankle = joint[:,1:3],joint[:,4:6],joint[:,7:9]
    length = rf.norm(hip-knee) + rf.norm(knee-ankle)
    slack = length-rf.norm(hip-ankle)
    ends = candidate['skate_edge_local_m'].mean(1)[:,[0,-1]]
    records = []
    for i,g in zip(*np.where(y['motion_origin']==1)):
        k = ii[i]
        c = trial.t.c[trial.rows[i]]
        a,b = runner_reach(c,hip[k,g],length[k,g],ends[g],y['motion_blade'][i,g])
        records.append(dict(frame=int(y['frame'][i]),pts=int(y['pts'][i]),foot='LR'[g],
                            state=int(k),trial=int(trial.live[k]),contact=int(y['role_hint'][i,g]),
                            profile_alert=int(y['profile_alert'][i,g]),slack_mm=round(1000*slack[k,g],3),
                            excess_mm=round(a,3),sampled_5px_mm=round(b,3)))
    if not records:
        return dict(count=0)
    with (trial.review/'reach.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    return dict(count=len(records),outside=int(sum(r['excess_mm']>0 for r in records)),
                outside_5px=int(sum(r['sampled_5px_mm']>0 for r in records)))


def lower_probe(trial, path):
    """Paired crops, runner errors and contact checks for reviewed windows."""
    import csv
    from fractions import Fraction
    import av
    import cv2
    from rinkspace.review.exposure_review import review_writer
    from . import exposure_image_tracks as im
    t, y, r, ii = trial.t, trial.y, trial.rows, trial.ii
    geometry = rf.read(trial.review/"geometry.json")
    candidate = rf.load(verified(path,geometry["sha256"]))
    if geometry["hits"] or str(candidate["trial_plan_sha256"]) != rf.digest(trial.binding):
        raise ValueError("Probe requires checked current geometry")
    parent = trial.z
    selected = np.flatnonzero(trial.live[ii])
    kk = ii[selected]
    if np.any(np.diff(kk) <= 0):
        raise ValueError("Use distinct increasing motion times for paired crop film")
    upper = np.setdiff1d(np.arange(parent["local_quaternion"].shape[1]), [1,2,4,5,7,8])
    np.testing.assert_array_equal(parent["pelvis_world_m"],candidate["pelvis_world_m"])
    np.testing.assert_array_equal(parent["local_quaternion"][:,upper],candidate["local_quaternion"][:,upper])
    np.testing.assert_array_equal(parent["local_quaternion"][~trial.live],candidate["local_quaternion"][~trial.live])
    for k in ("camera_sha256","source_sha256","motion_state_ns","skate_mesh_local_m"):
        np.testing.assert_array_equal(parent[k],candidate[k])
    q = t.c[r[selected]]
    shell = np.isin(parent["skate_mesh_parts"], ['upper','heel_block','outsole'])
    faces = parent["skate_mesh_faces"][shell]
    seg = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]])
    def project(x):
        return np.array([project_optical(view,p.reshape(-1,3)).reshape(*p.shape[:-1],2)
                         for view,p in zip(q,x)])
    def sample(z):
        motion = wm.ProgrammeMotion.from_exposures(t,z)
        pose = motion(motion.times[kk])
        joint, rot = pose["joints"][:,7:9,None],pose["rotations"][:,7:9].swapaxes(-1,-2)
        boot = project(joint+js.assembly.exposed_boot_vertices(z,kk)@rot)
        blade = project(joint+z["skate_edge_local_m"].mean(1)@rot)
        delta = blade[:,:,[0,-1]]-y["motion_blade"][selected]
        rev = blade[:,:,[-1,0]]-y["motion_blade"][selected]
        # Report both metrics. A small unordered error can conceal reversed toes.
        pair, flipped = rf.norm(delta).mean(-1), rf.norm(rev).mean(-1)
        err = np.minimum(pair, flipped)
        ordered = np.where(y["motion_ordered"][selected],pair,err)
        hist = rf.blade_motion(t,z,subdivisions=4)
        return boot,blade,err,ordered,hist["height_mm"][kk],hist
    old,new = sample(parent),sample(candidate)
    primary = y["motion_origin"][selected] == 1
    reviewed = y["reviewed_contact"][selected,None]
    yes = reviewed & (y["role_hint"][selected]==1)
    no = reviewed & (y["role_hint"][selected]==0)
    def stats(v):
        return dict(n=int(v.size),median=float(np.median(v)),p95=float(np.percentile(v,95))) if v.size else dict(n=0)
    def summary(group):
        m = primary & group[:,None]
        return [dict(unordered_px=stats(sample[2][m]), literal_px=stats(sample[3][m]),
                     ground_above_3mm=int((yes & (sample[4]>3) & group[:,None]).sum()),
                     free_below_3mm=int((no & (sample[4]<3) & group[:,None]).sum()))
                for sample in (old,new)]
    pairs = (trial.live[1:] & trial.live[:-1] & old[5]["pair"])[:,None]
    same = pairs & (old[5]['height_mm'][1:]<3) & (old[5]['height_mm'][:-1]<3)
    same &= (new[5]['height_mm'][1:]<3) & (new[5]['height_mm'][:-1]<3)
    # Retain mismatches on automatic decisions and on newly seated blades.
    # Restricting validation to the intersection of two fits would hide them.
    roles = y["role_hint"][selected]
    def contacts(s):
        h = s[4]
        seated = (roles==1)
        both = (seated[1:] & seated[:-1] & (np.diff(kk)==1)[:,None]
                & s[5]['pair'][kk[:-1],None])
        return dict(on=int(seated.sum()),off=int((roles==0).sum()),unclear=int((roles<0).sum()),
                    ground_above_3mm=int((seated & (h>3.)).sum()),
                    free_below_3mm=int(((roles==0) & (h<3.)).sum()),
                    expected_pair=int(both.sum()),missing_pair=int((both & ((h[:-1]>3.) | (h[1:]>3.))).sum()),
                    seated_interval_drift_mm=stats(s[5]['side_sum_mm'][kk[:-1]][both & (h[:-1]<3.) & (h[1:]<3.)]))
    data = dict(input_sha256=rf.digest(trial.binding), parameter_sha256=rf.digest(path),
                exposure_count=len(selected), reviewed_ground=int(yes.sum()),reviewed_free=int(no.sum()),
                all_windows=summary(np.ones(len(kk),bool)), ordered_by=['parent','probe'],
                windows={w["name"]:summary(trial.index[kk]==i) for i,w in enumerate(trial.plan['windows'])},
                same_contact_drift_mm=[stats(s[5]['side_sum_mm'][same]) for s in (old,new)],
                all_decisions=[contacts(s) for s in (old,new)],
                pelvis_changed=False, upper_changed=False, partial=[],
                reach=reach_audit(trial,candidate))
    scans = y["scans"]
    for i in np.unique(scans[:,0].astype(int)):
        j = np.searchsorted(selected,i)
        if j >= len(kk) or selected[j]!=i:
            continue
        for g in (0,1):
            m = scans[(scans[:,0]==i)&(scans[:,1]==g)]
            if not len(m):
                continue
            obs = dict(frame=int(y['frame'][i]),foot='LR'[g],rows=len(m))
            for name,s in zip(('old','new'),(old,new)):
                p,b = s[0][j,g,seg].transpose(1,0,2)
                yy = m[:,2:3]
                hit = (p[:,1]<yy)!=(b[:,1]<yy)
                den = np.where(hit,b[:,1]-p[:,1],1.)
                u = p[:,0]+(yy-p[:,1])*(b[:,0]-p[:,0])/den
                visible = hit.any(1)
                delta = np.where(hit,u*m[:,4:],-np.inf).max(1)-m[:,3]*m[:,4]
                obs[name] = dict(missing=int((~visible).sum()),signed_px=float(np.median(delta[visible])),
                                 abs_px=stats(abs(delta[visible])))
            data['partial'].append(obs)
    cols = (('left','L'),('right','R'))
    fields = []
    for j,i in enumerate(selected):
        for g,(_,letter) in enumerate(cols):
            entry = dict(clip_tick=j,state=int(kk[j]),frame=y['frame'][i],pts=y['pts'][i],
                         time=im.timecode(y['pts'][i],t.time_base), foot=letter,
                         load=y['load_side'][i],contact=y['role_hint'][i,g],
                         decision_source=y['decision_source'][i],
                         source=y['origin_codes'][y['motion_origin'][i,g]])
            for name,s in zip(('old','new'),(old,new)):
                entry[name+'_height_mm'] = round(s[4][j,g],3)
                entry[name+'_mean_px'] = round(s[2][j,g],3) if primary[j,g] else ''
                entry[name+'_ordered_px'] = round(s[3][j,g],3) if primary[j,g] else ''
                entry[name+'_next_drift_mm'] = (round(s[5]['side_sum_mm'][kk[j],g],3)
                       if kk[j]<len(same) and same[kk[j],g] else '')
            fields.append(entry)
    with (trial.review/'probe.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(fields[0]))
        writer.writeheader()
        writer.writerows(fields)
    (trial.review/'probe.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf8')
    print(data['all_windows'],data['same_contact_drift_mm'],flush=True)
    # The clip clock is an index within this short montage. Each original
    # image is retrieved by its integer PTS and labelled in the source clock.
    video = trial.review/'contact_probe.mp4'
    source = AssetStore(Path.cwd()).data/rf.read(trial.actions)['analysis_stream']
    frames = im.source_sequence(verified(source,str(parent['source_sha256'])), y['pts'][selected], t.time_base)
    fps = Fraction(*map(int,t.motion_rate))
    base = tuple(map(int,t.time_base))
    label = lambda s,w,c=(225,235,241): im.text_tile(s,c,w,24)
    header = np.hstack([label(s,640) for s in ('原画','原三维工作版','下肢接触试算')])
    marks = [label(n,158,im.SIDES[g]) for g,n in enumerate(['左脚  橙','右脚  蓝'])]
    codes = ['待定','离冰','触冰']
    with review_writer(video,(1920,1080),time_base=base,rate=fps,cq=16) as writer:
        for j,raw in enumerate(frames):
            i=selected[j]
            canvas=np.empty_like(raw)
            canvas[:]=im.INK
            time=im.timecode(y['pts'][i],t.time_base)
            k=trial.index[kk[j]]
            cv2.putText(canvas,f'{k+1:02} / {len(trial.plan["windows"])}     {time}    F{y["frame"][i]}    {y["shot"][i]}',
                        (12,37),0,.86,(239,232,223),2,16)
            left,right=y['role_hint'][i]+1
            role={'L':'左支撑','R':'右支撑','?':'承重待定','both':'双刀接触','none':'非滑行'}[y['load_side'][i]]
            info=f"{y['phase_cn'][i]}      {role}      左{codes[left]}   右{codes[right]}      轮廓含遮挡部分"
            canvas[7:45,740:]=label(info,1180)
            canvas[50:88]=header
            for g in (0,1):
                focus=y['motion_center'][i,g]
                if not np.isfinite(focus).all():
                    focus=old[0][j,g].mean(0)
                span=np.clip(np.linalg.norm(np.ptp(old[0][j,g],axis=0))*2.,151,395)
                scale=640./span
                off=np.array([320.,246.])-scale*focus
                M=np.column_stack([np.eye(2)*scale,off])
                chip=cv2.warpAffine(raw,M,(638,492),borderValue=im.INK)
                top=90+g*495
                for col,layer in enumerate((None,old,new)):
                    img=chip.copy()
                    if layer is not None:
                        for side in (1-g,g):
                            mesh=np.rint(layer[0][j,side]*scale+off).astype('i')
                            if (mesh.max(0)<0).any() or (mesh.min(0)>[638,492]).any():
                                continue
                            mask=np.zeros(img.shape[:2],np.uint8)
                            for face in mesh[faces]:
                                cv2.fillConvexPoly(mask,face,1)
                            contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                            cv2.drawContours(img,contours,-1,im.SIDES[side],2,16)
                            line=np.rint(layer[1][j,side]*scale+off).astype('i')
                            cv2.polylines(img,[line],False,im.INK,5,16)
                            cv2.polylines(img,[line],False,im.SIDES[side],2,16)
                    canvas[top:top+492,col*640:col*640+638]=img
                canvas[top:top+38,:158]=marks[g]
            writer(round(j/fps/Fraction(*base)),canvas)
    with av.open(str(video)) as movie:
        decoded = [frame.pts*frame.time_base for frame in movie.decode(video=0)]
    if decoded != [j/fps for j in range(len(kk))]:
        raise ValueError("Review clock mismatch")
    print(video,len(decoded))


def material_intervals(motion, indices, subdivisions):
    """Keep the height extrema too. Grounded knots can hide an airborne turn."""
    if subdivisions < 1:
        raise ValueError("Positive integration steps required")
    z = motion.packet
    face = np.isin(z["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])
    mesh = z["skate_mesh_local_m"][:, np.unique(z["skate_mesh_faces"][face])]
    # For every substep, find the lowest material point halfway through, then
    # measure displacement of that same vertex at both ends of the substep.
    frac = np.linspace(0., 1., 2 * subdivisions + 1)
    out = np.empty((len(indices), 2, 4))
    batch = max(1, 3200 // len(frac))
    for start in range(0, len(indices), batch):
        ids = indices[start:start+batch]
        width = motion.times[ids+1] - motion.times[ids]
        ts = motion.times[ids, None] + width[:, None]*frac
        u = motion(ts.ravel())
        pos = u["joints"][:, 7:9].reshape(len(ids), len(frac), 2, 3)
        rot = u["rotations"][:, 7:9].reshape(len(ids), len(frac), 2, 3, 3)
        level = np.einsum("itfj,fvj->itfv", rot[:, :, :, 2], mesh)
        vertex = mesh[np.arange(2), level[:, 1::2].argmin(-1)]
        low = (pos[..., 2] + level.min(-1))*1000.
        dp = np.diff(pos[:, ::2], axis=1) + np.einsum(
            "itfkj,itfj->itfk", np.diff(rot[:, ::2], axis=1), vertex)
        normal = (rot[:, 1::2] @ z["shoe_mount_basis"])[..., :2, 1]
        side = np.abs((dp[..., :2]*normal).sum(-1)) / np.maximum(rf.norm(normal), 1.e-12)
        out[start:start+len(ids)] = np.stack(
            [side.sum(1)*1000., low.max(1), low.min(1),
             side.max(1)*subdivisions/width[:, None]], -1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite contact sample")
    return out


def audit_intervals(trial, path, subdivisions):
    """Compare like-for-like blade pairs and all expected continuous contacts."""
    import csv
    geom = rf.read(trial.review/"geometry.json")
    if geom["hits"] or geom["sha256"] != rf.digest(path):
        raise ValueError("Sweep the current physical probe before comparing its intervals")
    y = trial.y
    which = np.searchsorted(trial.rows, ef.primary(trial.t))
    shot = y["shot"][which]
    step = round(1.e9*float(trial.t.motion_rate[1])/float(trial.t.motion_rate[0]))
    ids = np.flatnonzero(trial.live[1:] & trial.live[:-1] &
                         (np.diff(trial.ns) == step) & (shot[1:] == shot[:-1]))
    if not len(ids):
        raise ValueError("No adjacent exposures from the same camera in trial")
    src = which[ids]
    dst = which[ids+1]
    aim = (y["role_hint"][src] == 1) & (y["role_hint"][dst] == 1)
    parent, candidate = (material_intervals(wm.ProgrammeMotion.from_exposures(trial.t, z),
                                            ids, subdivisions)
                         for z in (trial.z, rf.load(path)))
    both = (parent[..., 1] < 3.) & (candidate[..., 1] < 3.)
    rows = []
    for k, (i, j) in enumerate(zip(src, dst)):
        for g in (0, 1):
            row = dict(frame=y["frame"][i], next_frame=y["frame"][j], pts=y["pts"][i],
                       foot="LR"[g], contact=y["role_hint"][i, g], next_contact=y["role_hint"][j, g])
            for name, a in (("parent", parent), ("trial", candidate)):
                for key, val in zip(("side_mm", "high_mm", "low_mm", "peak_mps"), a[k, g]):
                    row[name+"_"+key] = round(val, 5)
            rows.append(row)
    with (trial.review/"intervals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def pct(x):
        return np.round(np.percentile(x, [50, 95, 100]), 4).tolist() if x.size else []

    report = dict(input=geom["sha256"], steps=subdivisions, pairs=len(ids),
                  common=int(both.sum()), percentiles=[50, 95, 100],
                  parent=pct(parent[..., 0][both]), trial=pct(candidate[..., 0][both]),
                  expected=int(aim.sum()), high_over_3=int((candidate[..., 1][aim] > 3.).sum()),
                  high_mm=pct(candidate[..., 1][aim]), side_mm=pct(candidate[..., 0][aim]))
    (trial.review/"intervals.json").write_text(json.dumps(report, indent=2), "utf8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding",type=Path)
    parser.add_argument("stage",choices=["fit","replay","sweep","assess","compare","film","lower-probe","intervals"])
    parser.add_argument("--iterations",type=int)
    parser.add_argument("--recipe",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--subdivisions",type=int)
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    trial = Trial(args.binding)
    name = trial.plan.get("trial_name", "body_trial_b")
    path = trial.work/(name+".npz")
    if args.stage=="fit":
        trial.fit(args.iterations or trial.plan["iterations"],args.device)
    elif args.stage=="replay":
        x = trial.replay(args.subdivisions or 200,**rf.read(args.recipe or trial.work/"replay.json"))
        np.savez(path,**x)
    elif args.stage=="sweep":
        sweep(trial,path,args.subdivisions or 400,args.workers)
    elif args.stage=="intervals":
        audit_intervals(trial,path,args.subdivisions or 400)
    elif args.stage=="assess":
        engine = rf.ExposurePass(trial.actions)
        engine.work = trial.work
        engine.assess(name)
    elif args.stage=="compare":
        compare(trial,path)
    elif args.stage=="lower-probe":
        lower_probe(trial,path)
    else:
        render(trial,path)


if __name__=="__main__":
    main()

