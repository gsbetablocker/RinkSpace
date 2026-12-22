"""Registered shoe and support refinement on the exposure motion clock."""
import numpy as np
from scipy.spatial.transform import Rotation
from . import exposure_body_fit as ef
from . import programme_world_motion as wm
from . import programme_skate_assembly as assembly


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _geometry(packet):
    basis = packet["shoe_mount_basis"]
    origin = packet["shoe_anchor_local_m"]
    mask = np.isin(packet["skate_mesh_parts"], ["steel_runner", "toe_pick_head"])
    ids = np.unique(packet["skate_mesh_faces"][mask])
    blade = packet["skate_mesh_local_m"][:, ids] @ basis + origin[:, None]
    return basis, origin, blade


def reconstruct(parent, mounted, correction, *, floor=.00006):
    """Reconstruct the material centres and solve bone-length preserving IK.

    The two packets may differ in last and mount. They must describe the
    same motion times, camera, footage, shaped body and observation ordering.
    """
    from .programme_anatomical_boot import reseat
    from .programme_source_steel import registered_web
    for key in ("motion_state_ns", "camera_sha256", "source_sha256",
                "rest", "key_association", "parents", "betas"):
        np.testing.assert_array_equal(parent[key], mounted[key])
    count = len(parent["motion_state_ns"])
    n = (count, 2, 3)
    for key, shape in (("rotation", n), ("center_delta", n), ("knee_guide", n),
                       ("root_delta", (count,3))):
        if correction[key].shape != shape or not np.isfinite(correction[key]).all():
            raise ValueError("Invalid support correction " + key)
    if not np.isfinite(floor) or floor < 0.:
        raise ValueError("Invalid ice level")
    V = wm.quat_matrices(parent["local_quaternion"])
    J, R, _, _ = wm.evaluate_fk(parent["pelvis_world_m"], V, parent, parent["mount_local_m"])
    Q = R[:, 7:9] @ parent["shoe_mount_basis"]
    old = registered_web(parent, [.5])[0][0]
    center = J[:, 7:9] + _mv(Q, old-parent["shoe_anchor_local_m"])
    rotation = Rotation.from_rotvec(correction["rotation"].reshape(-1,3))
    Q = Q @ rotation.as_matrix().reshape(count,2,3,3)
    basis, origin, _ = _geometry(mounted)
    new = registered_web(mounted,[.5])[0][0]
    A = Q @ basis.transpose(0,2,1)
    target = center+correction["center_delta"]+_mv(Q,origin-new)
    # Keep both steel and leather above the physical surface during extreme lean.
    def ground(mesh):
        lowest = (np.einsum("nfi,nfvi->nfv", A[:,:,2], mesh).min(-1)
                  if mesh.ndim == 4 else np.einsum("nfi,fvi->nfv", A[:,:,2], mesh).min(-1))
        return np.maximum(0., floor-target[:,:,2]-lowest)
    target[:,:,2] += ground(mounted["skate_mesh_local_m"])
    if "floor_height" in correction:
        # Used when changing the pitch of an explicitly seated skate.
        h = correction["floor_height"]
        if h.shape != target.shape[:2] or np.any(~np.isfinite(h)):
            raise ValueError("Invalid support heights")
        hmin = np.einsum("nfi,fvi->nfv",A[:,:,2],mounted["skate_mesh_local_m"]).min(-1)
        target[:,:,2] = np.where(h>=0, np.maximum(floor,h)-hmin, target[:,:,2])
    clean = {k:v for k,v in mounted.items()
             if not k.startswith("stance_ik_curve_") and k not in
             ("clearance_shift_m", "reseat_root_m", "pelvis_velocity_offset_m_s")}
    root = parent["pelvis_world_m"]+correction["root_delta"]
    def build():
        if correction.get('fix_pelvis', False):
            # Keep the contact elevation, shorten horizontal reach if needed.
            # Otherwise the generic two-link reconstruction translates the trunk.
            live = correction["live"]
            hip = J[:,1:3]
            length = _norm(J[:,4:6]-hip)+_norm(J[:,7:9]-J[:,4:6])-.000501
            v = target-hip
            radius2 = length**2-v[...,2]**2
            if (radius2[live]<0.).any():
                raise ValueError("Contact unreachable at the fixed hip height")
            gain = np.minimum(1.,np.sqrt(np.maximum(0.,radius2))/_norm(v[...,:2]).clip(1.e-9))
            target[live,:,:2] = hip[live,:,:2]+v[live,:,:2]*gain[live,:,None]
        p, q = reseat(root,V.copy(),clean,target,A,knee_guide=correction["knee_guide"])
        if correction.get('fix_pelvis', False):
            np.testing.assert_array_equal(p[live],parent["pelvis_world_m"][live])
        q = wm.make_quat(q)
        q *= np.where((q*parent["local_quaternion"]).sum(2,keepdims=True)<0,-1.,1.)
        if np.min((q[1:]*q[:-1]).sum(2))<=0:
            raise ValueError("Support change crosses quaternion chart")
        z = assembly.refresh_shin_flex(dict(clean,local_quaternion=q,pelvis_world_m=p))
        j1 = wm.evaluate_fk(p,wm.quat_matrices(q),z,z["mount_local_m"])[0]
        np.testing.assert_allclose(j1[:,7:9],target,atol=1e-6,rtol=0.)
        return z

    z = build()
    for _ in range(3):
        up = ground(assembly.exposed_boot_vertices(z,np.arange(count)))
        if up.max() < 1e-7:
            break
        target[:,:,2] += up
        z = build()
    return z


def reacquire_support(track, packet, correction):
    """Replay a local rigid fit without moving the rest of the programme."""
    np.testing.assert_array_equal(packet["motion_state_ns"], track.motion_axis().time_ns)
    np.testing.assert_array_equal(correction["motion_ns"], packet["motion_state_ns"])
    for key in ("source_sha256", "camera_sha256", "assembly_sha256"):
        if str(packet[key]) != str(correction[key]):
            raise ValueError("Mismatched support window " + key)
    live = correction["live"]
    n = len(packet["motion_state_ns"])
    if (live.dtype.kind != "b" or live.shape != (n,) or not np.any(live)
            or np.any(packet["air"][live])):
        raise ValueError("Expected reviewed non-flight states")
    support = correction["support"]
    if support.shape != (n,2) or not np.all((support >= 0) & (support <= 1)):
        raise ValueError("Expected support confidence in [0,1]")
    # Reconstruct in world coordinates, including the exact two-link reach
    # solve. Outside a reviewed run retain the original quaternion bits.
    candidate = reconstruct(packet, packet, correction)
    out = {k:v for k,v in packet.items() if not k.startswith("stance_ik_curve_")}
    for key in ("local_quaternion","pelvis_world_m","fitted_support","stance_local_rate_rad_s"):
        out[key] = packet[key].copy()
    active = correction.get("foot_live", np.repeat(live[:, None], 2, axis=1))
    if (active.shape != (n,2) or active.dtype.kind != "b"
            or not np.array_equal(active.any(1), live)):
        raise ValueError("Unaligned foot and body controls")
    if np.any(correction.get("root_delta", np.zeros((n,3)))[~active.all(1)]):
        raise ValueError("Moving the pelvis requires both legs")
    for foot in (0,1):
        selected = np.ix_(np.flatnonzero(active[:,foot]), np.array([1,4,7])+foot)
        out["local_quaternion"][selected] = candidate["local_quaternion"][selected]
        out["stance_local_rate_rad_s"][active[:,foot],foot::2] = 0.
    out["pelvis_world_m"][live] = candidate["pelvis_world_m"][live]
    out["fitted_support"][active] = support[active]
    q = out["local_quaternion"]
    if np.min((q[1:]*q[:-1]).sum(2)) <= 0:
        raise ValueError("Discontinuous orientation at a tracking window boundary")
    return assembly.refresh_shin_flex(out)


def solve_support(track, parent, mounted, score, motion, observations, holds,
                  *, iterations=210, device="cuda", start=None, control=None,
                  action_factors=None):
    """Bundle both boots, the pelvis and knee planes, with a fixed camera.

    The unknowns move the two *rigid* boots about their mid-webs in world
    space. Height means clearance of the actual lowest steel vertex. A held
    boot moves with the upper body. Lower-limb reach is enforced again during
    exact double-precision FK reconstruction.
    """
    import torch
    from .programme_source_steel import registered_web

    T = lambda v: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device)
    I = lambda v: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.long, device=device)
    def mv(a, b):
        return torch.matmul(a, b.unsqueeze(-1)).squeeze(-1)

    def magnitude(x):
        return (x.square().sum(-1)+1e-12).sqrt()

    def unit(x):
        return x / magnitude(x)[..., None]

    def robust(x, r):
        return 2*r*r*((1+(x/r).square()).sqrt()-1)

    def exp(w):
        x, y, z = w.unbind(-1)
        u = torch.zeros_like(x)
        K = torch.stack((u,-z,y,z,u,-x,-y,x,u), -1).view(*x.shape,3,3)
        a = magnitude(w)[..., None, None]
        return eye + torch.sinc(a/torch.pi)*K + .5*torch.sinc(a/(2*torch.pi)).square()*(K@K)

    eye = torch.eye(3, device=device)
    ax = track.motion_axis()
    for key in ("camera_sha256", "source_sha256", "assembly_sha256"):
        if str(observations[key]) != str(mounted[key]):
            raise ValueError("Mismatched support evidence " + key)
    np.testing.assert_array_equal(score["motion_ns"], ax.time_ns)
    s = ef.primary(track)
    n = len(s)
    # A loss of tangential tracking is almost invisible to the usual web
    # normals. In a reviewed passage, allow a new pitch and depth solution
    # and tie the moving ankle to measured shank cross-sections as well.
    reacquire = "shank_sensor" in observations
    if reacquire:
        np.testing.assert_array_equal(observations["pts"], track.pts[s])
        if (control is None or control.shape != (n, 2)
                or not np.all((control >= 0.) & (control <= 1.))):
            raise ValueError("Expected bilateral tracking weights")
    bone = score["joint"]
    r0 = score["rotation"][:, 7:9] @ parent["shoe_mount_basis"]
    _, anchor, blade = _geometry(mounted)
    ref = registered_web(mounted, [.5])[0][0]
    center = bone[:,7:9] + _mv(r0, ref-parent["shoe_anchor_local_m"])
    hip = bone[:,1:3]
    knee = bone[:,4:6]
    ankle = bone[:,7:9]
    l1, l2 = _norm(knee-hip), _norm(ankle-knee)
    axis = (ankle-hip)/_norm(ankle-hip)[...,None]
    guide = knee-hip
    guide -= axis*(axis*guide).sum(-1,keepdims=True)
    a0 = T(guide / np.maximum(_norm(guide)[..., None], 1e-8))
    L, D = T(l1), T(l2)
    A0, K0, H0, C0, R0 = map(T, (ankle, knee, hip, center, r0))
    steel, attach = T(blade-ref), T(anchor-ref)
    hold = T(holds)[...,None]
    air = parent["air"].astype(bool)
    gap = np.where(observations.get("lift_mm",0.)>0, observations.get("lift_mm",0.)*.001,
                   motion["height_mm"]*.001)
    is_ground = (gap < .003) | observations["ground"]
    if "release_floor" in observations:
        # A newly reviewed change of load can void a legacy zero even when
        # the other shoe is merely unobserved. Do not turn it into a lift.
        release = np.asarray(observations["release_floor"])
        if (release.dtype.kind != 'b' or release.shape != gap.shape or
                np.any(release & observations['ground'])):
            raise ValueError("Conflicting contact masks")
        is_ground &= ~release
        gap = np.where(release, np.maximum(.001, gap), gap)
    desired = np.where(observations["ground"], .00006, gap)
    z0 = T(desired)
    free = T(np.clip((gap-.008)/.020,0.,1.)*(~is_ground))
    scale = T(np.ones((n,2)) if control is None else control)
    # Stable local coordinates through pans. Solve world displacements, not
    # differences of the changing apparent contact points in the image.
    view = track.c[s,:2]-center[:,:,:2].mean(1)
    view /= _norm(view)[:, None]
    view = T(np.stack((view[:,[1,0]]*[1,-1], view), -1))
    pair = motion["pair"].astype(bool)
    cadence = T(pair[:,None])
    triple = T((pair[1:]&pair[:-1])[:,None])
    near = is_ground
    stance = near[1:] & near[:-1] & pair[:, None]
    arc = T(stance*np.where(np.abs(motion["side_mm"])<7.,1.,.2))
    hmin = T(np.where(is_ground,.00006,np.minimum(.012,.50*gap)))
    trusted = np.zeros_like(gap)
    np.maximum.at(trusted,(observations["old_index"],observations["side"]),observations["reliable"])
    # The blade is curved. Small pitch changes on travelling support can
    # move the lowest point by centimetres. Resolve pitch mainly from the
    # readable steel while retaining the seated trajectory in occlusions.
    trust = T(np.where(near, np.clip(.078+.18*trusted,.078,1.),1.))
    if reacquire:
        trust = torch.ones_like(trust)
        free = T(~is_ground)
        # A foot travelling across the support track can look planted.
        # Keep a reviewed lift clear of the ice until its landing.
        lift = observations["lift_mm"]
        if lift.shape != (n, 2) or not np.all((lift >= 0.) & np.isfinite(lift)) or np.any(
                is_ground & (lift > 0.)):
            raise ValueError("Invalid or conflicting lift constraints")
        hmin = T(np.maximum(.00006, .0005 * lift))
    with torch.no_grad():
        mid = wm.ProgrammeMotion.from_exposures(track, parent)
        state = mid((mid.times[:-1]+mid.times[1:])*.5)
        mr = state["rotations"][:,7:9] @ parent["shoe_mount_basis"]
        pt = np.einsum("nfi,fvi->nfv",mr[:,:,2],blade).argmin(2)
        arm = T(blade[np.arange(2),pt]-ref)
        prior_side = T(mr[:,:,:2,1])
        def lateral(c, R):
            disp = torch.diff(c,dim=0)+mv(torch.diff(R,dim=0),arm)
            side = prior_side + .5*((R-R0)[:-1,:,:2,1]+(R-R0)[1:,:,:2,1])
            return (unit(side)*disp[...,:2]).sum(2)
        base_slip = lateral(C0,R0)
        revised = observations["ground"] & (motion["height_mm"]>=3.)
        base_slip = base_slip*T(~(revised[:-1]|revised[1:]))
        if reacquire:
            # The lost track can have forced the wrong pitch in order to
            # preserve zero slip. Do not copy its signed sideways velocity.
            base_slip = torch.zeros_like(base_slip)
            if "possible_contact" in observations:
                maybe = observations["possible_contact"]
                if (maybe.shape != near.shape or maybe.dtype.kind != 'b' or
                        np.any(maybe & (is_ground | (lift > 0)))):
                    raise ValueError("Conflicting candidate contact")
                corridor = near | maybe
                stance = ((corridor[1:] & corridor[:-1] & pair[:,None])
                          * np.where(stance, 1., .65))
            arc = T(stance * ((control[1:] + control[:-1]) > 0.))
        middle = T(mr)
        def update_contact(R):
            nonlocal arm
            m = middle+.5*((R-R0)[:-1]+(R-R0)[1:])
            lo = (m[:,:,2,:].transpose(0,1)@steel.transpose(1,2)).argmin(-1)
            arm = steel[torch.arange(2,device=device)[:,None],lo].transpose(0,1)
    # Tangent and pixel ordering are independent of whether two shots share
    # one native time. Keep every layer's own q16 projection.
    row = observations["row"]
    flat = observations["flat"]
    np.testing.assert_array_equal(ax.row_to_state[row], flat//2)
    point = T(observations["material"]-ref)
    sensor = T(observations["sensor"])
    weights = observations["weight"]*np.choose(observations["origin"],[1.,2.,1.25,1.4,1.,1.,1.])
    confidence = T(weights)
    owner = I(flat)
    exposure = I(row)
    cam = T(track.c)
    cR = T(Rotation.from_rotvec(track.c[:,3:6]).as_matrix())
    def project(p, rows):
        cc = cam[rows]
        x,y,w = mv(cR[rows], p-cc[..., :3]).unbind(-1)
        x,y = x/w,y/w
        r = x*x+y*y
        m = 1+r*(cc[...,7]+r*(cc[...,8]+r*cc[...,11]))
        a = x*m+2*cc[...,12]*x*y+cc[...,13]*(r+2*x*x)
        b = y*m+cc[...,12]*(r+2*y*y)+2*cc[...,13]*x*y
        return (torch.stack((a+cc[...,15]*b, b*(1+cc[...,14])), -1)
                *cc[...,6:7]+cc[...,9:11])
    order = score["key_association"][:,:17].astype(int)
    obs = score["obs"]
    reliability = np.clip(obs[:,:,2], .02, 1.)**1.5
    reliability /= np.bincount(ax.row_to_state)[ax.row_to_state,None]
    weight = T(reliability*np.array([.012]*5+[.017]*6+[.032]*2+[.039]*2+[.010]*2))
    # Preserve the measured surface offset between the detector landmark
    # and its bone. The final assess call evaluates the full articulated pose.
    body = T(np.concatenate((np.repeat(bone[:,0:1],11,axis=1),hip,knee,ankle),1))
    layers = I(ax.row_to_state[:,None])
    association = I(order)
    body_row = I(np.arange(len(obs))[:,None])
    delta = T(score["prediction"][np.arange(len(obs))[:,None],order]-obs[:,:,:2])
    bp0 = project(body[layers,association],body_row)
    dims = T([.008,.044,.008,.010,.045,.020,.064,.092,.042,.090,.010,.045,.020,.064,.092,.042,.090])
    param = torch.zeros((n,17),device=device,requires_grad=True)
    if start is not None:
        param.data.copy_(T(start))
    static = T(np.where(air,0.,1.))[:,None]
    if reacquire:
        static = static * (scale.amax(dim=1,keepdim=True) > 0)
        se = observations["shank_sensor"]
        if (se.ndim != 2 or se.shape[1] != 5 or not np.isfinite(se).all()
                or np.any(se[:,4] < 0)):
            raise ValueError("Expected image shank points, unit normals and weights")
        flat_shin = observations["shank_flat"]
        if (flat_shin.shape != (len(se),) or flat_shin.dtype.kind not in "iu"
                or np.any((flat_shin < 0) | (flat_shin >= n*2))):
            raise ValueError("Bad shank observation index")
        sh, si = T(se), I(flat_shin)
        sr = I(s[flat_shin//2])
        # Endpoint evidence should still have leverage after an occlusion.
        # Keep its influence bounded where only a rough depth is available.
        joint_gain = T(observations["joint_gain"])
        if (joint_gain.shape != weight.shape or not torch.isfinite(joint_gain).all()
                or torch.any(joint_gain < 0)):
            raise ValueError("Bad body observation gains")
        weight = weight * joint_gain
    adaptive = reacquire and "acceleration_weight" in observations
    if adaptive:
        cadence_weight = observations["acceleration_weight"]
        if cadence_weight.shape != (n,2) or not np.all((cadence_weight >= 0) & (cadence_weight <= 1)):
            raise ValueError("Invalid motion regularization")
        triple_weight = T(cadence_weight[1:-1])
        # Under partial occlusion, a stationary supporting leg may be the
        # only reliable depth reference. Leave that chain exactly intact.
        root_scale = (scale.amin(1,keepdim=True) > 0)
        if observations.get("fix_pelvis", False):
            root_scale = torch.zeros_like(root_scale)
        foot_scale = (scale > 0)
        arc = arc * (foot_scale[1:] | foot_scale[:-1])
        if "glide_weight" in observations:
            g = observations["glide_weight"]
            if g.shape != (n-1,2) or not np.all((g >= 0) & (g <= 1)):
                raise ValueError("Invalid continuous glide weights")
            # A pivot can change its point of support within the interval.
            # A single midpoint direction is only a weak measurement there.
            arc = arc*T(g)
        # A steep edge or toe step can otherwise land on the sole before
        # the steel. Account for the rigid shoe already in the solve.
        from scipy.spatial import ConvexHull
        rigid = ~np.isin(mounted["skate_mesh_parts"], ("steel_runner","toe_pick_head","upper"))
        shell_ids = np.unique(mounted["skate_mesh_faces"][rigid])
        shell = mounted["skate_mesh_local_m"][:, shell_ids] @ mounted["shoe_mount_basis"]
        hull_ids = np.unique(np.concatenate([ConvexHull(p).vertices for p in shell]))
        underside = T(shell[:,hull_ids]+anchor[:,None]-ref)
        sole_margin = float(observations.get('sole_margin_m', .00065))
        if not np.isfinite(sole_margin) or sole_margin < 0:
            raise ValueError("Invalid sole margin")
        planted = T(is_ground & (control > 0))
        initial_shin = unit(A0-K0)
        shin_basis = T(score["rotation"][:,4:6].transpose(0,1,3,2))
        angular_gain = T(observations.get("angular_gain", np.ones_like(control)))
        if (angular_gain.shape != scale.shape or not torch.isfinite(angular_gain).all()
                or torch.any(angular_gain < 0.)):
            raise ValueError("Invalid ankle rotation regularization")
    grips = observations.get("wrist_targets")
    if grips is not None:
        if (grips.ndim != 2 or grips.shape[1] != 3 or grips.dtype.kind not in "iu"
                or not np.all((grips >= 0) & (grips < np.array([n,2,2])))):
            raise ValueError("Expected a state, boot and hand for each grip")
        t0, k0, h0 = grips.T
        arm_joints = bone[t0[:,None], h0[:,None]+[16,18,20]]
        shoulder = T(arm_joints[:,0])
        wrist = T(arm_joints[:,2])
        wrist_local = T(_mv(r0[t0,k0].transpose(0,2,1),arm_joints[:,2]-center[t0,k0]))
        arm_length = T(_norm(np.diff(arm_joints,axis=1)).sum(1))
        margin = float(observations.get("reach_margin_m", .0045))
        if not 0. <= margin < .05:
            raise ValueError("Invalid wrist reach margin")
        hand_id, boot_id = I(t0), I(k0)
        trunk = T(score["rotation"][t0,0].transpose(0,2,1))
        consecutive = (np.diff(t0) == 1) & (np.diff(k0) == 0) & (np.diff(h0) == 0)
        continuous = T(consecutive[1:] & consecutive[:-1])
    # Keep the previously observed depth order during short occlusions.
    # The image can constrain the across-ray component even when the two
    # heels overlap. An independent precision is needed along the ray.
    depth_precision = observations.get("depth_precision")
    if depth_precision is not None:
        if (depth_precision.shape != (n, 2) or not np.isfinite(depth_precision).all()
                or np.any(depth_precision < 0)):
            raise ValueError("Expected nonnegative inverse metres for each boot")
        depth_precision = T(depth_precision)
    shin_precision = observations.get("shin_precision")
    if shin_precision is not None:
        if (shin_precision.shape != (n,2,3) or np.any(shin_precision < 0)
                or not np.isfinite(shin_precision).all()):
            raise ValueError("Invalid shank direction precision")
        shin_precision = T(shin_precision)
        shank_reference = mv(R0.transpose(-1,-2),unit(K0-A0))

    def states():
        y = param*dims
        u = torch.cat((mv(view,y[:,:2]),y[:,2:3]),1)*static
        if adaptive:
            u = u*root_scale
        leg = y[:,3:].view(n,2,7)*scale[...,None]*static[:,None,:]
        w = leg[...,3:6]*(1-hold)
        w = (torch.stack([w[...,0]*(.28+.72*trust),w[...,1]*trust,w[...,2]*free],-1)
             + R0[...,2,:]*(w[...,2]*(1-free))[...,None])
        R = R0 @ exp(w)
        dv = mv(view[:,None],leg[...,:2])
        h = torch.maximum(z0+leg[...,2]*free,hmin)
        # Only contacts use the floor as a reference during inclination.
        lo = (R[:,:,2,:].transpose(0,1)@steel.transpose(1,2)).amin(-1).T
        c = torch.cat((C0[...,:2]+dv,(h-lo)[...,None]),-1)
        c = c*(1-hold)+(C0+u[:,None])*hold
        if adaptive:
            c = torch.where(foot_scale[...,None],c,C0)
        A = c+mv(R,attach)
        H = H0+u[:,None]
        line = A-H
        d = magnitude(line)
        direction = line/d[...,None]
        plane = a0 - (a0*direction).sum(-1,keepdim=True)*direction
        vec = unit(plane)
        ang = leg[...,6:]
        vec = vec*ang.cos()+torch.linalg.cross(direction,vec)*ang.sin()
        distance = torch.minimum(d,L+D-.0003)
        along = (L*L-D*D+distance*distance)/(2*distance)
        K = H+direction*along[...,None]+vec*(L*L-along.square()).clamp_min(1e-9).sqrt()[...,None]
        return u,leg,R,c,A,H,K,d,w
    def loss_terms(reach_scale, slip_scale):
        u,leg,R,c,A,H,K,d,w = states()
        pt = c.reshape(-1,3)[owner]+mv(R.reshape(-1,3,3)[owner],point)
        e = ((project(pt,exposure)-sensor[:,:2])*sensor[:,2:]).sum(-1)
        terms = [(robust(e,3.)*confidence).sum()]
        if adaptive:
            clearance = (R[:,:,2,:].transpose(0,1) @ underside.transpose(1,2)).amin(-1).T+c[:,:,2]
            terms.append((((sole_margin-clearance).clamp_min(0)/.000085).square()*planted).sum())
        if grips is not None:
            # Pull the wrist with the actual rigid skate. An unreachable
            # goal would separate the fingers and blade in the final IK.
            dest = c[hand_id,boot_id]+mv(R[hand_id,boot_id],wrist_local)
            rel = dest-u[hand_id]
            dist = magnitude(rel-shoulder)
            terms.append(((dist-arm_length+margin).clamp_min(0)/.0004).square().sum()
                         + ((dist-magnitude(wrist-shoulder))/.009).square().sum()
                         + ((rel-wrist)/.044).square().sum())
            # A grasp rotating with the trunk is not a fast independent
            # hand movement. Limit corrections in the moving frame.
            shift_w = mv(trunk, rel-wrist)
            accel_w = torch.diff(shift_w, n=2, dim=0)
            terms.append(((accel_w/.016).square().sum(1)*continuous).sum())
        if reacquire:
            pa = project(A.reshape(-1,3)[si],sr)
            pk = project(K.reshape(-1,3)[si],sr)
            # Match the axis at the observed scanline, excluding motion
            # along that axis. A vertical shank only constrains image x.
            tangent = unit(pk-pa)
            offset = pa-sh[:,:2]
            transverse = offset-tangent*(offset*tangent).sum(-1,keepdim=True)
            terms.append((sh[:,4]*robust((transverse*sh[:,2:4]).sum(-1),7.)).sum())
        pred = torch.cat((body[:,:11]+u[:,None],H,K,A),1)
        pixel = project(pred[layers,association],body_row)-bp0
        terms.append(((robust(delta+pixel,13.)-robust(delta,13.)+.13*pixel.square())*weight[...,None]).sum())
        shin = mv(R.transpose(-1,-2),unit(K-A))
        if shin_precision is not None:
            # A visible blade line hardly constrains roll about its own
            # axis. The tibia must continue through the moving boot lip.
            terms.append(((shin-shank_reference)*shin_precision).square().sum())
        slope = shin[...,:2]/shin[...,2:].clamp_min(.35)
        bound = T_bounds
        terms.append(((slope-bound[1]).clamp_min(0).square()+(bound[0]-slope).clamp_min(0).square()).sum()/.023**2)
        reach_margin = .001 if reacquire else .0004
        if adaptive and observations.get("fix_pelvis", False):
            # Project onto the reachable disk only in the exact replay.
            # Its derivative is singular at full vertical extension.
            reach_scale *= .23
        terms.append(((d-L-D+reach_margin).clamp_min(0)/reach_scale).square().sum())
        terms.append((param.square() * .19).sum()+((K-K0)/.062).square().sum())
        def regular(x, width, mask):
            return ((x/width).square().sum(-1)*mask).sum()
        terms.append(regular(torch.diff(u,dim=0),.014,cadence[:,0])+
                     regular(torch.diff(u,n=2,dim=0),.005,triple[:,0]))
        shift = c-C0
        if depth_precision is not None:
            along_ray = (shift[..., :2]*view[:, None, :, 1]).sum(-1)
            terms.append((along_ray*depth_precision).square().sum())
        terms.append(regular(torch.diff(shift,dim=0),.018,cadence)+
                     regular(torch.diff(shift,n=2,dim=0),.010,triple))
        angles = torch.cat((w,leg[...,6:]),-1)
        terms.append(regular(torch.diff(angles,dim=0),.063,cadence)+
                     regular(torch.diff(angles,n=2,dim=0),.040,triple))
        # Smooth the physical ankle and the blade normal across exposures,
        # without flattening a genuine high-speed rotation.
        def damp(x, width, prior):
            source = magnitude(torch.diff(prior,n=2,dim=0))
            inv = triple/(width+.22*source)**2
            return (magnitude(torch.diff(x,n=2,dim=0)).square()*inv).sum()
        terms.append(damp(A,.020,A0)+damp(K,.028,K0)+damp(R[...,0],.103,R0[...,0]))
        if reacquire:
            # Fit the absolute motion as well as the change from the prior.
            # Smoothing the change alone repeats high-frequency tracking errors.
            live = T((control[1:-1] > 0) & (pair[:-1] & pair[1:])[:,None])
            if adaptive:
                live = live * triple_weight
                # Measure angular acceleration in the anatomical shank
                # frame. A fast whole-body spin need not twist the ankle.
                axis_new = unit(A-K)
                axis = torch.linalg.cross(axis_new, initial_shin)
                dot = (axis_new*initial_shin).sum(-1,keepdim=True)
                v = R.transpose(-1,-2)
                cross = torch.linalg.cross(axis[...,None,:].expand_as(v),v)
                local = v+cross+torch.linalg.cross(axis[...,None,:].expand_as(v),cross)/(1.+dot[...,None]).clamp_min(.01)
                local = shin_basis @ local.transpose(-1,-2)
                rel = local[1:] @ local[:-1].transpose(-1,-2)
                use = triple * angular_gain[1:-1] * foot_scale[1:-1]
                terms.append(regular(torch.diff(rel,dim=0).flatten(2),.068,use))
            terms.append(regular(torch.diff(c,n=2,dim=0),.013,live)
                         +regular(torch.diff(A,n=2,dim=0),.014,live)
                         +regular(torch.diff(K,n=2,dim=0),.012,live)
                         +regular(torch.diff(unit(K-A),n=2,dim=0),.048,live)
                         +regular(torch.diff(R[...,0],n=2,dim=0),.062,live)
                         +regular(torch.diff(R[...,2],n=2,dim=0),.060,live))
        terms.append((((lateral(c,R)-base_slip)/slip_scale).square()*arc).sum())
        if action_factors is not None:
            terms.extend(action_factors(project, H, K, A, c, R))
        return torch.stack(terms)
    logs = []
    lip = mounted["skate_lip_bounds_m"]
    limits = lip[:,:,:2]/lip[:,:,2:].clip(.02)
    T_bounds = T(np.stack([np.stack([limits[:,0,0],limits[:,3,1]],1),
                           np.stack([limits[:,1,0],limits[:,2,1]],1)]))
    for fraction,reach,slide in [(.38,.003,.002),(.24,.0012,.001),(.16,.00065,.0006),
                                  (.12,.00045,.0004),(.10,.00035,.0003)]:
        with torch.no_grad():
            update_contact(states()[2])
        solver = torch.optim.LBFGS([param],max_iter=max(2,int(iterations*fraction)),
                                   history_size=24,line_search_fn="strong_wolfe")
        def closure():
            solver.zero_grad()
            terms = loss_terms(reach,slide)
            loss = terms.sum()
            loss.backward()
            return loss
        with torch.no_grad():
            before = loss_terms(reach,slide).cpu().numpy()
        solver.step(closure)
        with torch.no_grad():
            after = loss_terms(reach,slide).cpu().numpy()
            if not np.isfinite(after).all():
                raise ValueError("Non-finite support solution")
            logs.append([before,after])
            print("support", np.round(after,1), flush=True)
    u,leg,R,c,A,H,K,d,w = [v.detach().cpu().double().numpy() for v in states()]
    return dict(root_delta=u,center_delta=c-center,rotation=w,
                knee_guide=K,params=param.detach().cpu().numpy(),objective=np.array(logs))

