"""Action-aware refinement of a calibrated layered programme on its motion clock.

The material terms, measured arms of the skate, FK and camera are shared with
ExposureLocalRefiner.  Optimisation coordinates here are *global* anatomical
frames on SO(3).  This makes a hand and its moving target equally adjustable.
The final packet contains the same local rotations and fixed ankle mounts as
ProgrammeMotion.  All masks, manual marks and optical rows retain native PTS.
"""
import copy
import json

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pytorch3d.transforms import axis_angle_to_matrix

from .exposure_body_fit import primary, support_frame
from .programme_world_motion import align_quaternion_signs, quat_matrices
from .programme_filmed_boot_fit import filmed_parameters, filmed_material
from .body_prior import SMPLX_MODEL


def matvec(a, b):
    return (a @ b.unsqueeze(-1)).squeeze(-1)


def reviewed_edge_motion(center, boot, com, dt, pair, weight):
    """Constrain photographed loaded arcs, leaving their direction and speed free.

    Keep the COM dynamics and the skate in one solve. Forcing a blade to
    satisfy a smoothness prior under an already fixed pelvis can lever a
    nearly extended knee into the cuff. Use the actual motion times, never
    the frame numbers. A turn, a push or a toe plant can split a marked run.
    """
    direction = torch.nn.functional.normalize(boot[:-1, :, :2, 0] + boot[1:, :, :2, 0], dim=-1)
    v = torch.diff(center[:, :, :2], dim=0) / dt[:, None, None]
    along = (direction * v).sum(-1)
    sideways = direction[..., 0]*v[..., 1] - direction[..., 1]*v[..., 0]
    step = torch.minimum(weight[1:], weight[:-1])*pair[:, None]
    middle = torch.minimum(step[1:], step[:-1])
    interval = .5*(dt[1:]+dt[:-1])
    acc = torch.diff(v, dim=0)/interval[:, None, None]
    tangential = torch.diff(along, dim=0)/interval[:, None]
    body = torch.diff(com[:, :2], dim=0)/dt[:, None]
    load = torch.diff(body, dim=0)/interval[:, None]
    rot = boot[1:] @ boot[:-1].transpose(-1, -2)
    omega = (rot-rot.transpose(-1, -2))*.5/dt[:, None, None, None]
    alpha = torch.diff(omega, dim=0)/interval[:, None, None, None]
    # A swinging leg can move the pelvis several centimetres under a smooth
    # mass path. Penalise rapid changes of horizontal force at the COM.
    jerk = torch.diff(load, dim=0)/(.5*(interval[1:]+interval[:-1]))[:, None]
    wk = middle.amax(1)
    loss = (step*robust(sideways/.066, 3.)).sum()
    loss += (middle*((acc/7.).square().sum(-1) + (tangential/3.8).square()
                     + .5*(alpha/22.).square().sum((-1, -2)))).sum()
    loss += (wk*(load/5.).square().sum(-1)).sum()
    loss += (torch.minimum(wk[1:], wk[:-1])*(jerk/67.).square().sum(-1)).sum()
    return loss


def robust(x, radius=2.):
    return radius**2 * torch.log1p(x.square()/radius**2)


def trunk_rotation_loss(local):
    """Per-sample soft limits on thoracic and cervical motion in the moving body.

    Local limits alone allow a half turn of the ribcage, compensated by
    a second one of the head, without appreciably moving the face in the
    image. Test the *composition* of each chain. Extract twist about the
    longitudinal Y axis so a backward arch is independent of axial twist.
    """
    lumbar, spine, chest, neck, skull = local[:, [3, 6, 9, 12, 15]].unbind(1)
    body = lumbar @ spine @ chest
    head = neck @ skull

    def excess(rot, bend, twist, total, sd):
        yy = rot[..., 1, 1]
        xz = rot[..., 0, 0] + rot[..., 2, 2]
        axial = xz / (1. + yy).clamp_min(.06)
        angle = .5 * (xz + yy - 1.)
        limit = lambda cosine, degrees: (
            (np.cos(np.deg2rad(degrees)) - cosine).clamp_min(0.) / sd).square()
        return limit(yy, bend) + limit(axial, twist) + limit(angle, total)

    links = excess(local[:, [3, 6, 9]], 36., 31., 40., .044)
    cervical = excess(local[:, [12, 15]], 49., 48., 53., .055)
    return (links.sum(-1) + cervical.sum(-1) +
            excess(body, 95., 73., 101., .074) +
            excess(head, 79., 82., 94., .080))


def arm_rotation_loss(local):
    """Soft torsion cost for shoulders, forearms and wrists.

    The axial component is independent of the direction of the bone. A
    strongly flexed elbow can have a large rotation vector without a large
    pronation. Use atan2 so the gradient survives near a half-turn. The
    decomposition is ambiguous at a fully reversed longitudinal axis.
    """
    def torsion(x, limit, sd, relaxed=0.):
        xx = x[..., 0, 0]
        cos = x[..., 1, 1] + x[..., 2, 2]
        sin = x[..., 2, 1] - x[..., 1, 2]
        valid = (1. + xx).clamp(0., .12)/.12
        x0 = cos + (1.-valid)*.001
        safe = (x0.square()+sin.square()) > 1.e-14
        axial = torch.atan2(torch.where(safe, sin, torch.zeros_like(sin)),
                            torch.where(safe, x0, torch.ones_like(x0))).abs()
        maximum = (limit+relaxed*(.40-xx).clamp(0., 1.)) * np.pi/180.
        return (valid*((axial-maximum).clamp_min(0.)/(sd*np.pi/180.)).square()
                + .14*valid*(axial/1.58).square())

    upper = local[..., 16:18, :, :]
    elbow = local[..., 18:20, :, :]
    wrist = local[..., 20:22, :, :]
    return (torsion(upper, 114., 6., 32.) + torsion(elbow, 88., 4.4, 8.)
            + torsion(wrist, 42., 3.8)).sum(-1)


def sit_spin_loss(joints, support, style):
    """Soft pose cues in metres, with the named leg supporting the spin.

    Keep a crossed tuck distinct from a free leg extended in front, to
    the side or reaching low behind. Turn boundaries are weighted by the
    caller. 'low' permits a raised blade sliding near the ice in projection.
    """
    if support not in (0, 1) or style not in ('front','side','low','tuck','change'):
        raise ValueError('Unknown sit-spin support or shape')
    knee = joints[:, 4+support]
    free = joints[:, 5-support]
    foot = joints[:, 8-support]
    hip = joints[:, 2-support]
    level = ((joints[:,0,2] - knee[:,2] - .066).clamp_min(0)/.056).square()
    if style == 'change':
        return .24 * level
    if style == 'low':
        # A low sweeping skate projects onto the stance boot twice per
        # revolution. Its knee can be appreciably below the stance knee.
        return level + ((foot[:,2]-.19).clamp_min(0)/.043).square()
    if style == 'tuck':
        return (level + ((foot[:,2]-knee[:,2]+.042)/.085).square()
                + ((free[:,2]-knee[:,2])/.142).square())
    # A straight free leg is best specified by its observed bend and
    # height. No fixed side of the stance shank is implied.
    a = torch.nn.functional.normalize(free-hip,dim=1)
    b = torch.nn.functional.normalize(foot-free,dim=1)
    slack = .825 if style == 'side' else .914
    return (level + ((slack-(a*b).sum(1)).clamp_min(0)/.048).square()
            + ((foot[:,2]-knee[:,2]).abs().sub(.159).clamp_min(0)/.11).square())


def brace_clearance(a,b,c,d,sign):
    """Signed side of the passage, with finite clearance for parallel arms.

    Orientations of almost parallel axes have no stable handedness. Using
    the normalized cross product alone creates an unbounded derivative
    that can stall a whole-sequence line search. Near parallelism, blend
    into the exact unsigned distance of the two finite bone segments.
    """
    u,v,r = b-a,d-c,a-c
    cross = torch.linalg.cross(u,v)
    squared = cross.square().sum(-1)
    length = squared.clamp_min(1.e-18).sqrt()
    signed = sign*(cross*r).sum(-1)/length
    dot = lambda x,y: (x*y).sum(-1)
    aa,bb,cc = dot(u,u).clamp_min(1.e-14),dot(u,v),dot(v,v).clamp_min(1.e-14)
    dd,ee = dot(u,r),dot(v,r)
    angle_sine = length/(aa*cc).sqrt()
    x = ((angle_sine-.09)/.18).clamp(0.,1.)
    blend = x*x*(3.-2.*x)
    with torch.no_grad():
        # Endpoint projections and the interior closest pair. Use the
        # actual cross norm for near-parallel lines, not aa*cc-bb**2.
        den = squared.clamp_min(1.e-16)
        s0 = (bb*ee-cc*dd)/den
        t0 = (aa*ee-bb*dd)/den
        zero,one = torch.zeros_like(s0),torch.ones_like(s0)
        s = torch.stack([zero,one,-dd/aa,(bb-dd)/aa,s0],-1).clamp(0.,1.)
        t = torch.stack([ee/cc,(ee+bb)/cc,zero,one,t0],-1).clamp(0.,1.)
    delta = r.unsqueeze(-2)+s.unsqueeze(-1)*u.unsqueeze(-2)-t.unsqueeze(-1)*v.unsqueeze(-2)
    finite = delta.norm(dim=-1).amin(-1)
    return torch.lerp(finite,signed,blend)


def material_angular_rate(orientation, dt):
    """World angular velocity (rad/s) of mounted equipment on each interval.

    An end-on boot can switch between two yaw solutions even if none of
    the pelvis, thigh, knee or ankle changes very much on its own. Compute
    the principal spatial log after the full kinematic chain. This also
    removes centripetal terms of a constant-speed fast spin. The physical
    path must stay under half a revolution per exposure.
    """
    change = orientation[1:] @ orientation[:-1].transpose(-1,-2)
    vec = (change[..., [2,0,1], [1,2,0]]-change[..., [1,2,0], [2,0,1]])*.5
    co = (change.diagonal(dim1=-2,dim2=-1).sum(-1)-1.)*.5
    si = vec.square().sum(-1).clamp_min(1.e-16).sqrt()
    theta = torch.atan2(si,co)
    rate = theta/dt[:,None]
    return vec*(rate/si)[...,None],rate


def blade_turn_loss(orientation,dt,successive,rapid):
    """Discourage unsupported world-space blade reversals on the motion clock."""
    omega,rate = material_angular_rate(orientation,dt)
    period = (dt[1:]+dt[:-1])[:,None]*.5
    a = torch.diff(omega,dim=0).norm(dim=-1)/period
    # Rate reversal loses much more integrated angle than a single fast
    # turn through a similar arc. A true check or touchdown can decelerate
    # sharply while the vectors still point to the same side.
    cancel = (rate[1:]+rate[:-1]-(omega[1:]+omega[:-1]).norm(dim=-1)).clamp_min(0.)/period
    trans = torch.maximum(rapid[:-1],rapid[1:])[:,None]
    high = torch.maximum(trans[1:],trans[:-1])
    v = ((rate-23.-19.*trans).clamp_min(0.)/4.).square()
    local = .32*(a/213.).square()+((a-232.-178.*high).clamp_min(0.)/63.).square()
    local += 1.45*((cancel-117.-60.*high).clamp_min(0.)/50.).square()
    return (successive[:,None]*v).sum()+((successive[1:]*successive[:-1])[:,None]*local).sum()


def bearing_samples(packet):
    """Support functions for the rigid steel and the lower shell, in boot coordinates.

    The running surface includes the teeth. Keeping the outsole separate is
    essential at large bank angles, where its outer edge can be below the steel.
    Taking the hull leaves every directional minimum unchanged.
    """
    from scipy.spatial import ConvexHull
    faces, parts = packet['skate_mesh_faces'], packet['skate_mesh_parts']
    local = (packet['skate_mesh_local_m'] @ packet['shoe_mount_basis']
             + packet['shoe_anchor_local_m'][:,None])
    def extreme(pieces):
        indices = np.unique(faces[np.isin(parts,pieces)])
        if len(indices)<4:
            raise ValueError('Incomplete mounted skate contact surfaces')
        v = local[:,indices]
        idx = np.unique(np.concatenate([ConvexHull(u).vertices for u in v]))
        return v[:,idx]
    return extreme(['steel_runner','toe_pick_head']),extreme(['outsole','heel_block'])


def bearing_heights(ankle, boot, anchor, steel, sole):
    """Height above ice in metres for each boot. Use a common rigid transform."""
    up = boot[...,2,:,None]
    h = ankle[...,2]-(anchor*up[...,0]).sum(-1)
    def low(v):
        return h+(v@up)[...,0].amin(-1)
    return low(steel),low(sole)


def project_rotation(x):
    """Chordal mean on SO(3), including portrait/overhead limb directions."""
    u, _, v = np.linalg.svd(x)
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def _select_view(solver, selected, rows, row_id):
    """Read-only view of the exact exposure residuals on an action window."""
    view = copy.copy(solver)
    for k in ('cam', 'cam_rot', 'mix', 'mask_mode_t', 'mask_conf_t', 'ext_union_t',
              'union_valid_t', 'mask_is_outward_t', 'ext_mask_t', 'full_w', 'empty_w',
              'upper_t', 'upper_w', 'steel_xyz', 'steel_uv', 'steel_w', 'steel_normal',
              'key_uv', 'key_w', 'key_id'):
        setattr(view, k, getattr(solver, k)[rows])
    view.row = row_id
    view.n = len(rows)
    view.J0 = solver.J0[selected]
    if hasattr(solver, 'landmarks'):
        lk = solver.landmarks
        ri = torch.full((solver.n,), -1, device=rows.device, dtype=torch.long)
        ri[rows] = torch.arange(len(rows), device=rows.device)
        use = ri[lk[0]] >= 0
        view.landmarks = (ri[lk[0][use]], *(x[use] for x in lk[1:]))
    return view


def sample_silhouette(mask, count):
    """Unsigned empty-space distance and uniformly sampled image boundary."""
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not edges:
        return np.zeros_like(mask, dtype=float), np.zeros((count, 2)), False
    rim = max(edges, key=cv2.contourArea).reshape(-1, 2)
    d = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    return d, rim[np.arange(count)*len(rim)//count]+.5, True


class ActionShape:
    """Measured outlines against pose-corrected SMPL-X and assembled boot solids."""
    def __init__(self, owner, masks, count=128, pitch=.044):
        self.o = o = owner
        with np.load(SMPLX_MODEL) as model:
            w = model['weights'].copy()
            v = model['v_template'] + model['shapedirs'][:, :, :10] @ o.z['betas']
            par = o.z['parents']
            # Use the exact base finger pose relative to each wrist when
            # folding the extra joints into a sparse collision/outline model.
            parts = np.argmax(w, axis=1)
            keep = np.flatnonzero(~np.isin(parts, [7, 8, 10, 11]))
            cell = np.floor(v[keep]/pitch).astype(int)
            keep = keep[np.unique(cell, axis=0, return_index=True)[1]]
            self.verts = keep
            self.v = o.tensor(v[keep])
            self.w = o.tensor(w[keep])
            self.dirs = o.tensor(model['posedirs'][keep, :, :189].reshape(-1, 189).T)
            self.rest = o.tensor(o.z['rest'])
            self.upper = o.tensor(o.z['skate_mesh_local_m'][:, np.unique(
                o.z['skate_mesh_faces'][o.z['skate_mesh_parts'] == 'upper'])])
            parents = np.arange(55)
            for i in range(22, 55):
                parents[i] = parents[par[i]]
            self.parent = o.index(parents)
            # Head/finger joints are rigid representatives only in the coarse
            # silhouette pass; final validation skins every vertex.
            self.w = self.w @ o.tensor(np.eye(22)[parents])
            self.rest = self.rest[:22]
        rows = masks['row_index'][o.rows]
        src, ix = np.unique(rows, return_inverse=True)
        raw = masks['rows'][src]
        for key in ('frame', 'pts', 'shot'):
            np.testing.assert_array_equal(masks[key][src], getattr(o.track, key)[raw])
        if str(o.z['camera_sha256']) != str(masks['camera_sha256']):
            raise ValueError('Unmatched subject-mask camera')
        if str(o.z['source_sha256']) != str(masks['source_sha256']):
            raise ValueError('Unmatched subject-mask source')
        roi = masks['roi'][src]
        self.n = masks['mask_bits'].shape[1]
        self.roi = o.tensor(roi)
        self.row = o.index(o.local_id[raw])
        self.cam = o.tensor(o.track.c[raw])
        self.cam_rot = o.tensor(Rotation.from_rotvec(o.track.c[raw, 3:6]).as_matrix())
        mask = np.unpackbits(masks['mask_bits'][src], axis=-1)
        field, pts, valid = zip(*(sample_silhouette(m, count) for m in mask))
        self.dt = o.tensor(np.stack(field))[:, None]
        self.pts = o.tensor(np.stack(pts))
        self.weight = o.tensor(valid)*o.tensor(o.track.weight[raw])*o.tensor(
            ((masks['quality'][src]-.40)/.55).clip(.05, 1))**2
        self.visible = None
        if o.cfg.get('mask_hidden_lower') and 'source_lower_body_inferred' in o.z:
            # A rail can occlude the athlete without clipping the video frame.
            # Foreground above it is still measured. Its lower boundary must
            # not pull an unseen skate up into the visible torso.
            hidden = o.z['source_lower_body_inferred'][o.axis.row_to_state[raw]]
            lower = np.isin(parts[keep], [1,2,4,5,7,8,10,11])
            lower = np.r_[lower, np.ones(2*self.upper.shape[1], bool)]
            self.visible = o.tensor(~(hidden[:,None] & lower[None,:]))
        self.keep = None

    def __call__(self, J, R, U, update):
        o = self.o
        trans = J - matvec(R, self.rest)
        T = torch.cat([R, trans[..., None]], -1).flatten(2)
        M = (self.w @ T).reshape(len(J), -1, 3, 4)
        shape = self.v + ((U[:, 1:] - o.eye).flatten(1) @ self.dirs).reshape(len(J), -1, 3)
        v = matvec(M[..., :3], shape) + M[..., 3]
        upper = o.flexible_upper(J,R) if o.flex else self.upper
        cap = J[:, 7:9, None] + upper @ R[:, 7:9].transpose(-1, -2)
        points = torch.cat([v, cap.flatten(1, 2)], 1)
        uv = o.view.optical(self.cam, self.cam_rot, points[self.row])
        xy = (uv - self.roi[:, None, :2]) * self.n / self.roi[:, None, 2:]
        outside = torch.nn.functional.grid_sample(
            self.dt, (2./self.n*xy-1)[:, :, None], align_corners=False,
            padding_mode='border')[:, 0, :, 0]
        if update or self.keep is None:
            with torch.no_grad():
                self.keep = torch.cat([torch.cdist(p, x).argmin(-1)
                        for p, x in zip(self.pts.split(160), xy.detach().split(160))])
        matches = xy.gather(1, self.keep[..., None].expand(-1, -1, 2))
        cover = (matches-self.pts).norm(dim=-1)
        # The dress is outside the skinned body. Penalise missing coverage
        # less than a bare arm or leg clearly extending beyond the silhouette.
        # At a cinema crop, an unobserved limb may continue outside the
        # sensor. Treat both the silhouette boundary and a projected point
        # on the cut edge as censored observations.
        inside = torch.sigmoid((torch.minimum(uv,o.sensor-uv).amin(2)-2.)/2.)
        border = self.pts*self.roi[:,None,2:]/self.n+self.roi[:,None,:2]
        full = ((border>4.)&(border<o.sensor-4.)).all(2)
        if self.visible is not None:
            inside = inside*self.visible
            full = full*self.visible.gather(1, self.keep)
        cost = 52.*(robust((outside-.95).clamp_min(0)/2.3, 2.2)*inside).mean(1)
        cost += 26.*(robust((cover-2.25).clamp_min(0)/3.1, 1.6)*full).mean(1)
        return (self.weight*cost).sum()



class ExposureActionRefiner:
    """Use full-body degrees of freedom, rigid equipment and native exposure marks."""

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def index(self, x):
        return torch.as_tensor(x, dtype=torch.long, device=self.device)

    def selected_span(self, annotation):
        l, h = support_frame(self.track, annotation)
        return (self.ids>=l)&(self.ids<=h)

    def _bind_occlusions(self, entries):
        """Associate front/back observations with the camera that saw the crossing."""
        # Simultaneous source rows can belong to different cameras. An order
        # read from one view only applies along that view's ray.
        active = []
        for spec in entries:
            support_frame(self.track, spec)
            near, far = spec['front_joint'], spec['back_joint']
            gap, sigma = spec['margin_m'], spec['sigma_m']
            if (not 0 <= near < 22 or not 0 <= far < 22 or near == far or
                    not np.isfinite([gap, sigma]).all() or gap < 0 or sigma <= 0):
                raise ValueError('Invalid occlusion order or precision')
            lo, hi = spec['pts_range']
            rows = np.flatnonzero((self.track.pts >= lo) & (self.track.pts <= hi))
            if not len(rows) or np.any(self.track.shot[rows] != spec['shot']):
                raise ValueError('Read occlusion order separately on each shot')
            indices, first = np.unique(self.local_id[rows], return_index=True)
            for i, row in zip(indices, rows[first]):
                if i >= 0:
                    active.append((i, near, far, self.track.c[row, :3], gap, sigma))
        if not active:
            return None
        i, a, b, cam, gap, sigma = zip(*active)
        return (self.index(i), self.index(a), self.index(b), self.tensor(np.stack(cam)),
                self.tensor(gap), self.tensor(sigma))

    def occlusion_loss(self, joints, stage):
        i, a, b, cam, gap, sigma = self.occlusions
        front, back = joints[i, a], joints[i, b]
        toward = torch.nn.functional.normalize(cam - .5*(front+back), dim=-1)
        distance = ((front-back)*toward).sum(1)
        return ((gap-distance).clamp_min(0)/(sigma*[2.2, 1.5, 1.15, 1.][stage])).square().sum()

    def __init__(self, solver, track, cfg, observations, events, masks, marks,
                 *, windows=None, shape=True, taper=.35):
        self.device = solver.device
        self.track, self.cfg = track, cfg
        self.z, self.axis = z, axis = solver.packet, solver.axis
        for key in ('camera_sha256', 'source_sha256'):
            if str(z[key]) != str(cfg[key]):
                raise ValueError('Unmatched action source')
        if tuple(track.time_base) != tuple(cfg['time_base']):
            raise ValueError('Unmatched time base')
        self.all_frames = track.frame[primary(track)]
        self.N = len(self.all_frames)
        active = np.ones(self.N) if windows is None else np.zeros(self.N)
        if windows is not None:
            for w in windows:
                l, h = support_frame(track, w)
                t = axis.seconds
                d = np.maximum(t[l]-t, t-t[h]).clip(0, taper)
                active = np.maximum(active, .5+.5*np.cos(np.pi*d/taper))
        # Padding holds two adjacent fixed endpoints at every window seam.
        take = np.flatnonzero(active>0)
        if not len(take):
            raise ValueError('No source exposures')
        ids = np.unique((take[:, None] + np.arange(-2, 3)).clip(0, self.N-1))
        self.ids, self.n = ids, len(ids)
        self.frame = self.all_frames[ids]
        self.key_assignment = solver.key_id.detach().cpu().numpy().astype(np.int16)
        self.ix = self.index(ids)
        self.act = self.tensor(active[ids])
        self.I = self.index(np.arange(len(ids)))
        self.eye = self.tensor(np.eye(3))
        inverse = np.full(self.N, -1)
        inverse[ids] = np.arange(len(ids))
        self.local_id = inverse[axis.row_to_state]
        self.rows = r = np.flatnonzero(self.local_id>=0)
        self.row = self.index(self.local_id[r])
        self.view = _select_view(solver, self.ix, self.index(r), self.row)
        self.dt = self.tensor(np.diff(axis.seconds[ids]))
        adjacent = np.diff(ids)==1
        self.successive = self.tensor(adjacent)
        self.middle = self.tensor(adjacent[1:] & adjacent[:-1])
        self.times = axis.seconds[ids]
        self.P0, self.U0 = solver.root0[self.ix], solver.pose0[self.ix]
        self.J0, self.R0 = solver._fk_body(self.P0, self.U0)
        self.mass_id = self.index(z['mass_ids'])
        self.mass_m = self.tensor(z['mass_offsets'])
        self.mass_frac = self.tensor(z['mass_fraction'])
        self.parent = self.index(z['parents'][1:22])
        self.delta = self.tensor(np.array([.028]+[.13, .092, .092, .125, .096, .096,
                        .13, .20, .20, .11, .0, .0, .17, .20, .20, .20, .14, .14,
                        .16, .16, .22, .22]))
        path = np.eye(22)
        for j in range(1, 22):
            path[j] += path[z['parents'][j]]
        self.path = self.tensor(path[:, 1:])
        self.bone = solver.bone_t[1:]
        self.air = self.tensor(z['air'][ids]).reshape(-1)
        self.kind = events['kind'][ids]
        self.bal = self.tensor(events['source'][ids] == 'primary_flight')
        self.knee = self.tensor(self.kind=='knee_slide')
        self.close = self.tensor(self.kind=='close')
        self.support = solver.contact_prob[self.ix].clone()
        self.old_low = solver.floor0[self.ix]
        self.orient, self.contacts = self._action_tables()
        if cfg.get('co_rotating_hold'):
            self.bind_spinning_motion(cfg['co_rotating_hold']['weight'])
        self.sensor = self.tensor(cfg['image_size_px'])
        self.seeded = np.array_equal(z.get('initialised_state_ns'), axis.time_ns)
        self.sweep = []
        self.occlusions = self._bind_occlusions(cfg.get('occlusions', []))
        self._motion_guides()
        self.extension = []
        for spec in cfg.get('knee_extensions',[]):
            i = np.flatnonzero(self.selected_span(spec))
            if len(i):
                self.extension.append((self.index(i),'LR'.index(spec['side']),
                                       np.deg2rad(float(spec['bend_deg'])),
                                       np.deg2rad(float(spec['sigma_deg']))))
        self.passes = []
        for spec in cfg.get('low_passes',[]):
            l,r = support_frame(track,spec)
            i = np.flatnonzero((ids>=l)&(ids<=r))
            if len(i):
                self.passes.append((self.index(i),'LR'.index(spec['free']),
                                    .001*float(spec['max_ankle_mm']),
                                    np.sin(np.deg2rad(float(spec['max_roll_deg'])))))
        self._cropped_stance(solver)
        self._ice_tables()
        self.steel,self.sole = map(self.tensor,bearing_samples(self.z))
        self.body_gap = self.tensor([.043,.048,.032,.087,.032,.032,.018,.018])
        self._prepare_rolling()
        self._blade_modes()
        self._initial_frames()
        self._prepare_clearance()
        self._prepare_stance_rates()
        self._visual_data(observations, marks)
        self.crossed_air = []
        for span in cfg.get('crossed_air', []):
            a,b = support_frame(track,dict(pts_range=span['phase_pts']))
            l,h = support_frame(track,span)
            g = np.flatnonzero((ids>=a)&(ids<=b))
            if not len(g):
                continue
            if not a < l <= h < b or span['front'] not in ('L','R'):
                raise ValueError('Invalid crossed airborne pose')
            ramp = np.interp(self.times[g], axis.seconds[[a,l,h,b]], [0.,1.,1.,0.])
            self.crossed_air.append((self.index(g),self.tensor(ramp),
                                     1. if span['front']=='L' else -1.))
        self.compact = []
        if cfg.get('compact_flights'):
            pose,tgt = gathered_arm_pose(z['rest'])
            self.pack_pose = self.tensor(pose)
            self.pack_joints = self.index([13,14,16,17,18,19,20,21])
            self.pack_target = self.tensor(tgt)
            for grip in cfg['compact_flights']:
                a,b = support_frame(track,dict(pts_range=grip['phase_pts']))
                l,h = support_frame(track,grip)
                mask = np.flatnonzero((ids>a)&(ids<b))
                if len(mask):
                    curve = np.interp(self.times[mask],axis.seconds[[a,l,h,b]],[0.,1.,1.,0.])
                    self.compact.append((self.index(mask),self.tensor(curve)))
        self._back_holds()
        self._gesture_guides()
        self._waist_holds()
        self._collar()
        self.shape = ActionShape(self, masks) if shape else None
        self.log = []
        self.grip_target = False
        self.progress = 0

    def _action_tables(self):
        s = np.zeros((self.n, 2))
        for src in self.cfg['spin_stance']:
            s[self.selected_span(src), 'LR'.index(src['support'])]=1.
        self.spin = self.tensor(s.sum(1))
        self.spinfoot = self.index(s.argmax(1))
        self.free_foot = 1-s.argmax(1)
        if s.max()>1. or s.sum(1).max()>1.:
            raise ValueError('Ambiguous spin support')
        self.support = torch.where(self.spin[:, None]>0, self.tensor(s), self.support)
        # Stable forms share a shape in the rotating frame, with graded
        # freedom for the arms as the second hand approaches.
        form = np.zeros(self.n)
        shapes = np.full(self.n, '', dtype='U36')
        self.reviewed_sits = []
        explicit_sit = np.zeros(self.n, bool)
        holds = []
        for h in self.cfg['spin_holds']:
            use = self.selected_span(h)
            if not use.any():
                continue
            k = h['form']
            shapes[use] = k
            if k == 'sit' and h.get('sit_profile'):
                support = 'LR'.index(h['support'])
                if np.any(s[use,1-support]) or np.any(explicit_sit[use]):
                    raise ValueError('Conflicting support during sit spin')
                explicit_sit[use] = True
                left, right = support_frame(self.track,h)
                lo, hi = self.axis.seconds[[left,right]]
                edge = np.minimum(self.times[use]-lo,hi-self.times[use])
                self.reviewed_sits.append((self.index(np.flatnonzero(use)), support,
                                           h['sit_profile'], self.tensor(np.clip(edge/.12+.12,0.,1.))))
            weight = dict(leg_raise=.09, windmill=.054, haircutter=.36,
                          side_layback=.24, upright=.43, side_camel=.66).get(k, 1.)
            form[use] = weight
            holds.append((k, np.flatnonzero(use), weight))
        self.form = self.tensor(form)
        self.shapes = shapes
        self.legacy_sit = (shapes=='sit') & ~explicit_sit
        self.holds = holds
        q = np.zeros((self.n, 2))
        contacts = []
        # Non-steel holds use the same approach timing but have no blade
        # grasp library or interstitial finger-to-web target.
        body = self.cfg.get('body_contacts', [])
        if any(g['target'] not in ('calf','lower_shin','thigh','below_knee','back_clasp') for g in body):
            raise ValueError("Unrecognised soft-tissue contact")
        for spec in [*self.cfg['grips'], *body]:
            l, h = support_frame(self.track, spec)
            a, d = support_frame(self.track, dict(pts_range=spec['approach_pts']))
            if not (a < l <= h < d):
                raise ValueError('Grasp interval needs two approach bounds')
            t = self.axis.seconds
            curve = np.interp(self.times, t[[a,l,h,d]], [0.,1.,1.,0.])
            hand = 'LR'.index(spec['hand'])
            side = 'LR'.index(spec['side'])
            q[:, hand] = np.maximum(q[:, hand], curve)
            ids = np.flatnonzero(curve>.001)
            if len(ids):
                contacts.append((spec['target'], hand, side, self.index(ids),
                                 self.tensor(curve[ids])))
        self.held = self.tensor(q)
        return self.tensor(s), contacts

    def _initial_frames(self):
        from scipy.ndimage import gaussian_filter1d
        # Use pelvis and support orientation to define a common azimuth.
        # The azimuth is a smoothness prior only, never a measured camera angle.
        R = self.R0.detach().cpu().numpy()
        shoe = R[:, 7:9] @ self.z['shoe_mount_basis']
        v = shoe[np.arange(self.n), self.spinfoot.cpu().numpy(), :, 0]
        a = R[:, 0, :, 0]
        b = R[:, 0, :, 2]
        z = v[:, 0]+1j*v[:, 1]
        r = a[:, 1]-1j*a[:, 0]
        hip = b[:, 0]+1j*b[:, 1]
        angle = np.unwrap(np.angle(r+hip*.35+z*.55))
        self.yaw0 = angle.copy()
        for ids in np.split(np.arange(self.n), np.flatnonzero(np.diff(self.ids)>1)+1):
            angle[ids] = gaussian_filter1d(angle[ids], 1.7, mode='nearest')
        self.yaw = self.tensor(Rotation.from_euler('z', angle[:, None]).as_matrix())
        # Undo only the common heading. Averaging local rotations is unstable
        # in a windmill when a single shoulder can point straight up.
        chest = R[:, [0, 3, 6, 9]]
        step = (chest[1:] @ chest[:-1].transpose(0,1,3,2)).sum(1)
        twist = np.arctan2(step[:,1,0]-step[:,0,1],step[:,0,0]+step[:,1,1])
        heading = np.zeros(self.n)
        for take in np.split(np.arange(self.n), np.flatnonzero(np.diff(self.ids)>1)+1):
            if len(take)<2:
                continue
            dt = np.diff(self.times[take])
            delta = twist[take[:-1]]
            blur = lambda x:gaussian_filter1d(x, .92, mode='nearest')
            heading[take[1:]] = np.cumsum(dt*blur(delta)/blur(dt))
        self.body_heading = self.tensor(Rotation.from_euler('z',heading[:,None]).as_matrix())
        self.tip_sd = self.tensor([82.,82.,59.,59.,115.,115.,56.])
        self.baseR = self.R0
        self.pivot = self.J0[self.I, 7+self.spinfoot]*self.spin[:, None] + self.P0*(1-self.spin[:, None])
        self.ankle_ref = self.J0[:, 7:9]

    def _visual_data(self, observations, marks):
        base = observations
        fr = self.track.frame[self.rows]-self.track.frame.min()
        bb = base['boxes'][fr]
        px = np.clip((bb[:, 2:]-bb[:, :2]).max(1), 120, 1500)
        self.sigma = self.tensor(np.sqrt((.012*px)**2+2.0**2))[:, None, None]
        self.yolo = self.tensor(np.nan_to_num(base['raw'][fr]))
        self.detector_ankle = None
        if 'detector_ankle' in self.cfg:
            u = self.cfg['detector_ankle']
            p = np.asarray(u['station_mm'],dtype=float)
            if (p.shape!=(2,3) or not np.isfinite(p).all() or
                    np.max(np.linalg.norm(p,axis=1))>.075*1000):
                raise ValueError('Invalid visible ankle landmark')
            if u['assembly_sha256']!=str(self.z['assembly_sha256']):
                raise ValueError('Detector profile needs the same mounted subject')
            self.detector_ankle = self.tensor(p*.001)
        self.kweight = self.tensor([.54, .25, .25, .26, .26, .93, .93, 1., 1.,
                                    1.05, 1.05, .62, .62, 1., 1., .90, .90, .44, .43, .49, .44, .43, .49])
        g = json.loads(str(self.z['assembly_registration_json']))
        mat = filmed_material(filmed_parameters(g), self.z['skate_dimensions_m'][2])
        # T is the exposed white patch centre. The furthest material point
        # on the outsole has different image coordinates, especially with
        # tights over the heel. B and U denote steel features.
        shift = self.cfg.get('visual_landmarks',{}).get('white_patch_mm',[0,0,9])
        boot_pts = np.stack([mat[6]+np.array(shift)*.001, mat[3], mat[0]])
        self.cap = self.tensor((boot_pts-self.z['shoe_anchor_local_m'][:,None]) @
                               self.z['shoe_mount_basis'].transpose(0, 2, 1))
        self.palm = self.tensor([[.071,-.020,-.002], [-.071,-.020,-.002]])
        keys = 'P H LS RS LE RE LW RW LK RK LA RA LG RG LT LB LU RT RB RU N GC'.split()
        self.mark_order = keys
        self.Jmark = self.index([0,15,16,17,18,19,20,21,4,5,7,8])
        idx = {(int(self.track.frame[i]), int(self.track.pts[i]), str(self.track.shot[i])): j
               for j,i in enumerate(self.rows)}
        active = []
        for rec in marks:
            k = (int(rec['frame']),int(rec['pts']),str(rec['shot']))
            if k not in idx:
                continue
            active.append([idx[k],keys.index(rec['landmark']),float(rec['u']),
                           float(rec['v']),float(rec['sigma_px']),
                           float(rec.get('linear_tail', False))])
        a = np.asarray(active).reshape(-1, 6)
        self.mark_row = self.index(a[:, 0])
        self.mark_id = self.index(a[:, 1])
        self.mark_uv = self.tensor(a[:, 2:4])
        self.mark_sig = self.tensor(a[:, 4:5])
        self.mark_linear = self.tensor(a[:, 5:6]) if np.any(a[:, 5]) else None

    def _prepare_stance_rates(self):
        """Limit the extra freedom to feet coming to, or leaving, the ice.

        A centred cubic derivative combines approach speed and loaded glide
        speed at a landing. Fit their common tangent along with the exposed
        poses. No state, timestamp or segment length is added or moved here.
        """
        self.free_rates = self.cfg.get('stance_rates')
        self.initial_rates = None
        if 'stance_local_rate_rad_s' in self.z:
            self.initial_rates = self.tensor(self.z['stance_local_rate_rad_s'][self.ids])
        if self.free_rates:
            active = (self.old_low<.028)&(self.air[:,None]<.5)&(self.knee[:,None]<.5)
            active &= self.spin[:,None]<.5
            # The multi-camera gap has its own stance IK and root spline.
            nominal_dt = float(self.track.motion_rate[1]) / float(self.track.motion_rate[0])
            seam = ((self.dt-nominal_dt).abs()>.000001)|(~self.successive.bool())
            hold = torch.zeros_like(self.air,dtype=torch.bool)
            hold[:-1]|=seam
            hold[1:]|=seam
            hold[:-1]|=hold[1:].clone()
            hold[1:]|=hold[:-1].clone()
            hold[0]=hold[-1]=True
            active &= ~hold[:,None]
            sig = self.free_rates['sigma_rad_s']
            if len(sig)!=3 or not all(.05<s<15. for s in sig):
                raise ValueError('Require three positive stance velocity scales')
            self.rate_sig = self.tensor(np.repeat(sig,2))[None,:,None]
            self.rate_scale = (active.repeat(1,3)[:,:,None]*self.act[:,None,None]
                               *self.tensor([5.,5.,8.,8.,14.,14.])[None,:,None])
        self.x = torch.nn.Parameter(torch.zeros((self.n, 29 if self.free_rates else 23, 3),
                                                   device=self.device))

    def stance_rates(self):
        if not self.free_rates:
            return self.initial_rates
        w = self.x[:,23:]*self.rate_scale
        return w if self.initial_rates is None else self.initial_rates+w

    def rate_cost(self,J,R):
        raw = self.stance_rates()
        # Penalise joint rates and avoid moving the knee or ankle sideways
        # just to keep an oblique runner clear of the ice.
        reg = (raw/self.rate_sig).square().sum()
        k = [1,2,4,5,7,8]
        w = matvec(R[:,k],raw)
        thigh = torch.linalg.cross(w[:,:2],J[:,4:6]-J[:,1:3])
        shank = thigh+torch.linalg.cross(w[:,:2]+w[:,2:4],J[:,7:9]-J[:,4:6])
        lateral = (shank[:,:,:2]/.34).square().sum()
        knee = (thigh/.40).square().sum()
        return reg+.65*lateral+.72*knee

    def states(self):
        change = self.x[:,:23] * self.delta[None, :, None] * self.act[:, None, None]
        R = axis_angle_to_matrix(change[:, 1:]) @ self.baseR
        # Toe bones follow the ankle. The physical shoe does not move with
        # hypothetical independent toe motion in the liner.
        R = torch.cat([R[:, :10], R[:, 7:9] @ self.U0[:, 10:12], R[:, 12:]], 1)
        rel = self.path @ matvec(R[:, self.parent], self.bone)
        pivot = self.pivot + change[:, 0]
        P = pivot - self.spin[:, None]*rel[self.I, 7+self.spinfoot]
        J = P[:, None]+rel
        U = torch.cat([R[:, :1], R[:, self.parent].transpose(-1, -2) @ R[:, 1:]], 1)
        h = self.view._lowest(J[:, 7:9], R[:, 7:9])
        # Keep the stance explicitly on the new rocker during a spin. Pivot
        # depth and the free leg still move in all dimensions.
        blade,_ = bearing_heights(J[:,7:9],R[:,7:9]@self.view.shoe,self.view.anchor,
                                  self.steel,self.sole)
        lift = -blade[self.I,self.spinfoot]*self.spin*self.act
        off = lift[:, None]*self.eye[2]
        J = J + off[:, None]
        return J, R, U, h+lift[:, None]

    @torch.no_grad()
    def bind_camera_hands(self, layers, reference=None):
        """Keep finger observations active in the joint fit, including in holds."""
        from .programme_grasp import hand_stations
        from .programme_world_motion import evaluate_fk
        for key in ('frame','pts','shot','exposure_frame'):
            np.testing.assert_array_equal(layers[key],getattr(self.track,key))
        np.testing.assert_array_equal(layers['motion_state'],self.axis.row_to_state)
        np.testing.assert_array_equal(layers['motion_state_ns'],self.axis.time_ns)
        if (str(layers['source_sha256'])!=str(self.z['source_sha256']) or
                str(layers['camera_sha256'])!=str(self.z['camera_sha256'])):
            raise ValueError('Hand measurements from a different source')
        local = quat_matrices(self.z['local_quaternion'])
        if reference is not None:
            for k in ('camera_sha256','source_sha256'):
                if str(reference[k])!=str(self.z[k]):
                    raise ValueError('Inconsistent finger reference')
            np.testing.assert_array_equal(reference['motion_state_ns'],self.axis.time_ns)
            self.hand_neutral = quat_matrices(reference['local_quaternion'][:,25:])
            if self.grip_target:
                self._finger_blend(local)
        root = self.z['pelvis_world_m']
        J,R,_,_ = evaluate_fk(root[self.ids],local[self.ids],self.z,self.z['mount_local_m'])
        stations = hand_stations(J,R,self.z['rest'])
        self.hand_template = self.tensor((stations-J[:,20:22,None])@R[:,20:22])
        measured = np.asarray(layers['whole'])[self.rows]
        raw = np.nan_to_num(measured[:,91:133].reshape(len(self.rows),2,21,3))
        raw = self.tensor(raw)
        v = self.view
        self.hand_target = raw[...,:2]
        confidence = raw[...,2].clamp(0.,1.)
        self.hand_index = v.key_id[:,9:11]-9
        if not torch.equal(self.hand_index.sort(1).values,
                           self.index([[0,1]]).expand(len(self.rows),2)):
            raise ValueError('Non-bijective wrist ownership')
        self.hand_rows = torch.arange(len(self.rows),device=self.device)[:,None]
        self.hand_state = self.row[:,None]
        joint = self.tensor(J[:,20:22])[self.hand_state,self.hand_index]
        depth = ((joint-v.cam[:,None,:3])*v.cam_rot[:,None,2]).sum(2)
        extent = (.085*v.cam[:,None,6]/depth.clamp_min(.8)).clamp_min(2.)
        dist = (v._project(joint)-raw[:,:,0,:2]).norm(dim=-1)
        ctrl = self.tensor(np.nan_to_num(measured[:,9:11]))
        mismatch = (ctrl[:,:,:2]-raw[:,:,0,:2]).norm(dim=-1)
        reliable = confidence[:,:,0]*(extent/12.).clamp(max=1.)
        reliable = reliable/(1.+(dist/(extent*1.5+5.))**2)
        reliable = reliable/(1.+ctrl[:,:,2]*(mismatch/(extent*.8+3.))**2)
        # Keep both hypotheses for superimposed detections. Avoid making the
        # unseen arm chase a duplicate image of the hand in front.
        spread = (raw[:,0,0,:2]-raw[:,1,0,:2]).norm(dim=-1)
        clash = (spread[:,None]<extent*.38)&(dist>extent*.66)
        reliable *= torch.where(clash,.13,1.)
        reliable *= 1.-.96*self.hidden_hands[self.hand_state,self.hand_index]
        strength = ((confidence-.04)/.75).clamp(.018,1.15)*(confidence>0)
        w = strength*reliable[:,:,None]*v.mix[:,None,None]
        w[:,:,0] *= .75
        self.hand_sigma = (extent*.124+1.95)[:,:,None,None]
        self.hand_weight = w
        print('hand observations',int((w>0.).sum()),'reliable',int((w>.25).sum()),flush=True)

    def _finger_blend(self, local):
        """Blend each approach once from the registered open-hand prior."""
        from .programme_held_pose import blend_rotation,ease
        for hand,foot,idx,ramp,F in self.hand_shapes.values():
            frames = self.ids[idx]
            first = hand*15
            original = self.hand_neutral[frames,first:first+15]
            local[frames,25+first:40+first] = blend_rotation(
                original,np.broadcast_to(F,original.shape),ease(ramp)[:,None,None])

    def bind_digit_marks(self, records):
        """Attach observed pads in anatomical order, independent of detector swaps."""
        if not hasattr(self,'hand_template'):
            raise ValueError('Missing articulated hand model')
        ix = {(int(self.track.frame[i]),int(self.track.pts[i]),str(self.track.shot[i])):j
              for j,i in enumerate(self.rows)}
        show = []
        for v in records:
            key = int(v['frame']),int(v['pts']),str(v['shot'])
            if key not in ix:
                continue
            r = ix[key]
            name = v['landmark']
            if int(self.track.exposure_frame[self.rows[r]]) != int(v['exposure_frame']):
                raise ValueError('Manual fingertip exposure mismatch')
            side,station = 'LR'.index(name[0]),int(name[1:])
            if not 0<=station<=20 or not np.isfinite(float(v['sigma_px'])) or float(v['sigma_px'])<=0:
                raise ValueError('Invalid hand station')
            show.append((r,side,station,float(v['u']),float(v['v']),float(v['sigma_px'])))
        if show:
            a = np.asarray(show)
            if not np.isfinite(a).all():
                raise ValueError('Nonfinite original glove mark')
            self.finger_marks = (self.index(a[:,:3]),self.tensor(a[:,3:5]),self.tensor(a[:,5:6]))

    def finger_pad_loss(self,J,R,stage):
        idx,seen,sigma = self.finger_marks
        r,h,k = idx.unbind(1)
        i = self.row[r]
        p = self.hand_template[i,h,k]
        world = J[i,h+20]+matvec(R[i,h+20],p)
        uv = self.view.optical(self.view.cam[r],self.view.cam_rot[r],world[:,None])[:,0]
        dx = (uv-seen)/sigma/[1.70,1.30,1.07,1.][stage]
        return self.cfg['digit_marks']['weight']*(robust(dx,2.4)*self.view.mix[r,None]).sum()

    def hand_pixels(self,J,R,stage):
        world = J[:,20:22,None]+self.hand_template@R[:,20:22].transpose(2,3)
        sample = world[self.hand_state,self.hand_index]
        uv = self.view._project(sample)
        dx = uv-self.hand_target
        sigma = self.hand_sigma*[1.7,1.28,1.08,1.][stage]
        # Aggregate the correlated points of one hand, retaining separate
        # wrist-relative orientation information. Avoid pulling a rigid
        # shoe to the wrong depth to explain an occluded fingertip.
        image = robust(dx/sigma,1.9)
        relative = robust((dx-dx[:,:,:1])/sigma,1.65)
        loss = ((.70*image+.39*relative)*self.hand_weight[...,None]).sum((2,3))
        factor = 1.-.73*self.held[self.hand_state,self.hand_index]**2
        return self.cfg['hand_observations']['scale']*(loss*factor).sum()

    def measured(self, J, R):
        palm = J[:, 20:22]+matvec(R[:, 20:22], self.palm)
        cap = J[:, 7:9, None]+self.cap @ R[:, 7:9].transpose(-1, -2)
        v = self.view
        coco = v.cw @ J + torch.einsum('ojk,njdk->nod', v.co, R)
        if self.detector_ankle is not None:
            # Keep anatomical axes, manual ankle readings, skin and hardware
            # independent of where image detectors localise the covered ankle.
            centre = J[:,7:9]+matvec(R[:,4:6],self.detector_ankle)
            coco = torch.cat([coco[:,:15],centre],dim=1)
        foot = J[:, 7:9, None]+v.foot_local @ R[:, 7:9].transpose(-1, -2)
        all3 = torch.cat([coco, foot.flatten(1,2), J[:,self.Jmark], palm,
                          cap.flatten(1,2), coco[:, :1], palm.mean(1,keepdim=True)], 1)
        uv = v._project(all3[self.row])
        return uv[:, :23], uv[self.mark_row, self.mark_id+23], palm


    def image_losses(self, J, R, U, *, stage, update):
        v = self.view
        uv, yp, palm = self.measured(J, R)
        raw = uv.gather(1,v.key_id[...,None].expand(-1,-1,2))-v.key_uv
        scale = [1.65, 1.15, .95, .90][stage]
        sigma = self.sigma*scale
        # Ambiguous detector identities remain robust evidence. Independently
        # read limbs receive a smaller uncertainty in the ambiguous spins.
        data = robust(raw/sigma, 2.1)*v.key_w[...,None]*self.kweight[None,:,None]
        aux = robust((uv[:, :17]-self.yolo[:, :, :2])/(1.24*sigma), 1.8)
        data2 = aux*self.yolo[:, :, 2:].square()*v.mix[:, None, None]
        residual = (yp-self.mark_uv)/(self.mark_sig*scale)
        mark = robust(residual, 2.8)
        if self.mark_linear is not None:
            # A verified path through an overlap must still pull when it
            # starts well away from the robust detector solution. Match the
            # central curvature, then retain a bounded, nonzero gradient.
            linear = 2. * 2.8**2 * (torch.sqrt(1. + (residual / 2.8).square()) - 1.)
            mark = torch.lerp(mark, linear, self.mark_linear)
        cost = dict(pose=data.sum()+.11*data2.sum(), reads=3.2*mark.sum())
        if hasattr(self,'hand_template'):
            cost['hand_px'] = self.hand_pixels(J,R,stage)
            if hasattr(self,'finger_marks'):
                cost['tips'] = self.finger_pad_loss(J,R,stage)
        A, P = R[:, 7:9], J[:, 7:9]
        obs = v.material_residuals(J, R, P, A)
        def group(key, sigma, radius=2.):
            e, w = obs[key]
            return (robust(e/(sigma*scale), radius)*w/w.sum(-1, keepdim=True).clamp(min=1.)).sum()
        cost['boots'] = (4.1*(group('empty',2.65)+group('cover',2.65))+
                        6.2*group('union',3.2)+1.55*group('upper',2.65))
        e, w = obs['steel']
        norm = w / w.sum(-1, keepdim=True).clamp_min(1.e-4)
        relative = e-(e*norm).sum(-1, keepdim=True)
        cost['steel'] = (6.*group('steel',1.65)+
                    2.*(robust(relative/(1.4*scale))*norm*v.mix[:,None,None]).sum())
        if hasattr(v, 'landmarks'):
            i, foot, q, meas, weight, sig = v.landmarks
            sample = self.row[i]
            pred = P[sample, foot] + matvec(A[sample, foot], q)
            u = v.optical(v.cam[i],v.cam_rot[i],pred[:, None])[:, 0]
            e = (u-meas)/(sig*scale)
            # A repeatedly resolved hand-held blade can be several pixels
            # away from a coarse seed, including in the same direction over
            # many turns. Keep a linear tail on its independent material reads.
            obs = robust(e)
            repeated = self.spin[sample,None]*(weight>=1.45)
            linear = 8.*(torch.sqrt(1.+.25*e.square())-1.)
            cost['equipment'] = (weight * (obs+repeated*linear*.74)).sum()*1.7
        if hasattr(self,'visible'):
            cost['rim'] = self.visible_rims_loss(J,R,stage)
        if hasattr(self,'photo'):
            cost['photo'] = self.hardware_loss(J,R,stage)
        if hasattr(self,'web_data'):
            cost['raised'] = self.raised_steel(J,R,stage)
        if self.shape is not None:
            cost['subject'] = [1.,1.25,1.4,1.4][stage]*self.shape(J,R,U,update)
        return cost, palm

    @staticmethod
    def wrist_penalty(wrist):
        align = wrist[...,0,0]
        twist = (wrist[...,1,1]+wrist[...,2,2])/(1+align).clamp_min(.1)
        lateral = wrist[...,2,0]
        return (.46*((align-1.).square()+(lateral/.47).square())+
                ((align-.385).clamp_max(0)/.081).square()+
                ((lateral.abs()-.536).clamp_min(0)/.096).square()+
                ((twist-.742).clamp_max(0)/.073).square()+
                .82*(1.-twist).clamp_min(0))

    def physical(self, J, R, U, floor, stage):
        strength = [0.24, .65, 1., 1.][stage]
        # Flexion of the anatomical limbs in the neutral skeleton.
        # X flexion at the knee, with bounded abduction and tibial twist.
        k, a = U[:,4:6], U[:,7:9]
        elbow, wrist = U[:,18:20], U[:,20:22]
        flex = torch.atan2(k[...,2,1], k[...,1,1])
        flex = torch.where(flex < -2., flex+2.*np.pi, flex)
        knee = ((k[...,0,1]/.147).square() + (k[...,0,2]/.265).square()
                  + ((k[...,0,0]-.84).clamp_max(0)/.044).square()
                  + ((flex+.055).clamp_max(0)/.04).square()
                  + ((flex-2.78).clamp_min(0)/.075).square())
        if self.cfg.get("knee_axis_guard"):
            # The apparent flexion about local X can go to zero when an
            # occluded leg bends sideways instead. Bound both off-axis
            # components, allowing more tibial rotation in deep flexion.
            bend = (1.-k[...,1,1]).clamp(0.,1.)
            knee = knee + ((k[...,0,1].abs()-.105-.044*bend).clamp_min(0)/.019).square()
            knee = knee + ((k[...,0,2].abs()-.205-.185*bend).clamp_min(0)/.034).square()
            knee = knee + ((.90-k[...,0,0]).clamp_min(0)/.019).square()
        limb = ((a[...,1,0]/.16).square()+(a[...,2,0]/.22).square()+
                ((a[...,0,0]-.865).clamp_max(0)/.042).square()+
                ((a[...,1,1]-.56).clamp_max(0)/.055).square()+
                ((a[...,2,1]+.56).clamp_max(0)/.073).square())
        elbow_bend = elbow[...,2,0]*self.eye[0,:2] - elbow[...,2,0]*self.eye[1,:2]
        limb += ((elbow[...,1,0]/.16).square()+
                ((elbow_bend+.09).clamp_max(0)/.06).square()+
                ((elbow[...,0,0]+.86).clamp_max(0)/.08).square())
        # X is the local longitudinal axis of the forearm. Decompose
        # swing and residual twist. Pronation is shared with the forearm,
        # so a hand cannot turn around its own longitudinal axis to chase
        # an image or a grip. Constrain direction and axial rotation
        # separately even when the hand is strongly flexed.
        limb += self.wrist_penalty(wrist)
        spine = U[:, [3,6,9,12,13,14,15]]
        spine_angle = (spine-self.eye).square().sum((-1,-2))*.5
        backbone = .36*(spine_angle/.42**2).sum() + (
                    (spine_angle-.74).clamp_min(0)/.22).square().sum()
        if self.cfg.get("spine_guard"):
            backbone = backbone + trunk_rotation_loss(U).sum()
        if self.cfg.get("arm_axis_guard"):
            backbone = backbone + arm_rotation_loss(U).sum()
        anatomy = strength*(1.15*knee.sum() + .72*limb.sum() + backbone)
        # Spin leg arrangement. The crossed lower leg is under the thigh and
        # never passes through the support shoe.
        folded = self.tensor(self.legacy_sit)
        form = ((J[:,5,2]-J[:,4,2])/.092).square()*folded
        form += ((J[:,0,2]-J[:,4,2]-.052).clamp_min(0)/.049).square()*folded
        form += ((J[:,8,2]-J[:,5,2])/.11).square()*folded
        for i, leg, profile, weight in self.reviewed_sits:
            form[i] += sit_spin_loss(J[i], leg, profile)*weight
        for i,h,limit,sigma in self.extension:
            # The observed straight line admits small flexion and neutral
            # skeletal offsets. Apply it only during reviewed extensions.
            form[i] += ((flex[i,h]-limit).clamp_min(0.)/sigma).square()
            if self.cfg.get("knee_axis_guard"):
                # True swing of the lower leg, independent of its twist.
                angle = torch.acos(k[i,h,1,1].clamp(-.999999,.999999))
                form[i] += ((angle-limit).clamp_min(0.)/sigma).square()
        for i,h,max_height,max_roll in self.passes:
            # A low pass has no prescribed ice contact or measured height.
            # A broad envelope rules out the wrong side of a folded knee.
            form[i] += ((J[i,7+h,2]-max_height).clamp_min(0.)/.027).square()
            form[i] += ((R[i,0,2,0].abs()-max_roll).clamp_min(0.)/.064).square()
        # The support ice plane is an inequality for a free leg and an
        # equality only on an appropriate stance.
        ground = (1-self.air)*(1-self.knee)
        blade,sole = bearing_heights(J[:,7:9],R[:,7:9]@self.view.shoe,
                                     self.view.anchor,self.steel,self.sole)
        low = blade.amin(1)
        m = [.010, .004, .0016, .0007][stage]
        ice = (ground*robust(low/m)).sum()
        ice += ((low/(2.8*m)).square()*ground).sum()
        certain = (self.support>.93)*ground[:,None]
        ice += .32*((blade/(2.8*m+.001)).square()*certain).sum()
        ice += 1.4*(floor.clamp_max(0)/m).square().sum()
        ice += (ground[:,None]*self.support*robust(blade/(m+.005))).sum()
        ice += ((J[:,4:6,2]-.035).clamp_max(0)/.008).square().sum()
        ice += ((J[:,18:22,2]-.011).clamp_max(0)/.01).square().sum()
        ice += ((J[:,15,2]-.094).clamp_max(0)/.027).square().sum()
        ice += (self.bal*robust((low-.013).clamp_max(0)/.006)).sum()
        # Guard the two shells, important during change of foot and takeoff.
        x = self.view.boot_hull_t[:, ::5]
        probes = J[:,7:9,None]+x @ R[:,7:9].transpose(-1,-2)
        probes_d = torch.cdist(probes[:,0],probes[:,1])
        sep = ((probes_d.amin((1,2))-.022).clamp_max(0)/.005).square().sum()
        # Knee, forearm, thigh, shin and wrist clearance. With a grasp the
        # hand may touch the blade; the wrist bone must remain exterior.
        ankle = J[:,7:9]
        head = J[:,15:16]
        other = ankle.flip(1)
        bone = torch.stack([J[:,4:6].flip(1), other, (other+J[:,4:6].flip(1))*.5],2)
        body = torch.cat([bone, head[:,None].expand(-1,2,-1,-1),
                         J[:,None,18:22].expand(-1,2,-1,-1)], 2)
        d = torch.cdist(probes,body).amin(2)
        sep += (((d-self.body_gap).clamp_max(0))/.012).square().sum()
        ice += (self.loaded*(blade/(1.55*m+.00045)).square()).sum()
        # A leaning boot can brush the ice. Its plastic or leather rim must
        # not carry the skater or replace a blade as the measured ground.
        ice += (((sole-.0015).clamp_max(0)/(m+.00008)).square()*ground[:,None]).sum()
        ice += self.ice_skin(J,R,U,blade,stage)
        for ids, joints, sigma, step in self.stationary:
            held = J[ids[:, None], joints]
            ice += ((held-held.mean(0))/sigma).square().sum()
            ice += (torch.diff(held, dim=0)/step).square().sum()
        for ids,hold,stance in self.cropped:
            ice += ((blade[hold]/(m+.0007)).square()).sum()
            # Projected depth is weak or absent in this part of the shot.
            # Use stance + continuity to constrain inferred lower limbs.
            ice += .4*((J[ids,0,:2]-self.J0[ids,0,:2])/.052).square().sum()
            ice += ((J[hold,7:9,:2]-stance)/.019).square().sum()
            ice += ((J[ids,7:9,2]-.27).clamp_min(0)/.025).square().sum()
            ice += .13*((U[ids,1:9]-self.U0[ids,1:9])/.18).square().sum()
            ice += ((torch.diff(J[ids,7:9],dim=0))/.064).square().sum()
        return dict(anatomy=anatomy, form=form.sum(), ice=ice, separation=sep)

    def bind_spinning_motion(self, strength=1.):
        """Weight co-rotating regularity within each filmed phase.

        Distinguish holds from windmills, arm changes and the first part
        of a leg lift. Never estimate a single yaw for a complete spin.
        """
        weight = np.zeros(self.n)
        phase = np.zeros(self.n,int)
        self.proximity = []
        self.spin_geometry = None
        if self.cfg['co_rotating_hold'].get('runner_frame'):
            extended = np.zeros(self.n)
            for entry in self.cfg["spin_holds"]:
                use = np.flatnonzero(self.selected_span(entry))
                if len(use) and entry.get("extended_support", False):
                    tt = self.times[use]
                    extended[use] = np.clip(np.minimum(tt-tt[0],tt[-1]-tt)/.12,0.,1.)
                for p in entry.get("proximity", []):
                    lo, hi = p["range"]
                    inside = np.minimum(self.times-lo, hi-self.times)
                    ii = np.flatnonzero(inside >= -1.e-5)
                    if len(ii):
                        self.proximity.append((self.index(ii), *p["joints"], *p["distance_m"],
                                               self.tensor(np.clip(inside[ii]/.12+.2,0.,1.))))
            i = np.flatnonzero(self.spin.detach().cpu().numpy() > .5)
            if len(i):
                self.spin_geometry = (self.index(i), self.spinfoot[self.index(i)], self.tensor(extended[i]))
        for n,(kind,i,w) in enumerate(self.holds,1):
            base = {'side_camel':.60,'camel':.54,'upright':.34,'i_spin':1.35,
                    'side_layback':.35,'donut_catch':.95,'windmill':.056,
                    'leg_raise':.11,'sit':.86,'biellmann':1.40,'haircutter':.48}.get(kind,w)
            phase[i] = n
            d = self.times[i]
            edge = np.minimum(d-d[0],d[-1]-d)
            weight[i] = strength*base*np.clip((edge+.023)/.158,.10,1.)
        i = np.flatnonzero((phase[1:]==phase[:-1])&(phase[1:]>0)&(np.diff(self.ids)==1)
                           &(np.diff(self.spinfoot.cpu().numpy())==0))
        k = np.flatnonzero(np.diff(i)==1)
        if len(k):
            self.moving_axes = (self.index(i),self.index(k),
                                self.tensor(np.minimum(weight[i],weight[i+1])))

    def spinning_motion(self,J,R,stage):
        """Fit the relative motion of the complete articulated hold.

        A two-dimensional orthogonal Procrustes solution gives the common
        yaw increment of the pose for each pair of samples. Penalise jitter
        in the residual positions, orientations and yaw rate after removing
        this increment. No fixed rotation speed, world spin centre or
        absolute blade angle is imposed.
        """
        i,k,w = self.moving_axes
        index = torch.cat([i,i+1])
        centre = J[index,7+self.spinfoot[index]]
        ids = [0,1,2,4,5,7,8,15,16,17,18,19,20,21]
        points = J[index][:,ids]-centre[:,None]
        B = R[index,7:9] @ self.view.shoe
        frames = torch.cat([R[index][:,[0,9]],B],1)
        # Match axial frames as three virtual points, independent of any
        # SMPL-X ankle offset. They stabilise an almost vertical I position.
        extent = .24
        x = torch.cat([points,extent*frames.transpose(2,3).flatten(1,2)],1)
        a,b = torch.chunk(x,2,dim=0)
        co = (a[:,:,:2]*b[:,:,:2]).sum((1,2))
        sn = (a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]).sum(1)
        phi = torch.atan2(sn,co)
        cs,si = torch.cos(phi),torch.sin(phi)
        zz = torch.zeros_like(cs)
        Q = torch.stack([cs,-si,zz,si,cs,zz,zz,zz,torch.ones_like(cs)],1).view(-1,3,3)
        dt = self.dt[i]
        v = (b-a@Q.transpose(1,2))/dt[:,None,None]
        cm = torch.minimum(w[k],w[k+1])
        step = .5*(dt[k]+dt[k+1])
        acc = (v[k+1]@Q[k+1]-v[k])/step[:,None,None]
        rate = phi/dt
        speed_change = (rate[k+1]-rate[k])/step
        # The proximal limb is free to rise gradually. A fast limit on an
        # elbow or hand is inappropriate during the grip transition.
        sd = self.tensor([.19,.20,.20,.32,.32,.37,.37,.32,.28,.28,.46,.46,.43,.43]+
                         [.31]*6+[.29]*6)[None,:,None]
        e = .68*(robust(v/sd,1.8).sum((1,2))*w).sum()
        e += .24*((v/sd).square().sum((1,2))*w).sum()
        e += .65*((acc/(sd*18.)).square().sum((1,2))*cm).sum()
        e += 1.2*((speed_change/13.).square()*cm).sum()
        return e*[.07,.28,.72,1.][stage]

    def motion(self, J, R, U, stage):
        v = self.view
        com = ((J[:,self.mass_id]+matvec(R[:,self.mass_id], self.mass_m))*
               self.mass_frac[None,:,None]).sum(1)
        def speed(x):
            return torch.diff(x.flatten(1),dim=0)/self.dt[:,None]
        def accel(x):
            return 2.*torch.diff(speed(x),dim=0)/(self.dt[:-1]+self.dt[1:])[:,None]
        def sm(x, weight):
            return (x.flatten(1).sum(1)*weight).sum()
        bal = accel(com)
        delta = self.eye[2]*9.80665
        strength = [.42, .79, 1., 1.][stage]
        dyn = (sm(robust((bal+delta)/[5.,2.6,1.1,1.][stage]),self.middle*self.bal[1:-1])
               + sm(robust(bal/6.5), self.middle*(1.-self.bal[1:-1])))
        dyn += .13*sm(robust(accel(J[:,[4,5,7,8,15,20,21]])/32.), self.middle)
        rel = R[:-1,0].transpose(-1,-2) @ R[1:,0]
        dU = U[:-1,1:].transpose(-1,-2) @ U[1:,1:]
        main = torch.cat([rel[:,None],dU],1)
        omega = (main-self.eye).flatten(1)/self.dt[:,None]
        domega = 2.*torch.diff(omega,dim=0)/(self.dt[:-1]+self.dt[1:])[:,None]
        # Local rates independent of whole-body yaw. Suppress high-frequency
        # orientation reversals even when an occluded hand has a good 2D fit.
        smooth = .115*sm(robust(omega/9.),self.successive)
        smooth += .077*sm(robust(domega/83.), self.middle)
        fast = torch.maximum(self.spin,self.air)
        revolving = torch.maximum(fast[1:],fast[:-1])
        # A large whole-body yaw is expected in flight. Apply the speed
        # barrier to joint-relative rotations in that interval.
        smooth += .55*sm(((omega[:,9:].abs()-17.).clamp_min(0)/4.).square(),self.successive)
        smooth += .55*sm(((omega[:,:9].abs()-17.).clamp_min(0)/4.).square(),
                          self.successive*(1-revolving))
        # Form consistency in a slowly moving frame. Most of this term
        # compares relative rotations and cannot force a wrong angular speed.
        same = self.successive*self.spin[1:]*self.spin[:-1]
        form = torch.minimum(self.form[:-1],self.form[1:])
        corot = self.yaw.transpose(-1,-2) @ R[:,0]
        flat = (U[1:,1:]-U[:-1,1:]).flatten(1)/self.dt[:,None]
        spin = .32*sm(robust(flat/2.25),same*form)
        spin += .43*sm(robust(speed(corot)/3.),same*(.2+form))
        # A pose may evolve over several revolutions. Compare within held
        # phases only, and leave the windmill and lifting sequence unlocked.
        for k,i,w in self.holds:
            if w<.25 or not len(i):
                continue
            ui = U[self.index(i),1:]
            spin += (.18*w*robust((ui-ui.mean(0))/.19)).sum()
            if k=='side_camel' and len(i)>6:
                # During a bent-knee camel the calf repeatedly disappears
                # behind the thigh. Resist a switch between IK branches.
                free = int(self.free_foot[i[len(i)//2]])
                lower = ui[:,[free,3+free,6+free]]
                avg = lower.mean(0)
                spin += .82*(((lower-avg)/.22).square()).sum()
            if len(i)>3:
                # In the rotating body frame a split or catch can change
                # during a revolution, but not alternate at the frame rate.
                tu = self.dt[self.index(i[:-1])]
                dv = ui.diff(dim=0)/tu[:,None,None,None]
                dd = dv.diff(dim=0)*2./(tu[1:]+tu[:-1])[:,None,None,None]
                spin += .09*w*((dd/58.).square()).sum()
        # A saturated reprojection loss must not make an instantaneous
        # velocity change cheaper than small residuals across several frames.
        level = [.27,.58,1.,1.][stage]
        free = self.air[1:-1]*self.air[2:]*self.air[:-2]
        scale = torch.where(free>0,2.1,8.8)
        dynamic = (bal+free[:,None]*delta)/scale[:,None]
        dyn += level*sm(dynamic.square(),self.middle)
        dyn += level*sm(((bal[:,:2].abs()-10.).clamp_min(0)/3.5).square(),self.middle)
        dyn += level*sm(((bal[:,2:].abs()-24.).clamp_min(0)/9.).square(),self.middle)
        # Inverse kinematics can hide a wrist flip behind several individually
        # acceptable joint angles. Limit rapid reversals relative to the trunk.
        # Preserve actual off-axis reach and airborne or spin yaw, including
        # across unequal camera intervals. These are soft costs, in m/s^2.
        rel = (J[:,[20,21,18,19,7,8,15]]-J[:,:1]) @ self.body_heading
        a = accel(rel).view(-1,7,3).norm(dim=2)/self.tip_sd
        dyn += level*sm(.45*a.square()+19.*(a-1.).clamp_min(0).square(),self.middle)
        speed_limb = (main-self.eye).square().sum((2,3)).clamp(min=1.e-12).sqrt()*.70710678/self.dt[:,None]
        rate_limit = self.frame_rates[None]+self.eye[0,0]*(revolving[:,None]*21.)*(
                     torch.arange(22,device=self.device)==0)
        smooth += level*.86*sm(((speed_limb-rate_limit).clamp_min(0)/3.6).square(),self.successive)
        smooth += level*.32*sm((((domega.abs()-180.).clamp_min(0))/135.).square(),self.middle)
        # One-frame reversals of a blade or a palm are especially hard to
        # detect at short-axis views. Keep local joint rates continuous.
        end = speed_limb[:,[7,8,20,21]]
        smooth += level*1.2*sm(((end-10.4).clamp_min(0)/2.2).square(),self.successive)
        smooth += level*.24*sm(((end-5.5).clamp_min(0)/3.3).square(),self.successive)
        rates = domega.reshape(len(domega),22,9)[:,[7,8,20,21]]
        smooth += level*.24*sm((rates/124.).square(),self.middle)
        # Check the norm of rotation speed too. A diagonal hip or shoulder
        # flip can satisfy every component-wise limit separately. These
        # joint-relative rates are independent of the spin axis and cuts.
        proximal = [1,2,4,5,16,17,18,19]
        rates = domega.reshape(len(domega),22,9)[:,proximal]
        swing = speed_limb[:,proximal]
        smooth += level*1.15*sm(((swing-12.6).clamp_min(0)/2.3).square(),self.successive)
        smooth += level*.085*sm((rates/112.).square(),self.middle)
        upper_body = [3,6,9,12,13,14,15,16,17,18,19]
        excess = speed_limb[:,upper_body]-self.frame_rates[upper_body]
        smooth += level*2.5*sm((excess.clamp_min(0)/2.2).square(),self.successive)
        local_acc = domega.reshape(len(domega),22,9)[:,upper_body]
        smooth += level*.24*sm((local_acc/125.).square(),self.middle)
        # A wrist may have a smooth local curve while the collar, shoulder
        # and elbow together rotate it a full quarter-turn in one sample.
        upper = R[:,16:22]
        body = R[:,9:10].transpose(-1,-2)@upper
        # Use the rotating ribcage frame. Absolute upper-limb speed was
        # forcing the forearms backwards during the fast airborne turns.
        diff = body[:-1].transpose(-1,-2) @ body[1:]
        upper_rate = (diff-self.eye).square().sum((2,3)).clamp(min=1.e-12).sqrt()*.70710678/self.dt[:,None]
        smooth += level*2.*sm(((upper_rate-15.).clamp_min(0)/3.1).square(),self.successive)
        for g,weight in self.compact:
            # Measure the ankle and shin rotations in the turning pelvis frame,
            # so a whole-body turn does not masquerade as a kick or blade flip.
            legs = R[g,0:1].transpose(-1,-2) @ R[g,4:9]
            if len(g)>1:
                turn = legs[:-1].transpose(-1,-2) @ legs[1:]
                rate = (turn-self.eye)/self.dt[g[:-1],None,None,None]
                omega2 = .5*rate.square().sum((-1,-2))
                spin += 1.35*(torch.maximum(weight[1:],weight[:-1])[:,None]*
                               torch.log1p(omega2/5.4**2)).sum()
                spin += .67*(((omega2.clamp_min(1.e-8).sqrt()-12.).clamp_min(0)/2.8).square()).sum()
                spin += .46*(((rate[1:]-rate[:-1])/5.7).square()).sum()
            local = U[g[:,None],self.pack_joints]
            palms = J[g,20:22]+matvec(R[g,20:22],self.palm)
            chains = torch.cat([J[g,18:22],palms],1)
            rel_pos = (chains-J[g,9,None])@R[g,9]
            delta_xyz = rel_pos-self.pack_target
            posture = ((delta_xyz[:,:2]/.053).square().sum((1,2))+
                     (delta_xyz[:,2:4]/.038).square().sum((1,2))+
                     (delta_xyz[:,4:]/.035).square().sum((1,2)))
            closeness = ((palms[:,0]-palms[:,1]).norm(dim=1)-.042).clamp_min(0)
            spin += ((weight**3)*(posture+1.3*(closeness/.011).square())).sum()
            spin += .23*((weight**4)*((local-self.pack_pose)/.32).square().sum((1,2,3))).sum()
            if len(g)>1:
                same = self.successive[g[:-1]]*torch.minimum(weight[1:],weight[:-1])
                spin += (.16*same**3*((local[1:]-local[:-1])/.096).square().sum((1,2,3))).sum()
                spin += (.35*same**3*((rel_pos[1:]-rel_pos[:-1])/.020).square().sum((1,2))).sum()
        xyz = accel(J[:,[4,5,7,8,18,19,20,21]]).view(-1,8,3)
        limit = 85.+95.*self.spin[1:-1]+120.*self.air[1:-1]
        smooth += level*sm(((xyz.norm(dim=-1)-limit[:,None]).clamp_min(0)/35.).square(),self.middle)
        # The world motion of each leg includes rotation of the pelvis.
        # Highly accelerated ankles are normal in a spin or a jump, but
        # unsustainable while slowly changing edge.
        fast = torch.maximum(self.spin,self.air)
        normal = self.middle*(1.-torch.maximum(fast[:-2],torch.maximum(fast[1:-1],fast[2:])))
        limb_a = accel(J[:,[4,5,7,8,18,19,20,21]])
        smooth += level*.51*sm(((limb_a.abs()-63.).clamp_min(0)/48.).square(), normal)
        for group,height,null in self.air_knots:
            ballistic = null @ (com[group]+height[:,None]*delta.new_tensor([0.,0.,1.]))
            dyn += .92*(ballistic/[.010,.004,.002,.0013][stage]).square().sum()
        for g,w,sign in self.crossed_air:
            # In pelvis coordinates the feet pass close together. Their
            # depth order remains observable across successive views even
            # when both boots project into a single silhouette.
            pts = (J[g,4:9]-J[g,:1])@R[g,0]
            d = pts[:,3]-pts[:,4]
            over = torch.stack([(d[:,0]+.048).clamp_min(0),
                                (.095-sign*d[:,2]).clamp_min(0),
                                (d[:,1].abs()-.100).clamp_min(0),
                                (d[:,2].abs()-.238).clamp_min(0)],dim=1)
            spin += (w[:,None]**5*(over/[.018,.012,.008,.006][stage]).square()).sum()
            if len(g)>1:
                same = self.successive[g[:-1]]*torch.minimum(w[1:],w[:-1])
                vel = torch.diff(pts,dim=0)/self.dt[g[:-1],None,None]
                spin += (same[:,None]**3*((vel.norm(dim=2)-1.28).clamp_min(0)/.55).square()).sum()
                if len(g)>2:
                    acc = torch.diff(vel,dim=0)
                    spin += ((same[1:]*same[:-1])[:,None,None]*(acc/1.21).square()).sum()
        if self.turn_marks is not None:
            index,target,w = self.turn_marks
            axis = torch.nn.functional.normalize(R[index,0,:2,0],dim=-1)
            spin += (w[:,None]*robust((axis-target)/.155)).sum()
        root_move = J[:,0]-self.J0[:,0]
        prior = .14*sm(robust(root_move/.08), 1.-.38*self.spin)
        prior += .08*sm(robust((U-self.U0)/.29),1.-.56*self.spin)
        prior += .052*sm(robust((R-self.R0)/.34),1.-.60*self.spin)
        # Rolling/gliding velocity at a material point, using the original
        # non-uniform dt even on the high-to-low cut.
        boot = R[:,7:9] @ v.shoe
        center = J[:,7:9]+matvec(boot,self.runner_ref-v.anchor)
        side = torch.nn.functional.normalize(boot[1:,:,:2,1]+boot[:-1,:,:2,1], dim=-1)
        vel = torch.diff(center[:,:,:2],dim=0)/self.dt[:,None,None]
        on = self.support
        glide = (robust((side*vel).sum(-1)/.46) * torch.minimum(on[1:],on[:-1])
                 * (1.-.79*self.spin[1:,None])*self.successive[:,None]).sum()
        costs = dict(dynamics=dyn*strength, continuity=smooth*strength, prior=prior,
                     corotation=spin, glide=glide*strength)
        if self.edge_review is not None:
            costs['edge_motion'] = strength*reviewed_edge_motion(
                center, boot, com, self.dt, self.successive, self.edge_review)
        if self.cfg.get('blade_continuity',0.):
            turn = blade_turn_loss(boot,self.dt,self.successive,fast)
            costs['blade_turn'] = float(self.cfg['blade_continuity'])*turn
        if self.cfg.get('blade_material_motion'):
            # Differentiate fixed points, never the migrating contact. Use a
            # larger envelope for airborne and co-rotating movements.
            p = J[:,7:9,None]+self.edge_samples@R[:,7:9].transpose(-1,-2)
            v = torch.diff(p,dim=0)/self.dt[:,None,None,None]
            a = torch.diff(v,dim=0)*2/(self.dt[1:]+self.dt[:-1])[:,None,None,None]
            rapid = torch.maximum(self.air,self.spin).unfold(0,3,1).amax(1)
            speed = v.norm(dim=-1)
            limit = 36.+rapid*105.
            excess = (a.norm(dim=-1)-limit[:,None,None]).clamp_min(0)
            drift = ((a/(limit[:,None,None,None]*1.3)).square().sum(-1)
                     +(excess/(limit[:,None,None]*.88)).square())
            fast_pair = torch.maximum(fast[:-1],fast[1:])
            cv = ((speed-10.5-8.*fast_pair[:,None,None]).clamp_min(0)/2.25).square()
            costs['material_motion'] = self.cfg['blade_material_motion']*(
                (self.middle[:,None]*drift.mean(2)).sum()+
                (self.successive[:,None]*cv.mean(2)).sum())
        return costs



    def coupling(self, J, R, palm, stage):
        loss = J.new_zeros(())
        v = self.view
        length = float(self.z['skate_dimensions_m'][0])
        for target,hand,foot,i,curve in self.contacts:
            idx = 7+foot
            g = palm[i,hand]
            if target in ('rear_web','middle_web','toe_web'):
                B = R[i,idx] @ v.shoe[foot]
                p = matvec(B.transpose(-1,-2),g-J[i,idx])+v.anchor[foot]
                # The initial grasp is a station along the blade, allowing
                # a variable position along the thin web. Both hands approach
                # opposite faces on a double hold.
                if self.grip_target:
                    continue
                goal = {'rear_web':self.web_rear,'toe_web':self.web_front,'middle_web':self.web_mid}[target]
                diff = p-goal
                sig = [.046,.022,.010,.008][stage]
                gap = (diff[:,0].abs()-.028).clamp(min=0)
                c = gap.square()+diff[:,1:].square().sum(1)
                loss += (curve**4*c/sig**2).sum()
                # Wrist stays on the outside, even for a hand folded back
                # towards the neck. Relative orientation changes are slow.
                rel = B.transpose(-1,-2) @ R[i,20+hand]
                moving = self.successive[i[:-1]]*curve[1:]*curve[:-1]
                loss += .45*((rel[1:]-rel[:-1]).square().sum((1,2))*moving/.17**2).sum()
            else:
                if target == 'back_clasp' or (target in ('calf','below_knee') and getattr(self,'braces',None)):
                    continue
                if target == 'calf':
                    a, b, t, radius = J[i,idx],J[i,4+foot],.51,.043
                elif target == 'below_knee':
                    a,b,t,radius = J[i,4+foot],J[i,idx],.17,.048
                elif target == 'lower_shin':
                    # Palms cup the shank just above the cuff. Retain its
                    # rotation throughout the low sit, while allowing
                    # closing fingers to move independently of the steel.
                    a,b,t,radius = J[i,idx],J[i,4+foot],.315,.052
                    local = matvec(R[i,4+foot].transpose(-1,-2),g-a)
                    shift = (local[1:]-local[:-1])/.011
                    stable = self.successive[i[:-1]]*curve[1:]*curve[:-1]
                    loss += (stable**3*shift.square().sum(-1)).sum()
                elif target == 'thigh':
                    a,b,t,radius = J[i,1+foot],J[i,4+foot],.19,.071
                else:
                    raise ValueError(target)
                unit = torch.nn.functional.normalize(b-a, dim=-1)
                vec = g-(a+(b-a)*t)
                shift = (vec*unit).sum(1)
                rr = (vec-shift[:,None]*unit).norm(dim=1)
                loss += (curve**4 * (((rr-radius)/[.030,.017,.011,.009][stage]).square()+
                        (shift/.041).square())).sum()
                if target=='thigh' and hand==1:
                    loss += (curve**4*((g-palm[i,0]).norm(dim=1)-.047).square()/.014**2).sum()
        return loss

    def loss(self, stage, update=False):
        J,R,U,h = self.states()
        costs,palm = self.image_losses(J,R,U,stage=stage,update=update)
        costs.update(self.physical(J,R,U,h,stage))
        if self.free_rates:
            costs['leg_rate'] = self.rate_cost(J,R)
        costs.update(self.motion(J,R,U,stage))
        if hasattr(self,'moving_axes'):
            costs['rotating'] = self.spinning_motion(J,R,stage)
        if getattr(self, 'spin_geometry', None) is not None:
            i, foot, straight = self.spin_geometry
            mounted = R[i, 7+foot] @ self.view.shoe[foot]
            pitch, roll, up = mounted[:, 2].unbind(-1)
            knee = U[i, 4+foot]
            # Preserve rolling near the toe, but not a support boot on its
            # side. Straight-knee cues apply only inside identified holds.
            v = ((.87-up).clamp_min(0.)/.024).square()
            v += ((pitch+.052)/.10).square() + (roll/.28).square()
            flex = (knee[:, 1, 2].abs()-.25).clamp_min(0.)
            v += straight*(flex/.065).square()
            geo = v.sum()
            for ii, a, b, lo, hi, ramp in self.proximity:
                d = (J[ii, a]-J[ii, b]).norm(dim=-1)
                geo += (ramp*((d-d.clamp(lo, hi))/.018).square()).sum()
            costs['spin_geometry'] = geo
        if self.flight is not None:
            costs['momentum'] = self.flight.loss(J[:,0],U,stage)
        costs.update(self.clearance(J,R,stage))
        if self.occlusions is not None:
            costs['occlusion'] = self.occlusion_loss(J, stage)
        costs.update(self.skating(J,R,stage))
        if hasattr(self,'skin_planes'):
            costs['skin'] = self.skin_planes(J,R,stage,update)
            if hasattr(self.skin_planes,'interval_ids') and len(self.skin_planes.interval_ids):
                costs['intermediate_skin'] = self.skin_planes.interval_loss(J,U,stage,update,leg_rate=self.stance_rates())
        costs["sub"] = self.between(J,R,U,stage)
        if self.sweep:
            costs['sweep'] = self.sweep_loss(J,U,stage)
        costs['grip'] = self.coupling(J,R,palm,stage)
        if getattr(self,'braces',None):
            costs['brace'] = self.brace_loss(J,R,stage)
        if self.flex:
            costs['collar'] = self.collar_loss(J,R,stage)
        if self.gestures or self.joined:
            costs['gesture'] = self.gesture_loss(J,R,palm,stage)
        if self.waist or self.arm_passes:
            costs['waist'] = self.waist_loss(J,R,palm)
        if self.clasp:
            costs['clasp'] = self.clasp_loss(J,R,U,palm,stage)
        if self.grip_target:
            costs['mounted'] = self.hand_loss(J,R,U,stage)
        return costs

    @torch.no_grad()
    def record(self, stage, i):
        costs = self.loss(stage, update=True)
        stats = {k:round(float(x)/self.n,6) for k,x in costs.items()}
        self.log.append(dict(stage=stage,iteration=i,terms=stats))
        print('stage',stage,i, 'sum',round(sum(stats.values()),2),
              ' '.join(k+'='+str(round(x,3)) for k,x in stats.items()),flush=True)
        if not np.isfinite(sum(stats.values())):
            raise ValueError('Nonfinite action objective')

    def run(self, steps):
        self.web_front = self.tensor([float(self.z['skate_dimensions_m'][0])*.895,0.,.024])
        self.web_rear = self.tensor([.022,0.,.018])
        self.web_mid = self.tensor([float(self.z['skate_dimensions_m'][0])*.56,0.,.013])
        for stage, num in enumerate(steps):
            if not num:
                continue
            self.record(stage,0)
            if stage==0:
                opt = torch.optim.Adam([self.x],lr=.087, betas=(.89,.986))
                for it in range(num):
                    opt.zero_grad(set_to_none=True)
                    opt.param_groups[0]['lr']=.082*(.18+.82*np.cos(it*np.pi*.5/num)**2)
                    val = sum(self.loss(stage,update=it%8==0).values())/self.n
                    val.backward()
                    opt.step()
                    if it%80==79 or it==num-1:
                        self.record(stage,it+1)
            else:
                opt = torch.optim.LBFGS([self.x],lr=1.,history_size=32,max_iter=15,
                          tolerance_grad=2.e-8, tolerance_change=1.e-11,line_search_fn="strong_wolfe")
                def closure():
                    opt.zero_grad(set_to_none=True)
                    val = sum(self.loss(stage).values())/self.n
                    val.backward()
                    return val
                for i in range(0, num, 15):
                    opt.param_groups[0]['max_iter'] = min(num-i,15)
                    prev = self.x.detach().clone()
                    opt.step(closure)
                    if (self.x-prev).abs().amax()<1.e-5:
                        # Do not reuse an uphill quasi-Newton direction after
                        # a mask correspondence or contact branch change.
                        opt.state.clear()
                        if not torch.isfinite(self.x).all():
                            raise FloatingPointError('Nonfinite pose after line search')
                        # A change in the active contact or the nearest
                        # mesh feature can stall the global line search.
                        # Try a bounded diagonal descent, accepting only
                        # decreases on exactly the same correspondences.
                        old = closure().detach()
                        with torch.no_grad():
                            base_costs = self.loss(stage)
                        grad = self.x.grad.detach().clone()
                        if not torch.isfinite(grad).all():
                            raise FloatingPointError('Nonfinite joint gradient')
                        rms = grad.square().mean((1,2),keepdim=True).sqrt()
                        direction = -grad/(rms+.025*rms.mean()+1.e-9)
                        alpha = .011
                        with torch.no_grad():
                            start = self.x.clone()
                            for _ in range(9):
                                self.x.copy_(start+alpha*direction)
                                probe = self.loss(stage)
                                delta = sum(probe.values())/self.n-old
                                if delta<0:
                                    break
                                alpha *= .38
                            else:
                                self.x.copy_(start)
                                alpha = 0.
                            diag = {k:float((probe[k]-val)/self.n) for k,val in base_costs.items()}
                            if not alpha and not any(t.get('stage')==stage and t.get('alpha')==0 for t in self.log):
                                print('suspended',stage,i, {k:v for k,v in diag.items() if abs(v)>1.e-6},flush=True)
                            self.log.append(dict(stage=stage,restart=i,alpha=alpha,probe=diag,
                                improvement=max(0.,float(-delta)),max_grad=float(grad.abs().max())))
                    if i%90==75 or i+15>=num:
                        self.record(stage,min(i+15,num))
                    elif self.shape is not None:
                        with torch.no_grad():
                            J,R,U,_=self.states()
                            self.shape(J,R,U, True)
                            if hasattr(self,'skin_planes'):
                                self.skin_planes(J,R,stage,True)
                                if hasattr(self.skin_planes,'interval_ids') and len(self.skin_planes.interval_ids):
                                    self.skin_planes.interval_loss(J,U,stage,True)
        return self.export()

    @torch.no_grad()
    def export(self):
        J,R,U,floor = self.states()
        data = dict(self.z)
        # Save the exact rigid FK, including any solved relative wrist angles.
        q = data['local_quaternion'].copy()
        active = self.act.cpu().numpy()>0.
        r = U.cpu().numpy()[active]
        q[self.ids[active],:22] = Rotation.from_matrix(r.reshape(-1,3,3)).as_quat().reshape(-1,22,4)
        p = data['pelvis_world_m'].copy()
        p[self.ids[active]] = J[active,0].cpu().numpy()
        support = data['fitted_support'].copy()
        support[self.ids[active]] = self.support[active].cpu().numpy()
        air = data['air'].copy()
        air[self.ids[active]] = self.air[active].cpu().numpy()
        data.update(pelvis_world_m=p,local_quaternion=align_quaternion_signs(q),
                    fitted_support=support,air=air,key_association=self.key_assignment)
        if self.n == self.N and np.all(active):
            data['initialised_state_ns'] = self.axis.time_ns
        data['recovery_seed'] = np.asarray(self.guide_digest)
        data['edge_direction_seed'] = self.seed_direction
        if self.free_rates:
            rates = data.get('stance_local_rate_rad_s',np.zeros((self.N,6,3))).copy()
            rates[self.ids[active]] = self.stance_rates().cpu().numpy()[active]
            data['stance_local_rate_rad_s'] = rates
        from .programme_skate_assembly import refresh_shin_flex
        return refresh_shin_flex(self.export_hands(data) if self.grip_target else data)

    def _prepare_clearance(self):
        from .programme_clearance import PAIRS
        pairs = [p for p in PAIRS if p!=(4,5)]
        self.pair_ids = self.index(pairs)
        self.pair_bases = self.index(self.z['parents'][pairs])
        radius = {4:.051,5:.051,7:.040,8:.040,18:.031,19:.031,20:.024,21:.024}
        self.pair_radius = self.tensor([radius[i]+radius[k] for i,k in pairs])
        self.elbow_target = self.tensor((self.shapes=='i_spin') | (self.shapes=='leg_raise'))
        for label,h,k,m,w in self.contacts:
            if label=='calf' and h==k==0:
                self.elbow_target[m] = torch.maximum(self.elbow_target[m],w.sqrt())
        self.stretched = self.tensor(self.shapes=='side_camel')
        self.donut = self.tensor(self.shapes=='donut_catch')
        self.fold = self.tensor(self.legacy_sit)
        self.high = self.tensor(self.shapes=='i_spin')
        self.fractions = self.tensor(np.linspace(0, 1, 10))
        self.axid = self.index([4,5,7,8,18,19,20,21])
        self.axbase = self.index(self.z['parents'][self.axid.cpu().numpy()])
        sizes = np.stack([np.interp(self.fractions.cpu().numpy(),[0,1],ab) for ab in
            [(.051,.045),(.051,.045),(.045,.031),(.045,.031),
             (.034,.028),(.034,.028),(.027,.016),(.027,.016)]])
        # Current shoe vs *opposite* shin and both arms; never constrain
        # the anatomical leg that actually enters the boot.
        self.clear = self.tensor(np.stack([sizes*np.array([0,1,0,1,1,1,1,1])[:,None],
                                          sizes*np.array([1,0,1,0,1,1,1,1])[:,None]]))
        b = self.z
        local = b['skate_mesh_local_m']
        top = np.unique(b['skate_mesh_faces'][np.isin(b['skate_mesh_parts'],
                              ['upper','heel_block','outsole','front_post','rear_post'])])
        steel = b['skate_edge_local_m'].mean(1)[:,::4]
        self.guard_mesh = self.tensor(np.concatenate([local[:,top],steel],axis=1))
        pts = local[0] @ b['shoe_mount_basis'][0]+b['shoe_anchor_local_m'][0]
        face = b['skate_mesh_faces']
        edges = np.unique(np.sort(np.vstack([face[:,[i,(i+1)%3]] for i in range(3)]),
                                  axis=1),axis=0)
        pts = np.concatenate((pts, pts[edges].mean(1),pts[face].mean(1)))
        self.boot_center = self.tensor((pts.max(0)+pts.min(0))*.5)
        ix = np.unique(np.round(pts/.010),axis=0,return_index=True)[1]
        self.hull_pts = self.tensor(pts[ix])
        self.spans = self.index(np.flatnonzero(np.diff(self.ids)==1))

    def clearance(self, J, R, stage):
        # Same finite-segment witnesses as the CPU verification pass.
        a,c = J[:,self.pair_bases].unbind(2)
        b,d = J[:,self.pair_ids].unbind(2)
        u,v,r = b-a,d-c,a-c
        with torch.no_grad():
            dot = lambda x,y:(x*y).sum(-1,keepdim=True)
            A,B,C,D,E = dot(u,u),dot(u,v),dot(v,v),dot(u,r),dot(v,r)
            s = ((B*E-C*D)/(A*C-B*B).clamp_min(1.e-10)).clamp(0,1)
            t = ((B*s+E)/C).clamp(0,1)
            s = ((B*t-D)/A).clamp(0,1)
        vec = r+u*s-v*t
        dist = vec.norm(dim=-1)
        penalty = ((dist-self.pair_radius).clamp_max(0)/.014).square().sum()
        # Also evaluate mid-interval relative ordering where adjacent
        # poses can both be clear and lie on opposite sides of a limb.
        mid = (vec[1:]+vec[:-1])*.5
        penalty += (.6*self.successive[:,None]*((mid.norm(dim=-1)-
                    self.pair_radius*.69).clamp_max(0)/.012).square()).sum()
        # Wrist, shin and thigh against the assembled blade and upper,
        # including points far from both joint centres.
        points = torch.lerp(J[:,self.axbase,None],J[:,self.axid,None],
                               self.fractions[None,None,:,None]).flatten(1,2)
        i = J[:,7:9]
        local = (points[:,None]-i[:,:,None]) @ R[:,7:9]
        # Match distant pieces only when the bounds intersect. Use the
        # detached discrete choice, with exact local-space derivatives.
        with torch.no_grad():
            lo = self.guard_mesh.amin(1)[:,None]-.065
            hi = self.guard_mesh.amax(1)[:,None]+.065
            cand = ((local>=lo)&(local<=hi)).all(-1)&(self.clear.flatten(1)>0.)
            t0,side,k = torch.where(cand)
            X = local[t0,side,k]
            nearest = ((X[:,None]-self.guard_mesh[side]).square().sum(2)).argmin(-1)
        delta = local[t0,side,k]-self.guard_mesh[side,nearest]
        gap = self.clear.flatten(1)[side,k]
        penalty += .26*((delta.norm(dim=1)-gap).clamp_max(0)/.008).square().sum()
        if hasattr(self,'boot_field'):
            # Narrow-band signed distances also resolve enclosure of a limb
            # by a solid. Do not attract the arms through a hollow skate.
            sd = self.boot_field(local @ self.view.shoe + self.view.anchor[:,None])
            br = R[:,7:9] @ self.view.shoe
            H = J[:,7:9] - matvec(br, self.view.anchor)
            penalty += self.skate_clearance(br,H,stage)
            depth = (sd-self.clear.flatten(1)).clamp_max(0)
            penalty += .22*(depth.square()*(self.clear.flatten(1)>0)/.006**2).sum()
        # Order identified in the original turns: supporting arm in
        # front of the lifted knee, free calf behind the support shin.
        forward = torch.nn.functional.normalize(R[:,9,:2,2],dim=-1)
        across = torch.stack([-forward[:,1],forward[:,0]],1)
        direction = lambda x,y: (x[:,:2]*y).sum(-1)
        elbow = J[:,18]-J[:,4]
        wrist = J[:,20]-torch.lerp(J[:,4],J[:,7],.35)
        pull = (direction(elbow,forward)-.088)/.030
        lower = (direction(wrist,forward)-.064)/.048
        arrange = (self.elbow_target*self.held[:,0]*(
                pull.square()+.75*lower.square()+
                (direction(elbow,across)/.062).square()+
                ((elbow[:,2]+.019)/.052).square())).sum()
        # Signed separation prevents the L upper arm from alternating
        # between the near and far side of the extended leg every half-turn.
        normal = torch.nn.functional.normalize(torch.linalg.cross(
                     J[:,4]-J[:,1],J[:,18]-J[:,16]),dim=-1)
        dist = ((J[:,1]-J[:,16])*normal).sum(1)
        arrange += (self.elbow_target*self.held[:,0]**4*
                    ((dist-.076).clamp_max(0)/.0075).square()).sum()
        # During the open camel the arm has not reached the passing blade.
        # Keep a non-contact clearance before the actual reach.
        ext = (J[:,7]-J[:,20]).norm(dim=-1)
        arrange += (self.stretched*((ext-.215).clamp_max(0)/.021).square()).sum()
        # Elbow and forearm remain clear through the entry and release.
        track = self.elbow_target * self.held[:,0].sqrt()
        arrange += (track*((dist-.069).clamp_max(0)/.006).square()).sum()
        q = J[:,7]-J[:,4]
        v = torch.nn.functional.normalize(torch.linalg.cross(J[:,18]-J[:,16],q),dim=-1)
        nearer = J[:,18]-J[:,4]
        wrist = J[:,20]-J[:,4]
        # The shank is almost vertical at the end of the raise. During
        # entry it points forward. Transport the elbow-side normal with it.
        arrange += (track*((nearer*v).sum(1).sub(.067).clamp_max(0)/.012).square()).sum()
        arrange += (track*((wrist*v).sum(1).sub(.026).clamp_max(0)/.027).square()).sum()
        # The elbow has to pass on the low side of the turned head.
        reach = (J[:,19,2]-torch.lerp(J[:,17,2],J[:,21,2],.5))
        arrange += (self.donut*((reach+.065)/.034).square()).sum()
        # In a crossed sit the free boot is lateral to the support leg.
        leg = J[:,8]-torch.lerp(J[:,7],J[:,4],.72)
        offset = direction(leg,R[:,7,:2,0])
        arrange += (self.fold*(((offset-.122).clamp_max(0)/.016).square()+
                    ((J[:,8,2]-J[:,4,2]+.04)/.072).square())).sum()
        # Bounded head and neck clearance for arms flexed around the face.
        ab = J[:,18:22]-J[:,[16,17,18,19]]
        D = J[:,15,None]-J[:,[16,17,18,19]]
        ratio = ((D*ab).sum(2)/(ab*ab).sum(2)).clamp(0,1)
        near = (D-ab*ratio[:,:,None]).norm(dim=-1)
        penalty += ((near-.107).clamp_max(0)/.013).square().sum()
        return dict(segments=penalty*[.40,.72,1.,1.2][stage],
                    order=arrange*[1.55,1.,.81,.65][stage])

    @staticmethod
    def skating_direction(x):
        # Horizontal intersection of the blade plane and ice. The long
        # axis projected to XY alone is biased on a banked rocker.
        return torch.nn.functional.normalize(
            torch.stack([x[...,1,1],-x[...,0,1]],-1), dim=-1)

    def contact_velocity_loss(self, ankle, sub_rot, boot, sub_ankle, i, weights, stage):
        """Apply the transverse velocity constraint *between* exposures.

        Endpoint-only chord fits let a spinning foot go sideways and back
        within a single 40-ms interval. Evaluate at the same lower-body FK
        as the solid check. The direction follows the blade, never the
        pelvis. A toe plant, jump or foot change ends the edge interval.
        """
        p = self.view.anchor
        on = torch.maximum(self.loaded,self.spin[:,None]*self.support)
        if hasattr(self,'edge_velocity_weight'):
            on = torch.maximum(on,self.edge_velocity_weight)
        # Treat repeated ground glides as weaker evidence. Secondary feet
        # skimming the surface and skating on the toe have different costs.
        sure = self.runner_weight
        on = torch.maximum(on,.19*sure*self.on*self.support)
        on = torch.maximum(on,self.window[:,None]*self.on)
        pair = torch.minimum(on[i],on[i+1])*weights[:,None]
        if not len(i):
            return ankle.new_zeros(())
        l = len(sub_rot) + 1
        B = torch.cat([boot[i][None],sub_rot,boot[i+1][None]])
        H = torch.cat([ankle[i][None],sub_ankle,ankle[i+1][None]])
        c, _, pick = self.rocker_point(B)
        w = torch.maximum(pick[1:],pick[:-1])
        arm = (c[1:]+c[:-1])*.5-p
        v = (H[1:]-H[:-1]+matvec(B[1:]-B[:-1],arm))*(l/self.dt[i])[None,:,None,None]
        axis = self.skating_direction(B[1:]+B[:-1])
        speed = v[...,1]*axis[...,0]-v[...,0]*axis[...,1]
        penalty = speed.square() / [1.,.34,.19,.12][stage]**2
        # Do not let a saturated image residual hide a short blade skid.
        # Soft contact confidence never removes a rigid-geometry guard.
        return (pair*(1.-.84*w.detach())*penalty).sum()/l

    def between(self, J, R, U, stage):
        from .exposure_body_fit import subframe_lower_body
        if stage<1:
            return J.new_zeros(())
        fractions = [.50] if stage==1 else [.25,.50,.75]
        if stage==3:
            fractions = [k/8 for k in range(1,8)]
        i = self.spans.repeat(len(fractions))
        f = self.tensor(fractions).repeat_interleave(len(self.spans))
        z,j,br,H = subframe_lower_body(J[:,0], U, self.dt, i, f, self.z['parents'],
                   self.view.rest_t, self.view.shoe,self.view.anchor,self.view.outer,
                   leg_rate=self.stance_rates())
        weight = torch.maximum(self.act[i],self.act[i+1])
        scale = ([0.,.0022,.00074,.00023] if self.free_rates else
                 [0.,.0025,.00094,.00034])[stage]
        neg = (z+(.00006 if self.free_rates else .00016)).clamp_max(0)
        blade,sole = bearing_heights(j[:,7:9],br,self.view.anchor,self.steel,self.sole)
        ground = (1.-self.knee)*(1.-self.air)
        on = torch.minimum(ground[i],ground[i+1])[:,None]
        same = torch.minimum(self.support[i],self.support[i+1])
        gap = (blade-.0035).clamp_min(0)
        rim = on*((sole-.00090).clamp_max(0)/(scale+.00026)).square()
        extra = self.skate_clearance(br,H,stage) if stage>=2 else 0.
        n,k = len(fractions),len(self.spans)
        velocity = self.contact_velocity_loss(J[:,7:9],br.view(n,k,2,3,3),R[:,7:9]@self.view.shoe,
                    j[:,7:9].reshape(n,k,2,3),self.spans,weight[:k],stage)
        return velocity+(extra+(weight[:,None]*((neg/scale).square()+rim+.5*same*
                 robust(gap/.008))).sum())/len(fractions)


    def bind_braces(self,library):
        """Keep the tangent palm and finger solution in the shank frame."""
        from .programme_grasp import brace_tracks
        data = brace_tracks(self.track,self.z,self.cfg,library)
        self.braces = []
        self.passage = []
        for key,z in data.items():
            weight = z['ramp'][self.ids]
            use = np.flatnonzero(weight>1.e-6)
            if not len(use):
                continue
            ii = self.ids[use]
            spec = self.cfg['grips'][key]
            sign = spec.get('arm_shank_sign',1)
            gap = .001*spec.get('arm_gap_mm',56.)
            for note in spec.get('passage',[]):
                q = np.flatnonzero(self.selected_span(note))
                if len(q):
                    # Side of passage is a soft geometric guide, not an
                    # image measurement or fixed global wrist position.
                    self.passage.append((self.index(q),4+z['side'],20+z['hand'],
                                         .001*note['shank_x_max_mm']))
            self.braces.append((self.index(use),self.tensor(weight[use]),4+z['side'],
                                20+z['hand'],self.tensor(z['T'][ii]),self.tensor(z['R'][ii]),sign,gap))

    def brace_loss(self,J,R,stage):
        e = J.new_zeros(())
        for i,k,h,m in self.passage:
            axis = R[i,k,:,0]
            offset = ((J[i,h]-J[i,k])*axis).sum(-1)
            hand = ((J[i,h]-J[i,k]+matvec(R[i,h],self.palm[h-20]))*axis).sum(-1)
            excess = torch.maximum(offset-m,hand-.69*m)
            e += (excess.clamp_min(0)/[.019,.009,.004,.003][stage]).square().sum()
        for i,w,k,h,p,Q,sign,gap in self.braces:
            A = R[i,k].transpose(1,2)
            x = matvec(A,J[i,h]-J[i,k])
            m = A@R[i,h]
            a = x-p
            b = m-Q
            # A soft tissue brace can slide while the free leg is rising.
            # Discourage a change of palm face or a jump to the other side.
            static = self.form[i]
            f = 1.+.29*(1.-static)
            sigma = [.023,.009,.0032,.0016][stage]*f
            angle = [.34,.145,.072,.038][stage]*f
            e += (w**2*(a.square().sum(1)/sigma.square()+
                        .5*b.square().sum((1,2))/angle.square())).sum()
            # Track the filmed side of the forearm as it curls around
            # the tibia. A distance without a sign permits tunnelling
            # between two individually collision-free samples.
            sep = brace_clearance(J[i,k],J[i,k+3],J[i,h-2],J[i,h],sign)
            barrier = (sep-gap).clamp_max(0)
            e += (w.clamp_min(.38)*barrier.square()).sum()/[.010,.004,.0017,.00091][stage]**2
            moving = self.successive[i[:-1]]*w[1:]*w[:-1]
            u = (a[1:]-a[:-1]).square().sum(1)
            v = (b[1:]-b[:-1]).square().sum((1,2))
            e += .58*(moving*(u/.007**2+.5*v/.095**2)).sum()
        return e

    def bind_grasps(self, library):
        """Bind fitted hand shapes in the boot frame, never in a camera."""
        self.grasps = []
        self.hand_shapes = {}
        for j,item in library.items():
            spec = self.cfg['grips'][j]
            hand = 'LR'.index(spec['hand'])
            side = 'LR'.index(spec['side'])
            if hand!=int(item['hand']) or side!=int(item['foot']) or spec['target']!=str(item['target']):
                raise ValueError('Grip binding mismatch')
            if any(str(item[k])!=str(self.z[k]) for k in ('source_sha256','assembly_sha256')):
                raise ValueError('Contact belongs to another assembly')
            first,last = support_frame(self.track,spec)
            a,d = support_frame(self.track,dict(pts_range=spec['approach_pts']))
            t = self.axis.seconds
            ramp = np.interp(self.times,t[[a,first,last,d]],[0.,1.,1.,0.])
            use = np.flatnonzero(ramp>1.e-5)
            if not len(use):
                continue
            n = int(item['choice'])
            Q = self.tensor(item['rotation'][n])
            P = self.tensor(item['position'][n])
            F = item['fingers'][n]
            self.grasps.append((hand,side,self.index(use),self.tensor(ramp[use]),Q,P))
            self.hand_shapes[j] = (hand, side, use, ramp[use], F)
        self.grip_target = bool(self.grasps)

    def hand_loss(self, J, R, U, stage):
        cost = J.new_zeros(())
        v = self.view
        for hand,side,i,curve,Q,P in self.grasps:
            B = R[i,7+side] @ v.shoe[side]
            goal = J[i,7+side]+B@(P-v.anchor[side])
            endpoint = J[i,20+hand]-goal
            # Exact placement will use closed-form two-link IK. Start by
            # bringing the whole body and boot into reach of one another.
            reach = (goal-J[i,16+hand]).norm(dim=-1)
            length = v.bone_t[[18+hand,20+hand]].norm(dim=-1).sum()
            excess = (reach-length+.0028).clamp_min(0)
            angle = R[i,20+hand]-B@Q
            usd = [.034,.013,.005,.002][stage]
            sigma = [.54,.21,.090,.034][stage]
            cost += (curve**5*(endpoint.square().sum(1)/usd**2+
                        .5*angle.square().sum((1,2))/sigma**2)).sum()
            cost += (curve**9*(excess/(usd*.35)).square()).sum()
            # Evaluate also on the intended material contact. Otherwise
            # the final IK correction can hide a sharply folded wrist.
            fore = B.transpose(1,2)@R[i,18+hand]
            ideal = fore.transpose(1,2)@Q
            cost += (curve**5*self.wrist_penalty(ideal)).sum()*.86
            if len(i)>1:
                moving = self.successive[i[:-1]]*(curve[1:]*curve[:-1])**2
                dt = self.dt[i[:-1]]
                rate = torch.diff(fore,dim=0)/dt[:,None,None]
                cost += .28*(moving*rate.square().sum((1,2))/3.1**2).sum()
                acc = torch.diff(rate,dim=0)*2./(dt[1:]+dt[:-1])[:,None,None]
                cost += .23*((moving[1:]*moving[:-1])*acc.square().sum((1,2))/43.**2).sum()
        return cost

    @torch.no_grad()
    def export_hands(self, data):
        from .programme_held_pose import place_chain, blend_rotation, ease
        from .programme_world_motion import evaluate_fk
        local = quat_matrices(data['local_quaternion'])
        root = data['pelvis_world_m']
        J,R,_,_ = evaluate_fk(root,local,data,data['mount_local_m'])
        records = []
        for j,(hand,foot,idx,ramp,F) in self.hand_shapes.items():
            rec = next(group for group in self.grasps if group[0]==hand and group[1]==foot
                       and np.array_equal(group[2].cpu().numpy(),idx))
            q,p = [x.cpu().numpy().astype(float) for x in rec[-2:]]
            frames = self.ids[idx]
            weights = ease(ramp)[:,None,None]
            x = local[frames].copy()
            B = R[frames,7+foot]@data['shoe_mount_basis'][foot]
            target = J[frames,7+foot]+B@(p-data['shoe_anchor_local_m'][foot])
            desired = B@q
            wrist = 20+hand
            distance = np.linalg.norm(target-J[frames,wrist],axis=1)
            d = np.linalg.norm(target-J[frames,16+hand],axis=1)
            arm = data['rest'][[16+hand,18+hand,wrist]]
            excess = d-np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
            keep = ramp>.999999
            if keep.any():
                records.append(dict(action=j, peak_unreachable_mm=float(np.max(excess[keep])*1000),
                              corrections_mm=(np.percentile(distance[keep],[50,95,100])*1.e3).tolist()))
            # Correct only the small remaining wrist error. During an
            # approach use a short blending tail, not full closure.
            place_chain(data, root[frames], x, (16+hand,18+hand,wrist),
                        target,desired,J[frames,18+hand])
            first = 25+hand*15
            x[:,first:first+15] = F
            ids = np.array([16+hand,18+hand,wrist])
            local[frames[:,None],ids[None]] = blend_rotation(local[frames[:,None],ids[None]],
                    x[:,ids],(weights**5))
            local[frames,first:first+15] = blend_rotation(
                local[frames,first:first+15],x[:,first:first+15],weights)
        q = Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(*local.shape[:-2],4)
        data['local_quaternion'] = align_quaternion_signs(q)
        if hasattr(self,'hand_neutral'):
            self._finger_blend(local)
            q = Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(*local.shape[:-2],4)
            data['local_quaternion'] = align_quaternion_signs(q)
        updated = {q['action']:q for q in json.loads(str(data.get('contact_closure_json','[]')))}
        updated.update({q['action']:q for q in records})
        data['contact_closure_json'] = np.asarray(json.dumps([updated[k] for k in sorted(updated)]))
        print('closure',records,flush=True)
        return data


    def _ice_tables(self):
        """Annotate non-blade contacts on the original clock. A hand skim and
        a weight-bearing palm have different targets and uncertainties."""
        from .programme_grasp import MountedHand
        stamps = np.zeros((self.n, 2, 4))
        for x in self.cfg.get('ice_contacts', []):
            which = ['knee','palm','hand','blade'].index(x['part'])
            k = 'LR'.index(x['side'])
            use = self.selected_span(x)
            stamps[use,k,which] = float(x['sigma_mm'])*.001
        for x in self.cfg.get('air_transfers', []):
            use = self.selected_span(x)
            self.air[use] = 1.
            self.bal[use] = 1.
            self.support[use] = 0.
        for x in self.cfg.get('action_corrections', []):
            self.kind[self.selected_span(x)] = x['kind']
        self.knee = torch.maximum(self.knee, self.tensor(stamps[:,:,0].max(1)>0))
        stance = stamps[:,:,3] > 0
        self.support[self.knee>0] *= 0.
        self.support[stance.any(1)] = self.tensor(stance[stance.any(1)])
        self.touch = self.tensor(stamps)
        trail = np.zeros((self.n,2))
        for entry in self.cfg.get('trailing_boot', []):
            k = 'LR'.index(entry['side'])
            trail[self.selected_span(entry), k] = np.sin(np.deg2rad(entry['min_deg']))
        self.trailing = self.tensor(trail)
        self.skin_ice = []
        if not stamps.any():
            return
        with np.load(SMPLX_MODEL) as model:
            w = model['weights']
            rest = self.z['rest']
            template = model['v_template']+model['shapedirs'][:,:,:10]@self.z['betas']
            dirs = model['posedirs']
            for k in [0,1]:
                use = np.flatnonzero((stamps[:,:,0].max(1)>0) | (self.kind=='knee_slide') |
                                         (self.J0[:,4+k,2].cpu().numpy()<.193))
                if len(use):
                    ix = np.flatnonzero(np.linalg.norm(template-rest[4+k],axis=1)<.157)
                    self.skin_ice.append(('knee',k,self.index(use),
                        self.tensor(template[ix]), self.tensor(w[ix,:22]),
                        self.tensor(dirs[ix,:,:189].reshape(-1,189).T)))
                use = np.flatnonzero((stamps[:,k,1:3].max(1)>0) |
                        (self.J0[:,20+k,2].cpu().numpy()<.30))
                if len(use):
                    hand = MountedHand(model,self.z,k,self.device)
                    fingers = quat_matrices(self.z['local_quaternion'][
                        self.ids[use],hand.first:hand.first+15])
                    _, points = hand.skin(self.tensor(fingers))
                    self.skin_ice.append(('hand', k, self.index(use), points,
                                            hand.patch, hand.normal))

    def ice_skin(self, J, R, U, floor, stage):
        contact = self.touch
        scale = [3.0,1.55,1.,.83][stage]
        # In a filmed knee slide the trailing toe stays below the heel.
        # The end-on silhouette alone allows the runner to flip flat for
        # one exposure. Penalise that ambiguity only in reviewed phases.
        B = R[:,7:9] @ self.view.shoe
        angle = (B[:,:,2,0]+self.trailing).clamp_min(0)
        moving = self.trailing>0
        cost = (moving*robust(angle/.055)).sum()*6.0
        pair = torch.minimum(moving[1:].float(), moving[:-1].float())*self.successive[:,None]
        vel = (B[1:]-B[:-1])/self.dt[:,None,None,None]
        dw = (vel[1:]-vel[:-1]).square().sum((-1,-2))
        cost += (torch.minimum(pair[1:],pair[:-1])*dw/(2*3.7**2)).sum()
        cost += (((floor/(contact[:,:,3].clamp_min(.001)*scale)).square()
                 * (contact[:,:,3]>0))).sum()
        trans = J[:,:,2]-(R[:,:,2]*self.view.rest_t[:22]).sum(-1)
        T = torch.cat([R[:,:,2],trans[:,:,None]],2)
        for part,k,i,v,w,d in self.skin_ice:
            if part=='knee':
                V = v + ((U[i,1:]-self.eye).flatten(1)@d).reshape(len(i),-1,3)
                weight = w @ T[i]
                heights = (V*weight[:,:,:3]).sum(2)+weight[:,:,3]
                low = heights.amin(1)
                # Let a few millimetres of skirt/knee skin compress under load.
                sig = contact[i,k,0]
                cost += (2.6*(low/(sig.clamp_min(.001)*scale)).square()*(sig>0)).sum()
            else:
                axis = R[i,20+k,2]
                heights = J[i,20+k,2,None]+(v*axis[:,None]).sum(2)
                low = heights.amin(1)
                sig = contact[i,k,1]
                pad = heights[:,w].mean(1)
                normal = (axis*d).sum(1)
                cost += (((pad/(sig.clamp_min(.002)*scale)).square()+
                         ((normal+1)/.24).square())*(sig>0)).sum()
                sig = contact[i,k,2]
                cost += ((low/(sig.clamp_min(.002)*scale)).square()*(sig>0)).sum()
            cost += (((low+.0009).clamp_max(0)/(.0011*scale)).square()).sum()
        return cost

    def skate_clearance(self, A, O, stage):
        """Check both sets of surface witnesses against the opposing part
        union. Matrices map boot to world. O is the mount-frame origin."""
        if not hasattr(self,'boot_field'):
            return A.new_zeros(())
        centres = O + A @ self.boot_center
        ix = torch.where((centres[:,0]-centres[:,1]).square().sum(-1)<.423**2)[0]
        B = A[ix]
        H = O[ix]
        vertices = self.hull_pts @ B.transpose(-1,-2)
        back = (vertices+(H-H.flip(1))[:,:,None]) @ B.flip(1)
        gap = self.boot_field(back)
        sigma = [.015,.006,.003,.0017][stage]
        deficit = (gap-.004).clamp_max(0)
        return ((deficit.amin(-1)/sigma).square().sum()+
                 .085*(deficit/sigma).square().sum())


    def _cropped_stance(self, solver):
        """Condition the depth of a cropped view on a nearby full-body view.
        The seeded body is transported along the original horizontal ray.
        There is no absolute longitudinal observation of the unseen blades.
        """
        self.stationary = []
        for spec in self.cfg.get('stationary_pose', []):
            # Dissolves may show two scales of the same subject. A visible
            # held pose constrains only the reviewed points of the rink layer.
            # Estimate the common pose from all times, never lock a pixel.
            ids = np.flatnonzero(self.selected_span(spec))
            joints = np.array(spec['joints'], dtype=np.int64)
            sigma, step = float(spec['sigma_mm']), float(spec['step_mm'])
            if (not (sigma > 0 and step > 0) or not len(joints) or
                    np.any((joints < 0) | (joints >= 22))):
                raise ValueError('Invalid stationary pose guides')
            if len(ids) >= 2 and np.all(np.diff(self.ids[ids]) == 1):
                self.stationary.append((self.index(ids), self.index(joints), sigma*.001, step*.001))
        self.cropped = []
        for segment in self.cfg.get('cropped_stance', []):
            ids = np.flatnonzero(self.selected_span(segment))
            if not len(ids):
                continue
            a,b = support_frame(self.track,dict(pts_range=segment['tie_pts']))
            hold = np.flatnonzero(self.selected_span(dict(pts_range=segment['hold_pts'])))
            anchor = solver.root0[a:b+1,:2].mean(0)
            k = self.index(ids)
            rows = primary(self.track)[self.ids[ids]]
            centre = self.tensor(self.track.c[rows,:2])
            direction = torch.nn.functional.normalize(self.P0[k,:2]-centre,dim=-1)
            depth = ((anchor-self.P0[k,:2])*direction).sum(1,keepdim=True)
            if not self.seeded:
                self.P0[k,:2] += direction*depth
                self.P0[k,2] -= self.old_low[k].amin(1)
                self.J0,self.R0 = solver._fk_body(self.P0,self.U0)
            h = self.index(hold)
            stance = self.J0[h,7:9,:2].median(0).values
            self.cropped.append((k,h,stance))
            self.support[h] = 1.


    def _motion_guides(self):
        """Initialise brief limb swaps from neighbouring motion. All original
        detector points and re-read marks remain in the image objective."""
        from scipy.spatial.transform import Slerp
        ids = self.ids
        reviewed = self.cfg.get('recovery_guides',[])
        used = json.loads(str(self.z.get('recovery_seed','[]')))
        extra = [entry for entry in reviewed if entry not in used]
        active = self.act.cpu().numpy() > 0.
        for entry in ([] if self.seeded else self.cfg.get('initial_interpolation', [])) + extra:
            a,b = support_frame(self.track, entry)
            front, back = np.searchsorted(ids,[a,b])
            if back>=self.n or ids[front]!=a or ids[back]!=b or back-front!=b-a:
                continue
            if not np.all(active[front+1:back]):
                continue
            if entry in extra:
                used.append(entry)
            for k in entry['joints']:
                rot = Rotation.from_matrix(self.U0[[front,back],k].cpu().numpy())
                path = Slerp(self.times[[front,back]],rot)(self.times[front+1:back])
                self.U0[front+1:back,k] = self.tensor(path.as_matrix())
        self.guide_digest = json.dumps(used,sort_keys=True)
        self.J0,self.R0 = self.view._fk_body(self.P0,self.U0)
        self.air_knots = []
        flight_ids = []
        for x in self.cfg.get('flights',[]):
            a,first = support_frame(self.track,dict(pts_range=x['takeoff_pts']))
            last,b = support_frame(self.track,dict(pts_range=x['landing_pts']))
            if first!=a+1 or last!=b-1 or first>last:
                raise ValueError('Check flight bounds on the motion clock')
            for i,side in [(a,x['takeoff_foot']),(b,x['landing_foot'])]:
                self.support[ids==i] = self.eye['LR'.index(side),:2]
            if first in ids and last in ids:
                use = np.flatnonzero((ids>=first)&(ids<=last))
                if a in ids and b in ids and len(use)>2:
                    flight_ids.append(use)
                u = self.times[use]-self.times[use].mean()
                D = np.stack([np.ones_like(u),u],1)
                self.air_knots.append((self.index(use),self.tensor(u**2*.5*9.80665),
                                       self.tensor(np.eye(len(u))-D@np.linalg.pinv(D))))
        self.flight = None
        if flight_ids:
            from .programme_jump_momentum import ExposureFlight
            self.flight = ExposureFlight(self.z,self.times,flight_ids,self.tensor,self.index)
        for x in self.cfg.get('stance_review', []):
            take = self.selected_span(x)
            self.support[take] = self.tensor([float(h in x['support']) for h in 'LR'])
        self.frame_rates = self.tensor([20.0]+[10.,10.,6.,9.,9.,6.,10.,10.,6.,10.,10.,
                                    8.,9.,9.,12.,14.,14.,14.,14.,14.,14.])
        self.turn_marks = None

    def bind_phase(self, marks):
        source = {(int(f),int(p)):self.local_id[i] for i,(f,p) in enumerate(
                               zip(self.track.frame,self.track.pts))}
        points = []
        for read in marks:
            idx = source[int(read['frame']),int(read['pts'])]
            if idx>=0:
                if self.ids[idx]!=int(read['state']):
                    raise ValueError('Pelvis rotation mark on a different motion clock')
                points.append((idx,float(read['theta_rad']),float(read['weight'])))
        if points:
            i,y,w=np.asarray(points).T
            self.turn_marks = (self.index(i),self.tensor(np.c_[np.cos(y),np.sin(y)]),self.tensor(w))


    def _prepare_rolling(self):
        self.runner_ref = self.tensor([float(self.z['skate_dimensions_m'][0])*.51,0.,0.])
        edge = self.z['skate_edge_local_m'].mean(1)
        self.edge_samples = self.tensor(edge[:,[0,len(edge[0])//2,-1]])
        from .skate_template import _profile,build_skate
        p = filmed_parameters(json.loads(str(self.z['assembly_registration_json'])))
        a,c,_ = _profile(p)
        self.radius = self.tensor([u['radius_m'] for u in (a,c)])
        self.centre = self.tensor([u['center'] for u in (a,c)])
        self.bounds = self.tensor([[u['theta_start_rad'],u['theta_end_rad']] for u in (a,c)])
        self.blade_half_width = .5*p.blade_width_m
        self.tooth = self.tensor(build_skate(p)['contact_point_groups'][0]['points'])
        on = torch.maximum((1.-self.old_low.clamp_min(0)/.013).clamp_min(0),
                           (self.support>.89).float())
        on *= (1.-self.air[:,None])*(1.-self.knee[:,None])
        self.on = on
        self.trust = torch.ones_like(on)
        self.path_references = []
        self.window = torch.zeros_like(self.air)
        self.edge_review = None
        if self.cfg.get('reviewed_glides'):
            strength = np.zeros((self.n, 2))
            for arc in self.cfg['reviewed_glides']:
                k = 'LR'.index(arc['side'])
                mask = self.selected_span(arc)
                value = float(arc.get('weight', 1.))
                if not 0 < value or not np.isfinite(value):
                    raise ValueError('Invalid glide weight')
                strength[mask,k] = np.maximum(strength[mask,k], value)
            if np.any(strength):
                self.edge_review = self.tensor(strength)

    def bind_skating_path(self, foot, frame, pts, motion_ns, measured, pose):
        """Soft independent leg-only optical solution of a rolling blade.

        Keep the material reference independent from rig dimensions by
        requiring that the two solves used the same ankle registration.
        """
        side = 'LR'.index(foot)
        rr = {int(self.track.frame[u]):u for u in primary(self.track)}
        rows = np.array([rr[int(f)] for f in frame])
        np.testing.assert_array_equal(self.track.pts[rows],pts)
        np.testing.assert_array_equal(self.axis.time_ns[self.axis.row_to_state[rows]],motion_ns)
        np.testing.assert_allclose(pose['ankle_local'],self.z['shoe_anchor_local_m'][side],atol=1e-7)
        ids = self.local_id[rows]
        which = ids>=0
        u = self.index(ids[which])
        if not len(u):
            return
        x = self.tensor(pose['ankle'][which])
        rot = self.tensor(pose['shoe_R'][which])
        knee = self.tensor(pose['knee'][which])
        d = (motion_ns-motion_ns[0])*1.e-9
        edge = np.minimum(d,d[-1]-d)
        w = self.tensor((.06+.94*np.clip(edge/.17,0,1)**2)[which])
        img = self.tensor(measured[which])
        rows_shin = self.index(np.searchsorted(self.rows, rows[which]))
        self.path_references.append((side,u,w,x,knee,rot,rows_shin,img))
        self.window[u] = w
        self.on[u,side] = 1.
        self.trust[u,side] = 1.+6.*w

    def _blade_modes(self):
        """Separate observed edge runs, real toe plants and uncertain push-offs.

        A low point at zero height alone cannot distinguish the rocker from
        the teeth. On the camera axis the two can have similar silhouettes.
        """
        from .programme_held_pose import place_chain
        on = self.on.cpu().numpy()
        spin = self.spin.cpu().numpy()
        foot = self.spinfoot.cpu().numpy()
        prev = self.old_low.cpu().numpy()
        J = self.J0.cpu().numpy().astype(float)
        R = self.R0.cpu().numpy().astype(float)
        edge = np.zeros((self.n,2))
        edge[np.arange(self.n),foot] = spin
        anchor = np.zeros_like(edge)
        exception = np.zeros_like(edge)
        for entry in self.cfg.get('blade_modes',[]):
            k = 'LR'.index(entry['side'])
            mask = self.selected_span(entry)
            if entry['mode']=='rocker':
                edge[mask,k] = 1.
                if entry.get('load',False):
                    anchor[mask,k] = 1.
            elif entry['mode']=='allow_pick':
                exception[mask,k] = 1.
                edge[mask,k] = 0.
            else:
                raise ValueError('Unrecognised photographed skate mode')
        self.support[anchor.any(1)] = self.tensor(anchor[anchor.any(1)])
        ankle = J[:,7:9]
        speed = np.linalg.norm(np.diff(ankle[:,:,:2],axis=0),axis=-1)/np.diff(self.times)[:,None]
        speed[np.diff(self.ids)>1] = 0.
        before = np.vstack([np.zeros((1,2)),speed])
        after = np.vstack([speed,np.zeros((1,2))])
        change = np.clip((np.minimum(before,after)-1.35)/1.40,0.,1.)
        # A brief trailing touch can be a toe push. A sole support travelling
        # at speed over several exposures should be allowed to roll.
        same = np.clip((on-.08)/.59,0.,1.)
        pair = same[:-1]*same[1:]*self.successive.cpu().numpy()[:,None]
        stable = np.vstack([np.zeros((1,2)),pair])*np.vstack([pair,np.zeros((1,2))])
        alone = np.clip((prev[:,::-1]-.004)/.022,0.,1.)
        fast = change*same*(.34+.66*stable)*(.40+.60*alone)
        model = np.maximum(edge,.82*fast)*(1.-exception)
        if not self.cfg.get('blade_modes'):
            model[:] = 0.
        model *= (1.-self.air.cpu().numpy()[:,None])*(1.-self.knee.cpu().numpy()[:,None])
        if self.cfg.get('kneeling_runner'):
            # Both knees can leave the blades unloaded. Only re-enable a
            # travelling blade identified independently of knee contact.
            planted = (self.touch[:, :, 3] > 0).cpu().numpy()
            model = np.maximum(model, anchor * planted * (1. - exception)
                               * (1. - self.air.cpu().numpy()[:, None]))
        self.runner_weight = self.tensor(model)
        self.loaded = self.tensor(anchor)
        self.on = torch.maximum(self.on,self.loaded)
        if self.cfg.get('edge_contact_strength'):
            # Secondary, inferred support is a velocity observation only.
            # Do not force the other foot down or pin either blade in XY.
            active = (1-self.air[:,None])*(1-self.knee[:,None])
            prior = self.on*active*self.tensor(1.-exception)
            weight = (.18+.82*self.tensor(alone))*prior
            self.edge_velocity_weight = weight*self.cfg['edge_contact_strength']
        # Project the initial orientation back to the rocker branch. Re-seat
        # the ankle and knee using the same two-bone IK as hand closure. This
        # is a starting point only, never an alternate shoe transform.
        # A chest turn need not be a blade turn. Select the signed, forward
        # or backward tangent only at reviewed glides. Warm-start ambiguous
        # headings in the corotating ankles, then optimise them normally.
        # Remember each state separately so overlapping local trials do not
        # reset a solution or skip ranges that they have not yet processed.
        self.seed_direction = self.z.get('edge_direction_seed',
                                         np.zeros((self.N,2),np.int8)).copy()
        branch = np.zeros((self.n,2),np.int8)
        active = self.act.cpu().numpy()
        for entry in self.cfg.get('glide_directions', []):
            k = 'LR'.index(entry['side'])
            sign = {'forward':1,'backward':-1}[entry['direction']]
            use = self.selected_span(entry)&(active>.98)
            branch[use,k] = sign
        self.direction_weight = self.tensor(np.abs(branch))
        branch[branch==self.seed_direction[self.ids]] = 0
        mid = np.arange(self.n)
        lo = np.maximum(mid-2,0)
        hi = np.minimum(mid+2,self.n-1)
        tangent = J[hi,0,:2]-J[lo,0,:2]
        span = self.times[hi]-self.times[lo]
        branch[(np.linalg.norm(tangent,axis=1)<1.65*span)|(span>.25)] = 0
        self.seed_direction[self.ids] = np.where(branch!=0,branch,self.seed_direction[self.ids])
        for k in range(2):
            basis = self.z['shoe_mount_basis'][k]
            boot = R[:,7+k]@basis
            ids = np.flatnonzero(((model[:,k]>.57)&(active>.98)&
                         ((boot[:,2,0]<-.30)|(boot[:,2,0]>.215)))|(branch[:,k]!=0))
            if len(ids)==0:
                continue
            angles = Rotation.from_matrix(boot[ids]).as_euler('ZYX')
            enable = branch[ids,k]!=0
            need = ids[enable]
            vec = tangent[need]*branch[need,k,None]
            angles[enable,0] = np.arctan2(vec[:,1],vec[:,0])
            angles[:,1] = .037
            angles[:,2] = angles[:,2].clip(-1.05,1.05)
            angles[enable,2] = angles[enable,2].clip(-.40,.40)
            world = Rotation.from_euler('ZYX',angles).as_matrix()@basis.T
            target = J[ids,7+k].copy()
            height = np.where(enable&(anchor[ids,k]==0),np.maximum(prev[ids,k],0),0.)
            target[:,2] = height-(world[:,2]@self.z['skate_mesh_local_m'][k].T).min(1)
            local = quat_matrices(self.z['local_quaternion'][self.ids[ids]])
            local[:,:22] = self.U0[ids].cpu().numpy()
            place_chain(self.z,self.P0[ids].cpu().numpy(),local,
                        (1+k,4+k,7+k),target,world,J[ids,4+k])
            self.U0[ids] = self.tensor(local[:,:22])
        self.J0,self.R0 = self.view._fk_body(self.P0,self.U0)

    def rocker_point(self, B):
        """Rocker tangency and toe picks in the moving, mounted frame."""
        up = B[...,2,:]
        theta = torch.atan2(-up[...,0],up[...,2])
        t = torch.minimum(torch.maximum(theta[...,None],self.bounds[:,0]),self.bounds[:,1])
        a = torch.stack([t.sin(),t*0.,-t.cos()],dim=-1)*self.radius[:,None]+self.centre
        # Select the lower of the two tangent candidates. At the join their
        # position and first derivatives of height are continuous.
        low = (a*up[...,None,:]).sum(-1)
        q = torch.where((low[...,0]<=low[...,1])[...,None],a[...,0,:],a[...,1,:])
        edge = -torch.tanh(up[...,1]/.012)*self.blade_half_width
        q = q + edge[...,None]*self.eye[1]
        base,tooth = (up @ self.tooth.T).min(-1)
        # Smooth contact choice in the submillimetre tangent region.
        # Exact geometry still determines floor height and all audits.
        on_tooth = torch.sigmoid(((up*q).sum(-1)-base)/.00025)
        return torch.lerp(q,self.tooth[tooth],on_tooth[...,None]),theta,on_tooth

    def skating(self, J, R, stage):
        v = self.view
        B = R[:,7:9]@v.shoe
        P = J[:,7:9]
        on = self.on
        trust = self.trust
        def per_pair(a):
            return torch.minimum(a[:-1],a[1:])*self.successive[:,None]
        contact,pitch,pick = self.rocker_point(B)
        # Use a common material coordinate at the two exposures when
        # differentiating. Do not differentiate the moving contact point.
        q = .5*(contact[:-1]+contact[1:])-v.anchor
        vel = (P[1:]-P[:-1]+matvec(B[1:]-B[:-1],q))/self.dt[:,None,None]
        axis = self.skating_direction(B[1:]+B[:-1])
        side = axis[...,0]*vel[...,1]-axis[...,1]*vel[...,0]
        pair = per_pair(on*trust)
        turn = torch.maximum(self.spin[1:],self.spin[:-1])
        side_loss = pair*(1.-.42*turn[:,None])*robust(side/.26,1.6)
        # No fictitious rolling onto the tail and back to the toe in a
        # single frame as a way to fit a distorted steel reflection.
        roll = (B[1:,:,2,1]-B[:-1,:,2,1])/self.dt[:,None]
        tilt = (pitch[1:]-pitch[:-1])/self.dt[:,None]
        pair_free = pair*(1.-torch.maximum(pick[:-1],pick[1:]))
        # The moving body can leave the rocker at a take-off.
        tip = (on*trust*(1.-pick)*((pitch-.026).abs()-.047).clamp_min(0).square()/.042**2).sum()
        s = (pair_free*(.65*robust(tilt/.89)+.25*robust(roll/1.9))).sum()
        s += (torch.minimum(pair_free[1:],pair_free[:-1])*
                      robust((tilt[1:]-tilt[:-1])/1.25)).sum()
        total = (1.4*side_loss.sum()+s+.57*tip)
        # A sharp tip aligned with the optical axis must not disable all
        # longitudinal load constraints as the tooth branch becomes active.
        runner = self.runner_weight
        limit = (pitch-.058).abs()-.10
        total += (runner*(limit.clamp_min(0)/.042).square()).sum()*2.2
        total += (per_pair(runner)*(.74*robust(tilt/1.46)+.26*robust(roll/2.51))).sum()
        total += 2.3*(per_pair(runner)*robust(side/.175,1.6)).sum()
        # A backward edge can outlast a torso turn. Regularise the world
        # heading of both skates on reviewed glides only. This includes
        # a trailing skate with no inferred load or zero-velocity target.
        locked = self.direction_weight
        dbl = per_pair(locked)
        axis = self.skating_direction(B)
        rate = (axis[1:]-axis[:-1])/self.dt[:,None,None]
        acc = 2.*(rate[1:]-rate[:-1])/(self.dt[1:]+self.dt[:-1])[:,None,None]
        total += (dbl*(rate.square().sum(2)/3.1**2)).sum()
        total += (torch.minimum(dbl[1:],dbl[:-1])*(acc.square().sum(2)/42.**2)).sum()
        specific = J.new_zeros(())
        for k,i,w,x,knee,y,r,img in self.path_references:
            # Coordinates in metres from the independent image-only fit.
            pre = (P[i,k]-x)/self.tensor([.024,.024,.007])
            relative = y.transpose(-1,-2)@B[i,k]
            rot = relative-self.eye
            phi = pitch[i,k]-torch.atan2(-y[:,2,0],y[:,2,2])
            z = 1.55*robust(pre).sum(1)+.5*robust((J[i,4+k]-knee)/.032).sum(1)
            z += .80*robust(rot/.116).sum((1,2))+2.3*robust(phi/.018)
            u = v.optical(v.cam[r],v.cam_rot[r],J[i][:,[4+k,7+k]])
            sh = img[:,:,1]
            axis = u[:,0]-u[:,1]
            pred = u[:,1,0,None]+axis[:,0,None]*(sh-u[:,1,1,None])/axis[:,1,None]
            z += 2.7*(robust((pred-img[:,:,0])/img[:,:,2].clamp_min(1.))*
                          (img[:,:,2]>0)).mean(1)
            specific += (w*z).sum()
        return dict(rolling=total*[.32,.70,1.,1.1][stage],
                    leg_reference=specific*[.5,.8,1.,1.05][stage])


    def bind_sweep(self, spans, reference, *, subdivisions=8):
        """Carry reviewed crossing order into a new rig's continuous fit.

        Use the reference only to select a side, never as a position target.
        Compute the support functions on the *new* convex hulls. A plane is
        shared by the two endpoints of each short time interval. Validate
        afterwards with actual triangles rather than the enlarged hull.
        """
        from collections import defaultdict
        from . import programme_clearance as pc
        from .programme_world_motion import ProgrammeMotion
        motion = ProgrammeMotion.from_exposures(self.track,reference)
        np.testing.assert_allclose(motion.times,self.axis.seconds,atol=1.e-9,rtol=0.)
        groups = defaultdict(list)
        for row in spans:
            key = row['event']
            if key=='skate_skate':
                pair = (-1,-2)
            elif key.startswith('hardware_mount_'):
                # These are solved at the true opening, not as a separating
                # plane against the outside of the skater's own boot.
                continue
            elif key.startswith(('hardware_', 'axis_')):
                pair = tuple(map(int,key.split('_')[1:]))
                if not set(pair).issubset({-1,-2,*pc.BONES}):
                    continue
            else:
                continue
            a,b = support_frame(self.track,dict(pts_range=[int(row['pts']),int(row['next_pts'])],
                                       frame_range=[int(row['frame']),int(row['next_frame'])]))
            if a!=int(row['state']):
                raise ValueError('Stale contact audit')
            # Reconstructed braces include their own measured side of
            # approach. A previous fit with no visible hand or grip may
            # have crossed through the opposite side of this same shank.
            if any(set(pair)=={k+3,h} and np.any(self.ids[i.cpu().numpy()]==a)
                   for i,_,k,h,*_ in getattr(self,'braces',[])):
                continue
            last = int(np.searchsorted(self.all_frames,int(row['last_frame'])))
            groups[pair].extend(range(max(0,a-1),min(self.N-1,max(b,last+1)+1)))
        if not groups:
            return
        hulls = pc._hulls(self.z,None)
        self.sweep_hulls = {k:self.tensor(h) for k,h in hulls.items()}
        mapping = np.full(self.N,-1)
        mapping[self.ids] = np.arange(self.n)
        total = []
        self.sweep = []
        self.joint_count = max(9,max(max(p) for p in groups)+1)
        for pair,states in groups.items():
            samples = []
            # A small reserve acknowledges the overestimate of a continuous
            # boot/runner hull. Opposite legs also need room for the skin.
            gap = .004 if max(pair)<0 else (.023 if min(pair)<0 else .050)
            for g in pc.groups(states):
                if not np.any(mapping[g]>=0):
                    continue
                start,end = max(0,g[0]-1),min(self.N-1,g[-1]+2)
                u = np.arange(start*subdivisions,end*subdivisions+1)/subdivisions
                ref = motion(np.interp(u,np.arange(self.N),motion.times))
                bounds = np.flatnonzero((u>=g[0])&(u<=g[-1]+1))
                path = pc._constraints(ref['joints'],ref['rotations'],hulls,pair,
                                      bounds,gap+.014,planes=True)
                for k,n in path:
                    if k<bounds[0] or k>bounds[-1]:
                        continue
                    i = min(int(u[k]),self.N-2)
                    if mapping[i]<0 or mapping[i+1]!=mapping[i]+1:
                        continue
                    samples.append((mapping[i],u[k]-i,n))
            if samples:
                sel = slice(len(total),len(total)+len(samples))
                total.extend(samples)
                self.sweep.append((pair,sel,gap))
        if total:
            i,f,n = zip(*total)
            self.sweep_eval = self.index(i),self.tensor(f),self.tensor(np.stack(n)),subdivisions

    def sweep_loss(self, J, U, stage):
        from .exposure_body_fit import subframe_lower_body
        i,f,n,sub = self.sweep_eval
        _,j,shoe,_ = subframe_lower_body(J[:,0], U, self.dt,i,f,
                        self.z['parents'],self.view.rest_t,self.view.shoe,
                        self.view.anchor,self.view.outer,joint_count=self.joint_count,leg_rate=self.stance_rates())
        ankle = shoe @ self.view.shoe.transpose(-1,-2)
        loss = J.new_zeros(())
        for pair,sel,margin in self.sweep:
            def support(h,sign):
                d = sign*n[sel]
                if h>0:
                    ends = j[sel][:,[int(self.z['parents'][h]),h]]
                    return (ends*d[:,None]).sum(-1).amin(1)
                k = -h-1
                v = matvec(ankle[sel,k].transpose(-1,-2),d)
                return (j[sel,7+k]*d).sum(1) + (v@self.sweep_hulls[h].T).amin(1)
            gap = support(pair[0],1.) + support(pair[1],-1.)
            scale = [.019,.008,.003,.0012][stage]*(1. if max(pair)<0 else 1.8)
            short = ((gap-margin).clamp_max(0)/scale).square()
            loss += short.sum()/(2*sub) + .43*short.max()
        return loss



    def bind_hardware(self, records):
        from .programme_filmed_boot_fit import hardware_marks
        cfg = self.cfg['hardware_review']
        src = hardware_marks(self.track, self.z, records, cfg)
        r = src['row']
        use = self.local_id[r] >= 0
        if not np.any(use):
            return
        self.photo = (self.index(self.local_id[r[use]]), self.index(7+src['foot'][use]),
                      self.index(np.searchsorted(self.rows, r[use])), self.tensor(src['xyz'][use]),
                      self.tensor(src['uv'][use]), self.tensor(src['sigma'][use]),
                      self.tensor(self.track.weight[r[use]]))
        print('point and web marks', int(use.sum()), int(src['line'][use].sum()), flush=True)

    def hardware_loss(self, J, R, stage):
        """Only differentiate along the normal of an indefinite image station.

        An endpoint has two constraints, including the tangent of the blade.
        Fixed tooth, tail, post and toe samples are degenerate polylines.
        """
        i, k, r, local, meas, sigma, w = self.photo
        v = self.view
        world = J[i,k,None] + local @ R[i,k].transpose(1,2)
        uv = v.optical(v.cam[r], v.cam_rot[r], world)
        a = uv[:,:-1]
        d = uv[:,1:]-a
        with torch.no_grad():
            t = ((meas[:,None]-a)*d).sum(-1)/d.square().sum(-1).clamp_min(1.e-12)
            t.clamp_(0.,1.)
            q = (a+t[:,:,None]*d-meas[:,None]).square().sum(-1).argmin(1)
            j = torch.arange(len(q), device=q.device)
        error = a[j,q]+d[j,q]*t[j,q,None]-meas
        s = sigma*[1.85,1.35,1.10,1.][stage]
        e = (error/s[:,None]).square().sum(-1)
        # A robust linear tail allows the approach and release of a grip to
        # recover after the source pose and the old rigid prediction diverge.
        return self.cfg['hardware_review']['scale']*(w*8.*(torch.sqrt(1.+e/4.)-1.)).sum()

    def bind_raised_steel(self, data):
        """Attach independently reviewed stations on the *current* steel mesh."""
        for key in ('assembly_sha256','camera_sha256','source_sha256'):
            if str(data[key]) != str(self.z[key]):
                raise ValueError('Raised steel binding mismatch: '+key)
        r = data['row']
        for key in ('frame','pts','shot'):
            np.testing.assert_array_equal(getattr(self.track,key)[r],data[key])
        np.testing.assert_array_equal(self.axis.time_ns[self.axis.row_to_state[r]], data['motion_ns'])
        a = data['accepted_weight']
        if np.any((a>0)&(~data['source_reviewed'][:,None])):
            raise ValueError('Unreviewed raised steel')
        i,j = np.where((a>0)&(self.local_id[r,None]>=0))
        if not len(i):
            return
        state = self.index(self.local_id[r[i]])
        side = data['foot'][i]
        B = self.z['shoe_mount_basis'][side]
        d = data['position'][j]-self.z['shoe_anchor_local_m'][side]
        local = (B@d[:,:,None])[:,:,0]
        cam_row = self.index(np.searchsorted(self.rows,r[i]))
        # The 19 stations share a contrast feature. Scale per blade so that
        # adding samples never turns one image into many independent views.
        norm = a[i,j]/np.maximum(a[i].sum(1),7.)
        norm *= np.minimum(1.,3.7*data['source_multiplier'][i]*data['quality'][i])
        norm *= self.track.weight[r[i]]
        spread = np.hypot(1.16,.168*data['width'][i,j])
        self.web_data = (state,self.index(7+side),self.tensor(local),cam_row,
                         self.tensor(data['uv'][i,j]),self.tensor(data['normal'][i,j]),
                         self.tensor(norm),self.tensor(spread))
        print('reviewed raised runners',len(np.unique(i)),len(i),flush=True)

    def raised_steel(self,J,R,stage):
        i,k,p,r,meas,n,w,s = self.web_data
        point = J[i,k]+matvec(R[i,k],p)
        v = self.view
        uv = v.optical(v.cam[r],v.cam_rot[r],point[:,None])[:,0]
        error = ((uv-meas)*n).sum(-1)
        scale = [1.9,1.32,1.12,1.][stage]
        weight = self.cfg['raised_steel'].get('strength',32.)
        u = error/(s*scale)
        return weight*(w*(.78*robust(u,2.4)+.22*4.5*(torch.sqrt(1.+(u/1.50)**2)-1.))).sum()

    def bind_visible_rims(self,data,*,skin=None):
        """Bind normal-only image measurements to the photographed material.

        Keep the original row identity even when two rows share a motion
        state. Do not count a dense steel tessellation as extra evidence.
        """
        for k in ('camera_sha256','source_sha256','assembly_sha256'):
            if str(data[k])!=str(self.z[k]):
                if (k=='assembly_sha256' and skin is not None and
                     str(data[k])==str(self.z.get('parent_assembly_sha256',''))):
                    continue
                raise ValueError('Unmatched visible-rim observations')
        row, joint = data['row'],data['joint']
        for k in ('frame','pts','shot'):
            np.testing.assert_array_equal(getattr(self.track,k)[row],data[k])
        np.testing.assert_array_equal(self.axis.time_ns[self.axis.row_to_state[row]],
                                      data['motion_ns'])
        n = data['normal']
        q = data['quality']*np.sqrt(np.minimum(data['length_px']/2.,1.))
        use = (q>.13)&(self.local_id[row]>=0)
        candidates = np.flatnonzero(use)
        if not len(candidates):
            return
        # Local directional thinning follows the source rim. Both upper and
        # runner receive observations, even if the web has many more edges.
        region = np.where(data['group']<6,data['group'],joint+10)
        direction = np.floor((np.arctan2(n[:,1],n[:,0])+np.pi)*1.91).astype(int)%12
        group = row*40+region
        sort = candidates[np.lexsort((-q[candidates],(12*group+direction)[candidates]))]
        bin_id = (12*group+direction)[sort]
        index = np.arange(len(sort))
        rank = index-np.maximum.accumulate(index*np.r_[True,np.diff(bin_id)!=0])
        take = np.sort(sort[rank<np.where(region[sort]<6,4,2)])
        j = joint[take]
        r = row[take]
        code = region[take]
        ix = self.index(np.searchsorted(self.rows,r))
        confidence = q[take]**1.6
        total = np.bincount(group[take],weights=confidence)[group[take]]
        wt = confidence/np.maximum(total,3.2)*self.track.weight[r]
        # A toe, rigid shell and post carry more longitudinal information
        # than an uncertain sock line. A hand is allowed to change shape.
        category = np.select([code<4,code<6,j<=2,j<=5,j==15,j<=19],[0,1,2,3,4,5],6)
        strength = np.array([7.7,7.6,2.4,3.9,1.,2.3,1.45])[category]
        sigma = np.array([2.32,1.42,4.,3.,4.6,3.4,4.3])[category]
        local = data['local_m'][take]
        self.rim_flex = None
        if self.flex and skin is None:
            raise ValueError('Moving leather rims require the registered material edge')
        if skin is not None:
            # A changed subject or remade cuff has the same topology, not
            # the same metric offsets. Preserve the photographed uv, normal
            # and edge identity. Interpolate on the new surface in float64.
            from .programme_world_motion import ProgrammeMotion
            out = ProgrammeMotion.from_exposures(self.track,self.z)
            pose = out(out.times)
            state = self.axis.row_to_state[r]
            face = self.z['skate_mesh_local_m']
            nbody = skin.shape[1]
            foot = (j==7)|(j==8)
            if len(skin)!=self.N:
                raise ValueError('Skin and motion do not share timestamps')
            if not np.array_equal(data['material_name'],np.unique(self.z['skate_mesh_parts'])):
                raise ValueError('Changed material topology')
            def vertex(idx):
                if np.any(foot!=(idx>=nbody)):
                    raise ValueError('Inconsistent body/boot contour')
                back = np.empty((len(idx),3))
                s = j[foot]-7
                v = idx[foot]-nbody-s*face.shape[1]
                if np.any((v<0)|(v>=face.shape[1])):
                    raise ValueError('Changed blade topology')
                back[foot] = face[s,v]
                i,h = state[~foot],j[~foot]
                rel = skin[i,idx[~foot]]-pose['joints'][i,h]
                back[~foot] = np.einsum('ni,nij->nj',rel,pose['rotations'][i,h])
                return back
            a,b = vertex(data['v0'][take]),vertex(data['v1'][take])
            local = a+data['fraction'][take,None]*(b-a)
            if self.flex:
                # Use the measured contour's two vertex identities. The
                # corresponding displacement is linear in material fraction.
                a,b = [data[k][take].astype(np.int64)-nbody-(j.astype(np.int64)-7)*face.shape[1] for k in ('v0','v1')]
                nupper = self.up.shape[1]
                ids = np.flatnonzero(foot & (a<nupper) & (b<nupper))
                if len(ids):
                    k = j[ids]-7
                    u,v = a[ids],b[ids]
                    f = data['fraction'][take[ids],None,None]
                    v0 = self.z['skate_upper_basis_local_m'][k,:,u]
                    v1 = self.z['skate_upper_basis_local_m'][k,:,v]
                    self.rim_flex = (self.index(ids),self.index(k),self.tensor(v0+f*(v1-v0)))
        self.visible = (self.index(self.local_id[r]),self.index(j),ix,
                        self.tensor(local),self.tensor(data['uv'][take]),
                        self.tensor(n[take]),self.tensor(sigma),self.tensor(wt*strength))
        print('rim measurements',len(candidates),len(take),np.bincount(category).tolist(),flush=True)

    def visible_rims_loss(self,J,R,stage):
        i,j,r,x,uv,n,s,w = self.visible
        scale = [2.,1.35,1.04,1.][stage]
        v = self.view
        if self.rim_flex is not None:
            ix,side,basis = self.rim_flex
            alpha = (self.shin_slope(J,R)-self.shin_ref).clamp(-.65,.65)
            x = torch.index_add(x,0,ix,(alpha[i[ix],side,:,None]*basis).sum(1))
        point = J[i,j]+matvec(R[i,j],x)
        pixel = v.optical(v.cam[r],v.cam_rot[r],point[:,None])[:,0]
        signed = ((pixel-uv)*n).sum(-1)
        return (w*robust(signed/(s*scale),1.84)).sum()

    def _collar(self):
        self.flex = 'skate_shin_slope' in self.z
        if not self.flex:
            return
        from scipy.spatial import ConvexHull
        z = self.z
        self.shin_ref = self.tensor(z['skate_shin_slope'])
        self.mount_b = self.tensor(z['shoe_mount_basis'])
        self.mount_a = self.tensor(z['shoe_anchor_local_m'])
        self.lip_id = int(z['skate_lip_index'])
        ids = np.unique(z['skate_mesh_faces'][z['skate_mesh_parts']=='upper'])
        self.up = self.tensor(z['skate_mesh_local_m'][:,ids])
        self.flex_basis = self.tensor(z['skate_upper_basis_local_m'])
        self.view.flexible_upper = self.flexible_upper
        lower = np.unique(z['skate_mesh_faces'][z['skate_mesh_parts']!='upper'])
        solid = z['skate_mesh_local_m'][:,lower]
        hull = np.unique(np.concatenate([ConvexHull(v).vertices for v in solid]))
        self.view.lower_solid = self.tensor(solid[:,hull])

    def shin_slope(self,J,R):
        v = torch.nn.functional.normalize(J[:,4:6]-J[:,7:9],dim=-1)
        x = (v[:,:,None]@(R[:,7:9]@self.mount_b))[:,:,0]
        return x[:,:,:2]/x[:,:,2:].clamp_min(.35)

    def flexible_upper(self,J,R):
        alpha = (self.shin_slope(J,R)-self.shin_ref).clamp(-.65,.65)
        return self.up+torch.einsum('nfk,fkvj->nfvj',alpha,self.flex_basis)

    def collar_loss(self,J,R,stage):
        # The shin must leave through the open lip. Consider both the real
        # ankle centre and the centred neutral shank section. Otherwise an
        # eccentric anatomical joint can favour the wrong side of the boot.
        slope = self.shin_slope(J,R)
        dev = slope-self.shin_ref
        alpha = dev.clamp(-.65,.65)
        lip = self.lip_id
        ids = [3,6*lip+3,9,15]
        q = self.up[:,ids]+torch.einsum('nfk,fkvj->nfvj',alpha,self.flex_basis[:,:,ids])
        edge = q @ self.mount_b
        rear,front = edge[:,:,0],edge[:,:,1]
        back = slope[:,:,0]*rear[:,:,2]-rear[:,:,0]
        toe = front[:,:,0]-slope[:,:,0]*front[:,:,2]
        margin = edge[:,:,2:,1]-slope[:,:,1,None]*edge[:,:,2:,2]
        # Both lateral walls translate together as the cuff bends.
        width = (self.up[:,ids[2:]]@self.mount_b)[:,:,1]+self.mount_a[:,None,1]
        side = torch.minimum(margin,2.*width-margin).amin(2)
        gap = torch.stack((back,toe,side),dim=-1)
        barrier = ((gap-.0075).clamp_max(0)/[.005,.0024,.0015,.00097][stage]).square().sum()
        # Slope alone is ambiguous for a flipped cuff. The shank must
        # leave on the open side even if a free boot points downwards.
        up = (R[:,7:9] @ self.mount_b)[..., 2]
        shank = torch.nn.functional.normalize(J[:,4:6]-J[:,7:9],dim=-1)
        cosine = (shank*up).sum(-1)
        barrier += ((cosine-.68).clamp_max(0)/[.088,.043,.024,.016][stage]).square().sum()
        # Give the plantar and dorsal limits a gradual approach. Both the
        # rigid plate and rocker stay in their registered material frame.
        soft = ((gap-.016).clamp_max(0)/.008).square().sum()
        tilt = ((dev[:,:,1].abs()-.255).clamp_min(0)/.084).square().sum()
        tilt += ((dev[:,:,0]+.78).clamp_max(0)/.13).square().sum()
        return barrier+.42*soft+[.43,.83,1.,1.][stage]*tilt

    def _gesture_guides(self):
        from .programme_grasp import gesture_tracks
        self.gestures = []
        self.joined = []
        self.hidden_hands = self.tensor(np.zeros((self.n,2)))
        for k,data in gesture_tracks(self.track,self.z,self.cfg).items():
            spec = self.cfg['gesture_paths'][k]
            weight = data['ramp'][self.ids]
            ii = np.flatnonzero(weight>0)
            if not len(ii):
                continue
            h = data['hand']
            it = self.index(ii)
            grab = lambda key:self.tensor(data[key][self.ids[ii]])
            self.gestures.append((it,h,data['reference'],self.tensor(weight[ii]),grab('T'),
                            grab('elbow'),grab('R'),self.tensor(spec['slack_mm'])*.001,
                            float(spec['speed_mm'])*.001))
            if spec.get('occlusion'):
                self.downgrade_hidden(h,self.selected_span(spec['occlusion']))
        for spec in self.cfg.get('joined_palms',[]):
            take = self.index(np.flatnonzero(self.selected_span(spec)))
            if len(take):
                self.joined.append((take,spec['max_separation_mm']*.001))

    def downgrade_hidden(self, h, hidden, factors=(.24,.055)):
        hidden = self.tensor(hidden)
        self.hidden_hands[:,h] = torch.maximum(self.hidden_hands[:,h],hidden)
        for j,factor in zip((7+h,9+h),factors):
            self.view.key_w[:,j] *= 1.-hidden[self.row]*(1.-factor)
            self.yolo[:,j,2] *= 1.-hidden[self.row]*(1.-factor**.5)

    def gesture_loss(self,J,R,palm,stage):
        cost = J.new_zeros(())
        for i,h,k,w,t,e,r,slack,velocity in self.gestures:
            rel = R[i,k].transpose(-1,-2)
            wrist = matvec(rel,J[i,20+h]-J[i,k])-t
            elbow = matvec(rel,J[i,18+h]-J[i,k])-e
            glove = rel@R[i,20+h]-r
            pad = wrist+glove@self.palm[h]
            # Resolve depth and the visible side of the chest without
            # freezing motion in image space or pinning soft tissue.
            point = torch.stack([wrist,elbow,pad],1)
            delta = ((point/slack[None,:,None]).square()).sum((1,2))
            angle = (glove.square().sum((1,2))/.43**2)*.65
            cost += (w**3*(delta+angle)).sum()
            weight = self.successive[i[:-1]]*(w[1:]*w[:-1])**2
            diff = (point[1:]-point[:-1])/velocity
            cost += (weight*(.5*diff[:,0].square().sum(1)+.18*diff[:,1].square().sum(1)+
                             .84*diff[:,2].square().sum(1))).sum()
        for i,limit in self.joined:
            dist = (palm[i,0]-palm[i,1]).norm(dim=1)
            # Opposing curved surfaces meet at the inner faces. Their
            # centres must not be made coincident.
            cost += ((dist-limit).clamp_min(0)/[.018,.008,.004,.0028][stage]).square().sum()
        return cost


    def _waist_holds(self):
        from .programme_grasp import waist_tracks
        self.waist = []
        self.arm_passes = []
        for spec in self.cfg.get('arm_passes', []):
            side = 'LR'.index(spec['hand'])
            ix = np.flatnonzero(self.selected_span(spec))
            if not len(ix):
                continue
            # A folded camel can have the chest at right angles to the
            # pelvis. A hand going about the ribcage follows the former.
            ref = {'pelvis': 0, 'waist': 3, 'chest': 9}[spec.get('reference','pelvis')]
            offsets = None
            if spec.get('keep_digits'):
                # Only 22 moving frames participate in the solve. Express
                # the recorded fingers in the local frame of the wrist.
                from .programme_world_motion import quat_matrices
                j0 = 25+15*side
                local = quat_matrices(self.z['local_quaternion'][self.ids[ix],j0:j0+15])
                rest = self.z['rest']
                coords = {20+side: np.zeros((len(ix),3))}
                axes = {20+side: np.broadcast_to(np.eye(3),(len(ix),3,3))}
                for finger in range(j0,j0+15):
                    parent = int(self.z['parents'][finger])
                    coords[finger] = coords[parent]+axes[parent]@(rest[finger]-rest[parent])
                    axes[finger] = axes[parent]@local[:,finger-j0]
                offsets = self.tensor(np.stack([coords[j] for j in range(j0,j0+15)],1))
            self.arm_passes.append((self.index(ix),side,float(spec['min_lateral_m']),
                                    ref,offsets))
            if 'hidden' in spec:
                self.downgrade_hidden(side,self.selected_span(spec['hidden']),(.22,.049))
        for (_,h),spec in waist_tracks(self.track,self.z,self.cfg).items():
            w = spec['ramp'][self.ids]
            i = np.flatnonzero(w>0.)
            if not len(i):
                continue
            self.waist.append((self.index(i),h,self.tensor(w[i]),
                               self.tensor(spec['T'][0].copy()),self.tensor(spec['R'][0].copy()),
                               self.tensor(spec['elbow'])))
            # Both hypotheses of a far wrist copied onto the near hand are
            # retained with the uncertainty of an occluded detection.
            self.downgrade_hidden(h,spec['hidden'][self.ids],(.15,.035))

    def waist_loss(self,J,R,palm):
        cost = J.new_zeros(())
        # A hand released on the far side of a crossing must travel
        # around the waist, even if the detector reports the near wrist.
        # Use a one-sided bound in pelvic coordinates, not a pinned pose.
        for i,h,limit,ref,digits in self.arm_passes:
            x = torch.stack([J[i,18+h],J[i,20+h],palm[i,h]],1)
            d = (1-2*h)*((x-J[i,ref,None])@R[i,ref])[:,:,0]
            if digits is not None:
                fingers = J[i,20+h,None] + digits @ R[i,20+h].transpose(-1,-2)
                far = (1-2*h)*((fingers-J[i,ref,None])@R[i,ref])[:,:,0]
                cost += ((far.amin(1)-limit+.012).clamp_max(0)/.009).square().sum()
            cost += ((d[:,0]-limit*.68).clamp_max(0)/.026).square().sum()
            cost += ((d[:,1:]-limit).clamp_max(0)/.014).square().sum()
        for i,h,w,p,q,hint in self.waist:
            a = J[i,0]
            t = R[i,0]
            wrist = ((J[i,20+h]-a)[:,None]@t)[:,0]
            contact = ((palm[i,h]-a)[:,None]@t)[:,0]
            elbow = ((J[i,18+h]-a)[:,None]@t)[:,0]
            aim = p+q@self.palm[h]
            orient = t.transpose(1,2)@R[i,20+h]
            mid = (1-2*h)*elbow[:,0]
            e = ((wrist-p)/.022).square().sum(1)
            e += ((contact-aim)/.015).square().sum(1)
            e += ((elbow-hint)/.073).square().sum(1)
            e += ((orient-q)/.42).square().sum((1,2))
            cost += (w**4*e + w*((mid-.223).clamp_max(0)/.028).square()).sum()
            # During the hold the palm follows the waist, including when
            # the pelvis turns to look towards the camera.
            speed = (contact[1:]-contact[:-1])/.006
            both = self.successive[i[:-1]]*w[1:]*w[:-1]
            cost += (both**3*speed.square().sum(1)).sum()
        return cost

    def _back_holds(self):
        self.clasp = []
        for target,hand,foot,i,curve in self.contacts:
            if target!='back_clasp' or hand:
                continue
            pose,tgt = gathered_arm_pose(self.z['rest'],behind=True)
            self.back_pose = self.tensor(pose)
            self.back_joints = self.index([13,14,16,17,18,19,20,21])
            self.back_target = self.tensor(tgt)
            self.clasp.append((i,curve,foot))
        self.cycles = []
        t = self.axis.seconds
        for spec in self.cfg.get('repeated_motion',[]):
            bounds = [support_frame(self.track,x) for x in spec['cycles']]
            for (a,h),(c,b) in zip(bounds,bounds[1:]):
                use = np.flatnonzero((self.ids>=c)&(self.ids<=b))
                if not len(use) or not (a in self.ids and h in self.ids):
                    continue
                normalized = (self.times[use]-t[c])/(t[b]-t[c])
                at = (t[h]-t[a])*normalized+t[a]
                ix = np.searchsorted(self.times,at,side='right').clip(1,self.n-1)
                q = np.clip((at-self.times[ix-1])/(self.times[ix]-self.times[ix-1]),0,1)
                self.cycles.append((self.index(use),self.index(ix-1),self.tensor(q)))
        self.clasp_radius = self.tensor([.065,.064,.056])
        self.clasp_sigma = self.tensor([.057,.048,.051])
        self.clasp_stance = self.tensor([.066,.055,.074])

    def clasp_loss(self,J,R,U,palm,stage):
        cost = J.new_zeros(())
        unit = lambda x: torch.nn.functional.normalize(x,dim=-1)
        for i,weight,foot in self.clasp:
            frame = R[i,9]
            xyz = torch.cat([J[i,18:22],palm[i]],1)
            chains = (xyz-J[i,9,None])@frame
            delta = chains-self.back_target
            local = U[i[:,None],self.back_joints]
            # When hands are interlocked behind the body, both are on
            # the same side of the torso. Preserve elbow ordering along
            # the local lateral axis throughout the entire revolution.
            e = (delta/self.clasp_radius).square().sum((1,2))*.41
            e += .12*((local-self.back_pose)/.31).square().sum((1,2,3))
            e += ((chains[:,0,0]-.068).clamp_max(0)/.020).square()
            e += ((chains[:,1,0]+.068).clamp_min(0)/.020).square()
            e += (((chains[:,2:,2]+.165).clamp_min(0)/.024).square()).sum(1)
            off = chains[:,4]-chains[:,5]
            e += ((off.norm(dim=-1)-.041)/.008).square()
            e += (off[:,0]-.016).square()/.025**2
            e += ((off[:,2]+.026)/.024).square()
            e += ((chains[:,2,0]-chains[:,3,0]-.072)/.033).square()
            e += ((local[:,4:6,0,0]-.65).clamp_max(0)/.097).square().sum(1)
            # The body and raised leg see the same variable inclinations.
            # Penalise a transient spine or shank inversion, not modulation
            # of the windmill amplitude.
            hip,ankle,shoulder = J[i,0],J[i,7+foot],J[i,9]
            axis = unit(ankle-hip)
            line = unit(hip-J[i,15])
            align = (axis*line).sum(-1)
            e += ((align-.84).clamp_max(0)/.14).square()
            e += ((frame[:,2,2]+.35).clamp_min(0)/.16).square()
            e += ((R[i,0,2,0]+.64).clamp_min(0)/.23).square()
            e += (((frame[:,:,1]*axis).sum(1)+.42).clamp_min(0)/.14).square()
            side = (ankle-shoulder)[:,None]@frame
            e += ((side[:,0,2]+.14).clamp_min(0)/.08).square()
            e += (((frame-R[i,0]).square().sum((1,2))*.5-1.1).clamp_min(0)/.38).square()
            # A chest-frame target may swing through the pelvis as the
            # torso flexes. The elbows must flank the ribcage and the
            # forearms stay behind the waist while the hands are joined.
            pelvis = (xyz-hip[:,None])@R[i,0]
            toward = 1-2*foot
            e += ((pelvis[:,2:,2]+.114).clamp_min(0)/.014).square().sum(1)
            e += ((pelvis[:,2:4,1]+.075)/.044).square().sum(1)
            e += ((pelvis[:,4:,0]-.061*toward)/.052).square().sum(1)
            e += ((pelvis[:,4:,2]+.140)/.052).square().sum(1)
            e += ((pelvis[:,0,0]-.063).clamp_max(0)/.034).square()
            e += ((pelvis[:,1,0]+.063).clamp_min(0)/.034).square()
            e += ((pelvis[:,:2,2]+.102).clamp_min(0)/.023).square().sum(1)
            e += ((pelvis[:,2,0]-pelvis[:,3,0]-.080)/.025).square()
            e += ((chains[:,4:,:].mean(1)[:,2]+.207).clamp_min(0)/.025).square()
            e += (((frame-R[i,0]).square().sum((1,2))*.5-.45).clamp_min(0)/.21).square()
            cost += (weight**3*e).sum()
            joints = U[i,1:]
            both = self.successive[i[:-1]]*weight[:-1]*weight[1:]
            cost += (.28*both*((chains[1:]-chains[:-1])/.034).square().sum((1,2))).sum()
            cost += (.21*both*((local[1:]-local[:-1])/.152).square().sum((1,2,3))).sum()
            cost += (.06*both*((joints[1:]-joints[:-1])/.19).square().sum((1,2,3))).sum()
        for i,left,u in self.cycles:
            local = U[:,1:]
            near = torch.lerp(local[left],local[left+1],u[:,None,None,None])
            delta = local[i]-near
            cost += .15*robust(delta/.29).sum()
            height = J[:,[0,5,8,9,15],2]
            p = torch.lerp(height[left],height[left+1],u[:,None])
            cost += .65*robust((height[i]-p)/.10).sum()
        return cost*[.65,.9,1.,1.][stage]


def gathered_arm_pose(rest, *, behind=False):
    """Anatomical seed for an observed hands-together air position.

    The upper arm, forearm, and wrist use the subject's own rest offsets.
    The hand order in depth and the exact height are deliberately soft.
    Return local rotations, elbow, wrist and metacarpal targets in chest
    coordinates. Only used inside annotated compact intervals.
    """
    from scipy.optimize import least_squares
    from .programme_held_pose import unit
    rest = rest-rest[9]
    shoulder_half = np.linalg.norm(rest[16]-rest[17])/2
    scale = np.linalg.norm(rest[16]-rest[18])/.231
    pose,target = [],[]
    for k in (0,1):
        sign = 1-2*k
        collar,shoulder,elbow,wrist = 13+k,16+k,18+k,20+k
        arm = rest[elbow]-rest[shoulder]
        fore = rest[wrist]-rest[elbow]
        hand = np.array([sign*.071,-.02,-.002])*scale
        hint = np.array([sign*.17,-.091,.040])*scale
        goal = np.array([sign*.069,-.007,.147-.01*sign])*scale
        palm = np.array([sign*.009,.037,.147-.020*sign])*scale
        if behind:
            hint = np.array([sign*.133,-.075,-.139])*scale
            goal = np.array([sign*.042,-.239,-.207-.016*sign])*scale
            palm = np.array([sign*.010,-.307,-.229-.020*sign])*scale
        joint = rest[shoulder]
        x1 = unit(hint-joint)*sign
        v = unit(goal-hint)
        y1 = unit(np.cross(v,x1))*sign
        m = np.stack([x1,y1,np.cross(x1,y1)],1)
        def fk(theta):
            q,a,e,w = Rotation.from_rotvec(theta.reshape(4,3)).as_matrix()
            base = rest[collar]+q@(rest[shoulder]-rest[collar])
            j = base+q@a@arm
            l = j+q@a@e@fore
            r = q@a@e@w
            return base,j,l,l+r@hand,r
        bend = .68 if behind else 2.22
        def err(theta):
            base,j,l,h,r = fk(theta)
            return np.r_[(base-[sign*shoulder_half,.118*scale,(-.028 if behind else .012)*scale])/.036,
                         (j-hint)/.032,(l-goal)/.019,(h-palm)/.009,
                         theta[:3]/.21,theta[3:6]/1.3,theta[6]/.26,
                         (theta[7]+sign*bend)/.27,theta[8]/.15,
                         theta[9:]/[.64,.39,.48],(r[2,1]+sign)/.56]
        x = np.r_[0.,0.,0.,Rotation.from_matrix(m).as_rotvec(),
                  0.,-sign*bend,0.,0.,0.,0.]
        solution = least_squares(err, x, max_nfev=100)
        pose.append(Rotation.from_rotvec(solution.x.reshape(4,3)).as_matrix())
        target.append(fk(solution.x)[1:4])
    return np.stack(pose,1).reshape(8,3,3),np.stack(target,1).reshape(6,3)


def gather_flights(track,packet,cfg):
    """Initialise only the annotated aerial arm gestures before joint fitting."""
    from .programme_held_pose import ease,blend_rotation
    target,_ = gathered_arm_pose(packet['rest'])
    subset = np.array([13,14,16,17,18,19,20,21])
    z = dict(packet)
    t = packet['motion_state_ns']*1.e-9
    q = z['local_quaternion'].copy()
    local = quat_matrices(q)
    for grip in cfg.get('compact_flights',[]):
        a,b = support_frame(track,dict(pts_range=grip['phase_pts']))
        l,h = support_frame(track,grip)
        if not a<l<=h<b:
            raise ValueError('Flight gesture outside approach and release')
        i = np.arange(a,b+1)
        alpha = np.interp(t[i],t[[a,l,h,b]],[0.,1.,1.,0.])
        reference = local[np.where(i>h,b,a)[:,None],subset]
        rotation = blend_rotation(reference,target,ease(alpha)[:,None,None])
        q[i[:,None],subset] = Rotation.from_matrix(rotation.reshape(-1,3,3)).as_quat().reshape(len(i),8,4)
    z['local_quaternion'] = align_quaternion_signs(q)
    z['flight_seed'] = np.asarray(json.dumps(cfg['compact_flights'],sort_keys=True))
    return z


def clasp_seed(track,packet,cfg):
    """Break inverted back and elbow IK branches using source-identified cycles."""
    from .programme_held_pose import ease,blend_rotation
    from scipy.ndimage import gaussian_filter1d
    from .programme_world_motion import ProgrammeMotion
    q = packet['local_quaternion'].copy()
    local = quat_matrices(q)
    motion = ProgrammeMotion.from_exposures(track,packet)
    t = motion.times
    for spec in cfg.get('repeated_motion',[]):
        if 'reseed' not in spec:
            continue
        a,l = support_frame(track,spec['cycles'][-2])
        h,b = support_frame(track,spec['cycles'][-1])
        first,last = support_frame(track,spec['reseed'])
        ix = np.arange(first,last+1)
        before = t[ix]-(t[h]-t[a])
        raw = motion(t[ix])
        earlier = motion(before)
        foot = 7+'LR'.index(spec['support'])
        forward = packet['shoe_mount_basis'][foot-7,:,0]
        def heading(positions):
            x,y,_ = (positions['rotations'][:,foot]@forward).T
            return np.unwrap(np.arctan2(y,x))
        az = gaussian_filter1d(heading(raw)-heading(earlier),1.8)
        yaw = Rotation.from_euler('z',az).as_matrix()
        rot = quat_matrices(motion.rot(before))
        rot[:,0] = yaw@rot[:,0]
        # Keep the ankle strictly in the original world attitude as the
        # neighbouring cycle supplies a seed for pelvis, spine and free leg.
        rot[:,foot] = ((yaw@earlier['rotations'][:,foot-3]).transpose(0,2,1)@
                        raw['rotations'][:,foot])
        w = ease(np.minimum(t[ix]-t[first],t[last]-t[ix])/.176)
        js = np.arange(22)
        local[ix[:,None],js] = blend_rotation(local[ix[:,None],js],rot[:,js],w[:,None,None])
    target,_ = gathered_arm_pose(packet['rest'],behind=True)
    subset = np.array([13,14,16,17,18,19,20,21])
    for x in cfg['grips']:
        if x['target']!='back_clasp' or x['hand']!='L':
            continue
        a,b = support_frame(track,dict(pts_range=x['approach_pts']))
        l,h = support_frame(track,x)
        ix = np.arange(a,b+1)
        alpha = np.interp(t[ix],t[[a,l,h,b]],[0.,1.,1.,0.])
        base = local[np.where(ix>h,b,a)[:,None],subset]
        local[ix[:,None],subset] = blend_rotation(base,target,ease(alpha)[:,None,None])
    out = dict(packet)
    out['local_quaternion'] = align_quaternion_signs(
              Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(q.shape))
    return out


def low_pass_seed(track, packet, cfg):
    """Re-initialise a free leg passing low across the supporting one.

    Interpolate world offsets, not hip and knee angles on a tilting pelvis.
    Keep the stance skate, preserve the original chest orientation, and
    share the change in pelvic roll across the three spine links.
    """
    from .programme_held_pose import blend_rotation, place_leg, ease
    from .programme_world_ik import swing
    from .programme_world_motion import evaluate_fk, quat_matrices, make_quat
    local = quat_matrices(packet['local_quaternion'])
    t = track.motion_axis().seconds
    for item in cfg['low_passes']:
        h = 'LR'.index(item['free'])
        a,b = support_frame(track,item)
        l,r = support_frame(track,dict(pts_range=item['approach_pts']))
        if not 0<=l<a<=b<r<len(t):
            raise ValueError('Invalid free-leg transit')
        idx = np.arange(l,r+1)
        root = packet['pelvis_world_m'][idx]
        U = local[idx]
        J,R,_,_ = evaluate_fk(root,U,packet,packet['mount_local_m'])
        w = ease(np.interp(t[idx],t[[l,a,b,r]],[0.,1.,1.,0.]))
        axis = R[:,0,:,0].copy()
        axis[:,2] *= 1.-w*float(item['unroll'])
        Q = swing(R[:,0,:,0],axis)
        pre = None
        for k in (0,3,6,9):
            W = blend_rotation(Q,np.eye(3),np.full((len(idx),1),k/9.))@R[:,k]
            U[:,k] = W if pre is None else pre.transpose(0,2,1)@W
            pre = W
        place_leg(packet,root,U,1-h,J[:,8-h],R[:,8-h],J[:,5-h])
        u = (t[idx]-t[l])/(t[r]-t[l])
        def offset(k):
            x = J[:,k]-root
            line = (1.-u[:,None])*x[0]+u[:,None]*x[-1]
            return J[:,k]+w[:,None]*(line-x)
        ankle = offset(7+h)
        knee = offset(4+h)
        z = R[:,7+h]
        turn = blend_rotation(z[0][None].repeat(len(idx),0),z[-1],u[:,None])
        place_leg(packet,root,U,h,ankle,blend_rotation(z,turn,w[:,None]*.66),knee)
        local[idx] = U
    return dict(packet,local_quaternion=make_quat(local))

