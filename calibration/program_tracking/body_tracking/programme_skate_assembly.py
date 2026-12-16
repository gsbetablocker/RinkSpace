"""Rigid programme skate, in the anatomical ankle frame (x across, y up, z forward)."""
import numpy as np

from .skate_binding import upper_topology
from .skate_template import SkateParameters, build_skate, _sole_bottom, _sole_half_width, profile_height


NEUTRAL_FOOT_BINDING = 'registered_material_nodes_and_neutral_smplx_foot_sections'


UPPER_MOTION_FIELDS = ('skate_upper_basis_local_m', 'skate_cavity_basis_local_m',
                       'skate_upper_coefficients', 'skate_upper_motion_source')


def upper_motion_fields(packet, exposures, *, length_ratio=1.):
    """Validate separately fitted upper/cavity modes on the native programme clock."""
    present = [key in packet for key in UPPER_MOTION_FIELDS]
    if not any(present):
        return {}
    if not all(present):
        raise ValueError('Skate upper motion requires both mode bases, native coefficients and a source')
    upper, cavity, coefficients, source = (np.asarray(packet[key]) for key in UPPER_MOTION_FIELDS)
    upper_ids = np.unique(packet['skate_mesh_faces'][packet['skate_mesh_parts'] == 'upper'])
    cavity_vertices = packet['skate_cavity_local_m'].shape[1]
    if (coefficients.ndim != 3 or coefficients.shape[:2] != (exposures, 2)
            or coefficients.shape[2] < 1 or source.shape != () or source.dtype.kind != 'U' or not str(source).strip()):
        raise ValueError('Invalid native skate upper coefficients or source')
    modes = coefficients.shape[2]
    if (upper.shape != (2, modes, len(upper_ids), 3) or cavity.shape != (2, modes, cavity_vertices, 3)
            or not all(v.dtype.kind in 'fiu' and np.isfinite(v).all() for v in (upper, cavity, coefficients))):
        raise ValueError('Saved skate mode bases do not match the upper/cavity topology')
    return dict(zip(UPPER_MOTION_FIELDS, (upper*length_ratio, cavity*length_ratio, coefficients, source)))


def deform_ankle_local(points, basis, coefficients):
    """Evaluate one foot's saved local displacement modes without moving the hardware."""
    return points + np.einsum('nk,kvj->nvj', coefficients, basis)


def unmounted_geometry(pars, rise, upper_profile=None):
    """Build the open leather and solid lower template in its metric shoe frame."""
    length = pars.sole_length_m
    base = build_skate(pars)
    fractions = np.unique(np.round(np.r_[[.22,.43,.5,.76,.9], base['upper_interface']['sole_top_stations'][:,0]/length],9))
    x = fractions * length
    floor = _sole_bottom(x,pars) + pars.sole_thickness_m
    h = np.interp(fractions,[0,.12,.28,.43,.50,.62,.76,.90,1],[.65,1,1,.93,.73,.50,.29,.21,.12])*rise
    w = _sole_half_width(x,pars)
    rings = np.stack([np.column_stack((x, w*side, floor+h*level)) for side,level in
                     [(-1,0),(1,0),(.97,.58),(.59,1),(-.59,1),(-.97,.58)]],1)
    cuff = int(np.argmin(abs(fractions-.43)))
    if upper_profile is not None:
        setback, collar_width = upper_profile
        # Profile the leather above the sole. The sole, blade, posts and mount
        # retain their geometry. The tongue and collar nodes follow the same rings.
        instep = np.interp(fractions, [0, .17, .36, .55, .72, 1.], [0, .12, 1., 1., .6, 0.])
        profile_height_m = np.interp(x + setback*instep, x, h)
        rings[:, :, 2] = floor[:, None] + (rings[:, :, 2] - floor[:, None]) * (profile_height_m/h)[:, None]
        level = (rings[:, :, 2] - floor[:, None]) / rise
        upper_level = np.clip((level - .38) / .45, 0, 1)
        rings[:, :, 1] *= 1. + (collar_width - 1.) * upper_level
    tongue = rings[[cuff,cuff,cuff+2,cuff+2],[4,3,3,4]].copy()
    upper = np.vstack((rings.reshape(-1,3),tongue))
    faces,regions = upper_topology(len(x),cuff)
    verts = np.vstack((upper,base['vertices']))
    triangles = np.vstack((faces,base['faces']+len(upper))).astype(np.int32)
    parts = np.r_[np.repeat('upper',len(faces)),base['face_parts']]
    region = np.r_[regions,np.full(len(base['faces']),-1)]
    return base, fractions, x, h, cuff, upper, verts, triangles, parts, region


def assembly(original, dimensions, *, upper_profile=None, preserve_material=False):
    """Bind a common pair of lasts and mounted steels to the existing ankle centres."""
    length, width, rise, front_gap, back_extension, front_extension = dimensions
    pars = SkateParameters(sole_length_m=length, sole_width_m=width, front_mount_height_m=front_gap,
                           rear_mount_height_m=front_gap, heel_block_height_m=.016, render_step_m=.009)
    base, fractions, x, h, cuff, upper, verts, triangles, parts, region = unmounted_geometry(
        pars, rise, upper_profile)
    materials=[]; meshes=[]; shells=[]
    for side in range(2):
        old=original['mount_local_m'][side]
        old_shell=original['boot_shell_local_m'][side]
        rear=old[2,2]-.010
        z0,rear_tip,front_tip=old[4,1],rear-back_extension,rear+length+front_extension
        template_end=length-pars.runner_front_inset_m
        tip=template_end+pars.toe_head_length_m
        if preserve_material:
            rear, rear_tip, front_tip = old[[2, 3, 5], 2]
            centre = pars.rocker_center_fraction * length
            template_stations = [-pars.runner_rear_extension_m, 0., centre, length, tip]
            material_stations = old[[3, 2, 4, 1, 5], 2]
            if np.any(np.diff(material_stations) <= 0):
                raise ValueError('Skate material must run in order from tail to toe pick')
        def bind(points):
            xx,yy,zz=np.asarray(points).T
            # Piecewise registration keeps both outsole extremities and the filmed steel ends fixed.
            z=np.interp(xx,[-pars.runner_rear_extension_m,0,length,tip],[rear_tip,rear,rear+length,front_tip])
            if preserve_material:
                z = np.interp(xx, template_stations, material_stations)
            center=old[4,0]
            scale=np.interp(xx/length,[0,.09,.72,.89,1],[.51,.91,1,.94,.48])
            ringcenter=np.interp(xx/length,[0,.34,.72,1],
                       [old_shell[[0,7],0].mean(),old_shell[[3,10],0].mean(),center,center])
            anatomy=original.get('anatomical_skate_sections')
            foot_drop = 0.
            if anatomy is not None:
                profile=anatomy[side]
                low,high,bottom=[np.interp(z,profile[:,0],profile[:,i]) for i in (1,2,3)]
                raw_half=_sole_half_width(np.clip(xx,0,length),pars)
                required=.5*(high-low)
                adjusted=np.maximum(raw_half*scale,required+.002)
                weight=np.clip((zz-.018)/.020,0,1)
                scale=scale*(1-weight)+weight*adjusted/raw_half
                ringcenter=np.clip(ringcenter,high-adjusted,low+adjusted)
                # Seat the outsole beneath the standing foot. Apply the adjustment continuously
                # through each post, plate and upper so no assembly interface separates.
                floor_at=_sole_bottom(np.clip(xx,0,length),pars)+pars.sole_thickness_m
                foot_drop = np.minimum(0,bottom-(z0+floor_at))
                if not preserve_material:
                    zz = zz + foot_drop * np.clip(zz/np.maximum(.025,floor_at),0,1)
            # Above the outsole, the collar follows the ankle rather than the blade's lateral centre.
            ankle_center=old_shell[[4,5,11,12],0].mean()
            centerline=center+(ringcenter-center)*np.clip(zz/.055,0,1)
            centerline+=(ankle_center-ringcenter)*np.clip((zz-.075)/max(rise,.035),0,1)
            # Preserve the three-station rocker relief and its central support height.
            actual=np.interp(z,[rear_tip,old[4,2],front_tip],old[3:,1]-z0)
            ref=profile_height(np.clip(xx,-pars.runner_rear_extension_m,template_end),pars)
            warp=(actual-ref)*np.clip(1-zz/(front_gap+.003),0,1)
            if preserve_material:
                ref += .025/.024*np.maximum(0., xx-template_end)
                floor_at = _sole_bottom(np.clip(xx,0,length),pars)
                steel_weight = np.clip((floor_at-zz) / np.maximum(floor_at-ref-pars.blade_web_height_m,.005),0,1)
                sole_at = np.interp(xx, [0., length], old[[2, 1], 1])
                board_at = floor_at - np.interp(xx, [0., length], [pars.heel_block_height_m, 0.])
                foot_taper = np.sin(np.pi*np.clip(xx/length,0.,1.))
                warp = (actual-ref)*steel_weight + (sole_at-z0-board_at+foot_taper*foot_drop)*(1-steel_weight)
                # Place the tongue and the ankle opening about the registered ankle.
                cuff_height=z0+_sole_bottom(cuff_x,pars)+pars.sole_thickness_m+h[cuff]
                warp += (old[0,1]-cuff_height) * np.clip((zz-floor_at)/(h[cuff]+pars.sole_thickness_m),0,1)
            return np.column_stack((centerline+yy*scale,z0+zz+warp,z))
        cuff_x = x[cuff]
        mesh=bind(verts)
        socket = original.get('upper_socket_delta_m')
        if socket is not None:
            shift = np.asarray(socket[side])
            if shift.shape != (len(x),6,2):
                raise ValueError('The boot lining and its ring stations disagree')
            mesh[:len(x)*6,:2] += shift.reshape(-1,2)
            mesh[len(x)*6:len(x)*6+4,:2] += shift[[cuff,cuff,cuff+2,cuff+2],[4,3,3,4]]
        # The steel is a straight, constant-gauge web in its transverse direction.
        # The last's toe taper and instep offset belong to the boot, not to the runner.
        for part in np.unique(base['face_parts']):
            is_steel=part in ('steel_runner','toe_pick_head')
            if not (is_steel or part.endswith('_post')):continue
            ids=np.unique(base['faces'][base['face_parts']==part])+len(upper)
            bx,by,bz=verts[ids].T
            web=profile_height(np.clip(bx,-pars.runner_rear_extension_m,template_end),pars)+pars.blade_web_height_m
            blend=np.zeros_like(bz) if is_steel else np.clip((bz-web-.001)/(front_gap-pars.plate_thickness_m-web-.001),0,1)
            rail_x = np.interp(mesh[ids,2],old[3:,2],old[3:,0]) if preserve_material else old[4,0]
            mesh[ids,0]=(1-blend)*(rail_x+by)+blend*mesh[ids,0]

        # The full mesh is authoritative. The fourteen-point proxy remains available to existing diagnostics.
        inds=[(0,0),(-1,0),(-1,3),(np.argmin(abs(fractions-.62)),3),(cuff,3),(1,3),(0,3)]
        shell=np.vstack([[mesh[(i%len(x))*6+j] for i,j in inds],
                         [mesh[(i%len(x))*6+{0:1,3:4}[j]] for i,j in inds]])
        shell=shell[np.r_[np.arange(7)+7,np.arange(7)]] if shell[0,0]>shell[7,0] else shell
        # Keep each legacy side in its proper lateral order even on the upper rim.
        for k in range(7):
            if shell[k,0]>shell[k+7,0]:shell[[k,k+7]]=shell[[k+7,k]]
        mount=old.copy()
        rim=np.flatnonzero((fractions>=.12)&(fractions<=.43))
        mount[0]=mesh[(rim[:,None]*6+np.array([3,4])).ravel()].mean(0)
        mount[1]=mesh[(len(x)-1)*6+np.array([0,1])].mean(0)
        mount[2]=mesh[[0,1]].mean(0)
        # Source heel reads are at the underside of the heel block and toe reads at the outsole.
        mount[2,1]-=pars.sole_thickness_m+pars.heel_block_height_m
        mount[1,1]-=pars.sole_thickness_m
        mount[3,2]=rear_tip;mount[5,2]=front_tip
        meshes.append(mesh);materials.append(old if preserve_material else mount);shells.append(shell)
    return dict(mount_local_m=np.stack(materials),boot_shell_local_m=np.stack(shells),
                skate_mesh_local_m=np.stack(meshes).astype('float32'),skate_mesh_faces=triangles,
                skate_mesh_parts=parts,skate_mesh_regions=region,skate_upper_rings=len(x),
                skate_dimensions_m=np.asarray(dimensions))


def _neutral_foot_sections(packet, shell):
    from .body_prior import SMPLX_MODEL

    with np.load(SMPLX_MODEL, allow_pickle=False) as body:
        shaped = body['v_template'] + body['shapedirs'][:, :, :10] @ packet['betas']
        neutral_joints = body['J_regressor'] @ shaped
        owners = body['weights'].argmax(1)
    predicted = neutral_joints[1:] - neutral_joints[0]
    actual = packet['rest'][1:] - packet['rest'][0]
    scale = float(np.sum(predicted*actual) / np.sum(predicted*predicted))
    if scale <= 0 or np.max(np.abs(actual - scale*predicted)) > .002:
        raise ValueError('The saved rest joints do not match the fitted neutral foot surface')
    profiles, tops = [], []
    for side in range(2):
        foot = (shaped[np.isin(owners, [7+side, 10+side])] - neutral_joints[7+side])*scale
        foot = foot[foot[:, 1] < -.025*scale]
        rear, front = shell[side, [0, 1], 2]
        axis = np.linspace(min(rear, foot[:, 2].min()), max(front, foot[:, 2].max()), 29)
        centres = np.abs(axis[:, None] - foot[:, 2])
        floor_width = np.sort(centres, axis=1)[:, 7]
        section, top = [], []
        for z, distances, width in zip(axis, centres, floor_width, strict=True):
            sample = foot[distances <= max(.012, width)]
            low, high = np.quantile(sample, [.02, .98], axis=0)
            section.append((z, low[0], high[0], low[1]-.003))
            top.append(float(sample[:, 1].max()))
        profiles.append(section)
        tops.append(top)
    return np.asarray(profiles), np.asarray(tops)


def _contain_foot_ends(packet, sections, tops):
    """Shape only the leather around the fitted heel and forefoot end."""
    count = int(packet['skate_upper_rings'])
    verts = np.array(packet['skate_mesh_local_m'], copy=True)
    rings = verts[:, :6*count].reshape(2, count, 6, 3)
    for side, (ring, profile, top) in enumerate(zip(rings, sections, tops, strict=True)):
        heel, toe = packet['mount_local_m'][side, [2, 1], 2]
        length = toe-heel
        centre = ring[:, :2].mean(1)
        fraction = (centre[:, 2]-heel)/length
        rear = np.clip((.19-fraction)/.19,0,1)
        front = np.clip((fraction-.78)/.22,0,1)
        # Leave lower leather rim, outsole and runner at their existing places.
        # The rounded cap above the sole can extend around the shaped foot.
        height = ring[:, 2:, 1]-centre[:, 1,None]
        cap = np.clip(height/.011,0,1)
        extra_rear = max(0., heel-profile[0, 0]+.005)
        extra_front = max(0., profile[-1, 0]-toe+.005)
        extension = -rear*extra_rear+front*extra_front
        ring[:, 2:, 2] += cap*extension[:,None]
        required_top = np.interp(np.clip(centre[:,2]+extension,profile[0,0],profile[-1,0]), profile[:,0],top)+.005
        above = np.maximum(0., required_top-ring[:,2:,1].max(1)) * (rear+front)
        ring[:,2:,1] += above[:,None]*cap
    return verts


def _material_surfaces(assembly):
    """Derive both running edges and the inner upper wall from the mounted mesh."""
    vertices = assembly['skate_mesh_local_m']
    faces = assembly['skate_mesh_faces']
    parts = assembly['skate_mesh_parts']
    count = int(assembly['skate_upper_rings'])
    runner_ids = np.unique(faces[parts == 'steel_runner'])
    if (len(runner_ids)-2) % 7 or count < 3:
        raise ValueError('Unsupported common skate topology')
    # The common lower template numbers seven vertices along each blade
    # cross-section, followed by the two centres of its end caps.
    sections = vertices[:, runner_ids[:-2]].reshape(2, -1, 7, 3)
    if not np.all(sections[..., 2] == sections[..., :1, 2]) or not np.all(np.diff(sections[:, :, 0, 2]) > 0):
        raise ValueError('Wrong registered direction or cross-section order for steel')
    edges = sections[:, :, [0, 4]].swapaxes(1, 2).copy()

    top = 6*count
    upper = vertices[:, :top+4].astype(float, copy=True)
    rings = upper[:, :top].reshape(2, count, 6, 3)
    points = rings[..., :2].copy()
    edge = np.roll(points, -1, axis=2) - points
    inward = np.stack((-edge[..., 1], edge[..., 0]), axis=-1)
    inward /= np.linalg.norm(inward, axis=-1, keepdims=True)
    # As in SkateBinding, inset each side in the per-station transverse plane.
    # This gives the lining a constant engineering thickness on every face.
    wall = .003
    normals = np.stack((np.roll(inward, 1, axis=2), inward), axis=-2)
    offsets = np.full((*points.shape[:-1], 2, 1), wall)
    rings[..., :2] = points + np.linalg.solve(normals, offsets)[..., 0]
    rings[:, 0, :, 2] += wall
    rings[:, -1, :, 2] -= wall
    upper[:, top:, 1] -= wall
    cavity_faces = faces[parts == 'upper'][:, ::-1].copy()
    return dict(skate_cavity_local_m=upper.astype(vertices.dtype), skate_cavity_faces=cavity_faces,
                skate_edge_local_m=edges)


def complete_equipment(packet):
    """Return a copy with shared-topology shoes while retaining its six registered material nodes.

    Existing complete assemblies are kept. New assemblies use the metric lower-skate
    template and the open-collar upper topology shared with the Okada reader. Their
    widths use this athlete's fitted neutral foot surface and existing leather shell.
    The collar is the physical boot opening for every clothing coverage level.
    The extra vertices are engineering geometry attached in the same ankle frame.
    """
    from .programme_world_player import equipment

    required = {'skate_mesh_local_m', 'skate_mesh_faces', 'skate_mesh_parts',
                'skate_mesh_regions', 'skate_upper_rings'}
    supplied = required.intersection(packet)
    revised_upper = False
    if supplied:
        if supplied != required:
            raise ValueError('Incomplete saved skate assembly')
        complete = dict(packet)
        if (str(packet.get('skate_mesh_binding','')) == NEUTRAL_FOOT_BINDING
                and 'skate_upper_foot_fit' not in packet and not any(key in packet for key in UPPER_MOTION_FIELDS)):
            sections, tops = _neutral_foot_sections(packet,equipment(packet)[:, :14])
            complete['skate_mesh_local_m'] = _contain_foot_ends(complete, sections, tops)
            complete['skate_upper_foot_fit'] = 'leather_caps_fit_neutral_foot_ends'
            revised_upper = True
    else:
        mount = np.asarray(packet['mount_local_m'])
        shell = equipment(packet)[:, :14]
        sections, tops = _neutral_foot_sections(packet, shell)
        _, toe, heel, tail, mid, pick = mount.mean(0)
        length = toe[2]-heel[2]
        width = np.ptp(shell[:, :, 0],axis=1).mean()
        rise = float((mount[:, 0, 1]-mount[:, 1, 1]).mean())
        gap = float((toe[1]+heel[1])*.5-mid[1])
        dimensions = (length, width, rise, gap, heel[2]-tail[2], pick[2]-toe[2])
        fitted = assembly(dict(packet, boot_shell_local_m=shell, anatomical_skate_sections=sections),
                          dimensions, preserve_material=True)
        np.testing.assert_array_equal(fitted.pop('mount_local_m'), mount)
        # Keep the earlier fourteen vertices used by the legacy overlay.
        fitted.pop('boot_shell_local_m')
        complete = dict(packet, **fitted, anatomical_skate_sections=sections,
                        skate_mesh_binding=NEUTRAL_FOOT_BINDING)
        complete['skate_mesh_local_m'] = _contain_foot_ends(complete, sections, tops)
        complete['skate_upper_foot_fit'] = 'leather_caps_fit_neutral_foot_ends'
    surfaces = ('skate_cavity_local_m', 'skate_cavity_faces', 'skate_edge_local_m')
    if revised_upper or not all(key in complete for key in surfaces):
        surface_data = _material_surfaces(complete)
        if revised_upper:
            complete['skate_cavity_local_m'] = surface_data['skate_cavity_local_m']
        for key, value in surface_data.items():
            complete.setdefault(key, value)
    complete['skate_upper_binding'] = ('saved_coefficients' if any(key in complete for key in UPPER_MOTION_FIELDS)
                                       else 'rigid_registered_ankle')
    return complete


def _inward_cavity_from_shoe_frame(rings_b: np.ndarray, tongue_b: np.ndarray, wall: float = 0.003) -> np.ndarray:
    """Inset upper leather rings and tongue by `wall` metres in canonical shoe frame B (X forward, Y left, Z up)."""
    rings = rings_b.astype(np.float64, copy=True)
    tongue = tongue_b.astype(np.float64, copy=True)
    yz = rings[..., 1:].copy()
    center = yz.mean(axis=-2, keepdims=True)
    edge = np.roll(yz, -1, axis=-2) - yz
    inward = np.stack((-edge[..., 1], edge[..., 0]), axis=-1)
    inward /= np.linalg.norm(inward, axis=-1, keepdims=True).clip(1e-8)
    flip = (inward * (yz - center)).sum(axis=-1, keepdims=True) > 0.0
    inward = np.where(flip, -inward, inward)
    normals = np.stack((np.roll(inward, 1, axis=-2), inward), axis=-2)
    offsets = np.full((*yz.shape[:-1], 2, 1), wall)
    rings[..., 1:] = yz + np.linalg.solve(normals, offsets)[..., 0]
    rings[..., 0, :, 0] += wall
    rings[..., -1, :, 0] -= wall
    tongue[..., 2] -= wall
    return np.concatenate((rings.reshape(*rings.shape[:-3], -1, 3), tongue), axis=-2)


def align_and_contain_posed_footwear(
    packet: dict,
    *,
    t_fb: np.ndarray | None = None,
    margin_m: float = 0.0022,
    toe_limit_deg: float = 2.0,
) -> tuple[dict, dict]:
    """Align ankle-local skate geometry with the anatomical foot frame T_FB without altering world
    skate/blade trajectories or joint positions, settle internal toe hinges, mold upper/welt clearance,
    and attach 2-DOF shin-driven upper collar flex modes.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    from .body_prior import SMPLX_MODEL
    from .coupled_body_skate_fit import edge_chart_from_quat_controls
    from .programme_world_motion import evaluate_fk, make_quat, quat_matrices
    from .skate_binding import NEW_B_TO_OLD

    pkt = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in packet.items()}
    betas = np.asarray(pkt["betas"], dtype=np.float64)
    rest = np.asarray(pkt["rest"], dtype=np.float64)
    n_rings = int(pkt["skate_upper_rings"])
    faces = np.asarray(pkt["skate_mesh_faces"], dtype=np.int32)
    parts = np.asarray(pkt["skate_mesh_parts"])
    upper_faces = faces[parts == "upper"]
    upper_ids = np.unique(upper_faces)

    with np.load(SMPLX_MODEL, allow_pickle=False) as sm:
        v_shaped_np = sm["v_template"].astype(np.float64) + sm["shapedirs"][:, :, :10].astype(np.float64) @ betas
        nj_np = sm["J_regressor"].astype(np.float64) @ v_shaped_np
        owners = sm["weights"].argmax(1)
        sm_weights_np = sm["weights"].astype(np.float32)
        sm_posedirs_np = sm["posedirs"].astype(np.float32).reshape(-1, 486)

    pred, act = nj_np[1:22] - nj_np[0], rest[1:22] - rest[0]
    scale = float(np.sum(pred * act) / np.sum(pred * pred))

    if t_fb is not None:
        r_fb = np.asarray(t_fb, dtype=np.float64)[:, :3, :3]
    else:
        r_fb_list = []
        for s in (0, 1):
            foot = (v_shaped_np[np.isin(owners, [7 + s, 10 + s])] - nj_np[7 + s]) * scale
            sole = foot[foot[:, 1] < -0.020 * scale]
            heel = sole[sole[:, 2] <= np.quantile(sole[:, 2], 0.18)].mean(0)
            ball = sole[sole[:, 2] >= np.quantile(sole[:, 2], 0.75)].mean(0)
            fwd = ball - heel
            fwd[1] = 0.0
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 1.0, 0.0])
            r_fb_list.append(np.stack((fwd, np.cross(up, fwd), up), axis=1))
        r_fb = np.stack(r_fb_list, axis=0)

    mesh_cur = np.asarray(pkt["skate_mesh_local_m"], dtype=np.float64)
    rings_cur = mesh_cur[:, : 6 * n_rings].reshape(2, n_rings, 6, 3)
    # Detect whether skate_mesh_local_m is un-rotated in level shoe axes (ptp(z) == 0 per ring)
    in_level_shoe_axes = float(np.ptp(rings_cur[:, :, :, 2], axis=2).max()) < 5e-4

    loc = quat_matrices(pkt["local_quaternion"])
    pelvis = np.asarray(pkt["pelvis_world_m"], dtype=np.float64)
    j_before, r_before, gear_before, _ = evaluate_fk(pelvis, loc, pkt, pkt["mount_local_m"])
    lower_non_sole_ids = np.unique(faces[~np.isin(parts, ["upper", "outsole", "heel_block"])])
    steel_w_before = j_before[:, [7, 8], None] + np.einsum("nfij,fkj->nfki", r_before[:, [7, 8]], mesh_cur[:, lower_non_sole_ids])

    applied_tfb = False
    if in_level_shoe_axes:
        d_r = np.stack([(r_fb[s] @ NEW_B_TO_OLD.T).T for s in (0, 1)], axis=0)
        for s in (0, 1):
            loc[:, 7 + s] = loc[:, 7 + s] @ d_r[s]
        if "body_rotation_controls" in pkt:
            b_rc = np.asarray(pkt["body_rotation_controls"], dtype=np.float64).copy()
            for s in (0, 1):
                b_rc[:, 7 + s] = b_rc[:, 7 + s] @ d_r[s]
            pkt["body_rotation_controls"] = b_rc
            if "body_edge_reference_quaternion" in pkt:
                q_rc = Rotation.from_matrix(b_rc.reshape(-1, 3, 3)).as_quat().reshape(*b_rc.shape[:-2], 4)
                pkt["body_edge_reference_quaternion"] = edge_chart_from_quat_controls(q_rc)

        mesh_cur = np.einsum("fkj,fjm->fkm", mesh_cur, d_r)
        for key in ("skate_cavity_local_m", "mount_local_m", "boot_shell_local_m", "blade_pts_local_m"):
            if key in pkt:
                orig_dtype = pkt[key].dtype
                pkt[key] = np.einsum("fkj,fjm->fkm", np.asarray(pkt[key], dtype=np.float64), d_r).astype(orig_dtype)
        if "skate_edge_local_m" in pkt:
            orig_dtype = pkt["skate_edge_local_m"].dtype
            pkt["skate_edge_local_m"] = np.einsum(
                "fekj,fjm->fekm", np.asarray(pkt["skate_edge_local_m"], dtype=np.float64), d_r
            ).astype(orig_dtype)
        if "relative_mass_per_skate" in pkt and "mass_ids" in pkt and np.array_equal(pkt["mass_ids"][-2:], [7, 8]):
            pkt["mass_offsets"] = np.asarray(pkt["mass_offsets"], dtype=np.float64).copy()
            pkt["mass_offsets"][-2:] = np.einsum("fj,fjm->fm", pkt["mass_offsets"][-2:], d_r)
            if "mass_inertia" in pkt:
                pkt["mass_inertia"] = np.asarray(pkt["mass_inertia"], dtype=np.float64).copy()
                pkt["mass_inertia"][-2:] = np.einsum("fji,fjk,fkm->fim", d_r, pkt["mass_inertia"][-2:], d_r)
        applied_tfb = True

    # Settle invisible internal toe rotations inside stiff toe box
    lim_rad = float(np.deg2rad(toe_limit_deg))
    for s in (0, 1):
        toe_rv = Rotation.from_matrix(loc[:, 10 + s]).as_rotvec()
        toe_rv = gaussian_filter1d(toe_rv, 1.6, axis=0, mode="nearest")
        sz = np.maximum(np.linalg.norm(toe_rv, axis=1, keepdims=True), 1e-10)
        loc[:, 10 + s] = Rotation.from_rotvec(toe_rv * (lim_rad * np.tanh(sz / lim_rad) / sz)).as_matrix()

    pkt["local_quaternion"] = make_quat(loc)
    if "anat_foot_local_m" in pkt:
        anat_fl = np.zeros((2, 3, 3), dtype=np.float64)
        for s in (0, 1):
            ft = (v_shaped_np[np.isin(owners, [7 + s, 10 + s])] - nj_np[7 + s]) * scale
            tf = ft[ft[:, 2] >= np.quantile(ft[:, 2], 0.92)]
            hb = ft[ft[:, 2] <= np.quantile(ft[:, 2], 0.08)]
            ms = -1.0 if s == 0 else 1.0
            mv_s = tf[:, 0] * ms
            anat_fl[s, 0] = tf.mean(0)
            anat_fl[s, 1] = tf[mv_s >= np.median(mv_s)].mean(0)
            anat_fl[s, 2] = hb.mean(0)
        pkt["anat_foot_local_m"] = anat_fl

    j_new, r_new, gear_after, _ = evaluate_fk(pelvis, loc, pkt, pkt["mount_local_m"])

    # Detect open collar mouth topology
    closed_top = [
        i for i in range(n_rings - 1)
        if np.any(np.all(np.isin(upper_faces, [i * 6 + 3, i * 6 + 4, (i + 1) * 6 + 3, (i + 1) * 6 + 4]), axis=1))
    ]
    collar_end_i = min(closed_top) if closed_top else max(1, int(round(0.45 * n_rings)))

    import torch
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    shaped_t = torch.as_tensor(rest[0] + (v_shaped_np - nj_np[0]) * scale, dtype=torch.float32, device=dev)
    posedirs_t = torch.as_tensor(sm_posedirs_np * scale, dtype=torch.float32, device=dev)
    weights_t = torch.as_tensor(sm_weights_np, dtype=torch.float32, device=dev)
    rest_t = torch.as_tensor(rest, dtype=torch.float32, device=dev)

    n_frames = len(pelvis)
    upper_basis = np.zeros((2, 2, len(upper_ids), 3), dtype=np.float32)
    cavity_new = np.zeros((2, len(upper_ids), 3), dtype=np.float32)
    cavity_basis = np.zeros((2, 2, len(upper_ids), 3), dtype=np.float32)
    upper_coeffs = np.zeros((n_frames, 2, 2), dtype=np.float32)
    mesh_final = mesh_cur.copy()
    shell_final = np.asarray(pkt["boot_shell_local_m"], dtype=np.float64).copy()

    outsole_ids = np.unique(faces[parts == "outsole"])
    heel_ids = np.unique(faces[parts == "heel_block"])
    report_sides = {}

    for s, sname in enumerate(("left", "right")):
        mesh_b = mesh_cur[s] @ r_fb[s]
        rings_b = mesh_b[: 6 * n_rings].reshape(n_rings, 6, 3).copy()
        tongue_b = mesh_b[6 * n_rings : 6 * n_rings + 4].copy()
        rx_orig = rings_b[:, 0, 0].copy()
        sole_len = float(rx_orig[-1] - rx_orig[0])
        cuff_z = float(rings_b[: collar_end_i + 2, :, 2].max())

        if float(np.ptp(rings_b[:, :, 0], axis=1).max()) > 2e-3:
            raise ValueError(f"Boot rings are not planar in T_FB shoe frame for {sname} foot")

        neutral_rel_ank = (v_shaped_np - nj_np[7 + s]) * scale
        cand_vids = np.flatnonzero(np.isin(owners, [4 + s, 7 + s, 10 + s]) & (neutral_rel_ank[:, 1] < 0.075))
        neutral_y = neutral_rel_ank[cand_vids, 1]

        v_b_all = np.empty((n_frames, len(cand_vids), 3), dtype=np.float32)
        w_sub = weights_t[cand_vids]
        sh_sub = shaped_t[cand_vids]
        pd_sub = posedirs_t.view(-1, 3, 486)[cand_vids].reshape(-1, 486)
        for a in range(0, n_frames, 256):
            b_end = min(a + 256, n_frames)
            with torch.no_grad():
                feat = (
                    torch.as_tensor(loc[a:b_end, 1:], dtype=torch.float32, device=dev) - torch.eye(3, device=dev)
                ).reshape(b_end - a, 486)
                v = sh_sub[None] + (feat @ pd_sub.T).view(b_end - a, len(cand_vids), 3)
                rt = torch.as_tensor(r_new[a:b_end], dtype=torch.float32, device=dev)
                jt = torch.as_tensor(j_new[a:b_end], dtype=torch.float32, device=dev)
                tt = jt - (rt @ rest_t[:, :, None]).squeeze(-1)
                sr = torch.einsum("vj,njab->nvab", w_sub, rt)
                st = torch.einsum("vj,nja->nva", w_sub, tt)
                vw = ((sr @ v[..., None]).squeeze(-1) + st).cpu().numpy()
            v_ank = np.einsum("nvi,nij->nvj", vw - j_new[a:b_end, None, 7 + s], r_new[a:b_end, 7 + s])
            v_b_all[a:b_end] = (v_ank @ r_fb[s]).astype(np.float32)

        # 2-DOF shin-tilt collar flex coefficients in shoe frame B
        shin_neutral_b = (rest[4 + s] - rest[7 + s]) @ r_fb[s]
        shin_neutral_b /= np.linalg.norm(shin_neutral_b)
        shin_ank = np.einsum("ni,nij->nj", j_new[:, 4 + s] - j_new[:, 7 + s], r_new[:, 7 + s])
        shin_b = shin_ank @ r_fb[s]
        shin_b /= np.linalg.norm(shin_b, axis=-1, keepdims=True).clip(1e-8)
        d_slope = np.clip(
            shin_b[:, :2] / np.maximum(shin_b[:, 2:3], 0.35) - shin_neutral_b[:2] / shin_neutral_b[2],
            -0.65,
            0.65,
        )
        upper_coeffs[:, s, :] = d_slope.astype(np.float32)

        x_collar = float(rx_orig[collar_end_i])
        x_taper_start = x_collar - 0.04 * sole_len
        x_taper_end = min(float(rx_orig[-1]), x_collar + 0.42 * sole_len)
        x_taper_end_y = min(float(rx_orig[-1]), x_collar + 0.48 * sole_len)

        def _cuff_flex_hx(x_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
            # Match SMPL-X ankle-to-shin LBS blend weight w_shin(Z) inside the upper collar (Z > 0)
            lon_w = np.clip((x_taper_end - x_arr) / max(x_taper_end - x_taper_start, 1e-3), 0.0, 1.0)
            lon_w = lon_w * lon_w * (3.0 - 2.0 * lon_w)
            return 0.30 * np.maximum(0.0, z_arr) * lon_w

        def _cuff_flex_hy(x_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
            lon_w = np.clip((x_taper_end_y - x_arr) / max(x_taper_end_y - x_taper_start, 1e-3), 0.0, 1.0)
            lon_w = lon_w * lon_w * (3.0 - 2.0 * lon_w)
            return 0.28 * np.maximum(0.0, z_arr) * lon_w

        vx, vy, vz = v_b_all[:, :, 0], v_b_all[:, :, 1], v_b_all[:, :, 2]
        is_foot_v = np.isin(owners[cand_vids], [7 + s, 10 + s]) & (neutral_y < 0.018)
        in_boot = (neutral_y < 0.064)[None, :] & (vz < cuff_z - 0.0015)

        def _eval_deformed_rings(r_base: np.ndarray) -> np.ndarray:
            rb_flat = r_base.reshape(-1, 3)
            hx_r = _cuff_flex_hx(rb_flat[:, 0], rb_flat[:, 2])
            hy_r = _cuff_flex_hy(rb_flat[:, 0], rb_flat[:, 2])
            slots = np.arange(len(rb_flat))
            welt = (slots % 6 == 0) | (slots % 6 == 1)
            hx_r[welt] = 0.0
            hy_r[welt] = 0.0
            out_r = np.broadcast_to(rb_flat[None, :, :], (n_frames, len(rb_flat), 3)).copy()
            out_r[:, :, 0] += d_slope[:, 0:1] * hx_r[None, :]
            out_r[:, :, 1] += d_slope[:, 1:2] * hy_r[None, :]
            return out_r.reshape(n_frames, n_rings, 6, 3)

        # 1) Curved rear heel/Achilles counter above outsole rim (j=2..5)
        rings_def0 = _eval_deformed_rings(rings_b)
        rx0_def = rings_def0[:, 0, 2:, 0].mean(axis=1)[:, None]
        need_rear = float(np.where(in_boot, rx0_def - vx, 0.0).max()) + margin_m
        if need_rear > 0.0:
            x_rear_span = rx_orig[0] + 0.30 * sole_len
            rear_w = np.clip((x_rear_span - rx_orig) / max(x_rear_span - rx_orig[0], 1e-3), 0.0, 1.0) ** 1.5
            behind_mask = in_boot & (vx < rx0_def + 0.002)
            min_behind_z = float(vz[behind_mask].min()) if np.any(behind_mask) else 0.0
            floor_z0 = float(rings_b[0, :2, 2].mean())
            z_mid = float(rings_b[0, [2, 5], 2].mean())
            lever = max(0.55, (min_behind_z - floor_z0) / max(z_mid - floor_z0, 0.01))
            dx_rear_cap = min(need_rear / lever, 0.018)
            for i_r in range(n_rings):
                rings_b[i_r, 2:, 0] -= rear_w[i_r] * dx_rear_cap

        # 2) Front tongue/collar mouth flare (+X on top lip j=3,4 at collar_end_i..+2) so anterior shin exits
        # cleanly through open mouth 0..collar_end_i instead of hitting closed vamp roof j=3!
        rings_def1 = _eval_deformed_rings(rings_b)
        rx_col_top = rings_def1[:, collar_end_i, [3, 4], 0].mean(axis=1)[:, None]
        shin_upper_mask = in_boot & (~is_foot_v[None, :]) & (vz > 0.012)
        dx_tongue_flare = 0.0
        if np.any(shin_upper_mask):
            need_front_mouth = float(np.where(shin_upper_mask, vx - rx_col_top, 0.0).max()) + margin_m + 0.0015
            if need_front_mouth > 0.0:
                dx_tongue_flare = min(need_front_mouth, 0.022)
                for i_r in range(max(1, collar_end_i - 1), min(n_rings - 1, collar_end_i + 3)):
                    dist_c = abs(i_r - collar_end_i)
                    w_tf = 1.0 if dist_c == 0 else (0.65 if dist_c == 1 else 0.28)
                    # Keep monotonically ordered in X before ring i_r+1
                    rings_b[i_r, [3, 4], 0] += w_tf * dx_tongue_flare
                    rings_b[i_r, [2, 5], 0] += 0.35 * w_tf * dx_tongue_flare

        # 3) Iterative exact deformed-ring fit:
        # - Lower sidewall/sole welt widening (dy_neg, dy_pos)
        # - Open-collar rim flaring (drim_neg on v4, drim_pos on v3) around the round shin without raising collar Z!
        # - Closed forefoot/vamp roof height (dz_top) for foot/instep vertices (sleek low-profile vamp!)
        dy_neg = np.zeros(n_rings, dtype=np.float64)
        dy_pos = np.zeros(n_rings, dtype=np.float64)
        drim_neg = np.zeros(n_rings, dtype=np.float64)
        drim_pos = np.zeros(n_rings, dtype=np.float64)
        dz_top = np.zeros(n_rings, dtype=np.float64)

        for _ in range(6):
            r_def = _eval_deformed_rings(rings_b)  # (N, R, 6, 3)
            yz_d = r_def[:, :, :, 1:]
            c_yz = yz_d.mean(axis=2, keepdims=True)
            ed = np.roll(yz_d, -1, axis=2) - yz_d
            nm = np.stack([ed[..., 1], -ed[..., 0]], axis=-1)
            nm /= np.linalg.norm(nm, axis=-1, keepdims=True).clip(1e-8)
            fl = (nm * (yz_d - c_yz)).sum(axis=-1, keepdims=True) < 0.0
            nm = np.where(fl, -nm, nm)
            of = (nm * yz_d).sum(axis=-1)

            rx_u = r_def[:, :, 2:, 0].mean(axis=2)  # strictly increasing (N, R)
            seg_idx = np.clip((vx[:, :, None] >= rx_u[:, None, :]).sum(axis=2) - 1, 0, n_rings - 2)
            n_grid = np.arange(n_frames)[:, None]
            rx_lo = rx_u[n_grid, seg_idx]
            rx_hi = rx_u[n_grid, seg_idx + 1]
            t_seg = np.clip((vx - rx_lo) / np.maximum(rx_hi - rx_lo, 1e-5), 0.0, 1.0)
            rx_collar_top_f = r_def[:, collar_end_i, [3, 4], 0].mean(axis=1)[:, None]

            in_b_cur = in_boot

            step_neg = np.zeros(n_rings, dtype=np.float64)
            step_pos = np.zeros(n_rings, dtype=np.float64)
            step_rim_neg = np.zeros(n_rings, dtype=np.float64)
            step_rim_pos = np.zeros(n_rings, dtype=np.float64)
            step_top = np.zeros(n_rings, dtype=np.float64)

            for j_e in (1, 2, 3, 4, 5):
                nm_lo = nm[n_grid, seg_idx, j_e]
                nm_hi = nm[n_grid, seg_idx + 1, j_e]
                of_lo = of[n_grid, seg_idx, j_e]
                of_hi = of[n_grid, seg_idx + 1, j_e]
                ny_e = (1.0 - t_seg) * nm_lo[..., 0] + t_seg * nm_hi[..., 0]
                nz_e = (1.0 - t_seg) * nm_lo[..., 1] + t_seg * nm_hi[..., 1]
                of_e = (1.0 - t_seg) * of_lo + t_seg * of_hi
                nn_e = np.hypot(ny_e, nz_e).clip(1e-8)
                pen = (vy * ny_e + vz * nz_e - of_e) / nn_e + margin_m
                active_e = in_b_cur & ((vx >= rx_collar_top_f) if j_e == 3 else True) & (pen > 0.0)
                if not np.any(active_e):
                    continue
                f_idx, v_idx = np.nonzero(active_e)
                pens = pen[f_idx, v_idx]
                s_i = seg_idx[f_idx, v_idx]
                t_v = t_seg[f_idx, v_idx]
                high_shin_flag = (~is_foot_v[v_idx]) & (vz[f_idx, v_idx] > 0.005)
                denom = np.maximum((1.0 - t_v) ** 2 + t_v ** 2, 0.5)
                w0 = (1.0 - t_v) / denom
                w1 = t_v / denom
                for endpoint, w_ep in ((0, w0), (1, w1)):
                    ring_ids = s_i + endpoint
                    req = pens * w_ep
                    in_collar_zone = (ring_ids <= collar_end_i + 1) & high_shin_flag
                    if j_e == 1:
                        if np.any(in_collar_zone):
                            np.maximum.at(step_rim_pos, ring_ids[in_collar_zone], req[in_collar_zone] * 1.15)
                        if np.any(~in_collar_zone):
                            np.maximum.at(step_pos, ring_ids[~in_collar_zone], req[~in_collar_zone])
                    elif j_e == 5:
                        if np.any(in_collar_zone):
                            np.maximum.at(step_rim_neg, ring_ids[in_collar_zone], req[in_collar_zone] * 1.15)
                        if np.any(~in_collar_zone):
                            np.maximum.at(step_neg, ring_ids[~in_collar_zone], req[~in_collar_zone])
                    elif j_e == 3:
                        np.maximum.at(step_top, ring_ids, req)
                    elif j_e == 2:
                        if np.any(in_collar_zone):
                            ny_col = np.maximum(ny_e[f_idx[in_collar_zone], v_idx[in_collar_zone]], 0.42)
                            np.maximum.at(step_rim_pos, ring_ids[in_collar_zone], req[in_collar_zone] / ny_col)
                        if np.any(~in_collar_zone):
                            rc = ~in_collar_zone
                            np.maximum.at(step_pos, ring_ids[rc], req[rc] * 0.55)
                            np.maximum.at(step_top, ring_ids[rc], req[rc] * 0.88)
                    elif j_e == 4:
                        if np.any(in_collar_zone):
                            ny_col = np.maximum(-ny_e[f_idx[in_collar_zone], v_idx[in_collar_zone]], 0.42)
                            np.maximum.at(step_rim_neg, ring_ids[in_collar_zone], req[in_collar_zone] / ny_col)
                        if np.any(~in_collar_zone):
                            rc = ~in_collar_zone
                            np.maximum.at(step_neg, ring_ids[rc], req[rc] * 0.55)
                            np.maximum.at(step_top, ring_ids[rc], req[rc] * 0.88)

            step_neg = np.maximum(step_neg, gaussian_filter1d(step_neg, 0.75, mode="nearest"))
            step_pos = np.maximum(step_pos, gaussian_filter1d(step_pos, 0.75, mode="nearest"))
            step_rim_neg = np.maximum(step_rim_neg, gaussian_filter1d(step_rim_neg, 0.75, mode="nearest"))
            step_rim_pos = np.maximum(step_rim_pos, gaussian_filter1d(step_rim_pos, 0.75, mode="nearest"))
            step_top = np.maximum(step_top, gaussian_filter1d(step_top, 0.75, mode="nearest"))
            if max(step_neg.max(), step_pos.max(), step_rim_neg.max(), step_rim_pos.max(), step_top.max()) < 1e-4:
                break

            rings_b[:, [0, 4, 5], 1] -= step_neg[:, None]
            rings_b[:, [1, 2, 3], 1] += step_pos[:, None]
            rings_b[:, 4, 1] -= step_rim_neg
            rings_b[:, 5, 1] -= 0.65 * step_rim_neg
            rings_b[:, 3, 1] += step_rim_pos
            rings_b[:, 2, 1] += 0.65 * step_rim_pos
            rings_b[:, [3, 4], 2] += step_top[:, None]
            rings_b[:, [2, 5], 2] += 0.65 * step_top[:, None]
            dy_neg += step_neg
            dy_pos += step_pos
            drim_neg += step_rim_neg
            drim_pos += step_rim_pos
            dz_top += step_top

        # Keep tongue flush with molded front collar/instep (including forward & lateral collar flare)
        t_yc = float(np.median(rings_b[:, :2, 1]))
        tx_min, tx_max = float(tongue_b[:, 0].min()), float(tongue_b[:, 0].max())
        for k_t in range(4):
            tx = float(tongue_b[k_t, 0])
            w_front_t = 1.0 - (tx - tx_min) / max(tx_max - tx_min, 1e-3) * 0.55
            tongue_b[k_t, 0] += w_front_t * dx_tongue_flare
            if tongue_b[k_t, 1] >= t_yc:
                tongue_b[k_t, 1] += float(np.interp(tx, rx_orig, dy_pos + drim_pos))
            else:
                tongue_b[k_t, 1] -= float(np.interp(tx, rx_orig, dy_neg + drim_neg))
            tongue_b[k_t, 2] += float(np.interp(tx, rx_orig, dz_top)) + 0.0015

        # Weld outsole and heel_block lateral edges seamlessly to molded leather welt (j=0,1), zero Z/X or steel change!
        for part_vids, w_scale in ((outsole_ids, 1.0), (heel_ids, 0.92)):
            if not len(part_vids):
                continue
            pv = mesh_b[part_vids].copy()
            ymid = float(np.median(pv[:, 1]))
            neg_m = pv[:, 1] < (ymid - 1e-3)
            pos_m = pv[:, 1] > (ymid + 1e-3)
            cen_m = ~(neg_m | pos_m)
            pv[neg_m, 1] -= w_scale * np.interp(pv[neg_m, 0], rx_orig, dy_neg)
            pv[pos_m, 1] += w_scale * np.interp(pv[pos_m, 0], rx_orig, dy_pos)
            pv[cen_m, 1] += 0.5 * w_scale * np.interp(pv[cen_m, 0], rx_orig, dy_pos - dy_neg)
            mesh_b[part_vids] = pv

        mesh_b[: 6 * n_rings] = rings_b.reshape(-1, 3)
        mesh_b[6 * n_rings : 6 * n_rings + 4] = tongue_b
        mesh_final[s] = mesh_b @ r_fb[s].T

        # Derive inward 3mm lining cavity in shoe frame B and transform to R_ank
        cav_b = _inward_cavity_from_shoe_frame(rings_b, tongue_b, wall=0.003)
        cavity_new[s] = (cav_b @ r_fb[s].T).astype(np.float32)

        # Build 2-DOF shin-flex upper & cavity displacement bases (zero on outsole welt j=0,1 and lower hardware)
        up_b = mesh_b[upper_ids]
        hx_up = _cuff_flex_hx(up_b[:, 0], up_b[:, 2])
        hy_up = _cuff_flex_hy(up_b[:, 0], up_b[:, 2])
        ring_v_slots = np.arange(len(upper_ids))
        welt_mask = (ring_v_slots < 6 * n_rings) & ((ring_v_slots % 6 == 0) | (ring_v_slots % 6 == 1))
        hx_up[welt_mask] = 0.0
        hy_up[welt_mask] = 0.0

        m0_up_b = np.column_stack([hx_up, np.zeros_like(hx_up), np.zeros_like(hx_up)])
        m1_up_b = np.column_stack([np.zeros_like(hy_up), hy_up, np.zeros_like(hy_up)])
        upper_basis[s, 0] = (m0_up_b @ r_fb[s].T).astype(np.float32)
        upper_basis[s, 1] = (m1_up_b @ r_fb[s].T).astype(np.float32)

        hx_cav = _cuff_flex_hx(cav_b[:, 0], cav_b[:, 2])
        hy_cav = _cuff_flex_hy(cav_b[:, 0], cav_b[:, 2])
        hx_cav[welt_mask] = 0.0
        hy_cav[welt_mask] = 0.0
        m0_cv_b = np.column_stack([hx_cav, np.zeros_like(hx_cav), np.zeros_like(hx_cav)])
        m1_cv_b = np.column_stack([np.zeros_like(hy_cav), hy_cav, np.zeros_like(hy_cav)])
        cavity_basis[s, 0] = (m0_cv_b @ r_fb[s].T).astype(np.float32)
        cavity_basis[s, 1] = (m1_cv_b @ r_fb[s].T).astype(np.float32)

        # Update 14-point legacy boot_shell_local_m proxy from molded rings
        frac_s = (rx_orig - rx_orig[0]) / max(sole_len, 1e-6)
        idx_instep = int(np.argmin(np.abs(frac_s - 0.62)))
        inds = [(0, 0), (-1, 0), (-1, 3), (idx_instep, 3), (collar_end_i, 3), (1, 3), (0, 3)]
        m_ank_s = mesh_final[s]
        sh_s = np.vstack([
            [m_ank_s[(i_s % n_rings) * 6 + j_s] for i_s, j_s in inds],
            [m_ank_s[(i_s % n_rings) * 6 + {0: 1, 3: 4}[j_s]] for i_s, j_s in inds],
        ])
        if sh_s[0, 0] > sh_s[7, 0]:
            sh_s = sh_s[np.r_[np.arange(7) + 7, np.arange(7)]]
        for k_sh in range(7):
            if sh_s[k_sh, 0] > sh_s[k_sh + 7, 0]:
                sh_s[[k_sh, k_sh + 7]] = sh_s[[k_sh + 7, k_sh]]
        shell_final[s] = sh_s

        # Final verification across all N frames on actual deformed rings!
        r_def_f = _eval_deformed_rings(rings_b)
        yz_f = r_def_f[:, :, :, 1:]
        c_f = yz_f.mean(axis=2, keepdims=True)
        ed_f = np.roll(yz_f, -1, axis=2) - yz_f
        nm_f = np.stack([ed_f[..., 1], -ed_f[..., 0]], axis=-1)
        nm_f /= np.linalg.norm(nm_f, axis=-1, keepdims=True).clip(1e-8)
        fl_f = (nm_f * (yz_f - c_f)).sum(axis=-1, keepdims=True) < 0.0
        nm_f = np.where(fl_f, -nm_f, nm_f)
        of_f = (nm_f * yz_f).sum(axis=-1)
        rx_u = r_def_f[:, :, 2:, 0].mean(axis=2)
        n_grid = np.arange(n_frames)[:, None]
        s_id = np.clip((vx[:, :, None] >= rx_u[:, None, :]).sum(axis=2) - 1, 0, n_rings - 2)
        rx_lo = rx_u[n_grid, s_id]
        rx_hi = rx_u[n_grid, s_id + 1]
        ts = np.clip((vx - rx_lo) / np.maximum(rx_hi - rx_lo, 1e-5), 0.0, 1.0)
        in_b_f = in_boot

        max_ex = np.full(n_frames, -100.0)
        max_ex = np.maximum(max_ex, np.where(in_b_f, (rx_u[:, 0:1] - vx) * 1000.0, -100.0).max(axis=1))
        max_ex = np.maximum(max_ex, np.where(in_b_f, (vx - rx_u[:, -1:]) * 1000.0, -100.0).max(axis=1))
        rx_col_f = r_def_f[:, collar_end_i, [3, 4], 0].mean(axis=1)[:, None]
        for j_e in range(6):
            nm_lo = nm_f[n_grid, s_id, j_e]
            nm_hi = nm_f[n_grid, s_id + 1, j_e]
            of_lo = of_f[n_grid, s_id, j_e]
            of_hi = of_f[n_grid, s_id + 1, j_e]
            ny_e = (1.0 - ts) * nm_lo[..., 0] + ts * nm_hi[..., 0]
            nz_e = (1.0 - ts) * nm_lo[..., 1] + ts * nm_hi[..., 1]
            of_e = (1.0 - ts) * of_lo + ts * of_hi
            nn_e = np.hypot(ny_e, nz_e).clip(1e-8)
            pen_mm = ((vy * ny_e + vz * nz_e - of_e) / nn_e) * 1000.0
            act = in_b_f & ((vx >= rx_col_f) if j_e == 3 else True)
            max_ex = np.maximum(max_ex, np.where(act, pen_mm, -100.0).max(axis=1))

        report_sides[sname] = dict(
            molded_max_width_mm=round(float((rings_b[:, 1, 1] - rings_b[:, 0, 1]).max() * 1000.0), 2),
            max_dy_neg_mm=round(float(dy_neg.max() * 1000.0), 2),
            max_dy_pos_mm=round(float(dy_pos.max() * 1000.0), 2),
            max_drim_neg_mm=round(float(drim_neg.max() * 1000.0), 2),
            max_drim_pos_mm=round(float(drim_pos.max() * 1000.0), 2),
            max_dz_top_mm=round(float(dz_top.max() * 1000.0), 2),
            clearance_p50_p95_max_mm=[
                round(float(np.median(max_ex)), 2),
                round(float(np.quantile(max_ex, 0.95)), 2),
                round(float(max_ex.max()), 2),
            ],
            protruding_frames=int((max_ex > 0.0).sum()),
        )

    pkt["skate_mesh_local_m"] = mesh_final.astype(np.float32)
    pkt["skate_cavity_local_m"] = cavity_new
    pkt["boot_shell_local_m"] = shell_final
    pkt["skate_upper_basis_local_m"] = upper_basis
    pkt["skate_cavity_basis_local_m"] = cavity_basis
    pkt["skate_upper_coefficients"] = upper_coeffs
    pkt["skate_upper_motion_source"] = np.array("shin_relative_collar_flex_v1")
    pkt["skate_upper_binding"] = np.array("saved_coefficients")
    if "skate_dimensions_m" in pkt:
        dims = np.asarray(pkt["skate_dimensions_m"], dtype=np.float64).copy()
        dims[1] = 0.5 * (report_sides["left"]["molded_max_width_mm"] + report_sides["right"]["molded_max_width_mm"]) * 0.001
        pkt["skate_dimensions_m"] = dims

    # Preserve strict 3D pair clearance during tight airborne jump ankle wraps after molding wider collars
    airborne_sep_frames = 0
    airborne_max_ank_shift_mm = 0.0
    if "contact_state_probabilities" in pkt:
        from scipy.spatial import cKDTree
        from .programme_anatomical_boot import reseat

        cp = np.asarray(pkt["contact_state_probabilities"], dtype=np.float64)
        is_air = cp[:, 0] > 0.65
        ank_d = np.linalg.norm(j_new[:, 7] - j_new[:, 8], axis=-1)
        cand_air = np.flatnonzero(is_air & (ank_d < 0.30))
        need_sep = np.zeros(n_frames, dtype=np.float64)
        sep_dirs = np.zeros((n_frames, 3), dtype=np.float64)
        min_clear_target = 0.028  # 28 mm vertex-to-vertex ensures >10 mm clearance across all airborne midpoints
        for fi in cand_air:
            v_pair = []
            for f_i in (0, 1):
                ml = mesh_final[f_i].copy()
                ml[upper_ids] = deform_ankle_local(ml[upper_ids], upper_basis[f_i], upper_coeffs[fi : fi + 1, f_i])[0]
                v_pair.append(j_new[fi, 7 + f_i][None, :] + ml @ r_new[fi, 7 + f_i].T)
            dists, idxs = cKDTree(v_pair[0]).query(v_pair[1], k=1)
            i_r = int(np.argmin(dists))
            d_min = float(dists[i_r])
            u_c = v_pair[1][: 6 * n_rings].mean(0) - v_pair[0][: 6 * n_rings].mean(0)
            u_c[2] *= 0.25
            u_c /= max(float(np.linalg.norm(u_c)), 1e-6)
            sep_dirs[fi] = u_c
            if d_min < min_clear_target:
                need_sep[fi] = min_clear_target - d_min
        if np.any(need_sep > 0.0):
            # Smooth C2 envelope strictly gated inside airborne intervals (zero on-ice perturbation!)
            from scipy.ndimage import maximum_filter1d
            air_gate = gaussian_filter1d(is_air.astype(np.float64), 1.0, mode="nearest") * is_air
            sep_smooth = gaussian_filter1d(maximum_filter1d(need_sep, 5), 1.6, mode="nearest") * air_gate
            # Interpolate separation direction smoothly across active airborne frames
            pos_fi = np.flatnonzero( np.linalg.norm(sep_dirs, axis=-1) > 0.5 )
            for c_ax in range(3):
                sep_dirs[:, c_ax] = np.interp(np.arange(n_frames), pos_fi, sep_dirs[pos_fi, c_ax])
            sep_dirs /= np.linalg.norm(sep_dirs, axis=-1, keepdims=True).clip(1e-6)
            act_air = np.flatnonzero(sep_smooth > 1e-5)
            if len(act_air):
                u_lr = sep_dirs[act_air]
                half_shift = 0.5 * sep_smooth[act_air, None] * u_lr
                tgt_ank = j_new[act_air][:, [7, 8]].copy()
                tgt_ank[:, 0] -= half_shift
                tgt_ank[:, 1] += half_shift
                # Keep pelvis fixed (airborne knees are bent with ample slack)
                _, loc_air = reseat(
                    pelvis[act_air].copy(),
                    loc[act_air].copy(),
                    pkt,
                    tgt_ank,
                    r_new[act_air][:, [7, 8]].copy(),
                )
                loc[act_air] = loc_air
                pkt["local_quaternion"] = make_quat(loc)
                if "skate_world_origin_m" in pkt:
                    j_chk, _, _, _ = evaluate_fk(pelvis, loc, pkt, pkt["mount_local_m"])
                    sw_o = np.asarray(pkt["skate_world_origin_m"], dtype=np.float64).copy()
                    sw_o[act_air] = j_chk[act_air][:, [7, 8]]
                    pkt["skate_world_origin_m"] = sw_o
                j_new, r_new, gear_after, _ = evaluate_fk(pelvis, loc, pkt, pkt["mount_local_m"])
                for s_c in (0, 1):
                    sn_b = (rest[4 + s_c] - rest[7 + s_c]) @ r_fb[s_c]
                    sn_b /= np.linalg.norm(sn_b)
                    s_ank = np.einsum("ni,nij->nj", j_new[act_air, 4 + s_c] - j_new[act_air, 7 + s_c], r_new[act_air, 7 + s_c])
                    s_b = s_ank @ r_fb[s_c]
                    s_b /= np.linalg.norm(s_b, axis=-1, keepdims=True).clip(1e-8)
                    upper_coeffs[act_air, s_c, :] = np.clip(
                        s_b[:, :2] / np.maximum(s_b[:, 2:3], 0.35) - sn_b[:2] / sn_b[2], -0.65, 0.65
                    ).astype(np.float32)
                pkt["skate_upper_coefficients"] = upper_coeffs
                airborne_sep_frames = int(len(act_air))
                airborne_max_ank_shift_mm = round(float(np.max(np.linalg.norm(half_shift, axis=-1)) * 1000.0), 2)

    steel_w_after = j_new[:, [7, 8], None] + np.einsum(
        "nfij,fkj->nfki", r_new[:, [7, 8]], mesh_final[:, lower_non_sole_ids]
    )
    non_toe_j = [i_j for i_j in range(22) if i_j not in (10, 11)]
    report = dict(
        applied_tfb_rotation=applied_tfb,
        frames=n_frames,
        max_world_body_joint_diff_mm=round(float(np.max(np.abs(j_new[:, non_toe_j] - j_before[:, non_toe_j])) * 1000.0), 8),
        max_world_mount_diff_mm=round(float(np.max(np.abs(gear_after - gear_before)) * 1000.0), 8),
        max_world_steel_hardware_diff_mm=round(float(np.max(np.abs(steel_w_after - steel_w_before)) * 1000.0), 8),
        toe_limit_deg=toe_limit_deg,
        margin_mm=round(margin_m * 1000.0, 2),
        airborne_pair_clearance_frames=airborne_sep_frames,
        airborne_max_per_ankle_shift_mm=airborne_max_ank_shift_mm,
        feet=report_sides,
    )
    if airborne_sep_frames > 0 and "curve_knots_s" in pkt and "skate_position_controls_m" in pkt:
        from .coupled_body_skate_fit import spline_basis_tensors
        from .coupled_local_refiner import resync_packet_spline_controls

        tb_a = np.asarray(pkt["time_base"], dtype=np.float64)
        t_a = np.asarray(pkt["pts"], dtype=np.float64) * (float(tb_a[0]) / float(tb_a[1]))
        ks_a = np.asarray(pkt["curve_knots_s"], dtype=np.float64)
        cs_a = pkt["skate_position_controls_m"]
        idx_a, _, _ = spline_basis_tensors(ks_a, len(cs_a), np.clip(t_a, float(ks_a[3]), float(ks_a[-4])), device="cpu")
        uf_sk_a = np.zeros(len(cs_a), dtype=bool)
        uf_sk_a[np.unique(idx_a.numpy()[act_air])] = True
        pkt = resync_packet_spline_controls(
            pkt,
            unfreeze_p=np.zeros(len(pkt["body_position_controls_m"]), dtype=bool),
            unfreeze_sk=uf_sk_a,
            sync_rotations=False,
        )
    return pkt, report


def main():
    import argparse
    from hashlib import sha256
    import json
    from pathlib import Path
    from .programme_seed import write_packet

    ap = argparse.ArgumentParser(description="Align ankle-local skate assembly with T_FB and fit zero-protrusion upper leather containment.")
    ap.add_argument("--motion-in", type=Path, required=True)
    ap.add_argument("--motion-out", type=Path, required=True)
    ap.add_argument("--reference-npz", type=Path, default=None)
    ap.add_argument("--margin-mm", type=float, default=2.2)
    ap.add_argument("--toe-limit-deg", type=float, default=2.0)
    ap.add_argument("--report-out", type=Path, default=None)
    args = ap.parse_args()

    with np.load(args.motion_in, allow_pickle=False) as z:
        in_pkt = {k: z[k] for k in z.files}

    t_fb = None
    if args.reference_npz is not None and args.reference_npz.is_file():
        with np.load(args.reference_npz, allow_pickle=False) as rz:
            if "footwear_binding_json" in rz:
                raw = rz["footwear_binding_json"].item() if hasattr(rz["footwear_binding_json"], "item") else str(rz["footwear_binding_json"])
                doc = json.loads(raw)
                if "T_FB" in doc:
                    t_fb = np.asarray(doc["T_FB"], dtype=np.float64)

    out_pkt, report = align_and_contain_posed_footwear(
        in_pkt,
        t_fb=t_fb,
        margin_m=args.margin_mm * 0.001,
        toe_limit_deg=args.toe_limit_deg,
    )
    args.motion_out.parent.mkdir(parents=True, exist_ok=True)
    write_packet(args.motion_out, **out_pkt)
    report["motion_in_sha256"] = sha256(args.motion_in.read_bytes()).hexdigest()
    report["motion_out_sha256"] = sha256(args.motion_out.read_bytes()).hexdigest()
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

