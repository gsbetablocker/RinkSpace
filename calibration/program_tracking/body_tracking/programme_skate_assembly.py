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

