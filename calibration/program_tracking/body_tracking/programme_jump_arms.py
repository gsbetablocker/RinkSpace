"""Photographed glove openings and exposed glove material on a revolving jumper."""
import json

import numpy as np

from .action_clip_input import _sha256
from .programme_ice_brush import surface
from .programme_motion_overlay import project_material
from .programme_visible_glove import glove_material
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion
from .programme_world_player import dump


def seed_wrists(packet, doc):
    """Unwind full local wrist turns between the two observed folded-arm endpoints."""
    from scipy.spatial.transform import Rotation, Slerp
    from .programme_world_motion import with_local_quaternions
    ix = np.searchsorted(packet['pts'], [doc['rows'][0]['pts'], doc['rows'][-1]['pts']])
    clock = packet['pts'][ix[0]:ix[1]+1]
    rotations = packet['local_quaternion'].copy()
    for wrist in (20, 21):
        end = Rotation.from_quat(rotations[ix, wrist])
        rotations[ix[0]:ix[1]+1, wrist] = Slerp(clock[[0, -1]], end)(clock).as_quat()
    return with_local_quaternions(packet, rotations)


def seed_airborne_legs(packet,lo,hi):
    """Remove planted-leg subframe controls in free flight and smooth body-relative rotation."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    from .programme_held_pose import ease
    from .programme_horizontal_mass import _remove_subframe_controls
    from .programme_world_motion import with_local_quaternions
    bones=[1,2,4,5,7,8]
    p=_remove_subframe_controls(packet,[(lo-.055,hi+.055,bones)])
    t=p['pts']*float(p['time_base'][0])/p['time_base'][1]
    ix=np.flatnonzero((t>=lo-.12)&(t<=hi+.12))
    gain=ease((t[ix]-lo+.04)/.10)*ease((hi+.035-t[ix])/.095)
    q=p['local_quaternion'].copy()
    for bone in bones:
        original=Rotation.from_quat(q[ix,bone]);averaged=Rotation.from_quat(gaussian_filter1d(q[ix,bone],2.35,axis=0,mode='nearest'))
        delta=(original.inv()*averaged).as_rotvec()*gain[:,None]
        q[ix,bone]=(original*Rotation.from_rotvec(delta)).as_quat()
    return with_local_quaternions(p,q)


def readings(file, packet, camera):
    doc = json.loads(file.read_text(encoding='utf8'))
    if 'previous_source_file' in doc:
        parent=file.with_name(doc['previous_source_file'])
        legs=file.with_name(doc['leg_readings'])
        if _sha256(parent)!=doc['previous_source_sha256'] or _sha256(legs)!=doc['leg_sha256']:
            raise ValueError('Changed underlying jump sleeves or airborne leg readings')
        original=json.loads(parent.read_text(encoding='utf8'));pairs=json.loads(legs.read_text(encoding='utf8'))
        if any(doc[key]!=original[key] for key in ('source_sha256','time_base','camera_sha256','shot','jump')):
            raise ValueError('The revolving views refer to different originals')
        if pairs['source_sha256']!=doc['source_sha256'] or pairs['time_base']!=doc['time_base']:
            raise ValueError('The airborne legs refer to another film')
        for new,old in zip(doc['rows'],original['rows'],strict=True):
            if old['pts']!=new['pts'] or len(new['cuff_sides'])!=len(old['cuffs']):
                raise ValueError('Incorrect exposure or number of named sleeves')
            if len(set(new['cuff_sides']))!=len(old['cuffs']) or set(new['cuff_sides'])-{'left','right'}:
                raise ValueError('Duplicated or invalid cuff identity')
            new.update(old)
        doc['legs']=[r for r in pairs['samples'] if r['jump']==doc['jump'] and r['shot']==doc['shot']]
    if (doc['source_sha256'] != str(packet['source_sha256'])
            or doc['camera_sha256'] != str(packet['camera_sha256'])):
        raise ValueError('The folded-arm measurements use a different film or camera')
    np.testing.assert_array_equal(doc['time_base'], packet['time_base'])
    ticks = [r['pts'] for r in doc['rows']]
    if len(set(ticks)) != len(ticks) or not np.isin(ticks, packet['pts']).all():
        raise ValueError('Repeated or missing folded-arm exposure')
    indices = np.searchsorted(packet['pts'], ticks)
    if not np.all(camera.shot_ids[indices] == doc['shot']):
        raise ValueError('Folded-arm measurements cross a camera cut')
    for row in doc['rows']:
        coordinates = np.asarray(row['cuffs'] + ([row['glove_pixel']] if 'glove_pixel' in row else []))
        if (row['role'] not in ('fit', 'check') or len(row['cuffs']) not in (1, 2)
                or coordinates.ndim != 2 or coordinates.shape[1] != 2
                or not np.all((coordinates >= 0) & (coordinates < [1920, 1080]))):
            raise ValueError('Invalid image measurement on the jumping arm')
    return doc, indices


def materials(packet):
    gloves = [glove_material(packet, side) for side in range(2)]

    def points(state, fraction):
        joints = state['joints']
        cuffs = joints[:, 16:18] + fraction * (joints[:, 18:20] - joints[:, 16:18])
        return np.concatenate([cuffs, *(surface(state, packet, glove) for glove in gloves)], axis=1)

    owners = np.repeat([20, 21], [g[3] for g in gloves])
    return points, owners


def anterior_clearance(reg, motion, ids, doc, T, I):
    """Measure both gloves against the posed chest, in a camera moving with the trunk."""
    from types import SimpleNamespace
    from scipy.ndimage import distance_transform_edt
    import torch
    from .body_prior import SMPLX_MODEL
    from .programme_anatomy import skin_assignment
    from .programme_held_pose import ease
    from .programme_waist_hand import front_depth
    state = motion(motion.times[ids])
    p = motion.packet
    with np.load(SMPLX_MODEL) as smpl:
        seg = skin_assignment(SimpleNamespace(weights=smpl['weights']))
        faces = smpl['f'].astype(int)
        torso = np.isin(seg, [0, 3, 6, 9, 12, 13, 14])
        faces = faces[torso[faces].sum(1) >= 2]
        vertices, dense = np.unique(faces, return_inverse=True)
        groups = (smpl['v_template'][vertices] + smpl['shapedirs'][vertices, :, :10] @ p['betas'],
                  smpl['weights'][vertices], smpl['posedirs'][vertices].reshape(-1,486).T, len(vertices), [])
    chest = np.einsum('nji,nvj->nvi', state['rotations'][:,9], surface(state,p,groups)-state['joints'][:,9,None])
    depth = 4. - chest[:,:,2]
    width = .42
    xy = chest[:,:,:2] / (width*depth[:,:,None]/4.)
    front = front_depth(reg,np.dstack((xy,depth)).astype('f4'),dense.reshape(-1,3))
    fields = []
    for depth in front:
        present = depth > 0
        distance, nearest = distance_transform_edt(~present, return_indices=True)
        height = 4. - depth[tuple(nearest)]
        lateral = (distance - distance_transform_edt(present)) * (2*width/128)
        fields.append(np.stack((height,lateral)))
    fields = T(np.stack(fields))
    material, owners = materials(p)
    cloud = material(state,.82)[:,2:]
    offsets = np.einsum('nvji,nvj->nvi',state['rotations'][:,owners],cloud-state['joints'][:,owners])
    hands = []
    for side in range(2):
        take = np.flatnonzero(owners==20+side)
        points = offsets[:,take]
        # The palm ellipsoid is used only for overlap between the two gloves.
        centre = points.mean(1)
        S = np.einsum('nvi,nvj->nij',points-centre[:,None],points-centre[:,None])/len(take)
        ev, basis = np.linalg.eigh(S)
        metric = basis @ ((1/(1.75*np.sqrt(ev).clip(.008)))[:,:,None] * basis.swapaxes(1,2))
        hands.append((I(take),T(centre),T(metric)))
    off = T(offsets)
    owner = I(owners)
    clock = float(p['time_base'][0])/p['time_base'][1]
    early,late = clock*np.array([doc['rows'][0]['pts'],doc['rows'][-1]['pts']])
    strength = T(ease((motion.times[ids]-early+.02)/.075)*ease((late+.025-motion.times[ids])/.065))
    def loss(shape, rotations):
        body = shape[::4]
        rot = rotations[::4]
        gloves = body[:,owner] + (rot[:,owner] @ off[...,None])[...,0]
        local = (rot[:,9,None].transpose(-1,-2) @ (gloves-body[:,9,None])[...,None])[...,0]
        uv = local[:,:,:2] / (width*(4.-local[:,:,2:])/4.)
        sample = torch.nn.functional.grid_sample(fields,uv[:,:,None],align_corners=False,padding_mode='border')[:,:,:,0]
        gap = torch.maximum(local[:,:,2]-sample[:,0],sample[:,1])
        overlap = torch.relu(.003-gap)
        penalty = (strength*((overlap/.010).square().mean(1) + (overlap.amax(1)/.009).square())).mean()
        for side in (0,1):
            group, _, _ = hands[side]
            _, centroid, metric = hands[1-side]
            other = 21-side
            local_other = (rot[:,other,None].transpose(-1,-2) @ (gloves[:,group]-body[:,other,None])[...,None])[...,0]
            radius = (metric[:,None] @ (local_other-centroid[:,None])[...,None])[...,0].norm(dim=2)
            penalty = penalty + (strength*torch.relu(1.03-radius).amax(1).square()).mean()*4.
        return penalty

    return loss


def photographic_loss(motion, camera, ids, observations, initial_fraction, T, I):
    """Linearize the sensor at real cloth points; move the gloves with their individual wrists."""
    import torch
    packet = motion.packet
    doc, ix = observations
    training = [i for i, r in enumerate(doc['rows']) if r['role'] == 'fit']
    rows = [doc['rows'][i] for i in training]
    ix = ix[training]
    if np.any((ix < ids[0]) | (ix > ids[-1])):
        raise ValueError('The arm readings fall outside the fitted jump')
    frames = I((ix - ids[0]) * 4)
    state = motion(motion.times[ix])
    material, owners = materials(packet)
    base = material(state, initial_fraction)
    owner = I(owners)
    local = T(np.einsum('nvji,nvj->nvi', state['rotations'][:, owners],
                        base[:, 2:] - state['joints'][:, owners]))
    origin = T(state['joints'][:, :1])
    centre = T(base)
    scale = camera.info['metres_per_scene_unit']
    _, jac = camera.with_jacobian(base / scale, ix)
    jac = T(jac / scale)
    uv0 = T(project_material(camera, motion, ix, lambda s: material(s, initial_fraction))[:, :, :2])
    groups = []
    named = 'cuff_sides' in rows[0]
    for count in (1, 2):
        group = [i for i, row in enumerate(rows) if len(row['cuffs']) == count]
        if group:
            which=I([[int(s=='right') for s in rows[i]['cuff_sides']] for i in group]) if named else None
            groups.append((count, I(group), T([rows[i]['cuffs'] for i in group]),which))
    marked = [i for i, row in enumerate(rows) if 'glove_pixel' in row]
    glove_frames = I(marked)
    glove_uv = T([rows[i]['glove_pixel'] for i in marked])

    def cost(shape, rotations, fraction):
        body = shape[frames]
        cuffs = body[:, 16:18] + fraction * (body[:, 18:20] - body[:, 16:18])
        gloves = body[:, owner] + (rotations[frames][:, owner] @ local[..., None])[..., 0]
        shift = torch.cat((cuffs, gloves), dim=1) + origin - centre
        uv = uv0 + (jac @ shift[..., None])[..., 0]
        squared = []
        for count, group, marks, which in groups:
            pred = uv[group, :2]
            if which is not None:
                chosen=pred.gather(1,which[:,:,None].expand(-1,-1,2))
                squared.append((chosen-marks).square().sum(-1).flatten())
            elif count == 1:
                squared.append((pred - marks).square().sum(-1).amin(1))
            else:
                direct = (pred - marks).square().sum(-1)
                reverse = (pred.flip(1) - marks).square().sum(-1)
                choose = direct.sum(1) < reverse.sum(1)
                squared.append(torch.where(choose[:, None], direct, reverse).flatten())
        seam = torch.cat(squared)
        cost = (torch.sqrt(1 + seam / 36) - 1).mean()
        if marked:
            nearest = (uv[glove_frames, 2:] - glove_uv[:, None]).square().sum(-1).amin(1)
            cost = cost + .65 * (torch.sqrt(1 + nearest / 36) - 1).mean()
        return cost

    return cost


def revolving_body(motion,camera,ids,doc,T,I):
    """Follow the filmed shoulders, head and crossed legs with one body and two rigid skates."""
    import torch
    from .programme_film_articulation import facial_material,face_points
    from .programme_source_knees import _leg_sections
    p=motion.packet;ticks=p['pts'][ids];state=motion(motion.times[ids])
    face=facial_material(p)
    def points(s):
        return np.concatenate((face_points(s,p,face)[:,:1],s['joints'][:,[16,17,4,5]],
                               s['skates'][:,:,:3].mean(2)),axis=1)
    base=points(state)
    nose=T(np.einsum('nji,nj->ni',state['rotations'][:,15],base[:,0]-state['joints'][:,15]))
    origin=T(state['joints'][:,:1]);centre=T(base)
    scale=camera.info['metres_per_scene_unit']
    _,jac=camera.with_jacobian(base/scale,ids);jac=T(jac/scale)
    source=T(project_material(camera,motion,ids,points)[:,:,:2])
    observed=[]
    for row in doc['rows']:
        if row['role']=='fit':
            for k,uv in row['anchors'].items():
                observed.append((row['pts'],('nose','left_shoulder','right_shoulder').index(k),uv))
    frames=np.searchsorted(ticks,[o[0] for o in observed]);np.testing.assert_array_equal(ticks[frames],[o[0] for o in observed])
    body_idx=(I(frames),I([o[1] for o in observed]));targets=T([o[2] for o in observed])
    pairs=[]
    for name,start in [('knees',3),('boots',5)]:
        for count in (1,2):
            group=[r for r in doc['legs'] if r['role']=='fit' and len(r[name])==count]
            if group:
                ix=np.searchsorted(ticks,[r['pts'] for r in group]);np.testing.assert_array_equal(ticks[ix],[r['pts'] for r in group])
                pairs.append((I(ix),start,count,T([r[name] for r in group])))
    sections=[(T(c),T(b)) for c,b in _leg_sections(p)]
    def cost(shape,r):
        j=shape[::4];g=r[::4];skates=j[:,22:].reshape(-1,2,6,3)
        face=j[:,15]+(g[:,15]@nose[...,None])[...,0]
        xyz=torch.cat((face[:,None],j[:,[16,17,4,5]],skates[:,:,:3].mean(2)),1)
        uv=source+(jac@(xyz+origin-centre)[...,None])[...,0]
        loss=1.4*(torch.sqrt(1+(uv[body_idx]-targets).square().sum(-1)/110.)-1).mean()
        for select,start,count,mark in pairs:
            pred=uv[select,start:start+2]
            if count==1:err=(pred.mean(1,keepdim=True)-mark).square().sum(-1)
            else:
                direct=(pred-mark).square().sum(-1);reverse=(pred.flip(1)-mark).square().sum(-1)
                err=torch.where((direct.sum(1)<reverse.sum(1))[:,None],direct,reverse)
            loss+=.65*(torch.sqrt(1+err/55.)-1).mean()
        centers=[];radii=[]
        for (c,b),bones in zip(sections,([1,2],[4,5])):
            rot=r[:,bones,None];centers.append(shape[:,bones,None]+(rot@c[...,None])[...,0]);radii.append(rot@b)
        centers=torch.cat(centers,2);radii=torch.cat(radii,2)
        delta=centers[:,0,:,None]-centers[:,1,None];length=delta.norm(dim=-1).clamp_min(.0001);axis=delta/length[...,None]
        span=sum((v.transpose(-1,-2)@axis[...,None])[...,0].norm(dim=-1) for v in (radii[:,0,:,None],radii[:,1,None]))
        intrusion=torch.relu(span+.004-length).amax((1,2))
        loss+=2.2*(intrusion/.009).square().mean()+1.2*(intrusion.amax()/.012).square()
        # A folded elbow moves with the chest while the whole athlete revolves.
        relative=(g[:,9,None].transpose(-1,-2)@(j[:,18:22]-j[:,9,None])[...,None])[...,0]
        clock=p['time_base'][0]/p['time_base'][1];lo=doc['rows'][0]['pts']*clock;hi=doc['rows'][-1]['pts']*clock
        folded=T((motion.times[ids][1:]>lo+.065)&(motion.times[ids][1:]<hi-.055))
        speed=torch.diff(relative,dim=0).norm(dim=-1)
        loss+=2.4*(folded[:,None]*(speed/.014).square()).mean()
        return loss
    return cost


def filmed_leg_outline(motion,camera,ids,doc_file,file,T,I):
    """Fit skin edges on both legs, including the visible ice between crossed knees."""
    import torch
    from .programme_crossed_stance import leg_skin,section_readings
    from .programme_ice_brush import material_transport
    from .programme_world_motion import quat_matrices
    doc=section_readings(file);p=motion.packet
    if (doc['jump_turn_sha256']!=_sha256(doc_file) or doc['source_sha256']!=str(p['source_sha256'])
            or doc['camera_sha256']!=str(p['camera_sha256'])):
        raise ValueError('Unbound airborne leg margins')
    np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    rows=[r for r in doc['rows'] if r['role']=='fit'];ticks=[r['pts'] for r in rows]
    ix=np.searchsorted(p['pts'],ticks);np.testing.assert_array_equal(p['pts'][ix],ticks)
    if np.any((ix<ids[0])|(ix>ids[-1])) or not np.all(camera.shot_ids[ix]==doc['shot']):
        raise ValueError('Leg silhouettes are outside the fitted jump')
    take=I((ix-ids[0])*4);s=motion(motion.times[ix]);origin=T(s['joints'][:,:1])
    local=quat_matrices(motion.rot(motion.times[ix]));bones=list(range(1,22))
    edges,skin=leg_skin(p);materials=[]
    for e,mat in zip(edges,skin,strict=True):
        transport=material_transport(p,mat,bones,local,T(local),T(s['joints']),T(s['rotations']),T(p['rest']),T)
        base=surface(s,p,mat);scale=camera.info['metres_per_scene_unit'];_,jac=camera.with_jacobian(base/scale,ix)
        uv=project_material(camera,motion,ix,lambda st:surface(st,p,mat))[:,:,:2]
        materials.append((I(e),T(base),T(jac/scale),T(uv),transport))
    pairs=[(i,k) for i,row in enumerate(rows) for k in range(len(row['sections']))]
    frame=I([i for i,k in pairs]);sections=T([rows[i]['sections'][k] for i,k in pairs])
    divided=[j for j,(i,k) in enumerate(pairs) if len(rows[i]['runs'][k])==2]
    inner=T([[rows[i]['runs'][k][0][1],rows[i]['runs'][k][1][0]] for j,(i,k) in enumerate(pairs) if j in divided])
    divided=I(divided);merged=I([j for j,(i,k) in enumerate(pairs) if len(rows[i]['runs'][k])==1])
    cuffs=[]
    if 'collar_pixels' in rows[0]:
        scale=camera.info['metres_per_scene_unit'];boot=s['skates'][:,:,0];_,jac=camera.with_jacobian(boot/scale,ix)
        cuff_base=T(boot);cuff_jac=T(jac/scale)
        cuff_uv=T(project_material(camera,motion,ix,lambda state:state['skates'][:,:,0])[:,:,:2])
        for count in (1,2):
            group=[i for i,row in enumerate(rows) if len(row['collar_pixels'])==count]
            if group:cuffs.append((I(group),T([rows[i]['collar_pixels'] for i in group]),count))
    def cost(joints,rotations,local_matrices):
        j=joints[take,:22]+origin;r=rotations[take];loc=local_matrices[take]
        positions={k:j[:,k] for k in range(22)};rot={k:r[:,k] for k in range(22)}
        local_values={k:loc[:,k] for k in bones};bounds=[]
        for edge,base,jac,uv,moved in materials:
            current=moved(positions,rot,local_values)
            screen=uv+(jac@(current-base)[...,None])[...,0]
            a=screen[frame[:,None],edge[None,:,0]];b=screen[frame[:,None],edge[None,:,1]]
            dy=b[...,1]-a[...,1];u=(sections[:,0,None]-a[...,1])/torch.where(abs(dy)>.01,dy,torch.ones_like(dy))
            hit=(u>=0)&(u<=1)&(abs(dy)>.01)
            x=a[...,0]+u*(b[...,0]-a[...,0])
            bounds.append(torch.stack((torch.where(hit,x,1.e4).amin(1),torch.where(hit,x,-1.e4).amax(1)),1))
        low,high=torch.stack(bounds,1).unbind(2)
        extent=torch.stack((low.amin(1),high.amax(1)),1)
        loss=(torch.sqrt(1+((extent-sections[:,1:])/5.)**2)-1).mean()
        interior=torch.stack((high.amin(1),low.amax(1)),1);gap=interior[:,1]-interior[:,0]
        if len(divided):
            loss+=.85*(torch.sqrt(1+((interior[divided]-inner)/5.)**2)-1).mean()
        if len(merged):
            loss+=.55*(torch.relu(gap[merged]-3.)/8.).square().mean()
        if cuffs:
            foot=joints[take][:,[22,28]]+origin
            uv=cuff_uv+(cuff_jac@(foot-cuff_base)[...,None])[...,0]
            for group,mark,count in cuffs:
                x=uv[group]
                sq=(x-mark).square().sum(-1)
                if count==1:sq=sq.amin(1)
                else:
                    other=(x.flip(1)-mark).square().sum(-1)
                    sq=torch.where((sq.sum(1)<other.sum(1))[:,None],sq,other)
                loss+=1.8*(torch.sqrt(1+sq/30.)-1).mean()
            native=joints[::4];pelvis=rotations[::4,0,None]
            relative=(pelvis.transpose(-1,-2)@(native[:,[4,5,7,8]]-native[:,:1])[...,None])[...,0]
            speed=torch.diff(relative,dim=0).norm(dim=-1)
            loss+=.7*(torch.sqrt(1+(speed/.019).square())-1).mean()+.65*(torch.diff(relative,n=2,dim=0)/.014).square().mean()
        return loss
    return cost


def review(reg, path, file, *, save=True):
    motion = ProgrammeMotion(path)
    packet = motion.packet
    rec, _, _, camera = calibration(reg)
    doc, ix = readings(file, packet, camera)
    if rec['camera']['sha256'] != doc['camera_sha256']:
        raise ValueError('Incorrect jump review camera')
    fraction = float(packet.get('jump_cuff_fraction', .82))
    points, _ = materials(packet)
    uv = project_material(camera, motion, ix, lambda s: points(s, fraction))[:, :, :2]
    results = []
    for row, projections in zip(doc['rows'], uv, strict=True):
        marks = np.asarray(row['cuffs'])
        error = np.linalg.norm(projections[:2, None] - marks[None], axis=-1)
        if 'cuff_sides' in row:
            chosen=[error[int(s=='right'),i] for i,s in enumerate(row['cuff_sides'])]
        elif len(marks) == 1:
            chosen = [error.min()]
        else:
            chosen = min([np.diag(error), np.diag(error[::-1])], key=lambda d: d @ d)
        item = dict(pts=row['pts'], role=row['role'], cuff_error_px=np.asarray(chosen).tolist())
        if 'glove_pixel' in row:
            item['glove_error_px'] = float(np.linalg.norm(projections[2:] - row['glove_pixel'], axis=1).min())
        results.append(item)
    report = dict(parameter_sha256=_sha256(path), source_sha256=doc['source_sha256'],
                  camera_sha256=doc['camera_sha256'], source_readings=file.name, reads_sha256=_sha256(file),
                  shoulder_to_elbow_fraction=fraction, rows=results)
    if 'jump_leg_outline_sha256' in packet:
        from .programme_crossed_stance import review_sections
        outline=file.with_name(str(packet['jump_leg_outline_name']))
        if _sha256(outline)!=str(packet['jump_leg_outline_sha256']):raise ValueError('Changed jumping leg outlines')
        report['leg_outlines']=review_sections(reg,path,outline,filename=None)
    if save:
        dump(path.with_suffix('') / 'jump_fold_review.json', report)
    return report
