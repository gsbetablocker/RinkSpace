"""Fit a glove turning in front of a leg to the photographed finger outline."""
import json
from types import SimpleNamespace

import cv2
import numpy as np

from .action_clip_input import _official_frames, _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_held_pose import ease
from .programme_ice_brush import material_transport, surface
from .programme_mass_height import synchronize_native_root
from .programme_seed import log, write_packet
from .programme_waist_hand import front_depth
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices, with_local_quaternions
from .programme_world_player import dump


def source_masks(source, rows):
    ticks = np.array([r['pts'] for r in rows])
    near = np.array([r['near'] for r in rows])
    far = np.array([r['far'] for r in rows])
    origins = np.rint((near + far) / 2 - 64).astype(int)
    delta = far - near
    length = np.linalg.norm(delta, axis=1)
    axis = delta / length[:, None]
    fields = []
    for i, (tick, frame) in enumerate(_official_frames(source, ticks)):
        x, y = origins[i]
        if tick != ticks[i] or not (0 <= x <= frame.shape[1]-128 and 0 <= y <= frame.shape[0]-128):
            raise ValueError('Glove read outside the original frame')
        blue, green, red = frame[y:y+128, x:x+128].astype(float).transpose(2, 0, 1)
        yy, xx = np.mgrid[y:y+128, x:x+128]
        offsets = np.stack((xx-near[i, 0], yy-near[i, 1]), axis=2)
        longitudinal = offsets @ axis[i]
        transverse = offsets @ [-axis[i, 1], axis[i, 0]]
        # Source reads identify the navy glove against the warmer leg and ice.
        navy = (blue > red+1) & (blue > green-2) & ((red+green)*.5 < 115)
        mask = navy & (longitudinal > -12) & (longitudinal < length[i]+8) & (abs(transverse) < 25)
        count, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        if count < 2:
            raise ValueError(f'Missing photographed glove at {tick}')
        mask = label == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if np.count_nonzero(mask) < 45:
            raise ValueError(f'Insufficient photographed glove at {tick}')
        fields.append(cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    return near, far, axis, origins, np.stack(fields)


def read_inputs(reg, path, reads):
    info, pts, _, cam = calibration(reg)
    motion = ProgrammeMotion(path)
    doc = json.loads(reads.read_text(encoding='utf8'))
    p = motion.packet
    if doc['source_sha256'] != info['source']['sha256'] or str(p['source_sha256']) != doc['source_sha256']:
        raise ValueError('Glove and body belong to different footage')
    if str(p['camera_sha256']) != info['camera']['sha256']:
        raise ValueError('Wrong camera for the glove')
    np.testing.assert_array_equal(doc['time_base'], p['time_base'])
    np.testing.assert_array_equal(pts, p['pts'])
    rows = doc['rows']
    ticks = np.array([r['pts'] for r in rows])
    ix = np.searchsorted(pts, ticks)
    np.testing.assert_array_equal(pts[ix], ticks)
    lo, hi = doc['range']
    active = np.flatnonzero((motion.times >= lo) & (motion.times <= hi))
    if (len(active) < 3 or np.any(np.diff(ticks) <= 0) or not np.isin(ix, active[1:-1]).all()
            or not np.all(cam.shot_ids[active] == doc['shot'])):
        raise ValueError('Invalid glove exposure interval')
    return motion, doc, cam, active, ix, source_masks(info['source']['path'], rows)


def glove_material(packet, side):
    with np.load(SMPLX_MODEL) as smpl:
        weights = smpl['weights']
        segments = skin_assignment(SimpleNamespace(weights=weights))
        ids = np.flatnonzero(segments == 20+side)[::4]
        shaped = smpl['v_template'][ids] + smpl['shapedirs'][ids, :, :10] @ packet['betas']
        return (shaped, weights[ids], smpl['posedirs'][ids].reshape(-1, 486).T.copy(), len(ids), [])


def sleeve_anchors(motion, camera, active, side, reads):
    """Find visible source-facing sleeve triangles along the photographed line."""
    from .programme_motion_overlay import camera_nodes, optical
    p=motion.packet;doc=json.loads(reads.read_text(encoding='utf8'))
    if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Different film for the sleeve')
    np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    name=('left','right')[side]+'_forearm'
    rows=[r for group in doc['regions'] for r in group['rows'] if r['role']=='fit' and r['material']==name]
    frames=np.searchsorted(p['pts'],[r['pts'] for r in rows])
    np.testing.assert_array_equal(p['pts'][frames],[r['pts'] for r in rows])
    if not len(rows) or not np.isin(frames,active).all():raise ValueError('Sleeve outside glove interval')
    with np.load(SMPLX_MODEL) as smpl:
        weights=smpl['weights'];faces=smpl['f'];seg=skin_assignment(SimpleNamespace(weights=weights))
        faces=faces[np.isin(seg[faces],[18+side,20+side]).sum(1)>=2]
        ids=np.unique(faces);faces=np.searchsorted(ids,faces)
        skin=(smpl['v_template'][ids]+smpl['shapedirs'][ids,:,:10]@p['betas'],weights[ids],
              smpl['posedirs'][ids].reshape(-1,486).T.copy(),len(ids),[])
    t=motion.times[frames];scale=camera.info['metres_per_scene_unit'];clock=camera.readout_times(frames)
    samples=[]
    for phase,pose in zip((-.5,0,.5),camera_nodes(camera)):
        xyz=surface(motion(t+phase*clock),p,skin)
        uv=optical(xyz,pose,frames,scale)
        depth=np.einsum('ni,nvi->nv',pose['rotation'][frames,2],xyz-scale*pose['centre'][frames,None])
        samples.append(np.dstack((uv,depth)))
    early,mid,late=samples;screen=mid
    for _ in range(3):
        y=(2*screen[:,:,1:2]/1079-1).clip(-1,1)
        screen=mid+.5*y*(late-early)+.5*y*y*(late+early-2*mid)
    selected=[];bary=[];when=[]
    def cross2(a,b):return a[:,0]*b[:,1]-a[:,1]*b[:,0]
    for frame,row,mesh in zip(frames,rows,screen):
        tri=mesh[faces];u=tri[:,1,:2]-tri[:,0,:2];v=tri[:,2,:2]-tri[:,0,:2]
        det=cross2(u,v);valid=abs(det)>1e-8
        for point in np.linspace(*np.reshape(row['uv'],(2,2)),11):
            d=point-tri[:,0,:2]
            h=np.divide(cross2(d,v),det,out=np.zeros_like(det),where=valid)
            k=np.divide(cross2(u,d),det,out=np.zeros_like(det),where=valid)
            w=np.column_stack((1-h-k,h,k));hits=np.flatnonzero(valid&(w>=-1e-7).all(1))
            if not len(hits):continue
            invz=w[hits]/tri[hits,:,2];winner=invz.sum(1).argmax()
            selected.append(faces[hits[winner]]);bary.append(invz[winner]/invz[winner].sum());when.append(frame)
    if not when:raise ValueError('The fitted sleeve has no visible source material to retain')
    unique,indices=np.unique(selected,return_inverse=True)
    material=(skin[0][unique],skin[1][unique],skin[2].reshape(486,-1,3)[:,unique].reshape(486,-1),len(unique),[])
    return material,np.asarray(when),indices.reshape(-1,3),np.asarray(bary)


def fit(reg, out, path, reads, version, *, sleeve_reads=None):
    import torch
    from torch.nn.functional import grid_sample
    from pytorch3d.transforms import axis_angle_to_matrix
    from rinkspace.viewer3d.data import ResultCatalog, CachedSequence

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    motion, doc, cam, active, ix, (near, far, axis, origin, fields) = read_inputs(reg, path, reads)
    p = motion.packet
    side = ('left', 'right').index(doc['side'])
    leg = ('left', 'right').index(doc['leg'])
    scale = cam.info['metres_per_scene_unit']
    fit_mask = np.array([r['role'] == 'fit' for r in doc['rows']])
    if not fit_mask.any() or not (~fit_mask).any():
        raise ValueError('Glove outline requires fitting and reserved exposures')
    cat = ResultCatalog(reg.parents[4], config=path.with_suffix('')/'player/viewer3d.json')
    if cat.variants[0]['parameter_sha256'] != _sha256(path):
        raise ValueError('Wrong mesh for glove depth')
    seq = CachedSequence.from_variant(cat, cat.variants[0])
    with np.load(SMPLX_MODEL) as smpl:
        seg = skin_assignment(SimpleNamespace(weights=smpl['weights']))
        faces = smpl['f'].astype(int)
        leg_faces = faces[np.isin(seg[faces], [1+leg, 4+leg]).sum(1) >= 2]
    mesh = seq.vertices[ix]
    sensor = cam.midpoint
    view, eye = sensor['rotation'][ix], sensor['centre'][ix] * scale
    tex = (cam.project(mesh/scale, ix) - origin[:, None]) / 64 - 1
    depth = np.einsum('ni,nvi->nv', view[:, 2], mesh-eye[:, None])
    zbuffer = T(front_depth(reg, np.dstack((tex, depth)).astype('f4'), leg_faces))
    present = (zbuffer > 0).float()
    glove = glove_material(p, side)
    t = motion.times[active]
    kin = motion(t)
    j, g = T(kin['joints']), T(kin['rotations'])
    local = quat_matrices(motion.rot(t))
    base, rest = T(local), T(p['rest'])
    wrist, elbow, shoulder = 20+side, 18+side, 16+side
    fingers = (25+15*side+np.arange(15)).reshape(5, 3)
    bones = [shoulder, elbow, wrist, *fingers.ravel()]
    levels = [[shoulder], [elbow], [wrist], *fingers.T.tolist()]
    skin = material_transport(p, glove, bones, local, base, j, g, rest, T)
    retained_sleeve=None
    if sleeve_reads is not None:
        material,frames,tri,bary=sleeve_anchors(motion,cam,active,side,sleeve_reads)
        frame=frames-active[0]
        reference=surface(kin,p,material)[frame[:,None],tri]
        original=(reference*bary[:,:,None]).sum(1)
        _,deriv=cam.with_jacobian(original[:,None]/scale,frames)
        retained_sleeve=material_transport(p,material,bones,local,base,j,g,rest,T)
        bary,original,deriv,axis_view=T(bary),T(original),T(deriv[:,0]/scale),T(sensor['rotation'][frames,2])
    pts0 = surface(kin, p, glove)[ix-active[0]]
    pixel0, jac = cam.with_jacobian(pts0/scale, ix)
    pixel0, jac, pts0 = T(pixel0), T(jac/scale), T(pts0)
    # The elbow-to-wrist segment already follows the visible sleeve on the source.
    # It can move in depth to clear the thigh without drifting across the image.
    _, sleeve_jac = cam.with_jacobian(kin['joints'][:, [elbow,wrist]]/scale, active)
    sleeve_jac = T(sleeve_jac/scale)
    finger_bases = fingers[:4, 0].tolist()
    palm0 = kin['joints'][:, finger_bases].mean(1, keepdims=True)
    _, palm_jac = cam.with_jacobian(palm0/scale, active)
    palm0, palm_jac = T(palm0), T(palm_jac/scale)
    tt = ix-active[0]
    centre, direction, extent = T(near), T(axis), T(np.linalg.norm(far-near, axis=1))
    image = T(fields)
    lo, hi = doc['range']
    ease_in = T(ease((t-lo)/.15)*ease((hi-t)/.15))
    lo, hi = doc['visible_front_s']
    front = T((motion.times[ix] >= lo-1e-8) & (motion.times[ix] <= hi+1e-8))
    controls = np.arange(-3, len(t)+4, 2)
    basis = np.exp(-.5*((np.arange(len(t))[:, None]-controls)/1.4)**2)
    basis = T(basis / basis.sum(1, keepdims=True))
    params = torch.nn.Parameter(T(np.zeros((len(controls), len(bones), 3))))
    optimizer = torch.optim.Adam([params], lr=.032)
    tv, to, crop = T(view[:, 2]), T(eye), T(origin)
    body_ids = [k for k in (shoulder, elbow, wrist) if k in p['mass_ids']]
    def pose():
        delta = (basis @ params.flatten(1)).reshape(len(t), len(bones), 3)*ease_in[:, None, None]
        result = base[:, bones] @ axis_angle_to_matrix(delta)
        parents = p['parents']
        pos, rot, loc = {0:j[:, 0]}, {0:g[:, 0]}, {}
        for siblings in levels:
            pr = parents[siblings]
            prj = torch.stack([pos.get(k, j[:, k]) for k in pr], 1)
            prr = torch.stack([rot.get(k, g[:, k]) for k in pr], 1)
            rel = result[:, [bones.index(k) for k in siblings]]
            xyz = prj + (prr @ (rest[siblings]-rest[pr])[:, :, None]).squeeze(-1)
            world = prr @ rel
            for h, k in enumerate(siblings):
                pos[k], rot[k], loc[k] = xyz[:, h], world[:, h], rel[:, h]
        # A fixed COM translates thigh and glove together. Include that shift in image space.
        shift = torch.zeros_like(j[:, 0])
        for k in body_ids:
            for mass in np.flatnonzero(p['mass_ids'] == k):
                off = T(p['mass_offsets'][mass])
                shift += float(p['mass_fraction'][mass])*(j[:, k]-pos[k]+(g[:, k]-rot[k])@off)
        mat = skin(pos, rot, loc)
        return result, mat, pos, rot, loc, shift, delta

    best = float('inf')
    for step in range(355):
        result, mat, pos, rot, loc, shift, delta = pose()
        points = mat[tt]
        uv = pixel0 + (jac @ (points+shift[tt, None]-pts0)[..., None]).squeeze(-1)
        grid = (uv-crop[:, None]+.5)/64-1
        def sample(field, padding='zeros'):
            return grid_sample(field[:, None], grid[:, :, None], align_corners=False,
                               padding_mode=padding)[:, 0, :, 0]
        error = sample(image, 'border')[fit_mask]
        loss = 2.4*(error/3.6).square().mean()+.45*(error.amax(1)/6.).square().mean()
        pos_axis = ((uv-centre[:, None])*direction[:, None]).sum(2)
        tip_error = torch.quantile(pos_axis, .985, dim=1)-extent
        loss += 2.6*(tip_error[fit_mask]/5.).square().mean()
        # The film resolves the group of fingers; it gives no individual digit labels.
        w = sample(present)
        surface_z = sample(zbuffer)/w.clamp_min(.05)
        cam_z = ((points-to[:, None])*tv[:, None]).sum(2)
        valid = (w > .90).detach()*front[:, None]
        overlap = torch.relu(cam_z+.006-surface_z)*valid
        loss += 4.0*(overlap/.005).square().sum()/valid.sum().clamp_min(1)
        loss += 1.6*(overlap.amax(1)/.007).square().mean()
        sleeve_move = torch.stack((pos[elbow],pos[wrist]),1)-j[:,[elbow,wrist]]+shift[:,None]
        sleeve_uv = (sleeve_jac @ sleeve_move[...,None]).squeeze(-1)
        palm_move = torch.stack([pos[k] for k in finger_bases],1).mean(1,keepdim=True)-palm0+shift[:,None]
        palm_uv = (palm_jac @ palm_move[...,None]).squeeze(-1)
        loss += 2.2*(sleeve_uv/2.5).square().mean()+.55*(sleeve_uv.abs().amax()/5.).square()
        loss += 1.6*(palm_uv/4.).square().mean()+.30*(palm_uv.abs().amax()/7.).square()
        if retained_sleeve is not None:
            triangle=retained_sleeve(pos,rot,loc)[frame[:,None],tri]
            travel=(triangle*bary[:,:,None]).sum(1)-original
            pixel=(deriv@(travel+shift[frame])[:,:,None]).squeeze(-1)
            retreat=torch.relu((travel*axis_view).sum(1)-.001)
            loss+=1.8*(pixel/1.7).square().mean()+.50*(pixel.abs().amax()/3.).square()
            loss+=1.4*(retreat/.005).square().mean()+.35*(retreat.max()/.008).square()
        loss += .55*(delta[:, :2]/.16).square().mean()+.12*(delta[:, 2:]/.53).square().mean()
        loss += .45*(torch.diff(delta, n=2, dim=0)/.05).square().mean()
        actual = mat[:, ::5]-j[:, :1]
        loss += .6*(torch.diff(actual, n=2, dim=0)/.006).square().mean()
        loss += .65*(torch.diff(actual, n=3, dim=0)/.0045).square().mean()
        value = float(loss.detach())
        if value < best:
            best, saved = value, result.detach().cpu().numpy().copy()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step in (175, 278, 326):
            optimizer.param_groups[0]['lr'] *= .45
    q = p['local_quaternion'].copy()
    q[np.ix_(active[1:-1], bones)] = make_quat(saved[1:-1])
    update = with_local_quaternions(p, q, visible_glove_reads_sha256=_sha256(reads),
                                    visible_glove_parent_sha256=_sha256(path))
    if sleeve_reads is not None:update['visible_glove_sleeve_reads_sha256']=_sha256(sleeve_reads)
    synchronize_native_root(update)
    outside = (motion.times < t[0]-.021) | (motion.times > t[-1]+.021)
    for key in ('pelvis_world_m', 'pelvis_velocity_offset_m_s'):
        update[key][outside] = p[key][outside]
    dest = path.with_name(version+'.npz')
    write_packet(dest, **update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'), **dict(phase))
    log(out, 'visible_glove_outline', path=str(dest), source_reads_sha256=_sha256(reads), objective=best)
    return dest


def review(reg, path, reads):
    motion, doc, cam, _, ix, (near, far, axis, origin, field) = read_inputs(reg, path, reads)
    p = motion.packet
    mat = glove_material(p, ('left','right').index(doc['side']))
    xyz = surface(motion(motion.times[ix]), p, mat)
    uv = cam.project(xyz/cam.info['metres_per_scene_unit'], ix)
    report = []
    for i, row in enumerate(doc['rows']):
        coords = (uv[i]-origin[i]).astype('f4')
        dist = cv2.remap(field[i], coords[:, 0, None], coords[:, 1, None], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        span = (uv[i]-near[i]) @ axis[i]
        report.append(dict(pts=row['pts'], role=row['role'], outside_px_p90=float(np.percentile(dist,90)),
                           distal_extent_error_px=float(abs(np.percentile(span,98.5)-np.linalg.norm(far[i]-near[i])))))
    result = dict(source_sha256=doc['source_sha256'], parameter_sha256=_sha256(path),
                  camera_sha256=str(p['camera_sha256']),source_readings=reads.name,
                  reads_sha256=_sha256(reads), rows=report)
    folder = path.with_suffix('')
    folder.mkdir(exist_ok=True)
    dump(folder/'visible_glove_review.json',result)
    return result
