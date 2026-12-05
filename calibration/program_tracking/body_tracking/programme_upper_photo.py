"""Fit visible facial surfaces, arms and torso to native cropped and full views."""
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_film_articulation import facial_material, face_points
from .programme_ice_brush import materials, surface
from .programme_mask_fit import mesh_samples
from .programme_motion_overlay import camera_nodes, optical
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_ik import swing
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices


def review(camera, motion, reads):
    doc = json.loads(reads.read_text(encoding='utf8'))
    if doc['source_sha256'] != str(motion.packet['source_sha256']):
        raise ValueError('Portrait checks and trajectory must use the same original')
    marks = doc['checks']
    clock = motion.packet['pts']
    ii = np.searchsorted(clock,[r['pts'] for r in marks])
    np.testing.assert_array_equal(clock[ii],[r['pts'] for r in marks])
    np.testing.assert_array_equal(camera.shot_ids[ii],[r['shot'] for r in marks])
    materials = facial_material(motion.packet)
    samples = []
    for fraction, optics in zip((-.5,0,.5),camera_nodes(camera)):
        t = np.clip(motion.times[ii]+fraction*camera.readout_times(ii),motion.times[0],motion.times[-1])
        state = motion(t)
        face = face_points(state,motion.packet,materials)
        observed = np.concatenate((face[:,[0,6]],state['joints'][:,[20,21]]),axis=1)
        samples.append(optical(observed,optics,ii,camera.info['metres_per_scene_unit']))
    lo,mid,hi = samples
    uv = mid
    for _ in range(3):
        row = np.clip(2*uv[:,:,1:]/1079-1,-1,1)
        uv = mid+.5*row*(hi-lo)+.5*row**2*(hi+lo-2*mid)
    lookup = {'nose':0,'crown':1,'left_wrist':2,'right_wrist':3}
    readings = []
    for k,mark in enumerate(marks):
        point = uv[k,lookup[mark['part']]]
        readings.append(dict(**mark,projected_uv=point.tolist(),error_px=float(np.linalg.norm(point-mark['uv']))))
    return readings


def raised_arm(reg, out, path, reads, version):
    """Recover an extended arm across a cut from the visible elbow and wrist in each camera."""
    import torch
    doc = json.loads(reads.read_text(encoding='utf8'))
    record,clock,_,camera = calibration(reg)
    fn = ProgrammeMotion(path)
    p = fn.packet
    np.testing.assert_array_equal(clock,p['pts'])
    if not (doc['source_sha256']==record['source']['sha256']==str(p['source_sha256'])
            and str(p['camera_sha256'])==record['camera']['sha256']):
        raise ValueError('Raised arm observations belong to another source or camera')
    segment = next(r for r in doc['regions'] if 'raised_arm' in r)['raised_arm']
    a,b = segment['range']
    side = ('left','right').index(segment['side'])
    ii = np.flatnonzero((fn.times>=a)&(fn.times<=b))
    t = fn.times[ii]
    F = [16+side,18+side,20+side]
    positions = fn(t)
    j,g = positions['joints'],positions['rotations']
    shoulder = j[:,F[0]]
    prior = np.diff(j[:,F],axis=1)
    lengths = np.linalg.norm(prior,axis=2,keepdims=True)
    original = prior/lengths
    image = []
    for shot in dict.fromkeys(camera.shot_ids[ii]):
        group = ii[camera.shot_ids[ii]==shot]
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:
            ix = np.searchsorted(z['pts'],clock[group])
            np.testing.assert_array_equal(z['pts'][ix],clock[group])
            if str(z['source_sha256'])!=doc['source_sha256']:raise ValueError('Wrong native arm detector source')
            image.extend(z['whole'][ix][:,[7+side,9+side]])
    image = np.asarray(image)
    reserved = np.isin(clock[ii],[row['pts'] for row in doc['checks']])
    ok = (image[:,:,2]>1.8)&np.isfinite(image).all(2)&((image[:,:,:2]>2)&(image[:,:,:2]<[1917,1077])).all(2)
    ok[reserved] = False
    for k in np.flatnonzero(reserved):
        for h in range(2):
            use = ok[:,h]&~reserved&(camera.shot_ids[ii]==camera.shot_ids[ii[k]])&(abs(t-t[k])<=.09)
            if use.sum()<3:continue
            X = np.c_[np.ones(use.sum()),t[use]-t[k]]
            Y = image[use,h,:2]
            line = np.linalg.lstsq(X,Y,rcond=None)[0]
            if np.linalg.norm(Y-X@line,axis=1).max()<4:
                image[k,h,:2] = line[0]
                ok[k,h] = True
    def T(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')
    scale = camera.info['metres_per_scene_unit']
    orig_xyz = j[:,F[1:]]
    projected,jac = camera.with_jacobian(orig_xyz/scale,ii)
    # Measure the parent's material projection including rolling exposure, then
    # evaluate the derivative of this small world-space arm correction.
    samples=[]
    for f,cam in zip((-.5,0,.5),camera_nodes(camera)):
        state=fn(np.clip(t+f*camera.readout_times(ii),fn.times[0],fn.times[-1]))
        samples.append(optical(state['joints'][:,F[1:]],cam,ii,scale))
    lo,mid,hi = samples
    uv = projected
    for _ in range(3):
        row = np.clip(2*uv[:,:,1:]/1079-1,-1,1)
        uv = mid+.5*row*(hi-lo)+.5*row**2*(hi+lo-2*mid)
    src,w = T(np.nan_to_num(image[:,:,:2])),T(ok)
    U,J,x0 = T(uv),T(jac/scale),T(orig_xyz)
    off = T(camera.readout_times(ii)[:,None,None]*(uv[:,:,1:]/1079-.5).clip(-.5,.5))
    initial,L,A = T(original),T(lengths),T(shoulder)
    weight = ease((t-a)/.12)
    if ii[-1]+1<len(clock):weight *= ease((b-t)/.12)
    fade = T(weight[:,None,None])
    params = torch.nn.Parameter(torch.zeros_like(initial))
    opt = torch.optim.Adam([params],lr=.025)
    for it in range(400):
        directions = torch.nn.functional.normalize(initial+params*fade,dim=2)
        X = A[:,None]+torch.cumsum(directions*L,dim=1)
        delta = X-x0
        rate = torch.gradient(delta,spacing=.02,dim=0)[0]
        pixels = U+(J@(delta+rate*off)[...,None])[...,0]
        error = ((pixels-src)/3.0).square().sum(2)
        cost = (error*w).sum()/w.sum().clamp_min(1)
        cost += .40*(torch.diff(X,n=2,dim=0)/.008).square().mean()
        cost += .50*(torch.diff(X,n=3,dim=0)/.009).square().mean()
        cost += .18*((delta/.075).square()).mean()
        if it==399:break
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        if it in (210,310,360):opt.param_groups[0]['lr']*=.48
    target = directions.detach().cpu().numpy()
    upper = swing(original[:,0],target[:,0])@g[:,F[0]]
    lower = swing(original[:,1],target[:,1])@g[:,F[1]]
    adjusted = np.stack((g[:,p['parents'][F[0]]].transpose(0,2,1)@upper,
                         upper.transpose(0,2,1)@lower,lower.transpose(0,2,1)@g[:,F[2]]),axis=1)
    q = p['local_quaternion'].copy()
    moved = make_quat(adjusted)
    q[np.ix_(ii,F)] = moved*np.where((moved*q[np.ix_(ii,F)]).sum(2,keepdims=True)<0,-1,1)
    dest = path.with_name(version+'.npz')
    update = dict(p,local_quaternion=q,raised_arm_reads_sha256=_sha256(reads),raised_arm_parent_sha256=_sha256(path))
    ProgrammeMotion(update)
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'raised_arm_cut_reprojection',path=str(dest),checks=review(camera,ProgrammeMotion(dest),reads))
    return dest


def fit(reg, out, path, reads, version):
    import torch
    from torch.nn.functional import grid_sample
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(value):
        return torch.as_tensor(np.asarray(value), device='cuda', dtype=torch.float32)

    rec, clock, shots, cam = calibration(reg)
    notes = json.loads(reads.read_text(encoding='utf8'))
    motion = ProgrammeMotion(path)
    p = motion.packet
    np.testing.assert_array_equal(clock, p['pts'])
    if not (str(p['source_sha256']) == notes['source_sha256'] == rec['source']['sha256']
            and str(p['camera_sha256']) == rec['camera']['sha256']):
        raise ValueError('Portrait, motion and camera must belong to the same film')
    scale = cam.info['metres_per_scene_unit']
    cameras = camera_nodes(cam)
    q = p['local_quaternion'].copy()
    pelvis = p['pelvis_world_m'].copy()
    parents = p['parents'][:22]
    depth = np.zeros(22,int)
    for k in range(1,22):
        depth[k] = 1+depth[parents[k]]
    levels = [np.flatnonzero(depth == k) for k in range(max(depth)+1)]
    blocks = [(child, np.searchsorted(levels[k],parents[child]), T(p['rest'][child]-p['rest'][parents[child]]))
              for k,child in enumerate(levels[1:])]
    order = np.argsort(np.concatenate(levels))
    material = facial_material(p)
    hand_material = materials(p,0,1)
    ids, off, wt = mesh_samples(p['betas'],p['rest'],360)
    upper = np.isin(ids[:,0],[3,6,9,12,13,14,15,16,17,18,19,20,21]) & (ids<22).all(1)
    ids, off, wt = ids[upper], T(off[upper]), T(wt[upper])
    edit = [3,6,9,12,13,14,15,16,17,18,19,20,21]
    active = np.zeros((22,1))
    active[edit] = 1
    results = []
    matte_hashes = []
    for shot in shots:
        matte_hashes.append(_sha256(out/'subject_review'/(shot+'_wide_mask.npz')))
    for region in notes['regions']:
        start, end = region['range']
        ii = np.flatnonzero((motion.times>=start)&(motion.times<=end))
        t = motion.times[ii]
        state = motion(t)
        face = face_points(state,p,material)
        head = state['rotations'][:,15].transpose(0,2,1)
        offset = T((head[:,None]@(face-state['joints'][:,15,None])[...,None])[...,0])
        # Infer the position of the lowest point of the posed glove from the full
        # finger/hand shape. Other degrees of freedom of the hand retain the parent fit.
        contact_skin = surface(state,p,hand_material)
        hand, knee = np.split(contact_skin,[hand_material[3]],axis=1)
        palm_off = T((state['rotations'][:,20,None].transpose(0,1,3,2)@
                    (hand-state['joints'][:,20,None])[...,None])[...,0])
        knee_off = T((state['rotations'][:,5,None].transpose(0,1,3,2)@
                    (knee-state['joints'][:,5,None])[...,None])[...,0])
        raw, field, rois, quality, head_top = [], [], [], [], []
        for shot in dict.fromkeys(cam.shot_ids[ii]):
            sub = ii[cam.shot_ids[ii] == shot]
            with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z, np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as matte:
                sel = np.searchsorted(z['pts'],clock[sub])
                np.testing.assert_array_equal(z['pts'][sel],clock[sub])
                np.testing.assert_array_equal(matte['pts'][sel],clock[sub])
                if not bool(matte['actor_prompts']) or str(matte['source_sha256']) != notes['source_sha256']:
                    raise ValueError('Native subject outline has the wrong binding')
                raw.extend(z['whole'][sel,:11])
                rois.extend(matte['roi'][sel])
                quality.extend(matte['quality'][sel])
                for bits,box in zip(matte['mask_bits'][sel],matte['roi'][sel]):
                    seg = np.unpackbits(bits,axis=1)
                    field.append(cv2.distanceTransform(1-seg,cv2.DIST_L2,3))
                    yy,xx = np.nonzero(seg)
                    if len(xx):
                        crown = np.median(xx[yy <= yy.min()+2])
                        head_top.append(box[:2]+np.array([crown, yy.min()])*box[2]/len(seg))
                    else:
                        head_top.append([0,0])
        raw = np.asarray(raw)
        good = np.isfinite(raw).all(2) & ((raw[:,:,:2]>2)&(raw[:,:,:2]<[1917,1077])).all(2)
        for hidden_shot,features in region.get('hidden_points',{}).items():
            good[np.ix_(np.flatnonzero(cam.shot_ids[ii]==hidden_shot),features)] = False
        selected = [r for r in notes['checks'] if clock[ii[0]]<=r['pts']<=clock[ii[-1]]]
        reserve = np.isin(clock[ii],[r['pts'] for r in selected])
        w = good*np.clip((raw[:,:,2]-.9)/2.7,0,1)
        measured = np.nan_to_num(raw[:,:,:2])
        w[reserve] = 0
        # Interpolate/extrapolate only from nearby non-reserved source exposures
        # inside the same camera shot; a cut must never interpolate image space.
        for row in np.flatnonzero(reserve):
            nearby = (abs(t-t[row])<=.081)&(cam.shot_ids[ii]==cam.shot_ids[ii[row]])&~reserve
            for part in range(11):
                sel = np.flatnonzero(nearby&(w[:,part]>.45))
                if len(sel)<3: continue
                basis = np.column_stack((np.ones(len(sel)),t[sel]-t[row]))
                coef = np.linalg.lstsq(basis,measured[sel,part],rcond=None)[0]
                if np.linalg.norm(measured[sel,part]-basis@coef,axis=1).max()<3.5:
                    measured[row,part] = coef[0]
                    w[row,part] = .65*np.median(w[sel,part])
        observed,w = T(measured),T(w)
        field, roi = T(np.asarray(field)[:,None]), T(rois)
        mq = T(np.clip((np.asarray(quality)-.55)/.3,0,1)*(~reserve))
        crown_goal = T(head_top)
        template = 'slide_template_s' in region
        initial = quat_matrices(q[ii,:22])
        variable = active.copy()
        if template:
            anchor = np.argmin(abs(t-region['slide_template_s']))
            fade = ease((t-t[anchor]+.10)/.17)
            diff = initial.transpose(0,1,3,2)@initial[anchor]
            axis = Rotation.from_matrix(diff.reshape(-1,3,3)).as_rotvec().reshape(len(t),22,3)
            initial = initial@Rotation.from_rotvec((fade[:,None,None]*axis).reshape(-1,3)).as_matrix().reshape(initial.shape)
            variable[[0,1,2,4,5,7,8]] = 1
            variable = np.repeat(variable,3,axis=1)
            variable[[4,5],1:] = 0
            with np.load(out/region['runner_trace']) as z:
                if str(z['source_sha256']) != notes['source_sha256'] or str(z['reads_sha256']) != _sha256(reg.with_name(region['runner_reads'])):
                    raise ValueError('Terminal edge evidence differs')
                seen = np.isin(clock[ii],z['pts'])
                sel = np.searchsorted(z['pts'],clock[ii][seen])
                edge = T(z['target'][sel])
                edge_weight = T(z['strength'][sel])
            mount = T(p['mount_local_m'][0,[5,3]])
        mask = T(variable)
        base = T(initial)
        root = T(p['pelvis_world_m'][ii])
        camdata = [(T(s['rotation'][ii]),T(s['centre'][ii]*scale),
                   T(np.stack([s[k][ii] for k in ('fx','fy','cx','cy','k1','k2','p1','p2')],1))) for s in cameras]
        readout = T(cam.readout_times(ii))[:,None,None]
        envelope = np.ones(len(t))
        if ii[0]>0: envelope *= ease((t-start)/.14)
        if ii[-1]+1<len(clock): envelope *= ease((end-t)/.14)
        blend = T(envelope[:,None,None])
        theta = torch.nn.Parameter(torch.zeros_like(base[:,:,:,0]))
        shift = torch.nn.Parameter(torch.zeros_like(root),requires_grad=template)
        opt = torch.optim.Adam([theta,shift] if template else [theta],lr=.026)
        def project(points, camera):
            R,C,params = camera
            xyz = (R[:,None]@(points-C[:,None])[...,None])[...,0]
            x,y = (xyz[:,:,:2]/xyz[:,:,2:]).unbind(2)
            fx,fy,cx,cy,k1,k2,p1,p2 = params[:,None].unbind(2)
            r = x*x+y*y
            d = 1+r*(k1+k2*r)
            return torch.stack((fx*(x*d+2*p1*x*y+p2*(r+2*x*x))+cx,
                                fy*(y*d+p1*(r+2*y*y)+2*p2*x*y)+cy),2)
        def posed():
            local = base@axis_angle_to_matrix(theta*mask*blend)
            j, g = [root[:,None]+shift[:,None]*blend], [local[:,:1]]
            for child,prev,delta in blocks:
                parent = g[-1][:,prev]
                j.append(j[-1][:,prev]+(parent@delta[...,None])[...,0])
                g.append(parent@local[:,child])
            j, g = torch.cat(j,1)[:,order], torch.cat(g,1)[:,order]
            face = j[:,15,None]+(g[:,15,None]@offset[...,None])[...,0]
            skin = ((j[:,ids]+(g[:,ids]@off[...,None])[...,0])*wt[...,None]).sum(2)
            pts = torch.cat((face[:,:5],j[:,[16,17,18,19,20,21]],face[:,6:7],skin),1)
            if template:
                runner = j[:,7,None]+(g[:,7,None]@mount[...,None])[...,0]
                pts = torch.cat((pts,runner),1)
            half = torch.gradient(pts,spacing=.02,dim=0)[0]*readout*.5
            lo,mid,hi = [project(x,c) for x,c in zip((pts-half,pts,pts+half),camdata)]
            uv = mid
            for _ in range(3):
                row = (2*uv[:,:,1:]/1079-1).clamp(-1,1)
                uv = mid+.5*row*(hi-lo)+.5*row.square()*(hi+lo-2*mid)
            hand = j[:,20,None]+(g[:,20,None]@palm_off[...,None])[...,0]
            return local,j,g,uv,hand
        # Use the same measurements for both sides of each shot cut, while
        # differentiating the athlete in the common rink coordinate system.
        best = np.inf
        iterations = 650 if template else 340
        for it in range(iterations):
            local,j,g,uv,hand = posed()
            dist = (uv[:,:11]-observed).square().sum(2)
            loss = 3.8*(w*((1+dist/25).sqrt()-1)).sum()/w.sum().clamp_min(1)
            if template:
                wrist_w = w[:,9:11]
                loss += 3.5*(wrist_w*((1+dist[:,9:11]/16).sqrt()-1)).sum()/wrist_w.sum().clamp_min(1)
            contour_uv = uv[:,11:-2] if template else uv[:,11:]
            grid = 2*(contour_uv-roi[:,None,:2])/roi[:,None,2:]-1
            outside = grid_sample(field,grid[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]*roi[:,2:]/field.shape[-1]
            valid = ((contour_uv>2)&(contour_uv<T([1917,1077]))).all(2)
            loss += .85*(mq[:,None]*valid*(torch.sqrt(1+(outside/5).square())-1)).mean()
            rot_step = local[:-1].transpose(-1,-2)@local[1:]
            loss += .4*torch.diff(rot_step,dim=0).square().sum((-1,-2)).mean()/.035**2
            loss += .40*(torch.diff(j[:,[15,18,19,20,21]],n=2,dim=0)/.006).square().mean()
            loss += .19*(theta/.26).square().mean()
            if 'left_palm_on_ice_from' in region:
                touch = T(ease((t-region['left_palm_on_ice_from']+.03)/.08))
                loss += 2.3*(touch*(hand[:,:,2].amin(1)/.007)**2).mean()
            if template:
                edge_error = (uv[seen,-2:]-edge).square().sum(2)
                loss += 3.5*(edge_weight*((1+edge_error/9).sqrt()-1)).sum()/edge_weight.sum().clamp_min(1)
                kz = j[:,5,2]+(g[:,5,None,2,:]*knee_off).sum(2).amin(1)
                loss += 2.5*(kz/.011).square().mean()
                loss += .45*(torch.diff(j[:,0],n=2,dim=0)/.0025).square().mean()
                loss += .10*(shift/.28).square().mean()
                move = (rot_step[:,[0,1,2,4,5,7,8]]-torch.eye(3,device='cuda')).square().sum((-1,-2))
                loss += .45*(T(fade[1:,None])*move/.025**2).mean()
                loss += .55*(torch.diff(j[:,[7,8]],n=2,dim=0)/.003).square().mean()
            if 'opening_hold_until' in region:
                hold = T(1-ease((t-region['opening_hold_until']+.12)/.14))
                loss += .4*(hold[1:,None,None]*(torch.diff(j[:,[16,17,18,19,20,21]],dim=0)/.0035).square()).mean()
            if 'head_highest_until' in region:
                highest = mq*T(t<=region['head_highest_until'])*(crown_goal[:,1]>3)
                delta_top = (uv[:,11]-crown_goal)/T([16.,5.])
                loss += 3.8*(highest*(torch.sqrt(1+delta_top.square().sum(1))-1)).sum()/highest.sum().clamp_min(1)
            value = float(loss.detach())
            if value<best:
                best = value
                saved = local.detach().cpu().numpy()
                saved_root = j[:,0].detach().cpu().numpy()
                check_uv = uv[:,:12].detach().cpu().numpy()
            if it+1==iterations:break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if it in [int(iterations*r) for r in (.52,.75,.90)]:opt.param_groups[0]['lr'] *= .45
        updated = make_quat(saved)
        sign = np.where((updated*q[ii,:22]).sum(2,keepdims=True)<0,-1,1)
        changed = np.flatnonzero(variable.any(axis=1))
        q[np.ix_(ii,changed)] = (updated*sign)[:,changed]
        if template:
            moved = ii[envelope>0]
            pelvis[moved] = saved_root[envelope>0]
        for row in selected:
            k = np.searchsorted(clock[ii],row['pts'])
            if clock[ii[k]] != row['pts'] or cam.shot_ids[ii[k]] != row['shot']:raise ValueError('Unknown check exposure')
            feature = dict(nose=0,crown=11,left_wrist=9,right_wrist=10)[row['part']]
            results.append(dict(**row,predicted=check_uv[k,feature].tolist(),error_px=float(np.linalg.norm(check_uv[k,feature]-row['uv']))))
    destination = path.with_name(version+'.npz')
    write_packet(destination,**dict(p,local_quaternion=q,pelvis_world_m=pelvis,extended_source=True,source_outline_digests=np.asarray(matte_hashes),
                 upper_photo_sha256=_sha256(reads),upper_photo_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(destination.with_name(version+'_phase.npz'),**dict(z))
    log(out,'source_face_and_upper_body',path=str(destination),checks=results)
    return destination
