"""Start a shot-local SMPL-X fit on a registered programme's own source clock."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .action_clip_input import _official_frames, _sha256, camera25_from_snapshot
from .programme_camera import ProgrammeCamera
from .programme_seed import log, read_binding, write_packet


def prepare(cache, name, frames, record, cam, pixels, *, parity=0, exmr_bridge=None):
    from .body_prior import _bbox_to_rect_xys, _rectified_crop
    from .camera_bridge import native_to_rectified, rectified_intrinsics

    pts = pixels['pts']
    if parity not in (0, 1):
        raise ValueError('Expected an even or odd exposure sequence')
    slots = np.arange(parity, len(pts), 2)
    raw_boxes = pixels['boxes']
    good_box = np.isfinite(raw_boxes).all(axis=1)
    if not good_box.any():
        raise ValueError(f'{name} has no source athlete boxes')
    boxes = np.column_stack([np.interp(slots, np.flatnonzero(good_box), col[good_box])
                             for col in raw_boxes.T])
    use = frames[slots]
    cameras = camera25_from_snapshot({k: v[use] for k, v in cam.midpoint.items()})
    crops, joints, rect_boxes, intrinsics, fractions = [], [], [], [], []
    for j, (_, img) in enumerate(_official_frames(record['source']['path'], pts[slots])):
        camera = cameras[j]
        box = _bbox_to_rect_xys(boxes[j], camera)
        if box is None:
            raise ValueError(f'Invalid rectified crop at PTS {pts[slots[j]]}')
        rgb, fraction, _ = _rectified_crop(img, camera, box)
        raw = pixels['raw'][slots[j]]
        usable = np.isfinite(raw).all(1) & (raw[:, 2] >= .25) & np.any(raw[:, :2] != 0, axis=1)
        obs = np.zeros((17, 3), np.float32)
        if usable.any():
            mapped, good = native_to_rectified(raw[usable, :2], camera)
            ix = np.flatnonzero(usable)[good]
            obs[ix, :2], obs[ix, 2] = mapped[good], raw[ix, 2]
        crops.append(rgb)
        fractions.append(fraction)
        joints.append(obs)
        rect_boxes.append(box)
        intrinsics.append(rectified_intrinsics(camera))
    write_packet(cache, source_pts=pts[slots], rgb_crop256=crops, rect_coco17=joints,
                 bbox_rect_xys=rect_boxes, K_rect=intrinsics, R_w2c=cam.midpoint['rotation'][use],
                 crop_valid_fraction=fractions, bbox_inferred=~good_box[slots])
    if exmr_bridge is not None:
        write_packet(exmr_bridge, source_pts=pts[slots], shot_ids=np.full(len(slots),name),
                     camera25=cameras, roi_native_xyxy=boxes, rect_coco17=joints,
                     K_rect=intrinsics, R_w2c=cam.midpoint['rotation'][use],
                     bbox_inferred=~good_box[slots], source_mapping_missing=~good_box[slots],
                     source_video_sha256=record['source']['sha256'])


def native_rotations(prior_pts, angles, pts):
    values = np.reshape(angles, (len(prior_pts), -1, 3))
    times = np.clip(pts, prior_pts[0], prior_pts[-1])
    return np.stack([Slerp(prior_pts, Rotation.from_rotvec(j))(times).as_rotvec()
                     for j in values.transpose(1, 0, 2)], axis=1)


def refine(output, camera, pts, ids, shots, record, samples, shoe_tracks, reviewed_source,
           *, shared_betas=None, destination=None, prior_directory=None,
           use_seed_parent=True, log_directory=None):
    from .body_prior import _upstream_runtime
    torch = _upstream_runtime()
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17, batch_rigid_transform_v2
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

    torch.set_grad_enabled(True)
    model = SmplxLiteCoco17().cuda().eval()
    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device='cuda')
    def array(value):
        return value.detach().cpu().numpy()

    priors = {}
    for name in shots:
        with np.load((prior_directory or output) / name / 'camera_prior.npz') as z:
            priors[name] = dict(z)
    beta = (np.median(np.concatenate([d['betas'] for d in priors.values()]), axis=0)
            if shared_betas is None else np.asarray(shared_betas, dtype=np.float32))
    if beta.shape != (10,) or not np.isfinite(beta).all():
        raise ValueError('Expected ten finite shared SMPL-X shape coefficients')
    body_binding = dict(body_scale_status='uncalibrated',
                        body_shape_source='network_beta_median' if shared_betas is None else 'provided_shared_betas')
    skeleton = model.get_skeleton(tensor(beta))
    # Build an anatomically seated rigid figure-skate mount from this subject's neutral SMPL-X foot surface.
    from .coupled_bundle_builder import auto_skate_geom_from_smplx, build_whole_skate_from_rig
    from .programme_world_motion import shaped_body
    rest_neutral = shaped_body(beta)['rest']
    mount = tensor(build_whole_skate_from_rig(beta, rest_neutral, auto_skate_geom_from_smplx(beta, rest_neutral))['mount_local_m'])
    scale = camera.info['metres_per_scene_unit']
    for name, prior in priors.items():
        frames = np.flatnonzero(ids == name)
        clock = pts[frames]
        with np.load(output/(name+'_pixels.npz')) as z:
            raw = z['raw']
        p = prior['pts']
        pose0 = tensor(native_rotations(p, prior['body_pose'], clock))
        orient0 = tensor(native_rotations(p, prior['global_orient'], clock)[:,0])
        trans0 = tensor(np.column_stack([np.interp(clock,p,v) for v in prior['transl'].T]))
        C = tensor(camera.midpoint['centre'][frames] * scale)
        R = tensor(camera.midpoint['rotation'][frames])
        roi = camera.cameras[name]
        weights = tensor(np.where(np.isfinite(raw).all(2) & (raw[:,:,2] >= .25) &
                                  np.any(raw[:,:,:2]!=0,axis=-1), raw[:,:,2], 0))
        obs = tensor(np.nan_to_num(raw[:,:,:2]))
        n = len(frames)
        ss = []
        for s in samples:
            if s['shot'] != name:
                continue
            index = np.flatnonzero(clock == s['pts'])
            if len(index) != 1:
                raise ValueError('Blade sample outside registered source clock')
            ss.append((int(index[0]), ['left','right'].index(s['foot']), tensor(s['segment']), s))
        track_rows,track_feet,track_xy = [],[],[]
        shoe_input = {}
        if shoe_tracks:
            folder = output / name / 'shoe_evidence'
            tracks = json.loads((folder/'tracks.json').read_text(encoding='utf8'))
            with np.load(folder/'wholebody.npz') as z:
                np.testing.assert_array_equal(z['pts'],clock)
                if str(z['source_sha256']) != record['source']['sha256']:
                    raise ValueError('Shoe landmark source mismatch')
                whole = z['raw'][:,:23]
            np.testing.assert_array_equal([row['pts'] for row in tracks['rows']],clock)
            for i,row in enumerate(tracks['rows']):
                for f,item in enumerate(row['feet']):
                    if item['status']!='tracked_candidate' or f not in item['navigation_labels']:
                        continue
                    curve=np.asarray(item['curve_uv'])
                    good = whole[i,17+3*f:20+3*f]
                    other = whole[i,20-3*f:23-3*f]
                    if min(good[:,2])<.35:
                        continue
                    centre=curve.mean(0)
                    foot_centre=good[:,:2].mean(0)
                    distal=foot_centre-whole[i,15+f,:2]
                    # A tracked boot seam can have excellent forward/backward flow.
                    # Keep a runner only on the distal side of the visible shoe.
                    if (centre-foot_centre)@distal < .16*(distal@distal):
                        continue
                    if (min(other[:,2])>.35 and np.linalg.norm(centre-good[:,:2].mean(0))+3
                            >=np.linalg.norm(centre-other[:,:2].mean(0))):
                        continue
                    track_rows.append(i)
                    track_feet.append(f)
                    track_xy.append(curve[[3,8,13]])
            shoe_input=dict(tracks_sha256=_sha256(folder/'tracks.json'),wholebody_sha256=_sha256(folder/'wholebody.npz'))
            trace_xy=tensor(np.array(track_xy).reshape(-1,3,2))
            trace_frame=torch.tensor(track_rows,dtype=torch.long,device='cuda')
            trace_foot=torch.tensor(track_feet,dtype=torch.long,device='cuda')
            whole_body=whole[:,:17]
            whole_valid=np.isfinite(whole_body).all(2)&(whole_body[:,:,2]>=.35)
            body_sizes=np.nanmax(raw[:,:,:2],axis=1)-np.nanmin(raw[:,:,:2],axis=1)
            agree=np.linalg.norm(whole_body[:,:,:2]-raw[:,:,:2],axis=2)<.10*body_sizes.max(1)[:,None]
            whole_weight=tensor(np.where(whole_valid & agree,whole_body[:,:,2],0))
            whole_target=tensor(np.nan_to_num(whole_body[:,:,:2]))
            footmarks=whole[:,17:23].reshape(n,2,3,3)
            boot_target=tensor(np.nan_to_num(np.stack((footmarks[:,:,:2,:2].mean(2),footmarks[:,:,2,:2]),axis=2)))
            boot_weights=tensor(np.nan_to_num(np.stack((footmarks[:,:,:2,2].min(2),footmarks[:,:,2,2]),axis=2)))
            boot_weights=boot_weights*(boot_weights>.4)
            # Start with the source-fitted body. Add footwear evidence as a refinement.
            parent = output/(name+'_smplx_skates.npz')
            if use_seed_parent and (parent.is_file() or destination is None):
                with np.load(parent) as z:
                    np.testing.assert_array_equal(z['pts'],clock)
                    np.testing.assert_allclose(z['betas'],beta)
                    if str(z['camera_sha256'])!=record['camera']['sha256'] or str(z['source_sha256'])!=record['source']['sha256']:
                        raise ValueError('Body seed source or camera differs')
                    pose0=tensor(z['body_pose'])
                    orient0=tensor(z['global_orient_incam'])
                    trans0=tensor(z['transl_incam'])
                shoe_input['parent_sha256']=_sha256(parent)
        log(log_directory or output,'seed_source_factors',shot=name,tracked_foot_exposures=len(track_xy),
            tracked_left=track_feet.count(0),tracked_right=track_feet.count(1),**shoe_input)

        class NativeProjection(torch.autograd.Function):
            @staticmethod
            def forward(ctx, xyz):
                uv,jac = roi.with_jacobian(array(xyz).astype(float)/scale,np.arange(n))
                ctx.save_for_backward(tensor(jac/scale))
                return tensor(uv)
            @staticmethod
            def backward(ctx, grad):
                return torch.einsum('nji,njik->njk',grad,ctx.saved_tensors[0])

        # Optimise smooth corrections to the network's rotations and translation;
        # the prior still supplies every real 25 Hz pose between the control knots.
        import torch.nn.functional as F
        knots = list(range(0, n, 4))
        if knots[-1] != n-1:
            knots.append(n-1)
        idx = np.minimum(np.searchsorted(knots, np.arange(n),side='right')-1,len(knots)-2)
        ix = torch.tensor(idx,device='cuda')
        mix = tensor((np.arange(n)-np.array(knots)[idx])/np.diff(knots)[idx])[:,None]
        variables = torch.zeros(len(knots),69,device='cuda',requires_grad=True)
        def geometry():
            d = variables[ix]*(1-mix)+variables[ix+1]*mix
            pose_delta = d[:,6:].reshape(n,21,3)
            if shoe_tracks:
                pose = matrix_to_axis_angle(axis_angle_to_matrix(pose0) @ axis_angle_to_matrix(pose_delta))
                orient = matrix_to_axis_angle(axis_angle_to_matrix(orient0) @ axis_angle_to_matrix(d[:,3:6]))
            else:
                pose, orient = pose0+pose_delta, orient0+d[:,3:6]
            trans = trans0*(1+d[:,2:3]) + F.pad(d[:,:2],(0,1))
            angles = torch.cat([orient,pose.reshape(n,63),model.other_default_pose.expand(n,-1)],1)
            rot = axis_angle_to_matrix(angles.reshape(n,55,3))
            j,transforms = batch_rigid_transform_v2(rot,skeleton.expand(n,-1,-1),model.parents)
            j = j+trans[:,None]
            skate = j[:,[7,8],None]+torch.einsum('nfij,fkj->nfki',transforms[:,[7,8],:3,:3],mount)
            coco = model(pose.reshape(n,63),tensor(beta),orient,trans)
            local = torch.cat([coco,j,skate.flatten(1,2)],1)
            world = C[:,None]+torch.einsum('nji,nkj->nki',R,local)
            return pose,orient,trans,world
        def blade_dist(uv, index, foot, segment):
            line = uv[index,17+foot*6+3:17+foot*6+6]
            a,b = line[:-1],line[1:]
            delta = b-a
            v = segment[:,None,:]-a
            t = ((v*delta).sum(-1)/delta.square().sum(-1).clamp(min=1e-4)).clamp(0,1)
            return ((v-t[:,:,None]*delta).square().sum(-1)+1e-6).min(dim=1).values.sqrt()
        def evaluate():
            pose,orient,trans,world = geometry()
            uv = NativeProjection.apply(torch.cat([world[:,:17],world[:,72:]],1))
            dist = ((uv[:,:17]-obs).square().sum(-1)+1e-6).sqrt()
            target = torch.zeros_like(dist)
            body = (F.smooth_l1_loss(dist,target,reduction='none',beta=8)*weights).sum()/weights.sum().clamp(min=1)
            train = [blade_dist(uv,i,f,seg) for i,f,seg,s in ss if s.get('role')!='check']
            rail = torch.cat(train).mean() if train else body*0
            weak = body*0
            if shoe_tracks:
                extra=((uv[:,:17]-whole_target).square().sum(-1)+1e-6).sqrt()
                weak=.35*(F.smooth_l1_loss(extra,torch.zeros_like(extra),beta=8,reduction='none')*
                          whole_weight).sum()/whole_weight.sum().clamp(min=1)
                boot_uv=uv[:,17:].reshape(n,2,6,2)[:,:,1:3]
                boot_d=((boot_uv-boot_target).square().sum(-1)+1e-6).sqrt()
                weak=weak+.55*((12*torch.log1p(boot_d/12))*boot_weights).sum()/boot_weights.sum().clamp(min=1)
                if len(track_xy):
                    runner=uv[:,17:].reshape(n,2,6,2)[trace_frame,trace_foot,3:]
                    a,b=runner[:,:-1],runner[:,1:]
                    diff=b-a
                    v=trace_xy[:,:,None]-a[:,None]
                    t=((v*diff[:,None]).sum(-1)/diff.square().sum(-1)[:,None].clamp(min=1e-4)).clamp(0,1)
                    distance=((v-t[:,:,:,None]*diff[:,None]).square().sum(-1)+1e-6).min(2).values.sqrt()
                    # Bounded influence for a tracked crease, reflection or identity error.
                    weak=weak+1.25*(12*torch.log1p(distance/12)).mean()
            support = [world[i,72+f*6+4,2] for i,f,seg,s in ss
                       if s.get('soft_support') and s.get('role')!='check']
            height = torch.stack(support) if support else body[None]*0
            ice = (height.abs()-.05).clamp(min=0).mean()
            if shoe_tracks:
                rail_height=world[:,72:].reshape(n,2,6,3)[:,:,3:,2]
                ice=ice+(-rail_height.amin((1,2))-.05).clamp(min=0).mean()*3
            smooth = (variables[2:]+variables[:-2]-2*variables[1:-1]).square().mean()
            regular = 12*variables[:,3:].square().mean()+25*smooth+2*variables[:,2].square().mean()
            return body+rail*.55+ice*20+regular+weak, (body,rail,ice,regular,weak), uv, dist
        def score(uv,dist):
            d=array(dist); w=array(weights)>0
            def summary(x):
                return dict(count=int(x.size),p50_px=float(np.median(x)),p90_px=float(np.percentile(x,90))) if x.size else dict(count=0)
            return dict(body=summary(d[w]),left_ankle=summary(d[:,15][w[:,15]]),
                        right_ankle=summary(d[:,16][w[:,16]]),blade_samples=[
                            dict(pts=int(clock[i]),foot=s['foot'],role=s.get('role','fit'),
                                 mean_distance_px=float(blade_dist(uv,i,f,seg).mean())) for i,f,seg,s in ss])
        with torch.no_grad():
            initial,_,uv0,d0=evaluate()
            before=score(uv0,d0)
        # First-pass image-conditioned initialisation, not the production LM convergence test.
        opt=torch.optim.Adam([variables],lr=.007)
        best=float(initial); best_state=variables.detach().clone()
        for step in range(81):
            opt.zero_grad()
            loss,parts,_,_=evaluate()
            value=float(loss.detach())
            if not np.isfinite(value):
                raise ValueError('Non-finite body seed')
            if value < best:
                best=value;best_state=variables.detach().clone()
            if step%10==0:
                log(log_directory or output,'seed_image_update',shot=name,step=step,objective=value,best=best,
                    body_px=float(parts[0].detach()),blade_px=float(parts[1].detach()),
                    soft_ice_penalty_m=float(parts[2].detach()),prior=float(parts[3].detach()),
                    extra_image_terms=float(parts[4].detach()))
            loss.backward()
            opt.step()
            if step==49:
                opt.param_groups[0]['lr']=.003
        with torch.no_grad():
            variables.copy_(best_state)
            _,_,uv,dist=evaluate()
            pose,orient,trans,world=geometry()
            after=score(uv,dist)
            world_np=array(world)
            native_uv=roi.project(world_np[:,17:72]/scale,np.arange(n))
        suffix = '_smplx_skates_boot.npz' if shoe_tracks else '_smplx_skates.npz'
        path = (destination/name).with_suffix('.npz') if destination is not None else output / (name+('_smplx_skates_reviewed.npz' if reviewed_source else suffix))
        write_packet(path,pts=clock,time_base=[1,12800],joint55_world_conditional_m=world_np[:,17:72],
                     skate6_world_conditional_m=world_np[:,72:].reshape(n,2,6,3),
                     coco17_uv=array(uv[:,:17]),joint55_uv=native_uv,skate6_uv=array(uv[:,17:]).reshape(n,2,6,2),
                     body_pose=array(pose),global_orient_incam=array(orient),transl_incam=array(trans),
                     other_default_pose=array(model.other_default_pose),betas=beta,mount_local_m=array(mount),
                     skate_node_names=['collar','toe','heel','blade_tail','blade_mid','toe_pick'],
                     foot_order=['left','right'],camera_rotation=array(R),camera_centre_m=array(C),
                     conditional_m_per_scene_unit=scale,source_sha256=record['source']['sha256'],
                     camera_sha256=record['camera']['sha256'],raw_coco17=raw,**body_binding,**shoe_input)
        log(log_directory or output,'seed_fitted',shot=name,frames=n,first_pts=int(clock[0]),last_pts=int(clock[-1]),
            output=str(path),sha256=_sha256(path),source_training_before=before,source_training_after=after,
            **body_binding)


def run(registration, output, shots, prior_only=False, blade_samples=None, shoe_tracks=False, reviewed_source=False):
    from .action_prior import infer
    record, pts, offsets, names = read_binding(registration)
    ids = np.repeat(names, np.diff(offsets))
    camera = ProgrammeCamera(registration.parents[4], dict(pts=pts, metres_per_scene_unit=1.),
                             ids, record_path=registration)
    log(output, 'smplx_seed_start', shots=shots, camera_sha256=record['camera']['sha256'],
        registration_sha256=_sha256(registration))
    for name in shots:
        frames = np.flatnonzero(ids == name)
        pixel_path = output / (name + '_pixels.npz')
        with np.load(pixel_path) as pixels:
            np.testing.assert_array_equal(pixels['pts'], pts[frames])
            if str(pixels['registration_sha256']) != _sha256(registration):
                raise ValueError('Pixel registration mismatch')
            directory = output / name
            directory.mkdir(exist_ok=True)
            prepared = directory / 'gvhmr_input.npz'
            # Bind cached inference to the exact native observations and frozen registration.
            inputs = _sha256(pixel_path) + '\n' + _sha256(registration)
            stamp = directory / 'inputs.sha256'
            if stamp.exists() and stamp.read_text(encoding='ascii') != inputs:
                raise ValueError('Cached inputs differ: ' + str(directory))
            if not stamp.exists():
                stamp.write_text(inputs, encoding='ascii')
            if not prepared.exists():
                prepare(prepared, name, frames, record, camera, pixels)
            if not (directory / 'camera_prior.json').exists():
                infer(prepared, directory)
    if not prior_only:
        evidence = json.loads(blade_samples.read_text(encoding='utf8')) if blade_samples else {}
        if evidence and evidence['source_sha256'] != record['source']['sha256']:
            raise ValueError('Blade observations have a different source')
        samples=evidence.get('samples',[])
        if reviewed_source:
            revisions=evidence['reviewed_source']
            promoted={(s['shot'],s['pts'],s['foot']) for s in revisions['promote_to_fit']}
            samples=[dict(s,role='fit') if (s['shot'],s['pts'],s['foot']) in promoted else s for s in samples]
            samples+=revisions['additional']
        refine(output, camera, pts, ids, shots, record, samples,shoe_tracks,reviewed_source)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('registration', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('shots', nargs='+')
    cli.add_argument('--prior-only', action='store_true')
    cli.add_argument('--blade-samples', type=Path)
    cli.add_argument('--shoe-tracks', action='store_true')
    cli.add_argument('--reviewed-source',action='store_true')
    args = cli.parse_args()
    run(args.registration.resolve(), args.output.resolve(), args.shots, args.prior_only,
        args.blade_samples.resolve() if args.blade_samples else None,args.shoe_tracks,args.reviewed_source)
