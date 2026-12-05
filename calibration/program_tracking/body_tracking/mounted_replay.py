"""Export continuous mounted programme models to the standard player and original film."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

from calibration.program_tracking.body_tracking.action_clip_input import _sha256
from calibration.program_tracking.body_tracking.footwear_binding import transform, mounted_footwear_mesh
from calibration.program_tracking.body_tracking.programme_motion_overlay import camera_nodes, optical
from calibration.program_tracking.body_tracking.programme_world_player import dump, setup_scene
from calibration.program_tracking.body_tracking.programme_seed import write_packet
from calibration.program_tracking.body_tracking.rebuild_exposure_body import moving_projection
from .action_clip_input import _official_frames


def static_footwear(model):
    return mounted_footwear_mesh(model.ref.binding)


def playback(data, runtime, model, identity, previous, *, version, label):
    ref = model.ref
    native = previous.get('native_prepared')
    runtime.mkdir(parents=True,exist_ok=True)
    if native:
        from rinkspace.viewer3d.data import programme_body_presentation
        prepared=Path(native)
        source_input=prepared/'input.npz'
        compact=prepared/'compact_smplx.npz'
        record=previous['camera_registration']
        setup_scene(runtime,record)
        scale=float(model.camera_info['metres_per_scene_unit'])
        shape_asset=json.loads((prepared/'model_identity.json').read_text(encoding='utf8'))
        if _sha256(Path(shape_asset['path']))!=shape_asset['sha256']:
            raise ValueError('The registered body surface changed')
        shots=np.asarray(model.camera.shot_ids)
        cuts=[dict(previous_pts=int(model.pts[i-1]),pts=int(model.pts[i]),label=str(shots[i]))
              for i in np.flatnonzero(shots[:-1]!=shots[1:])+1]
        events=[]
        with np.load(identity['modes'],allow_pickle=False) as modes:
            action=modes.get('source_action')
            if action is not None:
                edges=np.r_[0,np.flatnonzero(action[:-1]!=action[1:])+1,len(action)]
                events=[dict(label=str(action[a]),start_pts=int(model.pts[a]),end_pts=int(model.pts[b-1]))
                        for a,b in zip(edges[:-1],edges[1:]) if str(action[a]).strip()]
        dump(runtime/'navigation.json',dict(schema='rinkspace.viewer-source-navigation.v1',
             time_base=list(model.time_base),cuts=cuts,events=events))
        packet=dict(source_run=str(runtime),event=record['event_id'],programme=record['programme_id'],
            model_asset=shape_asset['path'],source_video=previous['source']['path'],
            source_navigation=str(runtime/'navigation.json'),source_identity_field='source_identity_suspect',
            display_metres_per_scene_unit=scale,initial_source_pts=int(model.pts[0]),
            clip_foreground_in_body_views=True,**programme_body_presentation())
        lower=np.asarray(ref.p['lower_body_inferred'],bool)
    else:
        old=Path(previous['runtime'])
        packet=json.loads((old/'viewer3d.json').read_text(encoding='utf8'))
        scale=float(packet['display_metres_per_scene_unit'])
        source_input=old/'input.npz'
        compact=ref.compact_root/'compact_smplx.npz'
        packet.update(source_run=str(runtime),scene_root=packet.get('scene_root',str(old)),
                      camera_snapshot=packet.get('camera_snapshot',str(old/'camera_snapshot.npz')))
        with np.load(old/'player_motion.npz',allow_pickle=False) as inferred:
            np.testing.assert_array_equal(inferred['pts'],model.pts)
            lower=inferred['source_lower_body_inferred']
    # A programme with its own absolute preparation uses its own subject and exposure table.
    for source in (source_input,compact):
        target = runtime / source.name
        if target.exists():
            if _sha256(target) != _sha256(source):
                raise ValueError('Changed mounted replay input: ' + str(target))
        else:
            shutil.copyfile(source, target)
    ratio = float(ref.binding.ratio)
    pack, mesh, faces, parts = static_footwear(model)
    fields = {}
    for ids in np.array_split(np.arange(len(model.pts)), (len(model.pts)+63)//64):
        t = model.pts[ids].astype(float) * model.time_base[0] / model.time_base[1]
        fk = model._fk(t)
        s = model(t, surface=False)
        values = model.registered_pose_fields(fk)
        upper = mesh[:,len(pack['template']['vertices']):]
        lower_hint = np.arange(7) * (upper.shape[1]-1) // 6
        boot = transform(fk['R'], fk['O'], upper[:,np.r_[lower_hint, np.minimum(lower_hint+1,upper.shape[1]-1)]]) * ratio
        edge = pack['edges'][:,np.rint(np.linspace(0, pack['edges'].shape[1]-1, 17)).astype(int)]
        blade = transform(fk['R'], fk['O'], edge.reshape(-1, 3)) * ratio
        p = s['root_m']; ground = p.copy(); ground[:,2] = 0.
        values.update(G_world_mid=ground,
            gear_world_mid=np.concatenate((boot,blade),axis=2), boot_world_mid=boot, blade_world_mid=blade,
            com_world_mid=s['system_com_m'], blade_material_world_mid=s['shoe_nodes_m'][:,:,3:])
        if 'hand_local_R' in fk:
            values['hand_local_R_mid'] = fk['hand_local_R']
        if 'face_local_R' in fk:
            values['face_local_R_mid'] = fk['face_local_R']
        for name, value in values.items():
            fields.setdefault(name, []).append(value)
    # The mount's local assembly is in the same stored unit as its body reference.
    mesh_m = mesh * ratio
    result = runtime / 'player_motion.npz'
    hand_origin = str(getattr(ref,'hand_metadata',{}).get('hand_pose_origin','SMPL-X 初始手姿'))
    if native:
        with np.load(identity['parameter'],allow_pickle=False) as fitted:
            if 'fitted_hand_observations_sha256' in fitted:
                hand_origin = '本人原片手腕与手指关键点拟合'
    write_packet(result, **{k:np.concatenate(v) for k,v in fields.items()},
        pts=model.pts, source_sha256=previous['source']['sha256'], camera_sha256=previous['camera_sha256'],
        source_lower_body_inferred=lower, window_mask=np.ones(len(model.pts),bool),
        shared_betas=ref.p['shared_betas'], shared_body_scale=ref.body.scale, body_length_ratio=ratio,
        metres_per_scene_unit=scale, solver_metres_per_scene_unit=scale/ratio,
        skate_mesh_local_m=mesh_m, skate_mesh_faces=faces, skate_mesh_parts=parts,
        skate_mesh_regions=np.isin(parts,['steel_runner','toe_pick_head']).astype('u1'),
        skate_cavity_local_m=ref.binding.deform(pack['inner'],ref.binding.rigid_upper_shape[None])[0]*ratio,
        skate_cavity_faces=ref.binding.faces,
        stature_barefoot_m=float(np.ptp(ref.binding.surface.shaped[:,1])*ref.body.scale*ratio),
        skate_edge_local_m=np.broadcast_to(pack['edges']*ratio,(2,*pack['edges'].shape)),
        skate_upper_binding='fixed_upper_shape_in_SkateBinding_and_ContinuousSkateMount',
        parameter_sha256=identity['overlay_sha256'], hand_pose_origin=hand_origin)
    packet.update(shot=version,session_id=previous['programme_id']+'_'+version,default_variant=version,
        scene_label=label, version_id=version, version_label=label, body_scope_label=label,
        variants=[dict(id=version,kind='fullbody',label=label,result=str(result),
            parameter_sha256=identity['overlay_sha256'],result_sha256=_sha256(result),
            required_saved_diagnostics=['com_world_mid','blade_material_world_mid'])])
    if native:
        packet['variants'][0]['parameter']=identity['parameter']
        packet['variants'][0]['source_evidence_sha256']=identity['source_evidence_sha256']
        packet['variants'][0]['modes_sha256']=identity['modes_sha256']
    dump(runtime/'viewer3d.json',packet)
    print('Saved fixed 3D player',runtime/'viewer3d.json',len(model.pts),flush=True)


class BodySkin:
    """Existing SMPL-X skinning equation executed on the body CUDA environment."""

    def __init__(self, model):
        try:
            import torch
        except ImportError:
            torch=None
        self.accelerated=torch is not None and torch.cuda.is_available()
        if not self.accelerated:return
        self.torch = torch
        surface = model.ref.binding.surface
        self.scale = model.ref.body.scale * model.ref.binding.ratio
        self.rest = self.tensor(model.ref.body.J*self.scale)
        self.weights = self.tensor(surface.weights.T.copy())
        self.shaped = self.tensor(surface.shaped*self.scale)
        self.posedirs = self.tensor(surface.posedirs*self.scale)
        self.default = model.ref.body.default

    def tensor(self, value):
        return self.torch.as_tensor(value, dtype=self.torch.float32, device='cuda')

    def vertices(self, model, fk, j, r):
        if not self.accelerated:
            detail={key:fk[key] for key in ('hand_local_R','face_local_R') if key in fk}
            local=model.ref.binding.surface.sample_vertices(fk['native'],fk['frames'],**detail)
            return transform(fk['Q'],fk['P'],local)*model.ref.binding.ratio
        local = np.broadcast_to(np.eye(3), (len(j), 55, 3, 3)).copy()
        local[:,1:22] = fk['local_R']; local[:,22:] = self.default
        if 'hand_local_R' in fk:
            local[:,25:] = fk['hand_local_R'].reshape(-1,30,3,3)
        if 'face_local_R' in fk:
            local[:,22:25] = fk['face_local_R']
        pose_delta = self.tensor((local[:,1:] - np.eye(3)).reshape(-1,486))
        rotation = self.tensor(r)
        translation = self.tensor(j*model.ref.binding.ratio) - (rotation @ self.rest[:,:,None]).squeeze(-1)
        blend_r = (rotation.reshape(len(j),55,9).transpose(1,2) @ self.weights).transpose(1,2).reshape(len(j),-1,3,3)
        blend_t = (translation.transpose(1,2) @ self.weights).transpose(1,2)
        shaped = self.shaped+ (pose_delta @ self.posedirs).reshape(len(j),-1,3)
        return ((blend_r @ shaped[:,:,:,None]).squeeze(-1)+blend_t).cpu().numpy()


def verify_player(scope,runtime,model,identity):
    """Read the player's baked vertices and both displayed skate assemblies at every source exposure."""
    from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
    catalog=ResultCatalog(scope.project,data_root=scope.data,config=runtime/'viewer3d.json')
    variant=catalog.variant(catalog.config['default_variant'])
    if variant['parameter_sha256']!=identity['parameter_sha256']:
        raise ValueError('Display cache is bound to another trajectory')
    seq=CachedSequence.from_variant(catalog,variant)
    state=seq.state
    np.testing.assert_array_equal(state['pts'],model.pts)
    if tuple(catalog.time_base)!=tuple(model.time_base) or seq.meta['variant']['parameter_sha256']!=identity['parameter_sha256']:
        raise ValueError('Display coordinates and native model have different identities or source clocks')
    files={name:_sha256(seq.path/name) for name in ('metadata.json','vertices.npy','faces.npy','state.npz')}
    proof=runtime/'mesh_verification.json'
    if proof.is_file():
        old=json.loads(proof.read_text(encoding='utf8'))
        if (old.get('cache_files_sha256')==files and old.get('identity')==identity
                and old.get('player_motion_sha256')==variant['result_sha256']
                and old.get('viewer_sha256')==_sha256(catalog.config_path)):
            return old
    pack,mesh,faces,parts=static_footwear(model)
    ratio=model.ref.binding.ratio
    np.testing.assert_array_equal(seq.faces,model.ref.binding.surface.faces)
    np.testing.assert_array_equal(state['skate_mesh_faces'],faces)
    np.testing.assert_array_equal(state['skate_mesh_parts'],parts)
    np.testing.assert_array_equal(state['skate_cavity_faces'],model.ref.binding.faces)
    cavity=model.ref.binding.deform(pack['inner'],model.ref.binding.rigid_upper_shape[None])[0]*ratio
    np.testing.assert_allclose(state['skate_cavity_local_m'],cavity,rtol=0,atol=1.e-9)
    np.testing.assert_allclose(state['skate_edge_local_m'],np.broadcast_to(pack['edges']*ratio,
                               (2,*pack['edges'].shape)),rtol=0,atol=1.e-9)
    skin=BodySkin(model)
    maxima=dict(body=0.,left_skate=0.,right_skate=0.,com=0.,joints=0.)
    for start in range(0,len(model.pts),32):
        ids=np.arange(start,min(start+32,len(model.pts)))
        t=catalog.seconds[ids]
        fk=model._fk(t)
        j,_,_,r=model._landmarks(fk)
        body=skin.vertices(model,fk,j,r)
        mounted=transform(fk['R'],fk['O'],mesh)*ratio
        displayed=transform(state['skate_ankle_rotation'][ids],state['skate_ankle_origin'][ids],state['skate_mesh_local_m'])
        errors=np.max(np.abs(mounted-displayed),axis=(0,2,3))
        maxima['left_skate']=max(maxima['left_skate'],float(errors[0]))
        maxima['right_skate']=max(maxima['right_skate'],float(errors[1]))
        for key,actual,expected in (('body',seq.vertices[ids],body),('joints',state['joints'][ids],j[:,:22]*ratio),
                                   ('com',state['com_world_mid'][ids],model.mass.com(model.mass.from_pose(fk)[0]))):
            maxima[key]=max(maxima[key],float(np.max(np.abs(actual-expected))))
    if max(maxima.values())>2.e-5:
        raise ValueError(f'Baked 3D display differs from loaded absolute model in metres: {maxima}')
    report=dict(identity=identity,cache_files_sha256=files,mesh_directory=str(seq.path),
        viewer_sha256=_sha256(catalog.config_path),player_motion_sha256=variant['result_sha256'],
        source_sha256=model.source_sha256,source_time_base=list(model.time_base),source_pts=model.pts[[0,-1]].tolist(),
        frames=len(model.pts),body_vertices_per_exposure=seq.vertices.shape[1],skate_vertices_per_side=mesh.shape[1],
        skate_materials=np.unique(parts).tolist(),displayed_native_max_abs_difference_m=maxima)
    dump(proof,report)
    print('Verified displayed body and two skates',len(model.pts),maxima,flush=True)
    return report


def model_nodes(model, skin, t, mesh):
    fk = model._fk(t)
    joints, markers, lines, rotations = model._landmarks(fk)
    ratio = model.ref.binding.ratio
    body = skin.vertices(model, fk, joints, rotations)
    gear = transform(fk['R'],fk['O'],mesh) * ratio
    rigid = [x.reshape(len(t),-1,3)*ratio for x in (joints,markers,lines)]
    nodes = np.concatenate((*rigid,gear.reshape(len(t),-1,3),body),axis=1)
    return nodes,rigid[-1].shape[1]


def projection(model, nodes, camera, ids, scale):
    if len(nodes)==5:
        cam=model.camera
        world=np.stack(nodes,axis=1)*(cam.scale/scale)
        solved=moving_projection(cam,world,ids)
        uv=solved['uv']
        depth=np.empty(uv.shape[:2])
        error=np.empty(len(ids))
        for rows,shot,frames in cam._groups(ids):
            p=shot.p
            actual=shot.core.project_motion(p['rig'],p['controls'],float(p['first_control_time']),
                float(p['control_dt']),shot.image_height,np.repeat(p['motion_times'][frames],uv.shape[1]),
                solved['world'][rows].reshape(-1,3)/shot.scale)
            if np.any(actual['status']):
                raise ValueError('Unresolved native scanline depth in mounted replay')
            depth[rows]=actual['depth'].reshape(len(rows),-1)*scale
            error[rows]=np.linalg.norm(actual['uv'].reshape(len(rows),-1,2)-uv[rows],axis=-1).max(1)
        return np.dstack((uv,depth)),error
    shots = [optical(value,view,ids,scale,with_depth=True) for value,view in zip(nodes,camera,strict=True)]
    low,mid,high = shots
    first = (high-low)*.5; second = (high+low-2.*mid)*.5
    uv = mid.copy()
    for _ in range(4):
        height = np.clip(2.*uv[:,:,1:2]/1079.-1.,-1.,1.)
        uv = mid + height*first + height**2*second
    n = 67
    # The native projector already divides by its own solver metres per scene unit.
    # Seed cameras with unit scale and true-metre absolute cameras therefore differ.
    camera_units_per_metre = model.camera.scale/scale
    exact = moving_projection(model.camera,np.stack([a[:,:n]*camera_units_per_metre for a in nodes],axis=1),ids)['uv']
    onscreen=(exact[:,:,0]>=0.)&(exact[:,:,0]<=1919.)&(exact[:,:,1]>=0.)&(exact[:,:,1]<=1079.)
    error = np.where(onscreen,np.linalg.norm(uv[:,:n,:2]-exact,axis=-1),0.).max(1)
    for k in np.flatnonzero(error>.25):
        uv[k,:,:2]=moving_projection(model.camera,np.stack([a[k:k+1]*camera_units_per_metre for a in nodes],axis=1),ids[k:k+1])['uv'][0]
    return uv,error


def reproject(data, runtime, model, identity, previous, *, caption, check=False, segment=None,
              threads=None, sample_pts=(), preview_only=False, exposure_nodes=3):
    import av
    sys.path.append(str(data/'runtime_tools/results3d/Lib/site-packages'))
    from calibration.program_tracking.body_tracking.body_review_overlay import MaterialRaster, draw_native_overlay
    if threads is not None and threads < 1:
        raise ValueError('A positive encoder thread count is required')
    cv2.setNumThreads(min(threads or 2, 2))
    sample_pts = set(map(int,sample_pts))
    if not sample_pts.issubset(set(map(int,model.pts))):
        raise ValueError('An image sample must be an original exposure of this programme')
    source = previous['source']
    programme_scale = model.camera.info['metres_per_scene_unit']
    pack, mesh, faces, parts = static_footwear(model)
    refs = model.ref.binding.surface
    preparation = getattr(model.ref,'source_document',{}).get('native_preparation',{})
    source_material = preparation.get('material_observations') if preparation.get('initializer_schema') else None
    raster=MaterialRaster(refs.faces,len(refs.shaped),faces,parts,mesh.shape[1],separate_materials=bool(source_material))
    outlines = None
    skin=BodySkin(model)
    if exposure_nodes not in (3,5):
        raise ValueError('Use three or five original exposure samples')
    camera=camera_nodes(model.camera) if exposure_nodes==3 else None
    tb=Fraction(*model.time_base); t=model.pts.astype(float)*tb.numerator/tb.denominator
    duration_pts = int(np.median(np.diff(model.pts)))
    rate = 1/(duration_pts*tb)
    if segment is not None:
        begin,end=segment
        if check or not 0<=begin<end<=len(t):raise ValueError('Invalid native movie segment')
        require=np.arange(begin,end)
    else:
        require = np.arange(min(len(t),12)) if check else np.arange(len(t))
    if not preview_only:
        first_nodes, _ = model_nodes(model,skin,t[require[:1]],mesh)
        reference_surface = model(t[require[:1]])['body_vertices_m']
        np.testing.assert_allclose(first_nodes[:,-len(refs.shaped):], reference_surface, rtol=0, atol=2.e-5)
    frames=_official_frames(source['path'], model.pts[require]);parents=model.ref.body.parents
    partial=runtime/'silent.pending.mp4'; destination=runtime/'full_source.mp4'; writer=None
    if segment is not None:
        destination=runtime/f'video_{begin}_{end}.mp4'
        partial=destination.with_suffix('.pending.mp4')
    if not check:
        if destination.exists(): raise FileExistsError(destination)
        writer=av.open(str(partial),'w'); stream=writer.add_stream('libx264',rate=rate)
        stream.width,stream.height,stream.pix_fmt=1920,1080,'yuv420p'
        stream.time_base=tb;stream.codec_context.time_base=tb
        stream.options={'crf':'18','preset':'veryfast'};stream.codec_context.thread_count=threads or 5
    maximum=0.
    try:
        for a in range(0,len(require),12):
            ids=require[a:a+12]; tr=model.camera.readout_times(ids)
            nodes=[]
            for factor in np.linspace(-.5,.5,exposure_nodes):
                query=t[ids]+tr*factor
                if exposure_nodes==3:query=query.clip(model.start,model.end)
                world,rail_count=model_nodes(model,skin,query,mesh);nodes.append(world)
            pix,error=projection(model,nodes,camera,ids,programme_scale); maximum=max(maximum,float(error.max()))
            for j,i in enumerate(ids):
                stamp,bgr=next(frames)
                if stamp!=model.pts[i]:raise ValueError('Source PTS changed while generating the full movie')
                if check and j>0:continue
                marks=pix[j,:67,:2];runner_end=67+rail_count;skate_end=runner_end+2*mesh.shape[1]
                mask=raster.render(pix[j,skate_end:],pix[j,runner_end:skate_end])
                if outlines is not None:
                    outlines.measure(i,mask,pix[j,runner_end:skate_end,:2].reshape(2,-1,2))
                if source_material:
                    mask=raster.display_codes[mask]
                img=draw_native_overlay(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),mask,marks[:55],marks[55:].reshape(2,6,2),
                    pix[j,67:runner_end,:2].reshape(2,-1,2),parents,stamp,model.time_base)
                cv2.putText(img,caption,(27,49),cv2.FONT_HERSHEY_SIMPLEX,
                    .8,(32,39,43),4,cv2.LINE_AA)
                cv2.putText(img,caption,(27,49),cv2.FONT_HERSHEY_SIMPLEX,
                    .8,(244,247,249),1,cv2.LINE_AA)
                if int(stamp) in sample_pts:
                    encoded = cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGB2BGR))[1]
                    encoded.tofile(str(runtime/f'source_{int(stamp)}.png'))
                if writer:
                    frame=av.VideoFrame.from_ndarray(img,format='rgb24')
                    frame.pts=int(model.pts[i]-model.pts[require[0]]);frame.time_base=tb
                    for packet in stream.encode(frame):writer.mux(packet)
            if a%480==0:print('Original source overlay',a+len(ids),len(require),flush=True)
        if writer:
            for packet in stream.encode():writer.mux(packet)
    finally:
        if writer:writer.close()
        raster.ctx.release()
    if check:
        print('Checked native surface, true PTS and raster',maximum,flush=True);return
    if segment is not None:
        if preview_only:
            partial.replace(destination)
            return destination,maximum
        with av.open(str(partial)) as verify:
            actual=np.array([float(v.pts*v.time_base) for v in verify.decode(video=0)])
        np.testing.assert_allclose(actual,t[require]-t[require[0]],rtol=0,atol=1.e-5)
        if outlines is not None:
            outlines.save(runtime/f'visible_material_{begin}_{end}.npz',identity)
        partial.replace(destination)
        return destination, maximum
    pending=runtime/'full_source.pending.mp4'
    audio = source.get('original_audio')
    if audio is None:
        with av.open(source['path']) as original:
            if original.streams.audio:
                audio = source
    if audio:
        if not preview_only and _sha256(Path(audio['path'])) != audio['sha256']:
            raise ValueError('Original audio changed after registration')
        subprocess.run([shutil.which('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(partial),
            '-ss',f'{t[0]:.6f}','-i',audio['path'],'-map','0:v','-map','1:a:0',
            '-t',f'{t[-1]-t[0]+float(duration_pts*tb):.6f}','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(pending)],check=True)
    else:
        partial.rename(pending)
    if preview_only:
        pending.replace(destination)
        partial.unlink(missing_ok=True)
        return destination, maximum
    with av.open(str(pending)) as verify:
        if bool(verify.streams.audio) != bool(audio):
            raise ValueError('Source audio does not match the provided replay')
        dec=np.array([float(v.pts*v.time_base) for v in verify.decode(video=0)])
    np.testing.assert_allclose(dec,t-t[0],rtol=0,atol=1.e-5)
    material_proof = outlines.save(runtime/'visible_material.npz',identity) if outlines is not None else None
    pending.replace(destination);partial.unlink(missing_ok=True)
    dump(runtime/'video_verification.json',dict(**identity,source_sha256=source['sha256'],
        audio_sha256=audio['sha256'] if audio else None,video_sha256=_sha256(destination),frames=len(t),fps=float(rate),
        exact_source_pts=model.pts[[0,-1]].tolist(),exact_source_time_base=list(model.time_base),
        first_last_source_s=t[[0,-1]].tolist(),pre_fallback_maximum_reference_projection_px=maximum,
        visible_material=material_proof))
    print('Verified full original source video',destination,len(t),flush=True)
