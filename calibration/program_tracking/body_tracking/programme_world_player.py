"""Export a world motion to the normal full-body player with the bound rink and source clock."""
import json
from pathlib import Path

import numpy as np
from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_world_flight import registered_event
from .programme_world_motion import ProgrammeMotion,quat_matrices
from .programme_seed import write_packet


def dump(path,obj):
    tmp=path.with_suffix('.pending.json')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(path)


def programme_name(registration, record):
    pointer = registration.parents[2] / 'scene' / 'current_fit.json'
    if pointer.is_file():
        names = json.loads(pointer.read_text(encoding='utf8')).get('programme_names', {})
        if record['programme_id'] in names:
            return names[record['programme_id']]
    return record['programme_id']


def setup_scene(folder,record):
    """Bake the registered rink and camera board without opening a body trajectory."""
    from rinkspace.core.native import NativeCore
    from rinkspace.domain.parameters import SceneParameterModel,ParameterState
    from rinkspace.review.scene import sample_native_review_scene
    from rinkspace.session.gpu_geometry import NativeSceneGPU
    folder.mkdir(parents=True,exist_ok=True)
    if 'geometry_binding' in record:
        geom=record['geometry_binding']
    else:
        geometry=record['geometry']
        geom=dict(geometry,snapshot=geometry)
    file=Path(geom['structure']['path']);doc=json.loads(file.read_text(encoding='utf-8-sig'))
    model=SceneParameterModel(doc,file,optimize_scene=True)
    with np.load(geom['snapshot']['path']) as z: state=ParameterState(model.initial_state.layout,z['scene_values'])
    core=NativeCore(geom['native_library']['path'])
    native=NativeSceneGPU(file,core,parameter_state=state)
    scene=sample_native_review_scene(doc,core,file,parameter_state=state,native=native)
    write_packet(folder/'review_scene.npz',xyz=scene['xyz'])
    dump(folder/'review_scene.json',dict(cuts=scene['cuts'],geometry_value_sha256=geom['value_sha256']))
    write_packet(folder/'camera_snapshot.npz',board=native.scene['board'],camera_sha256=record['camera']['sha256'])


def setup(folder,record,shape):
    setup_scene(folder,record)
    setup_compact(folder,shape)


def setup_compact(folder,shape):
    """Build the player's compact SMPL-X reference independently of the rink format."""
    from .body_prior import _upstream_runtime
    from .pelvis_footwear_geometry import plantar_patch_indices
    torch=_upstream_runtime()
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17
    coco=SmplxLiteCoco17().cpu().eval()
    beta=shape['betas']
    with np.load(SMPLX_MODEL) as z:
        vs=z['v_template']+np.einsum('vck,k->vc',z['shapedirs'][:,:,:10],beta)
        indices,_=plantar_patch_indices(vs,shape['rest'][:22],z['weights'])
    centres=np.array([vs[i].mean(0) for i in indices]).reshape(2,2,3)
    names=('v_template','shapedirs','posedirs','lbs_weights','parents','other_default_pose',
           'J_template','J_shapedirs','smplx2coco17_interestd')
    write_packet(folder/'compact_smplx.npz',rest_patch_centroids=centres,
                 rest_patch_height=centres[:,:,1]-vs[:,1].min(),
                 **{key:getattr(coco,key).detach().numpy() for key in names})


def equipment(mount):
    # A rendering of the same six rigid landmarks: upper, sole, and a thin representative rail.
    shell = None
    if hasattr(mount, 'keys'):
        shell = mount.get('boot_shell_local_m')
        mount = mount['mount_local_m']
    if shell is not None and (np.shape(shell) != (2, 14, 3) or not np.isfinite(shell).all()):
        raise ValueError('Invalid anatomical skate shell')
    vertices=[]
    for collar,toe,heel,rear,middle,front in mount:
        length=toe[2]-heel[2]
        yz=np.array([[heel[1],heel[2]],[toe[1],toe[2]],[toe[1]+.13*length,toe[2]],
                     [toe[1]+.26*length,toe[2]*.42],[collar[1],collar[2]+.14*length],
                     [collar[1],heel[2]*.85],[heel[1]+.62*(collar[1]-heel[1]),heel[2]]])
        widths=length*np.array([.16,.15,.15,.18,.145,.145,.15])
        sides=[np.c_[sign*widths,yz] for sign in (-1,1)]
        alpha=np.linspace(0,1,17)
        rail=np.stack([np.interp(alpha,[0,.5,1],xyz) for xyz in np.stack((rear,middle,front)).T],1)
        sides.extend([rail+np.array([sign*length*.007,0,0]) for sign in (-1,1)])
        vertices.append(np.concatenate(sides))
    vertices = np.asarray(vertices)
    if shell is not None:
        vertices[:, :14] = shell
    return vertices


def export(reg,out,path,events,folder):
    from .rebuild_body_geometry import CompactBody
    from .programme_skate_assembly import upper_motion_fields
    from .programme_world_fit import calibration
    record,pts,names,cam=calibration(reg)
    fn=ProgrammeMotion(path);state=fn.packet;n=len(pts)
    np.testing.assert_array_equal(pts,state['pts'])
    if str(state['source_sha256'])!=record['source']['sha256'] or str(state['camera_sha256'])!=record['camera']['sha256']:
        raise ValueError('Mismatched player registration')
    setup(folder,record,state)
    scale=cam.info['metres_per_scene_unit'];loc=quat_matrices(state['local_quaternion'])
    P=state['pelvis_world_m'];Q=loc[:,0];G=P.copy();G[:,2]=0.
    shape=CompactBody(folder/'compact_smplx.npz',state['betas'],1.)
    from .face_state import player_face_fields
    face_fields=player_face_fields(state,loc)
    hand=loc[:,25:].reshape(n,2,15,3,3)
    skin=equipment(state)
    skeletal=[];cocos=[];boots=[];centres=[];stations=[]
    ankle_rotations=[]; attached={}
    for start in range(0,n,48):
        stop=min(start+48,n);sl=slice(start,stop)
        face=dict(face_local_R=face_fields['face_local_R_mid'][sl]) if face_fields else {}
        co,j,_=shape.forward_rotations(loc[sl,1:22],hand_local_R=hand[sl],**face)
        joints=P[sl,None]+np.einsum('nij,nkj->nki',Q[sl],j)
        lifted=fn(fn.times[sl])
        np.testing.assert_allclose(joints,lifted['joints'][:,:22],rtol=0,atol=2.e-5)
        skeletal.extend(joints)
        cocos.extend(P[sl,None]+np.einsum('nij,nkj->nki',Q[sl],co))
        boots.extend(lifted['joints'][:,[7,8],None]+np.einsum('nfij,fkj->nfki',lifted['rotations'][:,[7,8]],skin))
        if 'skate_mesh_local_m' in state:
            ankle_rotations.extend(lifted['rotations'][:,[7,8]])
        centres.extend(lifted['com']);stations.extend(lifted['skates'][:,:,3:])
    gear=np.asarray(boots);com=np.asarray(centres);material=np.asarray(stations)
    unknown=[];identity=[]
    for name in names:
        revised=out/'subject_review';px=revised/(name+'_pixels.npz')
        with np.load(px if px.exists() else out/(name+'_pixels.npz')) as z:
            roi=z['boxes']
            if 'subject_crop_status' in z:
                suspect=z['subject_crop_status']==2
            elif 'selected' in z:
                suspect=z['selected']<0
            else:
                with np.load(out/(name+'_pixels.npz')) as source_pixels:
                    np.testing.assert_array_equal(z['pts'],source_pixels['pts'])
                    suspect=source_pixels['selected']<0
            identity.extend(suspect)
        wh=revised/name/'shoe_evidence'/'wholebody.npz'
        with np.load(wh if wh.exists() else out/name/'shoe_evidence'/'wholebody.npz') as z:
            ankles=z['raw'][:,15:17]
            unknown.extend((~np.isfinite(ankles).all((1,2)))|(ankles[:,:,2].min(1)<.4)|(roi[:,3]>1065))
    write_packet(folder/'input.npz',pts=pts,time_base=state['time_base'],shared_betas=state['betas'],
                 body_scale=1.,metres_per_scene_unit=scale,source_identity_suspect=identity)
    body_hash=_sha256(path)
    result=folder/'player_motion.npz'
    stature_fields={key:state[key] for key in ('stature_barefoot_m','stature_parent_sha256','stature_method','body_scale_status') if key in state}
    if ankle_rotations:
        attached={k:state[k] for k in ('skate_mesh_local_m','skate_mesh_faces','skate_mesh_regions','skate_mesh_parts')}
        attached.update({k:state[k] for k in ('skate_cavity_local_m','skate_cavity_faces','skate_edge_local_m') if k in state})
        shape_motion=upper_motion_fields(state,n)
        attached.update(shape_motion, skate_upper_binding=state.get('skate_upper_binding',
            'saved_coefficients' if shape_motion else 'rigid_registered_ankle'))
        attached.update(skate_ankle_rotation=np.asarray(ankle_rotations,dtype='float32'),skate_ankle_origin=np.asarray(skeletal,dtype='float32')[:,[7,8]])
    write_packet(result,**attached,**face_fields,**stature_fields,pts=pts,P_world_mid=P,Q_world_mid=Q,G_world_mid=G,local_R_mid=loc[:,1:22],
                 hand_local_R_mid=hand,hand_pose_origin='source hand keypoints on the same native exposures',
                 native22_world_mid=skeletal,COCO_world_mid=cocos,gear_world_mid=gear,
                 boot_world_mid=gear[:,:,:14],blade_world_mid=gear[:,:,14:],com_world_mid=com,
                 blade_material_world_mid=material,source_lower_body_inferred=unknown,window_mask=np.ones(n,bool),
                 body_length_ratio=1.,metres_per_scene_unit=scale,solver_metres_per_scene_unit=scale,
                 parameter_sha256=body_hash,source_sha256=record['source']['sha256'],camera_sha256=record['camera']['sha256'])
    nav=dict(schema='rinkspace.viewer-source-navigation.v1',time_base=[1,12800],cuts=[],events=[])
    for i in np.flatnonzero(cam.shot_ids[1:]!=cam.shot_ids[:-1])+1:
        nav['cuts'].append(dict(previous_pts=int(pts[i-1]),pts=int(pts[i]),label=str(cam.shot_ids[i])))
    for event in json.loads(Path(events).read_text(encoding='utf8'))['flights']:
        event=registered_event(fn,event)
        def nearest(t):return int(pts[np.argmin(abs(fn.times-t))])
        nav['events'].append(dict(label=event['name'],start_pts=nearest(event['takeoff'][0]),end_pts=nearest(event['landing'][1])))
    dump(folder/'navigation.json',nav)
    prefix=record['shots'][0].rsplit('_',1)[0]
    athlete=programme_name(reg,record)
    session=prefix+'_'+record['programme_id'].split('_')[-1]+'_full'
    variant=dict(id=prefix+'_body_skates',kind='fullbody',label=athlete+' · 人体与双刀',result=str(result),
                 parameter_sha256=body_hash,result_sha256=_sha256(result),
                 required_saved_diagnostics=['com_world_mid','blade_material_world_mid'])
    config=dict(source_run=str(folder),shot=session,session_id=session,event=record['event_id'],programme=record['programme_id'],
                scene_label=record['event_id']+' · '+record['geometry_binding']['version_id'],
                trajectory_reference='com',initial_boot_opacity=1.,
                initial_visible=dict(com=True,trajectory=True,pelvis=False,pelvis_trajectory=False),
                body_scope_label='全节目连续人体与双鞋刀。绿色轨迹与跟随位置取自同一运动函数的质量模型质心。',
                model_asset=str(SMPLX_MODEL),source_identity_field='source_identity_suspect',
                source_video=record['source']['path'],source_navigation=str(folder/'navigation.json'),
                display_metres_per_scene_unit=scale,default_variant=variant['id'],variants=[variant],initial_source_pts=int(pts[0]))
    dump(folder/'viewer3d.json',config)
    return result


def register(reg,out,path,target,*,previous_registration=None):
    """Register only a complete, checksum-bound review of this exact trajectory."""
    import av
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence,shell_triangles
    detail=path.with_suffix('');runtime=detail/'player';movie=detail/'source_reprojection.mp4'
    doc=json.loads(reg.read_text(encoding='utf8'));fp=_sha256(path)
    catalog=ResultCatalog(reg.parents[4],config=runtime/'viewer3d.json')
    v=catalog.variants[0]
    if v['parameter_sha256']!=fp:raise ValueError('Player parameter hash mismatch')
    seq=CachedSequence.from_variant(catalog,v);cache=seq.path
    if len(seq.vertices)!=len(catalog.pts) or str(seq.meta['variant']['parameter_sha256'])!=fp:
        raise ValueError('Mesh cache belongs to a different motion')
    if catalog.config.get('trajectory_reference')!='com':
        raise ValueError('Programme replay must follow the saved mass-model COM')
    fn=ProgrammeMotion(path)
    np.testing.assert_array_equal(catalog.pts,fn.packet['pts'])
    saved_com=seq.state['com_world_mid']
    for start in range(0,len(fn.times),256):
        rows=slice(start,start+256)
        np.testing.assert_allclose(saved_com[rows],fn(fn.times[rows])['com'],rtol=0,atol=8e-6)
    for k in range(2):shell_triangles(seq.state['gear'][0,k,:14],v.get('shell_topology','open_collar'))
    with np.load(detail/'silhouette.npz') as z:
        np.testing.assert_array_equal(catalog.pts,z['pts'])
        if str(z['parameter_sha256'])!=fp:raise ValueError('Source review hash mismatch')
        if str(z.get('identity_evidence_sha256',''))!=str(fn.packet.get('identity_evidence_sha256','')):
            raise ValueError('Different subject identity evidence for silhouette and body')
        np.testing.assert_array_equal(z.get('filmed_limb_mask_sha256',[]),fn.packet.get('filmed_limb_mask_sha256',[]))
        mask_iou=np.percentile(z['source_mask_iou'],[10,50,90]).tolist()
    audit=json.loads((detail/'audit.json').read_text(encoding='utf8'))
    if audit['parameter_sha256']!=fp:raise ValueError('Wrong audit result')
    with av.open(str(movie)) as src:
        stream=src.streams.video[0]
        if stream.frames!=len(catalog.pts):raise ValueError('Incomplete source replay')
        has_audio=bool(src.streams.audio)
    movie_hash=_sha256(movie)
    # The inter-part collision scan deliberately excludes a foot inside its
    # own boot. Measure containment on the posed skin even for the generic
    # mount, which can be badly misaligned with a particular athlete.
    if not (detail/'anatomical_boot_review.json').is_file():
        from .programme_anatomical_boot import review as review_boot_containment
        review_boot_containment(reg,path)
    if 'mass_height_flight_reads_sha256' in fn.packet and not (detail/'mass_ground_contact_review.json').is_file():
        from .programme_height_support import review_support_geometry
        height=json.loads((detail/'continuous_mass_support_review.json').read_text(encoding='utf8'))
        observations=[reg.with_name(k) for k,v in height['read_files_sha256'].items()
                      if v==str(fn.packet['mass_height_flight_reads_sha256'])]
        if len(observations)!=1:raise ValueError('Missing unique filmed flight brackets for ice reaction')
        review_support_geometry(reg,path,observations[0])
    surface={}
    sample=detail/'surface_crossings_1.npz';witness=detail/'surface_witnesses.npz'
    if sample.is_file() and witness.is_file():
        with np.load(sample) as z,np.load(witness) as w:
            if str(z['parameter_sha256'])!=fp or str(w['parameter_sha256'])!=fp:raise ValueError('Wrong surface review')
            np.testing.assert_array_equal(catalog.pts,z['pts'])
            surface=dict(actual_mesh_review=str(sample),signed_surface_witnesses=str(witness),
                         sampled_frames_with_any_crossing=int((z['counts'].sum((1,2))>0).sum()),
                         frames_with_directed_surface_gap_below_minus_3cm=len(np.unique(w['frames'][w['gap']<-.03])))
    interior=detail/'surface_interior.npz'
    if interior.is_file():
        with np.load(interior) as z:
            if str(z['parameter_sha256'])!=fp:raise ValueError('Wrong skin interior review')
            surface['model_skin_interiors']=dict(file=str(interior),frames=len(np.unique(z['frames'])),
                frames_with_verified_depth_over_5mm=len(np.unique(z['frames'][z['gap']<-.005])),
                frames_with_verified_depth_over_3cm=len(np.unique(z['frames'][z['gap']<-.03])),
                maximum_tested_depth_m=float(-z['gap'].min(initial=0)))
    for key in ('independent_steel_px','independent_free_boot_px','knee_model_angles_deg'):
        if key in audit:surface[key]=audit[key]
    checks=detail/'whole_source_checks.json'
    if checks.exists():
        review=json.loads(checks.read_text(encoding='utf8'))
        if review['parameter_sha256']!=fp or review['source_sha256']!=doc['source']['sha256']:
            raise ValueError('Wrong native image review')
        surface['whole_programme_source_checks']=dict(path=str(checks),summary=review['summary'])
    reviewed_hand_sources=set()
    for filename,key in [('named_leg_sections.json','named_leg_sections'),('turn_kinematics.json','turn_kinematics'),
                         ('opening_steel_points.json','opening_steel_points'),('camel_return_points.json','camel_return_points'),
                         ('camel_wrist_points.json','camel_wrist_points'),('camel_sweep_points.json','camel_sweep_points'),
                         ('camel_stance_points.json','camel_stance_points'),('camel_blade_pass.json','camel_blade_pass'),
                         ('camel_profile_points.json','camel_profile_points'),
                         ('axel_exit_points.json','axel_exit_points'),
                         ('axel_exit_steel.json','axel_exit_steel'),
                         ('spin_source_checks.json','spin_image_checks'),('step_steel_review.json','step_steel_checks'),
                         ('native_dynamics.json','native_motion_diagnostics'),('ice_brush_review.json','ice_brush'),
                         ('low_ice_brush_review.json','low_ice_brush'),('jump_contact_review.json','jump_contact'),
                         ('crossed_boot_review.json','crossed_boot_checks'),('spin_reserve_review.json','spin_reserved_checks'),
                         ('knee_surface_review.json','knee_contact_surface'),('jump_plant_review.json','filmed_jump_support'),
                         ('spin_plant_review.json','filmed_spin_support'),
                         ('camel_source_review.json','camel_source_pixels'),('boot_ground_review.json','rigid_boot_ground'),
                         ('airborne_mass_review.json','airborne_mass'),('boot_window_review.json','local_boot_checks'),
                         ('catch_boot_review.json','catch_boot_pixels'),('layback_boot_review.json','layback_boot_pixels'),
                         ('gravity_review.json','whole_system_vertical_acceleration'),
                         ('spin_endview_review.json','spin_endview_pixels'),
                         ('camel_tip_review.json','camel_free_shoe_pixels'),
                         ('frozen_source_review.json','frozen_source_checks'),('spin_view_review.json','spin_view_agreement'),
                         ('glide_source_review.json','filmed_glide_edges'),('glide_physics_review.json','glide_velocity_comparison'),
                         ('postfit_source_review.json','postfit_source_checks'),
                         ('source_visibility_review.json','source_visibility_review'),
                         ('lunge_contact_review.json','lunge_contact'),
                         ('knee_path_review.json','photographed_knee_paths'),
                         ('stationary_knee_review.json','stationary_knee_contact'),
                         ('opening_motion_comparison.json','opening_comparison'),
                         ('held_film_comparison.json','held_film_comparison'),
                         ('held_pose_review.json','held_shoes_and_finishing_pose'),
                         ('articulation_source_review.json','head_and_body_film_motion'),
                         ('turn_material_review.json','continuous_rocker_observations'),
                         ('mid_blade_review.json','mid_programme_blade_observations'),
                         ('grounded_turn_review.json','grounded_turn_observations'),
                         ('filmed_repair_comparison.json','filmed_repair_comparison'),
                         ('photographic_motion_review.json','whole_programme_photo_motion'),
                         ('reserved_native_review.json','reserved_native_source_checks'),
                         ('near_ice_returns.json','near_ice_boot_returns'),
                         ('step_plausibility_review.json','skating_steps'),
                         ('first_spin_projection_review.json','first_spin_projection'),
                         ('four_jump_dynamics.json','measured_jump_dynamics'),
                         ('layback_entry_review.json','layback_entry'),
                         ('spin_entry_cut_review.json','penultimate_spin_entry'),
                         ('whole_skin_ice_review.json','whole_skin_against_ice'),
                         ('anatomical_boot_review.json','anatomical_boot_fit'),
                         ('subframe_shoe_containment.json','subframe_shoe_containment'),
                         ('horizontal_mass_fit_review.json','horizontal_mass_dynamics'),
                         ('mass_ground_contact_review.json','full_skin_ice_reaction'),
                         ('continuous_mass_support_review.json','continuous_mass_support'),
                         ('free_shoe_surface_review.json','free_shoe_surface'),
                         ('free_swing_review.json','landing_free_boot'),
                         ('sideview_source_review.json','side_view_runners'),
                         ('ice_plane_position_review.json','film_ice_plane_placement'),
                         ('distal_motion_review.json','jaw_and_finger_motion'),
                         ('extension_support_review.json','extension_right_support'),
                         ('contact_clock_review.json','subframe_leg_contact'),
                         ('crossing_material_review.json','leg_surface_comparison'),
                         ('residual_contact_source.json','residual_contact_source'),
                         ('sweep_dynamics.json','source_arm_dynamics'),('motion_spot_frames.json','motion_spot_frames'),
                         ('decoded_source_clock.json','decoded_source_clock'),
                         ('filmed_spin_runner_review.json','filmed_spin_runner'),
                         ('filmed_support_turn_review.json','filmed_support_turn'),
                         ('filmed_held_split_review.json','filmed_held_split'),
                         ('filmed_overhead_catch_review.json','filmed_overhead_catch'),
                         ('filmed_blind_pairs_review.json','filmed_blind_pairs'),
                         ('filmed_sit_grasp_review.json','filmed_sit_grasp'),
                         ('filmed_windmill_hand_review.json','filmed_windmill_hand'),
                         ('filmed_head_outline_review.json','filmed_head_outline'),
                         ('filmed_jaw_review.json','filmed_jaw'),
                         ('filmed_s15_hand_review.json','filmed_s15_hand'),('filmed_s17_hand_review.json','filmed_s17_hand'),
                         ('filmed_cartwheel_left_review.json','filmed_cartwheel_left'),
                         ('filmed_cartwheel_right_review.json','filmed_cartwheel_right'),
                         ('filmed_raised_glide_review.json','filmed_raised_glide'),
                         ('filmed_revolving_leg_review.json','filmed_revolving_leg'),
                         ('filmed_step_material_review.json','filmed_step_material'),
                         ('visible_glove_review.json','turning_glove_outline'),
                         ('filmed_leg_sections_review.json','crossed_shin_outlines'),
                         ('cut_pose_review.json','two_camera_cut_pose'),
                         ('supported_kick_review.json','supported_kick'),
                         ('jump_fold_review.json','jump_fold'),
                         ('grounded_rocker_review.json','grounded_rocker'),
                         ('film_and_physics.json','film_and_physics')]:
        evidence=detail/filename
        source_key={'named_leg_sections.json':'opening_side_reads_sha256','turn_kinematics.json':'runner_pair_evidence_sha256',
                    'opening_steel_points.json':'opening_blade_reads_sha256','camel_return_points.json':'camel_return_reads_sha256',
                    'camel_wrist_points.json':'camel_wrist_reads_sha256','camel_sweep_points.json':'camel_sweep_reads_sha256',
                    'camel_stance_points.json':'camel_stance_reads_sha256','camel_blade_pass.json':'camel_blade_pass_reads_sha256',
                    'camel_profile_points.json':'camel_profile_reads_sha256',
                    'axel_exit_points.json':'axel_exit_reads_sha256',
                    'axel_exit_steel.json':'axel_exit_steel_reads_sha256',
                    'airborne_mass_review.json':'ballistic_reads_sha256','jump_plant_review.json':'plant_ground_reads_sha256',
                    'four_jump_dynamics.json':'jump_steel_source_sha256',
                    'layback_entry_review.json':'layback_entry_reads_sha256',
                    'spin_entry_cut_review.json':'spin_entry_cut_sha256',
                    'gravity_review.json':'gravity_flight_sha256','glide_source_review.json':'glide_source_sha256',
                    'knee_path_review.json':'knee_path_sha256','extension_support_review.json':'knee_roles_sha256',
                    'stationary_knee_review.json':'stationary_knee_reads_sha256',
                    'held_pose_review.json':'held_pose_reads_sha256',
                    'articulation_source_review.json':'jump_neck_reads_sha256',
                    'turn_material_review.json':'continuous_rocker_reads_sha256',
                    'first_spin_projection_review.json':'spin_projection_reads_sha256',
                    'mid_blade_review.json':'mid_blade_reads_sha256',
                    'grounded_turn_review.json':'grounded_turn_reads_sha256',
                    'photographic_motion_review.json':'photo_motion_evidence_sha256',
                    'distal_motion_review.json':'distal_photo_sha256',
                    'free_shoe_surface_review.json':'free_shoe_surface_reads_sha256',
                    'free_swing_review.json':'free_swing_reads_sha256',
                    'ice_plane_position_review.json':'ice_plane_source_sha256',
                    'near_ice_returns.json':'near_ice_returns_reads_sha256',
                    'contact_clock_review.json':'contact_curve_roles_sha256',
                    'filmed_spin_runner_review.json':'filmed_support_rail_sha256',
                    'filmed_support_turn_review.json':'filmed_support_turn_sha256',
                    'filmed_held_split_review.json':'held_split_source_sha256',
                    'filmed_overhead_catch_review.json':'held_catch_source_sha256',
                    'filmed_step_material_review.json':'finishing_face_reads_sha256',
                    'filmed_sit_grasp_review.json':'local_stance_cuff_reads_sha256',
                    'mass_ground_contact_review.json':'mass_height_flight_reads_sha256',
                    'visible_glove_review.json':'visible_glove_reads_sha256',
                    'filmed_leg_sections_review.json':'filmed_leg_sections_sha256',
                    'cut_pose_review.json':'cut_pose_reads_sha256',
                    'supported_kick_review.json':'supported_kick_reads_sha256',
                    'jump_fold_review.json':'jump_fold_reads_sha256',
                    'grounded_rocker_review.json':'grounded_rocker_reads_sha256',
                    'continuous_mass_support_review.json':'mass_height_flight_reads_sha256'}.get(filename)
        if source_key in fn.packet and not evidence.is_file():
            raise ValueError('Missing source-bound motion review '+filename)
        if filename=='filmed_jaw_review.json' and 'jaw_photo_sha256' in fn.packet and not evidence.is_file():
            raise ValueError('Missing the fitted jaw review')
        if filename=='filmed_raised_glide_review.json' and 'filmed_limb_mask_sha256' in fn.packet and not evidence.is_file():
            raise ValueError('Missing the source comparison for the extended free leg')
        if evidence.exists():
            item=json.loads(evidence.read_text(encoding='utf8'))
            if item['parameter_sha256']!=fp or item['source_sha256']!=doc['source']['sha256']:
                raise ValueError('Different motion or source in '+filename)
            if filename=='filmed_jaw_review.json':
                if item['camera_sha256']!=str(fn.packet['camera_sha256']):raise ValueError('Wrong jaw review camera')
                if 'jaw_photo_sha256' in fn.packet:
                    np.testing.assert_array_equal(item['photo_sha256'],fn.packet['jaw_photo_sha256'])
            if filename=='mass_ground_contact_review.json' and 'between_exposures' in item:
                samples=detail/'mass_support_samples.npz';summary=item['between_exposures']
                if _sha256(samples)!=summary['samples_sha256']:raise ValueError('Changed ice reaction samples')
                with np.load(samples) as tested:
                    if str(tested['parameter_sha256'])!=fp or str(tested['source_sha256'])!=doc['source']['sha256']:
                        raise ValueError('Different source or motion in sampled ice reactions')
                    n=summary['subdivisions']
                    if type(n) is not int or n<2:raise ValueError('Invalid subframe clock')
                    clock=np.r_[np.linspace(fn.times[:-1],fn.times[1:],n,endpoint=False,axis=1).ravel(),fn.times[-1]]
                    np.testing.assert_array_equal(clock,tested['source_s'])
                    gap=tested['body_and_gear_minimum_m'];force=tested['specific_reaction_m_s2']
                    if not np.isfinite(gap).all() or not np.isfinite(force).all():raise ValueError('Nonfinite ice support samples')
                    loaded=tested['outside_flight_brackets']&(force>item['minimum_specific_reaction_m_s2'])
                    if summary['samples']!=len(clock) or any(v!=np.sum(loaded&(gap>float(k))) for k,v in
                            summary['samples_by_minimum_gap_m'].items()):
                        raise ValueError('Ice reaction counts disagree with the saved source-time samples')
            if filename in ('filmed_raised_glide_review.json','filmed_revolving_leg_review.json'):
                if (item['camera_sha256']!=str(fn.packet['camera_sha256']) or
                        _sha256(reg.with_name(item['source_readings']))!=item['reads_sha256'] or
                        item['reads_sha256'] not in fn.packet.get('source_material_fit_history',[])):
                    raise ValueError('Different free-leg observations or camera')
                if filename=='filmed_raised_glide_review.json':
                    np.testing.assert_array_equal(item['revised_outline_sha256'],fn.packet.get('filmed_limb_mask_sha256',[]))
                    if len(item['revised_outline_sha256']):
                        from .programme_subject_evidence import filmed_limb_masks
                        from .programme_world_fit import calibration
                        _,original_pts,_,camera=calibration(reg)
                        np.testing.assert_array_equal(original_pts,catalog.pts)
                        exposures=[int(original_pts[i]) for i,_,_,_ in
                                   filmed_limb_masks(fn.packet,reg,out,original_pts,camera.shot_ids)]
                        np.testing.assert_array_equal(item['revised_outline_pts'],exposures)
            if filename in ('filmed_spin_runner_review.json','filmed_held_split_review.json','filmed_support_turn_review.json',
                            'filmed_overhead_catch_review.json','filmed_blind_pairs_review.json','filmed_step_material_review.json',
                            'filmed_head_outline_review.json','visible_glove_review.json','grounded_rocker_review.json',
                            'filmed_leg_sections_review.json','cut_pose_review.json','supported_kick_review.json','jump_fold_review.json'):
                reads=reg.parent/item['source_readings']
                if (item['camera_sha256']!=str(fn.packet['camera_sha256']) or _sha256(reads)!=item['reads_sha256']
                        or (source_key in fn.packet and item['reads_sha256'] not in np.atleast_1d(fn.packet[source_key]))):
                    raise ValueError('Different source measurements for '+filename)
                if filename=='cut_pose_review.json' and 'cut_skate_reads_sha256' in fn.packet:
                    steel=reg.with_name(str(fn.packet['cut_skate_reads_name']))
                    if item.get('skate_readings_sha256')!=str(fn.packet['cut_skate_reads_sha256']) or _sha256(steel)!=item['skate_readings_sha256']:
                        raise ValueError('Different camera-change blade measurements')
                if filename=='supported_kick_review.json' and 'supported_kick_outline_sha256' in fn.packet:
                    outline=reg.with_name(str(fn.packet['supported_kick_outline_name']))
                    if item.get('support_outline_sha256')!=str(fn.packet['supported_kick_outline_sha256']) or _sha256(outline)!=item['support_outline_sha256']:
                        raise ValueError('Different filmed supporting boot outline')
                if filename=='jump_fold_review.json' and 'jump_leg_outline_sha256' in fn.packet:
                    outline=reg.with_name(str(fn.packet['jump_leg_outline_name']))
                    record=item['leg_outlines']
                    if record['parameter_sha256']!=fp or record['reads_sha256']!=str(fn.packet['jump_leg_outline_sha256']) or _sha256(outline)!=record['reads_sha256']:
                        raise ValueError('Different revolving leg outline measurements')
            if filename in ('layback_entry_review.json','spin_entry_cut_review.json'):
                readings=reg.parent/item['source_readings']
                if (_sha256(readings)!=item['reads_sha256'] or item['reads_sha256']!=str(fn.packet[source_key])
                        or item['camera_sha256']!=str(fn.packet['camera_sha256'])):
                    raise ValueError('Spin entry review uses different film readings or camera: '+filename)
                if filename=='spin_entry_cut_review.json' and 'spin_entry_cut_detail_sha256' in fn.packet:
                    detail_reads=reg.parent/item['detail_readings']
                    if _sha256(detail_reads)!=item['detail_sha256'] or item['detail_sha256']!=str(fn.packet['spin_entry_cut_detail_sha256']):
                        raise ValueError('Spin entry detail readings differ from the fitted landmarks')
            if filename=='continuous_mass_support_review.json':
                hashes={_sha256(reg.with_name(name)) for name in item['read_files_sha256']}
                required={str(fn.packet['mass_height_flight_reads_sha256']),str(fn.packet['mass_runner_reads_sha256'])}
                if 'mass_height_ground_reads_sha256' in fn.packet:required.add(str(fn.packet['mass_height_ground_reads_sha256']))
                if 'mass_height_extra_flight_sha256' in fn.packet:required.add(str(fn.packet['mass_height_extra_flight_sha256']))
                if (not required<=hashes or item['camera_sha256']!=str(fn.packet['camera_sha256'])
                        or any(_sha256(reg.with_name(k))!=v for k,v in item['read_files_sha256'].items())):
                    raise ValueError('Different filmed supports or camera for the mass trajectory')
            if filename=='filmed_sit_grasp_review.json':
                bindings=item['read_files_sha256']
                if (item['camera_sha256']!=str(fn.packet['camera_sha256']) or
                        not {str(fn.packet['local_stance_cuff_reads_sha256']),str(fn.packet['local_glide_source_sha256'])}
                        <=set(bindings.values()) or any(_sha256(reg.with_name(k))!=v for k,v in bindings.items())):
                    raise ValueError('Different sleeve or supporting shoe observations for the sit spin')
            if filename in ('filmed_windmill_hand_review.json','filmed_s15_hand_review.json','filmed_s17_hand_review.json',
                            'filmed_cartwheel_left_review.json','filmed_cartwheel_right_review.json'):
                if (item['camera_sha256']!=str(fn.packet['camera_sha256']) or
                        _sha256(reg.with_name(item['source_readings']))!=item['reads_sha256'] or
                        item['reads_sha256'] not in fn.packet['ice_brush_source_hashes']):
                    raise ValueError('Different hand contact or filmed observations for '+filename)
                reviewed_hand_sources.add(item['reads_sha256'])
            if filename=='four_jump_dynamics.json':
                reads=reg.parent/item['source_readings']
                if _sha256(reads)!=item['reads_sha256'] or item['camera_sha256']!=str(fn.packet['camera_sha256']):
                    raise ValueError('Jump measurements use different blade observations or camera')
                if 'jump_pair_source_sha256' in fn.packet:
                    pair=reg.parent/item['pair_readings']
                    trace=Path(item['trace']['path'])
                    if (_sha256(pair)!=item['pair_reads_sha256'] or item['pair_reads_sha256']!=str(fn.packet['jump_pair_source_sha256'])
                            or trace.resolve().parent!=detail.resolve() or _sha256(trace)!=item['trace']['sha256']):
                        raise ValueError('Bilateral jump film readings or exported curves differ')
                if 'jump_blur_source_sha256' in fn.packet:
                    blur=reg.parent/item['blur_readings']
                    spots=reg.parent/item['new_review']['source_readings']
                    if (_sha256(blur)!=item['blur_reads_sha256'] or item['blur_reads_sha256']!=str(fn.packet['jump_blur_source_sha256'])
                            or _sha256(spots)!=item['new_review']['sha256']):
                        raise ValueError('Shared-view jump observations have changed')
                if 'jump_exit_boot_source_sha256' in fn.packet:
                    exit_reads=reg.parent/item['exit_source_readings']
                    if (_sha256(exit_reads)!=item['exit_reads_sha256']
                            or item['exit_reads_sha256']!=str(fn.packet['jump_exit_boot_source_sha256'])):
                        raise ValueError('Landing boot positions refer to another source reading')
                if 'comparison' in item:
                    comparison=item['comparison']
                    movie_path=Path(comparison['video'])
                    if (comparison['parameter_sha256']!=fp or comparison['source_sha256']!=doc['source']['sha256']
                            or movie_path.resolve().parent!=detail.resolve() or _sha256(movie_path)!=comparison['video_sha256']):
                        raise ValueError('Jump comparison uses a different motion or movie')
                    surface['jump_comparison']={'video':str(movie_path),'sha256':comparison['video_sha256'],
                                                'source_windows':comparison['source_windows'],'frames':comparison['frames']}
                if [r['name'] for r in item['flights']]!=list(fn.packet['filmed_jump_names']):
                    raise ValueError('Jump measurements and registered flights differ')
                observed=[[r['support'][phase]['joint_estimate_s'] for phase in ('takeoff','landing')]
                          for r in item['flights']]
                np.testing.assert_allclose(observed,fn.packet['filmed_jump_transitions_s'],rtol=0,atol=1e-9)
            if filename=='first_spin_projection_review.json':
                comparison=item['comparison']
                clip=Path(comparison['video'])
                for parameter,binding in item['fit_inputs'].items():
                    if str(fn.packet[parameter])!=binding['sha256'] or _sha256(Path(binding['path']))!=binding['sha256']:
                        raise ValueError('First spin fit inputs have changed')
                for field in ('new_source_check','spot_observations','entry_observations'):
                    binding=item[field]
                    if _sha256(Path(binding['path']))!=binding['sha256']:
                        raise ValueError('First spin source marks have changed')
                lo,hi=np.searchsorted(catalog.pts,item['source_pts'])
                if (item['reads_sha256']!=str(fn.packet['spin_projection_reads_sha256'])
                        or comparison['parameter_sha256']!=fp or comparison['source_sha256']!=doc['source']['sha256']
                        or comparison['reference_sha256']!=str(fn.packet['spin_projection_parent_sha256'])
                        or hi>=len(catalog.pts) or hi<lo or list(catalog.pts[[lo,hi]])!=item['source_pts']
                        or hi-lo+1!=item['frames']
                        or comparison['source_pts']!=item['source_pts'] or comparison['frames']!=item['frames']
                        or clip.resolve().parent!=detail.resolve() or _sha256(clip)!=comparison['video_sha256']):
                    raise ValueError('First spin comparison has different motion, source clock or source observations')
                surface['first_spin_comparison']={'video':str(clip),'sha256':comparison['video_sha256'],
                                                  'frames':comparison['frames'],'source_s':comparison['source_s']}
            if filename=='step_plausibility_review.json':
                bindings=item['source_readings']
                if not bindings:
                    raise ValueError('Skating step review has no source observations')
                for binding,reading in bindings.items():
                    if binding not in fn.packet or reading['sha256']!=str(fn.packet[binding]):
                        raise ValueError('Different source observations in skating step review')
                    if _sha256(Path(reading['path']))!=reading['sha256']:
                        raise ValueError('Skating step observations have changed')
                comparison=item.get('comparison_video')
                if comparison is not None:
                    comparison_path=Path(comparison['video'])
                    if (comparison['parameter_sha256']!=fp or comparison['source_sha256']!=doc['source']['sha256']
                            or comparison['frames']!=len(catalog.pts) or comparison_path.resolve().parent!=detail.resolve()
                            or _sha256(comparison_path)!=comparison['video_sha256']):
                        raise ValueError('Different side-by-side skate replay')
                    surface['skating_step_comparison']={'video':str(comparison_path),'sha256':comparison['video_sha256'],
                                                        'frames':comparison['frames'],'source_s':comparison['source_s']}

            if filename=='anatomical_boot_review.json':
                model_digest = (str(fn.packet['boot_shaped_model_sha256']) if 'boot_shaped_model_sha256' in fn.packet
                                else _sha256(SMPLX_MODEL))
                if item['model_sha256'] != model_digest:
                    raise ValueError('Different shaped foot model in boot review')
            if filename=='mid_blade_review.json' and 'mid_support_reads_sha256' in fn.packet:
                if item.get('support_reads_sha256')!=str(fn.packet['mid_support_reads_sha256']):
                    raise ValueError('Different source support intervals in mid-programme blade review')
            if filename in ('decoded_source_clock.json','motion_spot_frames.json','opening_motion_comparison.json','held_film_comparison.json') and item.get('movie_sha256')!=movie_hash:
                raise ValueError('Source clock or motion frames refer to a different encoded review')
            if filename=='held_film_comparison.json':
                if any(_sha256(Path(image['path']))!=image['sha256'] for image in item['images']):
                    raise ValueError('Different decoded comparison images')
            if filename=='knee_path_review.json':
                for field,binding in [('foot_reads_sha256','knee_boot_reads_sha256'),('roles_sha256','knee_roles_sha256')]:
                    if binding in fn.packet and item.get(field)!=str(fn.packet[binding]):
                        raise ValueError('Photographed knees use different foot observations')
            legacy_gravity=filename=='gravity_review.json' and 'reads_sha256' not in item and 'outside_confirmed_air' not in item
            digest_key='evidence_sha256' if filename in ('photographic_motion_review.json','distal_motion_review.json') else 'reads_sha256'
            combined_support=(filename in ('jump_plant_review.json','spin_plant_review.json')
                              and 'subframe_support_reads_sha256' in fn.packet and 'source_readings' in item)
            if combined_support:
                source_file=reg.with_name(item['source_readings'])
                actual=json.loads(source_file.read_text(encoding='utf8'))
                family='jumps' if filename=='jump_plant_review.json' else 'spins'
                if (not actual.get(family) or actual['source_sha256']!=doc['source']['sha256']
                        or _sha256(source_file)!=item['reads_sha256'] or item['camera_sha256']!=doc['camera']['sha256']
                        or item['reads_sha256'] not in np.atleast_1d(fn.packet['subframe_support_reads_sha256'])):
                    raise ValueError('Different filmed contact observations in '+filename)
            elif source_key in fn.packet and not legacy_gravity:
                binding=fn.packet[source_key]
                if filename in ('filmed_held_split_review.json','filmed_overhead_catch_review.json'):binding=binding[0]
                if item.get(digest_key)!=str(binding):raise ValueError('Different filmed observations in '+filename)
            if filename=='photographic_motion_review.json' and 'photo_extra_material_sha256' in fn.packet:
                if str(fn.packet['photo_extra_material_sha256']) not in item.get('read_files_sha256',{}).values():
                    raise ValueError('Missing registered source readings of the rotating skates')
                if not set(fn.packet.get('photo_extra_material_series_sha256',[])).issubset(item['read_files_sha256'].values()):
                    raise ValueError('Incomplete steel extent review')
            surface[key]=dict(path=str(evidence),sha256=_sha256(evidence))
    if not set(fn.packet.get('floor_hand_release_sha256',[]))<=reviewed_hand_sources:
        raise ValueError('A filmed hand released during blade placement lacks its fitted skin review')
    if 'boot_shell_local_m' in fn.packet and not {'anatomical_boot_fit','whole_skin_against_ice'}<=surface.keys():
        raise ValueError('Missing shaped footwear or posed skin review')
    if 'mass_plane_reference_sha256' in fn.packet:
        item=json.loads((detail/'horizontal_mass_fit_review.json').read_text(encoding='utf8'))
        if item['reference_sha256']!=str(fn.packet['mass_plane_reference_sha256']):
            raise ValueError('Horizontal mass review used a different reference motion')
    action_checks=detail/'action_source_checks.json'
    if action_checks.exists():
        review=json.loads(action_checks.read_text(encoding='utf8'))
        if review['parameter_sha256']!=fp or review['source_sha256']!=doc['source']['sha256']:
            raise ValueError('Wrong action source review')
        surface['action_source_checks']=dict(path=str(action_checks),frames=review['frames'],summary=review['summary'])
    motion_checks=detail/'source_motion_review.json'
    if motion_checks.exists():
        review=json.loads(motion_checks.read_text(encoding='utf8'))
        if review['parameter_sha256']!=fp or review['source_sha256']!=doc['source']['sha256']:
            raise ValueError('Wrong source motion comparison')
        surface['source_motion_review']=dict(path=str(motion_checks),sha256=_sha256(motion_checks),
            opening_pelvis=review['opening_pelvis'],spins=review['spins'],heldout_pivot_px=review['heldout_pivot_px'],
            opening_standing_pelvis=review.get('opening_standing_pelvis'),opening_standing_blades=review.get('opening_standing_blades'),
            outside_rotation_third_difference_cm=review.get('outside_rotation_third_difference_cm'),
            rotating_frame_third_difference_cm=review.get('rotating_frame_third_difference_cm'),
            independent_two_exposures_px=review.get('independent_two_exposures_px'),support_rotations=review.get('support_rotations'))
    with np.load(path) as packet:
        if 'jump_leg_reads_sha256' in packet:
            jump_file=detail/'jump_legs_review.json'
            report=json.loads(jump_file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['jump_leg_reads_sha256'])):
                raise ValueError('Different source or trajectory for airborne leg review')
            surface['jump_legs']=dict(path=str(jump_file),sha256=_sha256(jump_file),metrics=report['metrics'])
            if 'jump_leg_series_sha256' in packet:
                series=[]
                for digest in packet['jump_leg_series_sha256'].tolist():
                    file=detail/('jump_legs_'+digest[:16]+'.json')
                    check=json.loads(file.read_text(encoding='utf8'))
                    if (check['source_sha256']!=doc['source']['sha256'] or check['parameter_sha256']!=fp
                            or check['reads_sha256']!=digest):
                        raise ValueError('Incorrect source or trajectory in multi-jump review')
                    series.append(dict(path=str(file),sha256=_sha256(file),metrics=check['metrics'],
                                       source_observations=check['reads']))
                surface['jump_leg_series']=series
        if 'air_rocker_reads_sha256' in packet:
            file=detail/'air_rocker_review.json'
            report=json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['air_rocker_reads_sha256'])):
                raise ValueError('Different source or trajectory for jump skate orientations')
            surface['air_rockers']=dict(path=str(file),sha256=_sha256(file),windows=report['windows'])
        if 'support_shaft_reads_sha256' in packet:
            file=detail/'support_shaft_review.json'
            report=json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['support_shaft_reads_sha256'])):
                raise ValueError('Different source or trajectory for support shaft review')
            surface['support_shafts']=dict(path=str(file),sha256=_sha256(file),holds=report['holds'])
        if 'arm_turn_reads_sha256' in packet:
            file=detail/'source_arm_review.json'
            report=json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['arm_turn_reads_sha256'])):
                raise ValueError('Different source or trajectory for turning arms')
            surface['source_arms']=dict(path=str(file),sha256=_sha256(file),windows=report['windows'])
        if 'shoulder_turn_reads_sha256' in packet:
            file=detail/'source_shoulder_review.json'
            report=json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['shoulder_turn_reads_sha256'])):
                raise ValueError('Different source or trajectory for the shoulder turn')
            surface['source_shoulders']=dict(path=str(file),sha256=_sha256(file),windows=report['windows'])
        if 'pelvis_shaft_reads_sha256' in packet:
            file=detail/'pelvis_shaft_review.json'
            report=json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp
                    or report['reads_sha256']!=str(packet['pelvis_shaft_reads_sha256'])):
                raise ValueError('Different source or trajectory for rotating pelvis')
            surface['pelvis_and_shaft']=dict(path=str(file),sha256=_sha256(file),holds=report['holds'])
        knee_file=detail/'support_knee_review.json'
        if knee_file.exists():
            report=json.loads(knee_file.read_text(encoding='utf8'))
            if report['source_sha256']!=doc['source']['sha256'] or report['parameter_sha256']!=fp:
                raise ValueError('Support-knee check belongs to another trajectory')
            surface['support_knees']=dict(path=str(knee_file),sha256=_sha256(knee_file),holds=report['holds'])
        sit_review = detail/'sit_motion_review.json'
        if sit_review.exists() or 'sit_motion_reads_sha256' in packet:
            report = json.loads(sit_review.read_text(encoding='utf8'))
            if report['source_sha256'] != doc['source']['sha256'] or report['parameter_sha256'] != fp:
                raise ValueError('Sit-spin check belongs to another trajectory')
            if 'sit_motion_reads_sha256' in packet and report['reads_sha256'] not in packet['sit_motion_reads_sha256']:
                raise ValueError('Sit-spin check belongs to different observations')
            surface['sit_motion'] = dict(path=str(sit_review),sha256=_sha256(sit_review),
                                         before=report['before'],after=report['after'],reads_sha256=report['reads_sha256'])
        if 'spin_com_source_sha256' in packet:
            file = detail/'spin_com_review.json'
            report = json.loads(file.read_text(encoding='utf8'))
            if (report['source_sha256'] != doc['source']['sha256'] or report['parameter_sha256'] != fp
                    or report['events_sha256'] != str(packet['spin_com_source_sha256'])):
                raise ValueError('Different source holds or trajectory for the COM review')
            surface['spin_com_dynamics'] = dict(path=str(file),sha256=_sha256(file),holds=len(report['holds']))
            if 'support_tangent_events_sha256' in packet:
                if str(packet['support_tangent_events_sha256'])!=report['events_sha256']:
                    raise ValueError('Different physical support intervals for the continuous root')
                verified=[h['analytic_vertical_acceleration'] for h in report['holds']]
                surface['spin_com_dynamics']['minimum_analytic_vertical_m_s2']=min(v['min_m_s2'] for v in verified)
                surface['spin_com_dynamics']['analytic_samples']=sum(v['samples'] for v in verified)
        articulation = detail/'native_articulation.json'
        if articulation.is_file():
            review = json.loads(articulation.read_text(encoding='utf8'))
            if review['parameter_sha256'] != fp or review['source_sha256'] != doc['source']['sha256']:
                raise ValueError('Wrong source action or motion for articulation review')
            surface['native_articulation'] = dict(path=str(articulation),sha256=_sha256(articulation),
                                                  windows=len(review['windows']),reads_sha256=review['reads_sha256'])
        if 'glide_support_sha256' in packet:
            file=detail/'native_glides.json';r=json.loads(file.read_text(encoding='utf8'))
            if r['parameter_sha256']!=fp or r['reads_sha256']!=str(packet['glide_support_sha256']) or r['source_sha256']!=doc['source']['sha256']:
                raise ValueError('Different source or trajectory for the observed glides')
            surface['native_glides']=dict(path=str(file),sha256=_sha256(file),windows=r['windows'])
        if 'leather_tracks_sha256' in packet:
            file=detail/'leather_material_review.json'
            check=json.loads(file.read_text(encoding='utf8'))
            if (check['parameter_sha256']!=fp or check['source_sha256']!=doc['source']['sha256'] or
                    check['reference_sha256']!=str(packet['leather_reference_sha256']) or
                    check['evidence_sha256']!=str(packet['leather_tracks_sha256']) or
                    _sha256(Path(check['evidence']))!=check['evidence_sha256']):
                raise ValueError('Wrong projected leather, trajectory or native motion evidence')
            surface['leather_material_motion']=dict(path=str(file),sha256=_sha256(file),after=check['after'])
        if 'runner_motion_reads_sha256' in packet:
            file=detail/'runner_tracking_review.json'
            check=json.loads(file.read_text(encoding='utf8'))
            if (check['source_sha256']!=doc['source']['sha256'] or check['parameter_sha256']!=fp or
                    check['reads_sha256']!=str(packet['runner_motion_reads_sha256']) or
                    check['flow_sha256']!=str(packet['runner_motion_flow_sha256']) or
                    check['endview_sha256']!=str(packet['runner_endview_evidence_sha256'])):
                raise ValueError('Wrong native runner motion review')
            surface['runner_tracking']=dict(path=str(file),sha256=_sha256(file),metrics=check['after']['metrics'])
        if 'runner_fragment_sha256' in packet:
            file=detail/'native_runner_review.json';r=json.loads(file.read_text(encoding='utf8'))
            if r['parameter_sha256']!=fp or r['reads_sha256']!=str(packet['runner_fragment_sha256']) or r['source_sha256']!=doc['source']['sha256']:
                raise ValueError('Different local steel review')
            surface['native_runner_fragments']=dict(path=str(file),sha256=_sha256(file),heldout_px=r['heldout_px'])
            for metric in ('heldout_extent_excess_px','heldout_sweep_band_excess_px','heldout_endpoint_px','heldout_visible_extreme_px','heldout_toe_px'):
                if r.get(metric):
                    surface['native_runner_fragments'][metric]=r[metric]
        if str(packet.get('skate_appearance',''))=='tights_over_cuff':
            file=detail/'exposed_boot_review.json';r=json.loads(file.read_text(encoding='utf8'))
            if (r['coverage']!='tights_over_cuff' or r['source_sha256']!=doc['source']['sha256']
                    or r['parameter_sha256']!=fp or r['evidence_sha256']!=str(packet['exposed_boot_observations_sha256'])):
                raise ValueError('Exposed boot review belongs to another trajectory or source')
            surface['exposed_boot']=dict(path=str(file),sha256=_sha256(file),coverage=r['coverage'],
                native_foot_exposures=r['native_foot_exposures'],manual_heldout_px=r['manual_heldout_px'],
                photo_heldout_normal_px=r['photo_heldout_normal_px'])
            if 'photo_heldout_outline_distance_px' in r:
                surface['exposed_boot']['photo_heldout_outline_distance_px']=r['photo_heldout_outline_distance_px']
    datafile=target.with_suffix('.npz')
    record=dict(schema='rinkspace.source-time-body-skates.v1',status='full_programme_review_candidate',
              athlete=programme_name(reg,doc),programme=doc['programme_id'],sha256=fp,parameters=str(datafile),runtime=str(runtime),
              source=doc['source'],camera=doc['camera'],geometry=doc['geometry_binding']['snapshot'],
              source_time_base=list(catalog.time_base),source_pts=[int(catalog.pts[0]),int(catalog.pts[-1])],
              frames=len(catalog.pts),cuts=len(catalog.navigation_points()),flights=len(catalog.navigation_points('events')),
              continuous_function='calibration.program_tracking.body_tracking.programme_world_motion.ProgrammeMotion',
              trajectory_reference='model_com',viewer_tracking_field='com_world_mid',
              equipment='两只鞋刀各为刚体，每只六个固定材料节点，随各自三轴踝关节运动',
              review=dict(video=str(movie),sha256=movie_hash,source_time_label=True,single_frame=True,audio=has_audio,
                          body_nodes=55,skate_nodes_per_foot=6,three_d_cache=str(cache),audit=str(detail/'audit.json'),
                          silhouette_iou_p10_p50_p90=mask_iou,source_silhouette=str(detail/'silhouette.npz'),**surface),
              limits='单机位遮挡段按前后源帧及骨链连续性推断。人体尺度、质心及冰面接触均为给定场地和形体模型条件下的估计。')
    if 'skate_mesh_local_m' in fn.packet:
        np.testing.assert_array_equal(seq.state['skate_mesh_faces'],fn.packet['skate_mesh_faces'])
        np.testing.assert_allclose(seq.state['skate_mesh_local_m'],fn.packet['skate_mesh_local_m'],atol=1.e-7,rtol=0)
        record['equipment']='双鞋随左右踝刚性运动。交互回放与原片回投共用鞋面、鞋底、鞋跟、刀架和钢刃实体。'
        receipts={}
        for title,filename in [('dimensions','skate_dimensions.json'),('skin','assembled_upper_skin.json'),
                               ('ice_and_steel','solid_steel_check.json'),('film','projected_skate_review.json')]:
            report=detail/filename
            if report.is_file():
                published=json.loads(report.read_text(encoding='utf8'))
                if published['parameter_sha256']!=fp:raise ValueError('Skate review belongs to another set of parameters')
                receipts[title]=dict(path=str(report),sha256=_sha256(report))
        record['review']['skate_assembly']=receipts
    from rinkspace.review.body_storage import Programme
    if previous_registration is not None:
        if previous_registration.resolve().parent!=target.resolve().parent or previous_registration.resolve()==target.resolve():
            raise ValueError('Comparison registration must be a separate programme file')
        old=json.loads(previous_registration.read_text(encoding='utf8'))
        if (old['programme']!=record['programme'] or old['source']['sha256']!=doc['source']['sha256']
                or _sha256(Path(old['parameters']))!=old['sha256']):
            raise ValueError('Previous programme registration or its motion has changed')
        record.update(previous_registration=previous_registration.name,previous_parameter_sha256=old['sha256'])
    _publish_registration(Programme.from_binding(reg.parent),target,path,record,catalog.pts)


def _publish_registration(scope,target,path,record,pts):
    """Switch the verified trajectory and its reference protection in one publication lock."""
    import shutil
    from rinkspace.review.body_storage import BodyReview,source_clock,rotate,retire_preview_meshes
    datafile=target.with_suffix('.npz')
    pending=datafile.with_suffix('.pending.npz')
    for p in (target,datafile,pending,target.with_suffix('.pending.json')):
        if len(str(p.resolve()).encode('utf-16-le'))//2>=260:raise ValueError('Path too long')
    movie=Path(record['review']['video'])
    cache=Path(record['review']['three_d_cache'])
    runtime=Path(record['runtime'])
    source=record['source']
    fp=record['sha256']
    with scope.commit_lock():
        if _sha256(movie)!=record['review']['sha256'] or not (cache/'metadata.json').is_file():
            raise ValueError('Review changed before registration')
        if _sha256(path)!=fp or _sha256(source['path'])!=source['sha256']:
            raise ValueError('Source or motion changed before registration')
        if not datafile.is_file() or _sha256(datafile)!=fp:
            shutil.copyfile(path,pending)
            if _sha256(pending)!=fp:raise ValueError('Parameter copy mismatch')
            pending.replace(datafile)
        dump(target,record)
        if scope.owns(movie):
            review=BodyReview('body_reprojection',movie,record['review']['sha256'],path,fp,Path(source['path']),
                              source_clock(pts,record['source_time_base']),source_sha256=source['sha256'])
            rotate(scope,review,registrations=(target,))
    retire_preview_meshes(scope,config=runtime/'viewer3d.json',active=(cache,),registrations=(target,))
