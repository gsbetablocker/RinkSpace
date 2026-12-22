from source_camera_rebind import checked_entry, write
from calibration.program_tracking.body_tracking.skate_delivery import export_candidate
from calibration.program_tracking.body_tracking.actual_observation_ledger import update_source_observation_export
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.programme_com import export_com_diagnostics
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from rinkspace.domain.parameters import ParameterState,SceneParameterModel
from rinkspace.session.gpu_geometry import NativeSceneGPU
from rinkspace.review.scene import sample_native_review_scene
from delivery_cache import export_inputs, export_identity, identity_fields, matches_archive
import shutil


def bind_playback_inputs(config, prepared, config_base):
    from pathlib import Path
    from joint_evidence import DATA, PROGRAM, PROJECT, digest
    from rinkspace.storage import AssetStore

    source_work = PROGRAM / 'source_work'
    canonical = source_work / 'body_prepared'
    if Path(prepared).resolve() != canonical.resolve():
        return
    config['source_run'] = str(canonical)
    navigation = config.get('source_navigation')
    if navigation:
        assets = AssetStore(PROJECT, data_root=DATA)
        inherited = assets.resolve(navigation, base=Path(config_base).parent)
        current = source_work / 'navigation.json'
        if inherited.is_file() and current.is_file() and digest(inherited) == digest(current):
            config['source_navigation'] = str(current)


def export(prepared, output, registration, config_base, ledger):
    import json,numpy as np
    from compare import bind
    from source_review import digest
    from pathlib import Path
    current=output/'candidate.npz'
    inputs=export_inputs(prepared,output,registration,ledger)
    ref,cam,info,doc,packet=bind(prepared,output/'source.json',current)
    identity=export_identity(inputs,info)
    if export_inputs(prepared,output,registration,ledger)!=inputs:
        raise ValueError('Replay inputs changed while binding the saved programme')
    articulation=doc.get('single_programme_joint_trajectory',{}).get('articulation_refit')
    pts=ref.p['pts']; ratio=ref.binding.ratio; n=len(pts)
    print('Exporting midpoint states and source projections',flush=True)
    dest=output/'result.npz'
    needs_export=not matches_archive(dest,identity)
    if needs_export:
        result=export_candidate(prepared,output,ref,cam,info,doc.get('supports',[]),write=False)
        mass=ContinuousMassGeometry(ref)
        state=fk_state(ref,ref.at(ref.times),np.zeros((n,69)))
        centres,rotations=mass.from_pose(state)
        result.update(export_com_diagnostics(mass,ref.times,centres,rotations))
        ground=result['com_world_mid'].copy();ground[:,2]=0.
        result.update(com_projection_world_mid=ground,native_body_local_R_mid=state['local_R'],
            native_body_FK_world_R_mid=state['Q'][:,None]@state['frames'],
            P_velocity_world_mps=ref.root_derivative(ref.times,1)*ratio,
            shared_betas=ref.p['shared_betas'],shared_body_scale=ref.p['body_scale'],
            ice_plane_known=np.array(ref.ice_plane_known),
            sequence_contact_modes=packet['sequence_contact_modes'],sequence_contact_status=packet['sequence_contact_status'],
            sequence_contact_provenance=np.array('Parent mode hypotheses, no new measured contacts'),
            source_action_ledger_sha256=np.array(digest(output/'source.json')),
            transfer_parameter_sha256=np.array(digest(current)))
        with np.load(ledger) as z: observations={k:z[k] for k in z}
        joint_refit='joint_source_fit_json' in packet
        used=np.arange(n,dtype=int) if joint_refit else np.array([],dtype=int)
        update_source_observation_export(result,observations,ledger,used)
        if joint_refit:
            from opening_support import verify
            rule=json.loads(str(packet['programme_double_support_json']))
            if 'csk_seconds' not in packet:
                verify(ref,ref.absolute_curve,rule)
            result['programme_double_support_json']=packet['programme_double_support_json']
            result['joint_source_fit_json']=packet['joint_source_fit_json']
            if json.loads(str(packet['joint_source_fit_json'])).get('stage')=='single_programme_joint_trajectory':
                with np.load(output/'modes.npz') as modes:
                    np.testing.assert_array_equal(modes['pts'],pts)
                    result.update(joint_contact_decision=modes['decision'],joint_conditioned_feet=modes['conditional_foot'],
                                  sequence_contact_provenance=np.array('Single selected programme contact schedule; occluded events are estimates.'))
            if json.loads(str(packet['joint_source_fit_json'])).get('stage')=='whole_programme_body_skates_and_action':
                with np.load(output/'modes.npz') as modes:
                    np.testing.assert_array_equal(modes['pts'],pts)
                    result.update(joint_contact_relative_weights=modes['contact'],
                        joint_contact_states=np.array(['air','left','right','both']),
                        joint_identity_relative_weights=modes['identity'],
                        joint_material_identity_relative_weights=modes['material_identity'],
                        joint_identity_states=np.array(['direct','crossed']),
                        joint_source_contact_uncertain=modes['uncertain_source'],
                        sequence_contact_provenance=np.array('Parent hypotheses; this fit is in joint_contact_relative_weights, uncalibrated'))
                    if 'decision' in modes:
                        result.update(joint_contact_decision=modes['decision'],
                            joint_contact_constrained_feet=modes['conditional_foot'],
                            joint_contact_source_fixed=modes['source_fixed'],
                            joint_contact_inferred_side=modes['inferred_one'],
                            sequence_contact_provenance=np.array('Parent sequence hypotheses retained. Current physically conditioned branch is joint_contact_decision; contact weights are uncalibrated.'))
        np.testing.assert_allclose(result['native22_world_mid'],state['native_world']*ratio,rtol=0,atol=1e-9)
        np.testing.assert_allclose(result['skate_origin_world_mid'],state['O']*ratio,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(result['source_pts'],pts)
        if articulation:
            result['programme_articulation_json']=np.array(json.dumps(articulation,ensure_ascii=False))
        if export_identity(export_inputs(prepared,output,registration,ledger),info)!=identity:
            raise ValueError('Replay inputs changed during programme export')
        result.update(identity_fields(identity))
        pending=dest.with_suffix('.pending.npz')
        np.savez_compressed(pending,**result)
        pending.replace(dest)
    scene=info['scene_binding']; field=Path(scene['structure']['path'])
    structure=json.loads(field.read_text(encoding='utf8'))
    model=SceneParameterModel(structure,field,optimize_scene=True)
    with np.load(scene['path']) as z: state=ParameterState(model.initial_state.layout,z['scene_values'])
    native=NativeSceneGPU(field,cam.core,parameter_state=state)
    samples=sample_native_review_scene(structure,cam.core,field,parameter_state=state,native=native)
    assert set(native.paths)=={cut['id'] for cut in samples['cuts']}
    folder=output/'scene';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'review_scene.npz',xyz=samples['xyz'])
    write(folder/'review_scene.json',dict(cuts=samples['cuts'],inventory=samples['inventory'],
        unlocalized=samples['missing_entities'],camera_state_sha256=info['state_sha256'],scene_values_sha256=info['scene_values_sha256']))
    np.savez(folder/'camera_snapshot.npz',board=native.scene['board'],scene_values_sha256=info['scene_values_sha256'])
    write(folder/'metric_binding.json',dict(metres_per_scene_unit=info['metres_per_scene_unit'],uniform_length_ratio=ratio,
        snapshot=scene['path'],source_span_xy_scene_units=(2*np.asarray(native.scene['board'][:2])).tolist(),
        policy='equal_weight_squared_dimension_error',verified_metre_scale=False))
    config=json.loads(config_base.read_text(encoding='utf8')); variant='okada_body_s14_1118'
    bind_playback_inputs(config, prepared, config_base)
    joint_refit='joint_source_fit_json' in packet
    if joint_refit:variant='okada_body_joint_1119'
    world_refit=joint_refit and json.loads(str(packet['joint_source_fit_json'])).get('stage')=='world_dynamics_refit'
    if world_refit:variant='okada_body_world_1119'
    fit_info=json.loads(str(packet['joint_source_fit_json'])) if joint_refit else {}
    single_programme=fit_info.get('stage')=='single_programme_joint_trajectory'
    if single_programme:variant='okada_programme_fit_1121'
    stature=fit_info if fit_info.get('stage')=='shared_stature_experiment' else None
    limb_review=fit_info.get('stage')=='source_support_and_limbs'
    if limb_review:variant='okada_support_limbs_1119'
    sitspin=fit_info.get('stage')=='sitspin_refit'
    if sitspin:variant='okada_sitspin_1119'
    if sitspin and fit_info.get('native_slip_scale'):variant='okada_sitspin_source_1119'
    spin_pair=fit_info.get('stage')=='paired_spin_refit'
    if spin_pair:variant='okada_spin_pair_1119'
    acceleration=fit_info.get('stage')=='acceleration_refit'
    if acceleration:variant='okada_acceleration_1119'
    action_glides=fit_info.get('stage') in ('source_action_glides','source_action_ground')
    if action_glides:variant='okada_action_glides_1119'
    continuity=fit_info.get('stage')=='source_continuity_refit'
    if continuity:variant='okada_continuity_1119'
    transfer=fit_info.get('stage')=='source_weight_transfer'
    if transfer:variant='okada_transfer_1119'
    pose_review=fit_info.get('stage')=='source_pose_1120'
    if pose_review:variant='okada_pose_1120'
    if stature:variant='okada_height_1119_'+stature['mode']
    shots=list(dict.fromkeys(cam.shot_ids.tolist()))
    ranges=[[int(pts[cam.shot_ids==s][0]),int(pts[cam.shot_ids==s][-1])] for s in shots]
    reg=json.loads(registration.read_text(encoding='utf8'))
    v=dict(id=variant,candidate_id=variant,kind='fullbody',shell_topology='saved',label='冈田芽衣 · 11 月 18 日标定',
        result=str(dest),result_sha256=digest(dest),parameter=str(current),parameter_sha256=digest(current),
        user_accepted=False,accuracy_accepted=False,required_saved_diagnostics=['com_world_mid'],
        body_reference_label='11 月 17 日人体',body_refinement_intervals_pts=ranges,
        body_refinement_intervals_seconds=(np.asarray(ranges)/12800.).tolist(),
        camera_binding=dict(record=checked_entry(registration),state=reg['camera'],scene=scene,
            shot_state_sha256={s:info['state_sha256'] for s in shots},frozen_camera_sha256=info['state_sha256']))
    if joint_refit:
        v.update(label='冈田芽衣 · 全节目人体与鞋刀联合重拟合',body_reference_label='11 月 18 日相机迁移版')
        config.update(review_status='开场双刀持续支撑由用户确认；其余遮挡处为单机位三维估计。',
                      source_review_model_trajectory_default=False)
        config['initial_visible'].update(trajectory=False,com_projection=False,com=False)
    if single_programme:
        v.update(label='冈田芽衣 · 人体与双鞋刀连续轨迹',body_reference_label='11 月 21 日鞋刀装配版')
        if articulation:
            v.update(label='冈田芽衣 · 全节目转体与四肢修正版',body_reference_label='四跳修正后的人体与双鞋刀连续轨迹')
        jumps=doc.get('single_programme_joint_trajectory',{}).get('jump_pose_refit')
        if jumps:
            variant='okada_four_jump_refit'
            ranges_s=[w[1:3] for w in jumps['source_windows']]
            v.update(id=variant,candidate_id=variant,label='冈田芽衣 · 四跳人体与双鞋刀精修',
                     body_reference_label='全节目转体与四肢修正版',body_refinement_intervals_seconds=ranges_s,
                     body_refinement_intervals_pts=np.rint(np.asarray(ranges_s)*12800).astype(int).tolist())
            repair=doc['single_programme_joint_trajectory'].get('jump_exit_refit')
            if repair:
                variant='okada_jump_exits'
                windows=[row[1:3] for row in repair['source_windows']]
                v.update(id=variant,candidate_id=variant,label='冈田芽衣 · 跳跃落冰浮腿修正版',
                         body_reference_label='四跳人体与双鞋刀精修',body_refinement_intervals_seconds=windows,
                         body_refinement_intervals_pts=np.rint(np.asarray(windows)*12800).astype(int).tolist())
        if 'whole_anatomy_refit' in doc.get('single_programme_joint_trajectory',{}):
            variant='okada_programme_anatomy'
            v.update(id=variant,candidate_id=variant,label='冈田芽衣 · 全节目人体与 3Lz 复修',
                     body_reference_label='四跳落冰浮腿修正版',body_refinement_intervals_seconds=[[pts[0]/12800,pts[-1]/12800]],
                     body_refinement_intervals_pts=[[int(pts[0]),int(pts[-1])]])
    if world_refit:
        v.update(label='冈田芽衣 · 全节目世界坐标运动精修',body_reference_label='11 月 19 日人体与鞋刀联合版')
        config['initial_visible'].update(com=True,com_projection=True)
    if stature:
        mode_label={'free':'全节目共享身高','fixed':'固定身高复算'}[stature['mode']]
        v.update(label=f"冈田芽衣 · {mode_label} {stature['nominal_cm']:.2f} cm",
                 body_reference_label='固定 153 cm 三维运动版')
        config['initial_visible'].update(com=True,com_projection=True)
    if limb_review:
        v.update(label='冈田芽衣 · 支撑刀、膝与手臂精修',body_reference_label='固定 153 cm 全节目复算版')
        config['initial_visible'].update(com=True,com_projection=True)
    if sitspin:
        v.update(label='冈田芽衣 · 末段蹲转左刀精修',body_reference_label='固定 153 cm 支撑刀与四肢精修版')
        config['initial_visible'].update(com=True,com_projection=True)
    if spin_pair:
        v.update(label='冈田芽衣 · 躬身转与蹲转支撑左刀',body_reference_label='固定 153 cm 末段蹲转左刀精修版')
        config['initial_visible'].update(com=True,com_projection=True)
    if acceleration:
        v.update(label='冈田芽衣 · 全节目加速度峰值修复',body_reference_label='固定 153 cm 躬身转与蹲转版')
        config['initial_visible'].update(com=True,com_projection=True)
    if action_glides:
        v.update(label='冈田芽衣 · 原片动作引导修订',body_reference_label='全节目加速度峰值修复版')
        v['body_refinement_intervals_pts']=fit_info.get('changed_ranges_pts',ranges)
        v['body_refinement_intervals_seconds']=(np.asarray(v['body_refinement_intervals_pts'])/12800.).tolist()
    if continuity or transfer or pose_review:
        if pose_review:
            v.update(label='冈田芽衣 · 原片刀身与全身姿态复查',body_reference_label='11 月 19 日蹬冰与换足版')
        elif transfer:
            v.update(label='冈田芽衣 · 蹬冰、换足与支撑刀修订',body_reference_label='全片连续动作版')
        else:
            v.update(label='冈田芽衣 · 全片连续动作与双鞋遮挡修订',body_reference_label='原片动作引导版')
        v['body_refinement_intervals_pts']=fit_info['changed_ranges_pts']
        v['body_refinement_intervals_seconds']=(np.asarray(v['body_refinement_intervals_pts'])/12800.).tolist()
    prior_id='okada_continuity_1119' if transfer else 'okada_action_glides_1119'
    if pose_review:prior_id='okada_transfer_1119'
    prior_actions=[item for item in config.get('variants',[]) if (continuity or transfer or pose_review) and item['id']==prior_id]
    config.update(variants=[v]+prior_actions,comparison_variants=[variant]+[item['id'] for item in prior_actions],session_id=variant,default_variant=variant,latest_review_variant=variant,
        shot=variant,initial_source_pts=int(pts[0]),scene_root=str(folder),metric_binding=str(folder/'metric_binding.json'),
        camera_snapshot=str(folder/'camera_snapshot.npz'),scene_label='安卡拉 · lane4_side_1118',
        source_video=reg['source']['path'],body_scope_label='S01–S09 全节目 · s14_boards_1118',
        source_body_observations_default=False,initial_view='side')
    config['initial_visible'].update(boards=True,rink_lines=True)
    write(output/'viewer3d.json',config)
    shutil.copyfile(config_base.parent/'START_REFITTED_3D.cmd',output/'START_REFITTED_3D.cmd')
    print('Saved',dest,output/'viewer3d.json',flush=True)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    for field in ('prepared','output','registration','config_base','ledger'):parser.add_argument(field,type=lambda p:Path(p).resolve())
    export(**vars(parser.parse_args()))
