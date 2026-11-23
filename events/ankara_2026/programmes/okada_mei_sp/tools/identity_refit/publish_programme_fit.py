"""Register the verified single-camera programme parameter, reprojection, and residuals."""
import json
import shutil
from pathlib import Path
import numpy as np
from runner_image_review import WORK,ROOT,digest,write
from joint_delivery import PUBLIC,checked_path
from joint_validation import stat
from review_storage import review_commit, after_movie, NATIVE


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def publish_jump_refinement(folder):
    record=checked_path(PUBLIC/'visible_parts_1121.json')
    previous=load(record)
    summary=load(folder/'fit_summary.json')
    exit_fit=summary.get('jump_exit_refit')
    note=exit_fit or summary['jump_pose_refit']
    key=digest(folder/'candidate.npz')
    if previous['sha256']==key:
        return
    assert previous['sha256']==note['parent']
    previous_dir=Path(previous['runtime'])
    assert digest(previous_dir/'candidate.npz')==note['parent']
    video=load(folder/'video.json')
    timing=load(folder/'clock_readback.json')
    raster=load(folder/'jump_rasters.json')
    check=load(folder/'jump_trajectory_check.json')
    player=load(folder/'player_mesh_check.json')
    assert key==video['model_sha256']==check['candidate']==player['model']
    assert raster['models']==[previous['sha256'],key]
    assert video['frames']==timing['frames']==check['frames']==player['frames']
    assert digest(Path(video['path']))==timing['video_sha256']==video['video_sha256']
    with np.load(folder/'trajectory.npz') as compact:
        assert str(compact['candidate_sha256'])==key
    assert all(check['exact'][k]['exact'] for k in ('native22_world_mid','local_R_mid','skate_edge_world_mid','com_world_mid'))
    with np.load(folder/'pixel_errors.npz') as new,np.load(previous_dir/'pixel_errors.npz') as old:
        np.testing.assert_array_equal(new['pts'],old['pts'])
        t=new['pts']/12800.
        outside=~np.logical_or.reduce([(t>=a)&(t<=b) for _,a,b,_,_ in note['source_windows']])
        for k in ('boot','steel','missed_boot','missed_steel','body_iou'):
            np.testing.assert_array_equal(new[k][outside],old[k][outside])
    if exit_fit:
        anatomy=load(folder/'leg_surfaces.json')
        assert anatomy['model']==key
        assert set(anatomy['cases'])=={'3F','3T','2A','3Lz'}
        assert all(case['any_after_landing']==0 for case in anatomy['cases'].values())
        compact_exit=load(folder/'opening_compact_check.json')
        assert compact_exit['model']==key and compact_exit['cases'].keys()==anatomy['cases'].keys()
        assert all(not np.any(v['reversals_0_5_10_15ms']) for v in compact_exit['cases'].values())
        motion=load(folder/'blade_motion_review.json')
        assert motion['current']['sha256']==key
        for group,phases in [('by_interval',['all']),('between_exposures',motion['current']['between_exposures'])]:
            for phase in phases:
                for side in ('left','right'):
                    count=lambda version:motion[version][group][phase][side]['midpoint_reversals']
                    assert count('current')<=count('previous')
    # Keep the preceding public parameter at its original path. Only switch
    # the programme registration once the new parameter has been verified.
    archive=checked_path(PUBLIC/('jump_openings_1122.npz' if exit_fit else 'four_jumps_1122.npz'))
    pending=checked_path(archive.with_suffix('.pending.npz'))
    shutil.copyfile(folder/'candidate.npz',pending)
    assert digest(pending)==key
    pending.replace(archive)
    history=previous_dir/'registration.json'
    write(history,previous)
    data={k:previous[k] for k in ('query','call','source_time_base','source_seconds','shoe_order',
                                  'equipment_nodes','scale','reconstruction','shoe_nodes_in_replay')}
    data.update(parameter=str(archive),sha256=key,runtime=str(folder),frames=video['frames'],
        source=str(folder/'source.json'),source_sha256=digest(folder/'source.json'),video=video,
        previous_parameter_sha256=note['parent'],previous_registration=str(history),
        viewer=str(folder/'viewer3d.json'),viewer_launcher=str(folder/'START_REFITTED_3D.cmd'),
        query_launcher=str(folder/'QUERY_POSE.cmd'),compact_trajectory=str(folder/'trajectory.npz'),
        input_and_fit_log=str(folder/'fit_summary.json'),source_pixel_series=str(folder/'pixel_errors.npz'),
        source_windows=note['source_windows'],jump_raster_review=str(folder/'jump_rasters.json'),
        jump_dynamics=str(folder/'jump_trajectory_check.json'),source_clock_readback=str(folder/'clock_readback.json'),
        player_mesh_check=str(folder/'player_mesh_check.json'),
        method_sha256={**previous['method_sha256'],'jump_pose_refit.py':note['method'],
            'review_jump_pose.py':digest(Path(__file__).with_name('review_jump_pose.py')),
            'review_single_motion.py':digest(Path(__file__).with_name('review_single_motion.py')),
            'query_single_motion.py':digest(Path(__file__).with_name('query_single_motion.py')),
            **{k:digest(Path(__file__).resolve().parents[6]/'calibration/program_tracking/body_tracking'/k)
               for k in ('continuous_skate_mount.py','blade_trajectory.py','absolute_motion_state.py')}},
        validation='原片逐帧回投和单机位三维估计，四跳的工作时刻来自原片接触过渡。')
    if exit_fit:
        data.update(opening_surface_check=str(folder/'leg_surfaces.json'),
                    opening_blade_check=str(folder/'opening_compact_check.json'),
                    jump_source_windows=summary['jump_pose_refit']['source_windows'],
                    opening_window_fields=['jump','first','last','landing','extended'],
                    previous_surface_check=str(folder/'parent_leg_surfaces.json'))
        data['method_sha256'].update({'jump_pose_refit.py':summary['jump_pose_refit']['method'],
            'jump_exit_refit.py':note['method'],'jump_exit_surface.py':note['surface_method'],
            'jump_exit_bilateral.py':note['clearance_method'],
            'jump_exit_clearance.py':digest(Path(__file__).with_name('jump_exit_clearance.py')),
            'polish_jump_openings.py':note['subframe_method'],
            'release_blade_motion.py':note['velocity_method'],
            'review_jump_exit.py':digest(Path(__file__).with_name('review_jump_exit.py'))})
    for report in ('blade_motion_review','blade_movies','programme_review'):
        path=folder/(report+'.json')
        if path.is_file():data[report]=load(path) if report=='blade_movies' else str(path)
    write(record,data)
    print('Registered',record,key,flush=True)


def publish_whole_anatomy(folder, *, review_only=False):
    from whole_pose_audit import BASE,OUT
    record=checked_path(PUBLIC/'visible_parts_1121.json')
    previous=load(record);key=digest(folder/'candidate.npz')
    if previous['sha256']==key:return
    parent=digest(BASE/'candidate.npz')
    assert previous['sha256']==parent==load(folder/'fit_summary.json')['whole_anatomy_refit']['parent']
    check=load(folder/'programme_review.json')
    video=load(folder/'video.json');clock=load(folder/'clock_readback.json')
    player=load(folder/'player_mesh_check.json')
    assert player['model']==check['model']==video['model_sha256']==key
    assert check['parent']==parent and check['source_gear_regressions']==0
    assert check['source_foreground_iou_mean_delta']>=0 and check['newly_crossed_exposures']==0
    assert check['crossed_exposures'][1]<check['crossed_exposures'][0]
    midway=check['between_exposure_surfaces']
    assert midway['samples']==check['source_frames']-1 and midway['newly_crossed']==0
    assert midway['crossed'][1]<midway['crossed'][0]
    openings=load(folder/(folder.name+'_leg_surfaces.json'))
    assert openings['model']==key and set(openings['cases'])=={'3F','3T','2A','3Lz'}
    assert all(case['any_after_landing']==0 for case in openings['cases'].values())
    assert Path(check['mesh_scan']).name==folder.name+'_player.npz'
    for phase in ('air','whole'):
        amplitudes=[check['lutz_phases'][run][phase]['local_rotation_step_change_deg_p95_max'] for run in (BASE.name,folder.name)]
        assert amplitudes[1][0]<amplitudes[0][0] and amplitudes[1][1]<amplitudes[0][1]
    assert check['lutz_spine_peak_step_change_deg'][1]<check['lutz_spine_peak_step_change_deg'][0]
    assert clock['video_sha256']==digest(folder/'native_nodes.mp4')==video['video_sha256']
    assert clock['frames']==player['frames']==video['frames']==check['source_frames']
    assert player['checked_jump_exposures']==check['source_frames']
    assert load(folder/'jump_rasters.json')['models']==[parent,key]
    with np.load(folder/'trajectory.npz') as z:assert str(z['candidate_sha256'])==key
    archive=checked_path(PUBLIC/'whole_pose_1122.npz');pending=checked_path(archive.with_suffix('.pending.npz'))
    shutil.copyfile(folder/'candidate.npz',pending)
    assert digest(pending)==key
    pending.replace(archive)
    history=BASE/'registration.json'
    if not history.exists() or not review_only:write(history,previous)
    assert load(history)['sha256']==parent
    data={k:previous[k] for k in ('query','call','source_time_base','source_seconds','shoe_order',
                                  'equipment_nodes','scale','reconstruction','shoe_nodes_in_replay')}
    hashes={**previous['method_sha256']}
    for name in ('whole_pose_repair','whole_pose_audit','whole_pose_source','whole_pose_verify',
                 'whole_flight_balance','whole_pose_finish','whole_lutz_pelvis','whole_pose_paths','whole_knee_clearance','whole_arm_pixels','lutz_source_arms','whole_pose_between','lutz_upper_motion',
                 'review_single_motion','whole_camera_playback'):
        hashes[name+'.py']=digest(Path(__file__).with_name(name+'.py'))
    hashes['continuous_skate_mount.py']=digest(Path(__file__).resolve().parents[6]/'calibration/program_tracking/body_tracking/continuous_skate_mount.py')
    data.update(parameter=str(archive),sha256=key,runtime=str(folder),frames=video['frames'],
        source=str(folder/'source.json'),source_sha256=digest(folder/'source.json'),video=video,
        previous_parameter_sha256=parent,previous_registration=str(history),method_sha256=hashes,
        viewer=str(folder/'viewer3d.json'),viewer_launcher=str(folder/'START_REFITTED_3D.cmd'),
        query_launcher=str(folder/'QUERY_POSE.cmd'),compact_trajectory=str(folder/'trajectory.npz'),
        input_and_fit_log=str(folder/'fit_summary.json'),source_pixel_series=str(folder/'pixel_errors.npz'),
        jump_raster_review=str(folder/'jump_rasters.json'),source_clock_readback=str(folder/'clock_readback.json'),
        player_mesh_check=str(folder/'player_mesh_check.json'),programme_review=str(folder/'programme_review.json'),
        jump_dynamics=str(OUT/(folder.name+'_kinematics.json')),surface_check=check['mesh_scan'],
        source_windows=load(folder/'fit_summary.json')['jump_pose_refit']['source_windows'],
        blade_motion_review=str(folder/'blade_motion_review.json'),
        validation='全节目按原片逐帧回投并检查模型网格。剩余相交、关节和运动学误差见 programme_review。')
    if (folder/'blade_movies.json').is_file():data['blade_movies']=load(folder/'blade_movies.json')
    if review_only:
        record=checked_path(PUBLIC/'whole_pose_1122.json')
        data.update(status='review',source_fit_comparison=check['source_body_keypoint_errors_px'],
                    remaining_knee_screen=check['remaining_knee_screen'])
    checked_path(record.with_suffix('.pending.json'));write(record,data)


def publish(folder):
    if (folder/'fit_summary.json').exists() and 'whole_anatomy_refit' in load(folder/'fit_summary.json'):
        return publish_whole_anatomy(folder)
    if (folder/'fit_summary.json').exists() and 'jump_pose_refit' in load(folder/'fit_summary.json'):
        return publish_jump_refinement(folder)
    key=digest(folder/'candidate.npz')
    video=load(folder/'video.json')
    physical=load(folder/'physical_readings.json')
    measures=load(WORK/(folder.name+'_whole.json'))
    visible_run=(folder/'programme_review.json').exists()
    blade_run=(folder/'blade_motion_review.json').is_file()
    flow_run=(folder/'visible_motion_review.json').is_file()
    rail_run=(folder/'rail_review.json').is_file()
    previous_name='visible_flow' if rail_run else ('blade_motion_polish' if flow_run else ('visible_programme' if blade_run else ('tracked_ice' if visible_run else 'skater_motion')))
    axial_run=(folder/'axial_review.json').is_file()
    body_review=folder/'body_rotation_review.json'
    articulation_review=folder/'articulation_review.json'
    if articulation_review.is_file():
        previous_name='body_rotation'
        articulation=load(articulation_review)
        assert articulation['candidate_sha256']==key
        assert articulation['parent_sha256']==digest(WORK/previous_name/'candidate.npz')
        assert articulation['frames']==video['frames']
    if body_review.is_file():
        previous_name='axial_blades'
        rotation=load(body_review)
        assert rotation['candidate_sha256']==key
        assert rotation['parent_sha256']==digest(WORK/previous_name/'candidate.npz')
        assert rotation['frames']==video['frames']
    if axial_run:
        previous_name='visible_rail'
        axial=load(folder/'axial_review.json')
        assert axial['model_sha256']==key and axial['previous_sha256']==digest(WORK/previous_name/'candidate.npz')
    old=load(WORK/(previous_name+'_whole.json'))
    sealed=load(ROOT/(folder.name+'_sealed_readings.json'))
    old_sealed=load(ROOT/(previous_name+'_sealed_readings.json'))
    crossing=load(folder/'occlusion_review.json')
    excerpts=load(folder/'crossing_videos.json')
    assert {video['model_sha256'],physical['candidate_sha256'],measures['candidate_sha256'],sealed['candidate'],crossing['model_sha256']}=={key}
    assert excerpts['parent_video_sha256']==video['video_sha256']
    assert video['video_sha256']==digest(Path(video['path']))
    compare={}
    worst={}
    with np.load(folder/'pixel_errors.npz') as z, np.load(WORK/'whole_rasters_skater_motion.npz') as baseline:
        times=z['pts']/12800.
        with np.load(ROOT/'skater_motion_source_sides.npz') as sid:
            same=sid['assigned']==np.arange(2)
        for new,prev,include in [('boot','new_boot90',same),('steel','steel90',np.ones_like(same))]:
            before=baseline[prev];now=z[new]
            usable=include&np.isfinite(before)&np.isfinite(now)
            compare[new]=dict(previous=stat(before[usable]),current=stat(now[usable]),current_all=stat(now),
                missing_model_pixels_with_source=int(z['missed_'+('boot' if new=='boot' else 'steel')].sum()),
                previous_missing_model_pixels_with_source=int(np.nansum(baseline['new_boot_missing_points' if new=='boot' else 'missing_steel_points'])))
            ix=np.unravel_index(np.nanargmax(now),now.shape)
            worst[new]=dict(seconds=float(times[ix[0]]),foot=['left','right'][ix[1]],p90_px=float(now[ix]))
        both=np.isfinite(z['body_iou'])&np.isfinite(baseline['full_iou'])
        compare['foreground_iou']=dict(previous=stat(baseline['full_iou'][both]),current=stat(z['body_iou'][both]))
    for k in ('upper','hips','knees','source_associated_ankles_px','grasp_cm','stance_lateral_mps','flight','steel_point_curve_px'):
        compare[k]=dict(previous=old[k].get('joint',old[k]),current=measures[k].get('joint',measures[k]))
    with np.load(WORK/(folder.name+'_whole.npz')) as fitted, np.load(WORK/(previous_name+'_whole.npz')) as parent:
        i=int(np.searchsorted(fitted['pts'],round(161.08*12800)))
        compare['wrists_161_080_raw_detector_px']=dict(previous=parent['joint_error'][i,9:11].tolist(),current=fitted['joint_error'][i,9:11].tolist())
    record=checked_path(PUBLIC/'visible_parts_1121.json')
    archive=checked_path(PUBLIC/'visible_parts_1121.npz')
    src=Path(__file__).resolve().parent
    project=src.parents[5]
    assert (project/'src/rinkspace').is_dir()
    import sys
    launcher=folder/'QUERY_POSE.cmd'
    launcher.write_text('\n'.join(['@echo off','setlocal',
        f'set "PYTHONPATH={project};{project / "src"};{src}"',
        'if not "%~1"=="" goto args',
        f'"{sys.executable}" -B -X utf8 "{src / "query_single_motion.py"}" --model "{folder}" --interactive',
        'exit /b',':args',f'"{sys.executable}" -B -X utf8 "{src / "query_single_motion.py"}" --model "{folder}" %*','']),encoding='ascii')
    method={name:digest(src/name) for name in ('fit_single_motion.py','single_motion_feet.py','single_motion_upper.py','single_motion_hands.py','refine_programme_motion.py','native_shoe_fit.py','occluded_skates.py','visible_skate_input.py','tighten_visible_material.py','finish_crossing_tracks.py','review_occluded_skates.py','query_single_motion.py','review_single_motion.py','whole_camera_overlay.py','single_motion_proof.py')}
    if visible_run:
        method.pop('single_motion_proof.py')
        for name in ('fit_visible_programme.py','visual_body_controls.py','wholebody_pixels.py','bind_continuous_contacts.py','review_visible_programme.py','visible_outline_fit.py'):
            method[name]=digest(src/name)
        method['continuous_skate_mount.py']=digest(project/'calibration/program_tracking/body_tracking/continuous_skate_mount.py')
        for path in ('calibration/program_tracking/body_tracking/absolute_motion_state.py','calibration/program_tracking/body_tracking/blade_trajectory.py','experiments/skate_video_v1/programme_motion_followup.py'):
            method[path]=digest(project/path)
        shots={}
        with np.load(folder/('blade_paths.npz' if blade_run else 'feet_fit.npz')) as fit:shot_ids=fit['shot']
        with np.load(folder/'pixel_errors.npz') as z,np.load(WORK/previous_name/'pixel_errors.npz') as baseline:
            assert str(z['model_sha256'])==key
            np.testing.assert_array_equal(z['pts'],baseline['pts'])
            for k in ('boot','steel','body_iou'):
                common=np.isfinite(z[k])&np.isfinite(baseline[k])
                entry=dict(previous=stat(baseline[k][common]),current=stat(z[k][common]),current_all=stat(z[k]))
                if k!='body_iou':
                    entry.update(missing_model_pixels_with_source=int(z['missed_'+k].sum()),previous_missing_model_pixels_with_source=int(baseline['missed_'+k].sum()))
                compare['foreground_iou' if k=='body_iou' else k]=entry
            for s in np.unique(shot_ids):
                mask=shot_ids==s
                one=dict(exposures=int(mask.sum()),source_seconds=(z['pts'][mask][[0,-1]]/12800.).tolist())
                for k in ('boot','steel'):
                    fits=z[k][mask];prior=baseline[k][mask]
                    one[k]={}
                    for f,label in enumerate(('left','right')):
                        ok=np.isfinite(fits[:,f])&np.isfinite(prior[:,f])
                        one[k][label]=dict(previous=stat(prior[ok,f]),current=stat(fits[ok,f]),
                            missing_source_points=int(z['missed_'+k][mask,f].sum()))
                shots[str(s)]=one
    note=load(folder/'fit_summary.json')
    compare['backbend_source_association']=note['backbend_source_association']
    manifest=dict(parameter=str(archive),sha256=key,source=str(folder/'source.json'),source_sha256=digest(folder/'source.json'),
        query=str(src/'query_single_motion.py'),query_launcher=str(launcher),call='ProgrammeMotion()(source_seconds)',runtime=str(folder),source_time_base=[1,12800],
        frames=video['frames'],source_seconds=physical['source_seconds'],video=video,physics=physical,
        partial_occlusion=crossing,source_excerpts=excerpts['clips'],
        automatic_contour_review=[
            dict(seconds=47.24,source_box=[830,842,1004,1007],assigned='left',
                 finding='原始自动鞋廓同时包住前后两只鞋。交叉段求解使用左鞋自己露出的材料，原始鞋廓残差保留。'),
            dict(seconds=132.68,source_box=[816,736,855,788],assigned='left',
                 finding='原始自动鞋廓落在画面左侧的小腿。该脚次到左鞋的距离包含原片轮廓指错部位的误差。')],
        reconstruction='一条源时间三维轨迹。SMPL-X 的 55 个节点、双踝三轴转动、每只刚性鞋的 6 个材料节点和一条刀身中心线。滑冰鞋通过固定安装参数随脚运动。',
        equipment_nodes=['鞋口中心','鞋头','鞋跟','刀尾','钢刃中点','前刀齿'],shoe_order=['left','right'],
        scale=dict(fitted_ratio_to_parent=note['joint']['stature_ratio'],metric_calibration_verified=False),
        support=dict(additional_foot_exposures=note['additional_support_foot_exposures'],source_decision_file=str(folder/'modes.npz'),selection_checked_against_pose=True),
        comparison=compare,worst_projection=worst,source_pixel_series=dict(current=str(folder/'pixel_errors.npz'),previous=str(WORK/'whole_rasters_skater_motion.npz')),
        withheld_traces=dict(role='本次求解排除了 sealed 人工读线。历史版本已查看过这些读线。',previous=old_sealed['summary'],current=sealed['summary']),
        validation='鞋廓与钢刃按同一曝光、同一只脚比较。每只可见鞋先取源像素至对应投影边界距离的 P90，再统计这些脚次。遮挡处的节点、接触状态和体段质量属于模型估计。',
        method_sha256=method,viewer=str(folder/'viewer3d.json'),input_and_fit_log=str(folder/'fit.jsonl'))
    if visible_run:
        manifest.update(previous_parameter_sha256=digest(WORK/previous_name/'candidate.npz'),
            programme_pixel_review=load(folder/'programme_review.json'),source_pixel_series=dict(current=str(folder/'pixel_errors.npz'),previous=str(WORK/previous_name/'pixel_errors.npz')))
        manifest['withheld_traces']['role']='137.78–137.82 秒的三个尖端读点已用于本轮修正，计为回归。其余原有人工读线保留作复测。'
        manifest['shoe_nodes_in_replay']=video['shoe_visibility']
        manifest['native_reprojection_by_shot']=shots
        manifest['automatic_contour_review'].extend([
            dict(seconds=73.62,assigned='left',finding='自动钢刃点落在抬起的左刀下方冰面。原片辨出的竖向刃线另行登记。'),
            dict(seconds=118.82,assigned='left',finding='全身检测把离冰自由脚标在膝旁。使用整个落冰滑出区间中可见靴口与钢刃的原片读数。')])
        manifest['contact_method']='开场双支撑和动作时序沿用原片判断。历史初始化的平面阈值保留在父级记录中。当前拟合使用 physics.source_tolerance_px_by_shot，各镜头容差内的冰面残差为零。'
        witness=ROOT/(folder.name+'_witness_readings.json')
        if witness.exists():
            wr=load(witness)
            assert wr['candidate']==key
            manifest['additional_readings']=dict(path=str(witness),current={k:v['current'] for k,v in wr['summary'].items()})
    if blade_run:
        if rail_run:
            audit=load(folder/'rail_review.json')
            assert audit['model_sha256']==key and audit['previous_sha256']==digest(WORK/previous_name/'candidate.npz')
            transport=load(folder/'blade_transport_review.json')
            assert transport['current']==key and transport['previous']==audit['previous_sha256']
            manifest['original_rail_review']=str(folder/'rail_review.json')
            manifest['blade_transport_review']=str(folder/'blade_transport_review.json')
            manifest['withheld_material_motion']={side:transport['current_metrics'][side]['held_source_motion'] for side in ('left','right')}
            manifest['same_material_series']=str(folder/'blade_transport_series.npz')
            for name in ('rail_source_fit.py','visible_rail_ends.py','turned_steel.py','fit_rail_trajectory.py','review_rail_trajectory.py','review_blade_transport.py'):
                method[name]=digest(src/name)
        if flow_run:
            motion=load(folder/'visible_motion_review.json')
            assert motion['current']==key and motion['previous']==digest(WORK/previous_name/'candidate.npz')
            manifest['visible_motion_review']=str(folder/'visible_motion_review.json')
            transport=load(folder/'blade_transport_review.json')
            assert transport['current']==key and transport['previous']==motion['previous']
            manifest['blade_transport_review']=str(folder/'blade_transport_review.json')
            for name in ('fit_visible_flow.py','visible_motion_pixels.py','review_visible_flow.py','source_limb_tracks.py',
                         'source_patch_tracks.py','blade_transport_controls.py','review_blade_transport.py','tracked_steel_pixels.py'):
                method[name]=digest(src/name)
            if 'local_visible_steel' in note['visible_source_motion_refit']:
                local=load(folder/'local_steel_fit.json')
                assert local['candidate_sha256']==key and local['method_sha256']==digest(src/'fit_readable_blades.py')
                manifest['local_visible_steel']=str(folder/'local_steel_fit.json')
                method['fit_readable_blades.py']=local['method_sha256']
        audit=load(folder/'blade_motion_review.json')
        movies=load(folder/'blade_movies.json')
        assert audit['current']['sha256']==key and audit['previous']['sha256']==digest(WORK/previous_name/'candidate.npz')
        for entry in movies.values():
            assert entry['candidate']==key and entry['frames']==video['frames'] and digest(Path(entry['path']))==entry['sha256']
        assert manifest['programme_pixel_review']['candidate_sha256']==key
        for name in ('blade_motion_refit.py','blade_motion_review.py','blade_motion_materials.py'):
            method[name]=digest(src/name)
        manifest.update(blade_motion_review=str(folder/'blade_motion_review.json'),blade_movies=movies,
            blade_paths=str(folder/'blade_paths.npz'),whole_programme_blade_plot=str(folder/'blade_motion_full.png'),
            rink_paths_plot=str(folder/'both_blade_paths.png'),
            blade_method='在冰场坐标系对两把刚性鞋刀的材料点与骨盆的实际运动联合求导，以可见鞋、刃、膝和软冰面观测拟合整段。')
        if flow_run:
            manifest['blade_method']='在冰场系和自由脚的旋转系拟合刀尾、刃中和刀齿，联合约束实拍钢段的位置、方向与同一材料在相邻曝光的位移。双踝保留三轴转动。'
            manifest['withheld_material_motion']={side:transport['current_metrics'][side]['held_source_motion'] for side in ('left','right')}
            manifest['source_material_transport']=str(folder/'tracked_steel.npz')
            manifest['same_material_series']=str(folder/'blade_transport_series.npz')
            manifest['added_visible_blade_marks']=note['visible_source_motion_refit']['extra_steel_readings']
        if rail_run:
            manifest['blade_method']='原片逐脚读取靠冰一侧的前、中、后钢段，用同鞋纹理传递反光变化期间的运动。每只鞋做六自由度连续拟合，鞋刀经双腿运动学连接至人体。'
            manifest['withheld_traces']['role']='开场、47 秒交叉段、80.18/80.22 和 116.80/116.84 秒的原片读数已用于开发。这些区间只作同片回归；80.20 和 116.82 秒没有直接输入人工坐标。'
            manifest['contact_method']='连续支撑期间以附近钢刃最低点的中位高度给出软约束，权重按图像灵敏度计算。原片可见刃线参与确定整鞋位置和俯仰。'
        manifest['blade_velocity_change']={}
        for side in ('left','right'):
            readings={}
            for label in ('previous','current'):
                full=audit[label]['by_interval']['all'][side]
                stance=audit[label]['by_interval']['support'][side]
                readings[label]=dict(all_midpoint=full['middle'],support_midpoint=stance['middle'],
                    support_reversals=stance['midpoint_reversals'],eligible_support_triplets=stance['midpoint_moving_triplets'])
            manifest['blade_velocity_change'][side]=readings
        manifest['blade_velocity_change']['definition']='相邻两个20毫秒速度向量之差的模，单位为模型米/秒。反向计数要求两步速度各超过0.5模型米/秒且夹角超过90度。'
        inspection=folder/'source_residual_review.json'
        if inspection.exists():
            notes=load(inspection)
            if notes['model_sha256']==key:
                manifest['automatic_contour_review'].extend(notes['observations'])
                manifest['remaining_visible_error']=notes['remaining_visible_error']
        if record.exists():
            prior_record=load(record)
            if prior_record['sha256']==audit['previous']['sha256']:
                prior_record['former_public_parameter']=prior_record['parameter']
                prior_record['parameter']=str(WORK/previous_name/'candidate.npz')
                write(WORK/previous_name/'registration.json',prior_record)
    if axial_run:
        method['axial_steel.py']=digest(src/'axial_steel.py')
        if 'terminal_reach' in note['axial_steel_refit']:
            method['axial_terminal_refit.py']=digest(src/'axial_terminal_refit.py')
        manifest['axial_steel_review']=str(folder/'axial_review.json')
        manifest['axial_source_observations']=str(folder/'axial_targets.npz')
        manifest['blade_method']+=' 朝向镜头时，按实际可见长度分别使用钢段方向或单个刀端，并用相邻曝光中的鞋面和立柱追踪。'
    if body_review.is_file():
        base=load(WORK/previous_name/'registration.json')
        assert base['sha256']==rotation['parent_sha256']
        mesh=load(folder/'player_mesh_check.json')
        assert mesh['model']==key and mesh['frames']==video['frames']
        manifest['method_sha256']={**base['method_sha256'],
            'body_rotation_refit.py':digest(src/'body_rotation_refit.py'),
            'review_body_rotation.py':digest(src/'review_body_rotation.py')}
        manifest.update(body_rotation_review=str(body_review),player_mesh_check=str(folder/'player_mesh_check.json'),
            previous_registration=str(WORK/previous_name/'registration.json'),
            blade_method=base['blade_method'],contact_method=base['contact_method'],
            viewer_launcher=str(folder/'START_REFITTED_3D.cmd'))
    if articulation_review.is_file():
        base=load(WORK/previous_name/'registration.json')
        mesh=load(folder/'player_mesh_check.json')
        assert mesh['model']==key and mesh['frames']==video['frames']
        history=base['method_sha256'].copy()
        if 'end_effector_motion' in note['articulation_refit']:
            skin=mesh['mesh_motion']
            for region in ('trunk','arms','legs'):
                assert skin['current'][region]['p50_p95_p99_max'][1]<=skin['previous'][region]['p50_p95_p99_max'][1]
            assert max(articulation['gear_max_absolute_change'].values())<1.e-7
            for material in ('boot','steel'):
                raster=articulation['raster'][material]
                assert raster['lost_observations']==0
                for side in ('left','right'):
                    assert raster['feet'][side]['worse_by_over_one_px']==0
        for name in ('articulation_refit.py','review_articulation.py','whole_camera_playback.py'):
            history[name]=digest(src/name)
        if 'native_material_refinement' in note['articulation_refit']:
            history['articulation_material_refit.py']=digest(src/'articulation_material_refit.py')
        if 'residual_hand_motion' in note['articulation_refit']:
            history['articulation_arm_motion.py']=digest(src/'articulation_arm_motion.py')
        if 'independent_leg_axes' in note['articulation_refit']:
            history['articulation_leg_motion.py']=digest(src/'articulation_leg_motion.py')
        if 'remaining_shank_roll' in note['articulation_refit']:
            history['articulation_shank_roll.py']=digest(src/'articulation_shank_roll.py')
        history['continuous_skate_mount.py']=method['continuous_skate_mount.py']
        manifest.update(method_sha256=history,articulation_review=str(articulation_review),
            input_and_fit_log=str(folder/'fit_summary.json'),
            player_mesh_check=str(folder/'player_mesh_check.json'),previous_registration=str(WORK/previous_name/'registration.json'),
            viewer_launcher=str(folder/'START_REFITTED_3D.cmd'),blade_method=base['blade_method'],contact_method=base['contact_method'])
    if not archive.exists() or digest(archive)!=key:
        temporary=checked_path(archive.with_suffix('.pending.npz'))
        shutil.copyfile(folder/'candidate.npz',temporary)
        assert digest(temporary)==key
        temporary.replace(archive)
    write(record,manifest)
    print(record,compare['boot'],compare['steel'],worst,flush=True)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--anatomy-review',action='store_true',help='Register the whole-programme refinement alongside the current fit')
    args=cli.parse_args()
    folder=args.folder.resolve()
    with review_commit(folder):
        if args.anatomy_review:publish_whole_anatomy(folder,review_only=True)
        else:publish(folder)
        # Switching a registration can release the previous comparison. Keep
        # any newer verified render that is still going through fit review.
        latest=WORK.parent/'latest_body_reviews.json'
        newest=Path(load(latest).get(NATIVE, folder)) if latest.exists() else folder
        after_movie(newest,load(newest/'video.json'))
