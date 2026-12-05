"""Render and verify one locked Ankara full-programme body review."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from calibration.program_tracking.body_tracking.action_clip_input import _sha256
from calibration.program_tracking.body_tracking.programme_motion_overlay import display
from calibration.program_tracking.body_tracking.registered_motion import trajectory_kind
from events.ankara_2026.tools.check_body_review_video import check
from rinkspace.storage import configured_data_root


PROGRAMMES = {
    'chen_xi_jin_sp': ('s14_boards_1118.json', 'body_motion_1125'),
    'jin_shuxian_sp': ('s14_boards_1118.json', 'body_motion_1123'),
    'nayeon_ko_sp': ('body_grid_1124.json', 'body_motion_1124/named_world'),
}


def mounted_launcher(scope, output):
    command = scope.project/'launchers/START_3D_RESULTS.ps1'
    if not command.is_file() or not (output/'player/viewer3d.json').is_file():
        raise FileNotFoundError('The native 3D configuration and its launcher are required')
    launcher = output/'START_3D.cmd'
    lines = ('@echo off', 'setlocal', f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{command}" '
             '-Config "%~dp0player\\viewer3d.json" -Fresh %*', 'exit /b %errorlevel%')
    content = ('\r\n'.join(lines)+'\r\n').encode('utf8')
    if launcher.exists() and launcher.read_bytes() != content:
        raise ValueError(f'Different replay launcher already exists at {launcher}')
    if not launcher.exists():
        pending = launcher.with_suffix('.pending.cmd')
        pending.write_bytes(content)
        pending.replace(launcher)
    return launcher


def absolute_review(scope, parameter, digest, output, *, stage='all', segment=None, threads=None, sample_pts=(),preview_only=False):
    """Open the public camera binding and the athlete-owned absolute reference on its original clock."""
    from calibration.program_tracking.body_tracking.body_clock import time_base
    from calibration.program_tracking.body_tracking.mounted_programme_motion import MountedProgrammeMotion
    from calibration.program_tracking.body_tracking.mounted_replay import playback, reproject, verify_player
    from calibration.program_tracking.body_tracking.programme_seed import read_binding
    from rinkspace.review.body_storage import file_lock

    evidence, modes = (parameter.parent/name for name in ('source.json','modes.npz'))
    source = json.loads(evidence.read_text(encoding='utf8'))
    prepare = source['native_preparation']
    prepared = Path(prepare['prepared']).resolve()
    camera = source['programme_camera_candidate']
    registration = Path(camera['record']).resolve()
    if not registration.is_relative_to(scope.public) or _sha256(registration) != camera['record_sha256']:
        raise ValueError('The native candidate must use its own registered camera')
    record, pts, _, _ = read_binding(registration)
    if (record['programme_id'] != scope.programme or record['event_id'] != scope.event
            or record['source']['sha256'] != source['source_sha256']):
        raise ValueError('Camera, original source and programme identity disagree')
    for name,key in (('input.npz','input_sha256'),('initial.npz','initial_sha256'),('fixed_binding.npz','fixed_binding_sha256')):
        if _sha256(prepared/name)!=prepare[key]:
            raise ValueError(f'Changed native reference {prepared/name}')
    with np.load(modes,allow_pickle=False) as contact:
        np.testing.assert_array_equal(contact['pts'],pts)
        if str(contact['source_sha256'])!=source['source_sha256'] or time_base(contact)!=time_base(source):
            raise ValueError('The source support state has a different film or time base')
    model=MountedProgrammeMotion(prepared,evidence,parameter,modes)
    np.testing.assert_array_equal(model.pts,pts)
    if (model.source_sha256!=source['source_sha256'] or model.camera_info['state_sha256']!=record['camera']['sha256']
            or model.time_base!=time_base(source)):
        raise ValueError('Loaded absolute model and registered film disagree')
    identity=dict(parameter=str(parameter),parameter_sha256=digest,overlay_sha256=digest,source_evidence=str(evidence),
        source_evidence_sha256=_sha256(evidence),modes=str(modes),modes_sha256=_sha256(modes),
        camera_registration=str(registration),camera_registration_sha256=camera['record_sha256'],
        camera_sha256=record['camera']['sha256'],native_preparation=str(prepared),
        overlay_renderer_sha256=_sha256(Path(__file__).resolve().parents[3]/
                                        'calibration/program_tracking/body_tracking/body_review_overlay.py'))
    previous=dict(source=record['source'],programme_id=scope.programme,camera_sha256=record['camera']['sha256'],
                  camera_registration=record,native_prepared=str(prepared))
    frozen = parameter.parent/'delivery_blade_review/report.json'
    if frozen.is_file():
        graded = json.loads(frozen.read_text(encoding='utf8'))
        previous['include_holdout'] = (graded.get('accepted') and graded.get('include_holdout')
                                       and graded.get('parameter_sha256')==digest)
    elif 'material_observations' in prepare:
        with np.load(prepare['material_observations']['path'],allow_pickle=False) as mat_obs:
            if str(mat_obs.get('reconstruction_mode',''))=='delivery':
                previous['include_holdout'] = True
    scope.managed_output(output)
    output.mkdir(parents=True,exist_ok=True)
    player=output/'player'
    version=scope.programme+'_absolute_'+digest[:12]
    label=scope.programme+' · 连续人体与双鞋刀 · '+digest[:12]
    caption=scope.programme.replace('_',' ').upper()+' | '+digest[:12]
    with file_lock(output/'.absolute-replay.lock'):
        if stage=='preview':
            video=output/'full_source.mp4'
            if output.name!='projection_'+digest[:12]:
                raise ValueError('Save a preview under projection_ followed by the first twelve digits of its parameter digest')
            if not video.exists():
                reproject(scope.data,output,model,identity,previous,caption=caption,threads=threads,preview_only=True)
            print(video,flush=True)
            return video
        config=player/'viewer3d.json'
        if config.exists():
            existing=json.loads(config.read_text(encoding='utf8'))
            current,=[v for v in existing['variants'] if v['id']==existing['default_variant']]
            if any(current.get(k)!=identity[k] for k in ('parameter_sha256','modes_sha256','source_evidence_sha256')):
                raise ValueError(f'Another absolute replay occupies {player}')
            if _sha256(Path(existing['source_run'])/current['result'])!=current['result_sha256']:
                raise ValueError('The existing 3D result has changed')
        if stage in ('all','player'):
            if not config.exists():
                playback(scope.data,player,model,identity,previous,version=version,label=label)
            launcher=mounted_launcher(scope,output)
            if stage=='player' and preview_only:
                return launcher
            verify_player(scope,player,model,identity)
            if stage=='player':return json.loads((player/'mesh_verification.json').read_text(encoding='utf8'))
        if stage=='segment':
            if segment is None:raise ValueError('Two source exposure indices are required for a segment')
            return reproject(scope.data,output,model,identity,previous,caption=caption,segment=segment,threads=threads,
                             preview_only=preview_only)
        if stage=='check':
            return reproject(scope.data,output,model,identity,previous,caption=caption,check=True)
        video=output/'full_source.mp4'
        if not video.exists():
            reproject(scope.data,output,model,identity,previous,caption=caption,threads=threads,sample_pts=sample_pts)
        proof=json.loads((output/'video_verification.json').read_text(encoding='utf8'))
        if (any(proof.get(k)!=identity[k] for k in ('parameter_sha256','modes_sha256','source_evidence_sha256','overlay_renderer_sha256'))
                or proof['video_sha256']!=_sha256(video) or proof['source_sha256']!=source['source_sha256']
                or proof['exact_source_pts']!=pts[[0,-1]].tolist() or proof['frames']!=len(pts)
                or _sha256(parameter)!=digest):
            raise ValueError('Registered camera, absolute trajectory and full video do not match')
        return proof


def deliver_player_and_movie(programme, parameter, parameter_sha, output, *, threads=None, sample_pts=(),
                             stage='all', segment=None):
    """Export one playable parameter and its full original-clock reprojection."""
    from calibration.program_tracking.body_tracking.programme_world_player import export
    from calibration.program_tracking.body_tracking.registered_motion import programme_registration
    from rinkspace.review.body_storage import Programme

    event = Path(__file__).resolve().parents[1]
    scope = Programme.from_binding(event/'programmes'/programme)
    output, parameter = output.resolve(), parameter.resolve()
    if not output.is_relative_to(scope.data) or _sha256(parameter) != parameter_sha:
        raise ValueError('Expected a Data output and the locked trajectory')
    with np.load(parameter,allow_pickle=False) as z:
        kind=trajectory_kind(z)
    evidence=parameter.parent/'source.json'
    if kind=='absolute' and evidence.is_file() and 'native_preparation' in json.loads(evidence.read_text(encoding='utf8')):
        return absolute_review(scope,parameter,parameter_sha,output,stage=stage,segment=segment,
                               threads=threads,sample_pts=sample_pts)
    if stage not in ('all','video'):
        raise ValueError('This export stage needs an absolute programme preparation')
    player = output/'player'
    player.mkdir(parents=True, exist_ok=True)
    if kind=='world':
        if stage=='video':return deliver(programme,parameter,parameter_sha,output,threads=threads,sample_pts=sample_pts)
        binding, observations = PROGRAMMES[programme]
        motion_date = observations.split('/')[0].removeprefix('body_motion_')
        export(scope.public/binding, scope.runtime/observations, parameter,
               scope.public/f'body_events_{motion_date}.json', player)
        return deliver(programme, parameter, parameter_sha, output, threads=threads, sample_pts=sample_pts)

    if kind != 'absolute' or not (scope.public/'tools/identity_refit/whole_camera_playback.py').is_file():
        raise ValueError('Unknown mounted programme or parameter')
    scope.managed_output(player)
    registration, record = programme_registration(event/'body_trajectory_review_1130.json', programme)
    assets = json.loads((registration.parent/'jump_contact_1120.json').read_text(encoding='utf8'))
    prepared = scope.runtime/'source_work/body_prepared'
    revisions = json.loads((prepared/'observation_revisions.json').read_text(encoding='utf8'))
    ledger = next((p for p in (Path(assets['ledger']['path']), *(prepared/name for name in revisions.values()))
                   if p.is_file() and _sha256(p) == assets['ledger']['sha256']), None)
    if ledger is None:
        raise FileNotFoundError('The registered original observation ledger is missing')
    scripts = scope.public/'tools/identity_refit'
    for name in ('candidate.npz','modes.npz','source.json'):
        source, dest = parameter.parent/name, player/name
        if dest.exists():
            if _sha256(dest) != _sha256(source):
                raise ValueError(f'Another mounted trajectory already occupies {player}')
        else:
            shutil.copyfile(source, dest)
    subprocess.run([sys.executable, '-B', str(scripts/'whole_camera_playback.py'),
                    str(prepared), str(player), assets['registration']['path'],
                    str(Path(record['runtime'])/'viewer3d.json'), str(ledger)], check=True)
    receipt = player/'video.json'
    if not receipt.exists():
        subprocess.run([sys.executable, '-B', str(scripts/'review_single_motion.py'),
                        '--model', str(player), '--workers', str(threads or 3)], check=True)
    video = json.loads(receipt.read_text(encoding='utf8'))
    if (video['model_sha256'] != parameter_sha or video['video_sha256'] != _sha256(player/'native_nodes.mp4')
            or video['source_sha256'] != record['source']['sha256']):
        raise ValueError('Mounted video and selected trajectory differ')
    return video


def activate_review(index, case, fit_receipt, output):
    """Switch an existing working launcher only after its 3D and film agree."""
    from rinkspace.review.body_storage import file_lock
    index, fit_receipt, output = map(Path, (index, fit_receipt, output))
    fit = json.loads(fit_receipt.read_text(encoding='utf8'))
    programme, expected = fit['programme'], fit['parameter_sha256']
    event_data = Path(configured_data_root(index.resolve().parents[2]))/'events'/index.parent.name
    player = output/'player/viewer3d.json'
    config = json.loads(player.read_text(encoding='utf8'))
    variant, = [item for item in config['variants'] if item['id'] == config['default_variant']]
    native_receipt=output/'video_verification.json'
    native=json.loads(native_receipt.read_text(encoding='utf8')) if native_receipt.is_file() else {}
    absolute='exact_source_pts' in native and 'parameter_sha256' in native
    mounted = not absolute and (output/'player/video.json').is_file()
    movie = output/('player/native_nodes.mp4' if mounted else 'full_source.mp4')
    proof = json.loads((output/('player/video.json' if mounted else 'video_verification.json')).read_text(encoding='utf8'))
    param = Path(fit['parameters'])
    result = Path(config['source_run'])/variant['result']
    if (fit['status'] != 'candidate_for_source_review' or config['programme'] != programme
            or variant['parameter_sha256'] != expected or _sha256(param) != expected
            or _sha256(result) != variant['result_sha256']
            or ('parameter' in variant and _sha256(Path(variant['parameter'])) != expected)
            or proof['model_sha256' if mounted else 'parameter_sha256'] != expected
            or proof['video_sha256' if mounted or absolute else 'sha256'] != _sha256(movie)):
        raise ValueError('Working launcher requires matching fit, 3D and full original-clock video')
    bounds = proof['exact_source_pts'] if absolute else proof['source_pts'] if mounted else [proof['first_pts'], proof['last_pts']]
    if (bounds != fit['source_pts'] or proof['frames' if mounted or absolute else 'decoded_matching_clock'] != fit['exposures']):
        raise ValueError('The review must span every fitted exposure')
    paths = dict(parameter=param, fit_report=fit_receipt, replay_config=player, source_reprojection=movie)
    if absolute:
        paths.update(actions=param.parent/'modes.npz',action_timeline=player.with_name('navigation.json'))
        if (output/'visible_material.npz').is_file():
            paths['visible_material'] = output/'visible_material.npz'
    else:
        paths.update(actions=fit_receipt.with_name(case+'_actions.npz'),action_timeline=fit_receipt.with_name(case+'_actions.json'))
    entries = {k:p.resolve().relative_to(event_data.resolve()).as_posix() for k,p in paths.items()}
    if not all(p.is_file() for p in paths.values()):
        raise FileNotFoundError('Incomplete fit delivery')
    with file_lock(event_data/'.body-fit-continuation.lock'):
        content = json.loads(index.read_text(encoding='utf8'))
        row = content['programmes'][programme]
        previous = fit.get('current_reference_at_start') if 'current_reference_at_start' in fit else fit['parent_sha256']
        if (fit['registered_reference_sha256'] != row['registered_sha256'] or proof['source_sha256'] != row['source_sha256']
                or row['sha256'] not in {previous,expected}):
            raise ValueError('The current working trajectory or film changed before delivery')
        row.update(entries,sha256=expected)
        temp = index.with_suffix('.pending.json')
        temp.write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        temp.replace(index)


def deliver(programme, parameter, parameter_sha, output, *, threads=None, sample_pts=()):
    project = Path(__file__).resolve().parents[3]
    data = Path(configured_data_root(project)).resolve()
    relative = Path('events/ankara_2026/programmes') / programme
    binding, observations = PROGRAMMES[programme]
    registration = project / relative / binding
    source = json.loads(registration.read_text(encoding='utf8'))['source']
    parameter, output = parameter.resolve(), output.resolve()
    if not output.is_relative_to(data):
        raise ValueError('Full review video and image samples belong in the registered Data root')
    if _sha256(parameter) != parameter_sha:
        raise ValueError('Locked review parameter does not match its SHA-256')
    with np.load(parameter, allow_pickle=False) as packet:
        if str(packet['source_sha256']) != source['sha256']:
            raise ValueError('Review parameter and programme use different original clips')
        parts = set(map(str, packet['skate_mesh_parts']))
        if not {'upper', 'outsole', 'heel_block', 'steel_runner', 'toe_pick_head'} <= parts:
            raise ValueError('Complete skate geometry is required for the full review')
        frames = len(packet['pts'])

    output.mkdir(parents=True, exist_ok=True)
    movie = output / 'full_source.mp4'
    clock = output / 'silhouette.npz'
    receipt = output / 'video_verification.json'
    cv2.setNumThreads(1)
    if not movie.exists():
        display(registration, data / relative / observations, parameter, movie,
                evidence_dir=output, video_threads=threads)
    with np.load(clock, allow_pickle=False) as audit:
        if str(audit['parameter_sha256']) != parameter_sha or len(audit['pts']) != frames:
            raise ValueError('Existing video is bound to different parameters or a partial clock')
        expected_style = _sha256(Path(__file__).resolve().parents[3] /
                                 'calibration/program_tracking/body_tracking/body_review_overlay.py')
        if str(audit['overlay_renderer_sha256']) != expected_style:
            raise ValueError('Existing video uses a different overlay renderer')
    record = check(Path(source['path']), movie, clock, receipt, standard_overlay=True,
                   sample_dir=output / 'pictures', extra_samples=sample_pts)
    if _sha256(parameter) != record['parameter_sha256'] or record['source_sha256'] != source['sha256']:
        raise ValueError('Source or parameter changed during the review')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('programme')
    parser.add_argument('parameter', type=Path)
    parser.add_argument('parameter_sha256')
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int)
    parser.add_argument('--sample-pts', type=int, nargs='*', default=())
    parser.add_argument('--player', action='store_true', help='Export the 3D player with the same fitted parameters')
    parser.add_argument('--stage',choices=('all','player','video','preview','check','segment'),
                        help='Select an absolute export or check. An absolute candidate defaults to both full products.')
    parser.add_argument('--segment',nargs=2,type=int,metavar=('FIRST','STOP'))
    args = parser.parse_args()
    with np.load(args.parameter,allow_pickle=False) as z:
        kind=trajectory_kind(z)
    stage=args.stage or ('all' if args.player or kind!='world' else 'video')
    if (stage=='segment') != bool(args.segment):parser.error('--stage segment requires --segment FIRST STOP')
    deliver_player_and_movie(args.programme,args.parameter,args.parameter_sha256,args.output,
        threads=args.threads,sample_pts=args.sample_pts,stage=stage,segment=args.segment)


if __name__ == '__main__':
    main()
