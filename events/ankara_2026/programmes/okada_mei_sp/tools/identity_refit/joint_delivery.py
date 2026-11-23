"""Freeze reconstruction settings, export the native scene and check the continuous-time blade interface."""
import argparse,json,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from joint_evidence import PROJECT,WORK,PREVIOUS,PROGRAM,OBS,BASE,digest,write,protocol,partition
from fit_transitions import prepared,bind
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features

TOOLS=Path(__file__).resolve().parent
PUBLIC=TOOLS.parents[1]/'fit_v11'
FINAL=WORK/'delivery'
def checked_path(path):
    for item,limit in [(str(path.resolve()),259),(path.name,255)]:
        if len(item.encode('utf-16-le'))//2>limit:raise ValueError(path)
    return path

def freeze():
    dest=WORK/'freeze.json'
    with np.load(WORK/'blind/candidate.npz') as z:
        prov=json.loads(str(z['joint_source_fit_json']))
    assert prov['mode']=='blind' and prov['solver_sha256']==digest(TOOLS/'joint_programme.py')
    with np.load(WORK/'blind/modes.npz') as z:
        test,guard=partition(z['pts']/12800,protocol())
        assert np.array_equal(z['blind_core'],test) and np.array_equal(z['excluded'],guard)
    with np.load(WORK/'source_mesh_arcs_blind.npz') as z:assert str(z['seed_sha256'])==digest(WORK/'blind_seed/candidate.npz')
    record=dict(solver=digest(TOOLS/'joint_programme.py'),objective_steps=180,protocol=digest(WORK/'protocol.json'),
        evidence=digest(TOOLS/'joint_evidence.py'),arcs=digest(TOOLS/'joint_arcs.py'),evaluation=digest(TOOLS/'joint_validation.py'),
        identity=digest(TOOLS/'joint_identity.py'),conditional=digest(TOOLS/'joint_hypotheses.py'),
        blind_candidate=digest(WORK/'blind/candidate.npz'),init_candidate=digest(WORK/'blind_seed/candidate.npz'),
        mesh_correspondences=digest(WORK/'source_mesh_arcs_blind.npz'),source_steel=digest(WORK/'source_steel.npz'),
        development=digest(WORK/'blind_development.json'),
        body_observations=digest(OBS/'body_track_source.npz'),shoe_observations=digest(OBS/'shoe_occlusion_source.npz'),
        foreground=digest(OBS/'person_foreground.npz'),cuff=digest(PROGRAM/'flip_feet_1121/rgb_cuffs.npz'),
        base_candidate=digest(BASE/'candidate.npz'))
    assert json.loads((WORK/'blind_development.json').read_text('utf8'))['candidate_sha256']==record['blind_candidate']
    if dest.exists():
        old=json.loads(dest.read_text('utf8'))
        assert all(old[k]==v for k,v in record.items())
    else:write(dest,dict(record,frozen_utc=datetime.now(timezone.utc).isoformat()))

def export_scene():
    from whole_camera_playback import export
    frozen=json.loads((WORK/'freeze.json').read_text('utf8'))
    candidate=FINAL/'candidate.npz'
    with np.load(candidate) as z:
        assert json.loads(str(z['joint_source_fit_json']))['solver_sha256']==frozen['solver']
    reg=json.loads((PUBLIC/'jump_contact_1120.json').read_text('utf8'))
    dest=FINAL/'result.npz';key='okada_joint_motion_1121'
    export(prepared,FINAL,Path(reg['registration']['path']),PREVIOUS/'viewer3d.json',Path(reg['ledger']['path']))
    cfg=json.loads((FINAL/'viewer3d.json').read_text('utf8'))
    previous=json.loads((PREVIOUS/'viewer3d.json').read_text('utf8'))['variants'][0]
    variant=cfg['variants'][0];variant.update(id=key,candidate_id=key,label='全节目人体、鞋刀与支撑联合求解',body_reference_label='11 月 21 日鞋刀轮廓版')
    cfg.update(variants=[variant,previous],comparison_variants=[key,previous['id']],session_id=key,shot=key,
        default_variant=key,latest_review_variant=key,initial_source_pts=round(48.14*12800),
        review_status='全节目联合解。遮挡与接触是推断，未作计量验收。')
    write(FINAL/'viewer3d.json',cfg)
    with np.load(dest) as z:
        np.testing.assert_array_equal(z['source_pts'],np.arange(283136,2415105,256))
        np.testing.assert_allclose(z['joint_contact_relative_weights'].sum(1),1,atol=1e-6)
    archive_params()
    print('viewer ready',FINAL/'viewer3d.json',flush=True)

def archive_params(folder=FINAL,stem='joint_motion_1121'):
    curves=checked_path(PUBLIC/(stem+'.npz'))
    shutil.copyfile(folder/'trajectory.npz',curves)
    out=checked_path(PUBLIC/(stem+'_body.npz'))
    with np.load(folder/'candidate.npz') as z:
        names=['state_schema_version','absolute_rotation_log_chart','absolute_parameter_coordinates','absolute_knots',
               'absolute_rotation_controls','absolute_position_controls','absolute_rotation_edge_reference_quaternion',
               'relative_skate_rotation_controls','relative_skate_knots','relative_skate_rotation_edge_reference_quaternion',
               'fitted_upper_height_log','fitted_programme_body_scale','joint_source_fit_json',
               'axial_bone_chains','axial_bone_axes','axial_bone_angle_controls','detail_joints','detail_seconds','detail_vectors']
        np.savez_compressed(out,**{k:z[k] for k in names if k in z},native_sha256=digest(folder/'candidate.npz'),parent_sha256=digest(BASE/'candidate.npz'))
    from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
    with np.load(out) as archive,np.load(folder/'candidate.npz') as native:
        saved=curve_from_packet(archive);model=curve_from_packet(native)
        np.testing.assert_array_equal(saved.rotation_controls,model.rotation_controls)
        np.testing.assert_array_equal(saved.position_controls,model.position_controls)
    command=(PREVIOUS/'QUERY_BLADES.cmd').read_bytes().replace(b'blade_contours_1121.npz',(stem+'.npz').encode('ascii'))
    (folder/'QUERY_BLADES.cmd').write_bytes(command)

def subframes(mode='delivery'):
    folder=WORK/mode
    fn=BladeTrajectory(folder/'trajectory.npz');ref,cam,*_=bind(prepared,folder/'source.json',folder/'candidate.npz')
    origin=float(fn.source_origin);source=np.arange(283136,2415105,256)/12800
    assert fn.native_hash==digest(folder/'candidate.npz')
    s=np.load(OBS/'shoe_occlusion_source.npz');obscured=(~s['visible'])|(s['role']!=1)|(s['source_pair_overlap'][:,None]>.12)
    shots=s['shot_ids'];valid=shots[1:]==shots[:-1];use=obscured[:-1]|obscured[1:]
    if mode=='blind':
        _,excluded=partition(source,protocol());valid&=~(excluded[1:]|excluded[:-1])
    maxerr=0.;below=[];bend=[];hidden_speed=[];checks=0;times=[]
    for a in range(0,len(source)-1,96):
        b=min(a+96,len(source)-1);tt=source[a:b,None]+np.arange(9)[None,:]/400
        if not valid[a:b].any():continue
        flat=tt.ravel().clip(*fn.domain);q=fn(flat);pose=fk_state(ref,ref.at(flat-origin),np.zeros((len(flat),69)))
        native=batch_features(ref.binding,pose['R'],pose['O'])
        selection=np.isin(native['semantics'],['runner','toe_pick']);native_z=native['height'][:,:,selection].min(-1)
        err=max(np.max(abs(q['origin_m']-pose['O']*ref.binding.ratio)),np.max(abs(q['lowest_steel_m'][...,2]-native_z)))
        maxerr=max(maxerr,float(err));checks+=len(flat)
        low=q['lowest_steel_m'][...,2].reshape(-1,9,2);org=q['origin_m'].reshape(-1,9,2,3)
        delta=np.linalg.norm(org[:,4]-(org[:,0]+org[:,-1])/2,axis=-1)*100
        speed=np.linalg.norm(np.diff(org,axis=1),axis=-1).max(1)*400
        active=valid[a:b,None]&use[a:b]
        below.extend((np.maximum(0,-low.min(1))*100)[active]);bend.extend(delta[active]);hidden_speed.extend(speed[active])
        times.extend(np.broadcast_to(source[a:b,None],active.shape)[active])
    if maxerr>1e-8:raise ValueError(('native off-frame disagreement',maxerr))
    def summary(seq):
        return dict(n=len(seq),median=float(np.median(seq)),p95=float(np.percentile(seq,95)),maximum=float(np.max(seq)))
    filename={'delivery':'subframes.json','blind':'development_subframes.json','named_delivery':'subframes_named_delivery.json'}[mode]
    write(WORK/filename,dict(sample_rate_hz=400,native_evaluations=checks,maximum_native_disagreement_m=maxerr,
        obscured_interval_foot_count=len(bend),obscured_boot_mid_to_chord_cm=summary(bend),obscured_lowest_steel_penetration_cm=summary(below),
        obscured_peak_boot_speed_mps=summary(hidden_speed),time_domain=fn.domain.tolist(),
        worst_source_seconds=dict(ice=times[int(np.argmax(below))],chord=times[int(np.argmax(bend))],speed=times[int(np.argmax(hidden_speed))])))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','export','subframes','development-subframes','named-subframes']);args=parser.parse_args()
    {'freeze':freeze,'export':export_scene,'subframes':subframes,'development-subframes':lambda:subframes('blind'),'named-subframes':lambda:subframes('named_delivery')}[args.action]()
