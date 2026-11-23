"""Export the actual revised shared-gear model, its native viewer and source-clock comparison."""
import sys,json,shutil
from pathlib import Path
import numpy as np
from runner_image_review import WORK,ROOT,OLD,read_json,write,digest
from joint_evidence import PROJECT
from joint_delivery import PUBLIC,archive_params,checked_path
from fit_transitions import prepared
from whole_camera_playback import export
from joint_review import movie,check_video
from joint_validation import evaluate
from runner_model_cards import review
from joint_report import status_subtitles

def scene(name):
    src=WORK/name;reg=read_json(PUBLIC/'jump_contact_1120.json');base=OLD/'viewer3d.json'
    export(prepared,src,Path(reg['registration']['path']),base,Path(reg['ledger']['path']))
    cfg=read_json(src/'viewer3d.json');before=read_json(base)
    key='okada_'+name+'_1121';v=cfg['variants'][0]
    v.update(id=key,candidate_id=key,label='鞋体、刀架与钢刃联合重建',body_reference_label='同一源时钟全身、鞋、刀')
    cfg.update(variants=[v,before['variants'][0]],comparison_variants=[key,before['variants'][0]['id']],
        session_id=key,shot=key,default_variant=key,latest_review_variant=key,initial_source_pts=round(48.14*12800),
        review_status='本次全节目拟合，逐曝光钢刃与支撑审核见报告')
    write(src/'viewer3d.json',cfg)
    stem='mounted_skates_1121';archive_params(src,stem)
    for folder in {src,WORK/'mounted_delivery',WORK/'skating_delivery',WORK/'skating_separated',WORK/'whole_skates',WORK/'rigid_edges',WORK/'reviewed_skates',WORK/'visible_motion',WORK/'optical_skates',WORK/'seated_skates'}:
        local_query=folder/'QUERY_BLADES.cmd'
        if local_query.exists():
            local_query.write_bytes(local_query.read_bytes().replace(str(PUBLIC/(stem+'.npz')).encode('ascii'),b'%~dp0trajectory.npz'))
    # The reusable short body archive must carry the new shared skate geometry as well.
    dst=checked_path(PUBLIC/(stem+'_body.npz'))
    with np.load(dst) as z:public=dict(z)
    with np.load(src/'candidate.npz') as z:
        for k in ('base_skate_parameters_json','R_FB_initial','t_FB_initial_solver','fixed_boot_geometry_json','x'):
            public[k]=z[k]
    temp=dst.with_suffix('.pending.npz');np.savez_compressed(temp,**public);temp.replace(dst)
    from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
    fn=BladeTrajectory(PUBLIC/(stem+'.npz'));assert fn.native_hash==digest(src/'candidate.npz')
    for t in [48.195,48.781,160.68]:assert np.isfinite(fn(t)['lowest_steel_m']).all()
    print('scene ready',src/'viewer3d.json',flush=True)
def videos(name, *, prepare_segments=None):
    movie(name,prepare_segments=prepare_segments,details=video_details)

def video_details(name,vid):
    src=WORK/name
    with np.load(src/'modes.npz') as z:mode=dict(z)
    if name in ('reviewed_skates','visible_motion','optical_skates','contact_skates','seated_skates','mounted_final','programme_motion','reviewed_motion','skater_motion'):
        with np.load(ROOT/'original_boot_envelopes.npz') as z:mode['rgb_shoe_outline']=z['weight'].max(2)>0
    paths=[WORK/(name+'_alt'+str(i))/'modes.npz' for i in (1,2)]
    if all(p.exists() for p in paths):
        mode['conditional_states']=np.stack([np.load(path)['decision'] for path in paths],axis=1)
    status_subtitles(vid,mode)
    import subprocess
    verified={}
    for label,a,b in [('support_spin',159.48,161.10),('glide',66.96,67.40)]:
        target=src/(label+'_reprojection.mp4');count=round((b-a)*50)+1
        pending=target.with_suffix('.pending.mp4')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-ss',str(round(a-22.12,3)),'-i',vid['path'],'-frames:v',str(count),'-an','-c:v','libx264','-crf','15',str(pending)],check=True)
        check_video(pending,np.arange(count)*256)
        verified[target.name]=digest(pending)
        pending.replace(target)
    return verified
if __name__=='__main__':
    action,mode=sys.argv[1:3]
    if action=='scene':scene(mode)
    elif action=='video':videos(mode)
    elif action=='metrics':evaluate(mode,'whole');review(mode)
