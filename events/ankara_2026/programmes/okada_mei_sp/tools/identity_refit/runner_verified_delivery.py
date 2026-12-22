"""Reproduce or verify the mounted body and skate solution from its registered native parents."""
import csv,json,os,sys,subprocess
from pathlib import Path
import numpy as np
from runner_image_review import ROOT,WORK,OBS,PROJECT,read_json,write,digest
from joint_delivery import PUBLIC
from joint_evidence import DATA
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve,curve_from_packet

HERE=Path(__file__).parent
VISION=DATA/'runtime_tools/vision_cuda/Scripts/python.exe'
VIEWER=DATA/'runtime_tools/results3d/Scripts/python.exe'
NAME='skater_motion'
def command(file,*args,python=None):
    subprocess.run([str(python or sys.executable),'-B','-X','utf8','-u',str(HERE/file),*args],cwd=PROJECT,check=True)

def verify(name):
    model=WORK/name
    v=read_json(WORK/('whole_video_'+name+'.json'));key=digest(model/'candidate.npz')
    assert key==v['candidate']==read_json(ROOT/'programme_audit.json')['candidate_sha256']
    assert digest(v['path'])==v['sha256']
    with (ROOT/'逐曝光复核.csv').open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):raise ValueError('Unequal fields in per-exposure table')
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            if tag=='a':
                for k,v in attrs:
                    if k=='href' and not (ROOT/v).is_file():raise FileNotFoundError(v)
    Links().feed((ROOT/'index.html').read_text(encoding='utf-8'))
    modal=ROOT/(name+'_branch_videos.json')
    if modal.exists():
        clips=read_json(modal)
        assert len(clips['clips'])==4
        for clip in clips['clips'].values():
            assert digest(clip['path'])==clip['sha256']
            assert int(round((clip['last']-clip['first'])*50))+1==clip['count']
        for folder,expected,query in zip([model,WORK/(name+'_alt1'),WORK/(name+'_alt2')],clips['candidates'],clips['query']):
            assert digest(folder/'candidate.npz')==expected and Path(query).is_file()
            assert BladeTrajectory(folder/'trajectory.npz').native_hash==expected
    stamp=np.array([int(r['源PTS']) for r in rows]);np.testing.assert_array_equal(stamp,np.arange(283136,2415105,256))
    times=np.r_[stamp[::97]/12800,[48.195,48.781,160.68]]
    blade=BladeTrajectory(model/'trajectory.npz');published=BladeTrajectory(PUBLIC/'mounted_skates_1121.npz')
    assert blade.native_hash==published.native_hash==key
    local=blade(times);public=published(times)
    for label in local:
        np.testing.assert_allclose(local[label],public[label],atol=1e-10,rtol=0)
    length=np.linalg.norm(local['rear_m']-local['toe_pick_m'],axis=-1)
    np.testing.assert_allclose(length,np.full_like(length,length[0,0]),atol=1e-10,rtol=0)
    with np.load(model/'candidate.npz') as z,np.load(PUBLIC/'mounted_skates_1121_body.npz') as short:
        assert str(short['native_sha256'])==key
        full=curve_from_packet(z);compact=curve_from_packet(short)
        at=times-times[0];r=evaluate_curve(full,at);c=evaluate_curve(compact,at)
        np.testing.assert_allclose(r['rotations'],c['rotations'],atol=1e-12)
        np.testing.assert_allclose(r['P'],c['P'],atol=1e-12)
    with np.load(model/'result.npz') as packet:
        np.testing.assert_array_equal(stamp,packet['source_pts'])
        midpoint=packet['native_body_local_R_mid'][::97]
        a=evaluate_curve(full,stamp[::97]/12800-times[0])['rotations']
        np.testing.assert_allclose(midpoint,a[:,1:] if midpoint.shape[1]==21 else a,atol=2e-6,rtol=0)
    cfg=read_json(model/'viewer3d.json')
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
    known=ResultCatalog(PROJECT,DATA,model/'viewer3d.json');cached={}
    for variant in known.variants:
        seq=CachedSequence.from_variant(known,variant);path=seq.path
        np.testing.assert_array_equal(seq.state['pts'],stamp)
        assert np.isfinite(seq.vertices[[0,1303,1333,len(stamp)-1]]).all()
        cached[variant['id']]=dict(frames=len(seq.vertices),path=str(path))
    phases=read_json(ROOT/'programme_audit.json')['phases']
    assert sum(p['n'] for p in phases)==len(stamp)
    result=dict(candidate=key,source_sha256=blade.source_hash,source_exposures=len(stamp),action_intervals=len(phases),
        conditional_fit_sha256=[digest(WORK/(name+s)/'candidate.npz') for s in ('','_alt1','_alt2')],
        rigid_rear_to_pick_m=length[0,0],body_scale_assumption='153 cm',compact_body_and_boot_match=True,
        cache=cached,full_movie_sha256=v['sha256'],query=str(model/'QUERY_BLADES.cmd'),native_3d=str(model/'START_REFITTED_3D.cmd'))
    write(ROOT/(name+'_delivery_verified.json'),result);print('verified',len(stamp),len(phases),list(cached),flush=True)

def prepare_cache(name):
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src')+os.pathsep+str(PROJECT),OPENBLAS_NUM_THREADS='2')
    subprocess.run([str(VIEWER),'-B','-X','utf8','-m','rinkspace.viewer3d.prepare','--project',str(PROJECT),'--data-root',str(DATA),
        '--config',str(WORK/name/'viewer3d.json'),'--all'],env=env,check=True)

def reproduce():
    # The registration keeps the documented source measurements, shared equipment geometry
    # and the condition-specific native parent. Raw photographs and prior failures stay in data.
    command('runner_paired_material.py')
    command('runner_visible_boot.py',python=VISION)
    command('runner_shell_bounds.py')
    for branch in ('0','1','2'):
        command('runner_paired_material.py',branch,'paired')
        command('runner_paired_material.py',branch,'shell')
        command('runner_paired_material.py',branch,'observed')
    command('runner_rgb_collar.py');command('runner_view_angle.py')
    for branch in ('0','1','2'):
        command('runner_paired_material.py',branch,'guided')
    for name in ('visible_motion','optical_skates'):
        command('runner_publish.py','scene',name);command('runner_publish.py','metrics',name);command('runner_rasters.py',name)
    command('runner_source_selection.py','select')
    for suffix in ('','_alt1','_alt2'):
        command('runner_source_selection.py',suffix)
        command('runner_material_offset.py','source_selected'+suffix)
        command('runner_leg_contact.py','source_selected'+suffix,'mounted_final'+suffix)
        command('runner_inertial_motion.py',suffix)
    command('runner_final_holdout.py','freeze')
    command('runner_publish.py','scene','programme_motion')
    command('runner_publish.py','metrics','programme_motion')
    command('runner_foot_identity_review.py','programme_motion')
    command('runner_material_offset.py','programme_motion','associated')
    for suffix in ('','_alt1','_alt2'):
        command('runner_boundaries.py',suffix)
        command('runner_support_inertia.py',suffix)
        command('runner_final_physics.py',NAME,suffix)
    command('runner_publish.py','scene',NAME);command('runner_publish.py','metrics',NAME)
    for role in ('development','confirm','sealed','witness'):command('runner_fresh_readings.py',NAME,role)
    for file in ('runner_final_holdout.py','runner_reserved_motion.py','runner_physics_proof.py','runner_contact_events.py','runner_event_score.py','runner_sequence_review.py','runner_boot_evidence.py','runner_compare_shell.py','runner_rasters.py','runner_edit_proof.py','runner_branch_video.py','runner_worst_evidence.py','runner_frame_audit.py'):
        command(file,NAME)
    prepare_cache(NAME);verify(NAME)
if __name__=='__main__':
    if sys.argv[1]=='rebuild':reproduce()
    elif sys.argv[1]=='cache':prepare_cache(sys.argv[2])
    elif sys.argv[1]=='verify':verify(sys.argv[2])
