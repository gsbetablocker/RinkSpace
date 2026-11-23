"""Run the registered two-pass whole-programme reconstruction against the original source clock."""
import argparse,json,subprocess,sys
from pathlib import Path
from joint_evidence import WORK,PROJECT,OBS,PROGRAM,BASE,digest
TOOLS=Path(__file__).resolve().parent

def run(script,*args):
    subprocess.run([sys.executable,'-X','utf8','-u',str(TOOLS/script),*args],cwd=PROJECT,check=True)

def verify_frozen():
    z=json.loads((WORK/'freeze.json').read_text('utf8'))
    check={'solver':TOOLS/'joint_programme.py','evidence':TOOLS/'joint_evidence.py','identity':TOOLS/'joint_identity.py',
        'arcs':TOOLS/'joint_arcs.py','evaluation':TOOLS/'joint_validation.py',
        'protocol':WORK/'protocol.json','blind_candidate':WORK/'blind/candidate.npz','source_steel':WORK/'source_steel.npz',
        'body_observations':OBS/'body_track_source.npz','shoe_observations':OBS/'shoe_occlusion_source.npz',
        'foreground':OBS/'person_foreground.npz','cuff':PROGRAM/'flip_feet_1121/rgb_cuffs.npz','base_candidate':BASE/'candidate.npz'}
    for name,path in check.items():
        if digest(path)!=z[name]:raise ValueError(f'Frozen input changed: {name} ({path})')
    # The supplementary branch runner needed the normal JointFit.run grasp-mask setup.
    # Verify its frozen numerical methods independently of that initialization fix.
    conditional=TOOLS/'joint_hypotheses.py'
    if digest(conditional)!=z['conditional']:
        import ast
        original=TOOLS/'conditional_method_frozen.py'
        if digest(original)!=z['conditional']:raise ValueError('Frozen conditional method mismatch')
        def numerical(path):
            tree=ast.parse(path.read_text('utf8'));methods={}
            for f in tree.body:
                if isinstance(f,ast.FunctionDef) and f.name in ('schedules','run'):
                    f.body=[n for n in f.body if ast.unparse(n)!='initialise_grip(fit)'];methods[f.name]=ast.dump(f)
            return methods
        if numerical(original)!=numerical(conditional):raise ValueError('Conditional numerical method changed')
    return int(z['objective_steps'])

def fit(mode):
    if mode=='blind' and (WORK/'freeze.json').is_file():
        verify_frozen()
        print('Frozen blind checkpoint verified:',WORK/'blind/candidate.npz',flush=True);return
    steps=verify_frozen() if mode=='delivery' else 180
    run('joint_evidence.py')
    run('joint_programme.py','--mode',mode,'--initial','--steps',str(steps))
    run('joint_arcs.py',mode)
    run('joint_programme.py','--mode',mode,'--steps',str(steps))
    if mode=='blind':
        run('joint_validation.py','blind','development');run('joint_delivery.py','development-subframes')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['blind','freeze','delivery','verify','mounted','mounted-verify']);a=p.parse_args().action
    if a in ['blind','delivery']:fit(a)
    elif a=='freeze':run('joint_delivery.py','freeze')
    elif a=='verify':verify_frozen()
    else:
        from runner_verified_delivery import reproduce,verify,NAME
        reproduce() if a=='mounted' else verify(NAME)
