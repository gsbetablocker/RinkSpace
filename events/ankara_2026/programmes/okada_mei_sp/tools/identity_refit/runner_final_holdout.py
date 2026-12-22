"""Select a fresh continuous original-footage check from the source hash and shot clocks alone."""
import hashlib
import sys
import numpy as np
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from runner_cold_test import reserve


def reserve_new():
    with np.load(OBS/'shoe_occlusion_source.npz') as z:pts=z['source_pts'];shots=z['shot_ids']
    t=pts/12800
    _,old,_,_=reserve()
    ranges=old+read_json(WORK/'protocol.json')['test_s']+read_json(WORK/'named_method.json')['windows']+read_json(ROOT/'image_method.json')['additional_test']
    # The locked double-support opening is supplied externally and cannot serve as a blind motion prediction.
    avoid=t<=24.96
    for a,b in ranges:avoid|=(t>=a-.3)&(t<=b+.3)
    for file in ('source_marks.json','raw_cards.json'):
        for row in read_json(ROOT/file):avoid|=abs(pts-row['pts'])<.4*12800
    # Exclude the specific reviewed jump and support examples and every earlier manual readout.
    for path in ROOT.glob('visible_motion_*_readings.json'):
        for row in read_json(path)['rows']:avoid|=abs(pts-row['pts'])<.4*12800
    for a,b in ((47.72,50.54),(77.28,78.64),(116.74,118.18),(159.48,161.1)):avoid|=(t>=a-.3)&(t<=b+.3)
    key=read_json(ROOT/'image_method.json')['source_sha256']
    seed=int.from_bytes(hashlib.sha256((key+' withheld whole pose November 21 first draw').encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed);windows=[]
    for shot in np.unique(shots):
        ii=np.flatnonzero(shots==shot)
        for radius in (14,7,3):
            margin=radius+12
            choices=[k for k in ii[margin:-margin] if not avoid[k-radius:k+radius+1].any()]
            if choices:
                center=rng.choice(choices)
                windows.append([float(t[center-radius]),float(t[center+radius])])
                break
    core=np.zeros(len(t),bool);guard=core.copy()
    for a,b in windows:
        core|=(t>=a-1e-7)&(t<=b+1e-7);guard|=(t>=a-.100001)&(t<=b+.100001)
    return pts,windows,core,guard


def freeze():
    pts,windows,core,guard=reserve_new()
    method=dict(source=read_json(ROOT/'image_method.json')['source_sha256'],clock=pts[core].tolist(),windows=windows,
        source_only_selection=digest(__file__),guard_exposures=int(guard.sum()),core_exposures=int(core.sum()))
    path=ROOT/'unseen_body_protocol.json'
    if path.exists() and read_json(path)!=method:raise ValueError('Frozen unseen clock differs')
    write(path,method);print(windows,flush=True)


def run(name):
    from runner_reserved_motion import run as reconstruct
    from runner_cold_scores import scores
    spec=read_json(ROOT/'unseen_body_protocol.json')
    reconstruct(name,unseen=True)
    scores(name,spec['windows'],tag='unseen_visible')


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(sys.argv[1])
