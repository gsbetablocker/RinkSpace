"""Report archived conditional paths, including full native control patches and original-clock exposure counts."""
from pathlib import Path
import sys,json
import numpy as np
from joint_evidence import WORK,OBS,write as write_native,digest

def write(path,value):
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    write_native(path,json.loads(json.dumps(value,default=scalar,allow_nan=False)))

def summarize(mode):
    name='support_branches'+('' if mode=='delivery' else '_'+mode);base=WORK/mode
    with np.load(WORK/(name+'.npz')) as z:
        pts=z['pts'];on=z['conditioned'];states=z['states'];low=z['lowest_cm'];com=z['com'];err=z['body_pixel_error']
    with np.load(base/'modes.npz') as z:unsure=z['uncertain_source']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    rows=[]
    for shot in np.unique(shots):
        edges=np.flatnonzero(np.diff(np.r_[False,on&(shots==shot),False].astype(int)))
        for a,b in zip(edges[::2],edges[1::2]):
            rows.append(dict(first_s=float(pts[a]/12800),last_s=float(pts[b-1]/12800),source_uncertain=bool(unsure[a:b].any()),
                n=int(b-a),states=states[:,a:b].tolist(),peak_clearance_difference_cm=float(abs(low[0,a:b]-low[1,a:b]).max()),
                model_com_difference_cm=float(np.linalg.norm(com[0,a:b]-com[1,a:b],axis=-1).max()*100),
                raw_body_reprojection_median_px=[float(np.nanmedian(x[a:b])) if np.isfinite(x[a:b]).any() else None for x in err]))
    paths=[base/f'branch_{j}_blades.npz' for j in [1,2]]
    assert all(p.is_file() for p in paths)
    write(WORK/(name+'.json'),dict(order=['腾空','左支撑','右支撑','双支撑'],n_ambiguous_exposures=int(on.sum()),
            conditional_solutions=[str(p) for p in paths],archive_sha256=digest(WORK/(name+'.npz')),intervals=rows))
if __name__=='__main__':summarize(sys.argv[1])
