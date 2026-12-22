"""Retain original masks while assessing which visible physical foot each observation can support."""
import numpy as np
from scipy.ndimage import median_filter
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from runner_visible_boot import inputs

def run(name):
    p=WORK/name
    pts,raw,_,_=inputs()
    with np.load(p/'result.npz') as src:
        ankle=src['COCO_uv'][:,15:17];steel=src['equipment_uv'].mean(2)
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        cloud=z['contour'];vis=z['usable_points'];d=z['span'];w=z['weight'].max(2);center=z['centers']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    n=len(pts);e=np.full((n,2,2),np.nan)
    # Per-foot cuff-to-running-edge segment for association only. The source
    # contour itself is kept intact. Distance is normalized by the photographed boot.
    direction=steel-ankle
    for j in range(2):
        off=center[:,:,None]-ankle[:,None];lam=np.clip((off*direction[:,None]).sum(-1)/np.maximum(.01,(direction**2).sum(-1))[:,None],0,1)
        e[:,j]=np.linalg.norm((off-lam[:,:,:,None]*direction[:,None])[:,j],axis=-1)/np.maximum(16.,d[:,j,None])
    assigned=np.tile(np.arange(2),(n,1));role=np.full((n,2),'given physical side',dtype='U54')
    for f in range(2):
        j=1-f
        # Direct contradiction: the labeled source foot is by the other skater
        # ankle, far outside its own predicted leg. Also inspect the track on the
        # same shot on both sides; fall back to a single distinctly separated image.
        diff=e[:,f,f]-e[:,f,j]
        separated=np.linalg.norm(ankle[:,f]-ankle[:,j],axis=1)/np.maximum(16,d[:,f])
        best=(diff>.52)&(e[:,f,j]<.62)&(separated>1.15)&(w[:,f]>0)
        for shot in np.unique(shots):
            ii=np.flatnonzero(shots==shot)
            near=np.convolve(best[ii].astype(int),np.ones(5,int),mode='same')
            choose=ii[best[ii]&((near>=2)|((diff[ii]>1.35)&(separated[ii]>1.95)))]
            assigned[choose,f]=j;role[choose,f]='physical side inferred from distinct opposite ankle'
    missing=w<=0;assigned[missing]=-1;role[missing]='no source mask'
    # When two prompts pick the same shoe, one source shape does not locate two feet.
    duplicate=(assigned[:,0]>=0)&(assigned[:,0]==assigned[:,1])
    for i in np.flatnonzero(duplicate):
        donor=np.argmin([e[i,f,assigned[i,f]]+.12*(1-w[i,f]) for f in range(2)])
        other=1-donor;assigned[i,other]=-1;role[i,other]='duplicate source choice'
    # Distinct source masks with overlapping feet cannot resolve a split by proximity alone.
    for f in range(2):
        alt=np.abs(e[:,f,0]-e[:,f,1])<.24
        use=(assigned[:,f]==f)&alt&(e[:,f,f]>.45)
        role[use,f]='ambiguous partial or overlapping source'
    out=ROOT/(name+'_source_sides.npz')
    np.savez_compressed(out,pts=pts,assigned=assigned,role=role,cost=e,source=digest(ROOT/'original_boot_envelopes.npz'),
        candidate=digest(p/'candidate.npz'),method=digest(__file__))
    selected=(role=='physical side inferred from distinct opposite ankle')
    proof=dict(candidate=digest(p/'candidate.npz'),original_foot_exposures=int((~missing).sum()),reassociated=int(selected.sum()),
        duplicates=int((role=='duplicate source choice').sum()),ambiguous=int((role=='ambiguous partial or overlapping source').sum()),
        examples=[dict(t=t,source=[None if v<0 else ['left','right'][v] for v in assigned[np.searchsorted(pts,round(t*12800))]]) for t in [24.3,47.24,58.,74.12,84.08,104.9,132.7,140.68,173.08]])
    write(ROOT/(name+'_source_sides.json'),proof);print(proof,flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
