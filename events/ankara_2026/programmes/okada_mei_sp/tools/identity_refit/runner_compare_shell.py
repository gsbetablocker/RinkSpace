"""Measure the same original boot boundaries on each 3D fit across all programme actions."""
import numpy as np,cv2,sys
from scipy.spatial import cKDTree
from runner_image_review import ROOT,WORK,OLD,PROJECT,read_json,write,digest
from joint_review import Model
from joint_validation import stat

def run(name):
    with np.load(ROOT/'original_boot_envelopes.npz') as z:pts=z['pts'];boundary=z['contour'];valid=z['usable_points']
    actions=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')['phases']
    sel=set()
    for ph in actions:
        sub=np.flatnonzero((pts>=ph['first_pts'])&(pts<ph['stop_pts_exclusive']))
        center=len(sub)//2;sel.update(sub[max(0,center-1):center+2])
    examples=[48.08,48.10,48.14,48.18,48.72,48.76,48.78,48.8,48.82,57.94,67.26,160.68]
    ix=np.array(sorted(sel|{np.searchsorted(pts,round(t*12800)) for t in examples}))
    data={}
    for label,folder in [('earlier',OLD),('steel_regeneration',WORK/'rigid_edges'),('joint_boot_body',WORK/name)]:
        model=Model(folder);dist=np.full((len(ix),2),np.nan);missing=0
        for a in range(0,len(ix),5):
            for j,mask in enumerate(model.masks(ix[a:a+5]),a):
                i=ix[j]
                for f in range(2):
                    source=boundary[i,f,valid[i,f]]
                    if len(source)<8:continue
                    contours,_=cv2.findContours(((mask==f+2)|(mask==f+4)).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                    if not contours:missing+=1;continue
                    dist[j,f]=np.percentile(cKDTree(np.concatenate(contours)[:,0]).query(source)[0],90)
        data[label]=dict(candidate=digest(folder/'candidate.npz'),actions=stat(dist[np.isin(ix,list(sel))].ravel()),missing_on_all_selected=missing,
            named_examples={str(t):[round(float(v),3) if np.isfinite(v) else None for v in dist[np.searchsorted(ix,np.searchsorted(pts,round(t*12800)))]] for t in examples})
    write(ROOT/(name+'_boot_comparison.json'),dict(phase_count=len(actions),selected_exposures=len(ix),source='Identical visible native image segmentation for every model, all action midpoints and up to two neighbors; both feet. Segmentation was an input to the joint fit. Missing coverage reported separately.',results=data))
    print({k:v['actions'] for k,v in data.items()},flush=True)
if __name__=='__main__':run(sys.argv[1])
