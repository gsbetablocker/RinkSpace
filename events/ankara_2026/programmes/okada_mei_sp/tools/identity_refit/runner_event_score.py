"""Compare all fitted takeoff and landing histories against the same original transition images."""
import sys,numpy as np,cv2
from scipy.spatial import cKDTree
from runner_image_review import WORK,ROOT,read_json,write,digest
from joint_review import Model
from joint_validation import stat

def run(name):
    with np.load(ROOT/'original_boot_envelopes.npz') as z:pts=z['pts'];contour=z['contour'];valid=z['usable_points']
    times=pts/12800
    source={}
    for r in read_json(ROOT/'source_marks.json'):
        source.setdefault((r['pts'],r['foot']),[]).extend(r['source_uv'])
    windows={'3F':[(48.10,48.24),(48.68,48.84)],'3T':[(49.48,49.62),(50.00,50.16)],'2A':[(77.62,77.78),(78.10,78.24)],'3Lz':[(117.12,117.30),(117.70,117.86)]}
    output={};jumps=read_json(ROOT/(name+'_jumps.json'))['jumps']
    for b,suffix in enumerate(['','_alt1','_alt2']):
        m=Model(WORK/(name+suffix))
        for jump,spans in windows.items():
            for phase,(a,c) in zip(['take','land'],spans):
                rows=[];ii=np.flatnonzero((times>=a)&(times<=c))
                for i,mask in zip(ii,m.masks(ii)):
                    for f in range(2):
                        uv=contour[i,f,valid[i,f]]
                        for kind,pixels,zone in [('boot',uv,(mask==f+2)|(mask==f+4)),('identified steel',source.get((pts[i],f),[]),mask==f+4)]:
                            if len(pixels)<(8 if kind=='boot' else 1):continue
                            edges,_=cv2.findContours(zone.astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
                            d=None if not edges else cKDTree(np.concatenate(edges)[:,0]).query(pixels)[0]
                            rows.append(dict(t=times[i],foot=f,kind=kind,px90=float(np.percentile(d,90)) if d is not None else None,points=len(pixels)))
                res={}
                for kind in ('boot','identified steel'):
                    group=[r['px90'] for r in rows if r['kind']==kind]
                    res[kind]=dict(frame_foot_90px=stat([x for x in group if x is not None]),without_projection=sum(x is None for x in group))
                output.setdefault(jump,{}).setdefault(phase,[]).append(dict(branch=b,bracket=jumps[jump][b][phase],summary=res,rows=rows))
    write(ROOT/(name+'_event_images.json'),dict(source='Same original foot boundaries and directly read steel points for all three conditional curves; shared fitting evidence, not independent contact truth.',windows=output))
if __name__=='__main__':run(sys.argv[1])
