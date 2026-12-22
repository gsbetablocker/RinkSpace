"""Follow actual steel strips through neighboring original exposures, using both temporal directions."""
import cv2,numpy as np
from collections import defaultdict
from runner_image_review import ROOT,WORK,OBS,read_json,digest
from runner_fresh_readings import TRACES
from rinkspace.viewer3d.source import SourceVideo
def run():
    cfg=read_json(ROOT/'image_method.json');reader=SourceVideo(cfg['source'],(1,12800));cv2.setNumThreads(1)
    with np.load(OBS/'shoe_occlusion_source.npz') as z:pts=z['source_pts'];shots=z['shot_ids'];over=z['source_pair_overlap']
    with np.load(ROOT/'separated_steel.npz') as z:direct=z['use'];rails=z['rail']
    seeds=defaultdict(list)
    def register(i,f,xy,weight,role):
        q=np.array(xy,dtype='f4');q=q[np.isfinite(q).all(1)]
        if len(q)>=3:seeds[i].append((int(f),q,float(weight),role))
    for i,f in zip(*np.where(direct)):register(i,f,rails[i,f,1:-1],.45,'resolved_structure')
    with np.load(ROOT/'source_flow.npz') as z:
        for i,f,a,u,w in zip(z['ids'],z['foot'],z['anchor'],z['uv'],z['weight']):
            if i==a:register(i,f,u,1.,'original_reading')
    for r in read_json(ROOT/'source_marks.json'):register(np.searchsorted(pts,r['pts']),r['foot'],r['source_uv'],1.,'original_reading')
    # Eight diagnostic blocks. The independent final nine-shot readout is excluded completely.
    for r in read_json(ROOT/'fresh_cards.json')['rows']:
        j,k=map(int,r['id'].split('-'))
        if TRACES[j][0]!='steel':continue
        box=np.array(r['box']);p=(np.array(TRACES[j][k])-[0,25])/[320,208]*(box[2:]-box[:2])+box[:2]
        register(np.searchsorted(pts,r['pts']),r['foot'],p,1.,'original_reading')
    # Constrain optical flow relative to a local moving crop; compare the same material both ways.
    def step(im,nxt,q):
        p=q.reshape(-1,1,2).astype('f4');opt=dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.015))
        xy,ok,err=cv2.calcOpticalFlowPyrLK(im,nxt,p,None,**opt);back,rev,_=cv2.calcOpticalFlowPyrLK(nxt,im,xy,None,**opt)
        return xy[:,0],(ok[:,0]>0)&(rev[:,0]>0)&(np.linalg.norm(back[:,0]-q,axis=1)<.85)&(err[:,0]<14)
    out=[];active={};cache={}
    for i in sorted(seeds):
        if i%80==0:cache={k:v for k,v in cache.items() if abs(k-i)<=8}
        def frame(j):
            if j not in cache:cache[j]=cv2.cvtColor(reader.read(int(pts[j])),cv2.COLOR_RGB2GRAY)
            return cache[j]
        for f,orig,w,role in seeds[i]:
            out.append((i,f,orig,w,i,role))
            for sign in [-1,1]:
                q=orig;idx=i;keep=np.arange(len(orig))
                for d in range(1,5):
                    j=i+sign*d
                    if j<0 or j>=len(pts) or shots[j]!=shots[i] or over[j]>.16:break
                    if direct[j,f] and role=='resolved_structure':break
                    xy,ok=step(frame(idx),frame(j),q)
                    ix=keep[ok];xy=xy[ok]
                    if len(ix)<3:break
                    via,ck=step(frame(j),frame(i),xy)
                    close=ck&(np.linalg.norm(via-orig[ix],axis=1)<1.25)
                    ix=ix[close];xy=xy[close]
                    if len(ix)<3:break
                    u=orig[ix[-1]]-orig[ix[0]];v=xy[-1]-xy[0];scale=np.linalg.norm(v)/max(.1,np.linalg.norm(u))
                    if scale<.68 or scale>1.42:break
                    out.append((j,f,xy,w*.78**d,i,role));q=xy;idx=j;keep=ix
        cache={k:v for k,v in cache.items() if abs(k-i)<=5}
    reader.close();n=len(out);xy=np.full((n,12,2),np.nan,'f4')
    for j,r in enumerate(out):xy[j,:len(r[2])]=r[2]
    np.savez_compressed(ROOT/'dense_material_flow.npz',ix=[r[0] for r in out],foot=[r[1] for r in out],xy=xy,
        weight=[r[3] for r in out],anchor=[r[4] for r in out],role=[r[5] for r in out],source=cfg['source_sha256'])
    print('fitted/time-propagated observations',n,'distinct shoe exposures',len(set((r[0],r[1]) for r in out)),flush=True)
if __name__=='__main__':run()
