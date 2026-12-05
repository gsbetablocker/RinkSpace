"""Track original visible boot patches and partial steel through fast spin exposures."""
import json,sys
import cv2
import numpy as np
from .programme_seed import read_binding,write_packet,log
from .action_clip_input import _official_frames,_sha256


def measure(reg,out,extra,events,model_repo,weight_path,*,destination=None):
    import torch
    sys.path.insert(0,str(model_repo))
    from cotracker.predictor import CoTrackerPredictor
    rec,clock,offsets,shots=read_binding(reg)
    m=json.loads(extra.read_text(encoding='utf8'));e=json.loads(events.read_text(encoding='utf8'))
    model=CoTrackerPredictor(str(weight_path),offline=False,window_len=16).cuda().eval();cv2.setNumThreads(1)
    for document in (m,e):
        if document['source_sha256']!=rec['source']['sha256']:raise ValueError('Different source for spin tracking')
    rows=[dict(r,kind='boot') for doc in (m,e) for r in doc.get('free_boot_pixels',{}).get('rows',[]) if r['role']=='fit']
    rows.extend(dict(r,kind='line') for r in m['samples'] if r.get('role')!='check')
    xy=np.zeros((len(clock),2,2));line=np.zeros((len(clock),2,5,2));sw=np.zeros((len(clock),2));lw=sw.copy()
    for name,lo,hi in zip(shots,offsets[:-1],offsets[1:]):
        for f,side in enumerate(['left','right']):
            group=[r for r in rows if r['shot']==name and r['foot']==side]
            if not group:continue
            for r in group:
                r['i']=int(np.searchsorted(clock,r['pts']))
                if not lo<=r['i']<hi or clock[r['i']]!=r['pts']:raise ValueError('Spin evidence outside its source shot')
            idx=np.unique([r['i'] for r in group])
            for chunk in np.split(idx,np.flatnonzero(np.diff(idx)>36)+1):
                for first in range(max(lo,int(chunk[0])-10),min(hi,int(chunk[-1])+11),28):
                    start=max(lo,first-13);stop=min(hi,first+42)
                    local=[r for r in group if start<=r['i']<stop]
                    if not local:continue
                    prompts=[];geometry=[]
                    for r in local:
                        if r['kind']=='line':
                            v=np.linspace(*np.array(r['segment'])[[0,-1]],5)
                        else:
                            radius=r['radius_px']*.40
                            v=np.array(r['boot_centre_uv'])+radius*np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1]])
                        prompts.extend(np.column_stack((np.full(5,r['i']-start),v)));geometry.append(v)
                    prompts=np.asarray(prompts);low=prompts[:,1:].min(0)-85;high=prompts[:,1:].max(0)+85
                    low=np.maximum(0,np.floor(low)).astype(int);high=np.minimum([1920,1080],np.ceil(high)).astype(int)
                    images=[]
                    for _,im in _official_frames(rec['source']['path'],clock[start:stop]):
                        images.append(cv2.resize(im[low[1]:high[1],low[0]:high[0]],(512,384))[:,:,::-1])
                    zoom=np.array([511,383])/(high-low-1)
                    prompts[:,1:]=(prompts[:,1:]-low)*zoom
                    video=torch.tensor(np.stack(images),device='cuda').permute(0,3,1,2)[None].float()
                    with torch.no_grad():tracks,visible=model(video,queries=torch.tensor(prompts,dtype=torch.float32,device='cuda')[None],backward_tracking=True)
                    coords=tracks[0].cpu().numpy().reshape(len(images),len(local),5,2)/zoom+low
                    vis=visible[0].cpu().numpy().reshape(len(images),len(local),5)
                    for i in range(first,min(first+28,stop,chunk[-1]+11)):
                        ii=i-start
                        for kind in ('boot','line'):
                            proposals=[]
                            for k,r in enumerate(local):
                                age=abs(r['i']-i);valid=vis[ii,k]
                                if r['kind']!=kind or age>14 or valid.sum()<3:continue
                                pts=coords[ii,k];frac=valid.mean()
                                if kind=='boot':
                                    displacement=pts-geometry[k]
                                    median=np.median(displacement[valid],0)
                                    dev=np.median(np.linalg.norm(displacement[valid]-median,axis=1))
                                    proposal=geometry[k][0]+median
                                    score=frac*np.exp(-age/12-dev/12)
                                else:
                                    ids=np.flatnonzero(valid);ta,tb=ids[[0,-1]]
                                    if tb-ta<2:continue
                                    a,b=pts[[ta,tb]];v=b-a
                                    if np.linalg.norm(v)<4:continue
                                    along=((pts[valid]-a)@v)/(v@v)
                                    err=np.mean(np.linalg.norm(pts[valid]-a-along[:,None]*v,axis=1))
                                    score=frac*np.exp(-age/10-err/3)
                                    proposal=np.linspace(a,b,5)
                                proposals.append((proposal,score))
                            if not proposals:continue
                            v=np.stack([z[0] for z in proposals]);s=np.array([z[1] for z in proposals])
                            comparison=v if kind=='boot' else v.mean(1)
                            dist=np.linalg.norm(comparison[:,None]-comparison[None],axis=2)
                            agree=np.exp(-.5*(dist/18.)**2)@s
                            best=np.argmax(s*(.6+.4*agree))
                            if kind=='boot':xy[i,f]=v[best];sw[i,f]=s[best]
                            else:line[i,f]=v[best];lw[i,f]=s[best]
            log(out,'spin_source_texture',shot=name,side=side,shoe_frames=int((sw[lo:hi,f]>.10).sum()),line_frames=int((lw[lo:hi,f]>.10).sum()))
    write_packet(destination or out/'subject_review/spin_point_tracks.npz',pts=clock,curve=line,line_quality=lw,
                 uv=xy,quality=sw,source_sha256=rec['source']['sha256'],material_sha256=_sha256(extra),
                 events_sha256=_sha256(events),model_sha256=_sha256(weight_path))
