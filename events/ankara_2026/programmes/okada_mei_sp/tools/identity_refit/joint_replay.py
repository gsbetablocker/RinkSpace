"""Cross-check optional broadcast replay footage after freezing the programme fit."""
from pathlib import Path
import json,sys,os,numpy as np,cv2,av
from joint_evidence import WORK,PROGRAM,OBS,DATA,write

def extract():
    config=DATA/'cache/ultralytics';config.mkdir(exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(config)
    from ultralytics import YOLO
    assert (WORK/'freeze.json').exists()
    model=YOLO(str(DATA/'cache/pretrained/yolo11n-pose.pt'));src=json.loads((PROGRAM/'jump_contact_1120/jump_reprojection/projection.json').read_text('utf8'))['source']
    stamps=[];points=[];conf=[];boxes=[];small=[];frames=[]
    def infer():
        for r in model.predict(frames,device=0,imgsz=960,half=True,verbose=False):
            if len(r.boxes):
                bb=r.boxes.xyxy.cpu().numpy();p=r.keypoints.data.cpu().numpy();score=(bb[:,2]-bb[:,0])*(bb[:,3]-bb[:,1])*r.boxes.conf.cpu().numpy()
                j=score.argmax();points.append(p[j,:,:2]);conf.append(p[j,:,2]);boxes.append(bb[j])
            else:points.append(np.full((17,2),np.nan));conf.append(np.zeros(17));boxes.append(np.zeros(4))
        frames.clear()
    with av.open(src['path']) as c:
        st=c.streams.video[0];c.seek(round(227.0*12800),stream=st)
        for fr in c.decode(st):
            if fr.pts<round(227*12800) or fr.pts%512:continue
            if fr.pts>round(279*12800):break
            stamps.append(fr.pts);im=fr.to_ndarray(format='bgr24');small.append(cv2.resize(im,(96,54)));frames.append(im)
            if len(frames)==8:infer()
    if frames:infer()
    np.savez_compressed(WORK/'replay_sources.npz',pts=stamps,keypoints=points,confidence=conf,boxes=boxes,thumbnails=small)
def align():
    from scipy.spatial.distance import cdist
    with np.load(OBS/'body_track_source.npz') as z:
        order=z['model_joint_ids'].argsort(1);native=np.take_along_axis(z['uv'],order[:,:,None],1);nt=z['pts']/12800
    with np.load(WORK/'replay_sources.npz') as z:rep=z['keypoints'];rt=z['pts']/12800;conf=z['confidence']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    def feature(p):
        mid=p[:,11:13].mean(1);should=p[:,5:7].mean(1);scale=np.maximum(12,np.linalg.norm(mid-should,axis=1))
        v=(p[:,[5,6,7,8,9,10,11,12]]-mid[:,None])/scale[:,None,None]
        return np.nan_to_num(np.clip(v,-4,4))
    base=feature(native);other=feature(rep);ds=[]
    for mirror in (1,-1):
        q=other*np.array([mirror,1]);ds.append(cdist(q.reshape(len(q),-1),base.reshape(len(base),-1),'euclidean').astype('f4')/np.sqrt(8))
    rr=[];deltas=np.arange(-15,16,2);centers=np.arange(70,len(nt)-70,2)
    for i in range(16,len(rt)-16,5):
        ix=i+deltas;good=(conf[ix,5:13]>.35).mean(1)>.70
        if good.sum()<10:continue
        candidates=[]
        for slope in [.20,.25,1/3,.40,.50,2/3,.75,1.0]:
            jj=centers[None,:]+np.rint(deltas[:,None]*2*slope).astype(int)
            for mirror,cost in enumerate(ds):
                score=cost[ix[good,None],jj[good]].mean(0)
                score[shots[jj[0]]!=shots[jj[-1]]]=1e3
                k=score.argmin();candidates.append((float(score[k]),float(nt[centers[k]]),slope,mirror))
        best=min(candidates);rr.append([round(float(rt[i]),3),*best])
    np.save(WORK/'replay_alignment.npy',rr)
    for row in rr[::5]:print([round(q,3) for q in row],flush=True)

def match_frames():
    sys.path.insert(0,str(PROGRAM/'blade_contours_1121'))
    from render_review import SourceVideo,meta
    with np.load(OBS/'body_track_source.npz') as z:
        t=z['pts']/12800;order=z['model_joint_ids'].argsort(1);source=np.take_along_axis(z['uv'],order[:,:,None],1)
    native=SourceVideo(meta['source']['path'],(1,12800));replay=SourceVideo(meta['source']['path'],(1,12800))
    records=[];summary={}
    # Approximate offsets inferred from torso and arms alone before pixel matching.
    spans=[('3F+3T',234.72,237.44,1.,-186.88),('2A',241.76,243.2,1.,-164.48),
           ('3Lz',248.14,250.0,.5,117.48-.5*248.88),('spin',256.64,264.64,1.,-99.64)]
    for label,a,b,k,offset in spans:
        rep=np.round(np.arange(a,b+.005,.02),2);lo=int(np.searchsorted(t,k*a+offset-.22));hi=int(np.searchsorted(t,k*b+offset+.22))
        frames={}
        for j in range(lo,hi+1):
            frames[j]=cv2.resize(cv2.cvtColor(native.read(round(t[j]*12800)),cv2.COLOR_RGB2GRAY),(480,270),interpolation=cv2.INTER_AREA)
        block=[]
        for q in rep:
            im=cv2.resize(cv2.cvtColor(replay.read(round(q*12800)),cv2.COLOR_RGB2GRAY),(480,270),interpolation=cv2.INTER_AREA)
            j0=int(np.abs(t-(k*q+offset)).argmin());points=source[j0,5:]/4
            low=np.maximum(0,np.nanmin(points,0)-10).astype(int);high=np.minimum([480,270],np.nanmax(points,0)+10).astype(int)
            x,y=low;r,bb=high;observed=im[y:bb,x:r].astype('f4')
            candidates=[]
            for j in range(max(lo,j0-7),min(hi,j0+8)):
                first=frames[j][y:bb,x:r].astype('f4');second=frames[j+1][y:bb,x:r].astype('f4')
                d=second-first;res=observed-first
                mix=float(np.clip((d*res).sum()/max(1,(d*d).sum()),0,1))
                raw=np.mean(abs(res));blended=np.mean(abs(res-d*mix));candidates.append([raw,blended,j,mix])
            best=min(candidates,key=lambda row:row[0]);blend=min(candidates,key=lambda row:row[1])
            row=[q,t[best[2]],float(best[0]),t[blend[2]],blend[3],float(blend[1])]
            records.append(row);block.append(row)
        data=np.asarray(block);summary[label]=dict(replay_s=[a,b],native_matched_s=[float(data[0,1]),float(data[-1,1])],
            n=len(data),median_mae_8bit=float(np.median(data[:,2])),p95_mae_8bit=float(np.percentile(data[:,2],95)),
            duplicated_native_assignments=int(np.sum(np.diff(data[:,1])==0)),mid_blends=int(np.sum((data[:,4]>.2)&(data[:,4]<.8))),
            median_best_blend_mae=float(np.median(data[:,5])))
    native.close();replay.close();np.save(WORK/'replay_frame_matches.npy',records);write(WORK/'replay_check.json',summary)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='align':align()
    elif len(sys.argv)>1 and sys.argv[1]=='match':match_frames()
    else:extract()
