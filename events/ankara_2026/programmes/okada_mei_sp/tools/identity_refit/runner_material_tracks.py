"""Source-only traced blades and outsole-end / runner-tail readings with checked optical flow."""
import cv2,numpy as np
from runner_image_review import ROOT,OBS,read_json,write,digest
from rinkspace.viewer3d.source import SourceVideo
TRACES={
'4-1':[(30,72),(36,73),(45,73),(54,72),(65,69),(73,67)],
'4-2':[(31,72),(38,73),(47,72),(55,70),(63,67),(73,64)],
'4-3':[(40,73),(46,73),(52,72),(59,68),(65,66),(70,64)],
'4-4':[(45,73),(50,73),(54,72),(58,69)],
'4-5':[(13,87),(17,92),(25,93),(37,93),(50,92),(65,90),(78,87)],
'4-6':[(31,72),(36,73),(44,72),(52,69),(62,66),(73,61)],
'4-7':[(16,72),(26,72),(38,71),(51,71),(63,70),(72,68),(78,64)],
'5-1':[(32,20),(39,34),(46,48),(53,59),(60,69),(65,72)],
'5-3':[(23,74),(26,83),(37,85),(50,87),(65,88),(81,87)],
'5-4':[(46,63),(51,64),(56,64),(63,63)],
'5-6':[(28,71),(32,73),(40,72),(50,68),(61,62),(73,54)],
'5-7':[(31,68),(39,70),(47,72),(55,73)],
'6-1':[(20,56),(23,65),(31,67),(45,69),(60,70),(74,70),(82,69)],
'6-2':[(30,73),(39,73),(48,73),(56,72),(61,69)],
'6-4':[(37,73),(41,73),(44,72)],
'6-5':[(27,73),(36,74),(44,71),(52,65),(62,59)],
'6-7':[(32,63),(39,65),(47,67),(56,70),(66,71)]}
# Actual outsole front, heel extremity and steel rear end. Do not confuse a rear post
# with the blade tail. All are read on the same raw exposure for each measurement.
EXTENTS={'4-5':[(14,75),(70,69),(79,86)],'4-7':[(80,56),(25,48),(15,71)],
         '5-3':[(24,66),(77,64),(84,86)],'5-6':[(28,62),(69,47),(75,52)],
         '6-1':[(20,50),(76,48),(82,68)]}
def run():
    rows=read_json(ROOT/'raw_cards.json');cfg=read_json(ROOT/'image_method.json')
    with np.load(OBS/'shoe_occlusion_source.npz') as z:pts=z['source_pts'];shots=z['shot_ids'];overlap=z['source_pair_overlap']
    reader=SourceVideo(cfg['source'],(1,12800));gray={};raw=[];tail=[];role=[]
    for c in rows:
        k=c['id']
        if k not in TRACES:continue
        f=c['foot'];idx=np.searchsorted(pts,c['pts']);box=np.array(c['box'])
        def native(q):return (box[:2]+np.array(q)/100*(box[2:]-box[:2])).astype('f4')
        if k in EXTENTS:tail.append(dict(pts=c['pts'],foot=f,uv=native(EXTENTS[k]).tolist(),source_card=k))
        seed=native(TRACES[k]);raw.append((idx,f,idx,seed,1.))
        for i in range(max(0,idx-12),min(len(pts),idx+13)):
            if i not in gray:gray[i]=cv2.cvtColor(reader.read(int(pts[i])),cv2.COLOR_RGB2GRAY)
        def flow(a,b,xy):
            v,st,_=cv2.calcOpticalFlowPyrLK(gray[a],gray[b],xy[:,None].astype('f4'),None,winSize=(19,19),maxLevel=3)
            return v[:,0],st[:,0].astype(bool)
        for direction in (-1,1):
            ii=idx;xy=seed.copy();yes=np.ones(len(seed),bool)
            for step in range(1,13):
                j=ii+direction
                if j not in gray or shots[j]!=shots[idx] or overlap[j]>.33:break
                new,ok=flow(ii,j,xy);back,ok2=flow(j,ii,new)
                return_seed,ok3=flow(j,idx,new)
                yes &=ok&ok2&ok3&(np.linalg.norm(back-xy,axis=1)<1.2)&(np.linalg.norm(return_seed-seed,axis=1)<1.8)
                # A steel arc remains a rigid piece even as its perspective changes.
                base_len=np.linalg.norm(np.diff(seed,axis=0),axis=1);now=np.linalg.norm(np.diff(new,axis=0),axis=1)
                ratio=now/np.maximum(.2,base_len);sane=(ratio>.58)&(ratio<1.55)
                yes &=np.r_[sane,True]&np.r_[True,sane]
                if yes.sum()<3:break
                target=np.where(yes[:,None],new,np.nan)
                raw.append((j,f,idx,target.copy(),float(.65/(1+.10*step))))
                ii,xy=j,new
        gray.clear()
    reader.close()
    n=len(raw);v=np.full((n,8,2),np.nan,'f4')
    for j,row in enumerate(raw):v[j,:len(row[3])]=row[3]
    np.savez_compressed(ROOT/'source_flow.npz',ids=[r[0] for r in raw],foot=[r[1] for r in raw],anchor=[r[2] for r in raw],
        weight=[r[4] for r in raw],uv=v,source_sha256=cfg['source_sha256'])
    write(ROOT/'shoe_tail_readings.json',tail);print('source steel anchors, observations',len(TRACES),n,flush=True)
if __name__=='__main__':run()
