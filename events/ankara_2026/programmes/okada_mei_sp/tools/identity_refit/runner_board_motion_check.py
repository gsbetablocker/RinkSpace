"""Test near-edit camera flow on stationary advertising texture, allowing arbitrary landmark depth."""
import cv2
import numpy as np
from runner_image_review import ROOT,WORK,write
from fit_transitions import prepared,bind
from joint_review import SourceVideo,meta
from PIL import Image
def run():
    p=WORK/'programme_motion';ref,cam,*_=bind(prepared,p/'source.json',p/'candidate.npz')
    reader=SourceVideo(meta['source']['path'],(1,12800));pts=ref.p['pts'];shots=cam.shot_ids;out=[]
    with np.load(p/'result.npz') as z:body=z['COCO_uv']
    for edit in np.flatnonzero(shots[:-1]!=shots[1:]):
        for i in range(edit-4,edit+5):
            if shots[i]!=shots[i+1]:continue
            aa=reader.read(int(pts[i]));bb=reader.read(int(pts[i+1]))
            g=cv2.cvtColor(aa,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(bb,cv2.COLOR_RGB2GRAY)
            H,W=g.shape;mask=np.zeros(g.shape,'u1');mask[int(.26*H):int(.72*H)]=1;mask[:int(.32*H),:int(.38*W)]=0
            lo,hi=body[i].min(0).astype(int)-90,body[i].max(0).astype(int)+90
            cv2.rectangle(mask,tuple(lo),tuple(hi),0,-1)
            xy=cv2.goodFeaturesToTrack(g,350,.014,12,mask=mask)
            row=dict(first_new_shot=float(pts[edit+1]/12800),source_s=float(pts[i+1]/12800),shot=str(shots[i]))
            if xy is None or len(xy)<12:out.append(dict(row,n=0));continue
            now,ok,_=cv2.calcOpticalFlowPyrLK(g,h,xy,None,winSize=(31,31),maxLevel=4);back,ok2,_=cv2.calcOpticalFlowPyrLK(h,g,now,None,winSize=(31,31),maxLevel=4)
            use=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm(back[:,0]-xy[:,0],axis=1)<.65)
            x=xy[use,0];y=now[use,0]
            if len(x)<12:out.append(dict(row,n=0));continue
            _,inlier=cv2.findHomography(x,y,cv2.RANSAC,1.35)
            if inlier is None or inlier.sum()<12:out.append(dict(row,n=0));continue
            x=x[inlier.ravel()>0];y=y[inlier.ravel()>0]
            mid=cam.midpoint;R=mid['rotation'][i];C=mid['centre'][i]*cam.scale
            local=np.c_[(x[:,0]-mid['cx'][i])/mid['fx'][i],(x[:,1]-mid['cy'][i])/mid['fy'][i],np.ones(len(x))]
            offsets=[]
            for metres in (7.,15.,30.,52.):
                w=C+local@R*(metres/ref.binding.ratio);directions=R[:2].T
                for _ in range(6):
                    uv,J=cam.with_jacobian(w[None],np.array([i]));step=np.linalg.solve(J[0]@directions,(x-uv[0])[...,None])[...,0]
                    w+=step@directions.T
                    if abs(step).max()<1.e-7:break
                if abs(cam.project(w[None],np.array([i]))[0]-x).max()>.1:raise ValueError('Ray inversion error')
                offsets.append(cam.project(w[None],np.array([i+1]))[0]-y)
            e=np.array(offsets);mag=np.linalg.norm(e,axis=-1)
            row.update(n=len(x),observed_median_px=np.median(y-x,axis=0).tolist(),
                median_residual_best_depth_px=float(np.median(mag.min(0))),median_residual_at_30m_px=np.median(e[2],axis=0).tolist())
            out.append(row)
            if row['source_s']==74.12:
                im=aa.copy()
                for u,v in x:cv2.circle(im,(int(u),int(v)),5,(10,239,185),2)
                Image.fromarray(im).resize((960,540)).save(ROOT/'board_tracks_7412.jpg',quality=95)
    reader.close();write(ROOT/'cut_board_registration.json',out)
if __name__=='__main__':run()
