"""Check camera motion independently on the textured ice immediately surrounding each edit."""
import cv2
import numpy as np
from runner_image_review import ROOT,WORK,write
from fit_transitions import prepared,bind
from joint_review import SourceVideo,meta

def run():
    p=WORK/'programme_motion';ref,cam,*_=bind(prepared,p/'source.json',p/'candidate.npz');reader=SourceVideo(meta['source']['path'],(1,12800))
    pts=ref.p['pts'];shots=cam.shot_ids;cut=np.flatnonzero(shots[:-1]!=shots[1:])
    with np.load(p/'result.npz') as z:body=z['source_uv_native']
    checks=[]
    for edit in cut:
        for i in range(edit-5,edit+6):
            if shots[i]!=shots[i+1]:continue
            aa=reader.read(int(pts[i]));bb=reader.read(int(pts[i+1]))
            g=cv2.cvtColor(aa,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(bb,cv2.COLOR_RGB2GRAY)
            mask=np.zeros(g.shape,'u1');mask[int(g.shape[0]*.82):]=1
            # Broadcast scoreboard and lower-right station watermark are fixed
            # raster graphics. They cannot serve as world-space ice landmarks.
            mask[int(g.shape[0]*.78):,int(g.shape[1]*.78):]=0
            mask[:int(g.shape[0]*.30),:int(g.shape[1]*.37)]=0
            use=body[i][np.isfinite(body[i]).all(1)]
            if len(use):
                lo,hi=use.min(0).astype(int)-70,use.max(0).astype(int)+70
                cv2.rectangle(mask,tuple(lo),tuple(hi),0,-1)
            xy=cv2.goodFeaturesToTrack(g,400,.006,8,mask=mask);row=dict(last_source_s=float(pts[edit]/12800),t=float(pts[i+1]/12800),shot=str(shots[i]))
            if xy is None or len(xy)<6:checks.append(dict(row,features=0));continue
            now,st,_=cv2.calcOpticalFlowPyrLK(g,h,xy,None,winSize=(31,31),maxLevel=4);back,bst,_=cv2.calcOpticalFlowPyrLK(h,g,now,None,winSize=(31,31),maxLevel=4)
            ok=st.ravel().astype(bool)&bst.ravel().astype(bool)&(np.linalg.norm(back[:,0]-xy[:,0],axis=1)<.65)
            xx=xy[ok,0];yy=now[ok,0]
            if len(xx)<5:checks.append(dict(row,features=len(xx)));continue
            # Invert the actual native row projection at z=0. Starting at the
            # athlete's XY is sufficient for these small on-ice pixel patches.
            mid=cam.midpoint;R=mid['rotation'][i];C=mid['centre'][i]*cam.scale
            ray=np.c_[(xx[:,0]-mid['cx'][i])/mid['fx'][i],(xx[:,1]-mid['cy'][i])/mid['fy'][i],np.ones(len(xx))]@R
            d=np.divide(-C[2],ray[:,2],out=np.zeros(len(xx)),where=abs(ray[:,2])>.0001)
            start=C+ray*d[:,None];start[:,2]=0
            good=(d>0)&(np.linalg.norm(start[:,:2]-ref.at(ref.times[[i]])['P'][0,:2],axis=1)*ref.binding.ratio<45)
            def check(x,y,pred):
                wp=pred[None].copy()
                try:
                    for _ in range(12):
                        uv,J=cam.with_jacobian(wp,np.array([i]))
                        step=np.linalg.solve(J[0,:,:,:2],(x-uv[0])[...,None])[...,0]
                        wp[0,:,:2]+=np.clip(step,-1,1)
                        if abs(step).max()<1e-6:break
                    error=cam.project(wp,np.array([i+1]))[0]-y
                    keep=np.isfinite(error).all(1)&(abs(cam.project(wp,np.array([i]))[0]-x).max(1)<.15)
                    return error[keep]
                except (ValueError,np.linalg.LinAlgError):
                    if len(x)==1:return np.zeros((0,2))
                    k=len(x)//2
                    return np.vstack((check(x[:k],y[:k],pred[:k]),check(x[k:],y[k:],pred[k:])))
            e=check(xx[good],yy[good],start[good]) if good.any() else np.zeros((0,2))
            row.update(pixel_locations=xx[good].round(1).tolist(),observed_displacement=np.median(yy[good]-xx[good],axis=0).tolist() if good.any() else None)
            if pts[i+1]==round(74.12*12800):
                image=aa.copy()
                for x,y in xx[good]:cv2.circle(image,(int(x),int(y)),7,(20,247,214),2)
                from PIL import Image
                Image.fromarray(image).resize((960,540)).save(ROOT/'cut_ice_7412.jpg',quality=94)
            checks.append(dict(row,features=len(e),median_signed_source_px=np.median(e,axis=0).tolist() if len(e) else None,
                median_magnitude_px=float(np.median(np.linalg.norm(e,axis=1))) if len(e) else None))
    reader.close();write(ROOT/'cut_ice_registration.json',checks)
if __name__=='__main__':run()
