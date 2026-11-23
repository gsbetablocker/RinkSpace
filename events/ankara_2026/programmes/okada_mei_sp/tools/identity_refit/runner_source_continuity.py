"""Compare movement of independent ice/background texture and the athlete at reported projection outliers."""
import cv2
import numpy as np
from runner_image_review import ROOT,WORK,read_json,write
from joint_review import SourceVideo,meta
from PIL import Image,ImageDraw
def run():
    reader=SourceVideo(meta['source']['path'],(1,12800))
    times=np.arange(3703,3713)/50
    rows=[];page=Image.new('RGB',(900,((len(times)+1)//2)*208),(18,28,36));dr=ImageDraw.Draw(page)
    with np.load(WORK/'programme_motion'/'result.npz') as z:pose=z['COCO_uv'];raw=z['source_uv_native'];pts=z['source_pts']
    old=None
    for k,t in enumerate(times):
        i=np.searchsorted(pts,round(t*12800));img=reader.read(int(pts[i]));gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
        if old is not None:
            allowed=np.ones(gray.shape,'u1');lo,hi=np.nanmin(raw[i-1],axis=0).astype(int)-48,np.nanmax(raw[i-1],axis=0).astype(int)+48
            cv2.rectangle(allowed,tuple(lo),tuple(hi),0,-1)
            corners=cv2.goodFeaturesToTrack(old,650,.012,6,mask=allowed)
            now,st,_=cv2.calcOpticalFlowPyrLK(old,gray,corners,None,winSize=(27,27),maxLevel=4)
            back,bs,_=cv2.calcOpticalFlowPyrLK(gray,old,now,None,winSize=(27,27),maxLevel=4)
            valid=st.ravel().astype(bool)&bs.ravel().astype(bool)&(np.linalg.norm(back[:,0]-corners[:,0],axis=1)<1.2)
            H,inside=cv2.findHomography(corners[valid],now[valid],cv2.RANSAC,2.)
            pred=cv2.perspectiveTransform(raw[i-1,:,None].astype('f4'),H)[:,0]
            motion=raw[i]-pred;rows.append(dict(t=t,background_inliers=int(inside.sum()),body_relative_to_background_px=np.nanmedian(motion[5:13],axis=0).tolist(),ankles_relative_px=motion[-2:].tolist(),
               body_native_projection_error_px=np.nanmedian(raw[i,5:13]-pose[i,5:13],axis=0).tolist(),ankle_projection_error_px=(raw[i,-2:]-pose[i,-2:]).tolist()))
        im=Image.fromarray(img).crop((650,220,1570,1050));im.thumbnail((450,183))
        x=(k%2)*450;y=(k//2)*208;page.paste(im,(x,y+20));dr.text((x+4,y+3),f'{t:.3f} s',fill='white')
        old=gray
    reader.close();page.save(ROOT/'native_camera_74.jpg');write(ROOT/'native_camera_74.json',rows)
if __name__=='__main__':run()
