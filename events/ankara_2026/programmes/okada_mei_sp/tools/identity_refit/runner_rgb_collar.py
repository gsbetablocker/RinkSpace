"""Read the skin-to-boot opening on the original foot silhouette, before any camera projection."""
import numpy as np,cv2
from runner_image_review import ROOT,read_json,write,digest
from runner_visible_boot import inputs
from rinkspace.viewer3d.source import SourceVideo

def run():
    pts,body,_,_=inputs()
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        points=z['contour'];contour=z['usable_points'];valid=z['weight'].max(2)>0;qual=z['quality'];span=z['span']
    reader=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800));n=len(pts)
    cuff=np.full((n,2,2),np.nan,'f4');cap=cuff.copy();strength=np.zeros((n,2),'f4')
    for i,t in enumerate(pts):
        image=reader.read(int(t));h,w=image.shape[:2]
        for f in np.flatnonzero(valid[i]):
            p=points[i,f];d=max(10.,span[i,f]);knee=body[i,13+f];ank=body[i,15+f]
            if not np.isfinite([knee,ank]).all():continue
            tangent=np.roll(p,-1,axis=0)-np.roll(p,1,axis=0)
            normal=tangent[:,::-1]*[1,-1]*np.sign(cv2.contourArea(p.astype('f4'),oriented=True))
            normal/=np.maximum(1,np.linalg.norm(normal,axis=1,keepdims=True))
            def sample(dx):
                s=np.clip(np.rint(p+dx*normal).astype(int),0,[w-1,h-1])
                return image[s[:,1],s[:,0]].astype(float)
            width=np.clip(.045*d,2,6);outside=(sample(width)+sample(width*1.6))*.5;inside=(sample(-width)+sample(-width*1.6))*.5
            chroma=lambda c:c[:,0]-c[:,2]
            axis=knee-p;axis/=np.maximum(1,np.linalg.norm(axis,axis=1,keepdims=True))
            score=(chroma(outside)-chroma(inside))*np.clip((axis*normal).sum(1)+.18,0,1)
            close=np.linalg.norm(p-ank,axis=1)<.62*d
            use=contour[i,f]&close&(score>4)&(chroma(outside)>10)&(outside[:,0]>outside[:,1])
            if use.sum()<3:continue
            k=np.argmax(np.where(use,score,0));arc=np.linalg.norm(p-p[k],axis=1)<.47*d;pick=arc&use
            if pick.sum()<3:continue
            wt=np.clip(score[pick],3,25);center=np.average(p[pick],weights=wt,axis=0)
            # A very short material fragment sees only one side of the collar.
            breadth=np.ptp(p[pick],axis=0)
            if np.linalg.norm(breadth)<max(3.,.10*d):continue
            other=contour[i,f]&(~pick)
            if other.sum()<9:continue
            dist=np.linalg.norm(p-center,axis=-1)
            far=other&(dist>=np.percentile(dist[other],84));p2=np.median(p[far],axis=0)
            if np.linalg.norm(p2-center)<.32*d:continue
            cuff[i,f]=center;cap[i,f]=p2
            strength[i,f]=min(1.,np.median(wt)/15)*min(1.,np.linalg.norm(breadth)/(.26*d))
    reader.close()
    np.savez_compressed(ROOT/'observed_collar_cap.npz',pts=pts,cuff=cuff,cap=cap,weight=strength)
    print('independent skin-cuff edge',int((strength>0).sum()),flush=True)
if __name__=='__main__':run()
