"""Locate the two visible terminations of the running steel on the source raster."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

from joint_review import SourceVideo,meta
from rail_source_fit import OUT,log


def extract():
    with np.load(OUT/'raw_profiles.npz') as z:line=z['line'];normal=z['normal'];pts=z['pts'];shot=z['shot']
    with np.load(OUT/'rail_readings.npz') as z:offset=z['offset'];visible=z['weight']
    with np.load(OUT/'shoe_warp.npz') as z:warp=z['matrix'];confidence=z['quality']
    reader=SourceVideo(meta['source']['path'],(1,12800))
    states=np.arange(-32,33,dtype=float)
    scores=np.full((len(pts),2,2,len(states)),-100.,'f4')
    endpoint=np.empty((len(pts),2,2,2));directions=np.empty((len(pts),2,2))
    # The longitudinal samples in raw_profiles start at 2/80 and end at 76/80.
    # Account for the short ends beyond those samples when searching for the
    # physical transition from runner material to bare background.
    for i,stamp in enumerate(pts):
        frame=reader.read(int(stamp))
        for f in range(2):
            rail=line[i,f];ns=normal[i,f];direction=rail[-1]-rail[0]
            length=max(.01,np.linalg.norm(direction));direction/=length;directions[i,f]=direction
            running=rail+np.linspace(*offset[i,f],len(rail))[:,None]*ns
            coords=(rail-rail[0])@direction
            expected=np.array([-2./74*length,78./74*length])
            u=np.arange(np.floor(expected[0])-50,np.ceil(expected[1])+51)
            q=interp1d(coords,running,axis=0,fill_value='extrapolate')(u.clip(0,length))
            q+=(u-u.clip(0,length))[:,None]*direction
            endpoint[i,f]=q[np.abs(u[None]-expected[:,None]).argmin(1)]
            if length<16 or (visible[i,f]>.12).sum()<2:continue
            xy=q[None]+np.arange(-7,14)[:,None,None]*ns
            x,y=np.moveaxis(xy.astype('f4'),-1,0)
            image=cv2.remap(frame,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f4')
            gradient=abs(np.gradient(gaussian_filter1d(gray,.85,axis=0),axis=0))
            edge=np.percentile(gradient[2:12],85,axis=0)
            color=abs(gray[2:8].mean(0)-gray[11:18].mean(0)).clip(0,55)
            signal=gaussian_filter1d(.85*edge+.32*color,1.0)
            valid=(x.min(0)>=0)&(x.max(0)<1920)&(y.min(0)>=0)&(y.max(0)<1080)
            depth=int(np.clip(round(length*.095),4,14))
            for e,sign in enumerate((1,-1)):
                idx=np.rint(expected[e]+states-u[0]).astype(int)
                inside=idx[:,None]+sign*np.arange(2,2+depth)
                outside=idx[:,None]-sign*np.arange(3,3+depth)
                a=np.median(signal[inside],axis=1);b=np.median(signal[outside],axis=1)
                enough=valid[inside].all(1)&valid[outside].all(1)&(abs(states)<min(31,length*.38))
                scores[i,f,e]=np.where(enough,(a-1.24*b).clip(-20,42),-100)
        if i%1500==0:log('end_pixels',frame=i)
    reader.close()
    offsets=np.zeros((len(pts),2,2));weight=np.zeros_like(offsets)
    for f in range(2):
        for e in range(2):
            back=np.zeros((len(pts),len(states)),dtype='i2')
            raw=scores[:,f,e];evidence=np.maximum(raw,-6)-.045*abs(states)
            # Follow the actual boot's measured longitudinal image displacement.
            for sh in dict.fromkeys(shot):
                ids=np.flatnonzero(shot==sh);state=evidence[ids[0]].copy()
                for i in ids[1:]:
                    mat=warp[i-1,f];prior=endpoint[i-1,f,e]+states[:,None]*directions[i-1,f]
                    prediction=((prior@mat[:,:2].T+mat[:,2]-endpoint[i,f,e])*directions[i,f]).sum(1)
                    conf=confidence[i-1,f]
                    predicted=states+conf*np.clip(prediction-states,-18,18)
                    v=state[:,None]-(.075+conf*.27)*(predicted[:,None]-states)**2
                    back[i]=v.argmax(0);state=v.max(0)+evidence[i];state-=state.max()
                j=state.argmax()
                for i in ids[::-1]:
                    offsets[i,f,e]=states[j]
                    weight[i,f,e]=np.clip((raw[i,j]-2.8)/11.,0,1)
                    j=back[i,j]
    np.savez_compressed(OUT/'rail_ends.npz',pts=pts,offset=offsets,weight=weight,
                        endpoint=endpoint+offsets[...,None]*directions[:,:,None],direction=directions)
    log('visible_ends',count=(weight>.2).sum(0).tolist())


if __name__=='__main__':extract()
