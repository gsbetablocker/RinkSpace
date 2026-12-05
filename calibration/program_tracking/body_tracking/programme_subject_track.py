"""Repair source crops where an acrobatic skater disappears from the person detector."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .action_clip_input import _official_frames
from .programme_seed import read_binding, write_packet


def repair(reg,out,*,hue,saturation):
    record,pts,offsets,names=read_binding(reg)
    revised=out/'subject_review'
    revised.mkdir(exist_ok=True)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(out/(name+'_pixels.npz')) as z: data=dict(z)
        picks=[];weights=[];regions=[];expected=[]
        for i,(stamp,im) in enumerate(_official_frames(record['source']['path'],pts[lo:hi])):
            img=cv2.resize(im,(480,270),interpolation=cv2.INTER_AREA)
            hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
            mask=cv2.inRange(hsv,(hue[0],saturation,100),(hue[1],255,255))
            mask[:52,:148]=0  # broadcast graphic
            blobs=cv2.dilate(mask,np.ones((4,4),np.uint8))
            count,labels,stats,centers=cv2.connectedComponentsWithStats(blobs)
            ids=np.arange(1,count)
            ids=ids[(stats[ids,4]>=12)&(stats[ids,2]<165)&(stats[ids,3]<210)&(stats[ids,2]<5*stats[ids,3])]
            sl=slice(*data['offsets'][i:i+2])
            boxes=data['all_boxes'][sl,:4]/4
            selected=data['selected'][i]
            ctr=centers[ids]
            w=[]
            for k,(x,y) in enumerate(ctr):
                inside=(boxes[:,0]<=x)&(boxes[:,2]>=x)&(boxes[:,1]<=y)&(boxes[:,3]>=y)
                # The costume is close to the hips; the broadcast score and sunlit rails have been masked.
                dist=np.linalg.norm((boxes[:,:2]+boxes[:,2:]-2*np.array([x,y]))/(boxes[:,2:]-boxes[:,:2]).clip(6),axis=1)
                sup=np.max(np.where(inside,np.maximum(0,1-dist*.75),0),initial=0.)
                strength=np.log(max(1,np.count_nonzero(mask[labels==ids[k]])))*.62
                w.append(strength+2.4*sup-1.1*np.linalg.norm(([x,y]-np.array([240,145]))/[240,145]))
            if not len(w):
                ctr=np.array([((boxes[selected,:2]+boxes[selected,2:])/2) if selected>=0 else [240,145]])
                w=[-6.]
            best=np.argsort(w)[-12:];picks.append(ctr[best]);weights.append(np.asarray(w)[best])
            regions.append(boxes);expected.append(selected)
        costs=weights[0];back=[]
        for prev,cur,score in zip(picks[:-1],picks[1:],weights[1:]):
            dist=np.linalg.norm(prev[:,None]-cur[None,:],axis=2)
            trans=costs[:,None]-.23*dist
            back.append(trans.argmax(0));costs=trans.max(0)+score
        k=costs.argmax();centres=[picks[-1][k]]
        for i in reversed(range(len(back))):
            k=back[i][k];centres.append(picks[i][k])
        centres=np.array(centres[::-1])*4
        selected=data['selected'].copy();status=np.zeros(len(centres),np.uint8)
        for i,(centre,boxes) in enumerate(zip(centres,regions)):
            boxes=boxes*4;p=selected[i];sz=(boxes[:,2:]-boxes[:,:2]).clip(1)
            distances=np.max(abs((boxes[:,:2]+boxes[:,2:]-2*centre)/sz),axis=1)
            if p>=0 and distances[p]<1.18:continue
            good=np.flatnonzero(distances<=1.)
            selected[i]=good[distances[good].argmin()] if len(good) else -1
            status[i]=1 if selected[i]>=0 else 2
        reliable=selected>=0
        if not reliable.any():raise ValueError('No reliable subject boxes in '+name)
        subs=data['offsets'][:-1][reliable]+selected[reliable]
        boxes=data['boxes'].copy();raw=data['raw'].copy()
        boxes[reliable]=data['all_boxes'][subs,:4];raw[reliable]=data['all_raw'][subs]
        ix=np.where(reliable)[0];missing=np.where(~reliable)[0]
        if len(missing):
            # Preserve the athlete's observed costume motion through missed detections.
            relative=boxes[ix]-np.tile(centres[ix],(1,2))
            offsets_interp=np.stack([np.interp(missing,ix,median_filter(v,5,mode='nearest')) for v in relative.T],axis=1)
            boxes[missing]=np.tile(centres[missing],(1,2))+offsets_interp
            boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,1919);boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,1079)
            raw[missing]=np.nan
        write_packet(revised/(name+'_pixels.npz'),**dict(data,selected=selected,boxes=boxes,raw=raw,
                     costume_xy=centres,subject_crop_status=status))
        print(name,'switched',int((status==1).sum()),'inferred_roi',int((status==2).sum()),flush=True)
