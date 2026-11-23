"""Expose one of the largest independent source-mask disagreements in every camera shot."""
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from joint_review import Model,SourceVideo,paint,meta,fit_tile

def run(name):
    p=WORK/name;m=Model(p);reader=SourceVideo(meta['source']['path'],(1,12800))
    with np.load(WORK/('whole_rasters_'+name+'.npz')) as z:pts=z['pts'];error=z['new_boot90']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:contour=z['contour'];valid=z['usable_points']
    iw,ih=315,163;sh=np.unique(shots)
    img=Image.new('RGB',(3*iw,len(sh)*(ih+25)),(20,30,36));draw=ImageDraw.Draw(img);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16);rows=[]
    for j,s in enumerate(sh):
        ix=np.flatnonzero(shots==s)
        a,f=np.unravel_index(np.nanargmax(error[ix]),error[ix].shape);i=ix[a];k=int(pts[i])
        raw=reader.read(k);mask=m.masks([i])[0];source=raw.copy()
        q=contour[i,f];use=valid[i,f]
        for e in range(len(q)):
            b=(e+1)%len(q)
            if use[e] and use[b]:cv2.line(source,tuple(np.rint(q[e]).astype(int)),tuple(np.rint(q[b]).astype(int)),(10,230,194),2,cv2.LINE_AA)
        y,x=np.where((mask==2+f)|(mask==4+f))
        points=q[use]
        if len(x):points=np.vstack([points,np.stack([x,y],axis=-1)])
        lo,hi=points.min(0),points.max(0);c=(hi+lo)*.5
        w=max(115.,(hi-lo)[0]*1.45,(hi-lo)[1]*2.1);box=np.r_[c-[.5*w,.26*w],c+[.5*w,.26*w]].astype(int)
        for col,(label,pic) in enumerate([('原片',raw),('根据原片自动圈出的鞋',source),('实际三维回投',paint(raw,mask))]):
            draw.text((col*iw+2,j*(ih+25)),f"{s}　{k/12800:.3f} 秒　{label}",font=font)
            img.paste(fit_tile(Image.fromarray(pic),box,(iw-3,ih)),(col*iw,j*(ih+25)+23))
        rows.append(dict(shot=str(s),seconds=k/12800,foot=['左','右'][f],source_foot_p90_px=float(error[i,f]),original_pts=k))
    reader.close();img.save(ROOT/(name+'_worst.jpg'),quality=95,subsampling=0)
    write(ROOT/(name+'_worst.json'),dict(candidate=digest(p/'candidate.npz'),rows=rows))
if __name__=='__main__':run(sys.argv[1])
