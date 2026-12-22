"""Source-only crops with rulers. The 3D model is never opened here."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from runner_image_review import ROOT, OLD, OBS, read_json, write
from rinkspace.viewer3d.source import SourceVideo

def make():
    cfg=read_json(ROOT/'image_method.json')
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        pts=z['source_pts'];region=z['region'];valid=z['boundary_valid'];visible=z['visible']&(z['role']==1)
    with np.load(OBS/'body_track_source.npz') as z:
        uv=np.take_along_axis(z['uv'],z['model_joint_ids'].argsort(1)[:,:,None],axis=1)
    v=SourceVideo(cfg['source'],(1,12800));font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    groups=[[(48.08,0),(48.10,0),(48.14,0),(48.18,1),(48.72,1),(48.76,1),(48.78,1),(48.82,1)],
            [(160.48,0),(160.68,0),(67.16,1),(34.82,1),(77.72,0),(78.20,1),(117.20,0),(117.80,1)]]
    test=[]
    for a,b in cfg['additional_test']:
        i=np.argmin(abs(pts/12800-(a+b)/2));candidates=[]
        for f in range(2):
            p=region[i,f];ok=valid[i,f]&np.isfinite(p).all(1)
            candidates.append(np.ptp(p[ok,0]) if visible[i,f] and ok.sum()>=4 else 0)
        test.append((float(pts[i]/12800),int(np.argmax(candidates))))
    groups.append(test)
    groups.append([(48.06,0),(48.12,0),(48.80,1),(48.84,1),(78.22,1),(78.26,1),(67.12,1),(34.86,1)])
    groups.append([(26.70,0),(40.06,1),(54.16,0),(60.00,1),(70.78,0),(76.32,0),(84.92,1),(93.60,0)])
    groups.append([(98.30,0),(104.54,1),(111.28,1),(120.36,0),(132.74,0),(145.58,0),(158.52,0),(177.52,1)])
    rows=[];width,height=480,280
    for group,examples in enumerate(groups):
        sheet=Image.new('RGB',(1000,4*326),(20,29,35));d=ImageDraw.Draw(sheet)
        for j,(sec,f) in enumerate(examples):
            i=np.argmin(abs(pts/12800-sec));raw=Image.fromarray(v.read(int(pts[i])))
            q=region[i,f];q=q[valid[i,f]&np.isfinite(q).all(1)]
            if visible[i,f] and len(q)>=4:
                lo,hi=q.min(0),q.max(0);center=(lo+hi)/2;span=max(45,(hi-lo)[0]*1.65,(hi-lo)[1]*2.3)
            else:
                center=uv[i,15+f]+[0,18];span=160
                if not np.isfinite(center).all():center=np.array([960,750]);span=600
            center[1]+=span*.085
            half=np.array([span,span*height/width])/2
            box=np.rint(np.r_[center-half,center+half]).astype(int)
            x=(j%2)*500+12;y=(j//2)*326+35
            pic=raw.crop(tuple(box)).resize((width,height),Image.Resampling.LANCZOS)
            sheet.paste(pic,(x,y));imgid=f'{group+1}-{j+1}';side=['左','右'][f]
            d.text((x,y-33),f'{imgid}   {sec:.3f} s　{side}脚附近　原片（无模型）',font=font)
            for t in range(0,101,10):
                xx=x+width*t//100;yy=y+height*t//100
                d.line((xx,y-4,xx,y-1),fill='white');d.text((xx-5,y-15),str(t),font=ImageFont.load_default())
                d.line((x-3,yy,x,yy),fill='white')
                if t%20==0:d.text((x+1,yy-5),str(t),font=ImageFont.load_default(),fill=(255,235,160),stroke_width=1,stroke_fill=(30,30,30))
            rows.append(dict(id=imgid,pts=int(pts[i]),seconds=sec,foot=f,box=box.tolist(),test=(group==2)))
        sheet.save(ROOT/f'raw_sheet_{group+1}.jpg',quality=98,subsampling=0)
    v.close();write(ROOT/'raw_cards.json',rows)
if __name__=='__main__':make()
