"""Measure the revised mesh on the same native RGB footprints on both sides of all camera edits."""
import sys
import numpy as np,cv2
from scipy.spatial import cKDTree
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from joint_review import Model,meta,SourceVideo,paint,fit_tile
from joint_validation import stat
from PIL import Image,ImageDraw,ImageFont

def distance(mask,f,points):
    curves,_=cv2.findContours(((mask==2+f)|(mask==4+f)).astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if len(points)<8 or not curves:return None
    return float(np.percentile(cKDTree(np.concatenate(curves)[:,0]).query(points)[0],90))

def run(name='reviewed_motion'):
    names=['programme_motion',name];models=[Model(WORK/n) for n in names]
    with np.load(ROOT/'original_boot_envelopes.npz') as z:pts=z['pts'];q=z['contour'];valid=z['usable_points']
    with np.load(ROOT/'programme_motion_source_sides.npz') as z:sides=z['assigned'];kind=z['role']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    cuts=np.flatnonzero(shots[:-1]!=shots[1:]);near=np.zeros(len(pts),bool)
    for i in cuts:near[max(0,i-4):i+6]=True
    selected=near|(kind=='physical side inferred from distinct opposite ankle').any(1)
    rows=[];source=SourceVideo(meta['source']['path'],(1,12800))
    examples=[47.24,58.,74.10,74.12,74.14,84.08,132.7,173.08];sel=sorted(set(np.flatnonzero(selected))|{round((t-22.12)*50) for t in examples})
    iw,ih=292,144;page=Image.new('RGB',(iw*3,len(examples)*(ih+25)),(20,30,36));dr=ImageDraw.Draw(page);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for a in range(0,len(sel),6):
        ii=sel[a:a+6];bb=[m.masks(ii) for m in models]
        for k,i in enumerate(ii):
            used=[];masks=[b[k] for b in bb]
            for donor,f in enumerate(sides[i]):
                if f<0:continue
                xy=q[i,donor,valid[i,donor]];used.extend(xy)
                ds=[distance(m,int(f),xy) for m in masks]
                rows.append(dict(t=pts[i]/12800,physical_side=int(f),source_prompt=donor,edit=bool(near[i]),kind=str(kind[i,donor]),
                    original_prompt_px=distance(masks[0],donor,xy),previous_px=ds[0],current_px=ds[1]))
            t=pts[i]/12800
            if t not in examples:continue
            raw=source.read(int(pts[i]));j=examples.index(t)
            area=np.asarray(used)
            if not len(area):continue
            lo,hi=np.min(area,axis=0),np.max(area,axis=0);c=(lo+hi)*.5;w=max(110.,(hi-lo)[0]*1.36,(hi-lo)[1]*2.8);box=np.r_[c-[.5*w,.26*w],c+[.5*w,.26*w]].astype(int)
            for col,(label,pic) in enumerate([('原片',raw),('修正前',paint(raw,masks[0])),('修正后',paint(raw,masks[1]))]):
                x,y=col*iw,j*(ih+25)
                dr.text((x+2,y+1),f'{t:.3f} 秒　{label}',font=font)
                page.paste(fit_tile(Image.fromarray(pic),box,(iw-3,ih)),(x,y+23))
    source.close();page.save(ROOT/(name+'_edits.jpg'),quality=95,subsampling=0)
    def summary(rows,k):return stat([r[k] for r in rows if r[k] is not None])
    cut=[r for r in rows if r['edit']]
    alias=[r for r in rows if r['kind']=='physical side inferred from distinct opposite ankle']
    result=dict(candidates=[digest(WORK/n/'candidate.npz') for n in names],source_identity=digest(ROOT/'programme_motion_source_sides.npz'),rows=rows,
        edit_regions={k:summary(cut,k) for k in ('previous_px','current_px')},reassociated={k:summary(alias,k) for k in ('original_prompt_px','previous_px','current_px')})
    write(ROOT/(name+'_edit_proof.json'),result);print(result['edit_regions'],result['reassociated'],flush=True)
if __name__=='__main__':run(*sys.argv[1:2])
