"""Original, original material selections, and native emitted mesh in identical source crops."""
import sys,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from runner_image_review import ROOT,WORK,read_json
from joint_review import Model,paint,SourceVideo,meta,fit_tile

def run(name):
    model=Model(WORK/name);pts=model.ref.p['pts'];reader=SourceVideo(meta['source']['path'],(1,12800))
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        contour=z['contour'];use=z['usable_points'];source=z['weight'].max(2)>0
    frame={r['pts']:r for r in meta['clips']['3F']['source_frames']}
    marks={r['pts']:r for r in read_json(ROOT/'source_marks.json')}
    confirm={r['pts']:r for r in read_json(ROOT/(name+'_confirm_readings.json'))['rows']}
    chosen=[(48.14,0),(48.18,1),(48.72,1),(48.78,1),(57.94,0),(160.68,0)]
    iw,ih=280,138
    page=Image.new('RGB',(iw*3,len(chosen)*(ih+26)),(20,29,34));dr=ImageDraw.Draw(page);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for j,(t,f) in enumerate(chosen):
        k=round(t*12800);i=np.searchsorted(pts,k);raw=reader.read(k);observed=raw.copy();mask=model.masks([i])[0]
        for foot in range(2):
            if not source[i,foot]:continue
            q=contour[i,foot];valid=use[i,foot]
            for l in range(len(q)):
                m=(l+1)%len(q)
                if valid[l] and valid[m]:cv2.line(observed,tuple(q[l].astype(int)),tuple(q[m].astype(int)),(63,209,207),1,cv2.LINE_AA)
        mr=marks.get(k) or confirm.get(k)
        if mr is not None and mr.get('kind','steel')=='steel':
            cv2.polylines(observed,[np.rint(mr['source_uv']).astype('i4')],False,(255,220,76),1,cv2.LINE_AA)
        if k in frame:box=frame[k]['foot_crop']
        elif k in confirm:box=confirm[k]['box']
        else:
            q=contour[i,f];q=q[np.isfinite(q).all(1)]
            if not len(q):
                y,x=np.where((mask==2+f)|(mask==4+f));q=np.stack([x,y],1)
            lo=q.min(0);hi=q.max(0);c=(lo+hi)*.5;w=max(75.,(hi-lo)[0]*1.6,(hi-lo)[1]*2.2);box=np.r_[c-[.5*w,.27*w],c+[.5*w,.27*w]].astype(int)
        for col,(title,pic) in enumerate([('原片',raw),('原片鞋廓与可辨钢段',observed),('人体、鞋与刀三维回投',paint(raw,mask))]):
            x=col*iw;y=j*(ih+26);dr.text((x+4,y+1),f'{t:.3f} 秒　{title}',font=font)
            page.paste(fit_tile(Image.fromarray(pic),box,(iw-4,ih)),(x+2,y+25))
    reader.close();page.save(ROOT/(name+'_evidence.jpg'),quality=95,subsampling=0)
if __name__=='__main__':run(sys.argv[1])
