"""Verify the actual exposed lower edge at fixed source-only readings against the native mesh."""
import sys, numpy as np, cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
from runner_image_review import ROOT,WORK,OLD,read_json,write,digest
from joint_review import Model,SourceVideo,paint,fit_tile
from joint_validation import stat

def review(mode,all_marks=True):
    rows=read_json(ROOT/'source_marks.json')
    reader=SourceVideo(read_json(ROOT/'image_method.json')['source'],(1,12800))
    models=[Model(OLD),Model(WORK/mode)]
    pts=models[0].ref.p['pts'];results=[]
    width,height=345,188;font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    full=Image.new('RGB',(width*4+20,len(rows)*(height+34)),(20,30,36));draw=ImageDraw.Draw(full)
    for j,row in enumerate(rows):
        i=int(np.searchsorted(pts,row['pts']));im=reader.read(row['pts']);f=row['foot'];box=np.array(row['box'])
        source=np.array(row['source_uv'])
        tangent=np.gradient(source,axis=0);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True).clip(.01)
        normal=tangent[:,::-1]*[-1,1]
        masks=[m.masks([i])[0] for m in models]
        images=[im,im.copy()];errors=[]
        # Use the exterior side away from the boot across this short observed steel strip.
        for m in masks:
            images.append(paint(im,m))
            y,x=np.where(m==2+f);boot=np.array([x.mean(),y.mean()]) if len(x) else source.mean(0)-[0,30]
            outward=np.where(((source-boot)*normal).sum(1,keepdims=True)>=0,normal,-normal)
            path,_=cv2.findContours((m==4+f).astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            if path:
                curve=np.concatenate(path)[:,0];delta=curve[None]-source[:,None]
                ax=(delta*tangent[:,None]).sum(2);v=(delta*outward[:,None]).sum(2)
                arr=np.max(np.where(abs(ax)<=1.2,v,-np.inf),axis=1)
                signed=[float(x) if np.isfinite(x) else None for x in arr]
                distances=cKDTree(curve).query(source)[0]
            else:signed=[None]*len(source);distances=np.full(len(source),np.nan)
            errors.append(dict(outside_normal_px=signed,nearest_metal_px=[round(float(x),2) if np.isfinite(x) else None for x in distances]))
        for c,pic in enumerate(images):
            x=c*(width+5);y=j*(height+34);draw.text((x+2,y),f"{row['seconds']:.3f} s   "+['原片','原片钢刃读线','此前模型','本次三维回投'][c],font=font)
            tile=Image.fromarray(pic).crop(tuple(box)).resize((width,height),Image.Resampling.LANCZOS)
            if c==1:
                d=ImageDraw.Draw(tile);p=(source-box[:2])/(box[2:]-box[:2])*[width,height]
                d.line(list(map(tuple,p)),fill=(3,240,209),width=2)
            full.paste(tile,(x,y+25))
        results.append(dict(**row,old=errors[0],new=errors[1]))
    full.save(ROOT/(mode+'_source_mesh.jpg'),quality=96,subsampling=0)
    reader.close()
    summary={}
    all_development=mode.startswith(('material_','skating_','whole_skates','rigid_edges','reviewed_skates','visible_motion','optical_skates','contact_skates','seated_skates','mounted_final','programme_motion','reviewed_motion','skater_motion'))
    for row in results:
        if all_development:row.update(role='Development material for direction and visible edge fitting; not independent')
    for tag,keep in [('all',results),('formerly_reserved' if all_development else 'test',[r for r in results if r['test']]),('development',results if all_development else [r for r in results if not r['test']])]:
        summary[tag]={}
        for name in ['old','new']:
            s=[p for r in keep for p in r[name]['outside_normal_px'] if p is not None]
            summary[tag][name]=dict(error=stat(abs(np.array(s))),coverage=[len(s),sum(len(r['source_uv']) for r in keep)])
    write(ROOT/(mode+'_source_mesh.json'),dict(candidate=digest(WORK/mode/'candidate.npz'),summaries=summary,rows=results));print(summary,flush=True)
if __name__=='__main__':review(sys.argv[1])
