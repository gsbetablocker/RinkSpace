"""Produce source-clock mesh overlays and blind review strips from registered native geometry."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
import json,sys,subprocess
import av,cv2,numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from joint_evidence import WORK,PREVIOUS,PROGRAM,OBS,digest,write,protocol
from review_storage import after_movie, review_commit, file_lock, check_video, programme_scope
sys.path.insert(0,str(PREVIOUS))
from render_review import Model,paint,SourceVideo,meta,label,fit_tile
import whole_video as renderer

class MeasuredMesh:
    """Score each depth-tested frame while the original-clock review movie is rendered."""
    def __init__(self,model,vertices,valid):
        self.model=model;self.region=vertices;self.use=valid
        with np.load(WORK/'source_steel.npz') as z:self.steel=z['uv']
        with np.load(OBS/'person_foreground.npz') as z:
            self.fg=z['distance']<1e-4;self.active=z['active'];self.box=z['bounds']
    def reset(self,a,b):
        self.a=a;self.arc=np.full((b-a,2),np.nan,'f4');self.metal=self.arc.copy();self.iou=np.full(b-a,np.nan,'f4')
    def masks(self,indices):
        masks=self.model.masks(indices)
        for i,m in zip(indices,masks):
            for f in range(2):
                for target,points,ok,zone in [(self.arc,self.region[i,f],self.use[i,f],(m==2+f)|(m==4+f)),
                        (self.metal,self.steel[i,f],np.isfinite(self.steel[i,f]).all(1),m==4+f)]:
                    if ok.sum()<(8 if target is self.arc else 1):continue
                    curves,_=cv2.findContours(zone.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                    if curves:target[i-self.a,f]=np.median(cKDTree(np.concatenate(curves)[:,0]).query(points[ok])[0])
            if self.active[i]:
                x,y,r,b=self.box[i];fg=self.fg[i];roi=cv2.resize(np.uint8(m[y:b,x:r]>0),(96,96),interpolation=cv2.INTER_AREA)>0
                self.iou[i-self.a]=(roi&fg).sum()/max(1,(roi|fg).sum())
        return masks

def measured_segment(span):
    a,b=span;path=renderer.folder/f'{a:05}_{b:05}.mp4';metrics=path.with_suffix('.npz')
    renderer.model.reset(a,b)
    if path.exists() and not metrics.exists():path.replace(path.with_suffix('.previous.mp4'))
    name=renderer.segment(span)
    if not metrics.exists():np.savez_compressed(metrics,arc=renderer.model.arc,steel=renderer.model.metal,iou=renderer.model.iou)
    return name

def emit(stage,**data):
    with (WORK/'fit.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(stage=stage,**data))+'\n')

def bounds(points,scale,aspect,floor):
    low=np.nanmin(points,axis=-2);high=np.nanmax(points,axis=-2);c=(low+high)*.5;span=high-low
    h=np.maximum(np.maximum(span[...,0]/aspect,span[...,1]),floor)*scale
    half=np.stack((h*aspect,h),axis=-1)*.5
    return np.rint(np.concatenate((c-half,c+half),axis=-1)).astype(int)

def initialise(expected,mode='delivery'):
    base=WORK/mode;cv2.setNumThreads(1)
    if digest(base/'candidate.npz')!=expected:raise ValueError('Parameter mismatch')
    renderer.model=Model(base);pts=renderer.model.ref.p['pts'];renderer.pts=pts
    renderer.reader=SourceVideo(meta['source']['path'],(1,12800));renderer.log=emit
    with np.load(base/'result.npz') as z:
        assert str(z['transfer_parameter_sha256'])==expected
        uv=z['COCO_uv'];shoe=z['equipment_uv'];raw=z['source_uv_native'];mask=z['source_observation_objective_use']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        region=z['region'];visible=z['boundary_valid']&z['visible'][:,:,None]&(z['role']==1)[:,:,None]&np.isfinite(region).all(-1)
        footpix=np.where(visible[...,None],region,np.nan)
    renderer.model=MeasuredMesh(renderer.model,region,visible)
    renderer.body=bounds(np.concatenate((uv,np.where(mask[...,None],raw,np.nan),shoe.reshape(len(pts),-1,2),footpix.reshape(len(pts),-1,2)),1),1.27,620/417,100)
    renderer.foot=bounds(np.concatenate((shoe,footpix),2),1.65,307/202,20)
    renderer.header=Image.new('RGB',(1280,720),(21,29,36));label(renderer.header,(7,4),'原片',21);label(renderer.header,(647,4),'人体与鞋刀三维回投',21)
    for x,name in [(8,'左脚 · 原片'),(327,'左脚 · 回投'),(648,'右脚 · 原片'),(968,'右脚 · 回投')]:label(renderer.header,(x,468),name,18)
    from whole_camera_overlay import __file__ as depth_source
    renderer.folder=base/('video_'+expected[:12]+'_'+digest(depth_source)[:8]);renderer.folder.mkdir(exist_ok=True)
    theta=np.arange(16)*np.pi/8;renderer.dirs=np.column_stack((np.cos(theta),np.sin(theta)))

def movie(mode='delivery', *, prepare_segments=None, details=None):
    programme_scope().managed_output(WORK / mode)
    with file_lock(WORK / mode / ".review-render.lock"):
        if prepare_segments is not None:prepare_segments(mode)
        _movie(mode, details)


def _movie(mode, details):
    base=WORK/mode;candidate=digest(base/'candidate.npz');pts=np.arange(283136,2415105,256)
    spans=[(a,min(a+224,len(pts))) for a in range(0,len(pts),224)]
    with ProcessPoolExecutor(max_workers=3,initializer=initialise,initargs=(candidate,mode)) as pool:
        files=list(pool.map(measured_segment,spans))
    records=[]
    for file in files:
        with np.load(Path(file).with_suffix('.npz')) as part:
            records.append(dict(part))
    tag='' if mode=='delivery' else '_'+mode
    rasters=WORK/('whole_rasters'+tag+'.npz')
    if any(record.keys()!=records[0].keys() for record in records):
        raise ValueError('Inconsistent per-frame raster measurements across render segments')
    merged={k:np.concatenate([v[k] for v in records]) for k in records[0]}
    # Extended raster audits may have added measurements on the same fit.
    # A later basic render must preserve those columns after its chunks are gone.
    record_path=WORK/('whole_video'+tag+'.json')
    if record_path.is_file() and rasters.is_file() and json.loads(record_path.read_text('utf8'))['candidate']==candidate:
        with np.load(rasters) as prior:
            np.testing.assert_array_equal(prior['pts'],pts)
            for key in prior.files:
                if key!='pts' and key not in merged:merged[key]=prior[key]
    extents=[Path(file).with_suffix('.npy') for file in files]
    if all(file.is_file() for file in extents):
        merged['directional_extents']=np.concatenate([np.load(file) for file in extents])
    raster_pending=rasters.with_suffix('.pending.npz')
    np.savez_compressed(raster_pending,pts=pts,**merged)
    idx=Path(files[0]).parent/'index.txt';idx.write_text(''.join("file '"+Path(p).name+"'\n" for p in files),'ascii')
    path=base/'whole_programme_reprojection.mp4';tmp=path.with_suffix('.pending.mp4')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',idx.name,'-c','copy','-movflags','+faststart',str(tmp)],cwd=idx.parent,check=True)
    check_video(tmp,pts)
    with av.open(str(tmp)) as media:
        stream=media.streams.video[0]
        if (stream.width,stream.height)!=(1280,720) or len(media.streams.audio):
            raise ValueError('Unexpected joint review raster or audio')
    if digest(base/'candidate.npz')!=candidate:raise ValueError('Fitted parameter changed during rendering')
    clips={}
    pending_clips={}
    for name,a,b in [('3F',47.72,49.14),('3T',49.16,50.54),('2A',77.28,78.64),('3Lz',116.74,118.18)]:
        selected=pts[(pts>=round(a*12800))&(pts<=round(b*12800))];dst=base/(name+'_reprojection.mp4')
        pending_clip=dst.with_suffix('.pending.mp4')
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',f'{a-pts[0]/12800:.4f}','-i',str(tmp),'-frames:v',str(len(selected)),'-an','-c:v','libx264','-crf','15','-movflags','+faststart',str(pending_clip)],check=True)
        check_video(pending_clip,selected);clips[name]=[a,b,str(dst)]
        pending_clips[dst]=pending_clip
    receipt=dict(path=str(path),sha256=digest(tmp),candidate=candidate,exposures=len(pts),source_first_s=22.12,source_last_s=188.68,source_video=str(meta['source']['path']),clips=clips,
                 excerpt_sha256={dst.name:digest(file) for dst,file in pending_clips.items()})
    with review_commit(base):
        tmp.replace(path)
        raster_pending.replace(rasters)
        for dst,pending_clip in pending_clips.items():pending_clip.replace(dst)
        if details is not None:receipt['excerpt_sha256'].update(details(mode,receipt))
        write(record_path,receipt)
        emit('whole_movie_verified',frames=len(pts),path=str(path))
        sidecars=['.npz','.previous.mp4','.incomplete.mp4']
        if all(file.is_file() for file in extents):sidecars.append('.npy')
        after_movie(base, receipt, segments=files, sidecars=sidecars, indexes=('index.txt',))

def held_and_examples(mode='delivery'):
    target=WORK if mode=='delivery' else WORK/mode
    cfg=protocol();old=Model(PREVIOUS);blind=Model(WORK/('blind' if mode=='delivery' else 'named_blind'));new=Model(WORK/mode)
    raw=SourceVideo(meta['source']['path'],(1,12800));pts=new.ref.p['pts']
    with np.load(OBS/'body_track_source.npz') as z:xy=np.where(z['use'][...,None],z['uv'],np.nan)
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        feet=np.where((z['boundary_valid']&z['visible'][:,:,None])[...,None],z['region'],np.nan)
    foot=feet.reshape(len(pts),-1,2)
    path=target/'held_original_predictions.mp4';out=av.open(str(path),'w',options={'movflags':'+faststart'});st=out.add_stream('libx264',rate=50)
    st.width=1320;st.height=750;st.pix_fmt='yuv420p';st.options={'crf':'16','preset':'veryfast'}
    n=0
    examples=[48.08,48.10,48.14,48.18,48.72,48.76,48.78,48.82]
    atlas=Image.new('RGB',(1140,len(examples)*144),(20,29,36))
    for t in examples:
        i=int(np.searchsorted(pts,round(t*12800)));im=raw.read(int(pts[i]));m=new.masks([i])[0];before=old.masks([i])[0]
        box=next(r['foot_crop'] for r in meta['clips']['3F']['source_frames'] if r['pts']==pts[i])
        row=examples.index(t)*144
        for col,(name,item) in enumerate([('原片',im),('上一版',paint(im,before)),('本次回投',paint(im,m))]):
            label(atlas,(col*380+4,row),f'{t:.3f} s  {name}',15)
            atlas.paste(fit_tile(Image.fromarray(item),box,(376,120)),(col*380+2,row+23))
    atlas.save(target/'3F_examples.png')
    for a,b in sorted(cfg['test_s']):
        ii=np.where((pts>=round(a*12800))&(pts<=round(b*12800)))[0]
        for k in range(0,len(ii),5):
            ids=ii[k:k+5]
            for i,pred,full in zip(ids,blind.masks(ids),new.masks(ids)):
                im=raw.read(int(pts[i]));mask=full>=2;yy,xx=np.where(mask);model_foot=np.stack([xx,yy],1)
                body_box=bounds(np.vstack((xy[i],foot[i],model_foot)),1.27,435/390,100)
                foot_box=bounds(np.vstack((foot[i],model_foot)),1.5,435/240,25)
                page=Image.new('RGB',(1320,750),(20,29,36));label(page,(8,4),f'原片 {pts[i]/12800:.3f} 秒     连续预留段 {a:.2f}–{b:.2f} 秒',24)
                for col,(name,item) in enumerate([('原片',im),('遮住原片后的预测',paint(im,pred)),('恢复观测后的重建',paint(im,full))]):
                    label(page,(col*440+6,45),name,21);pict=Image.fromarray(item)
                    page.paste(fit_tile(pict,body_box,(435,390)),(col*440+2,80))
                    page.paste(fit_tile(pict,foot_box,(435,240)),(col*440+2,484))
                frame=av.VideoFrame.from_ndarray(np.asarray(page),format='rgb24');frame.pts=n;frame.time_base=Fraction(1,50);n+=1
                for pack in st.encode(frame):out.mux(pack)
    for pack in st.encode():out.mux(pack)
    out.close();raw.close();check_video(path,np.arange(n)*256);emit('blind_movie_verified',frames=n,path=str(path))

def nine(mode='delivery'):
    target=WORK if mode=='delivery' else WORK/mode;tag='' if mode=='delivery' else '_'+mode
    model=Model(WORK/mode);raw=SourceVideo(meta['source']['path'],(1,12800))
    with np.load(WORK/('whole_rasters'+tag+'.npz')) as z:arc=z['arc'];pts=z['pts']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids'];region=np.where((z['visible']&(z['role']==1))[:,:,None,None],z['region'],np.nan)
    with np.load(OBS/'body_track_source.npz') as z:body=np.where(z['use'][...,None],z['uv'],np.nan)
    page=Image.new('RGB',(1452,1050),(20,29,36));ids=[]
    for j,shot in enumerate(np.unique(shots)):
        score=np.where(np.isfinite(arc),arc,-np.inf).max(1);on=(shots==shot)&np.isfinite(score)
        i=np.flatnonzero(on)[np.abs(score[on]-np.percentile(score[on],95)).argmin()];ids.append(i)
        frame=raw.read(int(pts[i]));mask=model.masks([i])[0];overlay=paint(frame,mask)
        bb=bounds(np.vstack((body[i],region[i].reshape(-1,2))),1.12,1.0,70)
        yy,xx=np.where(mask>=2);fb=bounds(np.vstack((region[i].reshape(-1,2),np.stack((xx,yy),1))),1.3,2.25,25)
        x=j%3*484;y=j//3*350
        label(page,(x+3,y+2),f'{shot.upper()}  {pts[i]/12800:.3f} s　原片 / 回投　{score[i]:.1f} px',15)
        for k,item in enumerate((frame,overlay)):
            im=Image.fromarray(item);page.paste(fit_tile(im,bb,(240,218)),(x+242*k,y+23))
            page.paste(fit_tile(im,fb,(240,105)),(x+242*k,y+242))
    raw.close();page.save(target/'programme_nine.jpg',quality=95,subsampling=0)
    emit('nine_source_checks',source_seconds=(pts[ids]/12800).tolist())

def review_post_programme():
    # Look for an independent broadcast replay only after freezing the reconstruction.
    if not (WORK/'freeze.json').exists():raise ValueError('Freeze model before inspecting replay footage')
    reader=SourceVideo(meta['source']['path'],(1,12800));times=list(np.arange(194.,319.,4))
    page=Image.new('RGB',(1024,((len(times)+3)//4)*167),(20,29,36))
    for j,sec in enumerate(times):
        x=j%4*256;y=j//4*167;raw=reader.read(round(sec*12800))
        page.paste(Image.fromarray(raw).resize((256,144)),(x,y+21));label(page,(x+4,y),f'{sec:.2f} s',15)
    reader.close();page.save(WORK/'post_programme_review.jpg',quality=90)

def residuals():
    with np.load(WORK/'delivery_whole.npz') as z:errors=z['joint_error'][:,15:];pts=z['pts'];assoc=z['source_associated_ankles']
    with np.load(OBS/'body_track_source.npz') as z:order=z['model_joint_ids'].argsort(1);rawpoint=np.take_along_axis(z['uv'],order[:,:,None],1)
    with np.load(WORK/'delivery/result.npz') as z:uv=z['COCO_uv']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:visible=z['visible']&(z['role']==1);shots=z['shot_ids'];region=z['region']
    allrows=[dict(s=float(pts[i]/12800),side=['左','右'][f],shot=str(shots[i]),detector=float(errors[i,f]),associated=float(assoc[i,f]),
        shoe_boundary_observed=bool(visible[i,f])) for i,f in zip(*np.where(errors>50)) if np.isfinite(assoc[i,f])]
    order=sorted(allrows,key=lambda v:-v['detector']);examples=[]
    for row in order:
        if all(abs(v['s']-row['s'])>.3 for v in examples):examples.append(row)
        if len(examples)==8:break
    model=Model(WORK/'delivery');reader=SourceVideo(meta['source']['path'],(1,12800))
    page=Image.new('RGB',(1240,4*325),(20,29,36))
    for j,row in enumerate(examples):
        i=np.abs(pts/12800-row['s']).argmin();f=0 if row['side']=='左' else 1
        im=reader.read(int(pts[i]));m=model.masks([i])[0];p=paint(im,m)
        if np.isfinite(rawpoint[i,15+f]).all():cv2.drawMarker(p,tuple(rawpoint[i,15+f].astype(int)),(255,225,35),cv2.MARKER_TILTED_CROSS,16,2)
        yb,xb=np.where(m>=2);v=np.vstack([rawpoint[i,15+f],uv[i,15+f],np.stack((xb,yb),1),region[i,f]])
        box=bounds(v,1.18,307/270,55);x=(j%2)*620;y=(j//2)*325
        label(page,(x+2,y+1),f"{row['s']:.3f} s  {row['side']}踝　原片 / 网格和原检测黄叉　{row['detector']:.0f} px",15)
        for col,item in enumerate([im,p]):page.paste(fit_tile(Image.fromarray(item),box,(306,280)),(x+col*310,y+27))
    reader.close();page.save(WORK/'ankle_outliers.jpg',quality=95,subsampling=0)
    write(WORK/'ankle_disagreements.json',dict(criterion='raw detector/model distance above 50 native pixels; these are conflicts, not labelled model errors',count=len(allrows),examples=examples,all=allrows))
if __name__=='__main__':
    if sys.argv[1]=='movie':movie(sys.argv[2] if len(sys.argv)>2 else 'delivery')
    elif sys.argv[1]=='held':held_and_examples(sys.argv[2] if len(sys.argv)>2 else 'delivery')
    elif sys.argv[1]=='nine':nine(sys.argv[2] if len(sys.argv)>2 else 'delivery')
    elif sys.argv[1]=='post':review_post_programme()
    elif sys.argv[1]=='residuals':residuals()
    else:raise ValueError('Expected movie, held or nine')
