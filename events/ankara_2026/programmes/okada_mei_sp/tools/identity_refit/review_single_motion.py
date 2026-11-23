"""Render every source exposure with SMPL-X and skate nodes directly on the broadcast."""
import argparse
import copy
import json
from zipfile import BadZipFile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
from scipy.spatial import cKDTree
from query_single_motion import ProgrammeMotion
from runner_image_review import ROOT, WORK, OBS, read_json, write, digest
from joint_review import Model, SourceVideo, paint, check_video, meta
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.review_delivery import render_body_review
from review_storage import programme_scope, native_history, file_lock


def start_worker(folder):
    global motion, renderer, reader, directory, points, usable, steel, shot, pts, physical, foreground
    cv2.setNumThreads(1)
    motion=ProgrammeMotion(folder)
    directory=folder/('native_nodes_'+digest(folder/'candidate.npz')[:12]+'_'+digest(Path(__file__))[:8])
    renderer=Model.__new__(Model)
    renderer.ref=motion.ref;renderer.cam=motion.camera;renderer.raster=None
    renderer.ref._render_body_surface=copy.copy(motion.ref.binding.surface)
    renderer.ref._render_body_surface._sample_double_cache=None
    reader=SourceVideo(meta['source']['path'],(1,12800))
    pts=motion.pts
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        points=z['contour'];usable=z['usable_points']
        np.testing.assert_array_equal(z['pts'],pts)
    with np.load(ROOT/'skater_motion_source_sides.npz') as z:
        physical=z['assigned']
    with np.load(WORK/'source_steel.npz') as z:
        steel=z['uv']
    with np.load(OBS/'person_foreground.npz') as z:
        foreground=(z['bounds'],z['active'],z['distance']<1.e-4)
    shot=motion.camera.shot_ids


@lru_cache(maxsize=1)
def source_clock_prefix():
    tile=Image.new('RGB',(52,32),(18,24,29))
    ImageDraw.Draw(tile).text((1,1),'原片',font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22),fill='white')
    return np.asarray(tile)


def draw_source_clock(image,source_pts,time_base):
    num,den=map(int,time_base)
    millis=(int(source_pts)*num*1000+den//2)//den
    minutes,rest=divmod(millis,60000)
    seconds,ms=divmod(rest,1000)
    label=f'{minutes:02}:{seconds:02}.{ms:03}'
    x,y=28,image.shape[0]-58
    cv2.rectangle(image,(x,y),(x+210,y+36),(18,24,29),-1)
    image[y+2:y+34,x+6:x+58]=source_clock_prefix()
    cv2.putText(image,label,(x+65,y+26),cv2.FONT_HERSHEY_SIMPLEX,.80,(255,255,255),2,cv2.LINE_AA)
    return image


def draw_skeleton(raw, mask, xyz, frame_index):
    image=paint(raw,mask)
    pr,_=row_project(motion.camera,frame_index,xyz)
    if not np.isfinite(pr).all():
        raise FloatingPointError('Non-finite native landmark projection')
    uv=np.rint(pr[:,:2]).astype(int)
    dark=(21,28,33)
    body=(48,233,186);left=(255,172,31);right=(80,176,255)
    parent=motion.ref.body.parents
    for j in range(1,55):
        a,b=tuple(uv[parent[j]]),tuple(uv[j])
        cv2.line(image,a,b,dark,2,cv2.LINE_AA)
        cv2.line(image,a,b,body,1,cv2.LINE_AA)
    for j,p in enumerate(uv[:55]):
        r=3 if j<22 else 2
        cv2.circle(image,tuple(p),r,dark,-1,cv2.LINE_AA)
        cv2.circle(image,tuple(p),r-1,body,-1,cv2.LINE_AA)
    ends=uv[55:67].reshape(2,6,2)
    runners=uv[67:].reshape(2,-1,2)
    hidden=[]
    for f,color in enumerate((left,right)):
        vertices=np.vstack([ends[f],runners[f]])
        x,y=np.maximum(vertices.min(0)-6,[0,0]);r,b=np.minimum(vertices.max(0)+7,[image.shape[1],image.shape[0]])
        if r<=x or b<=y:continue
        zone=mask[y:b,x:r];target=image[y:b,x:r]
        own_steel=zone==4+f
        own=(zone==2+f)|own_steel
        pad=np.ones((3,3),'u1')
        # The nearest rasterized material owns the pixel. A runner behind the
        # other shin cannot be painted over it by an unconditional polyline.
        steel_visible=cv2.dilate(own_steel.astype('u1'),pad).astype(bool)&((zone==0)|own_steel)
        material_visible=cv2.dilate(own.astype('u1'),pad).astype(bool)&((zone==0)|own)
        line=target.copy()
        cv2.polylines(line,[runners[f]-[x,y]],False,dark,3,cv2.LINE_AA)
        cv2.polylines(line,[runners[f]-[x,y]],False,color,1,cv2.LINE_AA)
        target[steel_visible]=line[steel_visible]
        for j,point in enumerate(ends[f]-[x,y]):
            u,v=point
            visible=material_visible if j<3 else steel_visible
            if not (0<=v<visible.shape[0] and 0<=u<visible.shape[1]):continue
            if not visible[v,u]:
                hidden.append((tuple(ends[f,j]),color))
                continue
            dots=target.copy()
            cv2.circle(dots,tuple(point),4,dark,-1,cv2.LINE_AA)
            cv2.circle(dots,tuple(point),2,color,-1,cv2.LINE_AA)
            target[material_visible]=dots[material_visible]
    # A broken ring locates an inferred joint behind the front surface.
    # Steel and leather strokes still follow the depth-tested visible pixels.
    for point,color in hidden:
        for a,b in ((20,135),(200,315)):
            cv2.ellipse(image,point,(4,4),0,a,b,dark,2,cv2.LINE_AA)
            cv2.ellipse(image,point,(4,4),0,a,b,color,1,cv2.LINE_AA)
    return draw_source_clock(image,pts[frame_index],motion.ref.p['time_base'])


def contour(mask):
    paths,_=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return cKDTree(np.concatenate(paths)[:,0]) if paths else None


def source_residual(i,mask):
    obs=np.full((2,2),np.nan);miss=np.zeros((2,2),dtype=int)
    for donor,f in enumerate(physical[i]):
        if f<0:continue
        xy=points[i,donor,usable[i,donor]]
        if len(xy)<8:continue
        tree=contour((mask==2+f)|(mask==4+f))
        if tree is None:miss[0,f]=len(xy)
        else:obs[0,f]=np.percentile(tree.query(xy)[0],90)
    for f in (0,1):
        xy=steel[i,f];xy=xy[np.isfinite(xy).all(1)]
        if not len(xy):continue
        tree=contour(mask==4+f)
        if tree is None:miss[1,f]=len(xy)
        else:obs[1,f]=np.percentile(tree.query(xy)[0],90)
    bounds,active,fg=foreground;iou=np.nan
    if active[i]:
        x,y,r,v=bounds[i]
        target=cv2.resize(fg[i].astype('u1'),(r-x,v-y),interpolation=cv2.INTER_NEAREST).astype(bool)
        area=mask>0
        common=(area[y:v,x:r]&target).sum()
        iou=common/max(1,int(area.sum()+target.sum()-common))
    return obs,miss,iou


def segment(span):
    a,b=span
    path=directory/f'{a:05d}_{b:05d}.mp4'
    proof=path.with_suffix('.npz')
    if path.exists() and proof.exists():
        try:
            with np.load(proof) as saved:
                np.testing.assert_array_equal(saved['pts'], pts[a:b])
                for field in ('boot','steel','missed_boot','missed_steel','body_iou'):
                    if len(saved[field]) != b-a:raise ValueError('Incomplete raster measurements')
            check_video(path,pts[a:b])
        except (AssertionError, OSError, ValueError, KeyError, BadZipFile, EOFError):
            pass  # Rerender only the damaged interval.
        else:
            return str(path)
    temp=path.with_suffix('.part.mp4')
    boot=np.full((b-a,2),np.nan);rail=boot.copy()
    missed_boot=np.zeros_like(boot);missed_steel=np.zeros_like(boot)
    iou=np.full(b-a,np.nan)
    with av.open(str(temp),'w') as out:
        stream=out.add_stream('libx264',rate=50)
        stream.width=1920;stream.height=1080;stream.pix_fmt='yuv420p'
        stream.options={'crf':'17','preset':'veryfast','threads':'2'}
        for i0 in range(a,b,4):
            ii=np.arange(i0,min(i0+4,b))
            times=motion.ref.times[ii,None]+motion.start+motion.camera.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
            body,nodes,line=motion.nodes(times.ravel())
            xyz=np.concatenate([body,nodes.reshape(times.size,-1,3),line.reshape(times.size,-1,3)],1).reshape(len(ii),5,-1,3)
            masks=renderer.masks(ii)
            for i,mask,world in zip(ii,masks,xyz):
                raw=reader.read(int(pts[i]))
                image=draw_skeleton(raw,mask,world,i)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='rgb24')):
                    out.mux(packet)
                k=i-a
                obs,miss,iou[k]=source_residual(i,mask)
                boot[k],rail[k]=obs
                missed_boot[k],missed_steel[k]=miss
                if i in [round((stamp-22.12)*50) for stamp in (47.24,144.98,160.68,161.08,187.50)]:
                    cv2.imencode('.jpg',cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])[1].tofile(str(directory.parent/f'nodes_{pts[i]}.jpg'))
        for packet in stream.encode():
            out.mux(packet)
    pending_proof=proof.with_suffix('.npz.incomplete')
    with pending_proof.open('wb') as stream:
        np.savez_compressed(stream,pts=pts[a:b],boot=boot,steel=rail,missed_boot=missed_boot,missed_steel=missed_steel,body_iou=iou)
    temp.replace(path)
    pending_proof.replace(proof)
    return str(path)


def render(folder,workers):
    folder = folder.resolve()
    programme_scope().managed_output(folder)
    with file_lock(folder / ".review-render.lock"):
        _render(folder, workers)


def _render(folder,workers):
    key=digest(folder/'candidate.npz')
    (folder / ('native_nodes_'+key[:12]+'_'+digest(Path(__file__))[:8])).mkdir(exist_ok=True)
    with np.load(folder/'modes.npz') as z:
        stamps=z['pts']
    spans=[(i,min(i+144,len(stamps))) for i in range(0,len(stamps),144)]
    with ProcessPoolExecutor(max_workers=workers,initializer=start_worker,initargs=(folder,)) as pool:
        files=[]
        for i,file in enumerate(pool.map(segment,spans)):
            files.append(Path(file))
            print('native video',i+1,len(spans),flush=True)
    merged={}
    for f in files:
        with np.load(f.with_suffix('.npz')) as z:
            for k in z:
                merged.setdefault(k,[]).append(z[k])
    merged={k:np.concatenate(v) for k,v in merged.items()}
    np.testing.assert_array_equal(merged['pts'],stamps)
    dst=folder/'native_nodes.mp4'
    pixel_file=folder/'pixel_errors.npz'
    pending=pixel_file.with_suffix('.pending.npz')
    np.savez_compressed(pending,model_sha256=key,**merged)
    def evidence(review):
        pending.replace(pixel_file)
        receipt=dict(path=str(dst),model_sha256=key,video_sha256=review.sha256,source_pts=stamps[[0,-1]].tolist(),
              frames=len(stamps),nodes_per_exposure=dict(body=55,left_shoe=6,right_shoe=6),
              shoe_visibility='双鞋十二个节点全部按行时刻回投。实心点为可见材料，断开的细圈标记被挡住的推断节点。鞋廓和刀线按深度遮挡绘制。',
              timestamp='原片 mm:ss.mmm, rounded from each source PTS and its rational time base',
              audio='source segment',raster=[1920,1080],source_video=str(meta['source']['path']))
        write(folder/'video.json',receipt)

    render_body_review(programme_scope(), dst, files, source_video=meta['source']['path'], pts=stamps,
                       time_base=(1,12800), raster=(1920,1080), parameter=folder/'candidate.npz',
                       parameter_sha256=key, family=dst.name, source_audio=True, frame_duration_pts=256,
                       evidence=evidence, history=native_history, sidecars=('.npz',))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model',type=Path)
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    render(args.model or ProgrammeMotion().folder,args.workers)
