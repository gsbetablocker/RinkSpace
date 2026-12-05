"""Native single-frame replay, including the posed mesh, body and skate joints and original clock."""
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .action_clip_input import _official_frames,_sha256
from .body_prior import SMPLX_MODEL
from .body_review_overlay import MaterialRaster,draw_native_overlay
from .programme_seed import log
from .programme_skate_assembly import deform_ankle_local, upper_motion_fields
from .programme_subject_evidence import filmed_limb_masks,load as load_subject_evidence
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices
from .programme_world_player import equipment
from .rebuild_exposure_body import moving_projection


class Outline:
    def __init__(self,faces):
        import moderngl
        self.ctx=moderngl.create_standalone_context()
        self.fbo=self.ctx.simple_framebuffer((1920,1080),components=1,dtype='f1')
        self.program=self.ctx.program(vertex_shader="""#version 330
in vec2 position;
void main(){gl_Position=vec4(position.x/960.-1.,position.y/540.-1.,0.,1.);}
""",fragment_shader="""#version 330
out vec4 color;
void main(){color=vec4(1.);}
""")
        self.vbo=self.ctx.buffer(reserve=10475*8)
        idx=self.ctx.buffer(faces.astype('i4').tobytes())
        self.vao=self.ctx.vertex_array(self.program,[(self.vbo,'2f','position')],idx)
        self.fbo.use()
    def draw(self,uv):
        self.vbo.write(np.ascontiguousarray(uv,np.float32).tobytes())
        self.fbo.clear()
        self.vao.render()
        return np.frombuffer(self.fbo.read(components=1,alignment=1),np.uint8).reshape(1080,1920)


def camera_nodes(camera):
    groups=[]
    for offset in (-.5,0,.5):
        out={key:np.empty_like(v) for key,v in camera.midpoint.items()}
        for name,sub in camera.cameras.items():
            ix=camera.shot_ids==name;p=sub.p
            val=sub.core.evaluate_motion_camera(p['rig'],p['controls'],float(p['first_control_time']),float(p['control_dt']),
                                               p['motion_times']+offset*p['rig'][37])
            if val['status'].any():raise ValueError('Source readout outside camera domain')
            for key in out:out[key][ix]=val[key]
        groups.append(out)
    return groups


def optical(points,pose,ids,scale,*,with_depth=False):
    camera=np.einsum('nij,nvj->nvi',pose['rotation'][ids],points/scale-pose['centre'][ids,None])
    x,y=(camera[:,:,:2]/camera[:,:,2:]).transpose(2,0,1)
    r=x*x+y*y
    k1,k2,p1,p2,fx,fy,cx,cy=[pose[k][ids,None] for k in ('k1','k2','p1','p2','fx','fy','cx','cy')]
    rat=1+r*(k1+r*k2)
    u=fx*(x*rat+2*p1*x*y+p2*(r+2*x*x))+cx
    v=fy*(y*rat+p1*(r+2*y*y)+2*p2*x*y)+cy
    return np.stack((u,v,camera[:,:,2]) if with_depth else (u,v),axis=-1)


def project_material(camera,model,frames,points):
    """Project moving material at its sensor row with the original three camera samples."""
    t=model.times[frames];scale=camera.info['metres_per_scene_unit'];shutter=camera.readout_times(frames)
    samples=[]
    for offset,pose in zip((-.5,0,.5),camera_nodes(camera)):
        # At the first and last exposure the fitted trajectory ends inside the
        # sensor readout. Use the same endpoint pose as the full-film renderer.
        xyz=points(model(np.clip(t+offset*shutter,model.times[0],model.times[-1])))
        uv=optical(xyz,pose,frames,scale)
        depth=np.einsum('nj,nvj->nv',pose['rotation'][frames,2],xyz-scale*pose['centre'][frames,None])
        samples.append(np.dstack((uv,depth)))
    a,m,b=samples;pixel=m.copy()
    for _ in range(3):
        row=(2*pixel[:,:,1:2]/1079-1).clip(-1,1)
        pixel=m+.5*row*(b-a)+.5*row**2*(b+a-2*m)
    return pixel


def dashed(bgr,start,end,color):
    delta=np.asarray(end)-start;length=np.linalg.norm(delta)
    if length<1:return
    for pos in np.arange(0,length,8):
        a=np.rint(start+delta*(pos/length)).astype(int)
        b=np.rint(start+delta*(min(pos+4,length)/length)).astype(int)
        cv2.line(bgr,a,b,color,1,cv2.LINE_AA)


def draw_boot(bgr,boot,nodes,local,color,covered):
    if covered:
        hull=cv2.convexHull(boot,returnPoints=False).ravel()
        limit=local[0,1]+.34*(local[4,1]-local[0,1])
        for a,b in zip(hull,np.roll(hull,-1)):
            if local[a,1]>local[b,1]:a,b=b,a
            u,v=boot[[a,b]];low,high=local[[a,b],1]
            if low>limit:dashed(bgr,u,v,color)
            elif high<=limit:cv2.line(bgr,u,v,color,1,cv2.LINE_AA)
            else:
                between=np.rint(u+(v-u)*((limit-low)/(high-low))).astype(int)
                cv2.line(bgr,u,between,color,1,cv2.LINE_AA);dashed(bgr,between,v,color)
        dashed(bgr,nodes[0],nodes[1],color);dashed(bgr,nodes[0],nodes[2],color)
        chains=([1,2],[2,3],[1,5],[3,4,5])
    else:
        cv2.polylines(bgr,[cv2.convexHull(boot)],True,color,1,cv2.LINE_AA)
        chains=([0,1,2,0],[2,3],[1,5],[3,4,5])
    for chain in chains:cv2.polylines(bgr,[nodes[chain]],False,color,1,cv2.LINE_AA)
    for i,point in enumerate(nodes):cv2.circle(bgr,point,4 if covered and i==0 else 3,color,1,cv2.LINE_AA)


def skate_contours(points, groups, image_size):
    """Silhouette of adjacent upper sections and separate solid hardware pieces, at image resolution."""
    width,height=image_size
    lo=np.clip(np.floor(points.min(0)).astype(int)-2,[0,0],[width,height])
    hi=np.clip(np.ceil(points.max(0)).astype(int)+3,[0,0],[width,height])
    if np.any(hi<=lo):return []
    mask=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8)
    shifted=np.rint(points-lo).astype(np.int32)
    for ids in groups:
        cv2.fillConvexPoly(mask,cv2.convexHull(shifted[ids]),255)
    contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE,offset=tuple(lo))
    return contours


def runner_material(local_mesh, faces, parts):
    """Use each runner's actual lower steel edge for the projected centreline."""
    steel = np.unique(faces[parts == 'steel_runner'])
    if not steel.size:
        raise ValueError('The full skate mesh has no steel runner')
    curves = []
    for side in local_mesh:
        vertices = side[steel]
        stations = vertices[:, 2].round(7)
        line = []
        for station in np.unique(stations):
            points = vertices[stations == station]
            line.append(points[points[:, 1] <= points[:, 1].min() + 1e-6].mean(axis=0))
        curves.append(line)
    return np.asarray(curves)


def display(reg,out,path,destination,*,quality_only=False,compare_wide=False,evidence_dir=None,video_threads=None):
    from rinkspace.review.body_storage import file_lock
    folder=path.with_suffix('') if evidence_dir is None else Path(evidence_dir)
    folder.mkdir(exist_ok=True)
    with file_lock(folder/'source_reprojection.lock'):
        return _display(reg,out,path,destination.resolve(),quality_only=quality_only,
                        compare_wide=compare_wide,evidence_dir=evidence_dir,video_threads=video_threads)


def _publish_source_overlay(reg,path,pending,destination,staged,audit,source,pts,time_base,fit_hash):
    from rinkspace.review.body_storage import Programme
    from .review_delivery import deliver_body_review
    return deliver_body_review(Programme.from_binding(reg.parent),pending,destination,
                               source_video=Path(source['path']),pts=pts,time_base=time_base,
                               parameter=path.resolve(),parameter_sha256=fit_hash,source_sha256=source['sha256'],
                               stage_evidence=lambda review:[(staged,audit.resolve())])


def _display(reg,out,path,destination,*,quality_only,compare_wide,evidence_dir=None,video_threads=None):
    import torch
    import sys
    # The installed 3D display environment shares this interpreter's CPython ABI.
    try:import moderngl
    except ImportError:
        from rinkspace.storage import configured_data_root
        root=Path(configured_data_root(reg.parents[4]))
        sys.path.append(str(root/'runtime_tools/results3d/Lib/site-packages'))
    r,pts,names,cam=calibration(reg); fn=ProgrammeMotion(path);f=fn.packet
    if str(f['source_sha256'])!=r['source']['sha256'] or str(f['camera_sha256'])!=r['camera']['sha256']:
        raise ValueError('Motion, time and camera must match registered source')
    scale=cam.info['metres_per_scene_unit'];poses=camera_nodes(cam);times=fn.times
    fn_hash=_sha256(path)
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    with np.load(SMPLX_MODEL) as z:
        faces=z['f'];weights=T(z['weights']);shaped=T(z['v_template']+np.einsum('vck,k->vc',z['shapedirs'][:,:,:10],f['betas']))
        dirs=T(z['posedirs'].transpose(2,0,1).reshape(486,-1).copy())
    rest=T(f['rest']);identity=torch.eye(3,device='cuda')
    skin=equipment(f)
    attached=f.get('skate_mesh_local_m')
    cavity=f.get('skate_cavity_local_m')
    mesh=Outline(faces) if attached is None else None
    raster=None
    runner=None
    coefficients=None
    if attached is not None:
        shoe_faces=f['skate_mesh_faces'];parts=f['skate_mesh_parts']
        runner=(f['skate_edge_local_m'].mean(axis=1) if 'skate_edge_local_m' in f else runner_material(attached,shoe_faces,parts))
        raster_faces=shoe_faces
        raster_parts=parts
        skate_vertices=attached.shape[1]
        if cavity is not None:
            interior=f['skate_cavity_faces']+skate_vertices
            raster_faces=(np.concatenate((np.broadcast_to(shoe_faces,(2,*shoe_faces.shape)),interior),axis=1)
                          if interior.ndim==3 else np.vstack((shoe_faces,interior)))
            raster_parts=np.r_[parts,np.repeat('lining',interior.shape[-2])]
            skate_vertices+=cavity.shape[1]
        raster=MaterialRaster(faces,len(shaped),raster_faces,raster_parts,skate_vertices)
        upper_motion=upper_motion_fields(f,len(times))
        if upper_motion:
            from scipy.interpolate import PchipInterpolator
            coefficients=PchipInterpolator(times,upper_motion['skate_upper_coefficients'],axis=0)
            upper_ids=np.unique(shoe_faces[parts=='upper'])
    covered=str(f.get('skate_appearance',''))=='tights_over_cuff'
    ref_frames=_official_frames(r['source']['path'],pts)
    parent=f['parents'];pending=destination.with_suffix('.video.mp4')
    scores=[];tol=[];count=0
    masks=[];rois=[];conf=[]
    for index,name in enumerate(names):
        suffix='_wide_mask.npz' if compare_wide or bool(f.get('extended_source',False)) else '_mask.npz'
        mask_file=out/'subject_review'/(name+suffix)
        if 'source_outline_digests' in f and _sha256(mask_file)!=str(f['source_outline_digests'][index]):
            raise ValueError('Athlete outline changed since fitting')
        with np.load(mask_file) as z:
            np.testing.assert_array_equal(z['pts'],pts[cam.shot_ids==name])
            if 'source_sha256' in z and str(z['source_sha256'])!=r['source']['sha256']:
                raise ValueError('Athlete outline belongs to another original')
            masks.extend(z['mask_bits']);rois.extend(z['roi']);conf.extend(z['quality'])
    identified=load_subject_evidence(f,out,pts,cam.shot_ids)
    if identified is not None:
        for k,i in enumerate(identified['mask_ids']):
            masks[i]=identified['mask_bits'][k]
            rois[i]=identified['roi'][k]
            conf[i]=identified['quality'][k]
    for i,bits,roi,quality in filmed_limb_masks(f,reg,out,pts,cam.shot_ids):
        masks[i],rois[i],conf[i]=bits,roi,quality
    encoded=not quality_only
    if encoded:
        writer=av.open(str(pending),'w');st=writer.add_stream('libx264',rate=50)
        st.width,st.height,st.pix_fmt=1920,1080,'yuv420p';st.options={'crf':'18','preset':'veryfast'}
        if video_threads is not None:
            st.codec_context.thread_count=int(video_threads)
    def points(t, native_rows=None):
        state=fn(t);j,R=state['joints'],state['rotations'];local=quat_matrices(fn.rot(t))
        gj=T(R);global_xyz=T(j);translation=global_xyz-(gj@rest[:,:,None]).squeeze(-1)
        transform=torch.cat((gj,translation[:,:,:,None]),-1)
        lbs=(weights@transform.flatten(2)).reshape(len(t),-1,3,4)
        vertices=shaped+((T(local[:,1:])-identity).reshape(-1,486)@dirs).reshape(len(t),-1,3)
        vs=((lbs[:,:,:,:3]@vertices[:,:,:,None]).squeeze(-1)+lbs[:,:,:,3]).cpu().numpy()
        boots=j[:,[7,8],None]+np.einsum('nfij,fvj->nfvi',R[:,[7,8]],skin[:,:14])
        marks=np.concatenate((j,state['skates'].reshape(len(t),12,3),boots.reshape(len(t),28,3)),1)
        if attached is not None:
            gear=j[:,[7,8],None]+np.einsum('nfij,fvj->nfvi',R[:,[7,8]],attached)
            inner=None if cavity is None else j[:,[7,8],None]+np.einsum('nfij,fvj->nfvi',R[:,[7,8]],cavity)
            if coefficients is not None:
                alpha=(coefficients(t) if native_rows is None else upper_motion['skate_upper_coefficients'][native_rows])
                for foot,ankle in enumerate((7,8)):
                    origin=j[:,ankle,None];world_rotation=R[:,ankle].transpose(0,2,1)
                    upper=deform_ankle_local(attached[foot,upper_ids],upper_motion['skate_upper_basis_local_m'][foot],alpha[:,foot])
                    lining=deform_ankle_local(cavity[foot],upper_motion['skate_cavity_basis_local_m'][foot],alpha[:,foot])
                    gear[:,foot,upper_ids]=origin+upper@world_rotation
                    inner[:,foot]=origin+lining@world_rotation
            if inner is not None:gear=np.concatenate((gear,inner),axis=2)
            steel=j[:,[7,8],None]+np.einsum('nfij,fvj->nfvi',R[:,[7,8]],runner)
            return np.concatenate((marks,gear.reshape(len(t),-1,3),steel.reshape(len(t),-1,3),vs),1),marks
        return np.concatenate((marks,vs),1),marks
    end=0
    try:
        for start in range(0,len(pts),12):
            ids=np.arange(start,min(start+12,len(pts)));tau=cam.readout_times(ids)
            views=[];bound=[];all_nodes=[]
            for shift,pose in zip((-.5,0,.5),poses):
                t=(times[ids]+shift*tau).clip(times[0],times[-1])
                coords,marks=points(t,ids if shift==0 else None)
                views.append(optical(coords,pose,ids,scale,with_depth=raster is not None))
                bound.append(marks/scale);all_nodes.append(coords/scale)
            bot,mid,top=views
            uv=mid
            for iteration in range(4):
                row=np.clip(2*uv[:,:,1:2]/1079-1,-1,1)
                uv=mid+.5*row*(top-bot)+.5*row**2*(top+bot-2*mid)
            exact=moving_projection(cam,np.stack(bound,1),ids)['uv']
            discrepancies=np.linalg.norm(uv[:,:95,:2]-exact,axis=-1)
            onscreen=(exact[:,:,0]>=0)&(exact[:,:,0]<=1919)&(exact[:,:,1]>=0)&(exact[:,:,1]<=1079)
            errors=np.where(onscreen,discrepancies,0).max(1)
            for bad in np.flatnonzero(errors>.25):
                uv[bad,:,:2]=moving_projection(cam,np.stack([arr[bad:bad+1] for arr in all_nodes],1),ids[bad:bad+1])['uv'][0]
                if raster is not None:
                    row=np.clip(2*uv[bad,:,1]/1079-1,-1,1)
                    a,m,b=bot[bad,:,2],mid[bad,:,2],top[bad,:,2]
                    uv[bad,:,2]=m+.5*row*(b-a)+.5*row**2*(b+a-2*m)
                errors[bad]=np.linalg.norm(uv[bad,:95,:2]-exact[bad],axis=1).max()
            tol.extend(errors)
            for idx,i in enumerate(ids):
                if raster is None:
                    sil=mesh.draw(uv[idx,95:])
                else:
                    runner_start=95+2*skate_vertices
                    body_start=runner_start+2*runner.shape[1]
                    material_uvz=uv[idx,95:runner_start].reshape(2,-1,3)
                    material_mask=raster.render(uv[idx,body_start:],material_uvz)
                    runner_uv=uv[idx,runner_start:body_start,:2].reshape(2,-1,2)
                    sil=material_mask
                body=np.rint(exact[idx,:55]).astype(np.int32);feet=np.rint(exact[idx,55:67]).astype(np.int32).reshape(2,6,2)
                boots=np.rint(exact[idx,67:]).astype(np.int32).reshape(2,14,2)
                bits=np.unpackbits(masks[i],axis=-1);h,w=bits.shape;roi=np.asarray(rois[i]);factor=w/roi[2]
                trans=np.array([[factor,0,-roi[0]*factor],[0,factor,-roi[1]*factor]])
                model=cv2.warpAffine(sil,trans,(w,h),flags=cv2.INTER_NEAREST)>0
                if raster is None:
                    bootmask=np.zeros_like(bits)
                    for boot in boots:
                        q=np.rint((boot-roi[:2])*factor).astype(np.int32)
                        cv2.fillConvexPoly(bootmask,cv2.convexHull(q),1)
                    model|=bootmask>0
                yy,xx=np.mgrid[:h,:w];valid=(xx/factor+roi[0]>=0)&(xx/factor+roi[0]<1920)&(yy/factor+roi[1]>=0)&(yy/factor+roi[1]<1080)
                obs=(bits>0)&valid;model&=valid
                scores.append(float((obs&model).sum()/max(1,(obs|model).sum())))
                if encoded:
                    stamp,bgr=next(ref_frames)
                    if stamp!=pts[i]:raise ValueError('Source image PTS mismatch')
                    if raster is not None:
                        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                        image=draw_native_overlay(rgb,material_mask,body,feet,runner_uv,parent,stamp,f['time_base'])
                        frame=av.VideoFrame.from_ndarray(image,format='rgb24')
                    else:
                        cont,_=cv2.findContours(sil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(bgr,cont,-1,(52,202,155),1,cv2.LINE_AA)
                        for j in range(1,55):
                            cv2.line(bgr,body[parent[j]],body[j],(50,180,142),1,cv2.LINE_AA)
                        for q in body:cv2.circle(bgr,q,2,(63,255,209),1,cv2.LINE_AA)
                        for f0,color in enumerate(((35,169,255),(245,157,38))):
                            draw_boot(bgr,boots[f0],feet[f0],skin[f0],color,covered)
                        ts=times[i];label=f'SOURCE {int(ts//60):02d}:{ts%60:06.3f}    PTS {stamp}'
                        for color,width in [((0,0,0),4),((255,255,255),1)]:cv2.putText(bgr,label,(24,1044),0,.79,color,width,cv2.LINE_AA)
                        frame=av.VideoFrame.from_ndarray(bgr,format='bgr24')
                    frame.pts=int(i);frame.time_base=Fraction(1,50)
                    for packet in st.encode(frame):writer.mux(packet)
                count+=1
            if start//450>end:
                end=start//450
                log(evidence_dir or out,'world_mesh_review',frames=count,parameter_sha256=fn_hash)
        if encoded:
            for packet in st.encode():writer.mux(packet)
    finally:
        if encoded:writer.close()
    audit_dir=Path(evidence_dir) if evidence_dir is not None else path.with_suffix('')
    audit=audit_dir/('silhouette_wide.npz' if compare_wide else 'silhouette.npz')
    canonical=encoded and destination==audit.parent.resolve()/'source_reprojection.mp4' and not compare_wide
    staged=audit.resolve().with_suffix('.pending.npz') if canonical else audit
    overlay_sha=_sha256(Path(__file__).with_name('body_review_overlay.py')) if raster is not None else ''
    np.savez_compressed(staged,pts=pts,shot_ids=cam.shot_ids,source_mask_iou=scores,source_mask_confidence=conf,
                        filmed_limb_mask_sha256=f.get('filmed_limb_mask_sha256',[]),
                        identity_evidence_sha256=str(f.get('identity_evidence_sha256','')),
                        native_projection_validation_max_px=max(tol),parameter_sha256=fn_hash,
                        overlay_renderer_sha256=overlay_sha)
    if encoded:
        audio_source=r['source']['path']
        with av.open(audio_source) as src:audio=bool(src.streams.audio)
        separate=r['source'].get('original_audio')
        scope_path=reg.with_name('rebuild_scope.json')
        if not audio and not separate and scope_path.is_file():
            scope=json.loads(scope_path.read_text(encoding='utf8'))
            if scope['source']['sha256']!=r['source']['sha256']:
                raise ValueError('Audio scope and body footage refer to different sources')
            separate=scope['source'].get('original_audio')
        if not audio and separate:
            audio_source=separate['path']
            if _sha256(audio_source)!=separate['sha256']:raise ValueError('Registered audio changed')
            with av.open(audio_source) as src:audio=bool(src.streams.audio)
            if not audio:raise ValueError('Registered audio has no audio stream')
        if audio:
            temp=destination.with_suffix('.pending.mp4')
            subprocess.run([shutil.which('ffmpeg'),'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(pending),
                            '-ss',f'{times[0]:.6f}','-i',audio_source,'-map','0:v','-map','1:a:0','-t',f'{len(pts)/50:.6f}',
                            '-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(temp)],check=True)
        else:temp=pending
        if canonical:
            _publish_source_overlay(reg,path,temp,destination,staged,audit,r['source'],pts,f['time_base'],fn_hash)
        else:
            with av.open(str(temp)) as check:
                decoded=np.array([float(v.pts*v.time_base) for v in check.decode(video=0)])
            np.testing.assert_allclose(decoded,np.arange(len(pts))/50,rtol=0,atol=1e-5)
            temp.replace(destination)
        if audio:pending.unlink()
    log(evidence_dir or out,'world_mesh_review_finished',frames=count,parameter_sha256=fn_hash,maximum_reference_projection_px=max(tol),
        median_source_mask_iou=float(np.median(scores)),destination=str(destination) if encoded else None)
