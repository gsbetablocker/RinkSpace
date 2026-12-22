"""Follow the ice-facing edge along the runner, across all original exposures."""
import argparse
import json
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter

from blade_motion_refit import motions
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from joint_review import SourceVideo, meta
from query_single_motion import ProgrammeMotion
from runner_image_review import ROOT, WORK, digest

PARENT = WORK/'visible_flow'
OUT = WORK/'visible_rail'
DISTANCE = np.arange(-54,55,dtype='f4')
STATES = np.arange(-32,33,2,dtype='f4')


def log(event,**values):
    row=dict(event=event,clock=time.time(),**values)
    print(row,flush=True)
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as file:
        file.write(json.dumps(row,ensure_ascii=False)+'\n')


def geometry(folder):
    m=ProgrammeMotion(folder)
    b=BladeTrajectory(folder/'trajectory.npz')
    t=m.pts/12800.
    rail=b.local_edges.mean(0)*b.ratio
    samples=np.rint(np.linspace(2,len(rail)-5,25)).astype(int)
    ankle=m.ref.continuous_skate_mount.anchor
    material=np.concatenate([np.broadcast_to(rail[samples],(2,len(samples),3)),ankle[:,None]],axis=1)
    uv,origin,rotation=motions(m,b,t,material)
    line=uv[:,:,:-1];centre=line.mean(2)
    axis=line[:,:,-1]-line[:,:,0]
    length=np.linalg.norm(axis,axis=-1)
    normal=axis[...,::-1]*[-1.,1.]/np.maximum(1.,length[...,None])
    sign=np.where(((centre-uv[:,:,-1])*normal).sum(-1)<0,-1.,1.)
    normal*=sign[...,None]
    return dict(pts=m.pts,shot=m.camera.shot_ids,line=line,normal=normal,length=length,
                ankle=uv[:,:,-1],local=material[:,:-1],origin=origin,rotation=rotation)


def read_source():
    key=digest(PARENT/'candidate.npz')
    g=geometry(PARENT)
    n=len(g['pts']);reader=SourceVideo(meta['source']['path'],(1,12800))
    source=np.zeros((n,2,25,len(DISTANCE)),'u1')
    valid=np.zeros(source.shape,dtype=bool)
    for i,pts in enumerate(g['pts']):
        im=reader.read(int(pts))
        xy=g['line'][i,:,:,None]+g['normal'][i,:,None,None]*DISTANCE[None,None,:,None]
        x,y=np.moveaxis(xy.reshape(-1,len(DISTANCE),2).astype('f4'),-1,0)
        # Sample original RGB only in the two source bands. Keep off-screen
        # positions explicit so the frame border cannot masquerade as steel.
        rgb=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        source[i]=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).reshape(source.shape[1:])
        valid[i]=((x>=1)&(x<im.shape[1]-1)&(y>=1)&(y<im.shape[0]-1)).reshape(source.shape[1:])
        if i%1000==0:log('source',exposure=i,total=n)
    np.savez_compressed(OUT/'raw_profiles.npz',source=source,valid=valid,parent=key,**g)
    log('source_saved',exposures=n)


def measure_transport():
    with np.load(OUT/'raw_profiles.npz') as z:
        pts=z['pts'];line=z['line'];ankle=z['ankle'];shot=z['shot'];length=z['length']
    read=SourceVideo(meta['source']['path'],(1,12800))
    cv2.setNumThreads(1)
    matrices=np.tile(np.eye(2,3),(len(pts)-1,2,1,1))
    quality=np.zeros((len(pts)-1,2));coverage=quality.copy()
    first=cv2.cvtColor(read.read(int(pts[0])),cv2.COLOR_RGB2GRAY)
    for i in range(len(pts)-1):
        second=cv2.cvtColor(read.read(int(pts[i+1])),cv2.COLOR_RGB2GRAY)
        for f in range(2):
            if shot[i]!=shot[i+1]:continue
            old,new=[np.vstack([line[j,f,[0,-1]],ankle[j,f]]) for j in (i,i+1)]
            cut=[];corners=[]
            for frame,tri in zip((first,second),(old,new)):
                centre=tri.mean(0)
                width=int(np.clip(max(np.ptp(old,axis=0).max(),np.ptp(new,axis=0).max())*1.8+60,84,370))
                xy=np.clip((centre-width/2).astype(int),0,[1920-width,1080-width])
                cut.append(frame[xy[1]:xy[1]+width,xy[0]:xy[0]+width]);corners.append(xy)
            a,b=old-corners[0],new-corners[1]
            # Points inside the shoe and rigid posts carry the blade through
            # specular changes even when the steel itself loses its contrast.
            width=cut[0].shape[1];mask=np.zeros_like(cut[0])
            up=a[2]-(a[0]+a[1])/2
            quad=np.stack([a[0]+up*.06,a[1]+up*.06,a[1]+up*.60,a[2]+up*.35,a[0]+up*.70])
            cv2.fillConvexPoly(mask,cv2.convexHull(quad.astype('i4')),255)
            points=cv2.goodFeaturesToTrack(cut[0],52,.008,3,mask=mask,blockSize=3)
            if points is None or len(points)<5:continue
            warp=cv2.getAffineTransform(a.astype('f4'),b.astype('f4'))
            if not .30 < abs(np.linalg.det(warp[:,:2])) < 3:
                warp=np.c_[np.eye(2),b.mean(0)-a.mean(0)]
            initial=cv2.transform(points,warp)
            opt=dict(winSize=(13,13),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                     criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.035))
            goal,ok,err=cv2.calcOpticalFlowPyrLK(cut[0],cut[1],points,initial,**opt)
            back,again,_=cv2.calcOpticalFlowPyrLK(cut[1],cut[0],goal,points.copy(),**opt)
            usable=(ok[:,0]>0)&(again[:,0]>0)&(np.linalg.norm(back[:,0]-points[:,0],axis=1)<1.35)&(err[:,0]<30)
            p1,p2=points[usable,0],goal[usable,0]
            if len(p1)<5:continue
            mat,good=cv2.estimateAffinePartial2D(p1,p2,ransacReprojThreshold=2,confidence=.97,refineIters=5)
            if mat is None or not .65<np.linalg.det(mat[:,:2])<1.55:continue
            keep=good[:,0]>0
            axis=a[1]-a[0];length0=max(1,np.linalg.norm(axis));pos=p1[keep]@(axis/length0)
            spread=np.ptp(pos)/length0 if len(pos)>1 else 0.
            if keep.sum()<4 or spread<.26:continue
            mat[:,2]+=corners[1]-mat[:,:2]@corners[0]
            matrices[i,f]=mat
            quality[i,f]=min(1.,keep.sum()/10)*min(1.,spread/.6)*keep.mean()
            coverage[i,f]=spread
        first=second
        if i%1200==0:log('original_shoe_transport',frame=i)
    np.savez_compressed(OUT/'shoe_warp.npz',pts=pts,matrix=matrices,quality=quality,spread=coverage)
    log('transport_saved',count=(quality>.25).sum(0).tolist())


def material_visibility():
    """Identify boot-covered steel and image stripes continuing beyond both ends."""
    from scipy.spatial import ConvexHull
    from calibration.program_tracking.body_tracking.boot_integration import camera_centres
    with np.load(OUT/'raw_profiles.npz') as z:
        pts,line,normal,local,rot,origin=(z[k] for k in ('pts','line','normal','local','rotation','origin'))
    motion=ProgrammeMotion(PARENT)
    upper=motion.ref.binding.packet()['upper']
    upper=motion.ref.binding.deform(upper,motion.ref.binding.rigid_upper_shape[None])[0]*motion.ref.binding.ratio
    centre=camera_centres(motion.camera,np.arange(len(pts)))*motion.ref.binding.ratio
    visible=np.ones(line.shape[:-1],bool)
    for f in range(2):
        # Intersect the ray from each steel station to the calibrated camera
        # with the convex envelope of the leather. This is a soft visibility
        # prior while fitting, since the starting shoe itself has an error.
        planes=ConvexHull(upper[f]).equations
        camera=np.einsum('nji,nj->ni',rot[:,f],centre-origin[:,f])
        numerator=-(local[f]@planes[:,:3].T+planes[:,3])
        for ii in np.array_split(np.arange(len(pts)),32):
            den=(camera[ii,None]-local[f])@planes[:,:3].T
            u=numerator/np.where(abs(den)>1.e-12,den,1.)
            near=np.maximum(0,np.where(den<0,u,-np.inf).max(-1))
            far=np.minimum(1,np.where(den>0,u,np.inf).min(-1))
            visible[ii,f]=(far<=near)|((abs(den)<=1.e-12)&(numerator<0)).any(-1)
    stripes=np.zeros((len(pts),2,2,len(STATES)),'f4')
    reader=SourceVideo(meta['source']['path'],(1,12800))
    for i,stamp in enumerate(pts):
        rgb=reader.read(int(stamp))
        for f in (0,1):
            ends=line[i,f,[0,-1]];axis=ends[1]-ends[0];length=np.linalg.norm(axis)
            if length<18:continue
            axis/=length
            # Two independent bands outside the physical length of the shoe.
            distance=np.linspace(max(13,length*.18),max(34,length*.4),11)
            probe=ends[:,None]+np.array([-1.,1.])[:,None,None]*axis*distance[:,None]
            xy=probe[:,:,None]+normal[i,f]*(DISTANCE[None,:,None])
            x,y=np.moveaxis(xy.astype('f4').reshape(-1,len(DISTANCE),2),-1,0)
            strip=cv2.cvtColor(cv2.remap(rgb,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),cv2.COLOR_RGB2GRAY)
            strip=gaussian_filter1d(strip.astype('f4'),.85,axis=1)
            grad=abs(np.roll(strip,2,axis=1)-np.roll(strip,-2,axis=1))
            grad*=((x>=2)&(x<1918)&(y>=2)&(y<1078))
            stripes[i,f]=np.median(grad.reshape(2,len(distance),-1),axis=1)[:,(STATES-DISTANCE[0]).astype(int)]
    reader.close()
    np.savez_compressed(OUT/'material_visibility.npz',pts=pts,visible=visible,stripes=stripes,parent=digest(PARENT/'candidate.npz'))
    log('visibility',exposed=visible.mean(axis=(0,2)).tolist())


def shell_geometry():
    m=ProgrammeMotion(PARENT);b=BladeTrajectory(PARENT/'trajectory.npz')
    gear=m.ref.binding.packet()
    rings=gear['upper'][:len(gear['xs'])*6].reshape(-1,6,3)[:,:2]
    material=np.broadcast_to(rings.reshape(-1,3)*b.ratio,(2,rings.size//3,3))
    uv,_,_=motions(m,b,m.pts/12800.,material)
    uv=uv.reshape(len(m.pts),2,-1,2,2)
    with np.load(OUT/'raw_profiles.npz') as z:line=z['line'];normal=z['normal'];ankle=z['ankle']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:raw=z['contour'];ok=z['usable_points']
    gaps=np.zeros(line.shape[:-1]);edge_limit=np.full_like(gaps,np.nan)
    for i in range(len(line)):
        for f in range(2):
            rail=line[i,f];norm=normal[i,f];ax=rail[-1]-rail[0];size=max(1,np.linalg.norm(ax));ax/=size
            s=rail@ax
            z=uv[i,f];profiles=[]
            for side in (0,1):
                xy=z[:,side];coordinate=xy@ax;order=coordinate.argsort()
                profiles.append(np.interp(s,coordinate[order],xy[order]@norm))
            gaps[i,f]=np.clip(rail@norm-np.maximum(*profiles),4,64)
            edge=raw[i,f][ok[i,f].astype(bool)]
            if len(edge)<10:continue
            # Independent contours may end at the outsole, at the runner or
            # at its reflection. Use their local envelope as a soft inequality.
            coord=edge@ax;high=edge@norm
            if abs(np.median(coord)-s.mean())>size*.38:continue
            for j in range(len(s)):
                near=abs(coord-s[j])<max(5,size*.12)
                if near.sum()>1:edge_limit[i,f,j]=np.max(high[near])-rail[j]@norm
    np.savez_compressed(OUT/'shoe_shell.npz',gap=gaps,envelope=edge_limit)
    log('shoe_geometry_saved')


def select_path(scores,expected,scale,quality):
    # Separable quadratic Viterbi transition, with bounded cost for an abrupt
    # change in the evidence. States shift the rear and front independently.
    k=len(STATES);at=np.arange(k)
    state=scores[0].copy()
    back=np.zeros((len(scores),k,k),dtype=np.int16)
    for i in range(1,len(scores)):
        confidence=quality[i-1]
        warp=STATES[:,None]*scale[i-1]+expected[i-1,None,:]
        transition=(.15+confidence*.63)*(warp[:,:,None]-STATES[None,None,:])**2
        z=state[:,:,None]-transition[None,:,1,:]
        j=z.argmax(1);v=z.max(1)
        z=v[:,None,:]-transition[:,0,:,None]
        h=z.argmax(0)
        state=z.max(0)+scores[i]
        back[i]=h*k+j[h,at[None,:]]
        state-=state.max()
    best=np.zeros((len(scores),2),int)
    idx=int(state.argmax())
    for i in range(len(scores)-1,-1,-1):
        a,b=divmod(idx,k);best[i]=a,b;idx=back[i,a,b]
    return best


def traces():
    with np.load(OUT/'raw_profiles.npz') as z:
        gray=z['source'];valid=z['valid'];length=z['length'];shot=z['shot'];pts=z['pts']
        normal=z['normal'];line=z['line'];ankle=z['ankle'];parent=str(z['parent'])
    with np.load(PARENT/'visible_observations.npz') as z:overlap=z['affected'].astype(bool)
    m=gray.shape[2];k=len(STATES)
    s=np.linspace(0,1,m)
    offset=STATES[None,:,None]*(1-s[:,None,None])+STATES[None,None,:]*s[:,None,None]
    sample=np.rint(offset-DISTANCE[0]).astype(int)
    with np.load(OUT/'shoe_warp.npz') as z:
        warp=z['matrix'];quality=z['quality']
    with np.load(OUT/'shoe_shell.npz') as z:
        sole_gap=z['gap'];envelope=z['envelope']
    with np.load(OUT/'material_visibility.npz') as z:
        exposed=z['visible'];background=z['stripes']
    from fit_rail_trajectory import original_marks
    anchors={}
    for sec,f,points,w in original_marks():
        frame=int(np.abs(pts/12800.-sec).argmin())
        anchors.setdefault((frame,f),[]).extend((np.asarray(pt),w) for pt in points)
    spans=np.array_split(np.arange(m),5)
    picks=np.zeros((len(pts),2,2));strength=np.zeros((len(pts),2,5))
    for foot in range(2):
        scores=np.empty((len(pts),k,k),'f4')
        for i in range(len(pts)):
            trace=gray[i,foot].astype('f4')
            level=gaussian_filter1d(trace,.85,axis=1)
            def along(table,delta=0):
                return table[np.arange(m)[:,None,None],sample+delta]
            # Both specular white and dark runners have an observable terminal
            # transition to their background. Reward a coherent boundary and
            # penalize a further strong parallel boundary on its outward side.
            core=np.abs(np.roll(level,2,axis=1)-np.roll(level,-2,axis=1))
            bg=median_filter(level,size=(1,7),mode='nearest')
            edge=along(core).clip(0,70)
            outer=(along(core,5)+along(core,8)+along(core,11))/3
            quiet=abs(along(bg,4)-along(bg,14))
            mask=along(valid[i,foot],-2)&along(valid[i,foot],4)
            feature=np.where(mask,edge-.68*outer.clip(0,50)-.44*quiet.clip(0,40),-20.)
            # Each longitudinal region contributes once, even where the two
            # posts or the toe pick create particularly prominent local edges.
            parts=np.stack([np.median(feature[g],axis=0) for g in spans])
            ranked=np.sort(parts,axis=0)
            value=.65*parts.mean(0)+.35*ranked[1:4].mean(0)
            gap=sole_gap[i,foot]
            ri=np.arange(m)[:,None]
            ix=np.arange(len(DISTANCE))[None,:]
            shell=[]
            for gain in (.64,.83,1.,1.17):
                src=np.rint(ix-gap[:,None]*gain).astype(int)
                response=maximum_filter1d(core,5,axis=1)[ri,src.clip(1,len(DISTANCE)-2)]
                response*=((src>2)&(src<len(DISTANCE)-3))
                shell.append(along(response)[3:-3].clip(0,50).mean(0))
            value+=.74*np.max(shell,axis=0)
            # A long rail on the rink boards has contrast on both sides far
            # beyond the skate. Penalize only the continued edge itself.
            rear,front=background[i,foot]
            value-=1.8*np.minimum(rear[:,None],front[None,:]).clip(0,65)
            # A line on the outsole leaves another long steel edge iceward.
            # Penalize that second edge across the blade rather than trusting
            # the brighter of the sole and the running surface.
            peaks=[]
            for gain in (.37,.62,.85,1.04):
                src=np.rint(ix+np.maximum(5,gap[:,None]*gain)).astype(int)
                farther=maximum_filter1d(core,5,axis=1)[ri,src.clip(1,len(DISTANCE)-2)]
                farther*=((src>2)&(src<len(DISTANCE)-3))
                peaks.append(along(farther).clip(0,45).mean(0))
            value-=.84*np.max(peaks,axis=0)
            limit=envelope[i,foot]
            ok=np.isfinite(limit)&(abs(limit)<np.maximum(14.,length[i,foot]*.40))
            if ok.sum()>=7:
                below=np.maximum(0,limit[ok,None,None]-offset[ok]-4.)
                far=np.maximum(0,offset[ok]-limit[ok,None,None]-gap[ok,None,None]*1.13-4.)
                value-=.50*np.mean(np.minimum(below+far,23),axis=0)
            for xy,w in anchors.get((i,foot),[]):
                j=np.linalg.norm(line[i,foot]-xy,axis=1).argmin()
                target=(xy-line[i,foot,j])@normal[i,foot]
                if abs(target)<40:value-=np.minimum(abs(offset[j]-target),25)*min(2.7,w*.64)
            search=min(32,max(5,length[i,foot]*.27))
            penalty=(STATES[:,None]**2+STATES[None,:]**2)*(.9/search**2)
            forbidden=(np.maximum(abs(STATES[:,None]),abs(STATES[None,:]))>search+1)
            scores[i]=np.where(forbidden,-1.e3,value-penalty-.009*(STATES[:,None]-STATES[None,:])**2)
        end=line[:,foot][:,[0,-1]]
        carried=np.einsum('nij,nkj->nki',warp[:,foot,:,:2],end[:-1])+warp[:,foot,None,:,2]
        confidence=quality[:,foot]
        expected=((carried-end[1:])*normal[1:,foot,None]).sum(-1)
        scale=((np.einsum('nij,nj->ni',warp[:,foot,:,:2],normal[:-1,foot]))*normal[1:,foot]).sum(-1)
        expected=np.clip(expected,-19,19)*confidence[:,None]
        scale=1+(np.clip(scale,.6,1.5)-1)*confidence
        for sh in dict.fromkeys(shot):
            ids=np.flatnonzero(shot==sh)
            adj=ids[:-1]
            best=select_path(scores[ids],expected[adj],scale[adj],confidence[adj]);picks[ids,foot]=STATES[best]
        for i,(a,b) in enumerate(picks[:,foot]):
            q=np.rint(a*(1-s)+b*s-DISTANCE[0]).astype(int)
            level=gaussian_filter1d(gray[i,foot].astype('f4'),.85,axis=1);row=np.arange(m)
            edge=abs(level[row,q-2]-level[row,q+2])
            bg=abs(level[row,q+4]-level[row,q+13])
            use=valid[i,foot,row,q-2]&valid[i,foot,row,q+4]
            confidence=np.where(use,np.maximum(0,edge-.44*bg),0)
            strength[i,foot]=[np.median(confidence[g]) for g in spans]
        log('paired_ends',foot=foot)
    direction_clear=(abs(((line.mean(2)-ankle)*normal).sum(-1))>2.0)
    weights=np.clip((strength-3.0)/13.,0,1)
    enough=(strength>4).sum(-1)>=3
    weights*=((length>11)&direction_clear&enough)[:,:,None]
    exposure=np.stack([exposed[:,:,g].mean(-1) for g in spans],axis=-1)
    weights*=.06+.94*exposure
    # A support label cannot establish which steel is visible at a crossing.
    # Remove individual spans closer to the other projected runner than their own.
    delta=picks[:,:,:1]*(1-s)+picks[:,:,1:] * s
    targets=line+delta[...,None]*normal[:,:,None]
    for f in range(2):
        near=np.min(np.linalg.norm(targets[:,f,:,None]-line[:,1-f,None],axis=-1),axis=-1)
        own=abs(delta[:,f])
        for k,g in enumerate(spans):
            separation=np.median(near[:,g]-own[:,g],axis=1)
            weights[:,f,k]*=separation>np.where(overlap[:,f],8.,2.)
    np.savez_compressed(OUT/'rail_readings.npz',pts=pts,offset=picks,quality=strength,
                       weight=weights,target=targets,normal=normal,parent=parent)
    log('traces_saved',foot_frames=(weights.max(-1)>0).sum(0).tolist())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['read','flow','shell','visibility','trace'])
    args=cli.parse_args();OUT.mkdir(exist_ok=True)
    if args.action=='read':read_source()
    elif args.action=='flow':measure_transport()
    elif args.action=='shell':shell_geometry()
    elif args.action=='visibility':material_visibility()
    else:traces()
