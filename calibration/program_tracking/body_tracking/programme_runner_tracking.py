"""Track exposed lower boots and steel in native images and fit their rigid motion."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _official_frames, _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices


def image_inputs(out,detail):
    clocks,shoes,landmarks,shots=[],[],[],[]
    with np.load(detail.with_suffix('.npz')) as motion:
        binding={k:motion[k] for k in ('source_sha256','identity_evidence_manifest','identity_evidence_sha256') if k in motion}
    for file in sorted(detail.glob('s[0-9][0-9].npz')):
        source=out/'subject_review'/(file.stem+'_limbs.npz')
        if not source.is_file():
            source=out/file.stem/'shoe_evidence'/'wholebody.npz'
        with np.load(file) as projected,np.load(source) as raw:
            np.testing.assert_array_equal(projected['pts'],raw['pts'])
            if str(raw['source_sha256'])!=str(binding['source_sha256']):
                raise ValueError('Wrong source for the lower-shoe observations')
            clocks.append(raw['pts'])
            shoes.append(projected['skate6_uv'])
            landmarks.append(raw['whole' if 'whole' in raw else 'raw'][:,17:23].reshape(-1,2,3,3))
            shots.extend([file.stem]*len(clocks[-1]))
    from .programme_subject_evidence import load
    pts=np.concatenate(clocks);feet=np.concatenate(landmarks);shots=np.asarray(shots)
    corrected=load(binding,out,pts,shots)
    if corrected is not None:
        feet[corrected['ids']]=corrected['whole'][:,17:23].reshape(-1,2,3,3)
    return pts,np.concatenate(shoes),feet,shots


def foot_patch(image,marks,nodes,other):
    if not np.isfinite(marks).all() or marks[:,2].min()<1.55:
        return None
    points=marks[:,:2]
    centre=points.mean(0)
    if np.linalg.norm(centre-nodes[1:3].mean(0))>max(25.,.62*np.linalg.norm(nodes[0]-nodes[1])):
        return None
    size=176
    origin=np.rint(centre-size/2).astype(int).clip([0,0],[image.shape[1]-size,image.shape[0]-size])
    grey=cv2.cvtColor(image[origin[1]:origin[1]+size,origin[0]:origin[0]+size],cv2.COLOR_BGR2GRAY)
    def hull(pts):
        return cv2.convexHull(np.rint(pts-origin).astype('i'))
    # Restrict actual feature detection to leather and steel. The covered cuff
    # and pixels in the competing foot are poor anchors for blade motion.
    mask=np.zeros_like(grey)
    cv2.fillConvexPoly(mask,hull(np.vstack((points,nodes[1:]))),255)
    radius=int(np.clip(np.linalg.norm(nodes[0]-nodes[1])*.15,4,14))
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    if np.isfinite(other).all() and other[:,2].min()>1.4:
        forbid=np.zeros_like(mask)
        cv2.fillConvexPoly(forbid,hull(other[:,:2]),255)
        mask[cv2.dilate(forbid,np.ones((11,11),np.uint8))>0]=0
    return grey,origin,mask


def feature_pairs(previous,current):
    if previous is None or current is None:
        return None
    a,oa,ma=previous
    b,ob,mb=current
    x=cv2.goodFeaturesToTrack(a,48,.026,3.2,mask=ma,blockSize=5)
    if x is None or len(x)<5:
        return None
    options=dict(winSize=(17,17),maxLevel=2,criteria=(3,18,.025))
    y,ok,_=cv2.calcOpticalFlowPyrLK(a,b,x,None,**options)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,y,None,**options)
    x,y=x[:,0],y[:,0]
    v=np.rint(y).astype(int).clip(0,len(mb)-1)
    good=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back[:,0]-x,axis=1)<.85)&(mb[v[:,1],v[:,0]]>0)
    if good.sum()<5:return None
    return x[good]+oa,y[good]+ob


def feature_motion(previous,current,old_nodes):
    points=feature_pairs(previous,current)
    if points is None:return None
    x,y=points
    oa,ob=previous[1],current[1]
    x=x-oa;y=y-ob
    mat,inliers=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.75,maxIters=150)
    if mat is None or inliers.sum()<5 or inliers.mean()<.64:
        return None
    if not .81<np.hypot(*mat[0,:2])<1.23:
        return None
    ok=inliers[:,0].astype(bool)
    # A similarity is a local image transport, not a 3D shoe orientation.
    # Do not extrapolate an apparent rotation from a single end to the other.
    pts=old_nodes-oa
    distance=np.linalg.norm(pts[:,None]-x[ok],axis=-1).min(1)
    confidence=np.clip((32-distance)/26,0,1)*min(1,inliers.sum()/10)*inliers.mean()
    du=pts@mat[:,:2].T+mat[:,2]+ob-old_nodes
    return du,confidence


def measure(reg,out,path,*,lag_steps=(1,3)):
    rec=json.loads(reg.read_text(encoding='utf8'))
    pts,nodes,raw,shots=image_inputs(out,path.with_suffix(''))
    lag_steps=tuple(lag_steps)
    if not lag_steps or any(not isinstance(lag,int) or lag<1 for lag in lag_steps) or len(set(lag_steps))!=len(lag_steps):
        raise ValueError('Exposure lags must be distinct positive integers')
    flow=np.zeros((len(pts),len(lag_steps),2,6,2),np.float32)
    weight=np.zeros(flow.shape[:-1],np.float32)
    history=[]
    for i,(stamp,image) in enumerate(_official_frames(rec['source']['path'],pts)):
        if stamp!=pts[i]:raise ValueError('Source clock changed during runner tracking')
        current=[foot_patch(image,raw[i,s],nodes[i,s],raw[i,1-s]) for s in (0,1)]
        for k,lag in enumerate(lag_steps):
            if i<lag or shots[i]!=shots[i-lag]:continue
            for s in (0,1):
                move=feature_motion(history[-lag][s],current[s],nodes[i-lag,s])
                if move is not None:flow[i,k,s],weight[i,k,s]=move
        history=(history+[current])[-max(lag_steps):]
        if i%850==0:log(out,'runner_material_flow',frames=i,source_pts=int(stamp),supported=int((weight[:i]>0).sum()))
    label='' if lag_steps==(1,3) else '_'+'_'.join(map(str,lag_steps))
    target=path.with_suffix('')/('runner_material_flow'+label+'.npz')
    write_packet(target,pts=pts,flow=flow,weight=weight,lags=lag_steps,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])
    return target


def underside(image,centre,span):
    """Read the narrow lower steel/ice boundary below exposed leather on a glide."""
    u,v=centre
    radius=int(np.clip(.17*span,7,27))
    x=int(round(u))-radius
    y=int(np.floor(v-.10*span))
    h=int(np.ceil(.47*span))+6
    if x<0 or y<0 or x+2*radius>=image.shape[1] or y+h+15>=image.shape[0]:
        return None
    crop=cv2.cvtColor(image[y:y+h+15,x:x+2*radius+1],cv2.COLOR_BGR2GRAY).astype(np.float32)
    crop=cv2.GaussianBlur(crop,(3,3),.8)
    down=int(np.clip(.065*span,4,9))
    row,col=np.mgrid[down:h-1,0:crop.shape[1]]
    # A dark edge with ice below and visible leather above. A rink marking,
    # a boot-cuff boundary, and the upper lip of the blade lack this profile.
    ice=(crop[row+down,col]+crop[row+down+3,col])*.5
    dark=crop[row-2,col];contrast=ice-dark
    upper=crop[np.maximum(0,row-int(.15*span)),col]-dark
    strength=np.minimum(contrast,1.8*np.maximum(upper,0))
    strength*=np.exp(-.5*((col-radius)/max(radius*.72,1))**2)
    strength*=np.exp(-.5*((y+row-v-.16*span)/max(.12*span,3))**2)
    strength*=np.clip(1-np.abs(crop[row+down+3,col]-crop[row+down,col])/18,0,1)
    smooth=cv2.GaussianBlur(np.minimum(strength,36),(5,3),1.)
    i,j=np.unravel_index(smooth.argmax(),smooth.shape)
    if smooth[i,j]<4. or j<2 or j>=crop.shape[1]-2:return None
    support=(smooth>max(3.5,.48*smooth[i,j]))&(np.abs(row-row[i,j])<=4)&(np.abs(col-j)<radius*.65)
    w=smooth[support]
    if len(w)<9:return None
    point=[x+np.average(col[support],weights=w),y+np.average(row[support],weights=w)]
    return point,np.clip((smooth[i,j]-3)/13,0,1)


def measure_end_views(reg,out,path,events):
    rec,pts,names,cam=calibration(reg)
    clocks,uv,raw,shots=image_inputs(out,path.with_suffix(''))
    np.testing.assert_array_equal(pts,clocks)
    with np.load(path.with_suffix('')/'errors.npz') as geom:
        gear=geom['gear'];glide=geom['glide_weight']
    scale=cam.info['metres_per_scene_unit']
    lens=cam.midpoint['centre']*scale
    direction=gear[:,:,5]-gear[:,:,3]
    view=gear[:,:,4]-lens[:,None]
    alignment=np.sum(direction*view,axis=2)/(np.linalg.norm(direction,axis=2)*np.linalg.norm(view,axis=2))
    nearer=np.where(alignment<0,5,3)
    _,jac=cam.with_jacobian(gear[:,:,4]/scale,np.arange(len(pts)))
    length=np.linalg.norm(jac[:,:,0]/scale,axis=2)*np.linalg.norm(direction,axis=2)
    allowed=(np.abs(alignment)>.69)&(raw[:,:,:,2].min(2)>2.45)&(glide>.12)&(length>35)
    t=pts/12800.
    event=json.loads(events.read_text(encoding='utf8'))
    for e in event['flights']:
        allowed[(t>=e['takeoff'][0]-.22)&(t<=e['landing'][1]+.22)]=False
    for e in event.get('hidden_free_skate',[]):
        allowed[(t>=e['range'][0])&(t<=e['range'][1]),int(e['side']=='right')]=False
    for e in event.get('lower_body_crop',[]):
        if e.get('both_boots_below_image'):allowed[(t>=e['range'][0])&(t<=e['range'][1])]=False
    target=np.zeros((len(pts),2,2));quality=np.zeros((len(pts),2))
    for i,(stamp,image) in enumerate(_official_frames(rec['source']['path'],pts)):
        for side in np.flatnonzero(allowed[i]):
            points=raw[i,side,:,:2];toe=points[:2].mean(0);heel=points[2]
            c=toe.copy()
            if nearer[i,side]==3:c[0]=heel[0]
            c[1]=max(toe[1],heel[1])
            if (np.min(np.linalg.norm(raw[i,1-side,:,:2]-c,axis=1))<.31*length[i,side]
                    or abs(c[0]-uv[i,side,4,0])>.45*length[i,side]):continue
            board=event['footwear_appearance'].get('near_board',[])
            if any(e['shot']==shots[i] for e in board):
                from .programme_partial_boot import board_visibility
                section=next(e for e in board if e['shot']==shots[i])
                check=board_visibility(image,t[i],section)
                if check is not None and not check(c[None])[0]:continue
            value=underside(image,c,length[i,side])
            if value is not None:target[i,side],quality[i,side]=value
    # Isolated glints do not establish a material track. Compare motion to
    # the independent lower-shoe landmarks rather than a static pixel window.
    delta=target-raw[:,:,:2,:2].mean(2)
    q=quality.copy()
    for i in np.flatnonzero(quality.max(1)>0):
        k=np.arange(max(0,i-3),min(i+4,len(pts)))
        near=(np.linalg.norm(delta[k]-delta[i],axis=2)<.10*length[i]+2)&(shots[k,None]==shots[i])
        quality[i]*=np.clip(((near&(q[k]>.1)).sum(0)-1)/3,0,1)
    file=path.with_suffix('')/'endview_steel.npz'
    write_packet(file,pts=pts,point=target,quality=quality,nearer=nearer,alignment=alignment,span=length,
                 candidate=allowed,parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])
    log(out,'endview_native_underside',exposures=len(pts),visible_by_foot=(quality>.12).sum(0).tolist())
    return file


def fit(reg,out,path,events,reads,version,*,exclude=None):
    """Fit both leg chains on the original time axis. All image exports use the new FK."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.ndimage import maximum_filter1d
    from .programme_pivot_motion import ease
    rec,pts,names,cam=calibration(reg)
    f=ProgrammeMotion(path);p=f.packet;t=f.times
    clock,pixel,raw,shots=image_inputs(out,path.with_suffix(''))
    np.testing.assert_array_equal(clock,pts)
    local=quat_matrices(p['local_quaternion'])
    j,R,g,_=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m'])
    q=p['local_quaternion'].copy();n=len(t)
    folder=path.with_suffix('')
    event=json.loads(events.read_text(encoding='utf8'))
    marks=json.loads(reads.read_text(encoding='utf8'))
    if marks['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong native observations')
    with np.load(folder/'endview_steel.npz') as z,np.load(folder/'runner_material_flow.npz') as flow:
        for store in (z,flow):
            np.testing.assert_array_equal(store['pts'],pts)
            if str(store['parameter_sha256'])!=_sha256(path):raise ValueError('Stale runner tracking')
        point=z['point'];quality=z['quality'];near=z['nearer'];span=z['span'];alignment=z['alignment']
        delta=flow['flow'];weight=flow['weight'];lags=flow['lags']
    with np.load(folder/'errors.npz') as z:glide=z['glide_weight']
    shell_reads=None
    if 'exposed_boot_observations_sha256' in p:
        from .programme_partial_boot import shell_projection,shell_material_shift
        model=Path(json.loads((folder/'exposed_boot_review.json').read_text(encoding='utf8'))['evidence'])
        with np.load(model) as z:
            if (_sha256(model)!=str(p['exposed_boot_observations_sha256']) or
                    str(z['source_sha256'])!=rec['source']['sha256'] or str(z['events_sha256'])!=_sha256(events)):
                raise ValueError('Wrong exposed lower-boot source')
            orig=model.parent.with_suffix('.npz')
            if str(z['parameter_sha256'])!=_sha256(orig):raise ValueError('Wrong registered shoe edge geometry')
            shell_reads={key:z[key] for key in ('material','normal','weight','hold','manual','offset')}
        _,_,_,_,shape,source_shell=shell_projection(reg,orig)
        _,_,_,_,_,base_shell=shell_projection(reg,path)
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        steel=np.nan_to_num(z['curve']);confidence=z['quality']
    protected=np.ones(n)
    for flight in event['flights']:
        gap=np.maximum(flight['takeoff'][0]-.08-t,t-flight['landing'][1]-.08)
        protected*=ease(gap/.16)
    # Preserve the verified fast-rotation COM and its sub-exposure dynamics.
    # Grasped and crossed free blades need separate material identity in those turns.
    for h in event['spin_holds']:
        lo,hi=h['range'];protected*=ease(np.maximum(lo-.05-t,t-hi-.05)/.13)
    for h in event.get('lower_body_crop',[]):
        if h.get('both_boots_below_image'):
            lo,hi=h['range'];protected*=ease(np.maximum(lo-t,t-hi)/.14)
    if exclude is not None:
        for lo,hi in exclude:protected*=ease(np.maximum(lo-t,t-hi)/.16)
    scale=cam.info['metres_per_scene_unit']
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def huber_sq(x):return 2*(torch.sqrt(1+x)-1)
    results=[]
    for side in (0,1):
        hip,knee,ankle=1+side,4+side,7+side
        fit_rows=[];manual_gate=np.zeros(n);manual_support=np.zeros(n)
        end_target=np.zeros((n,2));end_strength=np.zeros(n)
        for w in marks['windows']:
            if int(w['side']=='right')!=side:continue
            lo,hi=np.asarray(w['pts_range'])/12800
            envelope=ease((t-lo+.14)/.14)*ease((hi+.14-t)/.14)
            manual_gate=np.maximum(manual_gate,envelope)
            if w['gliding']:manual_support=np.maximum(manual_support,envelope)
            rows=[r for r in w['reads'] if r['role']=='fit']
            fit_rows.extend(rows)
            visible=[r for r in rows if r['feature']=='near_visible_steel']
            if visible:
                indices=np.searchsorted(pts,[r['pts'] for r in visible])
                for i in np.flatnonzero(envelope):
                    # Transport nearby native readings with the *observed* lower
                    # shoe as it moves through the image. The model's projected
                    # endpoint would carry the false rise we are trying to fix.
                    same=(near[indices,side]==near[i,side])&(shots[indices]==shots[i])
                    distance=np.abs(t[indices]-t[i])
                    weights=np.exp(-.5*(distance/.070)**2)*same*(distance<.14)
                    if weights.sum()<.08:continue
                    base_mark=raw[:,side,2,:2] if near[i,side]==3 else raw[:,side,:2,:2].mean(1)
                    if not np.isfinite(base_mark[np.r_[indices,i]]).all():continue
                    offsets=np.array([r['uv'][0] for r in visible])-base_mark[indices]
                    end_target[i]=base_mark[i]+np.average(offsets,axis=0,weights=weights)
                    end_strength[i]=min(1,weights.sum())*envelope[i]
        base=pixel[:,side];w=weight[:,:,side].copy()
        signal=np.zeros(n)
        for col,lag in enumerate(lags):
            residual=np.linalg.norm(base[lag:]-base[:-lag]-delta[lag:,col,side],axis=-1)
            reliable=w[lag:,col,1:]
            error=np.sum(np.minimum(residual[:,1:],18)*reliable,axis=1)/np.maximum(1,reliable.sum(1))
            signal[lag:]=np.maximum(signal[lag:],ease((error-.75)/3)*np.minimum(1,reliable.sum(1)/2))
        close=np.linalg.norm(g[:,side,4]-g[:,1-side,4],axis=1)
        gate=protected*np.maximum(manual_gate,ease((close-.09)/.11)*
                    gaussian_filter1d(maximum_filter1d(np.maximum(signal,quality[:,side]),7),2))
        gate[gate<.0001]=0
        # Pitch uses positive evidence of sustained support, a shortened rail
        # and a lower-boot image boundary. No absolute world ice height target.
        visual=quality[:,side]*ease((np.abs(alignment[:,side])-.69)/.22)
        support=visual*ease((glide[:,side]-.18)/.36)
        support*=ease((close-.10)/.12)
        support=protected*np.maximum(manual_support,gaussian_filter1d(support,1.4))
        if not np.any(gate):continue
        G=T(gate);support=T(support);photo=T(visual*gate*(1-manual_gate))
        denom=G.sum().clamp_min(1)
        old=T(base);ank=T(R[:,ankle]);thigh=T(R[:,hip]);lk=T(local[:,knee])
        arm1=T(p['rest'][knee]-p['rest'][hip]);arm2=T(p['rest'][ankle]-p['rest'][knee])
        orig1=T(j[:,knee]-j[:,hip]);orig2=T(j[:,ankle]-j[:,knee])
        lever=T(g[:,side]-j[:,ankle,None]);world=T(g[:,side])
        _,J=cam.with_jacobian(g[:,side]/scale,np.arange(n));J=T(J/scale)
        outline=None
        if shell_reads is not None:
            s=shell_reads
            ff,kk=np.where((s['weight'][:,side]>0)&~s['hold'][:,side]&(gate[:,None]>0))
            if len(ff):
                leather=s['material'][ff,side,kk]
                normal=s['normal'][ff,side,kk]
                shift=shell_material_shift(shape[side],leather,ff,base_shell[:,side]-source_shell[:,side])
                remainder=s['offset'][ff,side,kk]-(shift*normal).sum(1)
                idx=I(ff);arm=T(np.einsum('nij,nj->ni',R[ff,ankle],leather))
                normal3=(T(normal)[:,None]@J[idx,2]).squeeze(1)
                outline=(idx,arm,normal3,T(remainder),T(s['weight'][ff,side,kk]*gate[ff]),T(s['manual'][ff,side,kk]*gate[ff]))
        readout=T(cam.readout_times(np.arange(n)));row=T(np.clip(base[:,:,1]/1079-.5,-.5,.5))
        half_dt=T(1/(np.roll(t,-1)-np.roll(t,1)));half_dt[[0,-1]]=0
        flex0=T(np.arctan2(local[:,knee,2,1],local[:,knee,1,1]))
        ids=torch.arange(n,device='cuda');end=I(near[:,side])
        obs=T(point[:,side]);img_span=T(span[:,side])
        tracked=T(end_target);tracked_weight=T(end_strength*gate)
        # The complete rigid rail has to fit inside the filmed lower shoe and
        # its visible extensions even when only the short front edge is legible.
        bounds=[b for b in marks.get('end_view_bounds',[]) if int(b['side']=='right')==side]
        bound_frames=[];limits=[];steel_points=[]
        for first,last in zip(bounds,bounds[1:]):
            i,k=np.searchsorted(pts,[first['pts'],last['pts']])
            if not 0<k-i<=8 or shots[i]!=shots[k]:continue
            for h in range(i,k+1):
                u=(t[h]-t[i])/(t[k]-t[i])
                bound_frames.append(h)
                limits.append((1-u)*np.asarray(first['span_x'])+u*np.asarray(last['span_x']))
                steel_points.append((1-u)*np.asarray(first['visible_steel'])+u*np.asarray(last['visible_steel']))
        bi=I(bound_frames);edges=T(np.asarray(limits));visible_uv=T(np.asarray(steel_points))
        xyz=T(steel[:,side]);steel_weight=T(confidence[:,side]*gate)
        mframes=I([np.searchsorted(pts,a['pts']) for a in fit_rows for uv in a['uv']])
        mv=T([uv for a in fit_rows for uv in a['uv']])
        mend=T([a['feature']=='near_visible_steel' for a in fit_rows for uv in a['uv']])
        msigma=T([a['radius_px'] for a in fit_rows for uv in a['uv']])
        steps=[]
        for col,lag in enumerate(lags):
            visible=np.minimum(gate[lag:],gate[:-lag])
            steps.append((int(lag),T(w[lag:,col,1:]*visible[:,None]),T(delta[lag:,col,side,1:])))
        par=torch.nn.Parameter(T(np.zeros((n,7))))
        def pose():
            a=G[:,None]*par
            upper=thigh@axis_angle_to_matrix(a[:,:3])
            bend=axis_angle_to_matrix(torch.stack((a[:,3],0*a[:,3],0*a[:,3]),1))
            shin=upper@lk@bend
            foot=ank@axis_angle_to_matrix(a[:,4:])
            dk=upper@arm1-orig1
            da=dk+shin@arm2-orig2
            dg=da[:,None]+((foot@ank.transpose(1,2)-torch.eye(3,device='cuda'))[:,None]@lever[:,:,:,None]).squeeze(-1)
            velocity=(torch.roll(dg,-1,0)-torch.roll(dg,1,0))*half_dt[:,None,None]
            screen=old+(J@(dg+velocity*(readout[:,None]*row)[:,:,None])[:,:,:,None]).squeeze(-1)
            return a,upper,shin,foot,dk,da,dg,screen
        def segment_distance(curves,points):
            v=points[:,:,None]-curves[:,None,:-1]
            seg=curves[:,1:]-curves[:,:-1]
            alpha=((v*seg[:,None]).sum(-1)/seg.square().sum(-1)[:,None].clamp_min(.01)).clamp(0,1)
            return (v-alpha[:,:,:,None]*seg[:,None]).square().sum(-1).amin(2)
        opt=torch.optim.Adam([par],lr=.008)
        for step in range(210):
            a,upper,shin,foot,dk,da,dg,screen=pose()
            offset=screen-old;close_end=screen[ids,end]
            drift=0
            for lag,trust,flow_uv in steps:
                err=screen[lag:,1:]-screen[:-lag,1:]-flow_uv
                drift+=((trust*huber_sq(err.square().sum(-1)/2.5**2)).sum()/trust.sum().clamp_min(1))*(1 if lag==1 else .66)
            near_delta=close_end-obs
            # The automatic contrast can land on a holder above the runner.
            # It bounds the underside from above; only manual end readings locate it in both directions.
            yerr=torch.relu(-near_delta[:,1]-2.5)+.25*torch.relu(near_delta[:,1]-.12*img_span-3)
            xerr=torch.relu(near_delta[:,0].abs()-.08*img_span-1)
            low=(photo*huber_sq((yerr.square()+.55*xerr.square())/4.5**2)).sum()/photo.sum().clamp_min(1)
            rise=world[:,3,2]+dg[:,3,2]-world[:,5,2]-dg[:,5,2]
            high=torch.relu(rise-.021)
            pitch=(support*high.square()).sum()/support.sum().clamp_min(1)/.025**2
            known=(steel_weight*huber_sq(segment_distance(screen[:,3:],xyz)/3.2**2).mean(1)).sum()/steel_weight.sum().clamp_min(1)
            residual=segment_distance(screen[mframes,3:],mv[:,None])[:,0]
            # In an end view the marked pixel may be slightly up the near end.
            end_error=(close_end[mframes]-mv).square().sum(1)
            manual=huber_sq((residual+.58*mend*end_error)/msigma.square()).mean()
            prior=(G[:,None]*huber_sq(offset.square().sum(2)/4.5**2)).sum()/denom/6
            smooth=(torch.diff(dg,n=2,dim=0).square().sum()/6/.0038**2+
                    torch.diff(dk,n=2,dim=0).square().sum()/.004**2)/denom
            # Restrict new oscillations in the world curve itself, including
            # those caused by rapid camera rotation or weakly observed depth.
            jerk0=torch.diff(world[:,3:],n=3,dim=0).norm(dim=-1)
            jerk=torch.diff((world+dg)[:,3:],n=3,dim=0).norm(dim=-1)
            extra_jerk=(G[1:-2,None]*torch.relu(jerk-jerk0.clamp_min(.0015)).square()).sum()/denom/3/.0028**2
            transported=(tracked_weight*huber_sq((close_end-tracked).square().sum(1)/4.5**2)).sum()/tracked_weight.sum().clamp_min(1)
            loss=1.45*drift+.85*low+1.8*pitch+.58*known+.40*manual+.16*prior+.22*smooth
            loss+=.55*extra_jerk+.62*transported
            if outline is not None:
                idx,arm,normal3,residual,confidence_edge,hand_read=outline
                rotation=foot@ank.transpose(1,2)-torch.eye(3,device='cuda')
                disp=da[idx]+(rotation[idx]@arm[:,:,None]).squeeze(-1)
                shell_error=(disp*normal3).sum(1)-residual
                edge_cost=huber_sq(shell_error.square()/2.8**2)
                loss+=6.5*(confidence_edge*edge_cost).sum()/confidence_edge.sum().clamp_min(1.)
                loss+=.35*(hand_read*edge_cost).sum()/hand_read.sum().clamp_min(1.)
            loss+=.33*dk.square().sum()/denom/.023**2
            if bound_frames:
                rail=screen[bi,3:];u=rail[:,:,0]
                outside=torch.relu(edges[:,0,None]-u)+torch.relu(u-edges[:,1,None])
                surface=segment_distance(rail,visible_uv[:,None])[:,0]
                loss+=.80*huber_sq(outside.square()/3.2**2).mean()+.72*huber_sq(surface/3.2**2).mean()
            loss+=(.18*dk.square().sum()/.028**2+.14*da.square().sum()/.045**2+.10*a.square().sum()/.21**2)/denom
            loss+=2.8*torch.relu(torch.minimum(flex0,0*flex0-.03)-flex0-a[:,3]).square().sum()/denom/.035**2
            opt.zero_grad();loss.backward();opt.step()
            if step in (95,154,189):opt.param_groups[0]['lr']*=.45
            if step%65==0:log(out,'runner_chain_fit',side=side,step=step,loss=float(loss.detach()),image_drift=float(drift.detach()),end_read=float(manual.detach()),heel_pitch=float(pitch.detach()))
        with torch.no_grad():a,upper,shin,foot,_,_,_,_=pose()
        upper,shin,foot=[v.cpu().numpy().astype(float) for v in (upper,shin,foot)]
        active=np.flatnonzero(np.max(np.abs(a.cpu().numpy()),axis=1)>1e-6)
        fixed=np.stack((R[:,0].transpose(0,2,1)@upper,upper.transpose(0,2,1)@shin,shin.transpose(0,2,1)@foot),1)
        new=make_quat(fixed[active]);oldq=q[np.ix_(active,[hip,knee,ankle])]
        q[np.ix_(active,[hip,knee,ankle])]=np.where((oldq*new).sum(-1,keepdims=True)<0,-new,new)
        results.append(len(active))
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q,runner_motion_reads_sha256=_sha256(reads),
                            runner_motion_flow_sha256=_sha256(folder/'runner_material_flow.npz'),
                            runner_endview_evidence_sha256=_sha256(folder/'endview_steel.npz')))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'runner_chain_candidate',path=str(dest),sha256=_sha256(dest),native_feet=results)
    return dest


def review(reference,candidate,reads):
    """Compare the two exact source projections against the same material measurements."""
    from .programme_world_review import distribution, segment_error
    from .programme_world_player import dump
    baseline=reference.with_suffix('')
    notes=json.loads(reads.read_text(encoding='utf8'))
    flow_file=baseline/'runner_material_flow.npz'
    end_file=baseline/'endview_steel.npz'
    with np.load(flow_file) as f,np.load(end_file) as e,np.load(candidate) as p:
        for file,key in ((reads,'runner_motion_reads_sha256'),(flow_file,'runner_motion_flow_sha256'),
                         (end_file,'runner_endview_evidence_sha256')):
            if _sha256(file)!=str(p[key]):raise ValueError('Wrong runner observation file')
        pts=f['pts'];np.testing.assert_array_equal(pts,e['pts'])
        for data in (f,e):
            if (str(data['parameter_sha256'])!=_sha256(reference) or
                    str(data['source_sha256'])!=notes['source_sha256']):raise ValueError('Wrong material source')
        flow=f['flow'];w=f['weight'];lags=f['lags'];near=e['nearer']
        shortened=np.abs(e['alignment'])>.75
    result=dict(source_sha256=notes['source_sha256'],reference_sha256=_sha256(reference),
                parameter_sha256=_sha256(candidate),reads_sha256=_sha256(reads),reads=str(reads),
                flow_sha256=_sha256(flow_file),endview_sha256=_sha256(end_file),frames=len(pts))
    for label,path in [('before',reference),('after',candidate)]:
        audit=json.loads((path.with_suffix('')/'audit.json').read_text(encoding='utf8'))
        if audit['parameter_sha256']!=_sha256(path):raise ValueError('Wrong projected motion')
        shards=sorted(path.with_suffix('').glob('s[0-9][0-9].npz'))
        clocks=[];images=[]
        for file in shards:
            with np.load(file) as z:
                if str(z['source_sha256'])!=notes['source_sha256']:raise ValueError('Wrong projected source')
                clocks.append(z['pts']);images.append(z['skate6_uv'])
        np.testing.assert_array_equal(np.concatenate(clocks),pts)
        uv=np.concatenate(images)
        with np.load(path.with_suffix('')/'errors.npz') as z: world=z['gear']
        rows=[];motion={}
        for window in notes['windows']:
            side=int(window['side']=='right')
            for read in window['reads']:
                i=np.searchsorted(pts,read['pts'])
                if i==len(pts) or pts[i]!=read['pts']:raise ValueError('Missing native runner read')
                marks=np.array(read['uv']);curve=uv[i,side,3:]
                row=dict(pts=read['pts'],side=window['side'],feature=read['feature'],role=read['role'],
                         line_px=float(segment_error(curve,marks)))
                if read['feature']=='near_visible_steel':
                    delta=marks[0]-uv[i,side,near[i,side]]
                    row.update(near_px=float(np.linalg.norm(delta)),above_px=float(delta[1]))
                if window['gliding']:
                    row['heel_minus_pick_cm']=float(100*(world[i,side,3,2]-world[i,side,5,2]))
                rows.append(row)
        for col,lag in enumerate(lags):
            for side,name in enumerate(('left','right')):
                for node,material in ((3,'heel'),(4,'middle'),(5,'pick')):
                    residual=uv[lag:,side,node]-uv[:-lag,side,node]-flow[lag:,col,side,node]
                    seen=w[lag:,col,side,node]>.4
                    for suffix,mask in (('all',seen),('short',seen&shortened[lag:,side])):
                        err=np.linalg.norm(residual[mask],axis=1)
                        motion[f'{name}_{material}_{20*lag}ms_{suffix}']=dict(
                            **distribution(err),over6_px=int(np.sum(err>6)))
        metrics={}
        for role in ('fit','check'):
            for key in ('line_px','near_px','above_px','heel_minus_pick_cm'):
                metrics[role+'_'+key]=distribution([row[key] for row in rows if row['role']==role and key in row])
        result[label]=dict(metrics=metrics,motion=motion,rows=rows)
    dump(candidate.with_suffix('')/'runner_tracking_review.json',result)
    return result


def pivot_about_visible_end(reg,out,path,evidence_path,events,reads,version):
    """Lower an unsupported heel by rotating around the source-visible steel on a glide."""
    from .programme_pivot_motion import ease
    from .programme_world_ik import unit,swing
    from scipy.ndimage import maximum_filter1d
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet;t=fn.times
    notes=json.loads(reads.read_text(encoding='utf8'));activity=json.loads(events.read_text(encoding='utf8'))
    if _sha256(reads)!=str(p['runner_motion_reads_sha256']) or notes['source_sha256']!=doc['source']['sha256']:
        raise ValueError('Mismatched native end-view locations')
    efile=evidence_path.with_suffix('')/'endview_steel.npz'
    if _sha256(efile)!=str(p['runner_endview_evidence_sha256']):raise ValueError('Wrong runner visibility')
    with np.load(efile) as e:
        near=e['nearer'];quality=e['quality'];align=e['alignment'];np.testing.assert_array_equal(pts,e['pts'])
    with np.load(path.with_suffix('')/'errors.npz') as z:glide=z['glide_weight']
    protect=np.ones(len(t))
    for a,b in ([(v['takeoff'][0],v['landing'][1]) for v in activity['flights']]
                +[v['range'] for v in activity['spin_holds']]):
        protect*=ease(np.maximum(a-t,t-b)/.18)
    local=quat_matrices(p['local_quaternion']);j,R,gear,_=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m'])
    q=p['local_quaternion'].copy();counts=[];camera=cam.midpoint['centre']*cam.info['metres_per_scene_unit']
    for s in (0,1):
        hip,knee,ankle=1+s,4+s,7+s;steel=gear[:,s,3:];direction=unit(steel[:,2]-steel[:,0])
        rise=steel[:,0,2]-steel[:,2,2]
        known=np.zeros(len(t))
        for w in notes['windows']:
            if w['gliding'] and int(w['side']=='right')==s:
                a,b=np.asarray(w['pts_range'])*float(p['time_base'][0])/p['time_base'][1]
                known=np.maximum(known,ease((t-a+.10)/.10)*ease((b+.10-t)/.10))
        measured=quality[:,s]*ease((np.abs(align[:,s])-.77)/.15)*ease((glide[:,s]-.30)/.40)
        airborne=gear[:,1-s,3:,2].min(1)-steel[:,:,2].min(1)
        measured*=ease((airborne-.06)/.08)
        strength=protect*np.maximum(known,.65*gaussian_filter1d(maximum_filter1d(measured,5),2))
        # Let the rocker retain a modest pitch. This is a relative change on
        # photographed glides, without a height target for either blade end.
        length=np.linalg.norm(steel[:,2]-steel[:,0],axis=1)
        rotation=np.maximum(0,-np.arcsin(direction[:,2].clip(-1,1))-np.arcsin(np.minimum(.024/length,.98)))
        angles=gaussian_filter1d(strength*rotation,1.6)*protect
        wanted=unit(np.cross(direction,[0.,0.,1.]))*angles[:,None]
        turn=Rotation.from_rotvec(wanted).as_matrix()
        idx=np.arange(len(t));pivot=gear[idx,s,near[:,s]]
        arm=j[:,ankle]-pivot;move=(turn@arm[:,:,None]).squeeze(-1)-arm
        # The near end can slide a little along its own camera ray with zero
        # first-order image shift. Use this freedom to preserve leg reach.
        reach=j[:,ankle]-j[:,hip];ray=unit(pivot-camera)
        along=(unit(reach)*ray).sum(1);radial=(unit(reach)*move).sum(1)
        depth=np.clip(-radial*along/(along**2+.16**2),-.045,.045)
        move+=ray*gaussian_filter1d(depth,1.4)[:,None]
        steer=swing(reach,reach+move)
        thigh=j[:,knee]-j[:,hip];shin=j[:,ankle]-j[:,knee];pole=unit(np.cross(thigh,shin))
        l1=np.linalg.norm(thigh,axis=1);l2=np.linalg.norm(shin,axis=1)
        bend=np.arccos((unit(thigh)*unit(shin)).sum(1).clip(-1,1))
        distance=np.linalg.norm(reach+move,axis=1)
        target=np.arccos(((distance**2-l1**2-l2**2)/(2*l1*l2)).clip(-1,1))
        delta=gaussian_filter1d(np.clip(target-bend,-.17,.17),1.6)*ease((bend-.035)/.12)*protect
        delta=np.maximum(delta,-np.maximum(0,bend-.025))
        def tilt(flex):return np.arctan2(l2*np.sin(flex),l1+l2*np.cos(flex))
        change=tilt(bend+delta)-tilt(bend)
        upper=steer@Rotation.from_rotvec(-pole*change[:,None]).as_matrix()@R[:,hip]
        lower=steer@Rotation.from_rotvec(pole*(delta-change)[:,None]).as_matrix()@R[:,knee]
        active=np.flatnonzero((np.abs(angles)+np.abs(delta)+np.linalg.norm(move,axis=1))>1.e-5)
        counts.append(len(active))
        if not len(active):continue
        matrices=np.stack((R[:,0].transpose(0,2,1)@upper,upper.transpose(0,2,1)@lower,
                           lower.transpose(0,2,1)@turn@R[:,ankle]),1)
        slots=np.ix_(active,[hip,knee,ankle]);old=q[slots];new=make_quat(matrices[active])
        q[slots]=np.where(np.sum(old*new,axis=2,keepdims=True)<0,-new,new)
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'native_glide_heel_pivot',parent=_sha256(path),parameter_sha256=_sha256(dest),frames=counts)
    return dest
