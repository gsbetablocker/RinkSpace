"""Fit a rigid planted runner to the visible white cuff and turning steel."""
import json

import cv2
import numpy as np
from scipy.interpolate import BSpline, CubicHermiteSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _official_frames, _sha256
from .programme_held_pose import blend_rotation, ease
from .programme_seed import log, write_packet
from .programme_skin_outline import source_mask
from .programme_world_fit import calibration
from .programme_world_ik import planted_leg, unit
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices
from .programme_world_player import equipment


def _shoe_basis(forward, up):
    along=unit(forward)
    across=unit(np.cross(up,along))
    return np.stack((along,across,np.cross(along,across)),-1)


def _world_orientations(mount):
    yaw=np.linspace(-np.pi,np.pi,48,endpoint=False)
    pitch=np.deg2rad([-8.,0.,8.])
    roll=np.deg2rad([-18.,-9.,0.,9.,18.])
    angles=np.stack(np.meshgrid(yaw,pitch,roll,indexing='ij'),-1).reshape(-1,3)
    local=_shoe_basis(mount[5]-mount[3],mount[0]-mount[3:6].mean(0))
    headings=Rotation.from_euler('ZYX',angles).as_matrix()@local.T
    return yaw,angles,headings


def _project(points, camera, i, scale):
    transformed=(points-camera['centre'][i]*scale)@camera['rotation'][i].T
    x,y=np.moveaxis(transformed[...,:2]/transformed[...,2:],-1,0)
    r=x*x+y*y
    k1,k2,p1,p2=(camera[k][i] for k in ('k1','k2','p1','p2'))
    radial=1+r*(k1+r*k2)
    u=camera['fx'][i]*(x*radial+2*p1*x*y+p2*(r+2*x*x))+camera['cx'][i]
    v=camera['fy'][i]*(y*radial+p1*(r+2*y*y)+2*p2*x*y)+camera['cy'][i]
    return np.stack((u,v),-1)


def fit_cuff(reg,out,path,reference,reads,version):
    """Estimate one leather height from resolved side views of this pair of boots."""
    from .segment_mass_proxy import tetraVolumeProperties
    rec,pts,_,camera=calibration(reg)
    source=json.loads(reads.read_text(encoding='utf8'));motion=ProgrammeMotion(reference)
    base=ProgrammeMotion(path);packet=dict(base.packet)
    for key in ('source_sha256','camera_sha256','pts','time_base','rest','mount_local_m','boot_shell_local_m'):
        np.testing.assert_array_equal(packet[key],motion.packet[key])
    if rec['source']['sha256']!=source['source_sha256'] or source['source_sha256']!=str(packet['source_sha256']):
        raise ValueError('Different source for the visible leather')
    np.testing.assert_array_equal(source['time_base'],packet['time_base'])
    scale=camera.info['metres_per_scene_unit'];groups={}
    for read in source['rows']:
        rail=np.asarray(read['visible_rail'])
        if read['role']!='fit' or not read['toe_screen_sign'] or np.ptp(rail[:,0])<55:continue
        i=np.searchsorted(pts,read['pts']);side=int(read['side']=='right')
        if pts[i]!=read['pts'] or camera.shot_ids[i]!=read['shot']:raise ValueError('Different cuff exposure')
        state=motion(motion.times[i:i+1])
        uv,jac=camera.with_jacobian(state['skates'][:,side]/scale,np.array([i]))
        correction=(read['collar']-rail.mean(0))-(uv[0,0]-uv[0,3:].mean(0))
        up=jac[0,0]@state['rotations'][0,7+side,:,1]/scale
        groups.setdefault((read['shot'],side),[]).append(correction@up/(up@up))
    if not groups:raise ValueError('No resolved side views of the cuff and steel')
    shift=float(np.median([np.median(v) for v in groups.values()]))
    shell=packet['boot_shell_local_m'].copy();mount=packet['mount_local_m'].copy()
    shell[:,[4,5,11,12],1]+=shift
    shell[:,[3,10],1]+=.16*shift
    shell[:,[6,13],1]+=.36*shift
    mount[:,0,1]+=shift
    packet.update(mount_local_m=mount,boot_shell_local_m=shell,filmed_cuff_height_shift_m=shift,
                  filmed_cuff_reads_sha256=_sha256(reads),filmed_cuff_pose_sha256=_sha256(reference))
    if 'relative_mass_per_skate' in packet:
        np.testing.assert_array_equal(packet['mass_ids'][-2:],[7,8])
        mass=[tetraVolumeProperties(gear) for gear in equipment(packet)]
        packet['mass_offsets']=packet['mass_offsets'].copy();packet['mass_inertia']=packet['mass_inertia'].copy()
        packet['mass_offsets'][-2:]=[m[1] for m in mass];packet['mass_inertia'][-2:]=[m[2] for m in mass]
    dest=path.with_name(version+'.npz');write_packet(dest,**packet)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'cuff_height_from_side_views',parent=_sha256(path),added_height_m=shift,
        group_medians_m={str(k):float(np.median(v)) for k,v in groups.items()})
    return dest


def _source_patch(frame, matte, roi, expected):
    """Locate the skin-to-white transition and the visible lower boot boundary."""
    size=272
    origin=np.rint(expected-[size/2,62]).astype(int)
    M=np.array([[1.,0.,-origin[0]],[0.,1.,-origin[1]]])
    patch=cv2.warpAffine(frame,M,(size,226),borderMode=cv2.BORDER_REPLICATE)
    shrink=len(matte)/roi[2]
    mat=np.array([[1/shrink,0.,roi[0]-origin[0]],[0.,1/shrink,roi[1]-origin[1]]])
    mask=cv2.warpAffine(matte,mat,(size,226),flags=cv2.INTER_NEAREST)
    blue,green,red=cv2.split(cv2.GaussianBlur(patch,(5,5),1.4).astype('float32'))
    chroma=red-blue
    # Estimate the local ice colour on both sides of the ankle. The transition
    # can disappear against a warm reflection, in which case the prior remains.
    chroma-=np.median(np.c_[chroma[:,:28],chroma[:,-28:]],axis=1)[:,None]
    residual=chroma[:-12]-chroma[12:]
    response=cv2.boxFilter(residual,-1,(19,5))
    yy,xx=np.indices(response.shape)
    prior=(expected-origin)-[0.,6.]
    score=response-.045*(xx-prior[0])**2-.035*(yy-prior[1])**2
    y,x=np.unravel_index(score.argmax(),score.shape)
    cuff=expected.copy()
    if response[y,x]>5:
        above=chroma[max(0,y-9):y+1].mean(0)
        ids=np.arange(max(0,x-30),min(size,x+31))
        weights=np.maximum(above[ids]-.35*max(5.,above[x]),0.)
        centre=np.average(ids,weights=weights) if weights.sum() else x
        cuff=origin+np.array([centre,y+6.])
    grey=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype('float32')
    grey-=np.median(np.c_[grey[:,:24],grey[:,-24:]],axis=1)[:,None]
    dy=cv2.Sobel(cv2.GaussianBlur(grey,(3,3),.85),cv2.CV_32F,0,1,ksize=3,scale=.125)
    edge=dy>max(.8,float(np.percentile(dy,88)))
    distance=cv2.distanceTransform((~edge).astype('uint8'),cv2.DIST_L2,5)
    return origin,cuff,mask,distance


def _boot_asymmetry(photo,cuff,height):
    """Measure the lower leather profile relative to its cuff and the surrounding ice."""
    y,x=np.mgrid[:32,:64].astype('float32')
    x=cuff[0]+(x-31.5)*height/26
    y=cuff[1]+(.015+y/32)*height
    patch=cv2.remap(photo,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
    blue,green,red=patch.transpose(2,0,1)
    features=[]
    for signal in (.24*red+.55*green+.21*blue,red-blue):
        signal-=np.median(np.c_[signal[:,:5],signal[:,-5:]],axis=1)[:,None]
        signal=gaussian_filter(signal,.95)
        signal=np.clip(signal/max(2.,np.percentile(abs(signal),88)),-2.5,2.5)
        profile=cv2.resize(signal,(20,12),interpolation=cv2.INTER_AREA)
        features.append((profile-profile[:,::-1])[:,:10])
    return np.asarray(features).ravel()


def _signed_profiles(registration,observations):
    rows=sorted((r for r in observations if r['role']=='fit'),key=lambda r:r['pts'])
    ticks=np.array([r['pts'] for r in rows])
    features=[];extent=[]
    for r,(tick,photo) in zip(rows,_official_frames(registration['source']['path'],ticks),strict=True):
        if tick!=r['pts']:raise ValueError('Missing filmed boot profile')
        rail=np.asarray(r['visible_rail'])
        height=rail[:,1].mean()-r['collar'][1]
        if height<=0:raise ValueError('Support cuff must appear above its runner')
        features.append(_boot_asymmetry(photo,r['collar'],height))
        extent.append(r['toe_screen_sign']*np.ptp(rail[:,0])/height)
    features=np.array(features)
    gram=features@features.T
    return features.T@np.linalg.solve(gram+.45*np.mean(np.diag(gram))*np.eye(len(rows)),extent)


def _measure_action(registration, out, motion, camera, indices, side, observations, yaw, angles, rotations,profile):
    cam=camera.midpoint
    scale=camera.info['metres_per_scene_unit']
    ticks=motion.packet['pts'][indices]
    mount=motion.packet['mount_local_m'][side]
    transformed=np.einsum('mij,vj->mvi',rotations,mount)
    shell=np.einsum('mij,vj->mvi',rotations,equipment(motion.packet)[side,:14])
    state=motion(motion.times[indices])
    source_uv=camera.project(state['skates'][:,side]/scale,indices)
    expected=source_uv[:,0].copy()
    height=source_uv[:,[3,5],1].mean(1)-expected[:,1]
    anchors={r['pts']:r for r in observations if r['role']=='fit' and ticks[0]<=r['pts']<=ticks[-1]}
    anchor_rows=np.searchsorted(ticks,sorted(anchors))
    if not len(anchor_rows):raise ValueError('A filmed support action requires fitting exposures')
    corrections=np.array([anchors[ticks[k]]['collar'] for k in anchor_rows])-expected[anchor_rows]
    expected+=np.stack([np.interp(np.arange(len(ticks)),anchor_rows,v) for v in corrections.T],axis=1)
    heights=np.array([np.mean(anchors[ticks[k]]['visible_rail'],axis=0)[1]-anchors[ticks[k]]['collar'][1] for k in anchor_rows])
    height+=np.interp(np.arange(len(ticks)),anchor_rows,heights-height[anchor_rows])
    height=np.clip(height,.7*min(heights),1.3*max(heights))
    with np.load(source_mask(out,camera.shot_ids[indices[0]])) as z:
        ix=np.searchsorted(z['pts'],ticks)
        np.testing.assert_array_equal(z['pts'][ix],ticks)
        masks,rois=z['mask_bits'][ix],z['roi'][ix]
    score=[];positions=[];preferences=[]
    along=np.linspace(0,1,11)[None,:,None]
    raw=_official_frames(registration['source']['path'],ticks)
    for row,(i,(tick,frame)) in enumerate(zip(indices,raw,strict=True)):
        if tick!=ticks[row]:raise ValueError('Missing original support exposure')
        mask=np.unpackbits(masks[row],axis=1)
        origin,cuff,mask,distance=_source_patch(frame,mask,rois[row],expected[row])
        anchor=anchors.get(tick)
        if anchor is not None:cuff=np.asarray(anchor['collar'],float)
        ankle=np.broadcast_to(state['joints'][row,7+side],(len(angles),3)).copy()
        ankle[:,2]=.0004-transformed[:,3:,2].min(1)
        points=ankle[:,None]+transformed
        uv=_project(points,cam,i,scale)-origin
        # Compare horizontal extent of the lower white shell and steel. The
        # full source matte is not reliable if it ended at the cuff or includes a second shoe.
        h=height[row];floor_prior=(cuff-origin)[1]+h
        band_y,band_x=np.indices(mask.shape)
        band=(band_y>(cuff-origin)[1]+.64*h)&(band_y<floor_prior+.22*h)&(abs(band_x-(cuff-origin)[0])<1.28*h)
        sy,sx=np.where(mask.astype(bool)&band)
        visible=False
        if len(sx)>24:
            left,right=np.percentile(sx,[1,99]);floor=np.percentile(sy,98)
            visible=(7<right-left<1.85*h and abs(floor-floor_prior)<.20*h)
        # The camera sees the ice at a shallow angle. Inverting a noisy cuff
        # alone moves the athlete metres along the viewing ray. Combine steel
        # and cuff pixels on the ice plane with the existing metric trajectory.
        plane=_project(points[:1,:1]+np.eye(3)[:2]*.01,cam,i,scale)[0]-uv[0,0]-origin
        plane=plane.T/.01
        residual=(cuff-origin)-uv[:,0]
        weight=1.
        midpoint=uv[:,[3,5]].mean(1)
        if anchor is not None:
            residual+=2.5*(np.mean(anchor['visible_rail'],axis=0)-origin-midpoint);weight+=2.5
        elif visible:
            residual+=.9*(np.array([.5*(left+right),floor])-midpoint);weight+=.9
        normal=weight*plane.T@plane+np.eye(2)*(9./.12)**2
        shift=np.linalg.solve(normal,plane.T@residual.T).T
        ankle[:,:2]+=shift
        uv=_project(ankle[:,None]+transformed,cam,i,scale)-origin
        line=np.concatenate([uv[:,k:k+1]+along*(uv[:,k+1:k+2]-uv[:,k:k+1]) for k in (3,4)],1)
        xy=np.rint(line).astype(int);xx=xy[:,:,0].clip(0,distance.shape[1]-1);yy=xy[:,:,1].clip(0,distance.shape[0]-1)
        cost=.75*np.mean(np.minimum(distance[yy,xx],15.)**2/4.**2,axis=1)
        signed=float(_boot_asymmetry(frame,cuff,h)@profile)
        span=(uv[:,5,0]-uv[:,3,0])/h
        # The left/right asymmetry of the leather identifies the toe through
        # a side view; keep the image contribution weak when it is end-on.
        cost+=3.2*(np.sqrt(1+((span-signed)/.24)**2)-1)
        cost+=5*np.clip((abs(signed)-.18)/.55,0.,1.)*(np.maximum(0.,-np.sign(signed)*span)/.5)**2
        cost+=.35*np.sum(((uv[:,0]+origin-cuff)/8.)**2,axis=1)+.25*np.sum((shift/.09)**2,axis=1)
        if visible:
            lo=uv[:,3:,0].min(1);hi=uv[:,3:,0].max(1)
            cost+=.55*((lo-left)**2+(hi-right)**2)/10.**2
            cost+=.8*((np.median(line[:,:,1],1)-floor)/8.)**2
        if anchor is not None:
            read=np.asarray(anchor['visible_rail'])-origin
            errors=np.linalg.norm(line[:,:,None]-read[None,None],axis=3).min(1)
            cost+=4*np.mean((errors/4.5)**2,axis=1)
            cost+=1.6*((np.ptp(uv[:,[3,5],0],axis=1)-np.ptp(read[:,0]))/8.)**2
            sign=anchor['toe_screen_sign']
            if sign:cost+=3*(np.maximum(0.,4.-sign*(uv[:,5,0]-uv[:,3,0]))/5.)**2
        # A planted runner may lean and rock. Keep the shell off the ice and
        # prefer smaller lean when the white-on-white image supplies no direction.
        low=ankle[:,2]+shell[:,:,2].min(1)
        cost+=(np.maximum(0.,.002-low)/.002)**2
        cost+=.45*(angles[:,1]/.12)**2+.34*(angles[:,2]/.24)**2
        cost=cost.reshape(len(yaw),-1)
        pick=np.argmin(cost,axis=1)
        native=np.arange(len(yaw))*cost.shape[1]+pick
        score.append(cost[np.arange(len(yaw)),pick])
        positions.append(ankle[native])
        preferences.append(native)
    scores=np.array(score);positions=np.array(positions);preferences=np.array(preferences)
    # Choose the direction through end-on views using the observed trunk rotation
    # and neighbouring ground positions. The supporting foot can turn relative to the trunk.
    lateral=state['joints'][:,2]-state['joints'][:,1]
    heading=np.unwrap(np.arctan2(lateral[:,1],lateral[:,0]))
    travel=yaw[None,:]-yaw[:,None]
    parents=np.zeros(scores.shape,int);cost=scores[0]
    for i in range(1,len(scores)):
        yaw_step=np.angle(np.exp(1j*(travel-(heading[i]-heading[i-1]))))
        reach=np.linalg.norm(positions[i,None]-positions[i-1,:,None],axis=2)
        trans=(yaw_step/.15)**2+.5*(reach/.037)**2
        options=cost[:,None]+trans;parents[i]=options.argmin(0);cost=options.min(0)+scores[i]
    pick=np.empty(len(scores),int);pick[-1]=cost.argmin()
    for i in range(len(scores)-1,0,-1):pick[i-1]=parents[i,pick[i]]
    chosen=preferences[np.arange(len(pick)),pick]
    orientation=angles[chosen].copy()
    orientation[:,0]=np.unwrap(orientation[:,0])
    orientation=gaussian_filter1d(orientation,1.1,axis=0,mode='nearest')
    local=_shoe_basis(mount[5]-mount[3],mount[0]-mount[3:6].mean(0))
    turn=Rotation.from_euler('ZYX',orientation).as_matrix()@local.T
    relative=turn@mount.T
    base=state['joints'][:,7+side]
    ankle=base+gaussian_filter1d(positions[np.arange(len(pick)),pick]-base,2.2,axis=0,mode='nearest')
    ankle[:,2]=.0004-relative[:,2,3:].min(1)
    return ankle,turn


def fit(reg,out,path,plants,reads,version,*,posture_reference=None,turn_reads=None):
    rec,pts,_,camera=calibration(reg)
    motion=ProgrammeMotion(path);packet=motion.packet
    support=json.loads(plants.read_text(encoding='utf8'))
    notes=json.loads(reads.read_text(encoding='utf8'))
    for doc in (support,notes):
        if doc['source_sha256']!=rec['source']['sha256'] or doc['source_sha256']!=str(packet['source_sha256']):
            raise ValueError('Wrong original film for the support blade')
        np.testing.assert_array_equal(doc['time_base'],packet['time_base'])
    np.testing.assert_array_equal(packet['pts'],pts)
    observations=notes['rows']
    events=support['spins']
    if turn_reads is not None:
        turn=json.loads(turn_reads.read_text(encoding='utf8'))
        if turn['source_sha256']!=str(packet['source_sha256']):raise ValueError('Different source for the support turn')
        np.testing.assert_array_equal(packet['time_base'],turn['time_base'])
        observations=observations+turn['rows']
        restricted=[]
        for window in turn['windows']:
            event,=[e for e in events if e['name']==window['action']]
            a,b=window['range']
            if not any(g['side']==window['side'] and g['range'][0]<=a<b<=g['range'][1] for g in event['ground']):
                raise ValueError('Support turn outside its filmed contact interval')
            restricted.append(dict(event,ground=[window]))
        events=restricted
    profile=_signed_profiles(rec,observations)
    reference=ProgrammeMotion(posture_reference).packet if posture_reference is not None else None
    if reference is not None:
        for key in ('pts','time_base','camera_sha256','source_sha256','rest','betas'):
            np.testing.assert_array_equal(packet[key],reference[key])
    q=packet['local_quaternion'].copy();root=packet['pelvis_world_m'].copy();report=[]
    for event in sorted(events,key=lambda item:item['ground'][0]['range'][0]):
        marks=[r for r in observations if r['action']==event['name']]
        for anchor in event['ground']:
            a,b=anchor['range'];side=int(anchor['side']=='right')
            if any(r['side']!=anchor['side'] or r['shot']!=event['shot'] for r in marks):
                raise ValueError('Wrong side or camera for a planted runner')
            ix=np.flatnonzero((motion.times>=a-1e-8)&(motion.times<=b+1e-8))
            if np.any(camera.shot_ids[ix]!=event['shot']):raise ValueError('Support crosses a camera cut')
            yaw,angles,rotations=_world_orientations(packet['mount_local_m'][side])
            ankle,turn=_measure_action(rec,out,motion,camera,ix,side,marks,yaw,angles,rotations,profile)
            rows=np.flatnonzero((motion.times>=a-.12)&(motion.times<=b+.12)&(camera.shot_ids==event['shot']))
            t=motion.times[rows];at=np.clip(rows-ix[0],0,len(ix)-1)
            gain=ease((t-a+.12)/.12)*ease((b+.12-t)/.12)
            local=quat_matrices(q[rows]);j,R,_,_=evaluate_fk(root[rows],local,packet,packet['mount_local_m'])
            hip,knee,boot=1+side,4+side,7+side
            origin=motion(motion.times[ix]);base_ankle=origin['joints'][:,boot]
            original=motion(t)
            move=(original['joints'][:,boot]+(ankle-base_ankle)[at]-j[:,boot])*gain[:,None]
            relative_rot=origin['rotations'][:,boot].swapaxes(1,2)@turn
            target_rotation=blend_rotation(R[:,boot],original['rotations'][:,boot]@relative_rot[at],gain[:,None])
            ray=unit(j[:,boot]-camera.midpoint['centre'][rows]*camera.info['metres_per_scene_unit'])
            depth=(move*ray).sum(1,keepdims=True)*ray
            # The film fixes the ice position. Move the body along the camera
            # ray first, then use the knee for the remaining image-plane shift.
            common=gaussian_filter1d(depth+.28*(move-depth),1.7,axis=0,mode='nearest')*gain[:,None]
            h,k,_=planted_leg(local,R,j,packet['rest'],side,common-move,keep_knee_branch=True)
            if reference is not None:
                stance=quat_matrices(reference['local_quaternion'][rows][:,[hip,knee]])
                h,k=np.moveaxis(blend_rotation(local[:,[hip,knee]],stance,gain[:,None,None]),1,0)
            shank=R[:,0]@h@k
            local[:,hip],local[:,knee],local[:,boot]=h,k,shank.swapaxes(1,2)@target_rotation
            after=evaluate_fk(root[rows]+common,local,packet,packet['mount_local_m'])[0]
            common+=j[:,boot]+move-after[:,boot]
            root[rows]+=common
            new=make_quat(local[:,[hip,knee,boot]])
            old=q[np.ix_(rows,[hip,knee,boot])]
            q[np.ix_(rows,[hip,knee,boot])]=np.where((new*old).sum(2,keepdims=True)<0,-new,new)
            report.append(dict(action=event['name'],native=len(ix),peak_root_shift_m=float(np.linalg.norm(common,axis=1).max())))
            log(out,'filmed_planted_runner',**report[-1])
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(2)<0,-1.,1.),axis=0)[:,:,None]
    dest=path.with_name(version+'.npz')
    update=dict(local_quaternion=q,pelvis_world_m=root,filmed_support_rail_parent_sha256=_sha256(path),
                filmed_support_rail_sha256=_sha256(reads))
    if posture_reference is not None:update['support_posture_reference_sha256']=_sha256(posture_reference)
    if turn_reads is not None:update['filmed_support_turn_sha256']=_sha256(turn_reads)
    write_packet(dest,**dict(packet,**update))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    return dest


def fit_ice_track(reg,out,path,reads,version):
    """Triangulate filmed support fragments with the ice and fit a continuous metric translation."""
    rec,pts,_,camera=calibration(reg)
    motion=ProgrammeMotion(path);packet=motion.packet
    doc=json.loads(reads.read_text(encoding='utf8'))
    if (doc['source_sha256']!=str(packet['source_sha256']) or rec['source']['sha256']!=doc['source_sha256']
            or rec['camera']['sha256']!=str(packet['camera_sha256'])):
        raise ValueError('The support track belongs to another camera or film')
    np.testing.assert_array_equal(doc['time_base'],packet['time_base'])
    np.testing.assert_array_equal(pts,packet['pts'])
    scale=camera.info['metres_per_scene_unit'];offset=np.zeros((len(pts),2))
    for shot in sorted({r['shot'] for r in doc['rows']}):
        rows=[r for r in doc['rows'] if r['shot']==shot and r['role']=='fit']
        ii=np.searchsorted(pts,[r['pts'] for r in rows])
        np.testing.assert_array_equal(pts[ii],[r['pts'] for r in rows])
        if np.any(camera.shot_ids[ii]!=shot):raise ValueError('Wrong camera for the support-track measurements')
        sides=np.array([r['side']=='right' for r in rows],int)
        t=motion.times;times=t[ii];inds=np.flatnonzero((camera.shot_ids==shot)&(t>=min(times)-2.1)&(t<=max(times)+2.1))
        knot_spacing=.36
        knots=np.arange(t[inds[0]]-3*knot_spacing,t[inds[-1]]+4*knot_spacing,knot_spacing)
        basis=BSpline.design_matrix(t[inds],knots,3).toarray()
        n=basis.shape[1];observed=basis[ii-inds[0]]
        coeff=np.zeros((n,2))
        state=motion(times);gear=state['skates'][np.arange(len(ii)),sides]
        # A visible fragment can end anywhere on the runner. Its normal and the
        # cuff constrain position more tightly than its midpoint along the steel.
        actual=np.array([r['visible_rail'] for r in rows],float)
        centre=actual.mean(1);cuff=np.array([r['collar'] for r in rows],float)
        along=actual[:,1]-actual[:,0];along/=np.linalg.norm(along,axis=1,keepdims=True).clip(.01)
        across=np.column_stack((-along[:,1],along[:,0]))
        target=np.stack((cuff,centre),axis=1);nodes=np.stack((gear[:,0],gear[:,[3,5]].mean(1)),axis=1)
        dr=np.diff(np.eye(n),axis=0);dd=np.diff(dr,axis=0)
        ends=basis[[0,1,-2,-1]]
        penalty=np.kron(np.vstack((np.eye(n)/6,dr/(knot_spacing*1.2),
                                   dd/(knot_spacing**2*2.),ends/.012)),np.eye(2))
        for _ in range(7):
            shift=observed@coeff
            xyz=nodes+np.pad(shift,((0,0),(0,1)))[:,None]
            uv,J=camera.with_jacobian(xyz/scale,ii)
            J=J[:,:,:,:2]/scale;delta=target-uv
            error=np.column_stack((delta[:,0]/8.,(delta[:,1]*across).sum(1)/4.,
                                   (delta[:,1]*along).sum(1)/14.))
            derivative=np.concatenate((J[:,0]/8.,np.einsum('ri,rij->rj',across,J[:,1])[:,None]/4.,
                                       np.einsum('ri,rij->rj',along,J[:,1])[:,None]/14.),axis=1)
            weight=(1+(error/2.5)**2)**-.25
            A=(observed[:,None,:,None]*derivative[:,:,None,:]*weight[:,:,None,None]).reshape(-1,2*n)
            update=np.linalg.lstsq(np.vstack((A,penalty)),np.r_[(weight*error).ravel(),-penalty@coeff.ravel()],rcond=None)[0]
            coeff+=update.reshape(n,2)
        correction=basis@coeff
        # The whole-body trajectory and its first derivative join the original
        # on each side of the photographed support runs.
        fade=ease((t[inds]-t[inds[0]])/.55)*ease((t[inds[-1]]-t[inds])/.55)
        offset[inds]=correction*fade[:,None]
        log(out,'ice_track_from_visible_steel',shot=shot,fit_rows=len(rows),
            peak_shift_m=float(np.max(np.linalg.norm(offset[inds],axis=1))))
    root=packet['pelvis_world_m'].copy();root[:,:2]+=offset
    changed=dict(pelvis_world_m=root,ice_track_reads_sha256=_sha256(reads),ice_track_parent_sha256=_sha256(path))
    if 'mass_plane_position_m' in packet:
        changed.update(mass_plane_position_m=packet['mass_plane_position_m']+offset,
                       mass_plane_velocity_m_s=packet['mass_plane_velocity_m_s']+np.gradient(offset,motion.times,axis=0))
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(packet,**changed))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    return dest


def _supported_heights(times,heights,ceiling,gravity=9.80665):
    """Bound downward acceleration under a reachable height at every exposure."""
    t=times-times[0]
    cap=np.minimum(heights,ceiling)+.5*gravity*t**2
    # z'' >= -g iff z + gt²/2 is convex. Its greatest convex minorant
    # adjusts the high side of an impossible reversal under a reach bound.
    hull=[]
    for i in range(len(t)):
        while len(hull)>1:
            a,b=hull[-2:]
            if (cap[b]-cap[a])*(t[i]-t[b]) <= (cap[i]-cap[b])*(t[b]-t[a]):break
            hull.pop()
        hull.append(i)
    return np.interp(t,t[hull],cap[hull])-.5*gravity*t**2


def fit_support_load(reg,out,path,plants,version):
    """Fit the body's supported mass height while preserving each grounded rigid skate."""
    from .programme_boot_ground import heights as boot_heights
    rec,pts,_,camera=calibration(reg)
    m=ProgrammeMotion(path);p=m.packet;t=m.times
    support=json.loads(plants.read_text(encoding='utf8'))
    if (support['source_sha256']!=str(p['source_sha256']) or rec['source']['sha256']!=support['source_sha256']
            or rec['camera']['sha256']!=str(p['camera_sha256'])):
        raise ValueError('Different film or ice camera for the supported mass')
    np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(support['time_base'],p['time_base'])
    root=p['pelvis_world_m'].copy();quats=p['local_quaternion'].copy();changes=[]
    for shot in sorted(set(v['shot'] for v in support['spins'])):
        holds=[h for e in support['spins'] if e['shot']==shot for h in e['ground']]
        start=min(h['range'][0] for h in holds);stop=max(h['range'][1] for h in holds)
        ids=np.flatnonzero((camera.shot_ids==shot)&(t>=start-.45)&(t<=stop+.45))
        tt=t[ids];loc=quat_matrices(quats[ids])
        j,R,_,com=evaluate_fk(root[ids],loc,p,p['mount_local_m'])
        shell,steel,_=boot_heights(m,tt);height=np.minimum(shell,steel)
        lock=ease((.10-height)/.085)
        engaged=np.zeros(len(ids))
        for hold in holds:
            a,b=hold['range'];s=int(hold['side']=='right')
            envelope=ease((tt-a+.24)/.23)*ease((b+.24-tt)/.23)
            lock[:,s]=np.maximum(lock[:,s],envelope)
            engaged=np.maximum(engaged,envelope)
        def stance(dz):
            move=np.zeros_like(com);move[:,2]=dz
            local=loc.copy()
            for s in (0,1):
                hip,knee,ankle=1+s,4+s,7+s
                h,k,boot=planted_leg(loc,R,j,p['rest'],s,move*lock[:,s,None],keep_knee_branch=True)
                local[:,hip],local[:,knee],local[:,ankle]=h,k,boot
            xyz,_,_,mass=evaluate_fk(root[ids]+move,local,p,p['mount_local_m'])
            return local,mass[:,2],xyz[:,[7,8]]
        # Near a straight supporting leg the upper reach is finite. Derive
        # it from the current two-link hinge plane and its fixed ankle.
        upper=np.full(len(ids),.12)
        for s in (0,1):
            hip,knee,ankle=1+s,4+s,7+s;L=p['rest'][knee]-p['rest'][hip];B=p['rest'][ankle]-p['rest'][knee]
            line=j[:,hip]-j[:,ankle]
            u=(loc[:,knee].transpose(0,2,1)@L)
            reach2=L@L+B@B+2*(u[:,0]*B[0]+np.linalg.norm(u[:,1:],axis=1)*np.linalg.norm(B[1:]))
            allowance=np.sqrt(np.maximum(0,reach2-(line[:,:2]**2).sum(1)))-line[:,2]
            upper=np.minimum(upper,np.where(lock[:,s]>.01,np.maximum(0.,allowance-.001)/lock[:,s].clip(.01),.12))
        _,zmax,_=stance(upper)
        z=com[:,2];smoothed=gaussian_filter1d(z,1.55,mode='nearest')
        target=_supported_heights(tt,smoothed,zmax-.0001,gravity=8.)
        target=gaussian_filter1d(target,1.,mode='nearest')
        target=_supported_heights(tt,target,zmax-.0001,gravity=8.)
        target=z+engaged*(target-z)
        lo=np.full(len(ids),-.15);hi=upper.copy()
        for _ in range(17):
            mid=.5*(lo+hi);_,value,_=stance(mid)
            lo=np.where(value<target,mid,lo);hi=np.where(value>=target,mid,hi)
        dz=np.where(engaged>0,.5*(lo+hi),0.)
        local,real,ankles=stance(dz)
        locked=lock>.99999
        held_error=np.linalg.norm(ankles-j[:,[7,8]],axis=2)[locked]
        if held_error.size and held_error.max()>.002:
            raise ValueError('The supported mass fit lost a locked ankle')
        active=engaged>0;edit=[1,2,4,5,7,8]
        fitted=make_quat(local[:,edit]);old=quats[np.ix_(ids,edit)]
        fitted=np.where((fitted*old).sum(2,keepdims=True)<0,-fitted,fitted)
        quats[np.ix_(ids[active],edit)]=fitted[active]
        root[ids,2]+=dz
        changes.append(dict(shot=shot,peak_pelvis_change_m=float(abs(dz).max()),
                            peak_mass_target_error_m=float(abs(real-target).max()),
                            peak_locked_ankle_error_m=float(held_error.max(initial=0))))
    quats[1:]*=np.cumprod(np.where((quats[1:]*quats[:-1]).sum(2)<0,-1.,1.),axis=0)[:,:,None]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=quats,support_load_parent_sha256=_sha256(path),
                             support_load_reads_sha256=_sha256(plants)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'supported_mass_with_fixed_runners',shots=changes)
    return dest


def continuous_support_load(out,path,plants,version):
    """Compose a gravity-bounded mass height with the existing source-clock contact and flight curves."""
    m=ProgrammeMotion(path);p=m.packet
    notes=json.loads(plants.read_text(encoding='utf8'))
    if notes['source_sha256']!=str(p['source_sha256']) or _sha256(plants)!=str(p['support_load_reads_sha256']):
        raise ValueError('Continuous load needs the same photographed contact intervals')
    np.testing.assert_array_equal(p['time_base'],notes['time_base'])
    ticks=p['pts'];step=np.diff(ticks)
    if np.any(step!=step[0]) or step[0]%8:raise ValueError('Unsupported native load clock')
    if 'mass_plane_position_m' in p:raise ValueError('A mass-plane trajectory needs its own height controls')
    dtick=p['time_base'][0]/p['time_base'][1];dt=step[0]*dtick
    periods=sorted(g['range'] for e in notes['spins'] for g in e['ground'])
    spans=[]
    for a,b in periods:
        if spans and a-spans[-1][1]<.48:spans[-1][1]=max(spans[-1][1],b)
        else:spans.append([a,b])
    curves=[];clock=p['contact_curve_pts'].copy()
    for a,b in spans:
        edge=.20
        rows=np.flatnonzero((m.times>=a-edge-.10)&(m.times<=b+edge+.10))
        tt=m.times[rows];z=m(tt)['com'][:,2]
        controls=_supported_heights(tt,z,z,gravity=9.25)
        # The cubic cardinal B-spline's acceleration is a convex combination
        # of adjacent second differences of its controls, also between frames.
        knots=tt[0]+np.arange(-2,len(tt)+2)*dt
        curve=BSpline(knots,controls,3,extrapolate=False)
        curves.append((a,b,edge,curve))
        divisor=32 if step[0]%32==0 else 8
        extra=np.arange(ticks[rows[0]],ticks[rows[-1]]+1,step[0]//divisor)
        clock=np.union1d(clock,extra)
        # A fast knee-axis reversal can put substantial curvature inside a
        # single eighth-exposure interval. Resolve it on the finer original
        # integer clock before composing the correction with the root curve.
        if step[0]%64==0:
            probe=(extra[:-1]+step[0]/(2*divisor))*dtick
            acc=np.concatenate([m.com_acceleration(probe[k:k+160])[:,2] for k in range(0,len(probe),160)])
            active=np.flatnonzero(abs(acc)>18.)
            if len(active):
                native_ids=np.unique(np.clip(active//divisor+rows[0],rows[0],rows[-1]-1))
                native_ids=np.unique(np.clip(native_ids[:,None]+[-1,0,1],rows[0],rows[-1]-1))
                fine=ticks[native_ids,None]+np.arange(0,step[0],step[0]//64)
                clock=np.union1d(clock,fine.ravel())
    def correction(seconds,order):
        result=np.zeros((len(seconds),3))
        for a,b,width,curve in curves:
            ids=np.flatnonzero((seconds>a-width)&(seconds<b+width))
            for k in range(0,len(ids),192):
                ix=ids[k:k+192];t=seconds[ix]
                edge=np.clip(np.minimum(t-a+width,b+width-t)/width,0,1)
                w=edge**3*(10-15*edge+6*edge**2)
                dw=30*edge**2*(1-edge)**2*np.where(t<a,1.,-1.)/width
                ddw=60*edge*(1-edge)*(1-2*edge)/width**2
                z,v=m.com_height_velocity(t)
                dz=curve(t)-z
                if order==0:result[ix,2]=w*dz
                else:
                    dv=curve(t,1)-v
                    if order==1:result[ix,2]=w*dv+dw*dz
                    else:result[ix,2]=w*(curve(t,2)-m.com_acceleration(t)[:,2])+2*dw*dv+ddw*dz
        return result
    native=m.times;dp=correction(native,0);dv=correction(native,1)
    native_change=CubicHermiteSpline(native,dp,dv)
    old_clock=p['contact_curve_pts']
    # Match the evaluator's multiply-then-divide source clock exactly.
    # Moving a knot by one floating-point ulp selects the opposite one-sided
    # acceleration at an airborne exposure.
    def seconds(clock):
        return clock*float(p['time_base'][0])/p['time_base'][1]
    old_t=seconds(old_clock)
    def residual(t,order):
        value=correction(t,order)-native_change(t,order)
        inside=(t>=old_t[0])&(t<=old_t[-1])
        value[inside]+=m.xyz.spline(t[inside],order)
        return value
    t=seconds(clock);delta=residual(t,0);rate=residual(t,1)
    delta[np.isin(clock,ticks)]=0
    left=np.nextafter(t[:-1],t[1:]);right=np.nextafter(t[1:],t[:-1])
    acceleration=np.stack((residual(left,2),residual(right,2)),axis=1)
    half=.5*(t[1:]+t[:-1]);h=np.diff(t)[:,None]
    # Quintic midpoint from positions, tangents and the two one-sided accelerations.
    predicted=(delta[:-1]+delta[1:])*.5+5*h*(rate[:-1]-rate[1:])/32+h*h*(acceleration[:,0]+acceleration[:,1])/64
    midpoint=residual(half,0)-predicted
    q=CubicHermiteSpline(old_t,p['contact_curve_quat_delta'],p['contact_curve_quat_rate'])
    inside=(t>=old_t[0])&(t<=old_t[-1])
    dq=np.zeros((len(t),*p['contact_curve_quat_delta'].shape[1:]));qr=dq.copy()
    dq[inside],qr[inside]=q(t[inside]),q(t[inside],1);dq[np.isin(clock,ticks)]=0
    update=dict(p,pelvis_world_m=p['pelvis_world_m']+dp,
                pelvis_velocity_offset_m_s=p['pelvis_velocity_offset_m_s']+dv-np.gradient(dp,native,axis=0,edge_order=2),
                contact_curve_pts=clock,contact_curve_quat_delta=dq,contact_curve_quat_rate=qr,
                contact_curve_root_delta=delta,contact_curve_root_rate=rate,contact_curve_root_acceleration=acceleration,
                contact_curve_root_midpoint=midpoint,continuous_support_parent_sha256=_sha256(path))
    ProgrammeMotion(update)
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'continuous_supported_mass',source_spans=spans,peak_native_vertical_m=float(abs(dp[:,2]).max()))
    return dest


def rocker_velocity_operator(t, samples):
    """Derivative of a native Hermite shift whose knot velocities use numpy.gradient."""
    from scipy.sparse import csr_matrix
    n=len(t)
    dt=np.diff(t)
    i=np.arange(1,n-1)
    a,b=dt[:-1],dt[1:]
    gradient=csr_matrix((np.r_[-1/dt[0],1/dt[0],-b/(a*(a+b)),(b-a)/(a*b),a/(b*(a+b)),-1/dt[-1],1/dt[-1]],
                         (np.r_[0,0,i,i,i,n-1,n-1],np.r_[0,1,i-1,i,i+1,n-2,n-1])),shape=(n,n))
    left=np.searchsorted(t,samples,side='right').clip(1,n-1)-1
    u=(samples-t[left])/dt[left]
    row=np.arange(len(u));where=(np.r_[row,row],np.r_[left,left+1])
    slope=6*u*(1-u)/dt[left]
    value=csr_matrix((np.r_[-slope,slope],where),shape=(len(u),n))
    tangent=csr_matrix((np.r_[3*u*u-4*u+1,3*u*u-2*u],where),shape=(len(u),n))
    return value+tangent@gradient


def fit_rocker_track(reg,out,path,plants,reads,version,*,cuff_trace=None,subframe_rocker=False):
    """Fit horizontal ice travel and a low material station on the spinning blade together."""
    from scipy.sparse import csr_matrix,diags,eye,kron,block_diag,vstack
    from scipy.sparse.linalg import spsolve
    m=ProgrammeMotion(path);p=m.packet;rec,pts,_,cam=calibration(reg)
    support=json.loads(plants.read_text(encoding='utf8'));data=json.loads(reads.read_text(encoding='utf8'))
    for source in (support,data):
        if source['source_sha256']!=str(p['source_sha256']) or rec['source']['sha256']!=source['source_sha256']:
            raise ValueError('Wrong programme for rocker motion')
        np.testing.assert_array_equal(source['time_base'],p['time_base'])
    np.testing.assert_array_equal(pts,p['pts'])
    if rec['camera']['sha256']!=str(p['camera_sha256']):raise ValueError('Different camera for the rocker track')
    trace=None
    if cuff_trace is not None:
        with np.load(cuff_trace) as archive:trace=dict(archive)
        if str(trace['source_sha256'])!=str(p['source_sha256']) or str(trace['camera_sha256'])!=str(p['camera_sha256']):
            raise ValueError('Different film or camera for the cuff trace')
        np.testing.assert_array_equal(trace['time_base'],p['time_base'])
        np.testing.assert_array_equal(trace['read_sha256'],[_sha256(reads),str(p['filmed_support_turn_sha256'])])
        np.testing.assert_array_equal(pts[np.searchsorted(pts,trace['pts'])],trace['pts'])
        if 'plants_sha256' in trace and str(trace['plants_sha256'])!=_sha256(plants):
            raise ValueError('Different filmed support intervals for the cuff trace')
    offset=np.zeros((len(pts),2));scale=cam.info['metres_per_scene_unit']
    station=np.linspace(0,2,41 if subframe_rocker else 25)
    mix=np.maximum(0,1-abs(station[:,None]-np.arange(3)))
    for shot in sorted(set(e['shot'] for e in support['spins'])):
        holds=[g for e in support['spins'] if e['shot']==shot for g in e['ground']]
        a=min(g['range'][0] for g in holds);b=max(g['range'][1] for g in holds)
        rows=np.flatnonzero((cam.shot_ids==shot)&(m.times>=a-.4)&(m.times<=b+.4))
        t=m.times[rows];n=len(t);dt=np.diff(t)
        mid=((t[:-1,None]+dt[:,None]*np.array([.125,.375,.625,.875])).ravel()
             if subframe_rocker else .5*(t[:-1]+t[1:]))
        sides=np.zeros(len(mid),int);weights=np.zeros(len(mid))
        for g in holds:
            lo,hi=g['range'];w=ease((mid-lo+.12)/.12)*ease((hi+.12-mid)/.12)
            sides=np.where(w>weights,int(g['side']=='right'),sides);weights=np.maximum(weights,w)
        state=m(t);gear=state['skates'][:,:,3:]
        k=np.arange(len(mid))
        if subframe_rocker:
            sample,_,_,velocity=m.velocities(mid)
            steel=sample['skates'][k,sides,3:]
            material=velocity[k,sides,3:]
        else:
            steel=m(mid)['skates'][k,sides,3:]
            material=(gear[1:][k,sides]-gear[:-1][k,sides])/dt[:,None,None]
        speed=np.einsum('sv,nvk->nsk',mix,material[:,:,:2])
        level=steel[:,:,2]@mix.T;rise=level-level.min(1,keepdims=True)
        tangent=unit(steel[:,-1,:2]-steel[:,0,:2])
        normal=np.column_stack((-tangent[:,1],tangent[:,0]))
        lateral=np.einsum('nsi,ni->ns',speed,normal)
        D1=diags((-1/dt,1/dt),(0,1),shape=(n-1,n))
        D2=diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n))/np.median(dt)**2
        _,J=cam.with_jacobian(state['joints'][:,0:1]/scale,rows)
        image=block_diag(list(J[:,0,:,:2]/scale/10.),format='csr')
        # Use the camera's true plane derivative and the photographed finite fragments.
        anchors=[];target=[];uv=cam.project(state['skates'].reshape(n,12,3)/scale,rows).reshape(n,2,6,2)
        if subframe_rocker:
            _,gear_jac=cam.with_jacobian(state['skates'].reshape(n,12,3)/scale,rows)
            gear_jac=gear_jac.reshape(n,2,6,2,3)[...,:2]/scale
        for r in data['rows']:
            if r['role']!='fit' or r['shot']!=shot:continue
            i=np.searchsorted(pts[rows],r['pts']);s=int(r['side']=='right')
            if i>=n or pts[rows[i]]!=r['pts']:raise ValueError('Wrong ice-track exposure')
            project=J[i,0,:,:2]/scale
            seen=np.mean(r['visible_rail'],axis=0);runner=uv[i,s,[3,5]].mean(0)
            if subframe_rocker:
                residual=np.asarray(r['collar'])-uv[i,s,0]
                block=np.zeros((2,2*n));block[:,2*i:2*i+2]=gear_jac[i,s,0]/5.
                anchors.append(csr_matrix(block));target.extend(residual/5.)
                for point in r['visible_rail']:
                    starts=uv[i,s,3:5];segments=uv[i,s,4:6]-starts
                    u=((point-starts)*segments).sum(1)/np.maximum((segments**2).sum(1),1.e-6)
                    f=u.clip(0,1);nearest=starts+f[:,None]*segments
                    piece=np.linalg.norm(point-nearest,axis=1).argmin()
                    basis=np.eye(2)
                    if 0<u[piece]<1:
                        direction=segments[piece]/max(np.linalg.norm(segments[piece]),1.e-6)
                        basis=np.array([[-direction[1],direction[0]]])
                    jac=(1-f[piece])*gear_jac[i,s,3+piece]+f[piece]*gear_jac[i,s,4+piece]
                    block=np.zeros((len(basis),2*n));block[:,2*i:2*i+2]=basis@jac/5.
                    anchors.append(csr_matrix(block));target.extend(basis@(point-nearest[piece])/5.)
                continue
            for residual,sigma in ((np.asarray(r['collar'])-uv[i,s,0],5.),(seen-runner,8.)):
                block=np.zeros((2,2*n));block[:,2*i:2*i+2]=project/sigma
                anchors.append(csr_matrix(block));target.extend(residual/sigma)
        if trace is not None:
            for index in np.flatnonzero((trace['pts']>=pts[rows[0]])&(trace['pts']<=pts[rows[-1]])):
                i=np.searchsorted(pts[rows],trace['pts'][index]);s=trace['side'][index]
                if not any(g['side']==('left','right')[s] and g['range'][0]<=t[i]<=g['range'][1] for g in holds):
                    continue
                sigma=4./np.sqrt(trace['quality'][index])
                project=gear_jac[i,s,0] if subframe_rocker else J[i,0,:,:2]/scale
                block=np.zeros((2,2*n));block[:,2*i:2*i+2]=project/sigma
                anchors.append(csr_matrix(block));target.extend((trace['collar'][index]-uv[i,s,0])/sigma)
        base=vstack([image,eye(2*n)/.14,kron(D2,eye(2))/16.,*anchors]).tocsr()
        y=np.r_[np.zeros(base.shape[0]-len(target)),target]
        # Consecutive camera exposures bound a material velocity even when
        # the identity of the lowest point changes along the curved steel.
        rate=kron(rocker_velocity_operator(t,mid) if subframe_rocker else D1,eye(2),format='csr')
        lateral_rows=csr_matrix((normal.ravel(),(np.repeat(k,2),np.arange(2*len(k)))),shape=(len(k),2*len(k)))@rate
        scale_rate=.12*2 if subframe_rocker else .22
        D=diags(weights/scale_rate)@lateral_rows
        matrix=base.T@base+D.T@D
        shift=np.zeros((n,2))
        for _ in range(7):
            correction=lateral_rows@shift.ravel()
            cost=((lateral+correction[:,None])/.24)**2+(np.maximum(0,rise-.0012)/.0007)**2
            if subframe_rocker:
                cost+=((np.maximum(0,rise-.0015))/.0001)**2
            # Changing the load station is possible as the skater rocks along
            # the edge. Its fore/aft position must remain continuous.
            link=((station[:,None]-station[None,:])/(.135 if subframe_rocker else .27))**2
            prev=np.zeros(cost.shape,int);value=cost[0]
            for i in range(1,len(cost)):
                options=value[:,None]+link;prev[i]=options.argmin(0);value=options.min(0)+cost[i]
            pick=np.zeros(len(cost),int);pick[-1]=value.argmin()
            for i in range(len(cost)-1,0,-1):pick[i-1]=prev[i,pick[i]]
            rhs=base.T@y-D.T@(weights*lateral[k,pick]/scale_rate)
            shift=spsolve(matrix.tocsc(),rhs).reshape(n,2)
        gain=ease((t-t[0])/.19)*ease((t[-1]-t)/.19);offset[rows]=shift*gain[:,None]
        log(out,'filmed_rocker_track',shot=shot,peak_change_m=float(np.linalg.norm(offset[rows],axis=1).max()))
    root=p['pelvis_world_m'].copy();root[:,:2]+=offset
    changed=dict(pelvis_world_m=root,rocker_track_parent_sha256=_sha256(path),rocker_track_reads_sha256=_sha256(reads))
    if subframe_rocker:changed['rocker_material_sample_step_s']=float(np.median(np.diff(m.times)))/4
    if cuff_trace is not None:changed['rocker_cuff_trace_sha256']=_sha256(cuff_trace)
    if 'mass_plane_position_m' in p:
        changed.update(mass_plane_position_m=p['mass_plane_position_m']+offset,
                       mass_plane_velocity_m_s=p['mass_plane_velocity_m_s']+np.gradient(offset,m.times,axis=0))
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(p,**changed))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    return dest


def review(path,reads,plants=None,*,report_name='filmed_spin_runner_review.json'):
    """Score the visible cuff and finite steel fragments at native row exposure time."""
    from .programme_world_review import distribution,segment_error

    motion=ProgrammeMotion(path)
    data=json.loads(reads.read_text(encoding='utf8'))
    if data['source_sha256']!=str(motion.packet['source_sha256']):
        raise ValueError('Support observations refer to another film')
    np.testing.assert_array_equal(motion.packet['time_base'],data['time_base'])
    measured=[];digest=_sha256(path)
    for row in data['rows']:
        with np.load(path.with_suffix('')/(row['shot']+'.npz')) as z:
            if (str(z['parameter_sha256'])!=digest or str(z['source_sha256'])!=data['source_sha256']
                    or str(z['camera_sha256'])!=str(motion.packet['camera_sha256'])):
                raise ValueError('The steel projection belongs to another film, camera or motion')
            i=int(np.searchsorted(z['pts'],row['pts']))
            if i==len(z['pts']) or z['pts'][i]!=row['pts']:raise ValueError('Support exposure is missing')
            uv=z['skate6_uv'][i,int(row['side']=='right')]
        seen=np.asarray(row['visible_rail'])
        sign=row['toe_screen_sign']
        measured.append(dict(row,collar_px=float(np.linalg.norm(uv[0]-row['collar'])),
                             steel_px=float(segment_error(uv[3:],np.linspace(*seen,7))),
                             projected_visible_end_gap_px=float(np.ptp(uv[[3,5],0])-np.ptp(seen[:,0])),
                             toe_agrees=bool(sign*(uv[5,0]-uv[3,0])>0) if sign else None))
    selected=[r for r in measured if r['role']=='check']
    directed=[r for r in selected if r['toe_agrees'] is not None]
    summary=dict(collar_px=distribution([r['collar_px'] for r in selected]),
                 visible_steel_px=distribution([r['steel_px'] for r in selected]),
                 toe_agrees=sum(r['toe_agrees'] for r in directed),toe_readable=len(directed))
    report=dict(parameter_sha256=digest,source_sha256=data['source_sha256'],camera_sha256=str(motion.packet['camera_sha256']),
                source_readings=reads.name,reads_sha256=_sha256(reads),reserved=summary,rows=measured)
    if data.get('rereads'):
        corrected=[]
        for item in data['rereads']:
            original=json.loads(reads.with_name(item['original']).read_text(encoding='utf8'))
            if original['source_sha256']!=data['source_sha256']:raise ValueError('Different original for a corrected reading')
            row,=[r for r in original['rows'] if r['pts']==item['pts']]
            if row['toe_screen_sign']!=item['previous_toe_screen_sign']:raise ValueError('Original direction has changed')
            with np.load(path.with_suffix('')/(row['shot']+'.npz')) as z:
                if str(z['parameter_sha256'])!=digest:raise ValueError('Different projection for the corrected reading')
                k,=np.flatnonzero(z['pts']==item['pts'])
                nodes=z['skate6_uv'][k,int(row['side']=='right')]
            corrected.append(dict(item,model_agrees=bool((nodes[5,0]-nodes[3,0])*item['revised_toe_screen_sign']>0)))
        report['revised_development_readings']=corrected
    if plants is not None:
        support=json.loads(plants.read_text(encoding='utf8'))
        if support['source_sha256']!=data['source_sha256']:raise ValueError('Different source for ground contact intervals')
        np.testing.assert_array_equal(support['time_base'],motion.packet['time_base'])
        holds=[]
        for event in support['spins']:
            for ground in event['ground']:
                a,b=ground['range'];side=int(ground['side']=='right')
                t=np.arange(round(200*a),round(200*b)+1)/200
                state=motion(t);steel=state['skates'][:,side,3:]
                rocker=np.argmin(steel[:,:,2],axis=1)
                material_velocity=np.gradient(steel,t,axis=0)
                velocity=material_velocity[np.arange(len(t)),rocker]
                direction=steel[:,-1,:2]-steel[:,0,:2]
                lateral=np.column_stack((-direction[:,1],direction[:,0]))/np.maximum(.001,np.linalg.norm(direction,axis=1,keepdims=True))
                slip=abs((velocity[:,:2]*lateral).sum(1))
                # On a nearly flat blade different points of its short contact
                # patch can have different lateral velocities during a turn.
                vz=(material_velocity[:,:,:2]*lateral[:,None]).sum(2)
                level=steel[:,:,2];limit=level.min(1)+.0015
                feasible=slip.copy()
                for k in (0,1):
                    h0,h1=level[:,k],level[:,k+1];dv=vz[:,k+1]-vz[:,k]
                    cut=np.divide(limit-h0,h1-h0,out=np.zeros_like(limit),where=abs(h1-h0)>1e-10).clip(0,1)
                    lo=np.where(h0<=limit,0,cut);hi=np.where(h1<=limit,1,cut)
                    v0=vz[:,k]+lo*dv;v1=vz[:,k]+hi*dv
                    speed=np.where(v0*v1<=0,0,np.minimum(abs(v0),abs(v1)))
                    feasible=np.where(np.minimum(h0,h1)<=limit,np.minimum(feasible,speed),feasible)
                local_angle=motion.packet['local_quaternion'][(motion.times>=a)&(motion.times<=b),7+side]
                ankle_turn=np.degrees(2*np.arccos(abs((local_angle[:-1]*local_angle[1:]).sum(1)).clip(0,1)))
                z=state['com'][:,2];span=4
                az=(z[2*span:]-2*z[span:-span]+z[:-2*span])/(span*.005)**2
                dense=np.arange(a+.0001,b,.001)
                actual=np.concatenate([motion.com_acceleration(dense[k:k+192])[:,2] for k in range(0,len(dense),192)])
                holds.append(dict(action=event['name'],side=ground['side'],source_s=[a,b],samples=len(t),
                                  lateral_runner_speed_m_s=distribution(slip),native_ankle_turn_deg=distribution(ankle_turn),
                                  minimum_lateral_speed_in_1p5mm_rocker_patch_m_s=distribution(feasible),
                                  analytic_1ms_grid_samples=len(dense),analytic_min_vertical_acceleration_m_s2=float(actual.min()),
                                  analytic_min_source_s=float(dense[actual.argmin()]),analytic_samples_below_gravity=int((actual< -9.80665).sum()),
                                  model_com_40ms_vertical_acceleration_min_m_s2=float(az.min()),
                                  minimum_acceleration_source_s=float(t[span+np.argmin(az)]),
                                  samples_requiring_downward_ice_force=int((az < -9.80665).sum())))
        report.update(support_intervals_sha256=_sha256(plants),support_intervals=plants.name,physical_holds=holds)
    (path.with_suffix('')/report_name).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
