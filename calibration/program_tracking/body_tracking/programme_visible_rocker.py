"""Recover complete support-foot turns from native toe/heel and torso phase."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import NATIVE_WH,_sha256
from .programme_pivot_motion import ease
from .programme_rail_refinement import end_pose
from .programme_seed import write_packet,log
from .programme_transport_stability import repair
from .programme_world_fit import calibration
from .programme_world_ik import unit,swing
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk


def frontal_glides(reg,out,path,events,version,*,support_marks=None):
    """Recover runner pitch from the visible underside in end-on gliding views."""
    import cv2
    from scipy.interpolate import PchipInterpolator
    from .action_clip_input import _official_frames
    rec,pts,names,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    fn=ProgrammeMotion(path);p=fn.packet;t=fn.times;root=p['pelvis_world_m']
    event=json.loads(events.read_text(encoding='utf8'))
    if event['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source footage')
    annotations=json.loads(support_marks.read_text(encoding='utf8')) if support_marks is not None else {}
    if annotations and annotations['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong support annotations')
    supports=support_episodes(annotations,event) if annotations else [
        (*e['range'],int(e['support']=='right')) for e in event['spin_holds']]
    local=quat_matrices(p['local_quaternion']);state=evaluate_fk(root,local,p,p['mount_local_m'])
    joints,R,g,_=state;result=p['local_quaternion'].copy();N=len(t);centre=cam.midpoint['centre']*scale
    projections=[];landmarks=[];clocks=[]
    for shot in names:
        with np.load(path.with_suffix('')/(shot+'.npz')) as fit,np.load(out/'subject_review'/(shot+'_limbs.npz')) as source:
            np.testing.assert_array_equal(fit['pts'],source['pts'])
            if str(source['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong native landmarks')
            clocks.append(source['pts']);projections.append(fit['skate6_uv']);landmarks.append(source['whole'])
    np.testing.assert_array_equal(pts,np.concatenate(clocks))
    pixel=np.concatenate(projections);native=np.concatenate(landmarks)
    with np.load(path.with_suffix('')/'errors.npz') as z:
        np.testing.assert_array_equal(pts,z['pts']);glide=z['glide_weight']
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Wrong native steel evidence')
        np.testing.assert_array_equal(pts,z['pts']);rails=z['curve'];rail_trust=z['quality']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    protected=np.ones(N)
    for e in event['flights']:
        a=e['takeoff'][0];b=e['landing'][1]
        protected*=ease(np.maximum(a-t,t-b)/.22)
    adjustments=[];fractions=np.linspace(0,1,6);all_i=np.arange(N)
    # Original exposure footprint. A steep distant end can lie inside the
    # boot outline, while the near end remains on the actual visible runner.
    for s in (0,1):
        steel=g[:,s,3:];axis3=steel[:,-1]-steel[:,0];forward=unit(axis3);lateral=unit(np.cross([0.,0.,1.],forward))
        pitch=np.arcsin(np.clip(forward[:,2],-1,1))
        pitch_change=pitch-.095*np.tanh(pitch/.095)
        height=steel[:,:,2].min(1);speed=gaussian_filter1d(np.abs(np.gradient(height,t)),2.2)
        view=abs((unit(steel.mean(1)-centre)*forward).sum(1))
        vis_size=np.linalg.norm(pixel[:,s,0]-pixel[:,s,1],axis=1)
        sep=np.linalg.norm(pixel[:,s,0]-pixel[:,1-s,0],axis=1)
        raw=native[:,17+3*s:20+3*s];sole=.25*(raw[:,0,:2]+raw[:,1,:2])+.5*raw[:,2,:2]
        agree=np.linalg.norm(sole-pixel[:,s,1:3].mean(1),axis=1)
        identity=ease((1.1*np.maximum(vis_size,15)-agree)/np.maximum(vis_size*.60,10))*ease((np.min(raw[:,:,2],axis=1)-1.6)/1.6)
        low=ease((.16-height)/.09)*ease((1.8-speed)/1.3)
        low*=ease((g[:,1-s,3:,2].min(1)-height+.115)/.10)
        prior=protected*low*identity*ease((view-.50)/.33)*ease((abs(pitch)-.10)/.16)
        prior*=ease((sep/np.maximum(vis_size,15)-.42)/.80)
        for start,end,foot in supports:
            if foot!=s:continue
            # A named planted runner remains identifiable during the side-on
            # portion of a revolution, including when toe/heel detection swaps.
            observed=ease(np.minimum(t-start+.10,end+.10-t)/.16)
            observed*=protected*ease((.18-height)/.10)*ease((abs(pitch)-.075)/.13)
            prior=np.maximum(prior,observed)
        prior*=((pixel[:,s,4,0]>8)&(pixel[:,s,4,0]<1912)&(pixel[:,s,4,1]>8)&(pixel[:,s,4,1]<1071))
        support=np.nan_to_num(prior*(.80+.20*np.minimum(1,glide[:,s])))
        weight=np.exp(-(steel[:,:,2]-height[:,None])/.018);weight/=weight.sum(1,keepdims=True)
        pivot=(weight[:,:,None]*steel).sum(1)
        project=cam.project(steel/scale,all_i)
        uv_candidates=[]
        for fraction in fractions:
            turn=Rotation.from_rotvec(lateral*(pitch_change*fraction)[:,None]).as_matrix()
            trial=pivot[:,None]+np.einsum('nij,nkj->nki',turn,steel-pivot[:,None])
            uv_candidates.append(pixel[:,s,3:]+cam.project(trial/scale,all_i)-project)
        uv_candidates=np.stack(uv_candidates,axis=1)
        cost=np.zeros((N,len(fractions)))
        for c,fraction in enumerate(fractions):
            cost[:,c]=(1-support)*4*fraction**2+support*(1-fraction)**2*4
        adjustments.append(dict(support=support,uv=uv_candidates,cost=cost,pivot=pivot,axis=lateral,angle=pitch_change))
    selected=np.flatnonzero(np.maximum(*[a['support'] for a in adjustments])>.04)
    cv2.setNumThreads(2)
    frames=_official_frames(rec['source']['path'],pts[selected]) if len(selected) else ()
    for i,(stamp,img) in zip(selected,frames):
        if pts[i]!=stamp:raise ValueError('Different source exposure')
        for s,a in enumerate(adjustments):
            strength=a['support'][i]
            if strength<=.04:continue
            cand=a['uv'][i]
            lo=np.floor(cand.min((0,1))-14).astype(int).clip([0,0],[1918,1078])
            hi=np.ceil(cand.max((0,1))+15).astype(int).clip(lo+1,[1920,1080])
            x,y=lo;right,bottom=hi
            grey=cv2.cvtColor(img[y:bottom,x:right],cv2.COLOR_BGR2GRAY).astype(np.float32)
            if min(grey.shape)<8:continue
            sm=cv2.GaussianBlur(grey,(5,5),1.1)
            grad=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=3,scale=.125)
            edge=grad>max(2.2,np.percentile(grad,82))
            if not edge.any():continue
            distance=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,5)
            alpha=np.linspace(0,1,7)[None,:,None]
            samples=np.concatenate([cand[:,k,None]+alpha*(cand[:,k+1,None]-cand[:,k,None]) for k in (0,1)],1)
            xx,yy=(samples-lo).transpose(2,0,1).astype('float32')
            err=cv2.remap(distance,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).clip(0,12)
            photo=np.mean(err,axis=1)
            known=rails[i,s]
            if rail_trust[i,s]>.20 and np.isfinite(known).all():
                dd=np.linalg.norm(samples[:,:,None]-known[None,None],axis=3).min(1)
                photo+=1.8*rail_trust[i,s]*dd.clip(0,12).mean(1)
            a['cost'][i]+=.90*strength*(photo-photo[0])
    for s,a in enumerate(adjustments):
        costs=a['cost'];transition=9*(fractions[:,None]-fractions[None,:])**2
        prev=costs[0];parents=np.zeros(costs.shape,np.int8)
        for i in range(1,N):
            scores=prev[:,None]+transition;parents[i]=scores.argmin(0);prev=costs[i]+scores.min(0)
        ix=np.zeros(N,int);ix[-1]=prev.argmin()
        for i in range(N-1,0,-1):ix[i-1]=parents[i,ix[i]]
        gain=gaussian_filter1d(fractions[ix],2.4,mode='nearest')
        angle=gaussian_filter1d(a['axis']*(gain*a['angle'])[:,None],1.8,axis=0,mode='nearest')
        turn=Rotation.from_rotvec(angle).as_matrix()
        arm=joints[:,7+s]-a['pivot'];move=(turn@arm[:,:,None]).squeeze(-1)-arm
        move=gaussian_filter1d(move,1.8,axis=0,mode='nearest')
        active=(np.linalg.norm(move,axis=1)+np.linalg.norm(angle,axis=1))>1e-6
        # Anchor the visible steel through a bounded change of knee angle.
        # Interpolating hip-to-ankle distance directly has a singular response
        # near full extension, where an almost fixed shoe can kick the knee.
        hip,knee,ankle=1+s,4+s,7+s
        reach=joints[:,ankle]-joints[:,hip]
        steer=swing(reach,reach+move)
        upper=joints[:,knee]-joints[:,hip];lower=joints[:,ankle]-joints[:,knee]
        l1=np.linalg.norm(upper,axis=1);l2=np.linalg.norm(lower,axis=1)
        pole=unit(np.cross(upper,lower));bend=np.arccos(np.clip((unit(upper)*unit(lower)).sum(1),-1,1))
        length=np.linalg.norm(reach+move,axis=1)
        desired=np.arccos(np.clip((length**2-l1**2-l2**2)/(2*l1*l2),-1,1))
        delta=gaussian_filter1d(np.clip(desired-bend,-.30,.30),2.6,mode='nearest')
        delta=ease((bend-.035)/.12)*np.maximum(delta,-np.maximum(0,bend-.025))
        def elevation(flex):return np.arctan2(l2*np.sin(flex),l1+l2*np.cos(flex))
        change=elevation(bend+delta)-elevation(bend)
        thigh=steer@Rotation.from_rotvec(-pole*change[:,None]).as_matrix()@R[:,hip]
        shin=steer@Rotation.from_rotvec(pole*(delta-change)[:,None]).as_matrix()@R[:,knee]
        active|=abs(delta)>1e-6
        fixed=[R[:,0].transpose(0,2,1)@thigh,thigh.transpose(0,2,1)@shin,
               shin.transpose(0,2,1)@turn@R[:,ankle]]
        for e in event.get('hidden_free_skate',[]):
            if s!=int(e['side']=='right'):continue
            start,end=e['range'];marks=np.array(e['visible_boot_centre_y']);ix=np.flatnonzero((t>=marks[0,0])&(t<=marks[-1,0]))
            y=PchipInterpolator(marks[:,0],marks[:,1])(t[ix])
            current=pixel[ix,s,:3].mean(1);centre3=g[ix,s,:3].mean(1)
            _,J=cam.with_jacobian(centre3[:,None]/scale,ix)
            delta=(y-current[:,1])/(J[:,0,1,2]/scale)
            mix=ease((t[ix]-marks[0,0])/max(.02,start-marks[0,0]))*ease((marks[-1,0]-t[ix])/max(.02,marks[-1,0]-end))
            move[ix,2]+=delta*mix;active[ix]=True
            hidden=end_pose(fn,root,state,s,move,.14*angle,cam,nearest_reachable=True)
            for current,new in zip(fixed,hidden):current[ix]=new[ix]
        if not active.any():continue
        bones=[1+s,4+s,7+s];q=make_quat(np.stack(fixed,axis=1)[active]);rows=np.flatnonzero(active)
        old=result[np.ix_(rows,bones)];result[np.ix_(rows,bones)]=np.where((q*old).sum(2,keepdims=True)<0,-q,q)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'frontal_native_steel',path=str(dest),source=_sha256(path),sha256=_sha256(dest),tested_exposures=len(selected))
    return dest


def settle_glide_anchors(reg,out,path,reference,version):
    """Keep visible metal anchored during a fitted pitch change via continuous leg FK."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.ndimage import maximum_filter1d
    doc,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    orig=ProgrammeMotion(reference);np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(pts,orig.packet['pts'])
    np.testing.assert_array_equal(p['pelvis_world_m'],orig.packet['pelvis_world_m'])
    initial=quat_matrices(p['local_quaternion']);root=p['pelvis_world_m'];mount=p['mount_local_m']
    j,R,gear,_=evaluate_fk(root,initial,p,mount)
    _,r0,g0,_=evaluate_fk(root,quat_matrices(orig.packet['local_quaternion']),orig.packet,mount)
    uv0=np.concatenate([np.load(reference.with_suffix('')/(name+'.npz'))['skate6_uv'] for name in names])
    result=p['local_quaternion'].copy();N=len(pts);scale=cam.info['metres_per_scene_unit']
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(pts,z['pts'])
        if str(z['source_sha256'])!=doc['source']['sha256']:raise ValueError('Different source for measured steel')
        rail=np.nan_to_num(z['curve']);trust=z['quality']
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    for s in (0,1):
        hip,knee,ankle=1+s,4+s,7+s
        arc=Rotation.from_matrix(R[:,ankle]@r0[:,ankle].transpose(0,2,1)).magnitude()
        w=gaussian_filter1d(maximum_filter1d(ease((arc-.006)/.065),5),1.8,mode='nearest')
        if not w.any():continue
        old=g0[:,s,3:];new=gear[:,s,3:];all_i=np.arange(N)
        before=cam.project(old/scale,all_i);after,J=cam.with_jacobian(new/scale,all_i)
        uv=T(uv0[:,s,3:]+after-before);J=T(J/scale)
        weight=np.exp(-(old[:,:,2]-old[:,:,2].min(1)[:,None])/.018)
        weight=weight/weight.sum(1)[:,None]
        # The old low material point defines a weak footprint. Actual visible
        # pieces of native steel directly constrain the newly oriented curve.
        wanted=T((weight[:,:,None]*(old-new)).sum(1));pixel_delta=T((weight[:,:,None]*(before-after)).sum(1))
        strength=T(w);known=T(trust[:,s]);line=T(rail[:,s]);normalizer=strength.sum().clamp_min(1)
        R1=T(R[:,hip]);base_k=T(initial[:,knee]);u=T(p['rest'][knee]-p['rest'][hip]);v=T(p['rest'][ankle]-p['rest'][knee])
        old_knee=T(j[:,knee]-j[:,hip]);old_ankle=T(j[:,ankle]-j[:,hip]);old_bend=T(np.arctan2(initial[:,knee,2,1],initial[:,knee,1,1]))
        ctrl=torch.nn.Parameter(T(np.zeros(((N+2)//3+2,4))))
        # Smoothly interpolate angular increments. They act on the actual
        # two bones and cannot stretch the leg or displace the other skate.
        x=np.arange(N)/3+1;index=torch.as_tensor(np.floor(x).astype(int),device='cuda');frac=T((x-np.floor(x))[:,None])
        def pose():
            par=((1-frac)*ctrl[index]+frac*ctrl[index+1])*strength[:,None]
            thigh=R1@axis_angle_to_matrix(par[:,:3]);bend=par[:,3]
            shank=thigh@base_k@axis_angle_to_matrix(torch.stack((bend,0*bend,0*bend),1))
            kn=thigh@u;end=kn+shank@v
            return par,thigh,shank,kn-old_knee,end-old_ankle
        opt=torch.optim.Adam([ctrl],lr=.018)
        for step in range(190):
            par,thigh,shank,dk,da=pose();du=(J@da[:,None,:,None]).squeeze(-1)
            delta=du.mean(1)-pixel_delta
            footprint=(torch.sqrt(1+(delta/3.5).square().sum(1))-1)
            loss=2.4*(strength*footprint).sum()/normalizer
            projected=uv+du;seg=projected[:,1:]-projected[:,:-1];v0=line[:,:,None]-projected[:,None,:-1]
            along=((v0*seg[:,None]).sum(-1)/seg.square().sum(-1)[:,None].clamp_min(.05)).clamp(0,1)
            err=(v0-along[:,:,:,None]*seg[:,None]).square().sum(-1).amin(2)
            loss+=9*(strength*known*(torch.sqrt(1+err/1.75**2)-1).mean(1)).sum()/normalizer
            loss+=.18*((strength[:,None]*(da-wanted)).square().sum()/normalizer)/.045**2
            loss+=.08*(dk.square().sum()/normalizer)/.070**2+.12*par.square().sum()/normalizer/.20**2
            loss+=.8*(torch.diff(dk,n=2,dim=0).square().sum()+torch.diff(da,n=2,dim=0).square().sum())/normalizer/.0045**2
            loss+=1.1*(torch.diff(dk,n=3,dim=0).square().sum()+torch.diff(da,n=3,dim=0).square().sum())/normalizer/.0032**2
            loss+=3*torch.relu(-.04-old_bend-par[:,3]).square().sum()/normalizer/.045**2
            loss+=.7*torch.diff(ctrl,n=2,dim=0).square().sum()/normalizer/.045**2
            opt.zero_grad();loss.backward();opt.step()
            if step in (85,135,167):opt.param_groups[0]['lr']*=.45
        with torch.no_grad():_,thigh,shin,_,_=pose()
        thigh=thigh.cpu().numpy();shin=shin.cpu().numpy();rows=np.flatnonzero(w>1e-5);bones=[hip,knee,ankle]
        local=np.stack((R[:,0].transpose(0,2,1)@thigh,thigh.transpose(0,2,1)@shin,shin.transpose(0,2,1)@R[:,ankle]),1)
        q=make_quat(local[rows]);prev=result[np.ix_(rows,bones)]
        result[np.ix_(rows,bones)]=np.where((q*prev).sum(2,keepdims=True)<0,-q,q)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'anchored_frontal_steel',path=str(dest),source=_sha256(path),sha256=_sha256(dest))
    return dest


def native_fragment_reads(path):
    doc=json.loads(path.read_text(encoding='utf8'))
    windows=doc['windows'].copy()
    seen={path.resolve()}
    source=doc
    while 'inherits' in source:
        ref=source['inherits'];omit=source.get('replace_windows',[]);path=path.with_name(ref['file'])
        if path.resolve() in seen or _sha256(path)!=ref['sha256']:
            raise ValueError('Native runner reading history does not match')
        seen.add(path.resolve())
        source=json.loads(path.read_text(encoding='utf8'))
        if source['source_sha256']!=doc['source_sha256'] or source['time_base']!=doc['time_base']:
            raise ValueError('Inherited readings use a different source clock')
        inherited=source['windows']
        if omit:
            keys={(q['side'],tuple(q['range'])) for q in omit}
            previous=[q for q in inherited if (q['side'],tuple(q['range'])) in keys]
            if len(previous)!=len(keys):raise ValueError('Unknown or ambiguous replaced steel window')
            inherited=[q for q in inherited if (q['side'],tuple(q['range'])) not in keys]
        windows=inherited+windows
    return dict(doc,windows=windows)


def glide_orientation_seed(t,data,jac,mount,shin,old,gain):
    """Lift the photographed blade chord into the rink plane across a gliding turn."""
    from .programme_world_ik import basis
    theta=np.arange(120)*2*np.pi/120
    forward=np.column_stack((np.cos(theta),np.sin(theta),np.zeros_like(theta)))
    # The cuff-to-steel direction distinguishes an upright boot from the same
    # projected steel on an upside-down shoe. Banking remains free in the solve.
    local_axis=mount[5]-mount[3];up=mount[0]-mount[4]
    local_basis=basis(local_axis[None],up[None])[0]
    global_basis=basis(forward,np.broadcast_to([0,0,1.],forward.shape))
    boots=global_basis@local_basis.T
    predicted=np.einsum('nij,kj->nki',jac,forward)*np.linalg.norm(local_axis)
    cost=np.zeros((len(t),len(theta)))
    for i,e in data:
        if 'end_on_x' in e:
            width=e['end_on_x'][1]-e['end_on_x'][0]
            d2=(np.abs(predicted[i,:,0])-width)**2
        else:
            target=np.diff(np.asarray(e['ends_uv']),axis=0)[0]
            d2=np.sum((predicted[i]-target)**2,axis=1)
            if not e.get('heel_first'):d2=np.minimum(d2,np.sum((predicted[i]+target)**2,axis=1))
        cost[i]+=d2/(e['sigma_px']+2.)**2
    marked=np.unique([i for i,_ in data])
    cost=np.column_stack([np.interp(t,t[marked],col[marked]) for col in cost.T])
    rotation=shin.transpose(0,2,1)[:,None]@boots
    cosine=(rotation.trace(axis1=2,axis2=3)-1)/2
    cost+=2.2*np.maximum(.35-cosine,0)**2
    for i in [0,-1]:
        cost[i]+=12*np.sum((boots-old[i])**2,axis=(1,2))
    turn=np.angle(np.exp(1j*(theta[:,None]-theta[None,:])))
    step=(turn/.22)**2
    score=cost[0];parents=[]
    for row in cost[1:]:
        options=score[:,None]+step
        parents.append(options.argmin(0));score=row+options.min(0)
    chosen=[score.argmin()]
    for back in reversed(parents):chosen.append(back[chosen[-1]])
    aimed=boots[chosen[::-1]]
    delta=Rotation.from_matrix(aimed@old.transpose(0,2,1)).as_rotvec()
    return Rotation.from_rotvec(delta*gain[:,None]).as_matrix()@old


def lifted_chord_seed(t,data,jac,mount,shin,old,gain):
    """Lift a calibrated image chord with its fixed length, including out-of-plane pitch."""
    marks=sorted(((i,np.diff(np.asarray(v['ends_uv']),axis=0)[0]) for i,v in data if 'ends_uv' in v),key=lambda row:row[0])
    if len(marks)<2:raise ValueError('Two visible chords required for rigid length')
    idx,raw=zip(*marks);raw=np.array(raw,float)
    directed=all(v.get('heel_first',False) for _,v in data if 'ends_uv' in v)
    if not directed:
        for i in range(1,len(raw)):
            if raw[i]@raw[i-1]<0:raw[i]*=-1
    unique,group=np.unique(idx,return_inverse=True)
    raw=np.stack([raw[group==k].mean(0) for k in range(len(unique))]);idx=unique
    if len(idx)<2:raise ValueError('Distinct native chord exposures required')
    chord=np.column_stack([np.interp(t,t[list(idx)],axis) for axis in raw.T])
    local=mount[5]-mount[3];transverse=(np.linalg.pinv(jac)@chord[:,:,None]).squeeze(-1)/np.linalg.norm(local)
    mag=np.linalg.norm(transverse,axis=1,keepdims=True)
    transverse/=np.maximum(mag,1.);ray=unit(np.cross(jac[:,0],jac[:,1]))
    depth=ray*np.sqrt(np.maximum(0.,1-np.minimum(mag,1.)**2))
    candidates=np.stack((transverse+depth,transverse-depth,-transverse+depth,-transverse-depth),axis=1)
    prior=old@unit(local)
    rotations=swing(np.repeat(prior,4,axis=0),candidates.reshape(-1,3)).reshape(-1,4,3,3)@old[:,None]
    # The chord leaves roll around the steel free. Carrying forward the old
    # roll can put the lower leather upside down on an otherwise fitted blade.
    roll=np.deg2rad(np.arange(-150,151,15))
    spin=Rotation.from_rotvec((candidates[:,:,None]*roll[None,None,:,None]).reshape(-1,3)).as_matrix()
    rotations=(spin.reshape(len(t),4,len(roll),3,3)@rotations[:,:,None]).reshape(len(t),-1,3,3)
    candidates=np.repeat(candidates,len(roll),axis=1)
    relative=shin.transpose(0,2,1)[:,None]@rotations
    angle=np.arccos(((relative.trace(axis1=2,axis2=3)-1)*.5).clip(-1,1))
    centre=.5*(mount[3]+mount[5]);leather=mount[[0,1,2]]-centre
    move=((rotations-old[:,None])[:,:,None]@leather[:,:,None]).squeeze(-1)
    change=np.linalg.norm((jac[:,None,None]@move[:,:,:,:,None]).squeeze(-1),axis=3)
    cost=.35*(1-(candidates*prior[:,None]).sum(2))+14*np.maximum(0.,angle-1.10)**2
    cost+=.17*((np.maximum(0.,change-10.)/15.)**2).mean(2)
    if directed:
        cost[:,2*len(roll):]+=np.interp(t,t[list(idx)],np.linalg.norm(raw,axis=1))[:,None]**2/16
    cost[[0,-1]]+=8*(1-(candidates[[0,-1]]*prior[[0,-1],None]).sum(2))
    score=cost[0];route=[]
    for i in range(1,len(t)):
        cos=(relative[i-1].reshape(-1,9)@relative[i].reshape(-1,9).T-1.)/2
        travel=np.arccos(cos.clip(-1,1))
        choices=score[:,None]+(travel/.22)**2
        route.append(choices.argmin(0));score=cost[i]+choices.min(0)
    path=[int(score.argmin())]
    for r in reversed(route):path.append(r[path[-1]])
    selected=rotations[np.arange(len(t)),path[::-1]]
    weight=gain*np.clip(1-np.min(abs(t[:,None]-t[list(idx)]),axis=1)/.15,0.,1.)
    rotation=Rotation.from_matrix(selected@old.transpose(0,2,1)).as_rotvec()
    return Rotation.from_rotvec(rotation*weight[:,None]).as_matrix()@old


def held_runner_orientation(t, data, jac, mount, pelvis, shin, cuff_direction, old, gain, uninterrupted=()):
    """Recover a raised blade's winding from the athlete's spin and photographed steel."""
    from scipy.optimize import least_squares
    from .programme_world_ik import basis
    marks=[(i,np.asarray(e['curve'],float)) for i,e in data if len(e.get('curve',[]))>=2]
    if len(marks)<3:raise ValueError('Missing filmed steel across the held turn')
    idx=np.array([i for i,_ in marks])
    stroke=np.stack([m[-1]-m[0] for _,m in marks]);length=np.linalg.norm(stroke,axis=1)
    if np.any(length<1):raise ValueError('Degenerate held blade stroke')
    tangent=stroke/length[:,None];normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    widths=[(i,e['end_on_x'][1]-e['end_on_x'][0]) for i,e in data if 'end_on_x' in e]
    runs=[np.flatnonzero((t[idx]>=a)&(t[idx]<=b)) for a,b in uninterrupted]
    face=pelvis[:,:,2]
    phase=np.unwrap(np.arctan2(face[:,1],face[:,0]))
    # Use the vertical spin axis. A layback changes pelvis roll each revolution.
    phase=gaussian_filter1d(phase,1.4,mode='nearest')
    local=mount[5]-mount[3];size=np.linalg.norm(local)
    knots=np.linspace(t[0],t[-1],max(2,int(np.ceil((t[-1]-t[0])/.39))+1))
    def direction(yaw,elevation):
        angle=phase+yaw
        return np.column_stack((np.cos(angle)*np.cos(elevation),np.sin(angle)*np.cos(elevation),
                                np.broadcast_to(np.sin(elevation),angle.shape)))
    def image_terms(axis):
        pred=(jac@(size*axis[:,:,None])).squeeze(-1)
        across=np.sum(pred[idx]*normal,axis=1);along=np.sum(pred[idx]*tangent,axis=1)
        missing=np.maximum(0.,length-abs(along))
        overflow=[max(0.,abs(pred[i,0])-span-3.) for i,span in widths]
        order=[np.maximum(0.,length[run]-np.sign(along[run[0]])*along[run])/2.
               for run in runs if len(run)>1]
        return np.concatenate([across*np.clip(length/38.,.3,1.)/3.5,missing/3.5,np.asarray(overflow)/4.,*order])
    def objective(x):
        yaw,elevation=x.reshape(2,-1)
        axis=direction(np.interp(t,knots,yaw),np.interp(t,knots,elevation))
        return np.r_[image_terms(axis),np.diff(yaw)/.23,np.diff(elevation)/.10,
                     np.diff(yaw,n=2)/.13,np.diff(elevation,n=2)/.08]
    # Both signs project onto the same steel. Set the material order using the
    # shin, its ankle joint and the inverted leather between the blade and knee.
    seeds=[(np.mean(np.minimum(image_terms(direction(angle,h))**2,100)),angle,h)
           for angle in np.linspace(-np.pi,np.pi,49)[:-1] for h in (-.22,0.,.22)]
    _,yaw,h=min(seeds)
    sol=least_squares(objective,np.repeat([[yaw],[h]],len(knots),axis=1).ravel(),
                      loss='soft_l1',f_scale=2,max_nfev=85)
    angles=sol.x.reshape(2,-1)
    axis=direction(*(np.interp(t,knots,a) for a in angles))
    local_frame=basis(local[None],(mount[0]-mount[4])[None])[0]
    rotations=[basis(sign*axis,cuff_direction)@local_frame.T for sign in (1,-1)]
    def cost(turn):
        relative=shin.transpose(0,2,1)@turn
        angle=Rotation.from_matrix(relative).magnitude()
        return np.mean(angle**2)+.2*np.mean(Rotation.from_matrix(turn@old.transpose(0,2,1)).magnitude()**2)
    chosen=min(rotations,key=cost)
    step=Rotation.from_matrix(chosen@old.transpose(0,2,1)).as_rotvec()
    return Rotation.from_rotvec(gain[:,None]*step).as_matrix()@old


def calf_section(image,x,y):
    """Locate both sock edges on a scanline against ice, rejecting overlapping regions."""
    # The programme has tan tights against grey ice in the support-leg crop.
    xi,yi=int(round(x)),int(round(y))
    if not (95<=xi<image.shape[1]-95 and 4<=yi<image.shape[0]-4):return None
    patch=np.median(image[yi-3:yi+4,xi-90:xi+91],axis=0)
    chroma=gaussian_filter1d(patch[:,2]-patch[:,0],2.)
    bg=np.median(np.r_[chroma[:10],chroma[-10:]])
    contrast=np.percentile(chroma,90)-bg
    if contrast<12:return None
    ids=np.flatnonzero(chroma>bg+.46*contrast)
    groups=[g for g in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(g)>=10]
    if len(groups)!=1:return None
    region=groups[0]
    if len(region)>115 or region[0]<3 or region[-1]>177:return None
    return xi-90+region[[0,-1]]


def supported_leg_twist(reg,out,path,events,version):
    """Remove counter-rotating hip and ankle twist about a straight support leg."""
    import av
    from .programme_world_player import dump
    rec,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    notes=json.loads(events.read_text(encoding='utf8'))
    if notes['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for support leg')
    state=fn(fn.times);j=state['joints'];R=state['rotations'];scale=cam.info['metres_per_scene_unit']
    local=quat_matrices(p['local_quaternion']);result=p['local_quaternion'].copy()
    angles=np.linspace(-np.pi,np.pi,91);report=[]
    with av.open(rec['source']['path']) as cap:
        stream=cap.streams.video[0]
        if [stream.time_base.numerator,stream.time_base.denominator]!=notes['time_base']:
            raise ValueError('Support-leg image clock differs from motion')
        for hold in notes['spin_holds']:
            s=int(hold['support']=='right');hip,knee,ankle=1+s,4+s,7+s
            lo,hi=hold['range'];ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ii]
            old_angle=Rotation.from_matrix(local[ii,ankle]).magnitude()
            if old_angle.max()<2.:continue
            axis=unit(j[ii,ankle]-j[ii,hip])
            turn=Rotation.from_rotvec((axis[:,None]*angles[None,:,None]).reshape(-1,3)).as_matrix().reshape(len(ii),-1,3,3)
            shin=turn@R[ii,knee,None];foot=shin.transpose(0,1,3,2)@R[ii,ankle,None]
            thigh=R[ii,0,None].transpose(0,1,3,2)@turn@R[ii,hip,None]
            aversion=np.maximum(.48-(foot.trace(axis1=2,axis2=3)-1)/2,0)**2
            # Penalise axial femoral twist without penalising legitimate hip flexion.
            thigh_q=Rotation.from_matrix(thigh.reshape(-1,3,3)).as_quat().reshape(len(ii),-1,4)
            twist=(thigh_q[:,:,:3]@unit(p['rest'][knee]-p['rest'][hip]))**2
            change=((turn-np.eye(3))@(j[ii,knee]-j[ii,hip])[:,None,:,None]).squeeze(-1)
            base=j[ii,knee];points=base[:,None]+change
            uv=cam.project(points/scale,ii);neutral=len(angles)//2
            # Compare at the photographed knee height. The shaft can be slanted.
            knee0=uv[:,neutral];ankle_uv=cam.project(j[ii,ankle,None]/scale,ii)[:,0]
            slope=np.clip((ankle_uv[:,0]-knee0[:,0])/np.maximum(ankle_uv[:,1]-knee0[:,1],10),-1.6,1.6)
            du=uv[:,:,0]-knee0[:,None,0]-slope[:,None]*(uv[:,:,1]-knee0[:,None,1])
            measured=np.full((len(ii),2),np.nan);by_pts={int(pts[f]):i for i,f in enumerate(ii)}
            cap.seek(int(pts[ii[0]])-1,stream=stream)
            for frame in cap.decode(stream):
                if frame.pts>pts[ii[-1]]:break
                k=by_pts.get(frame.pts)
                if k is None:continue
                image=frame.to_ndarray(format='bgr24')
                section=calf_section(image,*knee0[k])
                # A second connected section below the knee identifies the
                # support shaft through changes of skirt and free-leg visibility.
                guide=.65*knee0[k]+.35*ankle_uv[k]
                lower=calf_section(image,*guide)
                if section is not None and lower is not None and abs(lower.mean()-guide[0])<48:
                    measured[k]=section
            seen=np.isfinite(measured[:,0]);check=seen&((ii%5)==2);fit=seen&~check
            if fit.sum()<3:continue
            drift=np.linalg.norm(uv-knee0[:,None],axis=2)
            cost=12*aversion+7*twist+.06*angles**2+(drift/19.)**2
            cost[~fit]+=(drift[~fit]/12.)**2
            centre=measured[fit].mean(1);width=np.diff(measured[fit],axis=1)[:,0]
            err=knee0[fit,0,None]+du[fit]-centre[:,None]
            cost[fit]+=(err/8.)**2+(np.maximum(abs(err)-.36*width[:,None],0)/3.5)**2
            cost+=2*np.maximum((np.linalg.norm(change,axis=2)-.055)/.016,0)**2
            step=(np.angle(np.exp(1j*(angles[:,None]-angles[None,:])))/.14)**2
            val=cost[0]+24*angles**2;back=[]
            for c in cost[1:]:
                opts=val[:,None]+step;back.append(opts.argmin(0));val=c+opts.min(0)
            choice=[int(np.argmin(val+24*angles**2))]
            for b in reversed(back):choice.append(b[choice[-1]])
            phase=np.unwrap(angles[choice[::-1]])
            # Respect winding through a revolution: taper toward the nearest
            # identity separately at both boundaries, even across a full turn.
            phase=gaussian_filter1d(phase,1.9,mode='nearest')
            phase*=ease((t-t[0])/.12)
            end=2*np.pi*np.round(phase[-1]/(2*np.pi))
            phase=end+(phase-end)*ease((t[-1]-t)/.12)
            chosen=Rotation.from_rotvec(axis*phase[:,None]).as_matrix()
            for b,loc in [(hip,R[ii,0].transpose(0,2,1)@chosen@R[ii,hip]),
                          (ankle,(chosen@R[ii,knee]).transpose(0,2,1)@R[ii,ankle])]:
                new=make_quat(loc);old=result[ii,b];result[ii,b]=np.where((new*old).sum(1,keepdims=True)<0,-new,new)
            new_knee=j[ii,hip]+(chosen@(base-j[ii,hip])[:,:,None]).squeeze(2)
            new_uv=cam.project(new_knee[:,None]/scale,ii)[:,0]
            new_x=new_uv[:,0]-slope*(new_uv[:,1]-knee0[:,1])
            after=Rotation.from_quat(result[ii,ankle]).magnitude()
            def summary(a):return [round(float(k),3) for k in np.percentile(a,[50,95,100])] if len(a) else []
            report.append(dict(range=hold['range'],side=hold['support'],fit_rows=int(fit.sum()),checked=int(check.sum()),
                        ankle_before_deg=summary(np.degrees(old_angle)),ankle_after_deg=summary(np.degrees(after)),
                        knee_check_before_px=summary(abs(knee0[check,0]-measured[check].mean(1))),
                        knee_check_after_px=summary(abs(new_x[check]-measured[check].mean(1))),
                        knee_move_px=summary(np.linalg.norm(new_uv-knee0,axis=1)),
                        checks=[dict(pts=int(pts[ii[k]]),scan_y=float(knee0[k,1]),edges=measured[k].tolist(),
                                before_x=float(knee0[k,0]),after_x=float(new_x[k])) for k in np.flatnonzero(check)]))
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    folder=dest.with_suffix('');folder.mkdir(exist_ok=True)
    dump(folder/'support_knee_axis.json',dict(source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(dest),
        reference_sha256=_sha256(path),holds=report))
    log(out,'native_support_knee_twist',path=str(dest),sha256=_sha256(dest),source=_sha256(path),holds=len(report))
    return dest


def review_support_knees(reference,candidate,axis_motion):
    """Read the final moving-camera projection at the same native sock scanlines."""
    from .programme_world_player import dump
    file=axis_motion.with_suffix('')/'support_knee_axis.json'
    native=json.loads(file.read_text(encoding='utf8'))
    if native['parameter_sha256']!=_sha256(axis_motion) or native['reference_sha256']!=_sha256(reference):
        raise ValueError('Mismatched support-shaft observations')
    holds=[]
    for h in native['holds']:
        leg=int(h['side']=='right');checks=h['checks'];stamps=[v['pts'] for v in checks]
        section=dict(range=h['range'],side=h['side'],checked=len(checks))
        for key,par in [('before',reference),('after',candidate)]:
            with np.load(par) as z:
                if str(z['source_sha256'])!=native['source_sha256']:raise ValueError('Different source for knee section')
                times=z['pts']*z['time_base'][0]/z['time_base'][1]
                radians=Rotation.from_quat(z['local_quaternion'][(times>=h['range'][0])&(times<=h['range'][1]),7+leg]).magnitude()
            section[key+'_ankle_deg']=np.percentile(np.degrees(radians),[50,95,100]).tolist()
            section[key+'_ankle_over_135']=int(np.sum(np.degrees(radians)>135))
            errors=[]
            for shard in sorted(par.with_suffix('').glob('s??.npz')):
                with np.load(shard) as z:
                    pts=z['pts'];active=np.flatnonzero((pts[0]<=np.asarray(stamps))&(pts[-1]>=np.asarray(stamps)))
                    if not len(active):continue
                    idx=np.searchsorted(pts,np.asarray(stamps)[active]);np.testing.assert_array_equal(pts[idx],np.asarray(stamps)[active])
                    joint=z['joint55_uv'][idx];knee=joint[:,4+leg];ankle=joint[:,7+leg];hip=joint[:,1+leg]
                    for i,r in enumerate(active):
                        y=checks[r]['scan_y'];other=ankle[i] if y>=knee[i,1] else hip[i]
                        dy=other[1]-knee[i,1]
                        x=knee[i,0]+(0 if abs(dy)<1 else np.clip((y-knee[i,1])/dy,0,1)*(other[0]-knee[i,0]))
                        errors.append(float(abs(x-np.mean(checks[r]['edges']))))
            if len(errors)!=len(checks):raise ValueError('Missing native knee scanline')
            section[key+'_centre_px']=np.percentile(errors,[50,95,100]).tolist() if errors else []
        holds.append(section)
    result=dict(parameter_sha256=_sha256(candidate),reference_sha256=_sha256(reference),source_sha256=native['source_sha256'],
                observations=str(file),observations_sha256=_sha256(file),holds=holds)
    dump(candidate.with_suffix('')/'support_knee_review.json',result)
    return result


def grip_negative_space(rec,pts,window):
    """Distance to foreground on the uniform board behind a turning free boot."""
    import av
    import cv2
    x,y,w,h=window['crop'];sample=window['empty_columns']
    masks=[]
    with av.open(rec['source']['path']) as container:
        stream=container.streams.video[0];numerator,denominator=stream.time_base.as_integer_ratio()
        if [numerator,denominator]!=window['time_base']:
            raise ValueError('Different video time base')
        container.seek(int(pts[0]),stream=stream)
        for frame in container.decode(stream):
            if frame.pts<pts[0]:continue
            if frame.pts>pts[-1]:break
            i=len(masks)
            if frame.pts!=pts[i]:raise ValueError('Missing original source exposure in negative-space fit')
            img=frame.to_ndarray(format='bgr24')[y:y+h,x:x+w].astype(np.float32)
            sample_strip=img[:,sample[0]:sample[1]]
            background=np.median(sample_strip,axis=1)
            background=cv2.GaussianBlur(background[:,None,:],(1,15),0)[:,0]
            distance=np.linalg.norm(img-background[:,None,:],axis=2)
            empty=(distance<window['colour_distance']).astype(np.uint8)
            masks.append(cv2.distanceTransform(empty,cv2.DIST_L2,cv2.DIST_MASK_PRECISE))
    if len(masks)!=len(pts):raise ValueError('Missing frames for turning free skate')
    return np.stack(masks)


def native_fragment_fit(reg,out,path,reference,reads,version,*,previous_reads=None):
    """Recover the visible rocker through a short end-on view or a blurred free-foot turn."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    rec,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    doc=native_fragment_reads(reads);scale=cam.info['metres_per_scene_unit']
    if rec['source']['sha256']!=doc['source_sha256']:raise ValueError('Different source for rocker fragments')
    donor=ProgrammeMotion(reference);np.testing.assert_array_equal(p['pts'],donor.packet['pts'])
    chain=[0,1,2,4,5,7,8]
    np.testing.assert_allclose(quat_matrices(p['local_quaternion'][:,chain]),quat_matrices(donor.packet['local_quaternion'][:,chain]),rtol=0,atol=2e-12)
    np.testing.assert_array_equal(p['pelvis_world_m'],donor.packet['pelvis_world_m'])
    pixel=[]
    for name in names:
        with np.load(reference.with_suffix('')/(name+'.npz')) as z:pixel.append(z['skate6_uv'])
    pixel=np.concatenate(pixel);local=quat_matrices(p['local_quaternion'])
    j,R,g,_=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m']);q=p['local_quaternion'].copy()
    root=p['pelvis_world_m'].copy()
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    windows=doc['windows']
    if previous_reads is not None:
        previous=native_fragment_reads(previous_reads)
        prefix=previous['windows']
        allowed={_sha256(previous_reads),_sha256(reads)}
        if 'replaces' in doc:
            old_path=reads.with_name(doc['replaces']['file']);old_doc=native_fragment_reads(old_path)
            if (_sha256(old_path)!=doc['replaces']['sha256'] or old_doc['source_sha256']!=doc['source_sha256']
                or old_doc['windows']!=[{k:v for k,v in w.items() if k!='clear_background'} for w in windows]):
                raise ValueError('Different free-foot source readings in the previous fit')
            allowed.add(_sha256(old_path))
        if (str(p.get('runner_fragment_sha256','')) not in allowed
                or previous['source_sha256']!=doc['source_sha256'] or windows[:len(prefix)]!=prefix):
            raise ValueError('Previous native runner readings differ from the fitted trajectory')
        windows=windows[len(prefix):]
    for window in windows:
        s=int(window['side']=='right');hip,knee,ankle=1+s,4+s,7+s;lo,hi=window['range']
        frames=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[frames];n=len(t)
        gain=T(ease(np.minimum(t-lo,hi-t)/.11));old=T(pixel[frames,s]);steel=T(g[frames,s])
        _,J=cam.with_jacobian(g[frames,s]/scale,frames);J=T(J/scale)
        r1=T(R[frames,hip]);rk=T(local[frames,knee]);ra=T(R[frames,ankle])
        seg1=T(p['rest'][knee]-p['rest'][hip]);seg2=T(p['rest'][ankle]-p['rest'][knee])
        base_k=T(j[frames,knee]-j[frames,hip]);base_a=T(j[frames,ankle]-j[frames,hip])
        lever=steel-T(j[frames,ankle,None]);flex=T(np.arctan2(local[frames,knee,2,1],local[frames,knee,1,1]))
        knots=np.arange(-3,n+4,2);basis=np.exp(-.5*((np.arange(n)[:,None]-knots)/1.55)**2)
        pivot_pelvis=window.get('support_pelvis',False) or window.get('pelvis_about_other_hip',False)
        basis=T(basis/basis.sum(1,keepdims=True));controls=torch.nn.Parameter(T(np.zeros((len(knots),13 if pivot_pelvis else 7))))
        opt=torch.optim.Adam([controls],lr=.024)
        data=[(np.flatnonzero(np.isclose(t,e['t'],atol=1e-7,rtol=0))[0],e) for e in window['reads'] if e['role']=='fit']
        blur=window.get('motion_blur')
        shell_trace=window.get('lower_shell_trace')
        if shell_trace:
            from scipy.interpolate import CubicSpline
            file=reads.with_name(shell_trace['file'])
            notes=json.loads(file.read_text(encoding='utf8'))
            if _sha256(file)!=shell_trace['sha256'] or notes['source_sha256']!=doc['source_sha256'] or notes['time_base']!=doc['time_base']:
                raise ValueError('Different native lower-leather track')
            label=window['side']+'_boot'
            marked=sorted((r['pts'],r['uv'][label]) for a in notes['actions'] if a['form']==shell_trace['form']
                          for r in a['rows'] if lo-.12<=r['pts']*doc['time_base'][0]/doc['time_base'][1]<=hi+.12)
            if len(marked)<4:raise ValueError('Insufficient original shoe exposures across the sweep')
            stamps,uv=map(np.asarray,zip(*marked))
            sample_s=stamps*doc['time_base'][0]/doc['time_base'][1]
            shell_i=np.flatnonzero((t>=shell_trace['range'][0])&(t<=shell_trace['range'][1]))
            shell_uv=T(CubicSpline(sample_s,uv,axis=0,extrapolate=False)(t[shell_i]))
            # Retain the visible lower edge recorded during the earlier pass.
            for w in doc['windows']:
                if not w.get('free_sweep') or w['side']!=window['side']:continue
                for e in w['reads']:
                    if e['role']=='fit' and 'runner_y_band' in e and lo<=e['t']<=hi:
                        i=np.flatnonzero(np.isclose(t,e['t'],atol=1e-7,rtol=0))
                        if len(i):data.append((i[0],e))
        ridge=window.get('moving_steel_ridge')
        if ridge:
            # Only the interior of the moving rail can be identified through
            # exposure blur. Preserve the original fit/check split.
            parent=native_fragment_reads(reads.with_name(ridge['source_file']))
            if parent['source_sha256']!=doc['source_sha256'] or _sha256(reads.with_name(ridge['source_file']))!=ridge['sha256']:
                raise ValueError('Different source observations for the moving steel')
            for prior_window in parent['windows']:
                if prior_window['side']!=window['side'] or prior_window['range']!=ridge['source_range']:continue
                for e in prior_window['reads']:
                    if e['role']!='fit' or not lo<=e['t']<=hi:continue
                    i=np.flatnonzero(np.isclose(t,e['t'],atol=1e-7,rtol=0))
                    if len(i):data.append((i[0],e))
            marked=[(t[i],np.asarray(e['curve'])[[0,-1]]) for i,e in data
                    if len(e['curve'])>=2 and ridge['range'][0]<=t[i]<=ridge['range'][1]]
            tt,marks=map(np.asarray,zip(*sorted(marked,key=lambda row:row[0])))
            active=np.flatnonzero((t>=tt[0])&(t<=tt[-1]))
            inside=T(np.column_stack([np.interp(t[active],tt,v) for v in marks.reshape(-1,4).T]).reshape(-1,2,2))
            stroke=inside[:,1]-inside[:,0];stroke_len=stroke.norm(dim=1).clamp_min(1)
            tangent=stroke/stroke_len[:,None];normal=torch.stack((-tangent[:,1],tangent[:,0]),dim=1)
            observed_mid=inside.mean(1)
        end_on=window.get('end_on_glide',False)
        sweep=window.get('free_sweep')
        reseed=sweep or window.get('source_ankle')
        if sweep:
            # The tight covers the cuff. Track the lower leather through the
            # spin and the visible underside independently. An ankle seeded
            # from the old global boot can carry a complete axial revolution.
            mark_path=reads.with_name(sweep['boot_centres'])
            if _sha256(mark_path)!=sweep['sha256'] or window['support']:
                raise ValueError('Invalid free-skate source observations')
            marks=json.loads(mark_path.read_text(encoding='utf8'))
            if marks['source_sha256']!=rec['source']['sha256'] or marks['time_base']!=doc['time_base']:
                raise ValueError('Free-skate observations use a different source clock')
            mark_rows=[row for action in marks['actions'] if action['form']=='sit_turn'
                       for row in action['rows'] if pts[frames[0]]<=row['pts']<=pts[frames[-1]]]
            marked=np.searchsorted(pts[frames],[m['pts'] for m in mark_rows])
            np.testing.assert_array_equal(pts[frames[marked]],[m['pts'] for m in mark_rows])
            marked_uv=T([m['uv'][window['side']+'_boot'] for m in mark_rows])
            observed=sorted((e['t'],e['runner_y_band']) for _,e in data if 'runner_y_band' in e)
            obs_t,limits=map(np.asarray,zip(*observed))
            band_y=T(np.stack([np.interp(t,obs_t,limits[:,k]) for k in range(2)],1))
            closest=np.min(np.abs(t[:,None]-obs_t),axis=1)
            band_weight=T(np.clip(1-closest/.085,0,1))*gain
            band_margin=T(closest*65)
            pelvis_axes=T(R[frames,0]).transpose(1,2)
        if reseed:
            local_vec=Rotation.from_matrix(local[frames,ankle]).as_rotvec()
            good=np.linalg.norm(local_vec,axis=1)<np.deg2rad(67.)
            if not (good[0] and good[-1]):raise ValueError('Native ankle refit needs resolved entry and exit poses')
            vec=np.column_stack([np.interp(t,t[good],axis[good]) for axis in local_vec.T])
            vec=gaussian_filter1d(vec,1.4,axis=0,mode='nearest')
            g0=gain.cpu().numpy()[:,None]
            ankle_seed=T(Rotation.from_rotvec(local_vec*(1-g0)+vec*g0).as_matrix())
            row=(old[:,:,1]/(NATIVE_WH[1]-1)-.5).clamp(-.5,.5)
            readout=T(cam.readout_times(frames))
        trace_sequence=window.get('material_sequence',False)
        grip_frame=None
        if window.get('held_above_head'):
            if window['support'] or not trace_sequence:
                raise ValueError('A held free blade needs a photographed material sequence')
            grip_frame=T(R[frames,0]).transpose(1,2)
        if window.get('retain_overlapping_reads'):
            # Refinements of a turn still see earlier fitted material in the
            # same camera. Keep every independently marked exposure out of it.
            for earlier in doc['windows'][:next(i for i,w in enumerate(doc['windows']) if w is window)]:
                if earlier['side']!=window['side'] or not earlier.get('material_sequence'):continue
                for reading in earlier['reads']:
                    if reading['role']!='fit' or not lo<=reading['t']<=hi:continue
                    k=np.flatnonzero(np.isclose(t,reading['t'],atol=1e-7,rtol=0))
                    if len(k):data.append((k[0],reading))
            data.sort(key=lambda item:item[0])
        if window.get('turning_grip') or trace_sequence:
            row=(old[:,:,1]/(NATIVE_WH[1]-1)-.5).clamp(-.5,.5)
            readout=T(cam.readout_times(frames))
        end_view_turn=window.get('end_view_turn')
        planar_chord=window.get('grounded_chord',False)
        dimensional_seed=window.get('lift_fitted_chords',False) or bool(end_view_turn) or planar_chord
        phase_grip=bool(window.get('held_spin_phase'))
        if phase_grip:
            if grip_frame is None:raise ValueError('Spin phase requires a confirmed overhead grip')
            guided=T(held_runner_orientation(t,data,J[:,4].cpu().numpy(),p['mount_local_m'][s],
                     R[frames,0],R[frames,knee],j[frames,knee]-j[frames,ankle],R[frames,ankle],gain.cpu().numpy(),
                     window.get('uninterrupted_grip_ridges',[])))
            ordered=[]
            for a,b in window.get('uninterrupted_grip_ridges',[]):
                rows=[(i,e['curve']) for i,e in data if a<=t[i]<=b and len(e.get('curve',[]))>=2]
                if len(rows)<2:raise ValueError('Insufficient steel across the uninterrupted view')
                ii,m=zip(*rows)
                ii=list(ii);m=T(np.asarray(m)[:,[0,-1]])
                length=(m[:,1]-m[:,0]).norm(dim=1)
                tangent=(m[:,1]-m[:,0])/length[:,None]
                first=(J[ii[0],4]@guided[ii[0]]@T(p['mount_local_m'][s,5]-p['mount_local_m'][s,3]))@tangent[0]
                ordered.append((ii,tangent*first.sign(),length))
        if dimensional_seed:
            seed_data=data
            seed=lifted_chord_seed
            if planar_chord:
                if not window['support']:raise ValueError('An ice-plane chord requires a filmed support')
                seed=glide_orientation_seed
                seed_data=[(i,e) for i,e in data if 'ends_uv' in e or 'end_on_x' in e]
            if end_view_turn:
                if not window['support']:raise ValueError('Grounded blade turn requires a support foot')
                seed=glide_orientation_seed
                seed_data=[(i,e) for i,e in data if 'ends_uv' in e or 'end_on_x' in e]
                # Follow the same physical ends through their reversal of screen order.
                # Interpolating unsigned width invents a broad blade in the intervening end view.
                extents={}
                for i,e in seed_data:
                    bounds=e.get('end_on_x')
                    if bounds is None:bounds=np.sort(np.asarray(e['ends_uv'])[:,0])
                    signed=(bounds[1]-bounds[0])*(-1 if t[i]<end_view_turn['reversed_after_s'] else 1)
                    extents[i]=(np.mean(bounds),signed)
                marked=np.array(sorted(extents))
                targets=np.asarray([extents[i] for i in marked])
                span=np.arange(marked[0],marked[-1]+1)
                centre_x=T(np.interp(t[span],t[marked],targets[:,0]))
                width_x=T(np.abs(np.interp(t[span],t[marked],targets[:,1])))
            guided=T(seed(t,seed_data,J[:,4].cpu().numpy(),p['mount_local_m'][s],
                          R[frames,knee],R[frames,ankle],gain.cpu().numpy()))
        if trace_sequence:
            image_guide=[]
            traced=[(i,e) for i,e in data if 'ends_uv' in e] if dimensional_seed else data
            for (i,a),(k,b) in zip(traced,traced[1:]):
                if 'ends_uv' not in a or 'ends_uv' not in b or k<=i or t[k]-t[i]>.091:continue
                pair=np.array([a['ends_uv'],b['ends_uv']])
                if not (a.get('heel_first') and b.get('heel_first')) and np.diff(pair[0],axis=0).ravel()@np.diff(pair[1],axis=0).ravel()<0:
                    pair[1]=pair[1,::-1].copy()
                for ii in range(i,k+1):
                    weight=(t[ii]-t[i])/(t[k]-t[i])
                    image_guide.append((ii,(1-weight)*pair[0]+weight*pair[1],max(a['sigma_px'],b['sigma_px'])))
            if image_guide:
                image_i,uv,sig=zip(*image_guide);guide=T(np.array(uv));trace_sigma=T(sig)
        background=window.get('clear_background')
        if background:
            if window['support']:raise ValueError('Free-foot background mask on a support foot')
            selected=np.flatnonzero((t>=background['range'][0]-1e-8)&(t<=background['range'][1]+1e-8))
            fields=T(grip_negative_space(rec,pts[frames[selected]],background))[:,None]
            crop=T(background['crop']);samples=torch.linspace(0,1,9,device='cuda')[None,:,None]
            marked=[(t[i],v['leftmost_uv']) for i,v in data if 'leftmost_uv' in v]
            tt,xy=map(np.asarray,zip(*marked))
            trace=T(np.stack([np.interp(t[selected],tt,a) for a in xy.T],1))
            sight=T((t[selected]>=tt[0]-.021)&(t[selected]<=tt[-1]))
        if window.get('source_ankle'):
            g0=gain.cpu().numpy()
            samples=sorted((t[i],np.asarray(e['ends_uv'])[np.argsort(np.asarray(e['ends_uv'])[:,0])]) for i,e in data)
            sample_t,edges=map(np.asarray,zip(*samples))
            uv_guide=T(np.stack([np.interp(t,sample_t,k) for k in edges.reshape(len(edges),4).T],1).reshape(n,2,2))
            guide_weight=T(((t>=sample_t[0])&(t<=sample_t[-1])).astype(float))*gain
            boot_seed=glide_orientation_seed(t,data,J[:,4].cpu().numpy(),p['mount_local_m'][s],
                                             R[frames,knee],R[frames,ankle],g0)
            # Swivel the knee around the hip-to-ankle line. A nearly extended
            # leg can shed compensating hip and ankle twists while the ankle
            # and the visible runner keep their positions.
            axis=unit(j[frames,ankle]-j[frames,hip]);angles=np.linspace(-np.pi,np.pi,73)
            turns=Rotation.from_rotvec((axis[:,None]*angles[None,:,None]).reshape(-1,3)).as_matrix().reshape(n,-1,3,3)
            alternative=turns@R[frames,knee,None]
            cosine=((alternative.transpose(0,1,3,2)@boot_seed[:,None]).trace(axis1=2,axis2=3)-1)/2
            shift=((turns-np.eye(3))@(j[frames,knee]-j[frames,hip])[:,None,:,None])
            _,kj=cam.with_jacobian(j[frames,knee,None]/scale,frames)
            duv=(kj[:,0,None]/scale@shift).squeeze(-1)
            cost=10*np.maximum(.50-cosine,0)**2+(duv**2).sum(2)/7.**2+.06*angles**2
            travel=np.angle(np.exp(1j*(angles[:,None]-angles[None,:])))
            val=cost[0]+4*angles**2;back=[]
            for c in cost[1:]:
                choices=val[:,None]+(travel/.24)**2
                back.append(choices.argmin(0));val=c+choices.min(0)
            route=[int(np.argmin(val+4*angles**2))]
            for b in reversed(back):route.append(b[route[-1]])
            swivel=gaussian_filter1d(np.unwrap(angles[route[::-1]]),1.3,mode='nearest')
            r1=T(Rotation.from_rotvec(axis*(g0*swivel)[:,None]).as_matrix()@R[frames,hip])
            boot_seed=T(boot_seed)
        if end_on:
            from scipy.spatial.transform import Slerp
            observed=[(e['t'],e['end_on_x']) for _,e in data if 'end_on_x' in e]
            observed.sort()
            if len(observed)<2:
                raise ValueError('A foreshortened glide needs two native shoe-width observations')
            obs_t,limits=map(np.asarray,zip(*observed))
            envelope=T(np.stack([np.interp(t,obs_t,limits[:,k]) for k in range(2)],1))
            interval=T(((t>=obs_t[0])&(t<=obs_t[-1])).astype(float))
            direction=g[frames,s,5]-g[frames,s,3]
            heading=np.unwrap(np.arctan2(direction[:,1],direction[:,0]))
            ends=np.unwrap(heading[[0,-1]])
            yaw_seed=T(np.interp(t,t[[0,-1]],ends)-heading)*gain
            # Preserve the ankle's actual inclination. Choose between the
            # two depth directions using the approach and departure poses.
            ankle_guide=T(Slerp(t[[0,-1]],Rotation.from_matrix(local[frames[[0,-1]],ankle]))(t).as_matrix())
            ankle_origin=T(j[frames,ankle])
        if pivot_pelvis:
            # A nearly straight knee has no remaining reach. Pivot about the
            # opposite hip to retain the photographed pose of the other skate.
            pelvis=T(R[frames,0]);opposite_hip=2-s
            pivot=T(j[frames,opposite_hip]);lateral=T(j[frames,hip])-pivot
            spine_arm=T(j[frames,3])-pivot;root_arm=T(j[frames,0])-pivot
            ident=torch.eye(3,device='cuda')
            upper_ids=[12,15,16,17,18,19,20,21]
            _,upper_j=cam.with_jacobian(j[frames][:,upper_ids]/scale,frames)
            upper_j=T(upper_j/scale)
            upper_arm=T(j[frames][:,upper_ids]-j[frames,3,None])
            def pelvic_turn(par):
                return pelvis@axis_angle_to_matrix(par[:,7:10])@pelvis.transpose(1,2)
        def pose():
            par=(basis@controls)*gain[:,None];thigh=r1@axis_angle_to_matrix(par[:,:3]);bend=par[:,3]
            shin=thigh@rk@axis_angle_to_matrix(torch.stack((bend,0*bend,0*bend),1))
            if end_on:
                # A foreshortened gliding rail changes heading on the ice.
                # Exchange yaw in world space. Pitching the toe towards the
                # camera can fit the same horizontal pixels while lifting it.
                zero=torch.zeros_like(bend)
                yaw=axis_angle_to_matrix(torch.stack((zero,zero,yaw_seed+par[:,4]),1))
                tilt=axis_angle_to_matrix(torch.stack((.065*par[:,5].tanh(),zero,.065*par[:,6].tanh()),1))
                boot=yaw@ra@tilt
            elif dimensional_seed or phase_grip:
                boot=guided@axis_angle_to_matrix(par[:,4:7])
            elif window.get('source_ankle'):
                boot=boot_seed@axis_angle_to_matrix(par[:,4:7])
            elif reseed:
                boot=shin@ankle_seed@axis_angle_to_matrix(par[:,4:7])
            else:
                boot=ra@axis_angle_to_matrix(par[:,4:7])
            dk=thigh@seg1-base_k;da=dk+base_k+shin@seg2-base_a
            if pivot_pelvis:
                displacement=(pelvic_turn(par)-ident)@lateral[:,:,None]
                dk=dk+displacement.squeeze(-1);da=da+displacement.squeeze(-1)
            dg=da[:,None]+((boot@ra.transpose(1,2)-torch.eye(3,device='cuda'))[:,None]@lever[:,:,:,None]).squeeze(-1)
            return par,thigh,shin,boot,dk,da,dg
        sole=window.get('filmed_sole')
        if sole:
            from .programme_world_player import equipment
            shell=T(equipment(p)[s,:14]);ankle_pos=T(j[frames,ankle])
            floor0=steel[:,3:,2].amin(1)
            floor_weight=(.026-floor0).div(.018).clamp(0,1)
            level=None
            if 'level_ice' in window:
                lo0,hi0=window['level_ice']
                level=T(ease((t-lo0+.06)/.06)*ease((hi0+.06-t)/.06))
                floor0=(1-level)*floor0;floor_weight=torch.maximum(floor_weight,level)
            cuff_rows=[(i,e) for i,e in data if 'cuff_uv' in e]
        for step in range(185):
            par,thigh,shin,boot,dk,da,dg=pose();new=old+(J@dg[:,:,:,None]).squeeze(-1)
            if reseed or window.get('turning_grip') or trace_sequence:
                v=torch.gradient(dg,spacing=(float(np.median(np.diff(t))),),dim=(0,))[0]
                new=new+(J@(v*(row*readout[:,None])[:,:,None])[:,:,:,None]).squeeze(-1)
            obs=[]
            for i,e in data:
                curve=new[i,3:]
                if 'toe_uv' in e:
                    # Front of the exposed toe cap at sole height, including
                    # the end view where the near and far steel ends overlap.
                    offset=(new[i,1]-T(e['toe_uv']))/e['sigma_px']
                    obs.append(torch.sqrt(1+offset.square().sum())-1)
                elif 'leftmost_uv' in e:
                    # The toe, tail and lower leather alternate on the silhouette.
                    sole=new[i,1:];weight=torch.softmax(-sole[:,0]/2.,dim=0)
                    point=(sole*weight[:,None]).sum(0)
                    obs.append((torch.sqrt(1+((point-T(e['leftmost_uv']))/e['sigma_px']).square().sum())-1)*3)
                elif 'occluding_left' in e:
                    excess=torch.relu(e['occluding_left']-new[i,1:,0].amin())
                    obs.append((torch.sqrt(1+(excess/e['sigma_px'])**2)-1)*2)
                elif 'ends_uv' in e:
                    target=T(e['ends_uv'])
                    ends=curve[[0,-1]]
                    def matching(points):
                        return (torch.sqrt(1+(points-target).square().sum(1)/e['sigma_px']**2)-1).mean()
                    error=matching(ends)
                    if not e.get('heel_first'):error=torch.minimum(error,matching(ends.flip(0)))
                    obs.append(error)
                elif 'runner_y_band' in e:
                    low,high=e['runner_y_band']
                    overflow=torch.relu(low-curve[:,1])+torch.relu(curve[:,1]-high)
                    obs.append((torch.sqrt(1+(overflow/3.)**2)-1).mean())
                elif 'end_on_x' in e:
                    left,right=e['end_on_x']
                    excess=torch.stack((torch.relu(left-curve[:,0].amin()),torch.relu(curve[:,0].amax()-right)))
                    obs.append((torch.sqrt(1+(excess/2.2).square())-1).sum())
                elif 'lower_y' in e:
                    dy=curve[:,1].amax()-e['lower_y']
                    obs.append(torch.sqrt(1+(dy/2.25)**2)-1)
                else:
                    curves=curve[None]
                    if blur and blur['range'][0]<=t[i]<=blur['range'][1] and 0<i<n-1:
                        span=blur['half_exposure_frames']
                        curves=torch.stack((curve+span*(new[i-1,3:]-curve),curve,curve+span*(new[i+1,3:]-curve)))
                    seg=curves[:,1:]-curves[:,:-1]
                    v=T(e['curve'])[:,None,None]-curves[None,:,:-1]
                    a=((v*seg).sum(-1)/seg.square().sum(-1).clamp_min(.08)).clamp(0,1)
                    dist=(v-a[:,:,:,None]*seg).square().sum(-1).amin(2)
                    error=dist.amin(1)
                    if len(curves)>1:error=.72*error+.28*dist[:,1]
                    image_loss=(torch.sqrt(1+error/2.8**2)-1).mean()
                    # A long exposed ridge identifies height and tangent even
                    # when motion blur hides the toe and heel endpoints. A
                    # single steep toe touching the ridge cannot explain it.
                    band=window.get('visible_central_steel')
                    if band and band[0]<=t[i]<=band[1] and len(e['curve'])>=2:
                        pixels=T(e['curve']);axis=pixels[-1]-pixels[0];length=axis.norm()
                        normal=torch.stack((-axis[1],axis[0]))/length.clamp_min(1)
                        middle=(curve[1]-pixels.mean(0))@normal
                        slope=(curve[-1]-curve[0])@normal
                        weight=((length-22)/35).clamp(0,1)
                        image_loss+=weight*(1.15*(torch.sqrt(1+(middle/2.8).square())-1)
                                            +.55*(torch.sqrt(1+(slope/6.).square())-1))
                    obs.append(image_loss)
            loss=4*torch.stack(obs).mean()
            if sole:
                z=(steel+dg)[:,3:,2].amin(1)
                bottom=(ankle_pos[:,None]+da[:,None]+(boot[:,None]@shell[:,:,None]).squeeze(-1))[:,:,2].amin(1)
                loss+=4*(floor_weight*((z-floor0)/.0025).square()).mean()
                if level is not None:
                    actual=(steel+dg)[:,[3,5],2]
                    loss+=(level*(torch.relu((actual[:,1]-actual[:,0]).abs()-.023)/.007).square()).mean()
                loss+=3*((torch.relu(-.001-z)/.002).square()+(torch.relu(-.001-bottom)/.002).square()).mean()
                if cuff_rows:
                    ci=[i for i,_ in cuff_rows];cuv=T([e['cuff_uv'] for _,e in cuff_rows])
                    loss+=1.4*(torch.sqrt(1+((new[ci,0]-cuv)/7.).square().sum(1))-1).mean()
                for rot0 in (boot,shin.transpose(1,2)@boot,thigh):
                    step_r=rot0[1:]@rot0[:-1].transpose(1,2)
                    angle_change=(step_r[1:]-step_r[:-1]).square().sum((1,2))
                    loss+=.33*(angle_change/(2*.063**2)).mean()+.14*torch.relu(angle_change.amax()/(2*.13**2)-1)
            if shell_trace:
                centre=.12*new[:,0]+.44*(new[:,1]+new[:,2])
                error=(centre[shell_i]-shell_uv).square().sum(1)
                loss+=4.*error.mean()/4.5**2+.55*error.amax()/6.**2
                chord=new[:,5]-new[:,3]
                reference_chord=old[:,5]-old[:,3]
                loss+=.95*((chord-reference_chord)/7.).square().mean()
            if ridge:
                # Across one shutter opening, different material occupies
                # successive parts of the streak. Bound the central instant
                # using the portion left after subtracting that swept motion.
                current=new[active,3:];center=current[:,1]
                travel=.5*(new[active+1,4]-new[active-1,4])
                smear=blur['half_exposure_frames']*(travel*tangent).sum(1).abs()
                extent=(stroke_len*.5-smear).clamp_min(0)
                abscissa=((current-observed_mid[:,None])*tangent[:,None]).sum(2)
                overflow=torch.relu(abscissa.amin(1)+extent)+torch.relu(extent-abscissa.amax(1))
                middle=((center-observed_mid)*normal).sum(1)
                tilt=((current[:,2]-current[:,0])*normal).sum(1)
                loss+=3*(overflow/3.).square().mean()+4*(middle/3.).square().mean()
                loss+=1.5*(torch.relu(tilt.abs()-6.)/5.).square().mean()
            if end_view_turn:
                ends_x=new[span,3:,0]
                low=ends_x.amin(1);high=ends_x.amax(1)
                width_error=(high-low-width_x)/4.5
                centre_error=((high+low)*.5-centre_x)/3.2
                err=width_error.square()+centre_error.square()
                loss+=6*err.mean()+.65*err.amax()
            if pivot_pelvis:
                turn=pelvic_turn(par)
                spine_shift=((turn-ident)@spine_arm[:,:,None]).squeeze(-1)
                torso_turn=axis_angle_to_matrix(par[:,10:13])
                upper_shift=spine_shift[:,None]+((torso_turn-ident)[:,None]@upper_arm[:,:,:,None]).squeeze(-1)
                upper_drift=(upper_j@upper_shift[:,:,:,None]).squeeze(-1).norm(dim=2)
                # Keep the head, shoulders and both arms on their image tracks,
                # including the hand near the raised skate in a catch rotation.
                loss+=2.2*(torch.relu(upper_drift-3.5)/3.).square().mean()
                loss+=.32*(torch.relu(upper_drift-6.)/3.).square().amax()
                loss+=1.6*(spine_shift/.012).square().sum(1).mean()
                loss+=.17*(par[:,7:10]/.27).square().mean()+.22*(par[:,10:13]/.12).square().mean()
                loss+=.7*(torch.diff(par[:,7:],n=2,dim=0)/.025).square().mean()
            if trace_sequence and image_guide:
                ends=new[list(image_i)][:,[3,5]]
                direct=(ends-guide).square().sum(2).mean(1)
                rev=(ends.flip(1)-guide).square().sum(2).mean(1)
                loss+=4.8*(torch.sqrt(1+torch.minimum(direct,rev)/trace_sigma.square())-1).mean()
                if dimensional_seed:
                    error=torch.minimum(direct,rev)/trace_sigma.square()
                    loss+=7.*error.mean()+.85*error.amax()
                relative=T(R[frames,0]).transpose(1,2)@boot
                spin_step=relative[1:]@relative[:-1].transpose(1,2)
                loss+=.32*torch.diff(spin_step,dim=0).square().sum((1,2)).mean()/.064**2
            if window.get('retain_overlapping_reads'):
                for i,e in data:
                    if 'ends_uv' not in e:continue
                    target=T(e['ends_uv']);tangent=target[1]-target[0]
                    normal=torch.stack((-tangent[1],tangent[0]))/tangent.norm().clamp_min(1.)
                    err=(new[i,3:]-target.mean(0))@normal
                    loss+=.8*(torch.sqrt(1+(err/(e['sigma_px']+.5)).square())-1).mean()
            if dimensional_seed:
                orientation=shin.transpose(1,2)@boot
                cosine=(orientation.diagonal(dim1=1,dim2=2).sum(1)-1)/2
                loss+=5.0*(gain*torch.relu(.28-cosine).square()).mean()
                increment=orientation[1:]@orientation[:-1].transpose(1,2)
                loss+=.75*(torch.diff(increment,dim=0)/.083).square().sum((-2,-1)).mean()
            if background:
                current=new[selected]
                line=torch.cat([current[:,a,None]+samples*(current[:,b,None]-current[:,a,None])
                                for a,b in [(3,4),(4,5),(1,2)]],1)
                coord=2*(line-crop[:2])/(crop[2:]-1)-1
                dist=torch.nn.functional.grid_sample(fields,coord[:,:,None],align_corners=True,padding_mode='border')[:,0,:,0]
                loss+=2.6*(dist/3.5).square().mean()+.26*(dist.amax()/3.5).square()
                # Several nodes may be equally far left in an end view.
                # A low endpoint protruding into the board cannot explain a
                # short glint that emerges higher up beside the athlete's face.
                nodes=current[:,1:];du=nodes[:,:,0]-nodes[:,:,0].amin(1,keepdim=True)
                near=torch.exp(-du/4.5)
                err=torch.relu((nodes[:,:,1]-trace[:,None,1]).abs()-10.)
                loss+=1.65*(sight[:,None]*near*(err/5).square()).mean()
            if window.get('turning_grip'):
                relative=T(R[frames,0]).transpose(1,2)@boot
                step_rotation=relative[:-1].transpose(1,2)@relative[1:]
                loss+=.5*torch.diff(step_rotation,dim=0).square().sum((1,2)).mean()/.08**2
            if sweep:
                centre=.12*new[:,0]+.44*(new[:,1]+new[:,2])
                old_centre=.12*old[:,0]+.44*(old[:,1]+old[:,2])
                loss+=4.2*(torch.sqrt(1+(centre[marked]-marked_uv).square().sum(1)/4.5**2)-1).mean()
                loss+=.25*(torch.sqrt(1+(centre-old_centre).square().sum(1)/7.**2)-1).mean()
                ys=new[:,3:,1]
                excess=torch.relu(band_y[:,0]-band_margin-ys.amin(1))+torch.relu(ys.amax(1)-band_y[:,1]-band_margin)
                loss+=(band_weight*excess.square()).sum()/band_weight.sum().clamp_min(1)/3.2**2
            elif reseed:
                loss+=.09*((new[:,0]-old[:,0]).square().sum(1)/8.**2).mean()
                loss+=.38*par[:,4:7].square().sum(1).mean()/.26**2
                # An unsigned end view can otherwise turn a small visible
                # chord into a large vertical blade. Keep the photographed
                # midpoint, span and slope through the surrounding exposures.
                ends=new[:,[3,5]]
                direct=(ends-uv_guide).square().sum(2).mean(1)
                reverse=(ends.flip(1)-uv_guide).square().sum(2).mean(1)
                loss+=2.8*(guide_weight*torch.minimum(direct,reverse)).sum()/guide_weight.sum().clamp_min(1)/4.**2
                rise=(steel[:,5,2]+dg[:,5,2])-(steel[:,3,2]+dg[:,3,2])
                loss+=1.4*(gain*torch.relu(rise.abs()-.055).square()).mean()/.022**2
            else:
                loss+=.15*((new[:,:3]-old[:,:3]).square().sum(2)/5.8**2).mean()
            if reseed:
                relative=shin.transpose(1,2)@boot
                # Keep the local pose free on all three axes. Penalise a
                # half turn and fast changes relative to the rotating shin.
                cosine=(relative.diagonal(dim1=1,dim2=2).sum(1)-1)/2
                loss+=8*(gain*torch.relu(.40-cosine).square()).mean()
                change=relative[:-1].transpose(1,2)@relative[1:]
                loss+=.7*torch.diff(change,dim=0).square().sum((1,2)).mean()/.055**2
                loss+=.18*torch.diff(relative,dim=0).square().sum((1,2)).mean()/.20**2
            loss+=.12*(dk.square().sum(1).mean()/.034**2+da.square().sum(1).mean()/.045**2)+.10*par.square().mean()/.13**2
            smooth_motion=dg
            if grip_frame is not None:
                # The hands, lower boot and athlete turn together. A correction
                # fixed in that rotating frame has large world acceleration.
                smooth_motion=(grip_frame[:,None]@dg[:,:,:,None]).squeeze(-1)
                held=(grip_frame[:,None]@(steel+dg-steel[:,4:5]-dg[:,4:5])[:,:,:,None]).squeeze(-1)
                loss+=.40*torch.diff(held[:,3:],n=2,dim=0).square().sum(2).mean()/.004**2
                if phase_grip:
                    guide_delta=((guided@ra.transpose(1,2)-torch.eye(3,device='cuda'))[:,None]@lever[:,:,:,None]).squeeze(-1)
                    smooth_motion=(grip_frame[:,None]@(dg-guide_delta)[:,:,:,None]).squeeze(-1)
                    for indices,tangent,length in ordered:
                        extent=((new[indices,5]-new[indices,3])*tangent).sum(1)
                        loss+=3*(torch.relu(length-extent)/4.).square().mean()
            if dimensional_seed:
                seed_delta=((guided@ra.transpose(1,2)-torch.eye(3,device='cuda'))[:,None]@lever[:,:,:,None]).squeeze(-1)
                smooth_motion=dg-seed_delta
            if sweep:
                # Smooth actual blade motion in a frame turning with the athlete.
                # Smoothing the correction alone would reproduce baseline ankle flips.
                arm=lever+dg-da[:,None]
                smooth_motion=(pelvis_axes[:,None]@arm[:,:,:,None]).squeeze(-1)
                loss+=.45*torch.diff(da,n=2,dim=0).square().sum(1).mean()/.0038**2
            elif reseed:
                smooth_motion=lever+dg-da[:,None]
                loss+=.60*torch.diff(da,n=2,dim=0).square().sum(1).mean()/.0038**2
            if end_on:
                smooth_motion=steel+dg-(ankle_origin+da)[:,None]
                ankle_local=shin.transpose(1,2)@boot
                loss+=.4*(gain*(ankle_local-ankle_guide).square().sum((1,2))).mean()/.55**2
                left=new[:,3:,0].amin(1)
                right=new[:,3:,0].amax(1)
                over=torch.relu(envelope[:,0]-left)+torch.relu(right-envelope[:,1])
                offcentre=torch.relu(((left+right)*.5-envelope.mean(1)).abs()-5.)
                loss+=(interval*(over.square()+.5*offcentre.square())).sum()/interval.sum().clamp_min(1)/2.7**2
                loss+=.6*torch.diff(da,n=2,dim=0).square().sum(1).mean()/.0035**2
            loss+=.65*torch.diff(smooth_motion,n=2,dim=0).square().sum(2).mean()/.004**2
            loss+=1.0*torch.diff(smooth_motion,n=3,dim=0).square().sum(2).mean()/.0035**2
            loss+=.95*torch.relu(torch.minimum(flex,flex*0-.035)-flex-par[:,3]).square().mean()/.03**2
            if blur:
                # During a fast swing the photograph integrates a moving
                # runner. Constrain the physical rotations on the source clock,
                # including any oscillation already present in the reference.
                ankle_rotation=shin.transpose(1,2)@boot
                hip_local=T(R[frames,0]).transpose(1,2)@thigh
                for rotation,sigma in ((boot,.068),(ankle_rotation,.092),(hip_local,.10)):
                    change=rotation[:-1].transpose(1,2)@rotation[1:]
                    loss+=.70*(torch.diff(change,dim=0).square().sum((1,2))*gain[1:-1]).mean()/sigma**2
                # No fixed axis or limit on the range of ankle articulation.
                loss+=.12*(torch.diff(ankle_rotation,dim=0).square().sum((1,2))*gain[1:]).mean()/.23**2
            if window['support']:
                # Keep the observed approach and exit levels. Only the rapid
                # vertical excursion is penalised; the absolute ice datum is free.
                z=steel[:,3:,2]+dg[:,3:,2]
                if window.get('retain_overlapping_reads') and not end_on:
                    z=z.amin(1,keepdim=True)
                if end_on:
                    extra_tilt=torch.relu((z[:,-1]-z[:,0]).abs()-.06)
                    loss+=(gain*extra_tilt.square()).mean()/.018**2
                    chord=new[:,-1]-new[:,3]
                    loss+=1.4*(gain[1:-1]*torch.diff(chord,n=2,dim=0).square().sum(1)).mean()/1.8**2
                    angular_step=boot[1:]@boot[:-1].transpose(1,2)
                    loss+=.7*(gain[1:-1]*torch.diff(angular_step,dim=0).square().sum((1,2))).mean()/.028**2
                    # In an end view the lowest visible part is more reliable
                    # than either endpoint, whose depth order is unresolved.
                    base_low=old[:,3:,1].amax(1)
                    loss+=.5*(gain*torch.relu((new[:,3:,1].amax(1)-base_low).abs()-3.0).square()).mean()/2.5**2
                loss+=1.6*torch.diff(z,n=2,dim=0).square().mean()/.005**2
                loss+=.48*torch.diff(z,dim=0).square().mean()/.009**2
            opt.zero_grad();loss.backward();opt.step()
            if step in (85,130,163):opt.param_groups[0]['lr']*=.42
        with torch.no_grad():par,thigh,shin,boot,_,_,_=pose()
        a,b,c=(x.cpu().numpy() for x in (thigh,shin,boot))
        parent=R[frames,0]
        if pivot_pelvis:
            with torch.no_grad():
                turn=pelvic_turn(par);root[frames]=(pivot+(turn@root_arm[:,:,None]).squeeze(-1)).cpu().numpy()
                parent=(turn@pelvis).cpu().numpy()
            keep=parent.transpose(0,2,1)
            torso_turn=axis_angle_to_matrix(par[:,10:13]).cpu().numpy()
            for bone,mat in [(0,parent),(opposite_hip,keep@R[frames,opposite_hip]),(3,keep@torso_turn@R[frames,3])]:
                value=make_quat(mat);original=q[frames,bone]
                q[frames,bone]=np.where((original*value).sum(1,keepdims=True)<0,-value,value)
        loc=np.stack((parent.transpose(0,2,1)@a,a.transpose(0,2,1)@b,b.transpose(0,2,1)@c),1)
        quat=make_quat(loc);bones=[hip,knee,ankle];oldq=q[np.ix_(frames,bones)]
        q[np.ix_(frames,bones)]=np.where((quat*oldq).sum(2,keepdims=True)<0,-quat,quat)
    # A repaired false revolution can change the quaternion lift on exit.
    # Keep the physical pose and select the continuous signs before Hermite interpolation.
    signs=np.where((q[1:]*q[:-1]).sum(2)<0,-1.,1.)
    q[1:]*=np.cumprod(signs,axis=0)[...,None]
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=q,pelvis_world_m=root,runner_fragment_sha256=_sha256(reads)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'native_runner_fragments',source=_sha256(path),reads=_sha256(reads),sha256=_sha256(dest),path=str(dest))
    return dest


def review_native_fragments(reference,path,reads):
    from .programme_world_player import dump
    doc=native_fragment_reads(reads);rows=[]
    with np.load(path) as z:
        if str(z['runner_fragment_sha256'])!=_sha256(reads) or str(z['source_sha256'])!=doc['source_sha256']:
            raise ValueError('Wrong native runner readings')
    for w in doc['windows']:
        s=int(w['side']=='right')
        for read in w['reads']:rows.append(dict(side=s,**read))
    for par,outkey in ((reference,'before_px'),(path,'after_px')):
        done=set()
        for file in sorted(par.with_suffix('').glob('s??.npz')):
            with np.load(file) as z:
                pts=z['pts'];u=z['skate6_uv']
                for i,row in enumerate(rows):
                    stamp=round(row['t']*doc['time_base'][1]/doc['time_base'][0])
                    if not pts[0]<=stamp<=pts[-1]:continue
                    ind=np.searchsorted(pts,stamp)
                    if pts[ind]!=stamp:raise ValueError('Missing source exposure for local steel check')
                    curve=u[ind,row['side'],3:]
                    if 'toe_uv' in row:
                        error=np.linalg.norm(u[ind,row['side'],1]-row['toe_uv'])
                    elif 'leftmost_uv' in row:
                        sole=u[ind,row['side'],1:];weight=np.exp(-(sole[:,0]-sole[:,0].min())/2.)
                        error=np.linalg.norm(np.average(sole,axis=0,weights=weight)-row['leftmost_uv'])
                    elif 'occluding_left' in row:
                        error=max(0.,row['occluding_left']-u[ind,row['side'],1:,0].min())
                    elif 'ends_uv' in row:
                        ends=curve[[0,-1]];target=np.asarray(row['ends_uv'])
                        error=np.linalg.norm(ends-target,axis=1).mean()
                        if not row.get('heel_first'):error=min(error,np.linalg.norm(ends[::-1]-target,axis=1).mean())
                    elif 'runner_y_band' in row:
                        low,high=row['runner_y_band']
                        error=max(float(low-curve[:,1].min()),float(curve[:,1].max()-high),0.)
                    elif 'end_on_x' in row:
                        left,right=row['end_on_x']
                        error=max(float(left-curve[:,0].min()),float(curve[:,0].max()-right),0.)
                    elif 'lower_y' in row:error=abs(curve[:,1].max()-row['lower_y'])
                    else:
                        v=np.asarray(row['curve'])[:,None]-curve[None,:-1];d=np.diff(curve,axis=0)
                        a=np.clip((v*d).sum(-1)/(d*d).sum(-1).clip(.08),0,1)
                        error=np.linalg.norm(v-a[:,:,None]*d,axis=2).min(1).mean()
                    row[outkey]=float(error);done.add(i)
        if len(done)!=len(rows):raise ValueError('Missing complete native exposure check')
    def summary(checks):
        return {k:dict(n=len(checks),median=float(np.median([v[k] for v in checks])),maximum=max(v[k] for v in checks))
                for k in ('before_px','after_px')} if checks else {}
    checks=[row for row in rows if row['role']=='check']
    result=dict(source_sha256=doc['source_sha256'],parameter_sha256=_sha256(path),reference_sha256=_sha256(reference),
                reads=str(reads),reads_sha256=_sha256(reads),rows=rows,
                heldout_px=summary([r for r in checks if not {'end_on_x','runner_y_band','ends_uv','leftmost_uv','occluding_left','toe_uv'}.intersection(r)]),
                heldout_toe_px=summary([r for r in checks if 'toe_uv' in r]),
                heldout_visible_extreme_px=summary([r for r in checks if 'leftmost_uv' in r]),
                heldout_endpoint_px=summary([r for r in checks if 'ends_uv' in r]),
                heldout_sweep_band_excess_px=summary([r for r in checks if 'runner_y_band' in r]),
                heldout_extent_excess_px=summary([r for r in checks if 'end_on_x' in r]))
    for window in doc['windows']:
        if not window.get('held_spin_phase'):continue
        stamps=[row['t'] for row in window['reads'] if 'curve' in row]
        first,last=min(stamps),max(stamps)
        time=np.linspace(first,last,round((last-first)/.005)+1)
        side=int(window['side']=='right')
        check=dict(side=window['side'],source_s=[first,last],samples=len(time))
        for label,parameters in [('before',reference),('after',path)]:
            state=ProgrammeMotion(parameters)(time)
            steel=state['skates'][:,side,5]-state['skates'][:,side,3]
            face=state['rotations'][:,0,:,2]
            def winding(axis):
                return np.unwrap(np.arctan2(axis[:,1],axis[:,0]))/(2*np.pi)
            blade=winding(steel);trunk=winding(face)
            speed=np.diff(blade)/np.diff(time)*np.sign(trunk[-1]-trunk[0])
            check[label]=dict(blade_turns=float(blade[-1]-blade[0]),pelvis_turns=float(trunk[-1]-trunk[0]),
                              reverse_duration_s_over_half_turn_per_s=float(np.diff(time)[speed<-.5].sum()))
        result.setdefault('held_spin_motion',[]).append(check)
    dump(path.with_suffix('')/'native_runner_review.json',result)
    return result


def phase_direction(phase,jac,heeltoe,confidence,shin_forward):
    # A single front view does not identify the direction in depth. Follow
    # its phase from the preceding and following views of the *same foot*.
    # Working in the rotating frame retains the full turn at foreshortening.
    grid=np.linspace(-np.pi,np.pi,144,endpoint=False)
    offsets=np.angle(np.exp(1j*(grid[None,:]-grid[:,None])))
    theta=phase[:,None]+grid
    vec=np.stack((np.cos(theta),np.sin(theta)),2)
    span=np.linalg.norm(jac[:,0,:2],axis=1)*.22
    predicted=(vec*jac[:,None,0,:2]).sum(2)*.22
    err=(predicted-heeltoe[:,0,None])/(.095*span[:,None]+3.)
    energy=confidence[:,None]*(np.sqrt(1+err**2)-1)
    shin=unit(shin_forward[:,:2]);energy+=1.2*(1-(vec*shin[:,None]).sum(2))
    penalty=38*offsets**2+130*np.maximum(abs(offsets)-.13,0)**2
    best=energy[0].copy();parent=np.zeros((len(phase),len(grid)),np.int16)
    for i in range(1,len(phase)):
        trial=best[:,None]+penalty;parent[i]=trial.argmin(0);best=energy[i]+trial.min(0)
    path=np.empty(len(phase),int);path[-1]=best.argmin()
    for i in range(len(path)-1,0,-1):path[i-1]=parent[i,path[i]]
    return phase+gaussian_filter1d(np.unwrap(grid[path]),1.6,mode='nearest')


def support_episodes(annotation,event):
    episodes=[(r['range'][0],r['range'][1],int(r['support']=='right')) for r in event['spin_holds']+annotation.get('other_single_support',[])]
    for e in annotation['spins']:
        t=e['support_times'];w=e['right_weight']
        episodes.extend((a,b,int(x)) for a,b,x,y in zip(t,t[1:],w,w[1:]) if x==y)
    return episodes


def fit(reg,out,path,evidence,events,marks,version,*,extend=False):
    rec,pts,shots,cam=calibration(reg);scale=cam.info['metres_per_scene_unit'];fn=ProgrammeMotion(path);f=fn.packet
    times=fn.times;p=f['pelvis_world_m'];mat=quat_matrices(f['local_quaternion']);mount=f['mount_local_m']
    j,R,gear,com=state=evaluate_fk(p,mat,f,mount);result=mat.copy();n=len(p)
    raw=[];pixel=[];sizes=[];raw_hash=rec['source']['sha256']
    for shot in shots:
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:
            if str(z['source_sha256'])!=raw_hash:raise ValueError('Source landmark mismatch')
            raw.append(z['whole'])
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:pixel.append(z['skate6_uv'])
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:sizes.append(z['roi'][:,2])
    raw=np.nan_to_num(np.concatenate(raw));pixel=np.concatenate(pixel)
    with np.load(evidence.with_suffix('')/'support_templates.npz') as z:
        np.testing.assert_array_equal(pts,z['pts']);pos=z['uv'];trust=z['quality']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase_data=dict(z)
    phase=phase_data['phase']
    annotation=json.loads(marks.read_text(encoding='utf8'));event=json.loads(events.read_text(encoding='utf8'))
    if any(x['source_sha256']!=raw_hash for x in [annotation,event]):raise ValueError('Wrong original footage')
    episodes=support_episodes(annotation,event)
    from .programme_source_motion import support_identity
    raw=support_identity(raw,pts,np.concatenate(sizes),episodes)
    trace=[]
    for s in (0,1):
        strength=np.zeros(n);offsets=np.zeros((n,3));twist=np.zeros((n,3))
        for a,b,foot in episodes:
            if s!=foot:continue
            # Start the fit before the first planted frame and continue into
            # the exit. The overlap also protects both sides of a foot change.
            strength=np.maximum(strength,ease(np.minimum(times-a+.18,b+.18-times)/.18))
        support=strength>.00001
        splits=np.flatnonzero(np.diff(support.astype(int),prepend=0,append=0))
        for a,b in splits.reshape(-1,2):
            ix=np.arange(a,b);w=strength[ix];yaw=phase[ix].copy();finite=np.isfinite(yaw)
            if finite.sum()<3:continue
            ii=np.arange(len(ix));valid=ii[finite];yaw_u=np.unwrap(yaw[finite])
            yaw=np.interp(ii,valid,yaw_u)
            # Continue angular velocity through the soft entry and exit margins.
            yaw[:valid[0]]=yaw_u[0]+(ii[:valid[0]]-valid[0])*np.median(np.diff(yaw_u[:5]))
            yaw[valid[-1]+1:]=yaw_u[-1]+(ii[valid[-1]+1:]-valid[-1])*np.median(np.diff(yaw_u[-5:]))
            centre=gear[ix,s,4];uv,J=cam.with_jacobian(centre[:,None]/scale,ix);J=J[:,0]/scale
            toes=raw[ix,17+3*s:19+3*s];heel=raw[ix,19+3*s]
            diff=toes[:,:,:2].mean(1)-heel[:,:2];quality=np.clip((np.minimum(toes[:,:,2].min(1),heel[:,2])-1.8)/2.4,0,1)
            ankle=7+s;shin=R[ix,4+s]
            angle=phase_direction(yaw,J,diff,quality,shin[:,:,2])
            direct=np.column_stack((np.cos(angle),np.sin(angle),np.zeros(len(ix))))
            # Sustained body rotation on a rocker allows a small genuine
            # end-to-end rise. Preserve the slow component of the observed
            # pitch; reconstruct the obscured component from the support pose.
            rise=(gear[ix,s,5,2]-gear[ix,s,3,2])/.28
            pitch=.14*np.tanh(gaussian_filter1d(rise,5,mode='nearest')/.18)
            fore=direct*np.cos(pitch[:,None]);fore[:,2]=np.sin(pitch)
            up=unit(j[ix,4+s]-j[ix,ankle]);up[:,2]=np.maximum(up[:,2],.55)
            lateral=unit(np.cross(up,fore));boot=np.stack((lateral,np.cross(fore,lateral),fore),2)
            change=Rotation.from_matrix(boot@R[ix,ankle].transpose(0,2,1)).as_rotvec()
            if extend:
                # A previously fitted complete turn and its native steel
                # contour stay together. Reopen missing turns in the gaps.
                finished=np.zeros(len(ix))
                for hold in event['spin_holds']:
                    if int(hold['support']=='right')==s:
                        lo,hi=hold['range'];finished=np.maximum(finished,ease(np.minimum(times[ix]-lo,hi-times[ix])/.16))
                for tail in annotation['spins']:
                    lo,hi=tail['range'];finished=np.maximum(finished,ease(np.minimum(times[ix]-lo+.18,hi+.18-times[ix])/.18))
                w=w*(1-finished)
            orient=Rotation.from_rotvec(w[:,None]*change).as_matrix()@R[ix,ankle]
            # Fit the rocker centre to its source footprint. The depth of the
            # camera ray remains tied to the corrected rink trajectory.
            target=centre.copy();available=trust[ix,s];delta=pos[ix,s]-pixel[ix,s,4]
            ray=unit(centre-cam.midpoint['centre'][ix]*scale);view=ray[:,:,None]*ray[:,None]
            source_w=available/4.5**2
            lhs=J.transpose(0,2,1)@J*source_w[:,None,None]+np.eye(3)/.12**2+view/.032**2
            rhs=(J.transpose(0,2,1)@delta[:,:,None])[:,:,0]*source_w[:,None]
            desired=.018+.5*np.abs(.28*np.sin(pitch))
            lhs[:,2,2]+=1/.032**2;rhs[:,2]+=(desired-centre[:,2])/.032**2
            move=np.linalg.solve(lhs,rhs[:,:,None])[:,:,0];move=gaussian_filter1d(move,.8,axis=0,mode='nearest')
            target+=w[:,None]*move
            new_ankle=target-(orient@mount[s,4]);offsets[ix]=new_ankle-j[ix,ankle]
            twist[ix]=w[:,None]*change*.14
            trace.append(dict(side=s,first=float(times[ix[0]]),last=float(times[ix[-1]]),
                              body_turns=float((yaw[-1]-yaw[0])/(2*np.pi)),foot_turns=float((angle[-1]-angle[0])/(2*np.pi))))
        fixed=end_pose(fn,p,state,s,offsets,twist,cam)
        for bone,rotation in zip((1+s,4+s,7+s),fixed):result[support,bone]=rotation[support]
    result=repair(p,result,f,anatomy_only=True)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(f,local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phase_data)
    log(out,'continuous_support_turns',source_episodes=trace,path=str(dest),sha256=_sha256(dest))
    return dest
