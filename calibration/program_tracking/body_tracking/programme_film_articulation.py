"""Joint source-image and temporal fit of the head, limbs and rigid boots on the native clock."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_held_pose import ease
from .programme_ice_brush import surface
from .programme_photo_motion import BODY_IDS,NORMALS,_skin_barrier
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,evaluate_fk,quat_matrices,make_quat
from .programme_world_player import equipment


def facial_material(packet):
    from smplx.vertex_ids import vertex_ids
    with np.load(SMPLX_MODEL) as z:
        shaped=z['v_template']+z['shapedirs'][:,:,:10]@packet['betas']
        landmarks=vertex_ids['smplx']
        ids=[landmarks[k] for k in ('nose','leye','reye','lear','rear')]
        chin=z['f'][z['dynamic_lmk_faces_idx'][0,8]]
        top=np.argmax(shaped[:,1])
        ids=np.r_[ids,chin,top]
        m=(shaped[ids],z['weights'][ids],z['posedirs'][ids].reshape(-1,486).T,0,[])
        return m,z['dynamic_lmk_bary_coords'][0,8].copy()


def face_points(state,packet,material):
    points=surface(state,packet,material[0])
    return np.concatenate((points[:,:5],(points[:,5:8]*material[1][:,None]).sum(1,keepdims=True),points[:,8:9]),1)


def projections(cam,xyz):
    scale=cam.info['metres_per_scene_unit'];uv=[];J=[]
    for a in range(0,len(xyz),128):
        ix=np.arange(a,min(a+128,len(xyz)))
        U,d=cam.with_jacobian(xyz[ix]/scale,ix)
        uv.extend(U);J.extend(d/scale)
    return np.asarray(uv),np.asarray(J)


def fit(reg,out,path,evidence,rails,holds,flights,version,*,contact_files,runner_files,turn_reads,iterations=320):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    model=ProgrammeMotion(path);p=dict(model.packet);t=model.times;n=len(t)
    rec,pts,_,cam=calibration(reg);doc=json.loads(holds.read_text(encoding='utf8'));jumps=json.loads(flights.read_text(encoding='utf8'))
    np.testing.assert_array_equal(pts,p['pts'])
    with np.load(evidence) as z:
        if str(z['source_sha256'])!=doc['source_sha256'] or _sha256(evidence)!=str(p['photo_motion_evidence_sha256']):raise ValueError('Wrong photographic evidence')
        data=dict(z)
    with np.load(rails) as z:
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Different runner film')
        edge=dict(z)
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def mv(r,v):return (r@v[...,None])[...,0]
    def rho(a,scale):return torch.sqrt(1+(a/scale).square().sum(-1))-1
    def avg(x,w):return (x*w).sum()/w.sum().clamp_min(1)
    q=p['local_quaternion'];local=quat_matrices(q);root=p['pelvis_world_m']
    j,R,gear,com=evaluate_fk(root,local,p,p['mount_local_m'])
    state=dict(joints=j,rotations=R);mtl=facial_material(p)
    face=np.concatenate([face_points({k:v[a:a+128] for k,v in state.items()},p,mtl) for a in range(0,n,128)])
    face_offsets=np.einsum('nij,nkj->nki',R[:,15].swapaxes(-1,-2),face-j[:,15,None])
    skin=equipment(p)[:,:14];shell=j[:,[7,8],None]+np.einsum('nfij,fkj->nfki',R[:,[7,8]],skin)
    xyz=np.concatenate((j[:,BODY_IDS],face,gear.reshape(n,12,3),shell.reshape(n,28,3)),1)
    uv,J=projections(cam,xyz);uv0=T(uv);J=T(J);xyz0=T(xyz);base=T(local[:,:22]);original=T(j[:,:22])
    joint_root=T(root);com0=T(com);mid=I(p['mass_ids']);weight=T(p['mass_fraction']);offset=T(p['mass_offsets'])
    face_offsets=T(face_offsets);mount=T(p['mount_local_m']);leather=T(skin);parents=p['parents'][:22];depth=np.zeros(22,int)
    for i in range(1,22):depth[i]=depth[parents[i]]+1
    levels=[np.flatnonzero(depth==k) for k in range(depth.max()+1)];order=I(np.argsort(np.concatenate(levels)))
    blocks=[(I(child),I(np.searchsorted(levels[k],parents[child])),T(p['rest'][child]-p['rest'][parents[child]])) for k,child in enumerate(levels[1:])]
    gain=ease((t-doc['opening']['right_release_s']-.03)/.34)*(1-ease((t-doc['finish']['feet_entry_s']+.22)/.22))
    sub=p['contact_curve_pts'][[0,-1]]*p['time_base'][0]/p['time_base'][1]
    protect=ease(np.maximum(sub[0]-t,t-sub[1])/.30);gain*=protect
    # Keep the low hand/knee brush and deep spin poses supported by the original ice evidence.
    contact_guard=np.ones(n)
    for contact_file in contact_files:
        spec=json.loads(contact_file.read_text(encoding='utf8'))
        if spec['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for ice contacts')
        ranges=[r['range'] for r in spec.get('knee_contacts',[])]+[spec[k] for k in ('knee_on_ice_s','hand_on_ice_s') if k in spec]
        for a,b in ranges:contact_guard=np.minimum(contact_guard,ease(np.maximum(a-t,t-b)/.22))
    gain*=contact_guard
    mix=T(gain[:,None,None]);shot=np.array(cam.shot_ids)
    # Start from the local smooth prediction. The corrections still have image,
    # along-blade motion, rigid-body and articulation residuals at every exposure.
    sm=gaussian_filter1d(q[:,:22],2.9,axis=0,mode='nearest');sm/=np.linalg.norm(sm,axis=2,keepdims=True).clip(.01)
    delta0=Rotation.from_matrix((local[:,:22].swapaxes(-1,-2)@quat_matrices(sm)).reshape(-1,3,3)).as_rotvec().reshape(n,22,3)
    flight=np.zeros(n)
    for e in jumps['flights']:
        off,on=e['off'][0],e['on'][1]
        flight=np.maximum(flight,ease((t-off+.22)/.22)*ease((on+.22-t)/.22))
    # Initialize head and neck in a common thoracic frame. A monocular spin
    # prior can turn the head through half a turn while preserving its centre.
    # The photographed facial surface, shoulders and arm positions then decide
    # the actual orientation, including through profile and rear views.
    for bone in (12,15):
        smoothed=Rotation.from_quat(sm[:,bone]).as_rotvec()
        short=smoothed*np.minimum(1,.38/np.linalg.norm(smoothed,axis=1,keepdims=True).clip(1e-8))
        wanted=smoothed+(short-smoothed)*flight[:,None]
        delta0[:,bone]=Rotation.from_matrix(local[:,bone].swapaxes(-1,-2)@Rotation.from_rotvec(wanted).as_matrix()).as_rotvec()
    seed=T(delta0);delta=torch.nn.Parameter(torch.zeros_like(seed))
    def posed():
        pad=torch.cat((delta[:1].expand(2,-1,-1),delta,delta[-1:].expand(2,-1,-1)))
        move=(pad[:-4]+4*pad[1:-3]+6*pad[2:-2]+4*pad[3:-1]+pad[4:])/16
        loc=base@axis_angle_to_matrix(mix*(seed+move))
        pos=[joint_root[:,None]];rot=[loc[:,:1]]
        for child,parent,vec in blocks:
            r=rot[-1][:,parent]
            pos.append(pos[-1][:,parent]+mv(r,vec));rot.append(r@loc[:,child])
        pos=torch.cat(pos,1)[:,order];r=torch.cat(rot,1)[:,order]
        centre=((pos[:,mid]+mv(r[:,mid],offset))*weight[None,:,None]).sum(1)
        pos=pos+(com0-centre)[:,None]
        ankle=r[:,[7,8],None];point=pos[:,[7,8],None]
        gear1=point+mv(ankle,mount);shell1=point+mv(ankle,leather)
        face1=pos[:,15,None]+mv(r[:,15,None],face_offsets)
        nodes=torch.cat((pos[:,BODY_IDS],face1,gear1.flatten(1,2),shell1.flatten(1,2)),1)
        U=uv0+mv(J,nodes-xyz0)
        return loc,pos,r,U,gear1,shell1
    photo=data['photo'];body=photo[:,5:17];face_obs=photo[:,:5]
    def pixels(src,old,band):
        target=np.nan_to_num(src[...,:2]);conf=np.nan_to_num(src[...,2]);d=np.linalg.norm(target-old,axis=-1)
        return T(target),T(np.clip((conf-1.25)/1.8,0,1)/(1+(d/band)**4))
    B,bw=pixels(body,uv[:,:12],60);F,fw=pixels(face_obs,uv[:,12:17],65)
    foot=photo[:,17:23].reshape(n,2,3,3);boot=uv[:,19:31].reshape(n,2,6,2)
    E,ew=pixels(np.stack((foot[:,:,:2].mean(2),foot[:,:,2]),2),boot[:,:,1:3],45)
    mask=T(data['bounds']);mw=T(data['bound_weight']);dirs=T(NORMALS)
    flow=T(data['limb_flow'][1:]);vw=T(data['limb_weight'][1:]);SF=T(data['shoe_flow']);sw=T(data['shoe_flow_weight'])
    steel=T(edge['line']);rw=T(edge['quality']);normal=steel[:,:,1]-steel[:,:,0]
    normal=torch.stack((-normal[:,:,1],normal[:,:,0]),2)/normal.norm(dim=2,keepdim=True).clamp_min(1)
    jump=T(flight);fcoef=1+7*jump[:,None]
    marks=[r for r in doc['head'] if r['role']=='fit'];fi=I(np.searchsorted(pts,[r['pts'] for r in marks]))
    features=I([17 if r['material']=='chin' else 18 for r in marks]);manual=T([r['uv'][0] for r in marks])
    old_floor=T(gear[:,:,3:,2].min(2));old_shell=T(shell[:,:,:,2].min(2));ground=((.035-old_floor)/.03).clamp(0,1)
    hand_owner=np.r_[[15]*3,[20]*15,[21]*15]
    extra=T(np.einsum('nbji,nbj->nbi',R[:,hand_owner],j[:,22:]-j[:,hand_owner]))
    extraR=T(R[:,hand_owner].swapaxes(-1,-2)@R[:,22:]);extralo=T(local[:,22:])
    skin_loss=_skin_barrier(p,local,j,R,[path],T,I)
    signal=T(gain[1:]*gain[:-1]*(shot[1:]==shot[:-1]));opt=torch.optim.Adam([delta],lr=.006)
    named=[]
    pts_per_second=p['time_base'][1]/float(p['time_base'][0])
    for file in runner_files:
        d=json.loads(file.read_text(encoding='utf8'))
        if d['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for runner measurements')
        for win in d.get('windows',[]):
            for row in win.get('reads',[]):
                if row.get('role','fit')!='fit' or 'ends_uv' not in row or 'side' not in win:continue
                named.append((int(round(row['t']*pts_per_second)),int(win['side']=='right'),row['ends_uv']))
        for row in d.get('samples',[]):
            if row.get('role','fit')=='fit' and 'rail_ends_uv' in row:named.append((row['pts'],0,row['rail_ends_uv']))
    mi=I(np.searchsorted(pts,[r[0] for r in named]));ms=I([r[1] for r in named]);Mr=T([r[2] for r in named])
    selected=json.loads(turn_reads.read_text(encoding='utf8'))
    if selected['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for rocker turns')
    rows=[r for r in selected['samples'] if r['role']=='fit']
    ti=I(np.searchsorted(pts,[r['pts'] for r in rows]));ts=I([int(r['foot']=='right') for r in rows])
    tr=T([r['ends_uv'] for r in rows]);whole=T([r['kind']=='ends' for r in rows])
    W0=T(R[:,[7,8]]);old_world_step=W0[:-1].transpose(-1,-2)@W0[1:]
    old_wspeed=(old_world_step-torch.eye(3,device='cuda')).square().sum((-1,-2)).sqrt()
    for iteration in range(iterations):
        loc,pos,r,U,G,S=posed();b=U[:,:12];fc=U[:,12:17];su=U[:,19:31].reshape(n,2,6,2);hu=U[:,31:].reshape(n,2,14,2)
        body_cost=avg(rho(b-B,5.),bw)
        face_cost=avg(rho(fc-F,4.),fw*fcoef)+1.9*avg(rho((fc-b[:,:2].mean(1)[:,None])-(F-B[:,:2].mean(1)[:,None]),4.),fw*fcoef*bw[:,:2].amin(1)[:,None])
        face_cost+=.64*rho(U[fi,features]-manual,4.5).mean()
        # With the whole athlete rotating, the neck does not have to undo
        # the rotation in order to keep a face detector aimed at the camera.
        relative=r[:,9].transpose(-1,-2)@r[:,15]
        def angle(mat):
            skew=torch.stack((mat[...,2,1]-mat[...,1,2],mat[...,0,2]-mat[...,2,0],mat[...,1,0]-mat[...,0,1]),-1)
            return torch.atan2(skew.norm(dim=-1),mat.diagonal(dim1=-2,dim2=-1).sum(-1)-1)
        angles=torch.stack((angle(loc[:,12]),angle(loc[:,15]),angle(relative)),1)
        limit=T([.56,.61,.89]);excess=torch.relu(angles-limit)
        neck_cost=avg((excess/.105).square().sum(1),jump)
        travel=angle(relative[:-1].transpose(-1,-2)@relative[1:])
        neck_cost+=.9*avg((travel/.11).square(),jump[1:]*jump[:-1])
        relative_face=(fc-b[:,:2].mean(1)[:,None])-(F-B[:,:2].mean(1)[:,None])
        neck_cost+=.70*avg(rho(relative_face,5.),fw*jump[:,None]*bw[:,:2].amin(1)[:,None])
        shoe_cost=avg(rho(su[:,:,1:3]-E,5.),ew)
        rail=su[:,:,3:];leath=(hu@dirs.T).amax(2);outer=torch.maximum(leath,(rail@dirs.T).amax(2))
        miss=torch.relu(leath-mask)-torch.relu(mask-outer)
        shoe_cost+=1.65*avg((torch.sqrt(1+(miss/3.8).square())-1).mean(2),mw)
        # Visible steel fragments constrain their line, not an invented endpoint.
        chord=rail[:,:,2]-rail[:,:,0];cn=torch.stack((-chord[:,:,1],chord[:,:,0]),2)/chord.norm(dim=-1,keepdim=True).clamp_min(1)
        err=((steel-rail[:,:,1,None])*cn[:,:,None]).sum(-1)
        shoe_cost+=1.65*avg((torch.sqrt(1+(err/2.9).square())-1).mean(2),rw)
        if len(named):
            end=rail[mi,ms][:,[0,2]];shoe_cost+=.60*torch.minimum(rho(end-Mr,3.7).mean(1),rho(end-Mr.flip(1),3.7).mean(1)).mean()
        end=rail[ti,ts][:,[0,2]]
        exact=rho(end-tr,3.2).mean(1)
        extent=torch.minimum(rho(end-tr,5.5).mean(1),rho(end-tr.flip(1),5.5).mean(1))
        shoe_cost+=1.65*(whole*exact+(1-whole)*extent).mean()
        dynamic=avg(rho(b[1:]-b[:-1]-flow,2.5),vw*signal[:,None])
        for k,lag in enumerate(data['shoe_lags']):
            dynamic+=.85*avg(rho(su[lag:]-su[:-lag]-SF[lag:,k],2.3+lag*.35),sw[lag:,k])
        rel=loc[:-1].transpose(-1,-2)@loc[1:];angular=(rel[1:]-rel[:-1]).square().sum((-1,-2))
        temporal=1.55*(angular/(2*.022**2)).mean()+.16*(angular.amax(1)/(2*.038**2)).mean()
        # Regularize the whole rigid skate as well. Small local changes at
        # three successive joints can otherwise add up to a false blade flip.
        wr=r[:,[7,8]];step=wr[:-1].transpose(-1,-2)@wr[1:]
        world_acc=(step[1:]-step[:-1]).square().sum((-1,-2))
        extra_speed=torch.relu((step-torch.eye(3,device='cuda')).square().sum((-1,-2)).clamp_min(1e-10).sqrt()-old_wspeed-.035)
        temporal+=1.08*(world_acc/(2*.040**2)).mean()+.42*(extra_speed/.068).square().mean()
        # Preserve the weakly observed axial rotation when the picture gives
        # no support for a large change from the original material direction.
        departure=angle(W0.transpose(-1,-2)@wr)
        shoe_cost+=.48*(torch.relu(departure-.28)/.22).square().mean()
        # Suppress repeated velocity reversals over 40–120 ms as well as adjacent exposures.
        for lag,noise,fac in [(1,.003,.38),(3,.011,.22),(5,.023,.12)]:
            relative=pos-pos[:,:1]
            diff=relative[2*lag:]+relative[:-2*lag]-2*relative[lag:-lag]
            temporal+=fac*(torch.sqrt(1+(diff/noise).square().sum(2))-1).mean()
        low=G[:,:,3:,2].amin(2);low_s=S[:,:,:,2].amin(2)
        phys=.72*avg(((low-old_floor)/.0018).square(),ground)+.20*avg(((low_s-old_shell)/.0028).square(),((.02-old_shell)/.016).clamp(0,1))
        breach=torch.relu(-.002-torch.minimum(low,low_s))
        phys+=.40*(torch.topk(breach.flatten(),80).values/.0025).square().mean()
        extended_p=pos[:,hand_owner]+mv(r[:,hand_owner],extra);extended_r=r[:,hand_owner]@extraR
        contact=skin_loss(torch.cat((pos,extended_p),1),torch.cat((r,extended_r),1),torch.cat((loc,extralo),1))
        prior=.11*((pos-original)/.046).square().mean()+.16*(delta/.18).square().mean()
        loss=3.6*body_cost+.85*face_cost+.8*neck_cost+1.20*shoe_cost+1.65*dynamic+temporal+phys+1.25*contact+prior
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if iteration in (0,39,99,iterations-1):
            log(out,'head_shoulders_boot_motion_iteration',version=version,iteration=iteration,cost=float(loss.detach()),terms={k:float(v.detach()) for k,v in dict(body=body_cost,face=face_cost,shoes=shoe_cost,flow=dynamic,motion=temporal,ice=phys,skin=contact).items()})
        if iteration==int(iterations*.68):
            for group in opt.param_groups:group['lr']*=.35
    with torch.no_grad():loc,pos,*_=posed();rotation=local.copy();rotation[:,:22]=loc.cpu().numpy();newroot=pos[:,0].cpu().double().numpy()
    outside=gain==0;rotation[outside]=local[outside];newroot[outside]=root[outside]
    # Recompute the mass compensation in double precision for the canonical packet.
    _,_,_,newcom=evaluate_fk(root,rotation,p,p['mount_local_m']);newroot=root+com-newcom
    p.update(local_quaternion=make_quat(rotation),pelvis_world_m=newroot,jump_neck_reads_sha256=_sha256(holds),
             motion_runner_reads_sha256=_sha256(turn_reads),motion_image_parent_sha256=_sha256(path))
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_head_shoulders_limb_and_boot_projection',path=str(dest),parent=_sha256(path),samples=n)
    return dest

