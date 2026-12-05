"""Fit the two posed knee surfaces on the photographed support intervals."""
import json
import numpy as np
from scipy.interpolate import BSpline

from .action_clip_input import _sha256
from .programme_ice_brush import materials, material_transport
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat


def fit(reg,out,path,reads,version,*,hand_reads=(),guard_approach=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(v):
        return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    record,pts,_,cam=calibration(reg)
    fn=ProgrammeMotion(path)
    p=fn.packet
    doc=json.loads(reads.read_text(encoding='utf8'))
    if (record['source']['sha256']!=doc['source_sha256'] or str(p['source_sha256'])!=doc['source_sha256']
            or str(p['camera_sha256'])!=record['camera']['sha256']):
        raise ValueError('Kneeling observations use a different grid or camera')
    np.testing.assert_array_equal(pts,p['pts'])
    np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    fixed_root=np.zeros(len(fn.times))
    for file in hand_reads:
        hand=json.loads(file.read_text(encoding='utf8'))
        if hand['source_sha256']!=doc['source_sha256']:
            raise ValueError('Hand support belongs to another film')
        a,b=hand['hand_on_ice_s']
        fixed_root=np.maximum(fixed_root,ease((fn.times-a+.12)/.12)*ease((b+.12-fn.times)/.12))
    mat=[]
    for side in (0,1):
        shaped,weight,dirs,head,_=materials(p,side,side)
        mat.append((shaped[head:],weight[head:],dirs[:,3*head:]))
    split=len(mat[0][0])
    both=(np.concatenate([m[0] for m in mat]),np.concatenate([m[1] for m in mat]),
          np.concatenate([m[2] for m in mat],axis=1))
    local=quat_matrices(p['local_quaternion'])
    root=p['pelvis_world_m'].copy()
    t=fn.times
    strength=np.zeros((len(t),2))
    for row in doc['knee_contacts']:
        a,b=row['range']
        s=('left','right').index(row['side'])
        use=(t>=a-1e-9)&(t<=b+1e-9)
        if not use.any() or not np.all(cam.shot_ids[use]==row['shot']):
            raise ValueError('Knee contact belongs to a different shot')
        strength[:,s]=np.maximum(strength[:,s],ease((t-a+.04)/.04)*ease((b+.04-t)/.04))
    active=np.flatnonzero(strength.max(1)>0)
    if guard_approach:
        from .programme_ice_brush import surface
        vicinity=np.zeros(len(t),bool)
        for row in doc['knee_contacts']:
            a,b=row['range']
            vicinity|=(t>=a-.8)&(t<=b+.8)&(cam.shot_ids==row['shot'])
        buried=[]
        for ix in np.array_split(np.flatnonzero(vicinity),max(1,int(vicinity.sum())//48)):
            xyz=surface(fn(t[ix]),p,(*both,0,[]))
            buried.extend(ix[xyz[:,:,2].min(1)<-.001])
        active=np.union1d(active,np.asarray(buried,int))
    groups=np.split(active,np.flatnonzero(np.diff(active)>22)+1)
    bones=[1,2,4,5,7,8]
    rest=T(p['rest'])
    records=[]
    for group in groups:
        ix=np.arange(max(0,group[0]-12),min(len(t),group[-1]+13))
        ix=ix[cam.shot_ids[ix]==cam.shot_ids[group[0]]]
        n=len(ix)
        state=fn(t[ix])
        j,r=state['joints'],state['rotations']
        old_j,old_r,base=T(j),T(r),T(local[ix])
        moved=material_transport(p,both,bones,local[ix],base,old_j,old_r,rest,T)
        u=np.arange(n)/2.5
        B=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
        fade=ease((ix[-1]-ix)/9)
        if ix[0]>0:
            fade*=ease((ix-ix[0])/9)
        B=T(B*fade[:,None])
        ctrl=torch.nn.Parameter(T(np.zeros((B.shape[1],11))))
        opt=torch.optim.Adam([ctrl],lr=.018)
        ids=[4,5,7,8,15,20,21]
        scale=cam.info['metres_per_scene_unit']
        _,jac=cam.with_jacobian(j[:,ids]/scale,ix)
        J=T(jac/scale)
        weights=T(strength[ix])
        floor=T(np.exp(-.5*(state['skates'][:,:,3:,2].min(2)/.045)**2))
        hand_active=T(fixed_root[ix])
        for epoch in range(320):
            coeff=B@ctrl
            offset=coeff[:,:3]*(1-hand_active[:,None])
            angles=coeff[:,3:].reshape(n,2,4)
            pos={0:old_j[:,0]+offset}
            rot={}
            loc={}
            for s in (0,1):
                hip,knee,ankle=1+s,4+s,7+s
                loc[hip]=base[:,hip]@axis_angle_to_matrix(angles[:,s,:3])
                rot[hip]=old_r[:,0]@loc[hip]
                pos[hip]=old_j[:,hip]+offset
                pos[knee]=pos[hip]+rot[hip]@(rest[knee]-rest[hip])
                loc[knee]=base[:,knee]@axis_angle_to_matrix(angles[:,s,3:]*T([1.,0.,0.]))
                rot[knee]=rot[hip]@loc[knee]
                pos[ankle]=pos[knee]+rot[knee]@(rest[ankle]-rest[knee])
                rot[ankle]=old_r[:,ankle]
                loc[ankle]=rot[knee].transpose(1,2)@rot[ankle]
            xyz=moved(pos,rot,loc)
            height=torch.stack((xyz[:,:split,2].amin(1),xyz[:,split:,2].amin(1)),1)
            delta=torch.stack([pos.get(b,old_j[:,b]+offset) for b in ids],1)-old_j[:,ids]
            im=(J@delta[...,None])[...,0]
            loss=(weights*(height/.0014).square()).mean()+(height.clamp_max(0)/.002).square().mean()
            loss+=(im/T([5.,5.,3.5,3.5,3.,3.,3.])[None,:,None]).square().mean()
            loss+=.66*(offset/.032).square().mean()+.6*(delta[:,2:4]/.035).square().mean()
            loss+=1.6*(floor*(delta[:,2:4,2]/.0035).square()).mean()
            loss+=.5*(angles/.18).square().mean()+(torch.diff(angles,n=2,dim=0)/.015).square().mean()
            loss+=(torch.diff(offset,n=2,dim=0)/.0028).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch in (145,230,285):
                opt.param_groups[0]['lr']*=.38
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite knee support state')
        for bone,val in loc.items():
            local[ix,bone]=val.detach().cpu().numpy()
        root[ix]+=offset.detach().cpu().numpy()
        records.append(dict(pts=[int(pts[ix[0]]),int(pts[ix[-1]])],max_root_correction_m=float(offset.norm(dim=1).max().detach())))
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=make_quat(local),pelvis_world_m=root,
                             knee_surface_parent_sha256=_sha256(path),knee_surface_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'observed_bilateral_knee_surfaces',sha256=_sha256(dest),windows=records)
    return dest
