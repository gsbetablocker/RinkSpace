"""Reduce isolated angular velocity reversals while retaining filmed contact and rigid gear."""
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,evaluate_fk
from .programme_world_player import equipment


def fit(reg,out,path,version,*,source_windows=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_axis_angle
    from .body_prior import SMPLX_MODEL
    from rinkspace.viewer3d.data import CachedSequence,ResultCatalog
    m=ProgrammeMotion(path);p=dict(m.packet);q=p['local_quaternion'];times=m.times
    _,pts,_,cam=calibration(reg);scale=cam.info['metres_per_scene_unit'];local=quat_matrices(q)
    step=local[:-1,:22].swapaxes(-1,-2)@local[1:,:22]
    vel=Rotation.from_matrix(step.reshape(-1,3,3)).as_rotvec().reshape(-1,22,3)
    jump=np.r_[np.zeros((1,22)),np.rad2deg(np.linalg.norm(np.diff(vel,axis=0),axis=2)),np.zeros((1,22))]
    # The fit is local to a measured discontinuity. Add its two-link chain so
    # a changing knee bend need not rotate a planted shoe.
    hit=(jump>9.7)&(times[:,None]>26.95)&(times[:,None]<187.8)
    if source_windows is not None:
        inside=np.zeros(len(times),bool)
        for a,b in source_windows:
            inside|=(times>=a)&(times<=b)
        hit&=inside[:,None]
    if not hit.any():
        raise ValueError('No angular reversals in the specified source exposures')
    for chain in ((1,4,7),(2,5,8),(13,16,18,20),(14,17,19,21),(9,12,15)):
        hit[:,chain]|=hit[:,chain].any(1)[:,None]
    strength=gaussian_filter1d(maximum_filter1d(hit.astype(float),17,axis=0),2.2,axis=0,mode='nearest')
    strength*=ease((187.8-times)/.09)[:,None]
    ix=np.where(maximum_filter1d(strength.max(1),7)>1e-5)[0];active=strength[ix]
    t=times[ix];n=len(t);pairs=np.diff(ix)==1;triples=pairs[:-1]&pairs[1:]
    root=p['pelvis_world_m'][ix];base=local[ix]
    j,r,gear,com=evaluate_fk(root,base,p,p['mount_local_m'])
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def mv(mat,vec):return (mat@vec[...,None])[...,0]
    def rho(x,s):return torch.sqrt(1+(x/s).square().sum(-1))-1
    # Work close to the origin per frame to retain submillimetre precision.
    rest=T(p['rest']);orig=T(j-root[:,None]);C=T(com-root);R=T(base[:,:22]);mount=T(p['mount_local_m'])
    nodes=[1,2,4,5,7,8,9,12,15,16,17,18,19,20,21]
    uv,J=cam.with_jacobian(np.concatenate((j[:,nodes],gear.reshape(n,-1,3)),1)/scale,ix);jac=T(J/scale)
    source=T(np.concatenate((j[:,nodes],gear.reshape(n,-1,3)),1)-root[:,None])
    mass=I(p['mass_ids']);fraction=T(p['mass_fraction']);offset=T(p['mass_offsets']);shape=T(equipment(p)[:,:14])
    par=p['parents'][:22];level=np.zeros(22,dtype=int)
    for k in range(1,22):level[k]=level[par[k]]+1
    order=[np.where(level==a)[0] for a in range(level.max()+1)];back=I(np.argsort(np.concatenate(order)))
    blocks=[(I(child),I(np.searchsorted(order[a],par[child])),rest[child]-rest[par[child]]) for a,child in enumerate(order[1:])]
    key=p['contact_curve_pts'][[0,-1]]*float(p['time_base'][0])/p['time_base'][1]
    active*=ease(np.maximum(key[0]-t,t-key[1])/.16)[:,None]
    param=torch.nn.Parameter(torch.zeros((n,22,3),device='cuda'));gain=T(active[:,:,None])
    def posed():
        loc=R@axis_angle_to_matrix(gain*param);jp=[orig[:,:1]];rr=[loc[:,:1]]
        for child,parent,d in blocks:
            rot=rr[-1][:,parent];jp.append(jp[-1][:,parent]+mv(rot,d));rr.append(rot@loc[:,child])
        pos=torch.cat(jp,1)[:,back];mat=torch.cat(rr,1)[:,back]
        c=((pos[:,mass]+mv(mat[:,mass],offset))*fraction[None,:,None]).sum(1)
        pos=pos+(C-c)[:,None];an=pos[:,[7,8],None];ar=mat[:,[7,8],None]
        return loc,pos,mat,an+mv(ar,mount),an+mv(ar,shape)
    l0,pos0,mat0,g0,s0=posed();low0=torch.minimum(g0[:,:,3:,2].amin(2),s0[:,:,:,2].amin(2)).detach()
    near=((.05-(low0+T(root[:,2])[:,None]))/.035).clamp(0,1)
    # Lowest actual skinned point of each knee and hand at the audited native
    # exposures. Transport it with its dominant moving ancestor.
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player/viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    with np.load(SMPLX_MODEL) as z:owner=z['weights'].argmax(1)
    skins=[]
    for group in ([1,4],[2,5],[20,*range(25,40)],[21,*range(40,55)]):
        verts=np.flatnonzero(np.isin(owner,group));points=[];bones=[]
        for batch in np.array_split(ix,max(1,len(ix)//48)):
            v=seq.vertices[batch[:,None],verts[None,:]];h=v[:,:,2].argmin(1)
            points.extend(v[np.arange(len(v)),h]);bones.extend(owner[verts[h]])
        pts3=np.asarray(points);drv=np.asarray(bones)
        drv=np.where(drv>=40,21,np.where(drv>=25,20,drv));rows=np.arange(n)
        d=np.einsum('nji,nj->ni',r[rows,drv],pts3-j[rows,drv])
        skins.append((I(drv),T(d),T(pts3[:,2]),T((pts3[:,2]<.032)*1.)))
    opt=torch.optim.Adam([param],lr=.011);triples=I(np.flatnonzero(triples))
    fixed=T((t>=187.24)*1.);refg=T(gear-root[:,None,None])
    for it in range(250):
        loc,pos,mat,g,s=posed();omega=matrix_to_axis_angle(loc[:-1].transpose(-1,-2)@loc[1:])
        dd=(omega[1:]-omega[:-1])[triples].norm(dim=2)
        excess=torch.relu(dd-.133)
        rough=(excess.flatten().topk(min(50,excess.numel())).values/.030).square().mean()+.14*(dd/.058).square().mean()
        x=torch.cat((pos[:,nodes],g.flatten(1,2)),1);du=mv(jac,x-source)
        reproj=rho(du,3.8).mean()+.36*(du.norm(dim=-1).flatten().topk(18).values/5.).square().mean()
        low=torch.minimum(g[:,:,3:,2].amin(2),s[:,:,:,2].amin(2));contact=near*(low-low0)
        ground=(contact/.0009).square().mean()+.65*(contact.abs().flatten().topk(16).values/.0009).square().mean()
        ice=torch.relu(-.0012-low-T(root[:,2])[:,None]);ground+=.95*(ice.flatten().topk(18).values/.0012).square().mean()
        for drv,d,z0,close in skins:
            rows=I(np.arange(n));z=(pos[rows,drv]+mv(mat[rows,drv],d))[:,2]+T(root[:,2]);miss=(z-z0)*close
            ground+=.38*(miss.abs().topk(7).values/.0012).square().mean()
        placed=(g-refg).norm(dim=3)
        stance=.80*(fixed[:,None,None]*placed/.0014).square().mean()+.24*(placed.flatten().topk(12).values/.012).square().mean()
        loss=3.2*rough+1.15*reproj+.75*ground+stance+.21*(param/.12).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (125,200):
            for group in opt.param_groups:group['lr']*=.39
    raw=posed()[0].detach().cpu().numpy().astype(float);changed=active.max(1)>1e-6
    edited=Rotation.from_matrix(raw[changed].reshape(-1,3,3)).as_quat().reshape(-1,22,4)
    final=q.copy();rows=ix[changed];final[rows,:22]=edited*np.where((edited*q[rows,:22]).sum(2)<0,-1,1)[:,:,None]
    from .programme_mass_height import synchronize_native_root
    p.update(local_quaternion=final);synchronize_native_root(p);other=np.ones(len(q),bool);other[rows]=False
    p['pelvis_world_m'][other]=m.packet['pelvis_world_m'][other]
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'source_preserving_angular_reversal_repair',path=str(dest),parent=_sha256(path),frames=len(rows),input_max_degrees=float(jump.max()),output_sample_max_degrees=float(dd.max().detach()*180/np.pi))
    return dest

