"""Fit calibrated rigid skates to named source readings and adjacent native optical flow."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,evaluate_fk,quat_matrices
from .programme_world_player import equipment


def fit(reg,out,path,prior,files,evidence,keep_windows,version,*,contact_series=None,depth_flights=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_axis_angle
    m=ProgrammeMotion(path);ref=ProgrammeMotion(prior);p=dict(m.packet);t=m.times;n=len(t)
    rec,pts,names,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def mv(r,v):return (r@v[...,None])[...,0]
    def rho(d,s):return torch.sqrt(1+(d/s).square().sum(-1))-1
    with np.load(evidence) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Different film for the shoe flow')
        flow=z['shoe_flow'][:,0,:,[3,5],:].transpose(1,2,0,3);conf=z['shoe_flow_weight'][:,0,:,[3,5]].transpose(1,2,0)
    projected=[]
    for shot in names:
        with np.load(path.with_suffix('')/(shot+'.npz')) as data:
            if str(data['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong native skate projection')
            projected.append(data['skate6_uv'])
    projected=np.concatenate(projected)
    viewed=projected[:,:,[3,5]]
    targets=np.zeros((n,2,2,2));weight=np.zeros((n,2));fits=[]
    for file in files:
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for the visible steel')
        rows=[r for r in doc.get('samples',[]) if r.get('role')=='fit' and 'ends_uv' in r]
        for group in doc.get('windows',[]):
            rows.extend(dict(r,foot=group['side'],pts=round(r['t']*p['time_base'][1]/p['time_base'][0])) for r in group.get('reads',[]) if r.get('role')=='fit' and 'ends_uv' in r)
        for r in rows:
            i=np.searchsorted(pts,r['pts']);side=int(r['foot']=='right')
            if pts[i]!=r['pts']:raise ValueError('Reading not on native exposure')
            pair=np.asarray(r['ends_uv'],dtype=float);base=viewed[i,side]
            if np.linalg.norm(pair[::-1]-base)<np.linalg.norm(pair-base):pair=pair[::-1]
            if any(a<=t[i]<=b for a,b in keep_windows):continue
            # Fragment extent does not identify the two physical tips.
            if 'extent' in file.stem:
                axis=base[1]-base[0];axis/=max(1,np.linalg.norm(axis));normal=np.array([-axis[1],axis[0]])
                pair=base+((pair-base)@normal)[:,None]*normal
            fits.append((i,side));targets[i,side]+=2.6*pair;weight[i,side]+=2.6
            for direction in (-1,1):
                moved=pair.copy();reliability=1.
                for k in range(1,10):
                    ix=i+k*direction;prev=ix-direction
                    if ix<0 or ix>=n or cam.shot_ids[ix]!=cam.shot_ids[i]:break
                    fi=max(ix,prev);c=float(np.min(conf[fi,side]))
                    if c<.12:break
                    reliability*=min(1.,.42+c)
                    moved+=direction*flow[fi,side]
                    w=.78*(1-k/10.)**2*reliability
                    if np.linalg.norm(moved-viewed[ix,side],axis=1).mean()>68:break
                    targets[ix,side]+=w*moved;weight[ix,side]+=w
    targets/=np.maximum(weight[:,:,None,None],1e-12)
    support=np.zeros((n,2))
    if contact_series is not None:
        from .programme_rocker_sequence import source_curves
        read,trace,stances=contact_series
        doc=json.loads(read.read_text(encoding='utf8'))
        stance_doc=json.loads(stances.read_text(encoding='utf8'))
        if stance_doc['source_sha256']!=rec['source']['sha256']:raise ValueError('Unbound support intervals')
        with np.load(trace) as z,np.load(evidence) as data:
            if _sha256(read) not in z['reads_sha256']:raise ValueError('Unexpected tracked steel')
            for _,s,ids,chord,_,directed in source_curves(doc,pts,data['photo'],dict(z)):
                if not directed:
                    ref_ends=ref(t[ids])['skates'][:,s,[3,5]]
                    uv=cam.project(ref_ends/scale,ids)
                    flip=np.linalg.norm(uv-chord[:,::-1],axis=(1,2))<np.linalg.norm(uv-chord,axis=(1,2))
                    chord=np.where(flip[:,None,None],chord[:,::-1],chord)
                targets[ids,s]=chord
                weight[ids,s]=2.6
        actions={r['action'] for r in doc['samples']}
        stances_used=[row for row in stance_doc['support'] if row['action'] in actions]
        for row in stances_used:
            a,b=row['source_s']
            support[:,int(row['foot']=='right')]=np.maximum(support[:,int(row['foot']=='right')],
                ease((t-a+.18)/.18)*ease((b+.18-t)/.18))
    root_shift=np.zeros((n,3));depth_report=[]
    if depth_flights is not None:
        from .programme_support_depth import place
        if contact_series is None:raise ValueError('Depth placement requires filmed support intervals')
        flight_doc=json.loads(depth_flights.read_text(encoding='utf8'))
        if flight_doc['source_sha256']!=rec['source']['sha256']:raise ValueError('Different flight source')
        image_depth=None
        if doc.get('align_grounded_steel'):
            image_depth={}
            for row in stances_used:
                side=int(row['foot']=='right')
                marks=[r for r in doc['samples'] if r['role']=='fit' and r['action']==row['action']
                       and row['source_s'][0]<=r['pts']*p['time_base'][0]/p['time_base'][1]<=row['source_s'][1]]
                frames=np.searchsorted(pts,[r['pts'] for r in marks])
                ends=m(t[frames])['skates'][:,side,[3,5]]
                _,jac=cam.with_jacobian(ends/scale,frames)
                dz=jac[:,:,:,2]/scale
                residual=np.asarray([r['ends_uv'] for r in marks])-viewed[frames,side]
                height=(residual*dz).sum((1,2))/(dz*dz).sum((1,2))
                image_depth[row['action']]=max(0.,float(np.median(height)))
        root_shift,depth_report=place(p,m,cam,scale,stances_used,flight_doc['flights'],image_depth=image_depth)
    strong=(weight>.05)*1.;scope=gaussian_filter1d(maximum_filter1d(strong,17,axis=0),2.8,axis=0)
    for a,b in keep_windows:
        scope*=ease(np.maximum(a-t,t-b)/.16)[:,None]
    # Do not alter the routes where a verified skin/boot intersection involves
    # the same leg. The original observations remain in the validation record.
    with np.load(path.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong surface evidence')
        for side in (0,1):
            part=1+side;at=np.zeros(n);mask=np.isin(z['part'],[part,3+side,10+side,12+side]).any(1)&(z['gap']<-.009)
            at[z['frames'][mask]]=1
            scale_away=1. if contact_series is None else .4
            scope[:,side]*=1-scale_away*gaussian_filter1d(maximum_filter1d(at,13),2.)
    if depth_flights is not None:
        scope=np.maximum(scope,ease(np.linalg.norm(root_shift,axis=1)/.018)[:,None])
    ix=np.where(maximum_filter1d(scope.max(1),7)>1e-4)[0];N=len(ix)
    q=p['local_quaternion'];local=quat_matrices(q[ix]);root=p['pelvis_world_m'][ix]+root_shift[ix]
    j,R,g,com=evaluate_fk(root,local,p,p['mount_local_m']);prior_g=ref(t[ix])['skates']
    base=T(local);shape=T(equipment(p)[:,:14]);mount=T(p['mount_local_m'])
    origin=T(j-root[:,None]);rot=T(R);mass=p['mass_ids'];mass_w=T(p['mass_fraction']);mass_off=T(p['mass_offsets'])
    rest=T(p['rest']);nodes=[1,2,4,5,7,8,10,11]
    gain=T(scope[ix,:,None,None]);start=np.zeros((N,2,3,3))
    if contact_series is not None:
        guided=quat_matrices(ref.packet['local_quaternion'][ix])
        for k,bones in enumerate(([1,2],[4,5],[7,8])):
            delta=local[:,bones].swapaxes(-1,-2)@guided[:,bones]
            start[:,:,k]=.8*Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(N,2,3)
    d=torch.nn.Parameter(T(start))
    shell=j[:,[7,8],None]+np.einsum('nsij,skj->nski',R[:,[7,8]],equipment(p)[:,:14]);h=np.minimum(g[:,:,3:,2].min(2),shell[:,:,:,2].min(2))
    ground=T(np.clip((.045-h)/.036,0,1));low0=T(h-root[:,2,None]);skin0=T(shell-root[:,None,None]);gear0=T(g-root[:,None,None])
    if depth_flights is not None:
        original_h=h-root_shift[ix,2,None]
        target_h=np.maximum(.0005,np.minimum(original_h,np.maximum(h,.001)))
        low0=T(target_h-root[:,2,None])
    if contact_series is not None:
        sw=T(support[ix])
        low0=low0*(1-sw)+sw*T(.0007-root[:,2,None])
        ground=torch.maximum(ground,T(support[ix]))
    uv,jac=cam.with_jacobian(np.concatenate((g.reshape(N,-1,3),j[:,[4,5]]),1)/scale,ix);J=T(jac/scale);uv0=T(uv)
    # Use the actual rolling-shutter baseline of the named materials.
    uv0[:,:12]=T(projected[ix].reshape(N,12,2))
    if depth_flights is not None:
        old_pixels=cam.project((g-root_shift[ix,None,None]).reshape(N,12,3)/scale,ix)
        uv0[:,:12]+=T(uv[:,:12]-old_pixels)
    target=T(targets[ix]);w=T(np.minimum(weight[ix],2.6)*scope[ix])
    prior_goal=T(prior_g-g)
    trip=I(np.flatnonzero((np.diff(ix)[:-1]==1)&(np.diff(ix)[1:]==1)));adj=I(np.flatnonzero(np.diff(ix)==1))
    def evaluate():
        delta=axis_angle_to_matrix(gain*d)
        loc=base.clone()
        for k,segment in enumerate(([1,2],[4,5],[7,8])):loc[:,segment]=base[:,segment]@delta[:,:,k]
        pos={};rots={}
        for child in nodes:
            parent=p['parents'][child];p0=pos.get(parent,origin[:,parent]);r0=rots.get(parent,rot[:,parent])
            pos[child]=p0+mv(r0,rest[child]-rest[parent]);rots[child]=r0@loc[:,child]
        centre=0.
        for k,bone in enumerate(mass):
            if bone in pos:centre=centre+mass_w[k]*(pos[bone]+mv(rots[bone],mass_off[k])-origin[:,bone]-mv(rot[:,bone],mass_off[k]))
        ankle=torch.stack([pos[7],pos[8]],1)-centre[:,None];ar=torch.stack([rots[7],rots[8]],1)
        gear=ankle[:,:,None]+mv(ar[:,:,None],mount);leather=ankle[:,:,None]+mv(ar[:,:,None],shape)
        knee=torch.stack([pos[4],pos[5]],1)-centre[:,None]
        du=torch.cat([(gear-gear0).flatten(1,2),knee-origin[:,[4,5]]],1)
        obs=uv0+mv(J,du)
        return loc,gear,leather,obs
    opt=torch.optim.Adam([d],lr=.009)
    film_weight=3.6 if contact_series is None else 6.5
    if depth_flights is not None:film_weight=9.
    for it in range(480 if contact_series is not None else 280):
        loc,gear,leather,pixel=evaluate();ends=pixel[:,:12].reshape(N,2,6,2)[:,:,[3,5]]
        error=ends-target
        match=(rho(error,3.3).mean(2)*w).sum()/w.sum().clamp_min(1)
        low=torch.minimum(gear[:,:,3:,2].amin(2),leather[:,:,:,2].amin(2));ice=ground*(low-low0)
        floor=(ice/.0013).square().mean()+.40*(ice.abs().flatten().topk(10).values/.0012).square().mean()
        if depth_flights is not None:
            blade=sw*(gear[:,:,3:,2].amin(2)-T(.0007-root[:,2,None]))
            floor+=.9*(blade/.0015).square().mean()+.65*(blade.abs().flatten().topk(10).values/.0016).square().mean()
        breach=torch.relu(-.0007-low-T(root[:,2,None]));floor+=(breach.flatten().topk(12).values/.0015).square().mean()
        step=matrix_to_axis_angle(loc[:-1,nodes].transpose(-1,-2)@loc[1:,nodes]);acc=(step[1:]-step[:-1])[trip].norm(dim=2)
        motion=(acc/.060).square().mean()+1.5*(torch.relu(acc-.145).flatten().topk(15).values/.025).square().mean()
        dx=gear-gear0;cent=dx.mean(2);travel=(dx[adj+1]-dx[adj])/.012
        prior=.22*rho(dx-prior_goal,.015).mean()+.21*(cent/.031).square().mean()+.34*(d/.26).square().mean()+.16*travel.square().mean()
        proj=.27*rho(pixel[:,-2:]-uv0[:,-2:],4.2).mean()
        loss=film_weight*match+floor+motion+prior+proj
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in ((285,410) if contact_series is not None else (150,230)):
            for gr in opt.param_groups:gr['lr']*=.42
    local_out=evaluate()[0].detach().cpu().numpy();saved=q.copy();changed=scope[ix].max(1)>1e-5;rows=ix[changed]
    edited=Rotation.from_matrix(local_out[changed][:,nodes].reshape(-1,3,3)).as_quat().reshape(-1,len(nodes),4)
    saved[np.ix_(rows,nodes)]=edited*np.where((edited*q[np.ix_(rows,nodes)]).sum(2)<0,-1,1)[:,:,None]
    p.update(local_quaternion=saved);synchronize_native_root(p);other=np.ones(n,bool);other[rows]=False
    other[np.any(root_shift!=0,axis=1)]=False
    if contact_series is not None:
        if doc.get('align_grounded_steel'):
            p.update(grounded_turn_reads_sha256=_sha256(read),grounded_turn_trace_sha256=_sha256(trace))
        else:
            p.update(mid_blade_reads_sha256=_sha256(read),mid_blade_trace_sha256=_sha256(trace),
                     mid_support_reads_sha256=_sha256(stances))
    p['pelvis_world_m'][other]=m.packet['pelvis_world_m'][other]
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as arc:write_packet(dest.with_name(version+'_phase.npz'),**dict(arc))
    log(out,'source_endpoint_neighbourhoods',path=str(dest),parent=_sha256(path),no_manual_checks_used=True,reads={file.name:_sha256(file) for file in files},native_fit_points=len(fits),changed_frames=len(rows),weighted_source_cost=float(match.detach()),support_depth=depth_report)
    return dest

