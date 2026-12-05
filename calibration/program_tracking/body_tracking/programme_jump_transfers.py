"""Close photographed skating-foot to toe-pick transfers on the continuous skate rig."""
import json
import numpy as np

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_seed import log, write_packet
from .programme_world_motion import ProgrammeMotion
from .programme_world_player import equipment


def close_transfers(path,dest,readings,out,iterations=430,*,landing_edges=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_quaternion,quaternion_to_matrix
    from scipy.ndimage import median_filter
    from scipy.spatial.transform import Rotation
    def T(v):
        return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    def I(v):
        return torch.as_tensor(v,device='cuda',dtype=torch.long)
    def mv(a,b):
        return (a@b[...,None])[...,0]
    m=ProgrammeMotion(path);p=dict(m.packet);cfg=json.loads(readings.read_text(encoding='utf8'))
    if _sha256(readings)!=str(p['jump_steel_source_sha256']):raise ValueError('Incorrect contact clock')
    bones=[1,2,4,5,7,8];updated=p['local_quaternion'].copy();shell=equipment(p)[:,14:];journal=[]
    for k,(name,(lo,hi)) in enumerate(cfg['windows'].items()):
        ids=np.flatnonzero((m.times>=lo)&(m.times<=hi));native=m.times[ids]
        t=np.arange(round(native[0]*400),round(native[-1]*400)+1)/400
        s=m(t);feet=s['joints'][:,[7,8]];rot=s['rotations'][:,[7,8]]
        strip=feet[:,:,None]+np.einsum('nsij,skj->nski',rot,shell)
        bottom=strip[:,:,:,2].min(2)
        off,on=p['filmed_jump_transitions_s'][k]
        safe=(t<off-.040)|(t>on+.040)
        designated=bottom.argmin(1)
        if landing_edges:
            safe=((t>=off-.105)&(t<=off+1e-8))|((t>=on-1e-8)&(t<=on+.19))
            designated=np.where(t<off+.05,cfg['takeoff_side'][name],1)
            contact_height=bottom[np.arange(len(t)),designated]
            bad=safe&((contact_height>.0023)|(contact_height<-.00065))
        else:
            bad=safe&(bottom.min(1)>.0038)&(t>native[0]+.070)&(t<native[-1]-.070)
        if not bad.any():continue
        nearest=abs(native[:,None]-t[bad]).min(1)
        gain=ease((.102-nearest)/.055)*ease((native-native[0]-.021)/.045)*ease((native[-1]-.021-native)/.045)
        if not landing_edges:
            gain*=ease(np.maximum(off-.026-native,native-on-.026)/.035)
        if gain.max()<.01:continue
        distance=abs(t[:,None]-t[bad]).min(1)
        valid=safe*ease((.090-distance)/.040)
        side=median_filter(designated,size=5,mode='nearest')
        weights=np.eye(2)[side]*valid[:,None]
        # Overlap both contacts briefly while load passes from one foot to
        # the other. A smooth contact gate accommodates toe-first engagement.
        for n in np.flatnonzero((side[1:]!=side[:-1])&(valid[1:]>.4)):
            mix=ease((.020-abs(t-t[n]-.00125))/.010)
            weights=np.maximum(weights,mix[:,None]*valid[:,None])
        old=T(p['local_quaternion'][ids][:,bones]);old=old/old.norm(dim=-1,keepdim=True)
        gain=T(gain[:,None,None]);W=T(weights);active=T(ease((.090-distance)/.040) if landing_edges else valid)
        target_height=np.full_like(bottom,.00065)
        if landing_edges:
            for foot,delta in [(cfg['takeoff_side'][name],t-off),(1,on-t)]:
                near=(delta>0)&(delta<.018)
                weights[near,foot]=.68*ease((.018-delta[near])/.011)
                target_height[near,foot]+=.50*delta[near]**2/.018
            W=T(weights)
        target_height=T(target_height)
        base=T(m.rot(t)[:,:22]);mb=I(p['mass_ids']);mf=T(p['mass_fraction']);mo=T(p['mass_offsets'])
        origin=s['joints'][:,0].copy();mass=T(s['com']-origin);z0=T(origin[:,2])
        ref_ankle=T(feet-origin[:,None]);ref_rot=T(rot);gear=T(shell)
        # Descendant levels of the bilateral chains share their rotation batch.
        parents=p['parents'][:22];depth=np.zeros(22,int)
        for i in range(1,22):depth[i]=depth[parents[i]]+1
        levels=[np.flatnonzero(depth==n) for n in range(depth.max()+1)];inverse=I(np.argsort(np.concatenate(levels)))
        blocks=[(I(ch),I(np.searchsorted(levels[n],parents[ch])),T(p['rest'][ch]-p['rest'][parents[ch]])) for n,ch in enumerate(levels[1:])]
        lower=np.searchsorted(native,t,side='right').clip(1,len(native)-1)-1
        u=T(((t-native[lower])/.02)[:,None,None]);il=I(lower);ir=il+1
        h0=1-3*u**2+2*u**3;h1=1-h0;d0=.02*u*(1-u)**2;d1=.02*u*u*(u-1)
        def tangent(q):
            g=(torch.cat((q[1:],q[-1:]))-torch.cat((q[:1],q[:-1])))/.04
            return g-q*(g*q).sum(-1,keepdim=True)
        old_v=tangent(old)
        delta=torch.nn.Parameter(torch.zeros_like(old[...,:3]));optimizer=torch.optim.Adam([delta],lr=.0035)
        def evaluate():
            local=axis_angle_to_quaternion(delta*gain);w=local[...,:1];vec=local[...,1:]
            n=torch.cat((old[...,3:]*vec+w*old[...,:3]+torch.cross(old[...,:3],vec,dim=-1),w*old[...,3:]-(old[...,:3]*vec).sum(-1,keepdim=True)),dim=-1)
            dq=n-old;dv=tangent(n)-old_v
            raw=base.clone();raw[:,bones]=raw[:,bones]+h0*dq[il]+h1*dq[ir]+d0*dv[il]+d1*dv[ir]
            q=quaternion_to_matrix(torch.cat((raw[...,3:],raw[...,:3]),-1))
            rotations=[q[:,:1]];positions=[torch.zeros_like(mass[:,None])]
            for ch,par,off0 in blocks:
                R=rotations[-1][:,par];positions.append(positions[-1][:,par]+mv(R,off0));rotations.append(R@q[:,ch])
            R=torch.cat(rotations,1)[:,inverse];x=torch.cat(positions,1)[:,inverse]
            com=((x[:,mb]+mv(R[:,mb],mo))*mf[None,:,None]).sum(1)
            foot=x[:,[7,8]]+(mass-com)[:,None];fr=R[:,[7,8]]
            low=(foot[:,:,None]+mv(fr[:,:,None],gear))[...,2].amin(2)+z0[:,None]
            return n,foot,fr,low
        for it in range(iterations):
            n,foot,r,h=evaluate()
            contact=(h-target_height)*W
            hard=torch.topk(contact.abs().flatten(),6).values
            floor=torch.relu(-.00045-h)*active[:,None]
            ice=(contact/.001).square().sum()/W.sum().clamp_min(1)+.48*(hard/.0015).square().mean()
            ice+=2.*(floor/.001).square().sum()/(1+active.sum())
            horizontal=((foot[:,:,:2]-ref_ankle[:,:,:2])/.004).square().mean()
            angular=((r-ref_rot)/.035).square().mean()
            smooth=((delta[2:]+delta[:-2]-2*delta[1:-1])/.012).square().mean()
            loss=ice+horizontal+angular+.7*smooth+.3*(delta/.065).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if it in (240,345):optimizer.param_groups[0]['lr']*=.35
        with torch.no_grad():
            n,foot,r,h=evaluate();current=h.cpu().numpy();change=delta.detach().cpu().numpy()*gain.cpu().numpy()
            select=gain.cpu().numpy().ravel()>1e-7
            rotvec=Rotation.from_rotvec(change[select].reshape(-1,3));orig=Rotation.from_quat(p['local_quaternion'][ids[select]][:,bones].reshape(-1,4))
            q=(orig*rotvec).as_quat().reshape(-1,len(bones),4)
            updated[np.ix_(ids[select],bones)]=q*np.where((q*updated[np.ix_(ids[select],bones)]).sum(-1,keepdims=True)<0,-1.,1.)
        before=bottom[np.arange(len(t)),side][bad];after=current[np.arange(len(t)),side][bad]
        journal.append(dict(name=name,before_peak_mm=1000*float(before.max()),after_peak_mm=1000*float(after.max()),before_min_mm=1000*float(before.min()),after_min_mm=1000*float(after.min()),active_native=ids[select].tolist(),maximum_ankle_change_m=float(np.max(np.linalg.norm(foot.cpu().numpy()-ref_ankle.cpu().numpy(),axis=2)))))
    p['local_quaternion']=updated
    root=p['pelvis_world_m'].copy();velocity=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p);restore=np.ones(len(root),bool)
    for r in journal:
        ix=np.array(r['active_native']);restore[np.r_[ix-1,ix,ix+1]]=False
    p['pelvis_world_m'][restore]=root[restore];p['pelvis_velocity_offset_m_s'][restore]=velocity[restore]
    p['jump_landing_edge_parent_sha256' if landing_edges else 'jump_ground_transfer_parent_sha256']=_sha256(path)
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(z))
    folder=dest.with_suffix('');folder.mkdir(exist_ok=True)
    (folder/'jump_ground_transfers.json').write_text(json.dumps(journal,indent=2),encoding='utf8')
    log(out,'jump_ground_transfers',path=str(dest),summary=[(r['name'],r['before_peak_mm'],r['after_peak_mm']) for r in journal])
    return journal

