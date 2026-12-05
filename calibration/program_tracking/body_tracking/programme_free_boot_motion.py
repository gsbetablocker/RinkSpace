"""Refit the rotating body about its measured support skate and visible free boot."""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_pivot_motion import ease


def source_path(t,xy,w,reads):
    n=len(t);marked=np.array(sorted(reads));values=np.stack([np.median(reads[i],axis=0) for i in marked])
    interpolated=PchipInterpolator(t[marked],values)(np.clip(t,t[marked[0]],t[marked[-1]]))
    gap=np.min(np.abs(t[:,None]-t[marked]),axis=1)
    near=np.clip((.27-gap)/.14,0,1)
    agree=np.exp(-.5*(np.linalg.norm(xy-interpolated,axis=1)/(12+125*gap))**2)
    quality=w**2*agree
    second=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
    third=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n)).tocsr()
    anchors=np.zeros(n);anchors[marked]=3.2
    smooth=.035*(second.T@second)+2.8*(third.T@third)
    target=interpolated.copy()
    for iteration in range(4):
        soft=quality/np.maximum(1,np.linalg.norm(target-xy,axis=1)/7)
        weights=soft+anchors+.18*near+.001
        rhs=soft[:,None]*xy+(anchors+.18*near+.001)[:,None]*interpolated
        target=spsolve((diags(weights)+smooth).tocsc(),rhs)
    return target,np.maximum(near*.78,quality).clip(0,1)


def fit(reg,out,path,events,documents,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    rec,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);packet=fn.packet
    t=fn.times;scale=cam.info['metres_per_scene_unit'];pelvis=packet['pelvis_world_m']
    local=quat_matrices(packet['local_quaternion']);mount=packet['mount_local_m']
    joints,global_r,skates,_=evaluate_fk(pelvis,local,packet,mount)
    result=local.copy();root=pelvis.copy();records=[];targets={}
    event=json.loads(events.read_text(encoding='utf8'))
    for file in [events,*documents]:
        data=json.loads(file.read_text(encoding='utf8'))
        if data['source_sha256']!=rec['source']['sha256']:raise ValueError('Different source for free skate')
        rows=data.get('rows',[])+data.get('free_boot_pixels',{}).get('rows',[])
        for r in rows:
            if r.get('role')!='check':
                targets.setdefault((r['pts'],int(r['foot']=='right')),[]).append(r['boot_centre_uv'])
        for act in data.get('actions',[]):
            for r in act['rows']:
                if r.get('role')=='check':continue
                for f,k in enumerate(('left_boot','right_boot')):
                    if k in r['uv']:targets.setdefault((r['pts'],f),[]).append(r['uv'][k])
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:
            records.append(np.concatenate((z['joint55_uv'][:,:22],z['skate6_uv'].reshape(-1,12,2)),1))
    native=np.concatenate(records)
    with np.load(out/'subject_review/spin_point_tracks.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=rec['source']['sha256']:raise ValueError('Unbound texture')
        xy=z['uv'];score=z['quality'];lines=z['curve'];line_quality=z['line_quality']
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase_data=dict(z)
    phase=phase_data['phase']
    windows=[]
    for e in event['spin_holds']:
        a,b=e['range'];stance=int(e['support']=='right')
        if windows and windows[-1][2]==stance and a-windows[-1][1]<1.2:windows[-1][1]=b
        else:windows.append([a,b,stance])
    parents=packet['parents'][:22];levels=[[0]]
    while levels[-1]:levels.append([k for k in range(1,22) if parents[k] in levels[-1]])
    layers=[(ch,[pr.index(parents[k]) for k in ch],T(packet['rest'][ch]-packet['rest'][parents[ch]])) for pr,ch in zip(levels,levels[1:]) if ch]
    order=np.argsort(np.concatenate(levels[:-1]));m=T(mount)
    for a,b,stance in windows:
        f=1-stance;ix=np.flatnonzero((t>=a-.16)&(t<=b+.16));tt=t[ix]
        read={k:targets[(int(pts[i]),f)] for k,i in enumerate(ix) if (int(pts[i]),f) in targets}
        if len(read)<4:continue
        desired,confidence=source_path(tt,xy[ix,f],score[ix,f],read)
        strength=ease(np.minimum(tt-a+.16,b+.16-tt)/.16)
        observed=T(desired);weight=T(confidence*strength)
        axis_phase=np.interp(tt,tt[np.isfinite(phase[ix])],np.unwrap(phase[ix][np.isfinite(phase[ix])]))
        inv=T(Rotation.from_rotvec(np.c_[0*tt,0*tt,-axis_phase]).as_matrix())
        world=np.concatenate((joints[ix,:22],skates[ix].reshape(len(ix),12,3)),1)
        _,jac=cam.with_jacobian(world/scale,ix);J=T(jac/scale);uv=T(native[ix])
        row=T(cam.readout_times(ix)[:,None]*np.clip(native[ix,:,1]/1079-.5,-.5,.5))
        relative=T(world-pelvis[ix,None]);matrix=T(local[ix,:22]);ramp=T(strength)
        planted=T(joints[ix,7+stance]-pelvis[ix]);steel_R=T(global_r[ix,7+stance])
        delta=torch.nn.Parameter(torch.zeros((len(ix),22,3),device='cuda'));mask=np.ones((22,3))
        mask[[4,5],1:]=0;mask[[7+stance,10,11]]=0;mask=T(mask)
        support_sig=np.full(34,11.);support_sig[[15,16,17,18,19,20,21]]=6.
        support_sig[[4+stance,7+stance]]=4.;sigma=T(support_sig[:22])
        original_bend=T(np.arctan2(local[ix][:,[4,5],2,1],local[ix][:,[4,5],1,1]))
        opt=torch.optim.Adam([delta],lr=.018);src_line=T(lines[ix,f]);lw=T(line_quality[ix,f]**2)
        def pose():
            loc=matrix@axis_angle_to_matrix(delta*mask*ramp[:,None,None])
            xyz=[relative[:,:1]*0];rr=[loc[:,:1]]
            for ch,ind,v in layers:
                pa=rr[-1][:,ind];xyz.append(xyz[-1][:,ind]+(pa@v[:,:,None]).squeeze(-1));rr.append(pa@loc[:,ch])
            j=torch.cat(xyz,1)[:,order];r=torch.cat(rr,1)[:,order]
            shift=planted-j[:,7+stance];j=j+shift[:,None]
            free=j[:,7+f,None]+(r[:,7+f,None]@m[f,:,:,None]).squeeze(-1)
            return j,r,free,loc,shift
        for it in range(420):
            j,r,free,loc,shift=pose()
            ids=np.r_[np.arange(22),np.arange(22+6*f,28+6*f)]
            nodes=torch.cat((j,free),1);diff=nodes-relative[:,ids]
            v=torch.gradient(diff,spacing=.02,dim=0)[0]
            im=uv[:,ids]+(J[:,ids]@(diff+row[:,ids,None]*v)[:,:,:,None]).squeeze(-1)
            err=(im[:,22:25].mean(1)-observed).norm(dim=1)
            loss=5.2*(weight*(torch.sqrt(1+(err/2.8)**2)-1)).mean()
            stick=(im[:,:22]-uv[:,:22]).norm(dim=2)
            loss+=2.8*(torch.sqrt(1+(stick/sigma)**2)-1).mean()
            leg_local=(inv[:,None]@(nodes[:,[4+f,7+f,22,23,24,25,26,27]]-j[:,:1])[:,:,:,None]).squeeze(-1)
            speed=torch.diff(leg_local,dim=0)
            accel=torch.diff(speed,dim=0);jerk=torch.diff(accel,dim=0)
            loss+=.9*accel.square().sum(-1).mean()/.010**2+.8*jerk.square().sum(-1).mean()/.006**2
            dr=torch.diff(delta*mask*ramp[:,None,None],dim=0)
            loss+=1.2*dr.square().sum(-1).mean()/.060**2+1.6*torch.diff(dr,dim=0).square().sum(-1).mean()/.029**2
            loss+=.29*delta.square().sum(-1).mean()/.28**2+.22*shift.square().sum(-1).mean()/.11**2
            local_shift=(inv@shift[:,:,None]).squeeze(-1)
            loss+=.7*torch.diff(local_shift,n=2,dim=0).square().sum(-1).mean()/.005**2
            steel=im[:,25:28];edge=steel[:,1:]-steel[:,:2];diff=src_line[:,:,None]-steel[:,None,:2]
            param=((diff*edge[:,None]).sum(-1)/edge.square().sum(-1)[:,None].clamp_min(.05)).clamp(0,1)
            line_err=(diff-param[:,:,:,None]*edge[:,None]).square().sum(-1).amin(2)
            loss+=1.8*(lw[:,None]*(torch.sqrt(1+line_err/2.8**2)-1)).mean()
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                delta[:,[4,5],0]=torch.minimum(torch.maximum(delta[:,[4,5],0],.001-original_bend),2.87-original_bend)
            if it in (195,295,360):
                for group in opt.param_groups:group['lr']*=.48
        with torch.no_grad():
            j,r,free,loc,shift=pose()
            result[ix,:22]=loc.cpu().numpy()
            result[ix,7+stance]=(r[:,4+stance].transpose(-1,-2)@steel_R).cpu().numpy()
            root[ix]+=shift.cpu().numpy()
        log(out,'source_free_boot_about_support',range=[a,b],side=f,native_boot_readings=len(read))
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(packet,pelvis_world_m=root,local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phase_data)
    return dest
