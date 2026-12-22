"""Fit visible elbows and wrists on the native camera while retaining surface clearance."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from calibration.program_tracking.body_tracking.programme_anatomy import hinge_angles
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_repair import save,E
from whole_pose_source import baseline,scores,initialize,taper
from visual_body_controls import Projection,rotate,T
from runner_image_review import WORK,digest,read_json
from query_single_motion import ProgrammeMotion


def fit():
    p=OUT/'skater_replay';m=ProgrammeMotion(p);proj=Projection(m);t=m.pts/12800.
    with np.load(p/'candidate.npz') as z:start=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
    with np.load(BASE/'result.npz') as z:
        h=z['local_R_mid'][:,15:17];k=z['local_R_mid'][:,17:19];e=z['local_R_mid'][:,19:21];old=z['COCO_uv']
    with np.load(p/'result.npz') as z:
        j=z['native22_world_mid'];g=z['native_body_FK_world_R_mid'];pts=z['COCO_world_mid'];uv=z['COCO_uv']
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:raw=z['raw']
    cids=[7,8,9,10];jj=[18,19,20,21]
    obs=raw[:,cids,:2];conf=np.nan_to_num(np.clip((raw[:,cids,2]-.7)/2.0,0,1))
    d0=np.linalg.norm(obs-uv[:,cids],axis=-1);dparent=np.linalg.norm(obs-old[:,cids],axis=-1)
    # Give newly displaced and clearly observed arms priority. Corrupted
    # left/right associations in a fast turn do not drive an arm across the body.
    conf*=np.isfinite(d0)&(d0<65)
    active=((d0>dparent+.25)|(d0>10))&(conf>.15)
    lz=(t>=116.74)&(t<=118.98)
    gate=gaussian_filter1d(maximum_filter1d((active[:,:2]|active[:,2:]|lz[:,None]).astype(float),9,axis=0),2,axis=0)
    output=np.zeros_like(start[:,14:28]);weight=np.zeros(len(t));B=T(bones[2:]);unit=torch.nn.functional.normalize
    for begin in range(0,len(t),480):
        a=max(0,begin-20);b=min(len(t),begin+500);s=np.arange(a,b)
        base=T(start[s,14:28].reshape(-1,2,7));H=T(h[s]);K=T(k[s]);G=H@K
        axis=unit(rotate(H,B[:,0])+rotate(G,B[:,1]),dim=-1)
        shoulder=T(j[s,16:18]);par=T(g[s][:,[13,14]])
        vo=T((g[s][:,jj].swapaxes(-2,-1)@(pts[s][:,cids]-j[s][:,jj])[...,None])[...,0])
        end=T(e[s]);bias=T(uv[s][:,cids])-proj.proj(T(pts[s][:,cids])/proj.ratio,s)
        aim=T(np.nan_to_num(obs[s]));conf0=T(conf[s]);gate0=T(gate[s])[:,:,None]
        f=torch.nn.Parameter(torch.zeros((len(s),2,5),device='cuda'))
        optimizer=torch.optim.Adam([f],lr=.021)
        for step in range(90):
            # Small changes to bend plane, shoulder swing and elbow flexion.
            y=.44*torch.tanh(f)*gate0
            swing=E((base[:,:,:1]+y[:,:,:1])*axis+base[:,:,3:6]+y[:,:,1:4])
            T1=swing@H@E(base[:,:,1:2]*unit(B[:,0],dim=-1))
            T2=swing@G@E((base[:,:,6:7]+y[:,:,4:5])*B[:,2])@E(base[:,:,2:3]*unit(B[:,1],dim=-1))
            rot1=par@T1;rot2=par@T2;Rend=par@G@end
            elbow=shoulder+rotate(rot1,B[:,0]);wrist=elbow+rotate(rot2,B[:,1])
            x=torch.cat([elbow,wrist],1)+rotate(torch.cat([rot2,Rend],1),vo)
            errs=(proj.proj(x/proj.ratio,s)+bias-aim).norm(dim=-1)
            data=(torch.sqrt(1+errs**2)*conf0).mean()
            loss=data+26*y.square().mean()+135*y.diff(dim=0).square().mean()+240*y.diff(n=2,dim=0).square().mean()
            loss.backward();optimizer.step();optimizer.zero_grad()
            if step in (50,75):optimizer.param_groups[0]['lr']*=.45
        change=np.zeros((len(s),2,7));v=y.detach().cpu().numpy();change[:,:,0]=v[:,:,0];change[:,:,3:7]=v[:,:,1:5]
        w=np.ones(len(s))
        if a:w[:40]=np.linspace(0,1,40)
        if b<len(t):w[-40:]=np.linspace(1,0,40)
        output[s]+=w[:,None]*change.reshape(-1,14);weight[s]+=w
    np.savez_compressed(OUT/'arm_source_delta.npz',delta=output/weight[:,None])


def choose():
    src=OUT/'body_replay';m=ProgrammeMotion(src);t=m.pts/12800
    with np.load(src/'candidate.npz') as z:start=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones'];pelvis={k[4:]:z[k] for k in z if k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(OUT/'body_replay_scan.npz') as z:packet=dict(z)
    with np.load(OUT/'arm_source_delta.npz') as z:delta=z['delta']
    with np.load(BASE/'result.npz') as z:parent_uv=z['COCO_uv']
    with np.load((OUT/'skater_replay')/'result.npz') as z:current_uv=z['COCO_uv']
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:det=z['raw'][:,7:11]
    c=np.isfinite(det[:,:,2])&(det[:,:,2]>.9)
    reg=(np.linalg.norm(current_uv[:,7:11]-det[:,:,:2],axis=-1)-np.linalg.norm(parent_uv[:,7:11]-det[:,:,:2],axis=-1))
    active=(c&(reg>.3)).any(1)
    lz=(t>=116.74)&(t<=118.98)
    strength=gaussian_filter1d(maximum_filter1d((active|lz).astype(float),7),1.6)
    # Retain the earlier 3F/3T/2A opening geometry and mass trajectory.
    for _,off,on,end,*_ in m.jump_contacts[:-1]:strength*=taper((t>=off-.3)&(t<=max(end,on+1.32)))
    x=start.copy();x[:,14:28]+=strength[:,None]*delta
    ref=packet['counts'];counts=ref.copy();base=baseline()
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                           for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    prev=start.copy();i=0
    observed=base.copy()
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        while True:
            changed=(prev!=x).any(1);ids=np.flatnonzero(changed)
            m.ref.continuous_skate_mount.set_anatomy(x,bones)
            for a in range(0,len(ids),16):
                ix=ids[a:a+16];q=m(t[ix],surface=True)
                v=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1)
                counts[ix]=surface.scan(v)[0]
            path=OUT/f'arm_source_readback_{i}.npz';np.savez_compressed(path,controls=x,bones=bones,**pelvis)
            ix=np.flatnonzero(np.convolve(changed.astype(int),np.ones(7,int),'same')>0)
            observed[ix]=scores(pool,path,ix,base)[ix]
            gear=((np.nan_to_num(observed[:,:4]-base[:,:4])>1e-7)|(observed[:,4:8]>base[:,4:8])|(np.isfinite(base[:,:4])&~np.isfinite(observed[:,:4]))).any(1)
            new=(~ref.any(1)&counts.any(1))|((counts>ref+35)&(counts>ref*1.35)).any(1)
            drop=np.nan_to_num(observed[:,-1]-base[:,-1])<np.where(lz,-.017,-.004)
            bad=(gear|new|drop)&(np.convolve((x!=start).any(1).astype(int),np.ones(5,int),'same')>0)
            log('arm source and surface',iteration=i,changed=len(ids),regressions=int(bad.sum()),lutz=int((lz&bad).sum()))
            if not bad.any():break
            prev=x.copy();w=taper(bad,2);x=start+w[:,None]*(x-start);x[w==0]=start[w==0];i+=1
            if np.array_equal(x,prev):raise RuntimeError('Native arm residual outside correction support')
    dest=OUT/'motion';save(x,bones,dest,pelvis);packet.update(model=digest(dest/'candidate.npz'),counts=counts)
    np.savez_compressed(OUT/'motion_scan.npz',**packet)


if __name__=='__main__':
    import sys
    if '--choose' in sys.argv:choose()
    else:fit()
