"""Search camera-relative boot orientation against visible collar, shoe envelope, and blade together."""
import numpy as np,torch
from scipy.spatial.transform import Rotation
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest
from runner_shell_bounds import shell_vertices,directions
from runner_material_ik import observations
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from motion_overlay import moving_projection

def run():
    parent=WORK/'skating_observed';ref,cam,_,_,_=bind(prepared,parent/'source.json',parent/'candidate.npz')
    with np.load(ROOT/'original_boot_envelopes.npz') as z:
        pts=z['pts'];height=z['height'];weight=z['weight'];span=z['span']
    with np.load(ROOT/'observed_collar_cap.npz') as z:cuff=z['cuff'];cap=z['cap'];wc=z['weight']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    observed,steel=observations(len(pts),'paired_native_edges.npz')
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    A=T(directions);ratio=ref.binding.ratio;p=ref.binding.packet();soft,hard=shell_vertices(p);ns=len(soft)
    # Native rigid reference points exterior to each other in all three local axes.
    edge=p['edges'].mean(0);up=p['upper'];collar=up[np.unique(p['collar'])].mean(0)
    loc=np.vstack([soft,hard,edge,collar,up[up[:,1].argmin()],up[up[:,1].argmax()]])*ratio
    ne=ns+len(hard);last=ne+len(edge)
    gs=np.array([ne,ne+len(edge)//2,ne+len(edge)-1,last,last+1,last+2])
    yaw,pitch,roll=np.meshgrid([-60.,-35.,-15.,0.,15.,35.,60.],[-22.,0.,22.],[-16.,0.,16.],indexing='ij')
    states=np.stack([yaw.ravel(),pitch.ravel(),roll.ravel()],1);K=len(states);zero=np.where(~states.any(1))[0][0]
    wz=T(Rotation.from_euler('z',states[:,0],degrees=True).as_matrix())
    localrot=T(Rotation.from_euler('yx',states[:,1:],degrees=True).as_matrix())
    n=len(pts);cost=np.full((n,2,K),1000.,'f4');offsets=np.zeros((n,2,K,2),'f4');projected=np.zeros((n,2,K,len(gs),2),'f4')
    fact=np.zeros((n,2,K,3),'f4');direction_prior=T(((states/np.array([48.,35.,32.]))**2).sum(1))
    for a in range(0,n,24):
        ii=np.arange(a,min(a+24,n));m=len(ii)
        pose=fk_state(ref,ref.at(ref.times[ii]),np.zeros((m,69)))
        ankle=T(pose['native_world'][:,[7,8]]*ratio);rot=T(pose['R']);org=T(pose['O']*ratio)
        ankle_local=torch.einsum('nfji,nfj->nfi',rot,ankle-org)
        lr=T(loc)[None,None]-ankle_local[:,:,None]
        alpha=ref.binding.deformation(pose['native'],pose['frames'],skate_relative_R=pose['skate_relative_R'])
        lr[:,:,:ns]=T(ref.binding.deform(soft,alpha)*ratio)-ankle_local[:,:,None]
        # In every proposal all boot materials rotate together around the actual ankle.
        world=(wz[None,None]@rot[:,:,None]@localrot[None,None]);d=torch.einsum('nfkij,nfpj->nfkpi',world,lr)+ankle[:,:,None,None]
        values=cam.midpoint['values'][ii];camera=T(values[:,4:13].reshape(m,3,3));center=T(values[:,13:16]*cam.scale*ratio);focus=T(values[:,16:18]);principal=T(values[:,18:20])
        ray=torch.einsum('nij,nfkpj->nfkpi',camera,d-center[:,None,None,None]);xy=ray[...,:2]/ray[...,2:].clamp_min(.1)
        x,y=xy.unbind(-1);radius=x*x+y*y;k1,k2,p1,p2=T(values[:,20:24]).T[:,:,None,None,None]
        radial=1+radius*(k1+radius*k2)
        uv=torch.stack([x*radial+2*p1*x*y+p2*(radius+2*x*x),y*radial+p1*(radius+2*y*y)+2*p2*x*y],-1)*focus[:,None,None,None]+principal[:,None,None,None]
        tt=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        base=fk_state(ref,ref.at(tt.ravel()),np.zeros((tt.size,69)))
        native=base['O'][:,:,None]+np.einsum('nfij,vj->nfvi',base['R'],loc/ratio)
        bent=ref.binding.deformation(base['native'],base['frames'],skate_relative_R=base['skate_relative_R'])
        native[:,:,:ns]=base['O'][:,:,None]+np.einsum('nfij,nfvj->nfvi',base['R'],ref.binding.deform(soft,bent))
        exact=moving_projection(cam,native.reshape(m,5,-1,3),ii)['uv'].reshape(m,2,len(loc),2)
        uv+=T(exact)[:,:,None]-uv[:,:,zero:zero+1].clone()
        # Remove perspective translation before measuring spans; then determine a shared XY
        # offset from all admissible visible material borders of that foot, in original pixels.
        inner=(uv[:,:,:,:ns]@A.T).amax(3);outer=(uv[:,:,:,:ne]@A.T).amax(3);width=(outer-inner).clamp_min(0)
        target=T(height[ii])[:,:,None];wo=T(weight[ii])[:,:,None];scale=T(np.maximum(20.,span[ii]))[:,:,None]
        delta=target-(inner+width*.50)
        lhs=torch.einsum('nfkq,qi,qj->nfkij',wo,A,A)+torch.eye(2,device='cuda')*.18
        rhs=torch.einsum('nfkq,qi->nfki',delta*wo,A);off=torch.linalg.solve(lhs,rhs[...,None])[...,0]
        cap_shift=torch.minimum(torch.full_like(scale,26.),scale*.32)
        off=off*torch.minimum(torch.ones_like(cap_shift),cap_shift/off.norm(dim=-1).clamp_min(.01))[...,None]
        y=off@A.T;signed=torch.relu(inner+y-target)+torch.relu(target-outer-y)
        shape=(torch.minimum(signed,torch.full_like(signed,28)).square()*wo).sum(-1)/wo.sum(-1).clamp_min(1)
        # Unordered partial blade readings directly constrain the visible span. A short
        # projected runner cannot cover points elsewhere on the source steel segment.
        ep=uv[:,:,:,ne:last:4]+off[:,:,:,None]
        v=ep[:,:,:,1:]-ep[:,:,:,:-1];o=T(observed[ii])[:,:,None,:,None]-ep[:,:,:,None,:-1]
        u=(o*v[:,:,:,None]).sum(-1)/v.square().sum(-1)[:,:,:,None].clamp_min(.01)
        dist=(o-u.clamp(0,1)[...,None]*v[:,:,:,None]).square().sum(-1).amin(-1)
        sw=T(steel[ii])[:,:,None];blade=(dist.clamp_max(28**2)*sw).sum(-1)/sw.sum(-1).clamp_min(1)
        center_uv=uv[:,:,:,last]+off;source_cuff=T(np.nan_to_num(cuff[ii]))[:,:,None];source_cap=T(np.nan_to_num(cap[ii]))[:,:,None]
        cc=T(wc[ii])[:,:,None]
        cue=(center_uv-source_cuff).norm(dim=-1)
        # Only the source opening-to-distal direction is used; the far cap can include the runner.
        dv=uv[:,:,:,:ne]+off[:,:,:,None]-center_uv[:,:,:,None];length=dv.norm(dim=-1)
        top=length.topk(min(7,ne),dim=-1).indices;far=dv.gather(3,top[...,None].expand(*top.shape,2)).mean(3)
        obs=source_cap-source_cuff;distal=(far/far.norm(dim=-1,keepdim=True).clamp_min(.01)-obs/obs.norm(dim=-1,keepdim=True).clamp_min(.01)).norm(dim=-1)*obs.norm(dim=-1).clamp_max(65)
        collar_cost=cc*(.36*cue.clamp_max(24).square()+.75*distal.clamp_max(35).square())
        factor=wo.mean(-1);energy=shape+blade*(sw.amax(-1)*2.4)+collar_cost
        total=energy+.035*off.square().sum(-1)+direction_prior*.9
        cost[ii]=total.cpu().numpy();offsets[ii]=off.cpu().numpy();projected[ii]=(uv[:,:,:,gs]+off[:,:,:,None]).cpu().numpy()
        fact[ii]=torch.stack([shape,blade,collar_cost],-1).cpu().numpy()
    # A per-foot dynamic programme across real exposures, cut only at camera cuts.
    jump=np.sum(((states[:,None]-states[None,:])/np.array([20.,17.,15.]))**2,axis=-1)*2.4
    chosen=np.full((n,2),zero,int);valid=weight.max(2)>.1
    for f in range(2):
        back=np.zeros((n,K),np.int16);acc=cost[0,f].copy()
        for i in range(n):
            if i==0 or shots[i]!=shots[i-1]:acc=cost[i,f].copy()
            else:
                scores=acc[:,None]+jump
                back[i]=scores.argmin(0);acc=scores.min(0)+cost[i,f]
            if i==n-1 or shots[i]!=shots[i+1]:
                j=i;k=int(acc.argmin())
                while j>=0 and shots[j]==shots[i]:
                    chosen[j,f]=k;k=back[j,k];j-=1
    i=np.arange(n)[:,None];f=np.arange(2)[None];old=cost[:,:,zero];new=cost[i,f,chosen];gain=old-new
    guide=projected[i,f,chosen];strength=np.clip(gain/(old+9),0,1)*weight.mean(2)
    # Retain high-confidence measured boundaries and identified steel; strong contradictions
    # with a separately identified metal edge disable this orientation hypothesis.
    s0=fact[:,:,zero,1];s1=fact[i,f,chosen,1]
    strength*=valid&(gain>2.)&(s1<=s0+4.)
    np.savez_compressed(ROOT/'native_view_hypotheses.npz',pts=pts,uv=guide,corr=offsets[i,f,chosen],relative_orientation=states[chosen],
        weight=strength,gain=gain,local=loc[gs]/ratio,source=digest(ROOT/'original_boot_envelopes.npz'),method=digest(__file__))
    print('multiview-angle hypotheses on fixed camera',int((strength>0).sum()),'of',int(valid.sum()),flush=True)
if __name__=='__main__':run()
