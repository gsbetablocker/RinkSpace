"""Recover the remaining joint translation of each mounted skate from the original material edges."""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from runner_image_review import ROOT,WORK,OBS,digest
from runner_material_ik import observations
from runner_shell_bounds import directions,shell_vertices
from fit_transitions import bind,prepared
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state


def estimate(parent,side_mode='raw'):
    folder=WORK/parent
    ref,cam,*_=bind(prepared,folder/'source.json',folder/'candidate.npz')
    with np.load(folder/'modes.npz') as z:pts=z['pts'];fixed=z['conditional_foot'];excluded=z['excluded']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:shots=z['shot_ids']
    with np.load(ROOT/'original_boot_envelopes.npz') as z:edge=z['height'];weight=z['weight'];span=z['span']
    with np.load(ROOT/'observed_collar_cap.npz') as z:cuff=z['cuff'];cw=z['weight']
    side_receipt=None
    if side_mode=='associated':
        side_receipt=ROOT/(parent+'_source_sides.npz')
        with np.load(side_receipt) as z:
            side=z['assigned'];np.testing.assert_array_equal(z['pts'],pts)
            if str(z['candidate'])!=digest(folder/'candidate.npz'):raise ValueError('Physical-side inference belongs to another pose')
        source=(edge,weight,span,cuff,cw)
        remapped=[np.zeros_like(a) for a in source]
        for j in range(2):
            for f in range(2):
                use=side[:,j]==f
                for a,b in zip(source,remapped):b[use,f]=a[use,j]
        edge,weight,span,cuff,cw=remapped
    raw,sw=observations(len(pts),'paired_native_edges.npz')
    gear=ref.binding.packet();soft,hard=shell_vertices(gear);ns=len(soft)
    ring=gear['upper'][np.unique(gear['collar'])].mean(0)
    rails=gear['edges'][:,::3];nshell=ns+len(hard)
    geometry=np.vstack([soft,hard,ring,rails.reshape(-1,3)])
    ratio=ref.binding.ratio
    shift=np.zeros((len(pts),2,3));screen=np.zeros((len(pts),2,2));reliable=np.zeros((len(pts),2))
    for start in range(0,len(pts),48):
        ii=np.arange(start,min(start+48,len(pts)));n=len(ii)
        tt=ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
        fk=fk_state(ref,ref.at(tt.ravel()),np.zeros((tt.size,69)))
        arm=ref.binding.deformation(fk['native'],fk['frames'],skate_relative_R=fk['skate_relative_R'])
        physical=fk['O'][:,:,None]+np.einsum('nfij,vj->nfvi',fk['R'],geometry)
        physical[:,:,:ns]=fk['O'][:,:,None]+np.einsum('nfij,nfvj->nfvi',fk['R'],ref.binding.deform(soft,arm))
        uv=moving_projection(cam,physical.reshape(n,5,-1,3),ii)['uv'].reshape(n,2,-1,2)
        h=uv[:,:,:nshell]@directions.T;upper=h[:,:,:ns].max(2);whole=h.max(2)
        campar=cam.midpoint['values'][ii];rot=campar[:,4:13].reshape(n,3,3);center=campar[:,13:16]*cam.scale*ratio
        origin=fk['O'][2::5]*ratio
        rays=np.einsum('nij,nfj->nfi',rot,origin-center[:,None])
        z=rays[:,:,2].clip(.001)
        camera=np.stack([campar[:,16,None,None]/z[:,:,None]*(rot[:,None,0]-rays[:,:,0,None]/z[:,:,None]*rot[:,None,2]),
                         campar[:,17,None,None]/z[:,:,None]*(rot[:,None,1]-rays[:,:,1,None]/z[:,:,None]*rot[:,None,2])],axis=2)
        steel=uv[:,:,nshell+1:].reshape(n,2,2,-1,2)
        ep=steel[:,:,:,:-1].reshape(n,2,-1,2);v=np.diff(steel,axis=3).reshape(n,2,-1,2)
        off=np.zeros((n,2,2))
        for k in range(5):
            offset=off@directions.T
            lo=upper+offset-1.;hi=whole+offset+1.
            err=np.where(edge[ii]<lo,edge[ii]-lo,np.maximum(0,edge[ii]-hi))
            w=weight[ii]*1.2/np.sqrt(1+(err/9.)**2)
            w=np.where(abs(err)>np.maximum(22,.4*np.nan_to_num(span[ii],nan=25))[:,:,None],w*.12,w)
            lhs=np.einsum('nfk,ki,kj->nfij',w,directions,directions)
            rhs=np.einsum('nfk,nfk,ki->nfi',w,err,directions)
            delta=raw[ii,:,:,None]-ep[:,:,None]-off[:,:,None,None]
            alpha=np.clip((delta*v[:,:,None]).sum(-1)/np.maximum(.001,(v*v).sum(-1))[:,:,None],0,1)
            diff=delta-alpha[...,None]*v[:,:,None];best=(diff*diff).sum(-1).argmin(-1)
            residual=np.take_along_axis(diff,best[...,None,None],axis=3)[:,:,:,0]
            wt=sw[ii]**2;wt=9*wt/np.maximum(1,sw[ii].sum(2))[:,:,None]/np.sqrt(1+(np.linalg.norm(residual,axis=-1)/5.)**2)
            collar=np.nan_to_num(cuff[ii])-uv[:,:,nshell]-off
            band=np.maximum(0,1-3./np.maximum(.001,np.linalg.norm(collar,axis=-1)))
            wc=np.where(np.isfinite(cuff[ii]).all(-1),cw[ii],0)*1.2/(1+(np.linalg.norm(collar,axis=-1)/14.)**2)
            strength=wt.sum(2)+wc
            lhs+=(strength+.65)[:,:,None,None]*np.eye(2)
            rhs+=(residual*wt[...,None]).sum(2)+wc[:,:,None]*band[:,:,None]*collar-.65*off
            off+=np.linalg.solve(lhs,rhs[...,None])[...,0]
        # Solve in metric coordinates; for supported material only horizontal motion
        # is admissible. The depth component of a single image has little leverage.
        pixels_per_m=np.maximum(40.,campar[:,16,None]/z)
        visible=weight[ii].sum(2)+sw[ii].sum(2)
        radii=np.clip(np.nan_to_num(span[ii],nan=20)*.24,2,18)
        off*=np.minimum(1,radii/np.maximum(.01,np.linalg.norm(off,axis=-1)))[:,:,None]
        J=camera.copy();J[:,:,:,2]*=(~fixed[ii])[:,:,None]
        lhs=J.swapaxes(-1,-2)@J+((.23*pixels_per_m)**2)[:,:,None,None]*np.eye(3)
        d=np.linalg.solve(lhs,(J.swapaxes(-1,-2)@off[:,:,:,None]))[:,:,:,0]
        limit=gear['parameters'].sole_length_m*ratio*.22
        d*=np.minimum(1,limit/np.maximum(1e-10,np.linalg.norm(d,axis=-1)))[:,:,None]
        shift[ii]=d;screen[ii]=off;reliable[ii]=np.clip(visible/5,0,1)
    # A smooth time function, with no image shift beyond a shot boundary.
    for shot in np.unique(shots):
        ii=np.flatnonzero(shots==shot);n=len(ii)
        if n<3:continue
        D=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
        for f in range(2):
            w=reliable[ii,f];anchor=w+.22+2.2*(w==0)
            shift[ii,f]=spsolve((diags(anchor)+1.4*D.T@D).tocsc(),w[:,None]*shift[ii,f])
        shift[ii[:2]]=0.;shift[ii[-2:]]=0.
    shift[(pts/12800<=23.96)|excluded]=0
    np.savez_compressed(ROOT/(parent+'_material_translation.npz'),pts=pts,world_m=shift,source_shift_px=screen,weight=reliable,
        parent=digest(folder/'candidate.npz'),method=digest(__file__),source_association=digest(side_receipt) if side_receipt else '')
    print('material translation metres',np.percentile(np.linalg.norm(shift,axis=-1),[50,95,99,100]),flush=True)

if __name__=='__main__':estimate(*sys.argv[1:3])
