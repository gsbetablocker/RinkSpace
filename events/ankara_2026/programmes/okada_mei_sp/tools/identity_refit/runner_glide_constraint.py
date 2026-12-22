"""Constrain the lateral velocity of the material point on the ice inside uninterrupted glides."""
import numpy as np
from scipy.sparse import hstack,vstack,diags,eye,block_diag,csr_matrix
from scipy.sparse.linalg import spsolve
from runner_image_review import PROJECT,read_json
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,greville_times,_exp
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference
from calibration.program_tracking.body_tracking.skate_physics import fk_state,batch_features

def solve_glides(ref,cam,base,source,shots,fixed,excluded,*,image_support=None):
    timeline=read_json(PROJECT/'events/ankara_2026/programmes/okada_mei_sp/action_timeline_1119.json')
    ok=np.zeros(len(source),bool)
    for seg in timeline['phases']:
        if any(k in seg['action'] for k in ('滑','弓步','压步','点冰准备')):
            ok|=(source>=seg['first_seconds'])&(source<=seg['last_seconds'])
    P=base.position_controls;ratio=ref.binding.ratio
    basis=base.basis_sparse(source-source[0]).tocsr();lock=np.unique(basis[(source<=23.98)|excluded].indices)
    free=np.setdiff1d(np.arange(len(P)),lock);B=basis[:,free];n=len(free);Q=base;metrics=[]
    # Preserve pixels with a tighter horizontal-position prior perpendicular to the camera ray.
    center=cam.midpoint['values'][:,13:16]*cam.scale*ratio
    view=(basis@P)[:,:2]*ratio-center[:,:2];view/=np.maximum(.001,np.linalg.norm(view,axis=-1,keepdims=True))
    norm=view[:,::-1]*[-1,1];zero=csr_matrix(B.shape)
    Aview=hstack([B.multiply(norm[:,0,None]),B.multiply(norm[:,1,None]),zero,zero])/0.011
    Adepth=hstack([B.multiply(view[:,0,None]),B.multiply(view[:,1,None]),zero,zero])/0.075
    I=eye(n,format='csr');D=diags([1,-2,1],[0,1,2],shape=(len(P)-2,len(P)),format='csr')[:,free]
    prior=vstack([Aview,Adepth,block_diag([I*3,I*3,I*8,I*8]),block_diag([D*40,D*40,D*10,D*10])]).tocsr()
    total=np.zeros(4*n);exp_prior=prior.T@prior
    t=source-source[0];kt=greville_times(base.knots).clip(t[0],t[-1])
    same=(shots[:-2]==shots[2:])&ok[1:-1]&ok[:-2]&ok[2:]
    image_prior=None;image_change=[]
    if image_support is not None:
        geo=ref.binding.packet()
        e=geo['edges'].mean(0);u=geo['upper'];local_guides=np.stack((e[0],e[len(e)//2],e[-1],
            u[u[:,1].argmin()],u[u[:,1].argmax()],u[u[:,2].argmax()]))*ratio
        camera_rotation=cam.midpoint['values'][:,4:13].reshape(-1,3,3)
        focus=cam.midpoint['values'][:,16:18]
    for j in range(5):
        arm=absolute_reference(ref,Q);vectors=[]
        for lo in range(0,len(t),160):
            ix=np.arange(lo,min(len(t),lo+160));pose=fk_state(arm,arm.at(t[ix]),np.zeros((len(ix),69)))
            rr=pose['R'];oo=pose['O']*ratio;ank=pose['native_world'][:,[7,8]]*ratio
            features=batch_features(arm.binding,rr,pose['O'])
            ids=np.flatnonzero(np.isin(features['semantics'],['runner','toe_pick']))
            choice=ids[features['height'][:,:,ids].argmin(-1)]
            local=features['local_point'][np.arange(len(ix))[:,None],np.arange(2),choice]*ratio
            vectors.append((rr,oo,ank,local))
        rot,orig,ankle,local=(np.concatenate(v) for v in zip(*vectors))
        cx=orig[:-2]+np.einsum('nfij,nfj->nfi',rot[:-2],local[1:-1])
        cy=orig[2:]+np.einsum('nfij,nfj->nfi',rot[2:],local[1:-1])
        vector=(cy-cx)[:,:,:2]/.04;dr=rot[1:-1,:,:2,0];length=np.linalg.norm(dr,axis=-1)
        along=dr/np.maximum(.01,length[:,:,None]);ns=along[:,:,::-1]*[-1,1]
        lateral=(ns*vector).sum(-1)
        calc=same[:,None]&fixed[:-2]&fixed[1:-1]&fixed[2:]&~excluded[1:-1,None]&(length>.5)
        if not calc.any():return base,dict(samples=0)
        score=np.percentile(abs(lateral[calc]),[50,95,99,100]).tolist();metrics.append(score)
        if j==4:break
        rows=[];rhs=[]
        if image_support is not None:
            # Preserve the native optical fit during the sliding-contact update. Root
            # displacement and ankle heading are observed together by the same camera.
            # With no sideways/end-on ambiguity in the picture, a fitted runner cannot
            # be turned toward the lens to explain an uncertain depth velocity.
            X=orig[:,:,None]+np.einsum('nfij,pj->nfpi',rot,local_guides)
            delta=X-center[:,None,None]
            ray=np.einsum('nij,nfpj->nfpi',camera_rotation,delta)
            qz=np.maximum(.02,ray[:,:,:,2]);uv=ray[:,:,:,:2]/qz[:,:,:,None]*focus[:,None,None]
            if image_prior is None:image_prior=uv.copy()
            for f in range(2):
                which=np.where((image_support[:,f]>0)&~excluded)[0];G=B[which]
                if not len(which):continue
                lever=X[which,f]-ankle[which,f,None];yaw3=np.stack((-lever[:,:,1],lever[:,:,0],np.zeros_like(lever[:,:,0])),2)
                rr=camera_rotation[which];foc=focus[which];dep=qz[which,f]
                for p in range(len(local_guides)):
                    for d in range(2):
                        sens=(foc[:,d]/dep[:,p])[:,None]*(rr[:,d]-ray[which,f,p,d,None]/dep[:,p,None]*rr[:,2])
                        turn=(sens*yaw3[:,p]).sum(1);empty=csr_matrix(G.shape)
                        obs=hstack([G.multiply(sens[:,0,None]),G.multiply(sens[:,1,None]),G.multiply(turn[:,None]) if f==0 else empty,G.multiply(turn[:,None]) if f==1 else empty])
                        w=image_support[which,f]/np.sqrt(len(local_guides))
                        rows.append(obs.multiply(w[:,None]));rhs.extend((image_prior[which,f,p,d]-uv[which,f,p,d])*w)
            used=image_support>0
            image_change.append(np.percentile(np.linalg.norm(uv-image_prior,axis=-1)[used],[50,95,100]).tolist())
        for f in range(2):
            k=np.flatnonzero(calc[:,f]);nrm=ns[k,f];dB=(B[k+2]-B[k])/.04
            # Rotate about the real ankle. The continuing skate material has a lever arm
            # at both exposures; the blade heading changes too.
            c0=(cx[k,f]-ankle[k,f])[:,:2][:,::-1]*[-1,1]
            c1=(cy[k,f]-ankle[k+2,f])[:,:2][:,::-1]*[-1,1]
            yaw=(B[k+2].multiply((nrm*c1).sum(1)[:,None])-B[k].multiply((nrm*c0).sum(1)[:,None]))/.04
            yaw-=B[k+1].multiply((along[k,f]*vector[k,f]).sum(1)[:,None])
            blank=csr_matrix(yaw.shape)
            A=hstack([dB.multiply(nrm[:,0,None]),dB.multiply(nrm[:,1,None]),yaw if f==0 else blank,yaw if f==1 else blank])
            w=1/(.25*np.sqrt(np.maximum(1,abs(lateral[k,f])/1.2)))
            rows.append(A.multiply(w[:,None]));rhs.extend(-lateral[k,f]*w)
        A=vstack(rows).tocsr();update=spsolve((A.T@A+exp_prior).tocsc(),A.T@np.array(rhs)-exp_prior@total)
        step=(np.clip((total+update).reshape(4,-1),np.array([-.25,-.25,-.48,-.48])[:,None],np.array([.25,.25,.48,.48])[:,None]).ravel()-total)*.82
        total+=step;shape=step.reshape(4,-1)
        pos=Q.position_controls.copy();rs=Q.rotation_controls.copy()
        pos[free,:2]+=shape[:2].T/ratio
        for lo in range(0,len(free),180):
            ids=free[lo:lo+180];tt=kt[ids];fk=fk_state(arm,arm.at(tt),np.zeros((len(ids),69)))
            wr=(fk['Q'][:,None]@fk['frames'])[:,[7,8]]
            for f in range(2):
                axis=wr[:,f,2,:];rs[ids,7+f]=rs[ids,7+f]@_exp(axis*shape[2+f,lo:lo+len(ids),None])
        Q=AbsoluteMotionCurve(base.knots,pos,rs,base.edge_reference_quaternion)
    return Q,dict(samples=int(calc.sum()),before_mps=metrics[0],after_mps=metrics[-1],intermediate_mps=metrics,
                  root_peak_m=float(np.linalg.norm(total[:2*n].reshape(2,-1),axis=0).max()),
                  ankle_peak_deg=float(np.rad2deg(abs(total[2*n:]).max())),observed_equipment_displacement_px=image_change)
