"""Refine airborne mass balance through the torso while keeping both skate poses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from whole_pose_audit import BASE,OUT,log
from whole_pose_source import baseline,scores,initialize
from whole_pose_repair import save
from query_single_motion import ProgrammeMotion
from calibration.program_tracking.body_tracking.skate_physics import fk_state


def parabola(t,c):
    tau=t-t.mean();g=np.zeros_like(c);g[:,2]=-4.905*tau**2
    x=np.column_stack([np.ones(len(t)),tau])
    return g+x@np.linalg.lstsq(x,c-g,rcond=None)[0]


def evaluate(m,t):
    fk=fk_state(m.ref,m.ref.at(t-m.start),np.zeros((len(t),69)))
    return m.mass.com(m.mass.from_pose(fk)[0]),fk['native_world']*m.ref.binding.ratio


def correct(m,u,bones,t,ids,off,on):
    tm=t[ids];samples=np.sort(np.r_[tm,(tm[:-1]+tm[1:])*.5])
    flying=(samples>=off-1e-7)&(samples<=on+1e-7);n=len(tm)
    phase=np.clip(np.minimum((samples-off+.09)/.09,(on+.09-samples)/.09),0,1)
    phase=phase*phase*(3-2*phase)
    active=np.r_[28:37,40:46]
    cols=len(active)
    mount=m.ref.continuous_skate_mount
    def eval_u(x):
        mount.set_anatomy(x,bones)
        return evaluate(m,samples)
    c0,j0=eval_u(u)
    rays=j0[:,0]-m.camera.midpoint['values'][ids[np.minimum(np.arange(len(samples))//2,n-1)],13:16]*m.camera.scale*m.ref.binding.ratio
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    keep=[12,15,18,19,20,21]
    def feature(x):
        c,j=eval_u(x)
        dj=j[:,keep]-j0[:,keep]
        dj-=rays[:,None]*(dj*rays[:,None]).sum(-1,keepdims=True)
        return np.c_[c,.085*dj.reshape(len(samples),-1)]
    tr=parabola(samples[flying],c0[flying])
    target=np.zeros((len(samples),3+3*len(keep)))
    target[flying,:3]=tr-c0[flying]
    # Near off/on use the boundary residual and a C1 taper into each shoulder.
    for k in range(3):
        target[:,k]=np.interp(samples,samples[flying],target[flying,k])*phase
    x=u.copy()
    interpolation=sparse.lil_matrix((len(samples),n))
    for j in range(len(samples)):
        interpolation[j,j//2]=1 if j%2==0 else .5
        if j%2:interpolation[j,j//2+1]=.5
    M=sparse.kron(interpolation.tocsr(),sparse.eye(cols))
    D=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
    regular=sparse.vstack([sparse.eye(n*cols)*.014,sparse.kron(D,sparse.eye(cols))*.021])
    for _ in range(2):
        curr=feature(x);jac=[]
        for k in active:
            xx=x.copy();xx[ids,k]+=.0008
            jac.append((feature(xx)-curr)/.0008)
        J=np.stack(jac,-1)
        term=sparse.block_diag(list(J),format='csr')@M
        residual=target-curr;residual[:,:3]+=c0
        delta=lsqr(sparse.vstack([term,regular]),np.r_[residual.ravel(),np.zeros(regular.shape[0])],
                   atol=1e-7,btol=1e-7,iter_lim=150)[0].reshape(n,cols)
        x[np.ix_(ids,active)]+=np.clip(delta,-.23,.23)*phase[::2,None]
    return x


def balance():
    with np.load(OUT/'part_controls.npz') as z:u=z['controls'];bones=z['bones']
    with np.load(OUT/'proposal.npz') as z:raw=z['controls']
    m=ProgrammeMotion(BASE);mount=m.ref.continuous_skate_mount;t=m.pts/12800.
    base=baseline()
    with np.load(OUT/'part_source.npz') as z:actual=z['actual'].copy()
    report=[]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for name,flight in zip(('3F','3T','2A','3Lz'),m.jump_contacts):
            _,off,on,*_=flight
            ids=np.flatnonzero((t>=off-.13)&(t<=on+.13))
            f=np.arange(round(off*100),round(on*100)+1)*.01
            candidates=[u.copy()]
            trial=u.copy()
            if name=='3Lz':
                gain=np.clip(np.minimum((t[ids]-off+.10)/.10,(on+.10-t[ids])/.10),0,1)
                gain=gain*gain*(3-2*gain)
                trial[ids,14:]+=gain[:,None]*(raw[ids,14:]-trial[ids,14:])
            for entry in ([u,trial] if name=='3Lz' else [u]):
                balanced=correct(m,entry,bones,t,ids,off,on)
                for scale in (.5,1.):candidates.append(entry+scale*(balanced-entry))
            pre=base[ids];score=[]
            for i,candidate in enumerate(candidates):
                savefile=OUT/f'balance_{name}_{i}.npz'
                np.savez_compressed(savefile,controls=candidate,bones=bones)
                a=scores(pool,savefile,ids,actual)[ids] if i else actual[ids]
                gear=(np.nan_to_num(a[:,:4]-pre[:,:4])>1e-7)|(a[:,4:8]>pre[:,4:8])|(np.isfinite(pre[:,:4])&~np.isfinite(a[:,:4]))
                silhouette=np.nan_to_num(a[:,-1]-pre[:,-1])
                mount.set_anatomy(candidate,bones)
                com=evaluate(m,f)[0];rms=float(100*np.sqrt(np.mean(np.sum((com-parabola(f,com))**2,axis=1))))
                from scipy.spatial.transform import Rotation
                torso=m(f,surface=False)['body_local_rotation'][:,2]
                w=Rotation.from_matrix(torso[:-2].transpose(0,2,1)@torso[2:]).as_rotvec()
                jerk=float(np.rad2deg(np.linalg.norm(w[2:]-w[:-2],axis=1)).max())
                ok=not gear.any() and silhouette.min()>=-.018 and silhouette.mean()>=-.0006
                cost=rms+(.026*jerk if name=='3Lz' else 0.)
                score.append((ok,cost,rms,jerk,i,a))
            valid=[s for s in score if s[0]] or [score[0]]
            best=min(valid,key=lambda s:s[1])
            u=candidates[best[4]].copy();actual[ids]=best[5]
            record=dict(jump=name,chosen=best[4],trials=[dict(eligible=bool(v[0]),ballistic_rms_cm=v[2],
                        spine_step_deg=v[3],mean_native_iou_delta=float(np.nanmean(v[5][:,-1]-pre[:,-1]))) for v in score])
            report.append(record);log('flight balance',**record)
    np.savez_compressed(OUT/'balanced_controls.npz',controls=u,bones=bones)
    np.savez_compressed(OUT/'balanced_source.npz',actual=actual,baseline=base)
    save(u,bones,OUT/'programme')


if __name__=='__main__':balance()
