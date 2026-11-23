"""Choose continuous, optically supported paths through the whole-programme limb fits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from query_single_motion import ProgrammeMotion
from runner_image_review import read_json,digest
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_source import initialize,scores,baseline,taper
from whole_pose_repair import save


def run():
    src=OUT/'final';dest=OUT/'whole_programme'
    with np.load(src/'candidate.npz') as z:
        start=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
        pelvis={k[4:]:z[k] for k in z if k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    m=ProgrammeMotion(src);t=m.pts/12800;n=len(t)
    with np.load(OUT/'proposal.npz') as z:raw=z['controls']
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts']
    with np.load(OUT/'final_scan.npz') as z:packet=dict(z)
    verified=packet['counts']
    with np.load(OUT/'proposal_scan.npz') as z:full=z['counts']
    with np.load(OUT/'residual_00.npz') as z:full_obs=z['actual']
    base=baseline()
    with np.load(OUT/'delivered_source.npz') as z:start_obs=z['actual'].copy()
    avoid=np.zeros(n,bool)
    for begin,off,on,end,*_ in m.jump_contacts:
        avoid|=(t>=begin-.24)&(t<=max(end+.24,on+1.32))
    weight=taper(avoid,9)
    outside=weight==1
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surf=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                    for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    def geometry(u,rows,initial):
        m.ref.continuous_skate_mount.set_anatomy(u,bones)
        result=initial.copy()
        for k in range(0,len(rows),16):
            ix=rows[k:k+16];q=m(t[ix],surface=True)
            v=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                              q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],axis=1)
            result[ix]=surf.scan(v)[0]
        return result
    def error(obs):
        return ((np.nan_to_num(obs[:,:4]-base[:,:4])>1e-7)|(obs[:,4:8]>base[:,4:8])|
                (np.isfinite(base[:,:4])&~np.isfinite(obs[:,:4]))).any(1)
    def mesh_bad(c):
        return (~old.any(1)&c.any(1))|((c>old+60)&(c>1.5*old)).any(1)
    controls=[start,.5*raw,raw];measures=[start_obs,None,full_obs];meshes=[verified,None,full]
    with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
        half_file=OUT/'half_strength.npz';np.savez_compressed(half_file,controls=controls[1],bones=bones,**pelvis)
        ix=np.flatnonzero(outside&raw.any(1))
        measures[1]=scores(pool,half_file,ix,base)
        meshes[1]=geometry(controls[1],ix,old)
        loss=[]
        for i,(u,obs,c) in enumerate(zip(controls,measures,meshes)):
            # Prefer eliminating intersections and reducing their extent; a clear
            # frame with acceptable joints need not be modified.
            count=c.sum(1)
            cost=2.2*c.any(1)+.58*np.log1p(count)+.22*(c>0).sum(1)
            prior=((u-raw)**2).sum(1).clip(0,6)
            cost+=prior*.40-20*np.nan_to_num(obs[:,-1]-base[:,-1]).clip(-.015,.015)
            if i:
                invalid=~outside|error(obs)|mesh_bad(c)|(np.nan_to_num(obs[:,-1]-base[:,-1])<-.003)
                cost[invalid]=1e6
            loss.append(cost)
        cost=np.asarray(loss).T;back=np.zeros_like(cost,dtype='i1');cum=cost[0].copy()
        states=np.stack(controls,axis=1)
        for i in range(1,n):
            # Charge a transition by the actual angular discontinuity it would
            # introduce beyond each fitted trajectory's own ordinary motion.
            jump=states[i,:,None]-states[i,None,:]
            trans=(jump*jump).sum(-1)*9+np.max(abs(jump),axis=-1)*2+.18*(~np.eye(3,dtype=bool))
            trial=cum[:,None]+trans
            back[i]=np.argmin(trial,axis=0);cum=cost[i]+trial.min(0)
        path=np.zeros(n,int);path[-1]=cum.argmin()
        for i in range(n-1,0,-1):path[i-1]=back[i,path[i]]
        # Blend paths over a small temporal neighbourhood, then retest the
        # resulting *actual* spline on every altered exposure and surface.
        flags=np.eye(3)[path];flags=gaussian_filter1d(flags,.85,axis=0,mode='nearest',truncate=3)
        u=start+weight[:,None]*np.sum((states-start[:,None])*flags[:,:,None],axis=1)
        prev=start;actual=start_obs.copy();counts=verified.copy();k=0
        while True:
            changed=(u!=prev).any(1)
            rows=np.flatnonzero(changed);counts=geometry(u,rows,counts)
            tested=np.flatnonzero(np.convolve(changed.astype(int),np.ones(7,int),'same')>0)
            file=OUT/f'path_{k:02d}.npz';np.savez_compressed(file,controls=u,bones=bones,**pelvis)
            actual[tested]=scores(pool,file,tested,base)[tested]
            bad=(error(actual)|mesh_bad(counts)|(np.nan_to_num(actual[:,-1]-base[:,-1])<-.004))&outside
            log('whole-programme path',iteration=k,changed=len(rows),fail=int(bad.sum()),
                states=np.bincount(path,minlength=3).tolist(),crossed=int(counts.any(1).sum()),faces=int(counts.sum()))
            if not bad.any():break
            prev=u.copy()
            g=taper(bad,2.);u=start+g[:,None]*(u-start)
            u[g==0]=start[g==0]
            if np.array_equal(prev,u):raise RuntimeError('Source mismatch in the reference state')
            k+=1
    save(u,bones,dest,pelvis)
    packet.update(model=digest(dest/'candidate.npz'),counts=counts)
    np.savez_compressed(OUT/'whole_programme_scan.npz',**packet)


if __name__=='__main__':run()
