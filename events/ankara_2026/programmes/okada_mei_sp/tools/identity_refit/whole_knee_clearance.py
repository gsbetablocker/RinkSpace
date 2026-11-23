"""Resolve severely reversed knees about fixed hip and ankle endpoints."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import hinge_angles
from calibration.program_tracking.body_tracking.continuous_skate_mount import _unit,_turn
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK,read_json,digest
from visual_body_controls import Projection,T
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_source import initialize,scores,baseline,taper
from whole_pose_repair import save


def basis(a,b):
    a=_unit(a);b=_unit(b-a*(b*a).sum(-1,keepdims=True))
    return np.stack([a,b,np.cross(a,b)],-1)


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)


def angle(r):return np.linalg.norm(Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec(),axis=1).reshape(r.shape[:-2])


def run():
    src=OUT/'skater_replay';dest=OUT/'body_replay'
    m=ProgrammeMotion(src);t=m.pts/12800.;pr=Projection(m);n=len(t)
    with np.load(src/'candidate.npz') as z:
        ctrl=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
        pelvis={k[4:]:z[k] for k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(OUT/'skater_replay_scan.npz') as z:packet=dict(z)
    ref_counts=packet['counts'];counts=ref_counts.copy()
    with np.load(BASE/'result.npz') as z:J=z['native22_world_mid'];Q=z['Q_world_mid'];L=z['local_R_mid']
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:raw=z['raw']
    with np.load(OUT/'skater_replay_kinematics.npz') as z:old_signed=z['signed'][::2,:2,0]
    mask=np.zeros(n,bool)
    for lo,off,on,hi,*_ in m.jump_contacts:mask|=(t>=lo-.25)&(t<=max(hi+.25,on+1.32))
    target=[ctrl.copy(),ctrl.copy(),ctrl.copy()]
    active=np.zeros(n,bool);active_side=np.zeros((n,2),bool)
    for f in (0,1):
        use=(old_signed[:,f]<-32)&~mask
        weight=gaussian_filter1d(maximum_filter1d(use.astype(float),9),2,truncate=3)
        ix=np.flatnonzero(weight>0);active[ix]=True;active_side[ix,f]=True
        H=L[ix,f];K=L[ix,3+f];S=H@K;A=L[ix,6+f]
        b1,b2,hinge=bones[f];e1,e2=_unit(b1),_unit(b2)
        up=_turn(H,b1);lo=_turn(S,b2);axis=_unit(up+lo)
        # Compute the forward hinge having the measured inter-segment angle.
        # A rotation of each segment around its long axis preserves length.
        angles=np.linspace(0,np.pi-.01,361);can=exp(angles[:,None]*hinge)
        cos0=_turn(can,e2)@e1
        goal=(_unit(up)*_unit(lo)).sum(1)
        canon=can[np.argmin(abs(goal[:,None]-cos0[None]),axis=1)]
        before=basis(up,lo);after=basis(np.broadcast_to(b1,up.shape),_turn(canon,b2))
        hip=before@after.transpose(0,2,1);shin=hip@canon
        alpha=Rotation.from_matrix(H.transpose(0,2,1)@hip).as_rotvec()@e1
        beta=Rotation.from_matrix(S.transpose(0,2,1)@shin).as_rotvec()@e2
        # Choose a smooth bend-plane path through each observed episode.
        theta=np.deg2rad(np.arange(-180,181,5));rot=exp(axis[:,None]*theta[None,:,None])
        h=rot@hip[:,None];s=rot@shin[:,None];ank=s.swapaxes(-1,-2)@(S@A)[:,None]
        knee=J[ix,1+f,None]+_turn(Q[ix,None]@h,b1)
        uv=pr.proj(T(knee)/pr.ratio,ix).cpu().numpy()
        shift=np.linalg.norm(uv-uv[:,36,None],axis=-1)
        obs=raw[ix,13+f,:2];err=np.linalg.norm(uv-obs[:,None],axis=-1)
        conf=np.nan_to_num(np.clip((raw[ix,13+f,2]-.8)/2.,0.,1.))
        costs=.035*shift+.09*np.nan_to_num(err)*conf[:,None]+3.8*angle(h)**2+3.0*angle(ank)**2
        for positions in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1):
            if not len(positions):continue
            back=np.zeros((len(positions),len(theta)),int);v=costs[positions[0]].copy()
            gap=theta[:,None]-theta[None];trans=7*np.arctan2(np.sin(gap),np.cos(gap))**2
            for j,p in enumerate(positions[1:],1):
                prev=v[:,None]+trans;back[j]=prev.argmin(0);v=costs[p]+prev.min(0)
            path=[int(v.argmin())]
            for j in range(len(positions)-1,0,-1):path.append(int(back[j,path[-1]]))
            bend=theta[path[::-1]]
            def unwrap(v):
                a=np.unwrap(v);return a-2*np.pi*np.round(np.median(a)/(2*np.pi))
            p=positions;ii=ix[p]
            for k,pole in enumerate((0.,.55,1.)):
                goal=np.stack([pole*unwrap(bend),unwrap(alpha[p]),unwrap(beta[p])],1)
                goal=gaussian_filter1d(goal,.65,axis=0,mode='nearest')
                target[k][ii,7*f:7*f+3]+=weight[ii,None]*(goal-ctrl[ii,7*f:7*f+3])
    reference=baseline();mount=m.ref.continuous_skate_mount
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surf=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                     for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    def pose(x,ix,with_mesh=True):
        mount.set_anatomy(x,bones);hc=[];signed=[];axes=[];tails=[];hip=[]
        for k in range(0,len(ix),16):
            q=m(t[ix[k:k+16]],surface=with_mesh);r=q['body_local_rotation']
            v=np.stack([np.rad2deg(hinge_angles(r[:,3+side],bones[side,2])).T for side in (0,1)],1)
            signed.extend(v[:,:,0]);axes.extend(v[:,:,1]);tails.extend(np.rad2deg(angle(r[:,6:8])));hip.extend(np.rad2deg(angle(r[:,:2])))
            if with_mesh:
                world=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                                      q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1)
                hc.extend(surf.scan(world)[0])
        return np.asarray(signed),np.asarray(axes),np.asarray(tails),np.asarray(hip),np.asarray(hc)
    # Compare the admissible correction strengths on the identical source
    # pixels and actual material surfaces before selecting a continuous path.
    ix=np.flatnonzero(active);xlist=[ctrl]+[ctrl+s*(a-ctrl) for a in target for s in (.35,.68,1.)]
    cc=[];measures=[];energy=[]
    with ProcessPoolExecutor(max_workers=5,initializer=initialize) as pool:
        for k,x in enumerate(xlist):
            f=OUT/f'knee_choice_{k:02d}.npz';np.savez_compressed(f,controls=x,bones=bones,**pelvis)
            a=scores(pool,f,ix,reference)[ix]
            sig,ax,ank,hp,h=pose(x,ix,k!=0)
            if k==0:h=ref_counts[ix];a0=a.copy();ax0=ax.copy();ank0=ank.copy();hp0=hp.copy()
            cc.append(h);measures.append(a)
            gear=((np.nan_to_num(a[:,:4]-reference[ix,:4])>1e-7)|(a[:,4:8]>reference[ix,4:8])|
                  (np.isfinite(reference[ix,:4])&~np.isfinite(a[:,:4]))).any(1)
            regress=(~ref_counts[ix].any(1)&h.any(1))|((h>ref_counts[ix]+50)&(h>ref_counts[ix]*1.45)).any(1)
            fg=np.nan_to_num(a[:,-1]-reference[ix,-1])
            joint=((hp>np.maximum(95,hp0+8))|(ank>np.maximum(85,ank0+8))|(ax>np.maximum(44,ax0+8))).any(1)
            v=np.sum(np.maximum(-sig-8,0)*active_side[ix],1)*.42+np.sum(np.maximum(ax-40,0)*active_side[ix],1)*.06
            v+=.22*np.log1p(h.sum(1))-.45*fg
            bad=gear|regress|joint|(fg<-.004)
            if k:v[bad]=1e6
            energy.append(v);log('severe knee source search',choice=k,tested=len(ix),usable=int((~bad).sum()))
        cand=np.stack(xlist,1);E=np.stack(energy,1);path=np.zeros(n,int)
        for rows in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1):
            back=np.zeros((len(rows),len(xlist)),int);v=E[rows[0]].copy()
            for j,k in enumerate(rows[1:],1):
                state=cand[ix[k]];d=state[:,None]-state[None]
                penalty=8*(d*d).sum(-1)+1.2*np.max(abs(d),axis=-1);hist=v[:,None]+penalty
                back[j]=hist.argmin(0);v=E[k]+hist.min(0)
            pos=int(v.argmin())
            for j in range(len(rows)-1,-1,-1):
                path[ix[rows[j]]]=pos;pos=back[j,pos]
        mix=gaussian_filter1d(np.eye(len(xlist))[path],.7,axis=0,truncate=3)
        x=ctrl+np.sum((cand-ctrl[:,None])*mix[:,:,None],1);ix=np.flatnonzero((x!=ctrl).any(1))
        while len(ix):
            # Unique path invalidates the worker's loaded spline.
            file=OUT/('knee_readback_'+str(abs(hash(x.tobytes())))+'.npz')
            np.savez_compressed(file,controls=x,bones=bones,**pelvis)
            check=np.flatnonzero(np.convolve((x!=ctrl).any(1).astype(int),np.ones(7,int),'same')>0)
            a=scores(pool,file,check,reference)[check]
            sig,ax,ank,hp,h=pose(x,ix)
            counts=ref_counts.copy();counts[ix]=h
            base_h=ref_counts[ix]
            bad=np.zeros(n,bool)
            bad[check]=((np.nan_to_num(a[:,:4]-reference[check,:4])>1e-7)|(a[:,4:8]>reference[check,4:8])|
               (np.isfinite(reference[check,:4])&~np.isfinite(a[:,:4]))).any(1)|(np.nan_to_num(a[:,-1]-reference[check,-1])<-.004)
            bad[ix]|=(~base_h.any(1)&h.any(1))|((h>base_h+50)&(h>1.45*base_h)).any(1)
            bad&=np.convolve((x!=ctrl).any(1).astype(int),np.ones(5,int),'same')>0
            log('severe knee trajectory',changed=len(ix),bad=int(bad.sum()),native_below_minus35=int((sig<-35).sum()))
            if not bad.any():break
            w=taper(bad,2);new=ctrl+w[:,None]*(x-ctrl);new[w==0]=ctrl[w==0]
            if np.array_equal(new,x):raise ValueError('Unchanged severe-knee source failure')
            x=new;ix=np.flatnonzero((x!=ctrl).any(1))
    if not len(ix):counts=ref_counts
    save(x,bones,dest,pelvis);packet.update(counts=counts,model=digest(dest/'candidate.npz'))
    np.savez_compressed(OUT/(dest.name+'_scan.npz'),**packet)


def extreme_windows():
    """Resolve the worst remaining knee-fold episodes as complete enter/exit paths."""
    import review_single_motion as video
    src=OUT/'reviewed';dest=OUT/'complete';m=ProgrammeMotion(src);t=m.pts/12800
    with np.load(src/'candidate.npz') as z:
        start=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones'];pelvis={k[4:]:z[k] for k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(OUT/'reviewed_scan.npz') as z:packet=dict(z)
    ref=packet['counts'];out=ref.copy()
    with np.load(OUT/'knee_choice_09.npz') as z:ideal=z['controls']
    with np.load(OUT/'reviewed_kinematics.npz') as z:signed=z['signed'][::2,:2,0]
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                    for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    base=baseline();video.start_worker(src);mount=m.ref.continuous_skate_mount
    def smooth(x):
        x=np.clip(x,0.,1.);return x*x*(3-2*x)
    for f in (1,0):
        # Rank separate episodes by severity. Clusters below 50 degrees
        # were already included in the full-programme branch search.
        severe=np.flatnonzero(signed[:,f]<-50)
        episodes=[r for r in np.split(severe,np.flatnonzero(np.diff(severe)>6)+1) if len(r)]
        for ep in sorted(episodes,key=lambda r:signed[r,f].min()):
            mid=ep[signed[ep,f].argmin()];s0=t[mid];ix=np.flatnonzero(abs(t-s0)<=.205)
            clock=t[ix];inner=abs(clock-s0)<.05
            cols=slice(f*7,f*7+3);x0=start[ix,cols].copy();goal=ideal[ix,cols]-x0
            ids=[f,3+f,6+f]
            def joint(x):
                mount.set_anatomy(x,bones)
                q=m(clock,surface=False);r=q['body_local_rotation'][:,ids]
                angle0,off=hinge_angles(r[:,1],bones[f,2]);angle0=np.rad2deg(angle0);off=np.rad2deg(off)
                w=Rotation.from_matrix((r[:-1].swapaxes(-1,-2)@r[1:]).reshape(-1,3,3)).as_rotvec().reshape(-1,3,3)
                return angle0,off,float(np.rad2deg(np.linalg.norm(np.diff(w,axis=0),axis=-1)).max()),np.rad2deg(angle(r[:,[0,2]]))
            sig,off,jerk,swing=joint(start)
            def objective(sig,off,jerk):
                return float(np.maximum(-sig-8.,0).sum()*.1+np.maximum(-sig[inner],0).max()+
                       np.maximum(off-45.,0).sum()*.025+.24*jerk)
            orig=objective(sig,off,jerk)
            options=[]
            # The bend plane and axial correction are decoupled so the knee
            # can pass around the other leg while both skates retain their pose.
            for peak in (.72,1.0):
                for hold in (-.02,.0,.03,.065):
                    for width in (.045,.085):
                        gain=peak*smooth((clock-s0+.15)/.09)*(1-smooth((clock-s0-hold)/width))
                        for turn in (.72,1.0):
                            u=start.copy();u[ix,cols]+=gain[:,None]*goal*[turn,1.,1.]
                            a,b,j,h=joint(u);val=objective(a,b,j)
                            if val>=orig-.5 or j>max(jerk*1.25,jerk+6) or np.any(h>np.maximum(swing+12,110)):continue
                            options.append((val,u[ix,cols].copy(),j,float(a[inner].min())))
            accepted=False;tried=0
            for val,local,j,amin in sorted(options,key=lambda s:s[0]):
                u=start.copy();u[ix,cols]=local;mount.set_anatomy(u,bones)
                video.motion.ref.continuous_skate_mount.set_anatomy(u,bones)
                h=[];a=[]
                for block in np.array_split(ix,3):
                    q=m(t[block],surface=True)
                    xyz=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1)
                    h.extend(surface.scan(xyz)[0])
                    for k,mask in zip(block,video.renderer.masks(block)):
                        ob,ms,iou=video.source_residual(k,mask);a.append([*ob.ravel(),*ms.ravel(),iou])
                a=np.array(a);h=np.array(h);tried+=1
                gear=((np.nan_to_num(a[:,:4]-base[ix,:4])>1e-7)|(a[:,4:8]>base[ix,4:8])|(np.isfinite(base[ix,:4])&~np.isfinite(a[:,:4]))).any()
                collision=(~ref[ix].any(1)&h.any(1)).any() or ((h>ref[ix]+50)&(h>1.45*ref[ix])).any()
                fg=np.nan_to_num(a[:,-1]-base[ix,-1])
                if gear or collision or fg.min()<-.007 or fg.mean()<-.0005:continue
                start=u;out[ix]=h;accepted=True
                log('source verified knee window',seconds=float(s0),side=f,minimum_before=float(sig[inner].min()),minimum_after=amin,
                    angular_change=[jerk,j],mean_source_iou_delta=float(fg.mean()))
                break
            log('knee window search',seconds=float(s0),side=f,accepted=accepted,feasible=len(options),tested=tried)
    save(start,bones,dest,pelvis);packet.update(counts=out,model=digest(dest/'candidate.npz'))
    np.savez_compressed(OUT/'complete_scan.npz',**packet)


if __name__=='__main__':
    import sys
    if '--windows' in sys.argv:extreme_windows()
    else:run()
