"""Resolve Lutz pelvis recoil with ankle-preserving bilateral IK and native source checks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from whole_flight_balance import correct,evaluate,parabola
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_source import initialize,scores,baseline
from whole_pose_repair import save
from runner_image_review import read_json,digest
from query_single_motion import ProgrammeMotion


def delta_angle(r):
    w=Rotation.from_matrix(r[:-2].transpose(0,2,1)@r[2:]).as_rotvec()
    return np.rad2deg(np.linalg.norm(w[2:]-w[:-2],axis=1)).max()


def polish():
    src=OUT/'delivery';dest=OUT/'final';m=ProgrammeMotion(src);mount=m.ref.continuous_skate_mount
    with np.load(src/'candidate.npz') as z:u=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
    with np.load(OUT/'proposal.npz') as z:raw=z['controls']
    with np.load(OUT/'delivered_scan.npz') as z:packet=dict(z)
    counts=packet['counts'].copy()
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts']
    true=baseline()
    actual=np.load(OUT/'delivered_source.npz')['actual']
    t=m.pts/12800.;off,on=117.19,117.77
    ids=np.flatnonzero((t>=off-.16)&(t<=on+.16));tm=t[ids];rel=tm-m.start
    f=np.arange(11719,11778)*.01
    q=m(tm,surface=False);P=q['root_m'];R=q['body_local_rotation'];Q=q['root_rotation']
    # Remove only high-frequency recoil. The lower-frequency movement of the
    # pelvis about the rotation axis remains in the source-world trajectory.
    shift=savgol_filter(P,9,3,axis=0)-P
    gain=np.clip(np.minimum((tm-tm[0])/.1,(tm[-1]-tm)/.1),0,1);gain=gain*gain*(3-2*gain)
    shift*=gain[:,None]
    J=q['native22_m'];v=J[:,[7,8]]-J[:,[1,2]]
    reach=np.linalg.norm(bones[:2,0],axis=1)+np.linalg.norm(bones[:2,1],axis=1)
    cap=np.maximum(np.linalg.norm(v,axis=-1),reach-.0008)
    for _ in range(16):
        for side in (0,1):
            arm=shift-v[:,side];d=np.linalg.norm(arm,axis=1)
            shift-=arm*(1-np.minimum(1,cap[:,side]/d))[:,None]
    shift[[0,-1]]=0.
    def spine_mix(strength,compensate):
        x=u.copy()
        x[ids,28:37]+=gain[:,None]*strength*(raw[ids,28:37]-u[ids,28:37])
        if compensate:
            mount.pelvis_offset=None;mount.set_anatomy(x,bones)
            r=m(tm,surface=False)['body_local_rotation']
            idx=[2,5,8]
            original=R[:,idx[0]]@R[:,idx[1]]@R[:,idx[2]]
            target=(r[:,idx[0]]@r[:,idx[1]]).transpose(0,2,1)@original
            adjust=Rotation.from_matrix(r[:,idx[2]].transpose(0,2,1)@target).as_rotvec()*compensate
            base=Rotation.from_rotvec(x[ids,34:37]);x[ids,34:37]=(base*Rotation.from_rotvec(adjust)).as_rotvec()
        return x
    records=[];blob=[];base_q=m(f,surface=False)
    def stage(x,mult,key):
        si=len(blob);pelvis=dict(pelvis_seconds=rel,pelvis_offset_m=shift*mult)
        mount.set_anatomy(x,bones);mount.set_pelvis_offset(rel,shift*mult)
        q=m(f,surface=False);c=q['system_com_m'];r=q['root_m']
        rms=100*np.sqrt(np.mean(np.sum((c-parabola(f,c))**2,1)))
        spine=delta_angle(q['body_local_rotation'][:,2])
        jerk=np.linalg.norm((r[4:]-2*r[2:-2]+r[:-4])/.02**2,axis=1)
        foot=np.linalg.norm(q['blade_centerline_m']-base_q['blade_centerline_m'],axis=-1).max()
        p=OUT/f'lutz_trial_{si:02d}.npz'
        np.savez_compressed(p,controls=x,bones=bones,**pelvis)
        blob.append((x,pelvis,p));records.append(dict(name=key,com_cm=float(rms),spine_deg=float(spine),
                    root_acc_peak=float(jerk.max()),root_acc_p95=float(np.percentile(jerk,95)),blade_shift_m=float(foot)))
    stage(u,0.,'current')
    for s,cc in ((0.,0.),(.70,.9),(1.,.7),(1.,0.)):
        entry=spine_mix(s,cc)
        for mult in (.55,.95):
            mount.set_pelvis_offset(rel,shift*mult)
            adjusted=correct(m,entry,bones,t,ids,off,on)
            for mix in (0.,.8):
                stage(entry+mix*(adjusted-entry),mult,f'pelvis={mult} spine={s},{cc} balance={mix}')
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
        for r,(_,_,p) in zip(records,blob):
            a=scores(pool,p,ids,actual)[ids]
            parent=true[ids];diff=np.nan_to_num(a[:,:4]-parent[:,:4])
            gear=(diff>1e-7)|(a[:,4:8]>parent[:,4:8])|(np.isfinite(parent[:,:4])&~np.isfinite(a[:,:4]))
            fg=np.nan_to_num(a[:,-1]-parent[:,-1]);r.update(gear=int(gear.any(1).sum()),iou=float(fg.mean()),
                     iou_min=float(fg.min()),lutz_air_iou=float(fg[(tm>off)&(tm<on)].mean()))
    # Inspect actual collision pairs for optically eligible variants first.
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                    for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    def mesh(x,pelvis):
        mount.set_anatomy(x,bones);mount.set_pelvis_offset(rel,pelvis['pelvis_offset_m']);v=[]
        for ix in np.array_split(ids,4):
            g=m(t[ix],surface=True)
            vertices=np.concatenate([g['body_vertices_m'],g['shoe_lower_m'][:,0],g['shoe_upper_m'][:,0],
                        g['shoe_lower_m'][:,1],g['shoe_upper_m'][:,1]],axis=1)
            v.extend(surface.scan(vertices)[0])
        return np.array(v)
    dense={}
    for i,(r,(x,pelvis,_)) in enumerate(zip(records,blob)):
        if i and (r['gear'] or r['com_cm']>.72 or r['iou']<-.0008 or r['iou_min']<-.021 or r['blade_shift_m']>.003):continue
        h=mesh(x,pelvis);r['new_mesh']=int(np.sum(~old[ids].any(1)&h.any(1)))
        if r['new_mesh']==0:dense[i]=h
    # If shoe occlusion or a single collision rejected every smooth variant,
    # restore only its implicated neighbouring samples and retest all three.
    if len(dense)<=1:
        from whole_pose_source import taper
        order=sorted(range(1,len(records)),key=lambda i:records[i]['root_acc_peak']*.09+
                     records[i]['spine_deg']*.4+records[i]['gear']+5*records[i]['com_cm'])
        with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:
            for initial in order[:4]:
                x,pelvis,_=blob[initial];x=x.copy();mult=np.ones(len(ids))
                for k in range(6):
                    j=len(blob);xx=u.copy();xx[ids]+=mult[:,None]*(x[ids]-u[ids])
                    mult0=float(np.vdot(pelvis['pelvis_offset_m'],shift)/np.vdot(shift,shift))
                    saved_shift=shift.copy();shift[:]*=mult[:,None]
                    stage(xx,mult0,f'filtered trial {initial} pass {k}')
                    shift[:]=saved_shift
                    xx,pp,file=blob[-1];a=scores(pool,file,ids,actual)[ids];r=records[-1]
                    diff=np.nan_to_num(a[:,:4]-true[ids,:4]);fg=np.nan_to_num(a[:,-1]-true[ids,-1])
                    gear=((diff>1e-7)|(a[:,4:8]>true[ids,4:8])|(np.isfinite(true[ids,:4])&~np.isfinite(a[:,:4]))).any(1)
                    h=mesh(xx,pp);novel=~old[ids].any(1)&h.any(1)
                    r.update(gear=int(gear.sum()),iou=float(fg.mean()),iou_min=float(fg.min()),
                        lutz_air_iou=float(fg[(tm>off)&(tm<on)].mean()),new_mesh=int(novel.sum()))
                    bad=gear|(fg<-.018)|novel
                    if not bad.any():
                        if r['com_cm']<.72 and r['iou']>=-.0008 and r['blade_shift_m']<.003:dense[j]=h
                        break
                    mult*=taper(bad,3)
    best=min(dense,key=lambda i:records[i]['root_acc_peak']*.09+records[i]['spine_deg']*.4+records[i]['com_cm']*5)
    x,pelvis,_=blob[best];save(x,bones,dest,pelvis if best else None)
    counts[ids]=dense[best];packet.update(model=digest(dest/'candidate.npz'),counts=counts)
    np.savez_compressed(OUT/'final_scan.npz',**packet)
    log('Lutz pelvis and both leg chains',chosen=best,trials=records)


def local_refine(hand=False):
    """Keep the repaired lumbar motion when a collar or forearm needs a local adjustment."""
    import review_single_motion as video
    from scipy.ndimage import gaussian_filter1d
    src=OUT/'delivery';m=ProgrammeMotion(src);t=m.pts/12800
    ids=np.flatnonzero((t>=117.03)&(t<=117.93));times=t[ids]
    with np.load(src/'candidate.npz') as z:u=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts']
    with np.load(OUT/'final_scan.npz') as z:previous=z['counts']
    true=baseline()
    with np.load(OUT/'lutz_trial_16.npz') as z:
        full=z['controls'];offset=z['pelvis_offset_m'];rel=z['pelvis_seconds']
    with np.load(OUT/'lutz_trial_14.npz') as z:mid=z['controls'];half=z['pelvis_offset_m']
    assert len(rel)==len(ids)
    mount=m.ref.continuous_skate_mount;video.start_worker(BASE);eye=video.motion.ref.continuous_skate_mount
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surface=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                    for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    flight=np.arange(11719,11778)*.01
    bank=[]
    def test(x,shift,label):
        for a in [mount,eye]:a.set_anatomy(x,bones);a.set_pelvis_offset(rel,shift)
        cc=[];measure=[]
        for block in np.array_split(ids,8):
            q=m(t[block],surface=True)
            v=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                              q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],axis=1)
            cc.extend(surface.scan(v)[0])
            for k,mask in zip(block,video.renderer.masks(block)):
                ob,ms,fg=video.source_residual(k,mask);measure.append([*ob.ravel(),*ms.ravel(),fg])
        cc=np.array(cc);a=np.array(measure);b=true[ids];df=np.nan_to_num(a[:,-1]-b[:,-1])
        gear=((np.nan_to_num(a[:,:4]-b[:,:4])>1e-7)|(a[:,4:8]>b[:,4:8])|(np.isfinite(b[:,:4])&~np.isfinite(a[:,:4]))).any(1)
        geometry=(~old[ids].any(1)&cc.any(1))|((cc>old[ids]+60)&(cc>old[ids]*1.5)).any(1)
        q=m(flight,surface=False);com=q['system_com_m'];root=q['root_m']
        rms=float(100*np.sqrt(np.mean(np.sum((com-parabola(flight,com))**2,1))))
        acc=np.linalg.norm((root[4:]-2*root[2:-2]+root[:-4])/.02**2,axis=1)
        spine=float(delta_angle(q['body_local_rotation'][:,2]));score=.09*np.percentile(acc,98)+.4*spine+6*rms
        ok=not (gear|geometry).any() and df.min()>=-.018 and df.mean()>=-.0007
        log('local Lutz repair',label=label,gear=times[gear].tolist(),mesh=times[geometry].tolist(),
            com_cm=rms,spine_deg=spine,root_p95=float(np.percentile(acc,95)),root_max=float(acc.max()),iou=float(df.mean()))
        if ok:bank.append((score,x.copy(),shift.copy(),cc,label))
        return gear,geometry
    def ease(distance,width):
        s=np.clip(distance/width,0,1);return s*s*(3-2*s)
    for frac in ((1.,) if hand else (0.,.65,1.)):
        g=frac*ease(abs(times-117.54)-.01,.08)
        control=mid.copy();control[ids]+=g[:,None]*(full[ids]-mid[ids])
        shift=half+g[:,None]*(offset-half)
        # Dedicated boot/forearm checks identified two boundary exposures.
        # Blend the full solution on either side through the existing launch
        # and exit poses, retaining the repaired core of the turn.
        for width in ((.055,) if hand else (.045,.095)):
            guard=ease(abs(times-117.18)-.022,width)*ease(abs(times-117.86)-.022,width)
            x=u.copy();x[ids]+=guard[:,None]*(control[ids]-u[ids]);s=shift*guard[:,None]
            if hand:
                # The raw spine repair puts the right hand through the trunk
                # during the compact turn. Rotate the arm about its shoulder.
                # Solve for clearance against the posed hand mesh while the
                # independently supported spine and pelvis retain their path.
                mount.set_anatomy(x,bones);mount.set_pelvis_offset(rel,s)
                q=m(times,surface=False);j=q['native22_m'];r=q['body_local_rotation']
                g=[q['root_rotation']]
                for joint in range(1,22):g.append(g[m.ref.body.parents[joint]]@r[:,joint-1])
                hand_pos=q['native55_m'][:,40:55].mean(1)
                axis=hand_pos-j[:,17];trunk=j[:,9]
                up=j[:,12]-j[:,6];up/=np.linalg.norm(up,axis=1,keepdims=True)
                outward=hand_pos-trunk;outward-=up*(outward*up).sum(1,keepdims=True)
                outward/=np.linalg.norm(outward,axis=1,keepdims=True).clip(.001)
                rot=np.cross(axis,outward)/np.sum(axis**2,1,keepdims=True).clip(.005)
                rot=(g[14].transpose(0,2,1)@rot[...,None])[...,0]
                kernel=1-ease(abs(times-117.60)-.047,.10)
                small=np.flatnonzero((times>=117.5)&(times<=117.70))
                options=[]
                pairs=np.load(OUT/'baseline_scan.npz')['pairs']
                target=np.flatnonzero((pairs==[0,10]).all(1))[0]
                for reach in (.025,.045,.065,.085,.115):
                    for flex in (0.,.12,-.12):
                        xp=x.copy();xp[ids,24:27]+=reach*kernel[:,None]*rot
                        xp[ids,27]+=flex*kernel
                        mount.set_anatomy(xp,bones)
                        q=m(times[small],surface=True)
                        v=np.concatenate([q['body_vertices_m'],q['shoe_lower_m'][:,0],q['shoe_upper_m'][:,0],
                                      q['shoe_lower_m'][:,1],q['shoe_upper_m'][:,1]],1)
                        h=surface.scan(v)[0];ref=old[ids[small]]
                        faults=((h>ref+60)&(h>ref*1.5)).sum()+(~ref.any(1)&h.any(1)).sum()
                        options.append((5000*faults+h[:,target].sum()+.4*np.clip(h-ref,0,None).sum()+100*reach,xp))
                for rank,(_,xp) in enumerate(sorted(options,key=lambda v:v[0])[:5]):
                    test(xp,s,f'right hand clearance {rank}')
                continue
            for loop in range(3):
                gear,geometry=test(x,s,f'{frac}/{width}/{loop}')
                if not (gear|geometry).any():break
                # Residual footwear error can be corrected by reducing the
                # pelvis displacement alone; keep the torso time course.
                if gear.any():
                    dg=np.min(abs(times[:,None]-times[gear]),axis=1)
                    w=ease(dg-.02,.045)
                    s*=w[:,None]
                if geometry.any():
                    dg=np.min(abs(times[:,None]-times[geometry]),axis=1);w=ease(dg-.021,.05)
                    x[ids]=u[ids]+w[:,None]*(x[ids]-u[ids]);s*=w[:,None]
    if not bank:raise RuntimeError('No local Lutz refinement preserved source and surface fit')
    _,x,shift,cc,label=min(bank,key=lambda v:v[0])
    np.savez_compressed(OUT/('hand_lutz.npz' if hand else 'polished_lutz.npz'),controls=x,bones=bones,pelvis_seconds=rel,
                        pelvis_offset_m=shift,ids=ids,counts=cc)
    log('selected local Lutz',choice=label)


def combine(hand=False):
    folder=OUT/'whole_programme';dest=OUT/('skater_replay' if hand else 'programme_replay')
    with np.load(folder/'candidate.npz') as z:x=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones']
    with np.load(OUT/'whole_programme_scan.npz') as z:scan=dict(z)
    with np.load(OUT/('hand_lutz.npz' if hand else 'polished_lutz.npz')) as z:
        ids=z['ids'];x[ids]=z['controls'][ids];scan['counts'][ids]=z['counts']
        pelvis={k:z[k] for k in ('pelvis_seconds','pelvis_offset_m')}
    save(x,bones,dest,pelvis)
    scan['model']=digest(dest/'candidate.npz')
    np.savez_compressed(OUT/(dest.name+'_scan.npz'),**scan)


if __name__=='__main__':
    import sys
    if '--hand' in sys.argv:local_refine(True);combine(True)
    elif '--local' in sys.argv:local_refine()
    elif '--combine' in sys.argv:combine()
    else:polish()
