"""Clear trapped limbs using nearby verified native poses in athlete coordinates."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import quat_matrices, make_quat, evaluate_fk


def archive(path, pts):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        quat=z['local_quaternion']
    with np.load(path.with_suffix('')/'errors.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        joints=z['joints'];feet=z['gear'].reshape(len(pts),12,3)
    with np.load(path.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Unbound surface measurements')
        depth=np.zeros(len(pts));np.maximum.at(depth,z['frames'],-z['gap'])
    nodes=np.concatenate((joints[:,[4,5,7,8,15,16,17,18,19,20,21,27,42]],feet),axis=1)
    axes=quat_matrices(quat[:,0])
    local=np.einsum('nji,nkj->nki',axes,nodes-joints[:,:1])
    return dict(quat=quat,depth=depth,nodes=nodes,axes=axes,local=local)


def fit(reg,out,path,previous,version,threshold=.027,*,acceleration=False,after=None):
    _,pts,_,cam=calibration(reg)
    with np.load(path) as z:packet=dict(z)
    frames=[archive(source,pts) for source in [path,*previous]]
    current=frames[0];bad=np.flatnonzero(current['depth']>threshold)
    if after is not None:bad=bad[pts[bad]>=after]
    if not len(bad):return path
    touched=np.convolve(np.isin(np.arange(len(pts)),bad),np.ones(25),mode='same')>0
    rows=np.flatnonzero(touched);scale=cam.info['metres_per_scene_unit']
    _,jac=cam.with_jacobian(current['nodes'][rows]/scale,rows)
    projection=jac@current['axes'][rows,None]/scale
    # Penalise moving either a visible blade or a projected wrist, and keep
    # depth changes small when image-plane motion alone cannot constrain them.
    weights=np.r_[[1,1,2,2,1,1,1,1,1,2,2,.7,.7],np.full(12,1.7)]
    opts=[]; offsets=np.r_[0,np.arange(1,9),-np.arange(1,9)]
    for k,i in enumerate(rows):
        possible=[]
        for index,other in enumerate(frames):
            indices=i+offsets;indices=indices[(indices>=0)&(indices<len(pts))]
            indices=indices[(cam.shot_ids[indices]==cam.shot_ids[i])&(other['depth'][indices]<threshold)]
            for t in indices:
                diff=other['local'][t]-current['local'][i]
                pixel=(projection[k]@diff[:,:,None]).squeeze(-1)
                geom=np.linalg.norm(diff,axis=1);image=np.linalg.norm(pixel,axis=1)
                orient=2*np.arccos(np.abs(np.sum(current['quat'][i,1:]*other['quat'][t,1:],axis=1)).clip(0,1))
                cost=np.average((geom/.036)**2+(image/5.5)**2,weights=weights)
                cost+=.18*np.max((image/8.)**2)+.10*np.mean((orient/.13)**2)+.06*abs(t-i)
                proxy=np.concatenate((diff/.012,pixel/2.),axis=1)
                possible.append((cost,index,t,proxy))
        if not possible:raise ValueError(f'No verified neighbour for PTS {pts[i]}')
        opts.append(sorted(possible,key=lambda v:v[0])[:28])
    result=current['quat'].copy()
    groups=np.split(np.arange(len(rows)),np.flatnonzero(np.diff(rows)>1)+1)
    for group in groups:
        costs=np.asarray([v[0] for v in opts[group[0]]]);parents=[]
        if acceleration and len(group)>2:
            fg=[np.stack([v[3].ravel() for v in opts[r]]) for r in group]
            def speed(u,v):
                diff=np.square(u[:,None]-v[None,:])
                return 17*diff.mean(2)+2*diff.max(2)
            scores=costs[:,None]+speed(fg[0],fg[1])+[s[0] for s in opts[group[1]]]
            for k in range(2,len(group)):
                prev,mid,nxt=fg[k-2:k+1]
                diff=(prev[:,None,None,:]-2*mid[None,:,None,:]+nxt[None,None,:,:])**2
                turn=40*diff.mean(3)+4*diff.max(3)
                pathscore=scores[:,:,None]+turn
                parents.append(pathscore.argmin(0))
                scores=pathscore.min(0)+speed(mid,nxt)+[s[0] for s in opts[group[k]]]
            choices=list(np.unravel_index(scores.argmin(),scores.shape))[::-1]
            for pred in reversed(parents):choices.append(pred[choices[-1],choices[-2]])
            for row,choice in zip(group,reversed(choices)):
                _,k,t,_=opts[row][choice];result[rows[row],1:]=frames[k]['quat'][t,1:]
            continue
        for a,b in zip(group,group[1:]):
            prev=np.stack([v[3] for v in opts[a]])
            next_pose=np.stack([v[3] for v in opts[b]])
            speed=(prev[:,None]-next_pose[None,:])**2
            continuity=17*np.mean(speed,axis=(2,3))+2*np.max(speed,axis=(2,3))
            scores=costs[:,None]+continuity;parents.append(scores.argmin(0))
            costs=scores.min(0)+np.array([v[0] for v in opts[b]])
        choice=costs.argmin()
        for offset in range(len(group)-1,-1,-1):
            row=group[offset];i=rows[row];_,index,t,_=opts[row][choice]
            result[i,1:]=frames[index]['quat'][t,1:]
            if offset:choice=parents[offset-1][choice]
    # Every transition exposure is itself a measured clear pose. Extrapolating
    # rotation offsets across a neighbouring bent-knee frame can invert it.
    result=np.where((result*current['quat']).sum(2,keepdims=True)<0,-result,result)
    if np.any((result[1:]*result[:-1]).sum(-1)<0):result=make_quat(quat_matrices(result))
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'local_verified_clearance',path=str(dest),anchors=len(bad),active=len(rows),source=_sha256(path),sha256=_sha256(dest))
    return dest


def smooth_intervals(reg,out,path,previous,version,*,native_only=False,require_clear=False,after=None):
    """Use one coherent observed pose sequence per trapped limb and blend its ends."""
    _,pts,_,cam=calibration(reg);states=[archive(v,pts) for v in [path,*previous]];cur=states[0]
    with np.load(path) as z:packet=dict(z)
    with np.load(path.with_suffix('')/'surface_interior.npz') as z:
        contact,parts,gap=z['frames'],z['part'],z['gap']
    limit=.029 if native_only else .025
    bad=np.unique(contact[gap<-limit])
    if after is not None:bad=bad[pts[bad]>=after]
    groups=np.split(bad,np.flatnonzero(np.diff(bad)>(15 if require_clear else 25))+1)
    result=cur['quat'].copy();scale=cam.info['metres_per_scene_unit']
    branches={0:([3,6,9,12], [4,5,6]),1:([1,4,7,10],[0,2,*range(13,19)]),
              2:([2,5,8,11],[1,3,*range(19,25)]),5:([12,15],[4]),
              6:([13,16,18,20,*range(25,40)],[5,7,9,11]),
              7:([14,17,19,21,*range(40,55)],[6,8,10,12])}
    for a,b in [(3,1),(4,2),(8,6),(9,7),(10,1),(11,2),(12,1),(13,2)]:branches[a]=branches[b]
    selections=[]
    for core in groups:
        if not len(core):continue
        low,high=core[0],core[-1]
        rows=np.arange(max(0,low-12),min(len(pts),high+13))
        alpha=np.clip(np.minimum(rows-low+12,high+12-rows)/10,0,1)
        alpha=alpha**3*(10-15*alpha+6*alpha**2)
        loc=np.unique(parts[np.isin(contact,core)&(gap<-.023)])
        bones=np.unique(sum((branches[v][0] for v in loc),[]));nodes=np.unique(sum((branches[v][1] for v in loc),[]))
        if require_clear:
            lower={1,2,3,4,10,11,12,13};upper={0,5,6,7,8,9}
            use_lower=bool(set(loc)&lower);use_upper=bool(set(loc)&upper)
            bones=np.array([b for b in range(1,55) if (use_lower if b in (1,2,4,5,7,8,10,11) else use_upper)])
            nodes=np.arange(cur['nodes'].shape[1])
        _,jac=cam.with_jacobian(cur['nodes'][rows][:,nodes]/scale,rows)
        jac=jac@cur['axes'][rows,None]/scale
        best=None
        for k,other in enumerate(states[1:],1):
            if require_clear and other['depth'][rows[alpha>=.5]].max()>.027:continue
            for shift in ([0] if native_only else [0,1,-1,2,-2,4,-4]):
                frames=(rows+shift).clip(0,len(pts)-1)
                if np.any(cam.shot_ids[frames]!=cam.shot_ids[rows]):continue
                diff=other['local'][frames][:,nodes]-cur['local'][rows][:,nodes]
                du=(jac@diff[:,:,:,None]).squeeze(-1)*alpha[:,None,None]
                dist=np.linalg.norm(du,axis=2);world=diff*alpha[:,None,None]
                depth=other['depth'][frames]
                penalty=np.maximum(0,depth-.022)*alpha
                # A single choice over the interval preserves the cadence of
                # real turns and prevents frame-by-frame posture switching.
                score=np.mean(np.minimum(dist,90)**2)/11**2+.12*np.max(dist)**2/20**2
                score+=np.mean(world**2)/.027**2+.08*np.max(abs(world))**2/.05**2
                score+=.55*np.mean(np.diff(world,n=3,axis=0)**2)/.0035**2+.4*np.max(abs(np.diff(world,n=3,axis=0)))**2/.03**2
                score+=8000*np.mean((penalty/.020)**2)+150*(penalty.max()/.020)**2+.14*abs(shift)
                if native_only:
                    # Compare unshifted sequences through the whole action.
                    # Rapid changes of the added correction would recreate
                    # a skate impulse even when a particular pose is clear.
                    jerk=np.linalg.norm(np.diff(world,n=3,axis=0),axis=2)
                    score+=9*(np.maximum(0,jerk-.028).max()/.015)**2
                if best is None or score<best[0]:best=(score,k,frames,shift)
        if best is None:
            if require_clear:raise ValueError(f'No continuously clear native sequence at {pts[low]}')
            continue
        _,k,frames,sh=best
        src=Rotation.from_quat(cur['quat'][np.ix_(rows,bones)].reshape(-1,4))
        dst=Rotation.from_quat(states[k]['quat'][np.ix_(frames,bones)].reshape(-1,4))
        vec=(src.inv()*dst).as_rotvec().reshape(len(rows),len(bones),3)
        if require_clear and len(core)==1:
            # A single isolated contact needs a correction to that exposure.
            # Neighbouring fluctuations in the donor are unrelated to the
            # measured contact; carry the same local offset through the taper.
            vec=np.broadcast_to(vec[np.searchsorted(rows,low)],vec.shape)
        result[np.ix_(rows,bones)]=(src*Rotation.from_rotvec((vec*alpha[:,None,None]).reshape(-1,3))).as_quat().reshape(len(rows),len(bones),4)
        selections.append([int(pts[low]),int(pts[high]),previous[k-1].stem,sh,bones.tolist()])
    dest=path.parent/(version+'.npz')
    if native_only:
        result=np.where(np.sum(result*cur['quat'],axis=2,keepdims=True)<0,-result,result)
        if np.any((result[1:]*result[:-1]).sum(-1)<0):result=make_quat(quat_matrices(result))
    else:result=make_quat(quat_matrices(result))
    write_packet(dest,**dict(packet,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'continuous_clear_pose_intervals',source=_sha256(path),sections=selections,path=str(dest),sha256=_sha256(dest))
    return dest


def fair_corrections(out,path,reference,version):
    """Keep slow clearance changes; bound new material impulses in the rotating body frame."""
    with np.load(path) as z:packet=dict(z)
    with np.load(reference) as z:
        np.testing.assert_array_equal(z['pts'],packet['pts']);prior=z['local_quaternion']
        np.testing.assert_allclose(z['pelvis_world_m'],packet['pelvis_world_m'])
    cur=packet['local_quaternion'];changed=np.flatnonzero(np.min(np.abs((cur*prior).sum(2)),axis=1)<1-1e-10)
    if not len(changed):return path
    root=packet['pelvis_world_m'];mount=packet['mount_local_m'];result=cur.copy()
    groups=np.split(changed,np.flatnonzero(np.diff(changed)>30)+1);applied=[]
    for group in groups:
        rows=np.arange(max(0,group[0]-12),min(len(cur),group[-1]+13))
        old=Rotation.from_quat(prior[rows].reshape(-1,4));now=Rotation.from_quat(cur[rows].reshape(-1,4))
        relative=make_quat((old.inv()*now).as_matrix().reshape(len(rows),55,3,3))
        axes=quat_matrices(prior[rows,0]).transpose(0,2,1)
        def material(mat):
            j,_,g,_=evaluate_fk(root[rows],mat,packet,mount)
            return np.concatenate((g[:,:,3:].reshape(len(rows),6,3),j[:,[4,5,7,8,15,16,17,18,19,20,21]]),1)
        original=material(quat_matrices(prior[rows]))
        for width in [0.,1.25,1.8,2.4,3.,4.,5.3]:
            q=gaussian_filter1d(relative,width,axis=0,mode='nearest') if width else relative
            q=q/np.linalg.norm(q,axis=2,keepdims=True).clip(.1)
            rotation=old*Rotation.from_quat(q.reshape(-1,4))
            diff=material(rotation.as_matrix().reshape(len(rows),55,3,3))-original
            offset=(axes[:,None]@diff[:,:,:,None]).squeeze(-1)
            third=np.linalg.norm(np.diff(offset,n=3,axis=0),axis=2)
            second=np.linalg.norm(np.diff(offset,n=2,axis=0),axis=2)
            if (third[:,:6].max()<.013 and third[:,6:].max()<.019 and
                    second[:,:6].max()<.027 and second[:,6:].max()<.035):break
        result[rows]=rotation.as_quat().reshape(len(rows),55,4)
        applied.append([int(packet['pts'][group[0]]),int(packet['pts'][group[-1]]),width])
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=make_quat(quat_matrices(result))))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'temporal_clearance_corrections',source=_sha256(path),sections=applied,path=str(dest),sha256=_sha256(dest))
    return dest


def anchored_clearance(reg,out,path,previous,version,threshold=.027):
    """Interpolate local rotation corrections between measured, clear native poses."""
    from scipy.interpolate import PchipInterpolator

    _,pts,_,camera=calibration(reg)
    with np.load(path) as data:packet=dict(data)
    states=[archive(item,pts) for item in [path,*previous]]
    current=states[0]
    bad=np.flatnonzero(current['depth']>threshold)
    if not len(bad):return path
    result=current['quat'].copy()
    root_scale=camera.info['metres_per_scene_unit']
    _,jac=camera.with_jacobian(current['nodes'][bad]/root_scale,bad)
    jac=jac@current['axes'][bad,None]/root_scale
    candidates={}
    for row,i in enumerate(bad):
        options=[]
        for k,state in enumerate(states):
            for dt in range(-7,8):
                t=i+dt
                if not 0<=t<len(pts) or camera.shot_ids[t]!=camera.shot_ids[i]:continue
                if state['depth'][t]>threshold-.002:continue
                local=state['local'][t]-current['local'][i]
                pixel=(jac[row]@local[:,:,None]).squeeze(-1)
                xyz=np.linalg.norm(local,axis=1);uv=np.linalg.norm(pixel,axis=1)
                score=np.mean((uv/4.5)**2+(xyz/.025)**2)+.15*(uv.max()/8)**2+.09*abs(dt)
                changes=np.column_stack((local/.015,pixel/3.0))
                options.append((score,k,t,changes))
        if not options:raise ValueError(f'No clearance guide at PTS {pts[i]}')
        candidates[i]=sorted(options,key=lambda v:v[0])[:40]
    groups=np.split(bad,np.flatnonzero((np.diff(bad)>24)|(camera.shot_ids[bad[1:]]!=camera.shot_ids[bad[:-1]]))+1)
    used=[]
    for group in groups:
        first,last=group[[0,-1]]
        lo=max(0,first-10);hi=min(len(pts)-1,last+10)
        while camera.shot_ids[lo]!=camera.shot_ids[first]:lo+=1
        while camera.shot_ids[hi]!=camera.shot_ids[last]:hi-=1
        costs=np.array([v[0] for v in candidates[first]]);parents=[]
        for a,b in zip(group,group[1:]):
            prev=np.stack([v[3] for v in candidates[a]])
            nxt=np.stack([v[3] for v in candidates[b]])
            diff=np.square((prev[:,None]-nxt[None,:])/(b-a))
            jump=75*diff.mean((2,3))+8*diff.max((2,3))
            scores=costs[:,None]+jump
            parents.append(scores.argmin(0));costs=scores.min(0)+[v[0] for v in candidates[b]]
        sel=int(costs.argmin());wanted=[]
        for n in range(len(group)-1,-1,-1):
            i=group[n];_,k,t,_=candidates[i][sel]
            q0=Rotation.from_quat(current['quat'][i,1:])
            q1=Rotation.from_quat(states[k]['quat'][t,1:])
            wanted.append((q0.inv()*q1).as_rotvec())
            if n:sel=parents[n-1][sel]
        wanted=wanted[::-1];knots=list(group);zero=np.zeros_like(wanted[0])
        # Keep offsets flat as they meet the unmodified stream. Componentwise
        # monotone cubics also bound the excursion between two tight holds.
        if lo<first:
            knots=[lo-1,lo]+knots;wanted=[zero,zero]+wanted
        if hi>last:
            knots.extend([hi,hi+1]);wanted.extend([zero,zero])
        rows=np.arange(lo,hi+1)
        adjust=PchipInterpolator(knots,wanted)(rows) if len(knots)>1 else np.asarray(wanted)
        old=Rotation.from_quat(current['quat'][rows,1:].reshape(-1,4))
        updated=(old*Rotation.from_rotvec(adjust.reshape(-1,3))).as_quat().reshape(len(rows),54,4)
        result[rows,1:]=np.where(np.sum(updated*result[rows,1:],axis=2,keepdims=True)<0,-updated,updated)
        used.append([int(pts[first]),int(pts[last]),len(group)])
    if np.any((result[:-1]*result[1:]).sum(-1)<0):result=make_quat(quat_matrices(result))
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'anchored_surface_clearance',path=str(dest),sections=used,source=_sha256(path),sha256=_sha256(dest))
    return dest
