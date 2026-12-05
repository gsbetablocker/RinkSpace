"""Refit named arm roles through a photographed turn without changing the skates."""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices


def read_arm_markings(path):
    spec=json.loads(path.read_text(encoding='utf8'))
    if 'previous_file' in spec:
        prior=path.with_name(spec['previous_file'])
        if _sha256(prior)!=spec['previous_sha256']:raise ValueError('Different original arm readings')
        base=json.loads(prior.read_text(encoding='utf8'))
        if 'previous_file' in base or base['time_base']!=spec['time_base'] or base['source_sha256']!=spec['source_sha256']:
            raise ValueError('Incompatible native arm timeline')
        spec['windows']=base['windows']+spec['windows']
    return spec


def fit(reg,out,path,reads,version,*,witness_paths=(),previous_reads=None,reference_motion=None,refit_last=False,
        preserve_source_track=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    spec=read_arm_markings(reads)
    doc,clock,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    if str(p['source_sha256'])!=spec['source_sha256'] or spec['source_sha256']!=doc['source']['sha256']:
        raise ValueError('Different footage for arm identities')
    np.testing.assert_array_equal(clock,p['pts']);np.testing.assert_array_equal(p['time_base'],spec['time_base'])
    def T(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')
    result=p['local_quaternion'].copy();size=cam.info['metres_per_scene_unit']
    witnesses=[]
    for other in witness_paths:
        model=ProgrammeMotion(other)
        np.testing.assert_array_equal(model.packet['pts'],clock)
        np.testing.assert_array_equal(model.packet['source_sha256'],p['source_sha256'])
        with np.load(other.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(other):raise ValueError('Mismatched skin witnesses')
            witnesses.append((model,dict(z)))
    windows=spec['windows']
    if refit_last:
        if previous_reads is not None or str(p['arm_turn_reads_sha256'])!=_sha256(reads):
            raise ValueError('Cannot refit an unregistered arm interval')
        windows=windows[-1:]
    if previous_reads is not None:
        prior=read_arm_markings(previous_reads)
        if (spec.get('previous_sha256')!=_sha256(previous_reads) or str(p['arm_turn_reads_sha256'])!=_sha256(previous_reads)
                or prior['source_sha256']!=spec['source_sha256'] or windows[:len(prior['windows'])]!=prior['windows']):
            raise ValueError('Different prior native arm readings')
        windows=windows[len(prior['windows']):]
    for hold in windows:
        lo,hi=hold['range'];ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ii];n=len(t)
        if not np.all(cam.shot_ids[ii]==hold['shot']):raise ValueError('Arm interval crosses a camera cut')
        with np.load(path.with_suffix('')/(hold['shot']+'.npz')) as z:
            at=np.searchsorted(z['pts'],clock[ii]);np.testing.assert_array_equal(z['pts'][at],clock[ii])
            old_uv=z['joint55_uv'][at]
        state=fn(t);j=state['joints'];rs=state['rotations'];i0=int(np.argmin(abs(t-hold['guide'])))
        for side in hold['sides']:
            s=int(side=='right');bones=[16+s,18+s];wrist=20+s;collar=13+s
            chain=[18+s,wrist];base=quat_matrices(p['local_quaternion'][ii][:,bones])
            strength=ease(np.minimum(t-t[0],t[-1]-t)/.11)
            if 'measured_interval' in hold:
                start,end=hold['measured_interval']
                strength*=ease((t-start+.042)/.042)*ease((end+.042-t)/.042)
            mix=strength*hold.get('guide_weight',0.)
            rv=Rotation.from_matrix((base.transpose(0,1,3,2)@base[i0]).reshape(-1,3,3)).as_rotvec().reshape(n,2,3)
            seed=T(base@Rotation.from_rotvec((rv*mix[:,None,None]).reshape(-1,3)).as_matrix().reshape(n,2,3,3))
            parent=T(rs[:,collar]);origin=T(j[:,bones[0]]);upper=T(p['rest'][bones[1]]-p['rest'][bones[0]])
            lower=T(p['rest'][wrist]-p['rest'][bones[1]])
            uv0=T(old_uv[:,chain]);world=T(j[:,chain]);_,jac=cam.with_jacobian(j[:,chain]/size,ii);J=T(jac/size)
            row=T(cam.readout_times(ii))[:,None]*(uv0[:,:,1]/1079.-.5).clamp(-.5,.5)
            obs=[(np.searchsorted(clock[ii],v['pts']),chain.index(v['joint']),v) for v in hold['observations']
                 if v['role']=='fit' and v['joint'] in chain]
            if not obs:raise ValueError('No photographed arm poses')
            # Interpolate only between nearby *fitting* readings of the same
            # named joint. A held-out mark never contributes to these targets.
            dense=[]
            for k in range(2):
                knots=[(i,v) for i,b,v in obs if b==k]
                if len(knots)<2:continue
                knots.sort(key=lambda iv:iv[0]);idx,markers=zip(*knots)
                values=np.array([v['uv'] for v in markers])
                if preserve_source_track:values-=old_uv[list(idx),chain[k]]
                uv_curve=PchipInterpolator(t[list(idx)],values)
                for (a,va),(b,vb) in zip(knots,knots[1:]):
                    if t[b]-t[a]>.121:continue
                    for i in range(a+1,b):
                        measured=uv_curve(t[i])+(old_uv[i,chain[k]] if preserve_source_track else 0.)
                        dense.append((i,k,dict(uv=measured,sigma_px=1.4*max(va['sigma_px'],vb['sigma_px']),
                                            occluded_radius_px=max(va.get('occluded_radius_px',0),vb.get('occluded_radius_px',0)))))
            obs.extend(dense)
            oi,oj,marks=zip(*obs);target=T([r['uv'] for r in marks]);sigma=T([r['sigma_px'] for r in marks])
            radius=T([r.get('occluded_radius_px',0) for r in marks]);gain=T(strength)[:,None,None]
            referenced=hold.get('verified_arm_sha256')
            if referenced:
                if reference_motion is None or _sha256(reference_motion)!=referenced:
                    raise ValueError('Different reference for the photographed arm track')
                with np.load(reference_motion.with_suffix('')/(hold['shot']+'.npz')) as z:
                    np.testing.assert_array_equal(clock[ii],z['pts'][at])
                    if str(z['source_sha256'])!=spec['source_sha256']:raise ValueError('Different arm reference footage')
                    kept=T(z['joint55_uv'][at][:,chain])
            ctrl=torch.nn.Parameter(torch.zeros((n,2,3),device='cuda'))
            active_collar=bool(hold.get('shoulder_girdle'))
            controls=[ctrl]
            if active_collar:
                collar_ctrl=torch.nn.Parameter(torch.zeros((n,3),device='cuda'))
                controls.append(collar_ctrl)
                collar_base=T(quat_matrices(p['local_quaternion'][ii,collar]))
                collar_parent=T(rs[:,p['parents'][collar]])
                collar_origin=T(j[:,collar]);socket_offset=T(p['rest'][bones[0]]-p['rest'][collar])
                socket_marks=[v for v in hold['observations'] if v['joint']==bones[0] and v['role']=='fit']
                socket_idx=np.searchsorted(clock[ii],[v['pts'] for v in socket_marks])
                np.testing.assert_array_equal(clock[ii][socket_idx],[v['pts'] for v in socket_marks])
                socket_target=T([v['uv'] for v in socket_marks])
                socket_sigma=T([v['sigma_px'] for v in socket_marks])
                _,socket_jac=cam.with_jacobian(j[:,bones[:1]]/size,ii)
                socket_jac=T(socket_jac[:,0]/size);socket_uv=T(old_uv[:,bones[0]])
                socket_time=T(cam.readout_times(ii))*(socket_uv[:,1]/1079.-.5).clamp(-.5,.5)
            opt=torch.optim.Adam(controls,lr=.038)
            barriers=[]
            for ref,z in witnesses:
                parents=p['parents']
                member=np.full(len(parents),-1,int)
                for child in range(len(parents)):
                    if child in bones:member[child]=bones.index(child)
                    elif parents[child]>=0:member[child]=member[parents[child]]
                rows=np.where((z['frames']>=ii[0])&(z['frames']<=ii[-1])&(z['gap']<-.012)
                              &(member[z['joint']]>=0).any(axis=1))[0]
                if not len(rows):continue
                fi=z['frames'][rows]-ii[0];state0=ref(t)
                rr=state0['rotations'];jj=state0['joints'];bn=z['joint'][rows]
                points=jj[fi[:,None],bn]+(rr[fi[:,None],bn]@z['offset'][rows,:,:,None]).squeeze(-1)
                normal=(rr[fi,bn[:,1]]@z['normal'][rows,:,None]).squeeze(-1)
                link=member[bn];anchors=np.asarray(bones)[np.maximum(link,0)]
                offset=(rr[fi[:,None],anchors].swapaxes(-1,-2)@(points-jj[fi[:,None],anchors])[:,:,:,None]).squeeze(-1)
                barriers.append((fi,np.maximum(link,0),T(link>=0).bool(),T(points),T(offset),T(normal)))
            def pose():
                local=seed@axis_angle_to_matrix(gain*ctrl)
                socket,axis=origin,parent
                if active_collar:
                    axis=collar_parent@collar_base@axis_angle_to_matrix(gain[:,0]*collar_ctrl)
                    socket=collar_origin+axis@socket_offset
                shoulder=axis@local[:,0];elbow=shoulder@local[:,1];e=socket+(shoulder@upper)
                xyz=torch.stack((e,e+(elbow@lower)),dim=1)
                shift=xyz-world
                delta=shift+torch.gradient(shift,spacing=(float(np.median(np.diff(t))),),dim=0)[0]*row[:,:,None]
                return local,uv0+(J@delta[:,:,:,None]).squeeze(-1),xyz,torch.stack((shoulder,elbow),1),socket
            guide_xyz=T((rs[i0,collar].T@(j[i0,chain]-j[i0,bones[0]]).T).T)
            for epoch in range(325):
                loc,uv,xyz,rotations,socket=pose();err=(uv[list(oi),list(oj)]-target).norm(dim=1)
                residual=torch.relu(err-radius)/sigma
                loss=6.0*(torch.sqrt(1+residual.square())-1).mean()+.35*residual.amax()
                if preserve_source_track:
                    drift=uv-uv0
                    loss+=.8*(drift/6.).square().mean()+1.5*(torch.diff(drift,dim=0)/2.).square().mean()
                if referenced:
                    # The raised elbow is nearly fixed in the picture while the
                    # athlete turns under it. Recover that observed motion after
                    # changing the pelvis and the socket carrying the shoulder.
                    drift=uv-kept
                    loss+=2.2*(drift/3.5).square().mean()
                    loss+=2.8*(torch.diff(drift,dim=0)/1.8).square().mean()
                if active_collar:
                    dx=socket-origin
                    dx=dx+torch.gradient(dx,spacing=(float(np.median(np.diff(t))),),dim=0)[0]*socket_time[:,None]
                    projected=socket_uv+(socket_jac@dx[:,:,None]).squeeze(-1)
                    loss+=1.8*((projected[socket_idx]-socket_target)/socket_sigma[:,None]).square().mean()
                    turn=gain[:,0]*collar_ctrl
                    loss+=.6*(turn/.53).square().mean()+.7*(torch.diff(turn,n=2,dim=0)/.052).square().mean()
                anchors=torch.stack((socket,xyz[:,0]),1)
                for fi,links,active,points,offset,normal in barriers:
                    mapped=anchors[fi[:,None],links]+(rotations[fi[:,None],links]@offset[:,:,:,None]).squeeze(-1)
                    pair=torch.where(active[:,:,None],mapped,points)
                    gap=((pair[:,0]-pair[:,1])*normal).sum(1)
                    depth=torch.relu(-.013-gap)/.018
                    loss+=1.4*depth.square().mean()+.45*depth.amax().square()
                rot_step=loc[:-1].transpose(-1,-2)@loc[1:]
                loss+=.42*torch.diff(rot_step,dim=0).square().sum((-2,-1)).mean()/.078**2
                loss+=.21*(rot_step-torch.eye(3,device='cuda')).square().sum((-2,-1)).mean()/.22**2
                loss+=.20*((loc-seed)/.49).square().mean()
                # Retain the depth of the anchored arm on its own side and the
                # softly inferred bent-arm pose when the hand disappears.
                relative=(parent.transpose(1,2)[:,None]@(xyz-origin[:,None])[:,:,:,None]).squeeze(-1)
                loss+=hold.get('guide_weight',0.)*.38*(gain*(relative-guide_xyz)/.12).square().mean()
                opt.zero_grad();loss.backward();opt.step()
                if epoch in (180,245,288):opt.param_groups[0]['lr']*=.45
            rot=pose()[0].detach().cpu().numpy();q=make_quat(rot);old=result[np.ix_(ii,bones)]
            result[np.ix_(ii,bones)]=np.where((old*q).sum(2,keepdims=True)<0,-q,q)
            if active_collar:
                new=make_quat((collar_base@axis_angle_to_matrix(gain[:,0]*collar_ctrl)).detach().cpu().numpy())
                old=result[ii,collar]
                result[ii,collar]=np.where((old*new).sum(1,keepdims=True)<0,-new,new)
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result,arm_turn_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'native_arm_identities',parameter_sha256=_sha256(dest),reference=_sha256(path),reads=_sha256(reads))
    return dest


def fit_torso(reg,out,path,arm_reads,shoulder_reads,version):
    """Fit both arms together with the chest that carries them around the spin."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .rebuild_exposure_body import moving_projection
    arm=json.loads(arm_reads.read_text(encoding='utf8'));body=json.loads(shoulder_reads.read_text(encoding='utf8'))
    doc,clock,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    for spec in [arm,body]:
        if str(p['source_sha256'])!=spec['source_sha256'] or doc['source']['sha256']!=spec['source_sha256']:
            raise ValueError('Different footage for the shoulder trajectory')
        np.testing.assert_array_equal(p['time_base'],spec['time_base'])
    np.testing.assert_array_equal(p['pts'],clock)
    def T(v):return torch.as_tensor(np.asarray(v),dtype=torch.float32,device='cuda')
    movable=[3,6,9,12,13,14,15,16,17,18,19]
    report_nodes=[16,17,18,19,20,21,55]
    parents=p['parents'];result=p['local_quaternion'].copy();scale=cam.info['metres_per_scene_unit']
    def markers(state):
        joints=state['joints']
        head=.5*joints[:,15]+.25*(joints[:,23]+joints[:,24])
        return np.concatenate((joints[:,16:22],head[:,None]),1)
    for span in body['windows']:
        lo,hi=span['range'];ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ii];n=len(ii)
        arms=next(w for w in arm['windows'] if w['range'][0]<=lo+.001 and hi<=w['range'][1]+.001)
        if not np.all(cam.shot_ids[ii]==arms['shot']):raise ValueError('Source shoulder fit crosses a cut')
        state=fn(t);j=state['joints'];r=state['rotations'];base=quat_matrices(p['local_quaternion'][ii]);native=markers(state)
        tau=cam.readout_times(ii);near=(markers(fn(t-.5*tau)),native,markers(fn(t+.5*tau)))
        uv0=T(moving_projection(cam,np.stack(near,1)/scale,ii)['uv'])
        _,jac=cam.with_jacobian(native/scale,ii);J=T(jac/scale)
        scan=T(tau)[:,None]*(uv0[:,:,1]/1079.-.5).clamp(-.5,.5)
        obs=[];readings=span['observations']+arms['observations']
        for k,b in enumerate(report_nodes):
            group=sorted((v for v in readings if v['joint']==b and v['role']=='fit'),key=lambda x:x['pts'])
            if len(group)<2:continue
            ix=np.searchsorted(clock[ii],[v['pts'] for v in group]);np.testing.assert_array_equal(clock[ii][ix],[v['pts'] for v in group])
            curve=PchipInterpolator(t[ix],[v['uv'] for v in group])
            sigma=np.array([v.get('sigma_px',6) for v in group])
            rad=np.array([v.get('occluded_radius_px',v.get('radius_px',0)) for v in group])
            for z,(a,b2) in enumerate(zip(ix,ix[1:])):
                for row in range(a,b2 if t[b2]-t[a]<.13 else a+1):
                    obs.append((row,k,curve(t[row]),sigma[z] if a==row else 1.5*max(sigma[z:z+2]),
                                rad[z] if a==row else max(rad[z:z+2])))
            obs.append((ix[-1],k,group[-1]['uv'],sigma[-1],rad[-1]))
        oi,oj,target,sigma,radius=zip(*obs);target,sigma,radius=map(T,(target,sigma,radius))
        gain=ease(np.minimum(t-lo,hi-t)/.125);near_guide=np.argmin(abs(t-arms['guide']))
        # Seed from the same athlete immediately before/after the troublesome
        # turn. The pelvis keeps the independently fitted skating phase.
        old=base[:,movable];ref=old[near_guide];delta=Rotation.from_matrix((old.transpose(0,1,3,2)@ref).reshape(-1,3,3)).as_rotvec().reshape(n,-1,3)
        seed=T(old@Rotation.from_rotvec((delta*gain[:,None,None]*.84).reshape(-1,3)).as_matrix().reshape(old.shape))
        ctrl=torch.nn.Parameter(torch.zeros((n,len(movable),3),device='cuda'));opt=torch.optim.Adam([ctrl],lr=.028)
        gain_t=T(gain)[:,None,None];rest=T(p['rest']);guide=T(ref);identity=torch.eye(3,device='cuda')
        fixed_j={k:T(j[:,k]) for k in (0,1,2)};fixed_r={k:T(r[:,k]) for k in (0,1,2)}
        fixed_local={k:T(base[:,k]) for k in [20,21,23,24]}
        def pose():
            local=seed@axis_angle_to_matrix(gain_t*ctrl);xyz=dict(fixed_j);axes=dict(fixed_r)
            for k in sorted(movable+list(fixed_local)):
                pr=int(parents[k]);xyz[k]=xyz[pr]+axes[pr]@(rest[k]-rest[pr])
                axes[k]=axes[pr]@(local[:,movable.index(k)] if k in movable else fixed_local[k])
            head=.5*xyz[15]+.25*(xyz[23]+xyz[24]);nodes=torch.stack([xyz[k] for k in report_nodes[:-1]]+[head],1)
            shift=nodes-T(native)
            shift=shift+torch.gradient(shift,spacing=(float(np.median(np.diff(t))),),dim=0)[0]*scan[:,:,None]
            return local,uv0+(J@shift[:,:,:,None]).squeeze(-1),xyz,head
        for epoch in range(390):
            local,uv,xyz,head=pose()
            residual=torch.relu((uv[list(oi),list(oj)]-target).norm(dim=1)-radius)/sigma
            loss=5.5*(torch.sqrt(1+residual.square())-1).mean()+.29*residual.amax()
            change=local[:-1].transpose(-1,-2)@local[1:]
            loss+=.62*torch.diff(change,dim=0).square().sum((-2,-1)).mean()/.075**2
            loss+=.28*(change-identity).square().sum((-2,-1)).mean()/.19**2
            loss+=.36*(gain_t[:,:,:,None]*(local[:,:7]-guide[:7])/.42).square().mean()
            loss+=.16*(gain_t[:,:,:,None]*(local[:,7:]-guide[7:])/.54).square().mean()
            chest=(xyz[9]+xyz[12])/2
            for s in (0,1):
                shoulder,elbow,wrist=(xyz[k+s] for k in (16,18,20))
                arm_points=torch.stack((.7*shoulder+.3*elbow,.5*(shoulder+elbow),elbow,.5*(elbow+wrist),wrist),1)
                for centre,rad in [(head,.155),(chest,.143)]:
                    overlap=torch.relu(rad-(arm_points-centre[:,None]).norm(dim=2))
                    loss+=.55*(overlap/.027).square().mean()+.18*(overlap.amax()/.027).square()
            opt.zero_grad();loss.backward();opt.step()
            if epoch in [200,295,350]:opt.param_groups[0]['lr']*=.42
        fitted=make_quat(pose()[0].detach().cpu().numpy())
        result[np.ix_(ii,movable)]=np.where((result[np.ix_(ii,movable)]*fitted).sum(2,keepdims=True)<0,-fitted,fitted)
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=result,shoulder_turn_reads_sha256=_sha256(shoulder_reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'spin_shoulder_axes',reference=_sha256(path),parameter_sha256=_sha256(dest),reads=_sha256(shoulder_reads))
    return dest


def review(reference,candidate,reads):
    from .programme_world_player import dump
    spec=read_arm_markings(reads)
    with np.load(candidate) as model:
        if str(model['arm_turn_reads_sha256'])!=_sha256(reads) or str(model['source_sha256'])!=spec['source_sha256']:
            raise ValueError('Wrong arm observations')
    results=[]
    for w in spec['windows']:
        obs=[dict(v) for v in w['observations'] if v['role']=='check' and 'occluded_radius_px' not in v]
        r=dict(range_s=w['range'],shot=w['shot'],observations=obs)
        for key,path in [('before',reference),('after',candidate)]:
            with np.load(path.with_suffix('')/(w['shot']+'.npz')) as z:
                if str(z['source_sha256'])!=spec['source_sha256']:raise ValueError('Wrong source exposure')
                ix=np.searchsorted(z['pts'],[v['pts'] for v in obs]);np.testing.assert_array_equal(z['pts'][ix],[v['pts'] for v in obs])
                err=np.linalg.norm(z['joint55_uv'][ix,[v['joint'] for v in obs]]-np.array([v['uv'] for v in obs]),axis=1)
                for row,value in zip(obs,err):row[key+'_px']=float(value)
            r[key]=dict(n=len(err),median_px=float(np.median(err)),max_px=float(err.max()))
        results.append(r)
    report=dict(source_sha256=spec['source_sha256'],parameter_sha256=_sha256(candidate),reference_sha256=_sha256(reference),
                reads_sha256=_sha256(reads),windows=results)
    dump(candidate.with_suffix('')/'source_arm_review.json',report)
    return report


def review_shoulders(reference,candidate,reads):
    from .programme_world_player import dump
    spec=json.loads(reads.read_text(encoding='utf8'))
    with np.load(candidate) as packet:
        if (str(packet['shoulder_turn_reads_sha256'])!=_sha256(reads) or
            str(packet['source_sha256'])!=spec['source_sha256']):
            raise ValueError('Different source or shoulder trace')
    results=[]
    for window in spec['windows']:
        held=[dict(v) for v in window['observations'] if v['role']=='check']
        for label,path in [('before',reference),('after',candidate)]:
            pending={v['pts'] for v in held}
            for f in sorted(path.with_suffix('').glob('s??.npz')):
                with np.load(f) as z:
                    pts=z['pts'];available=[v for v in held if pts[0]<=v['pts']<=pts[-1]]
                    if not available:continue
                    if str(z['source_sha256'])!=spec['source_sha256']:raise ValueError('Wrong shoulder footage')
                    joints=z['joint55_uv']
                    for v in available:
                        i=np.searchsorted(pts,v['pts'])
                        if pts[i]!=v['pts']:raise ValueError('Missing shoulder exposure')
                        pending.discard(v['pts']);b=v['joint']
                        uv=joints[i,b] if b!=55 else .5*joints[i,15]+.25*(joints[i,23]+joints[i,24])
                        v[label+'_px']=float(np.linalg.norm(uv-v['uv']))
            if pending:raise ValueError('Unverified shoulder exposure')
        results.append(dict(range_s=window['range'],checks=held))
    report=dict(parameter_sha256=_sha256(candidate),reference_sha256=_sha256(reference),
                source_sha256=spec['source_sha256'],reads_sha256=_sha256(reads),windows=results)
    dump(candidate.with_suffix('')/'source_shoulder_review.json',report)
    return report
