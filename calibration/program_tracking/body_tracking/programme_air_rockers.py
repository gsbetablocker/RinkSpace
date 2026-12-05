"""Infer the two rigid boot orientations through foreshortened jump exposures."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_air_legs import observations,ordered_targets,polygon_normals,next_exposure_regions
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,make_quat


def refine_exposure_turns(fn,cam,scale,ii,rows,sides,seed,source):
    """Fit rolling-exposure image evidence and both foot rotations on the same clock."""
    import torch
    from pytorch3d.transforms import axis_angle_to_quaternion,quaternion_raw_multiply,quaternion_to_matrix,axis_angle_to_matrix
    from .rebuild_exposure_body import moving_projection
    def T(value):return torch.as_tensor(value,device='cuda',dtype=torch.float32)
    t=fn.times[ii];n=len(t);pts=fn.packet['pts'][ii]
    dt=np.diff(t).mean();tau=cam.readout_times(ii)
    times=t[:,None]+.5*tau[:,None]*np.array([-1.,0.,1.])
    sample=fn(times.ravel());mount=T(fn.packet['mount_local_m'])
    shin=T(sample['rotations'][:,4:6].reshape(n,3,2,3,3))
    ankle=T(sample['joints'][:,7:9].reshape(n,3,2,3))
    hips=T(sample['joints'][:,1:3].reshape(n,3,2,3))
    gear=sample['skates'].reshape(n,3,12,3)
    old=T(gear.reshape(n,3,2,6,3))
    proj=moving_projection(cam,gear/scale,ii,jacobian=True)
    uv0=T(proj['uv'].reshape(n,2,6,2))
    jac=T(proj['pixel_jac_nodes'].reshape(n,2,6,2,3,3)/scale)
    # Two exterior frames on each side supply the exact Hermite derivatives.
    padded=ii[0]-2+np.arange(n+4);clock=fn.times[padded]
    left=np.searchsorted(clock,times,side='right')-1
    w=(times-clock[left])/dt
    basis=[T(x)[:,:,None,None] for x in (2*w**3-3*w*w+1,w**3-2*w*w+w,-2*w**3+3*w*w,w**3-w*w)]
    local=fn.packet['local_quaternion'][padded,7:9][:,:,[3,0,1,2]]
    raw=T(local);start=T(seed[:,:,[3,0,1,2]])
    gate=T(ease(np.minimum(t-t[0],t[-1]-t)/.045))[:,None,None]
    state=fn(t)['rotations'];parent=T(state[:,0,None].transpose(0,1,3,2)@state[:,4:6])
    # Both near-vertical shins rotate through this view. Seed the boot below the
    # leg through the takeoff instead of preserving a spurious broadside flip.
    joint_seed=np.broadcast_to(Rotation.from_rotvec([.70,0.,0.]).as_quat(),(n,2,4))
    neutral=T(joint_seed[:,:,[3,0,1,2]])
    neutral=torch.where((neutral*start).sum(-1,keepdim=True)<0,-neutral,neutral)
    start=torch.nn.functional.normalize((1-.86*gate)*start+.86*gate*neutral,dim=-1)
    idx=torch.as_tensor(left,device='cuda')
    hip_control=torch.nn.Parameter(torch.zeros((n,2,3),device='cuda'))
    def pose(control):
        q=quaternion_raw_multiply(start,axis_angle_to_quaternion(control*gate))
        q=torch.where((q*raw[2:-2]).sum(-1,keepdim=True)<0,-q,q)
        full=torch.cat((raw[:2],q,raw[-2:]))
        # The source motion stores a sign-continuous representative for each quaternion.
        signs=torch.where((full[1:]*full[:-1]).sum(-1,keepdim=True)<0,-1.,1.).cumprod(0)
        full=torch.cat((full[:1],full[1:]*signs))
        tangent=torch.gradient(full,dim=0)[0]
        tangent=tangent-full*(full*tangent).sum(-1,keepdim=True)
        val=basis[0]*full[idx]+basis[1]*tangent[idx]+basis[2]*full[idx+1]+basis[3]*tangent[idx+1]
        rot=shin@quaternion_to_matrix(val)
        swing=.12*hip_control.tanh()*gate
        swing_pad=torch.nn.functional.pad(swing,(0,0,0,0,2,2))
        swing_vel=torch.gradient(swing_pad,dim=0)[0]
        rv=basis[0]*swing_pad[idx]+basis[1]*swing_vel[idx]+basis[2]*swing_pad[idx+1]+basis[3]*swing_vel[idx+1]
        move=((axis_angle_to_matrix(rv)-torch.eye(3,device='cuda'))@(ankle-hips)[...,None]).squeeze(-1)
        world=(ankle+move)[:,:,:,None]+torch.einsum('ntfij,fkj->ntfki',rot,mount)
        uv=uv0+torch.einsum('nfkptj,ntfkj->nfkp',jac,world-old)
        return q,uv,parent@quaternion_to_matrix(q),swing,move[:,1]
    regions=[];material={};arcs=[];centres=[]
    def region(i,feet,poly,tolerance,weight):
        a,b=polygon_normals(poly)
        for side in feet:regions.append((int(i),side,a,b,tolerance,weight))
    for row in rows:
        i=np.searchsorted(pts,row['pts'])
        if i in sides:centres.append((i,sides[i]))
        for k,poly in enumerate(row.get('lower_foot_regions',[])):
            feet=[0,1] if len(row['lower_foot_regions'])==1 else [int(np.argmin(np.linalg.norm(sides[i]-row['feet'][k],axis=1)))]
            material[i,k]=feet;region(i,feet,poly,2.,1.)
        arcs.extend((i,point) for line in row.get('visible_steel',[]) for point in line)
    measured={i for i,_ in material}
    for h,i,k,_,poly in next_exposure_regions(source,pts,rows):
        if h not in measured:region(h,material[i,k],poly,7.,.25)
    max_edges=max(len(r[2]) for r in regions)
    def padded_edges(v):return np.pad(v,((0,max_edges-len(v)),(0,0)),mode='edge')
    ri,side,anchors,normals,tol,weight=zip(*regions)
    a=T(np.stack([padded_edges(v) for v in anchors]));normal=T(np.stack([padded_edges(v) for v in normals]))
    target=T(np.array([v for i,v in centres]));ci=[i for i,v in centres]
    ai=[i for i,v in arcs];points=T(np.array([v for i,v in arcs]))
    def objective(control):
        q,uv,rel,swing,move=pose(control);rail=uv[:,:,3:]
        signed=((rail[list(ri),list(side),:,None]-a[:,None])*normal[:,None]).sum(-1)
        overflow=torch.relu(signed.amax((1,2))-T(tol))
        wt=T(weight)
        loss=(wt*(overflow/3.).square()).mean()+.35*(wt*(overflow/3.5).square()).amax()
        # Penalise the measured horizontal reach even when an inaccurate boot
        # centre allows both opposite ends to overrun soft polygon corners.
        span=rail[list(ri),list(side),:,0].amax(1)-rail[list(ri),list(side),:,0].amin(1)
        wide=torch.relu(span-a[:,:,0].amax(1)+a[:,:,0].amin(1)-T(tol))
        loss+=.28*(wt*(wide/3.5).square()).amax()
        centre=.12*uv[:,:,0]+.44*(uv[:,:,1]+uv[:,:,2])
        loss+=.60*((centre[ci]-target)/9.).square().mean()
        if ai:
            seg=rail[ai,:,1:]-rail[ai,:,:-1];vec=points[:,None,None]-rail[ai,:,:-1]
            frac=((vec*seg).sum(-1)/seg.square().sum(-1).clamp_min(.05)).clamp(0,1)
            err=(vec-frac[...,None]*seg).square().sum(-1).amin((1,2))
            loss+=1.8*(torch.sqrt(1+err/4.5**2)-1).mean()
        delta=rel[:-1].transpose(-1,-2)@rel[1:]
        speed=(delta-torch.eye(3,device='cuda')).square().sum((-2,-1))
        loss+=.55*speed.mean()/.25**2+1.4*(torch.relu(speed-.26)/.21).square().mean()
        loss+=1.5*(torch.relu(speed.amax()-.32)/.19).square()
        loss+=.52*torch.diff(delta,dim=0).square().sum((-2,-1)).mean()/.18**2
        loss+=.22*torch.relu(.65-q[:,:,0].abs()).square().mean()/.12**2
        loss+=.015*control.square().mean()
        loss+=.65*(move/.025).square().mean()+1.5*(torch.diff(move,n=2,dim=0)/.0028).square().mean()
        return loss
    seeds=[start,raw[2:-2]]
    # A short imaged chord can face either depth direction. Follow a single
    # winding on each restart and select it with source and temporal costs.
    mid=n//2
    rays=cam.midpoint['centre'][ii[mid]]*scale-sample['joints'][3*mid+1,7:9]
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    up=state[mid,4:6,:,1]
    for left_sign,right_sign in ((1,1),(-1,-1),(1,-1),(-1,1)):
        front=rays*np.array([left_sign,right_sign])[:,None]
        lateral=np.cross(up,front);lateral/=np.linalg.norm(lateral,axis=1,keepdims=True)
        ankle_world=np.stack((lateral,np.cross(front,lateral),front),axis=-1)
        anchored=state[:,0,None]@state[mid,0].T@ankle_world
        local_anchor=state[:,4:6].transpose(0,1,3,2)@anchored
        quat=T(make_quat(local_anchor)[:,:,[3,0,1,2]])
        quat=torch.where((quat*raw[2:-2]).sum(-1,keepdim=True)<0,-quat,quat)
        seeds.append(torch.nn.functional.normalize((1-gate)*raw[2:-2]+gate*quat,dim=-1))
    best=np.inf
    for start in seeds:
        with torch.no_grad():hip_control.zero_()
        control=torch.nn.Parameter(torch.zeros((n,2,3),device='cuda'))
        opt=torch.optim.Adam([control,hip_control],lr=.047)
        for epoch in range(245):
            loss=objective(control);opt.zero_grad();loss.backward();opt.step()
            if epoch in (145,195,225):opt.param_groups[0]['lr']*=.42
        with torch.no_grad():
            score=objective(control).item()
            if score<best:
                best=score;q,_,_,swing,_=pose(control)
                chosen=(q.cpu().numpy()[:,:,[1,2,3,0]],swing.cpu().numpy())
    return chosen


def fit(reg,out,path,reads,version):
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    spec=json.loads(reads.read_text(encoding='utf8'));result=p['local_quaternion'].copy()
    if spec['source_sha256']!=doc['source']['sha256'] or spec['time_base']!=p['time_base'].tolist():
        raise ValueError('Wrong clock for jump skate orientation')
    for section in spec['windows']:
        source=reads.with_name(section['readings'])
        if _sha256(source)!=section['sha256']:raise ValueError('Changed jump material readings')
        notes=observations(source);lo,hi=section['range']
        ii=np.flatnonzero((fn.times>=lo)&(fn.times<=hi));t=fn.times[ii];n=len(t)
        if not np.all(cam.shot_ids[ii]==notes['shot']):raise ValueError('Skate turn crosses cameras')
        native=pts[ii];scale=cam.info['metres_per_scene_unit']
        s=fn(t);r=s['rotations'];gear=s['skates'];mount=p['mount_local_m']
        with np.load(path.with_suffix('')/(notes['shot']+'.npz')) as z:
            i=np.searchsorted(z['pts'],native);np.testing.assert_array_equal(native,z['pts'][i])
            projected=z['skate6_uv'][i]
        centre=.12*projected[:,:,0]+.44*(projected[:,:,1]+projected[:,:,2])
        all_rows=[v for v in notes['rows'] if native[0]<=v['pts']<=native[-1]]
        rows=[v for v in all_rows if v['role']=='fit' or v['pts'] in section['direct_corrections']]
        ci,assigned=ordered_targets(rows,'feet','foot_ids',centre,native,p['time_base'])
        sides={k:uv for k,uv in zip(ci,assigned)}
        # Rotate from a smoothed pelvis-relative orientation through alternative
        # yaw/pitch attitudes. Foreshortening is highly nonlinear near an end view.
        euler=np.array(np.meshgrid(np.arange(-96,97,16),np.arange(-60,61,15),
                                  [-18.,0.,18.],indexing='ij')).reshape(3,-1).T
        rotations=Rotation.from_euler('yxz',euler,degrees=True).as_matrix()
        gate=ease(np.minimum(t-t[0],t[-1]-t)/.07)
        for side in (0,1):
            joint=7+side
            raw=r[:,0].transpose(0,2,1)@r[:,joint]
            pad=make_quat(raw);smooth=gaussian_filter1d(pad,1.85,axis=0,mode='nearest')
            seed=Rotation.from_quat(smooth).as_matrix()
            guess=seed[:,None]@rotations[None]
            # Include the exact incoming motion at every exposure and at both joins.
            guess=np.concatenate((raw[:,None],guess),axis=1);count=guess.shape[1]
            actual=r[:,0,None]@guess
            xyz=s['joints'][:,joint,None,None]+np.einsum('nbij,kj->nbki',actual,mount[side])
            uv=cam.project(xyz.reshape(n,count*6,3)/scale,ii).reshape(n,count,6,2)
            # The base rolling-shutter projection includes the photographed
            # readout time. Keep that offset for candidate image scoring.
            uv+=projected[:,side,None]-uv[:,:1]
            ankle=r[:,4+side,None].transpose(0,1,3,2)@actual
            angle=np.arccos(((np.trace(ankle,axis1=2,axis2=3)-1)/2).clip(-1,1))
            cost=1.3*(np.maximum(angle-1.2,0)/.26)**2
            oldangle=np.arccos(((np.sum(raw[:,None]*guess,axis=(2,3))-1)/2).clip(-1,1))
            cost+=.38*(oldangle/.45)**2+(1-gate[:,None])*35*oldangle**2
            c=.12*uv[:,:,0]+.44*(uv[:,:,1]+uv[:,:,2])
            envelopes=[]
            for row in rows:
                i=np.searchsorted(native,row['pts'])
                if i in sides:cost[i]+=((c[i]-sides[i][side])**2).sum(1)/11.**2
                polys=row.get('lower_foot_regions',[])
                if not polys:continue
                if len(polys)==1:poly=polys[0]
                else:
                    match=np.argmin(np.linalg.norm(np.array(row['feet'])-sides[i][side],axis=1))
                    poly=polys[match]
                start,normal=polygon_normals(poly)
                signed=((uv[i,:,3:,None]-start)*normal).sum(-1).max(-1)
                cost[i]+=2.3*(np.maximum(signed-2,0)**2).max(1)/3.5**2
                if len(polys)==2:
                    reach=np.ptp(uv[i,:,3:],axis=1);width=np.ptp(poly,axis=0)
                    cost[i]+=2*(np.maximum(reach-width-1,0)**2).sum(1)/3.5**2
                    envelopes.append((i,np.min(poly,axis=0),np.max(poly,axis=0)))
            # A loose image band between measured exposures prevents moving
            # a broadside excursion by one frame. Use only adjacent fits of
            # the same foot; leave long occlusions to the rotation continuity.
            for (i,a,b),(h,c0,d) in zip(envelopes,envelopes[1:]):
                if h-i>5:continue
                for m in range(i,h+1):
                    u=(m-i)/(h-i);low=(1-u)*a+u*c0;high=(1-u)*b+u*d
                    margin=2+3*np.sin(np.pi*u)
                    rail=uv[m,:,3:];under=np.maximum(low-margin-rail.min(1),0)
                    over=np.maximum(rail.max(1)-high-margin,0)
                    cost[m]+=2*((under**2+over**2).sum(1))/4.**2
            qs=Rotation.from_matrix(guess.reshape(-1,3,3)).as_quat().reshape(n,count,4)
            value=np.full(count,np.inf);value[0]=cost[0,0];back=[]
            for i in range(1,n):
                dist=2*np.arccos(abs(qs[i-1]@qs[i].T).clip(0,1))
                step=(dist/.22)**2+2*(np.maximum(dist-.38,0)/.14)**2
                choices=value[:,None]+step;back.append(choices.argmin(0));value=cost[i]+choices.min(0)
            route=[0]
            for ix in reversed(back):route.append(ix[route[-1]])
            solution=make_quat(guess[np.arange(n),route[::-1]])
            solution=gaussian_filter1d(solution,.63,axis=0,mode='nearest')
            chosen=Rotation.from_quat(solution).as_matrix()
            delta=Rotation.from_matrix(raw.transpose(0,2,1)@chosen).as_rotvec()
            chosen=raw@Rotation.from_rotvec(gate[:,None]*delta).as_matrix()
            local=r[:,4+side].transpose(0,2,1)@r[:,0]@chosen
            q=make_quat(local);base=result[ii,joint]
            result[ii,joint]=np.where((q*base).sum(1,keepdims=True)<0,-q,q)
        q,swing=refine_exposure_turns(fn,cam,scale,ii,rows,sides,result[ii,7:9],doc['source']['path'])
        turn=Rotation.from_rotvec(swing.reshape(-1,3)).as_matrix().reshape(n,2,3,3)
        pelvis=r[:,0,None];shin=r[:,4:6]
        hip=pelvis.transpose(0,1,3,2)@turn@r[:,1:3]
        ankle=(turn@shin).transpose(0,1,3,2)@shin@Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(n,2,3,3)
        result[ii,1:3]=make_quat(hip);result[ii,7:9]=make_quat(ankle)
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    direct=np.unique([i for w in spec['windows'] for i in w['direct_corrections']]).astype(np.int64)
    write_packet(dest,**dict(p,local_quaternion=result,air_rocker_reads_sha256=_sha256(reads),
                             air_rocker_direct_pts=direct))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'paired_airborne_rockers',reference=_sha256(path),observations=_sha256(reads),path=str(dest),sha256=_sha256(dest))
    return dest


def review(reference,candidate,reads):
    from .programme_world_player import dump
    spec=json.loads(reads.read_text(encoding='utf8'))
    old=ProgrammeMotion(reference);new=ProgrammeMotion(candidate)
    if (str(new.packet['air_rocker_reads_sha256'])!=_sha256(reads)
            or str(new.packet['source_sha256'])!=spec['source_sha256']):
        raise ValueError('Different film or skate orientation observations')
    windows=[]
    for window in spec['windows']:
        src=reads.with_name(window['readings'])
        if _sha256(src)!=window['sha256']:raise ValueError('Different source boot material')
        notes=observations(src);lo,hi=window['range'];rows=notes['rows']
        result=dict(range_s=[lo,hi],shot=notes['shot'],direct_pts=window['direct_corrections'])
        for key,fn,path in [('before',old,reference),('after',new,candidate)]:
            native=fn.packet['pts'][(fn.times>=lo)&(fn.times<=hi)]
            times=native*fn.packet['time_base'][0]/fn.packet['time_base'][1]
            rot=fn(times)['rotations'];rel=rot[:,0,None].transpose(0,1,3,2)@rot[:,7:9]
            change=rel[:-1].transpose(0,1,3,2)@rel[1:]
            step=Rotation.from_matrix(change.reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
            with np.load(path.with_suffix('')/(notes['shot']+'.npz')) as view:
                if str(view['source_sha256'])!=spec['source_sha256']:raise ValueError('Different camera exposure')
                ix=np.searchsorted(view['pts'],native);np.testing.assert_array_equal(view['pts'][ix],native)
                rail=view['skate6_uv'][ix,:,3:]
            held=[];samples=[]
            for row in rows:
                if not native[0]<=row['pts']<=native[-1] or not row.get('lower_foot_regions'):continue
                i=np.searchsorted(native,row['pts']);errors=[]
                for poly in row['lower_foot_regions']:
                    a,b=polygon_normals(poly)
                    errors.append(np.maximum(0,((rail[i,:,:,None]-a)*b).sum(-1).max(axis=(1,2))))
                if len(errors)==1:e=np.max(errors)
                elif 'foot_ids' in row:e=max(errors[k][int(v=='right')] for k,v in enumerate(row['foot_ids']))
                else:e=min(max(errors[0][s],errors[1][1-s]) for s in (0,1))
                check=row['role']=='check' and row['pts'] not in window['direct_corrections']
                samples.append(dict(pts=row['pts'],held_out=check,excess_px=float(e),horizontal_span_px=np.ptp(rail[i,:,:,0],axis=1).tolist()))
                if check:held.append(float(e))
            result[key]=dict(max_step_deg=np.degrees(np.linalg.norm(step,axis=2).max(0)).tolist(),
                             max_step_change_deg=np.degrees(np.linalg.norm(np.diff(step,axis=0),axis=2).max(0)).tolist(),
                             held_exposures=len(held),held_median_px=float(np.median(held)),held_max_px=max(held),samples=samples)
        windows.append(result)
    result=dict(parameter_sha256=_sha256(candidate),reference_sha256=_sha256(reference),
                source_sha256=spec['source_sha256'],reads_sha256=_sha256(reads),windows=windows)
    dump(candidate.with_suffix('')/'air_rocker_review.json',result)
    return result
