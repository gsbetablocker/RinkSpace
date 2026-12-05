"""Fit a source-clock horizontal mass trajectory across support and airborne intervals."""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, diags, eye, kron, vstack
from scipy.sparse.linalg import spsolve

from .action_clip_input import _sha256
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def support_path(t,observed,projection,start_velocity,end_velocity,*,position_sigma_m=.065,glides=None):
    """Fit the supported motion, joining the measured flight velocities at both ends."""
    n=len(t)
    dt=np.diff(t)
    if n<4 or not np.allclose(dt,dt[0]):
        raise ValueError('Support fit requires at least four uniform exposures')
    step=dt[0]
    weight=projection.transpose(0,2,1)@projection/4.5**2+np.eye(2)/position_sigma_m**2
    index=np.arange(n)[:,None,None]*2
    row=np.broadcast_to(index+np.arange(2)[None,:,None],weight.shape).ravel()
    col=np.broadcast_to(index+np.arange(2)[None,None,:],weight.shape).ravel()
    accuracy=coo_matrix((weight.ravel(),(row,col)),shape=(2*n,2*n)).tocsr()
    data_rhs=accuracy@observed.ravel()
    if glides is not None:
        normal,velocity,strength=glides
        use=np.flatnonzero(strength>0)
        if len(use):
            index=2*use[:,None]+np.arange(2)[None,:]
            cols=np.concatenate((index,index+2),axis=1)
            scaled=normal[use]*strength[use,None]/.12
            coefficients=np.concatenate((-scaled,scaled),axis=1)/step
            rows=np.broadcast_to(np.arange(len(use))[:,None],cols.shape)
            directed=coo_matrix((coefficients.ravel(),(rows.ravel(),cols.ravel())),shape=(len(use),2*n)).tocsr()
            accuracy=accuracy+directed.T@directed
            data_rhs+=directed.T@(velocity[use]*strength[use]/.12)
    second=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')/step**2
    # The two endpoint rows include the prescribed velocity of the adjoining
    # interval. Thus a velocity change can be distributed over the support.
    edge=coo_matrix(([-2.,2.,2.,-2.],([0,0,1,1],[0,1,n-2,n-1])),shape=(2,n)).tocsr()/step**2
    operators=[second]
    targets=np.zeros((n-2,2))
    if start_velocity is not None:
        operators.insert(0,edge[:1])
        targets=np.vstack((2*start_velocity/step,targets))
    if end_velocity is not None:
        operators.append(edge[1:])
        targets=np.vstack((targets,-2*end_velocity/step))
    acceleration=kron(vstack(operators),eye(2),format='csr')
    change=kron(diags([-1.,1.],[0,1],shape=(len(targets)-1,len(targets))),eye(2),format='csr')
    jerk=change@acceleration/step
    accuracy=accuracy+jerk.T@jerk/85.**2
    data_rhs+=jerk.T@(change@targets.ravel()/step)/85.**2
    fixed=np.r_[0,1,2*n-2,2*n-1]
    free=np.arange(2,2*n-2)
    pos=observed.copy()
    for _ in range(4):
        a=(acceleration@pos.ravel()).reshape(targets.shape)-targets
        # Smooth pressure transients, with extra weight on isolated large impulses.
        gain=np.maximum(1.,np.linalg.norm(a,axis=1)/14.).clip(1.,12.)/7.**2
        normal=acceleration.T@diags(np.repeat(gain,2))
        matrix=(accuracy+normal@acceleration).tocsr()
        rhs=data_rhs+normal@targets.ravel()
        pos.ravel()[free]=spsolve(matrix[free][:,free],rhs[free]-matrix[free][:,fixed]@observed.ravel()[fixed])
    bounds=tuple((1,v) if v is not None else (2,np.zeros(2)) for v in (start_velocity,end_velocity))
    spline=CubicSpline(t,pos,bc_type=bounds)
    return pos,spline(t,1)


def fit(reg,out,path,flights,knees,version,*,glides=None,extra=None):
    from .programme_height_support import filmed_flights
    record,pts,_,camera=calibration(reg)
    model=ProgrammeMotion(path)
    packet=model.packet
    if 'mass_plane_position_m' in packet:
        raise ValueError('Supply the original photographed trajectory for a horizontal refit')
    jump=json.loads(flights.read_text(encoding='utf8'))
    opening=json.loads(knees.read_text(encoding='utf8'))
    np.testing.assert_array_equal(pts,packet['pts'])
    for doc in (jump,opening):
        if doc['source_sha256']!=str(packet['source_sha256']) or doc['source_sha256']!=record['source']['sha256']:
            raise ValueError('Different film in horizontal mass fit')
    if 'stationary_right_until_s' in opening:
        opening_end=opening['stationary_right_until_s']
        opening_key='stationary_knee_reads_sha256'
    else:
        opening_end=opening['stationary_until']
        opening_key='opening_stance_source_sha256'
    if (str(packet['camera_sha256'])!=record['camera']['sha256'] or _sha256(flights)!=str(packet['ballistic_reads_sha256'])
            or _sha256(knees)!=str(packet.get(opening_key))):
        raise ValueError('Different camera, knee contact or airborne sequence')
    t=model.times
    position,velocity=model.com_position_velocity(t)
    scale=camera.info['metres_per_scene_unit']
    _,J=camera.with_jacobian(position[:,None,:]/scale,np.arange(len(t)))
    J=J[:,0,:,:2]/scale
    original=position[:,:2].copy()
    fitted=original.copy()
    speed=velocity[:,:2].copy()
    normals=np.zeros((len(t)-1,2))
    transverse=np.zeros(len(normals))
    strength=np.zeros_like(transverse)
    if glides is not None:
        if _sha256(glides)!=str(packet['glide_source_sha256']):
            raise ValueError('Horizontal fit requires the photographed single-edge sequence')
        reads=json.loads(glides.read_text(encoding='utf8'))['samples']
        mid=(t[:-1]+t[1:])*.5
        for shot,foot in {(r['shot'],r['foot']) for r in reads}:
            ids=sorted(np.searchsorted(pts,r['pts']) for r in reads if (r['shot'],r['foot'])==(shot,foot))
            for group in np.split(ids,np.flatnonzero(np.diff(t[ids])>.4)+1):
                a,b=t[group[[0,-1]]]
                ix=np.flatnonzero((mid>a-.10)&(mid<b+.10)&(camera.shot_ids[:-1]==shot))
                s=int(foot=='right')
                state,_,_,velocity=model.velocities(mid[ix])
                rail=state['skates'][:,s,3:]
                height=rail[:,:,2]
                station=np.exp(-(height-height.min(1,keepdims=True))/.016)
                station/=station.sum(1,keepdims=True)
                chord=rail[:,-1,:2]-rail[:,0,:2]
                normal=np.column_stack((-chord[:,1],chord[:,0]))/np.linalg.norm(chord,axis=1,keepdims=True).clip(1e-6)
                material=(station[:,:,None]*velocity[:,s,3:,:2]).sum(1)
                mass_velocity=model.com_position_velocity(mid[ix])[1][:,:2]
                normals[ix]=normal
                transverse[ix]=((mass_velocity-material)*normal).sum(1)
                strength[ix]=np.clip(np.minimum((mid[ix]-a+.10)/.10,(b+.10-mid[ix])/.10),0.,1.)
    def edge_terms(lo,hi):
        return normals[lo:hi],transverse[lo:hi],strength[lo:hi]
    def frame(s):
        i=int(np.argmin(abs(t-s)))
        if abs(t[i]-s)>1e-7:
            raise ValueError('The mass-phase boundary must be a native exposure')
        return i
    left=frame(opening_end)
    # The directly observed stationary support has a tighter horizontal
    # position prior than the skating phases.
    opening=slice(0,left+1)
    final_rate=np.polyfit(t[left-2:left+3]-t[left],original[left-2:left+3],1)[0]
    fitted[opening],speed[opening]=support_path(t[opening],original[opening],J[opening],None,final_rate,
                                                position_sigma_m=.002)
    for event in sorted(filmed_flights(flights,extra,packet),key=lambda e:e['off'][1]):
        lo,hi=frame(event['off'][1]),frame(event['on'][0])
        if not left<lo<hi:
            raise ValueError('Overlapping filmed support and airborne phases')
        direction=(original[hi]-original[lo])/(t[hi]-t[lo])
        support=slice(left,lo+1)
        fitted[support],speed[support]=support_path(t[support],original[support],J[support],speed[left],direction,
                                                    glides=edge_terms(left,lo))
        flight=slice(lo,hi+1)
        fitted[flight]=original[lo]+(t[flight,None]-t[lo])*direction
        speed[flight]=direction
        left=hi
    last=slice(left,None)
    fitted[last],speed[last]=support_path(t[last],original[last],J[last],speed[left],None,glides=edge_terms(left,len(t)-1))
    root=packet['pelvis_world_m'].copy()
    root[:,:2]+=fitted-original
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(packet,pelvis_world_m=root,mass_plane_position_m=fitted,
                             mass_plane_velocity_m_s=speed,mass_plane_reference_sha256=_sha256(path),
                             **({'mass_plane_extra_flight_sha256':_sha256(extra)} if extra is not None else {})))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'horizontal_mass_in_the_frozen_rink',path=str(dest),reference=_sha256(path),
        max_native_translation_m=float(np.linalg.norm(fitted-original,axis=1).max()))
    return dest


def smooth_runner_travel(times,travel,rail,height,*,position_sigma_m=.022):
    """Adjust ankle travel along a rotating runner while retaining its lateral velocity."""
    from .programme_held_pose import ease
    n=len(times);dt=np.diff(times)
    direction=rail[1:]+rail[:-1]
    normal=np.column_stack((-direction[:,1],direction[:,0]))
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-9)
    contact=ease((.045-.5*(height[1:]+height[:-1]))/.035)
    interval=np.arange(n-1)
    station=(2*interval[:,None]+np.arange(2)).ravel()
    rate=(normal*(contact/(.11*dt))[:,None]).ravel()
    lateral=coo_matrix((np.r_[-rate,rate],
                        (np.tile(np.repeat(interval,2),2),np.r_[station,station+2])),shape=(n-1,2*n)).tocsr()
    # Penalize changes of velocity on transitions onto or off the ice too.
    span=.5*(dt[1:]+dt[:-1])
    curvature=diags((1/(dt[:-1]*span),-(1/dt[:-1]+1/dt[1:])/span,1/(dt[1:]*span)),
                    (0,1,2),shape=(n-2,n))
    smooth=kron(curvature,eye(2),format='csr')/18.
    precision=np.repeat(np.broadcast_to(np.asarray(position_sigma_m)**-2.,(n,)),2)
    system=diags(precision)+lateral.T@lateral+smooth.T@smooth
    return spsolve(system.tocsc(),travel.ravel()*precision).reshape(n,2)


def retain_runner_contacts(reg,out,reference,path,plants,version,*,lean_on_runner=False,clearance_trial=None,
                           travel_guide=None,clearance_base=None,flight_reads=None,unresolved_trial=None):
    """Fit leg rotations to the photographed runners while following the continuous mass curve."""
    from scipy.interpolate import CubicHermiteSpline
    from scipy.spatial.transform import Rotation
    from .programme_held_pose import ease
    from .programme_mass_height import build, synchronize_native_root
    from .programme_world_ik import planted_leg, swing, unit
    from .programme_world_motion import quat_matrices, with_local_quaternions
    from .programme_world_player import equipment

    rec,pts,_,_=calibration(reg)
    m=ProgrammeMotion(reference);plan=ProgrammeMotion(path)
    p=m.packet;target=plan.packet
    if str(target['mass_plane_reference_sha256'])!=_sha256(reference):
        raise ValueError('The mass curve and the supported pose must have the same parent')
    support=json.loads(plants.read_text(encoding='utf8'))
    if not (support['source_sha256']==rec['source']['sha256']==str(p['source_sha256'])
            and str(p['camera_sha256'])==rec['camera']['sha256']):
        raise ValueError('Wrong original or camera for the supported pose')
    np.testing.assert_array_equal(pts,p['pts'])
    np.testing.assert_array_equal(support['time_base'],p['time_base'])
    for key in ('local_quaternion','rest','mount_local_m','mass_fraction','pts'):
        np.testing.assert_array_equal(p[key],target[key])
    t=m.times;step=np.gcd.reduce(np.diff(pts))//4
    if step<=0 or np.any(np.diff(pts)%(4*step)):
        raise ValueError('The skating pose requires a quarter-exposure material clock')
    clock=np.arange(pts[0],pts[-1]+step,step)
    times=clock*float(p['time_base'][0])/p['time_base'][1]
    native=np.searchsorted(clock,pts)
    np.testing.assert_array_equal(clock[native],pts)
    grounded=np.ones(len(times))
    if flight_reads is not None:
        from .programme_height_support import filmed_flights
        if _sha256(flight_reads)!=str(target['mass_height_flight_reads_sha256']):
            raise ValueError('Runner release and mass fit require identical flight observations')
        extra=reg.with_name(str(target['mass_height_extra_flight_file'])) if 'mass_height_extra_flight_file' in target else None
        for event in filmed_flights(flight_reads,extra,target):
            a,b=event['off'];c,d=event['on']
            grounded*=1-ease((times-a)/(b-a))*ease((d-times)/(d-c))
    release=np.zeros(len(times))
    closure=np.zeros(len(times));neighbourhood=np.zeros(len(times))
    if clearance_trial is not None:
        # Where pinning both horizontal coordinates drove two body surfaces
        # together, allow the runner to travel on the ice. Keep its height
        # and filmed orientation. Taper over neighbouring exposures so a
        # change in contact weighting cannot introduce a jump in the pose.
        depths=[]
        baseline=reference if clearance_base is None else clearance_base
        for model_path in (baseline,clearance_trial):
            if clearance_base is not None:
                with np.load(model_path) as earlier:
                    for key in ('source_sha256','camera_sha256','pts','time_base','rest','betas','mount_local_m'):
                        np.testing.assert_array_equal(earlier[key],p[key])
            with np.load(model_path.with_suffix('')/'surface_interior.npz') as check:
                if str(check['parameter_sha256'])!=_sha256(model_path):
                    raise ValueError('Surface observations must belong to their actual pose')
                depth=np.zeros(len(pts))
                np.maximum.at(depth,check['frames'],-check['gap'])
                depths.append(depth)
        with np.load(clearance_trial) as trial:
            if str(trial['mass_plane_reference_sha256'])!=_sha256(baseline):
                raise ValueError('Surface comparison requires the trial and its own photographed parent')
            if clearance_base is None and str(trial['mass_runner_plan_sha256'])!=_sha256(path):
                raise ValueError('Clearance and planted runner fits must use the same mass plan')
        gain=ease((depths[1]-.020)/.008)*ease((depths[1]-depths[0]-.001)/.005)
        if unresolved_trial is not None:
            with np.load(unresolved_trial) as earlier:
                for key in ('source_sha256','camera_sha256','pts','time_base','rest','betas','mount_local_m'):
                    np.testing.assert_array_equal(earlier[key],p[key])
            with np.load(unresolved_trial.with_suffix('')/'surface_interior.npz') as check:
                if str(check['parameter_sha256'])!=_sha256(unresolved_trial):
                    raise ValueError('Unresolved surface observations belong to a different pose')
                depth=np.zeros(len(pts))
                np.maximum.at(depth,check['frames'],-check['gap'])
            gain=np.maximum(gain,ease((depth-.027)/.006))
        for i in np.flatnonzero(gain):
            first,last=np.searchsorted(times,[t[i]-.16,t[i]+.16])
            w=gain[i]*ease((.16-abs(times[first:last]-t[i]))/.10)
            release[first:last]=np.maximum(release[first:last],w)
            sl=slice(*np.searchsorted(times,[t[i]-.32,t[i]+.32]))
            distance=abs(times[sl]-t[i])
            closure[sl]=np.maximum(closure[sl],gain[i]*ease((.065-distance)/.045))
            neighbourhood[sl]=np.maximum(neighbourhood[sl],ease((.32-distance)/.14))
    horizontal=CubicHermiteSpline(t,target['mass_plane_position_m'],target['mass_plane_velocity_m_s'])
    rest=p['rest'];legs=np.array([1,2,4,5,7,8])
    soles=np.concatenate((equipment(p)[:,:14],p['mount_local_m'][:,3:]),axis=1)
    if travel_guide is not None:
        guide=ProgrammeMotion(travel_guide)
        if (str(guide.packet['mass_runner_plan_sha256'])!=_sha256(path) or clearance_trial is None
                or str(guide.packet['mass_runner_clearance_trial_sha256'])!=_sha256(clearance_trial)
                or (clearance_base is not None and str(guide.packet.get('mass_runner_clearance_base_sha256'))!=_sha256(clearance_base))
                or (unresolved_trial is not None and str(guide.packet.get('mass_runner_unresolved_sha256'))!=_sha256(unresolved_trial))):
            raise ValueError('Runner travel requires the same mass, pose and clearance observations')
        travel=[];axes=[];heights=[]
        for first in range(0,len(times),256):
            tt=times[first:first+256];source=m(tt);proposed=guide(tt)
            travel.extend((proposed['joints'][:,[7,8]]-source['joints'][:,[7,8]])[:,:,:2])
            steel=source['skates'][:,:,3:]
            axes.extend(steel[:,:,-1,:2]-steel[:,:,0,:2]);heights.extend(steel[:,:,:,2].min(2))
        travel,axes,heights=map(np.asarray,(travel,axes,heights))
        sigma=.022*(1-closure)+.0035*closure
        guided=np.stack([smooth_runner_travel(times,travel[:,s],axes[:,s],heights[:,s],position_sigma_m=sigma)
                         for s in (0,1)],1)
        guided*=neighbourhood[:,None,None]
    bones=np.r_[0,legs] if lean_on_runner else legs
    mass=np.bincount(p['mass_ids'],p['mass_fraction'],minlength=len(rest))
    offset=np.zeros_like(rest)
    np.add.at(offset,p['mass_ids'],p['mass_fraction'][:,None]*p['mass_offsets'])
    deltas=np.empty((len(times),len(bones),4));shifts=np.empty((len(times),3))
    worst_error=0.;worst_ice=0.
    for first in range(0,len(times),384):
        sl=slice(first,min(first+384,len(times)));tt=times[sl]
        state=m(tt);raw=m.rot(tt);local=quat_matrices(raw);j=state['joints'];rot=state['rotations']
        height=state['skates'][:,:,3:,2].min(2)
        locked=ease((.082-height)/.065)
        for event in support['spins']:
            for hold in event['ground']:
                lo,hi=hold['range'];s=int(hold['side']=='right')
                gain=ease((tt-lo+.06)/.06)*ease((hi+.06-tt)/.06)
                locked[:,s]=np.maximum(locked[:,s],gain)
        locked*=grounded[sl,None]
        dz=plan.xyz.height(tt)-state['com'][:,2] if 'mass_height_flight_reads_sha256' in target else np.zeros(len(tt))
        target_com=np.column_stack((horizontal(tt),state['com'][:,2]+dz))
        pivot_shift=np.zeros((len(tt),3));ankle_shift=np.zeros((len(tt),2,3));equipment_mass=np.zeros_like(pivot_shift)
        desired=target_com-state['com'];orientation=rot[:,[7,8]]
        original_floor=j[:,[7,8],2]+np.einsum('nsj,svj->nsv',orientation[:,:,2],soles).min(2)
        if lean_on_runner:
            pivot=(j[:,[7,8]]*locked[:,:,None]).sum(1)/np.maximum(locked.sum(1,keepdims=True),1.e-10)
            unweighted=locked.sum(1)<1.e-6;pivot[unweighted]=j[unweighted,0]
            relative=target_com-pivot
            tilt_weight=locked.max(1)
            if travel_guide is not None:
                # Rotation about the moving contact must use the revised
                # ankle-to-mass vector. Otherwise the leg absorbs the whole
                # horizontal correction and the knees can cross in a spin.
                travel=(guided[sl]*locked[:,:,None]).sum(1)/np.maximum(locked.sum(1,keepdims=True),1.e-10)
                relative[:,:2]-=travel
            else:
                tilt_weight*=1-release[sl]
            lean=Rotation.from_matrix(swing(state['com']-pivot,relative)).as_rotvec()
            lean*=tilt_weight[:,None]
            # With two loaded runners, rotate around the line between the
            # ankles. With one, the whole pose can lean about that ankle.
            axis=unit(j[:,8]-j[:,7]);shared=locked.min(1)[:,None]
            lean=(1-shared)*lean+shared*axis*(axis*lean).sum(1,keepdims=True)
            tilt=Rotation.from_rotvec(lean).as_matrix()
            kept=Rotation.from_rotvec((lean[:,None]*(1-locked[:,:,None])).reshape(-1,3)).as_matrix().reshape(len(tt),2,3,3)
            orientation=kept@orientation
            before=j
            j=pivot[:,None]+np.einsum('nij,nkj->nki',tilt,before-pivot[:,None])
            rot=tilt[:,None]@rot
            pivot_shift=j[:,0]-before[:,0];ankle_shift=j[:,[7,8]]-before[:,[7,8]]
            desired=target_com-(pivot+np.einsum('nij,nj->ni',tilt,state['com']-pivot))
            for s in (0,1):
                ankle,toe=7+s,10+s
                change=orientation[:,s]-rot[:,ankle]
                equipment_mass+=change@(offset[ankle]+mass[toe]*(rest[toe]-rest[ankle]))
                equipment_mass+=(change@local[:,toe])@offset[toe]
        # A tilted free skate can have its leather toe or heel below its
        # rail. Carry a portion of visible clearance through a mass change
        # and keep a loaded skate at its original contact height.
        retained_floor=np.clip(np.where(original_floor>.001,.001+.5*(original_floor-.001),original_floor),-.0005,.050)
        floor=j[:,[7,8],2]+np.einsum('nsj,svj->nsv',orientation[:,:,2],soles).min(2)
        shift=desired.copy()
        revised=local[:,legs].copy()
        for iteration in range(9):
            mass_change=equipment_mass.copy()
            for s in (0,1):
                hip,knee,ankle,toe=1+s,4+s,7+s,10+s
                correction=(shift+ankle_shift[:,s])*locked[:,s,None]
                correction[:,:2]*=(1-release[sl,None])
                if travel_guide is not None:
                    planted=(neighbourhood[sl]*grounded[sl]*ease((.046-height[:,s])/.029))[:,None]
                    anchored=shift[:,:2]+ankle_shift[:,s,:2]-guided[sl,s]
                    correction[:,:2]+=planted*(anchored-correction[:,:2])
                correction[:,2]=np.minimum(correction[:,2],shift[:,2]+floor[:,s]-retained_floor[:,s])
                thigh,bend,_=planted_leg(local,rot,j,rest,s,correction,
                                             keep_knee_branch=True,preserve_target_height=True)
                upper=rot[:,0]@thigh;lower=upper@bend
                revised[:,s],revised[:,2+s],revised[:,4+s]=thigh,bend,lower.swapaxes(1,2)@orientation[:,s]
                dk=(upper-rot[:,hip])@(rest[knee]-rest[hip])
                da=dk+(lower-rot[:,knee])@(rest[ankle]-rest[knee])
                mass_change+=(upper-rot[:,hip])@offset[hip]+(lower-rot[:,knee])@offset[knee]
                mass_change+=dk*mass[knee]+da*(mass[ankle]+mass[toe])
                if iteration==8:
                    on=locked[:,s]>.9999
                    worst_ice=max(worst_ice,np.abs((shift+da+ankle_shift[:,s])[on,2]).max(initial=0.))
            residual=desired-shift-mass_change
            if iteration!=8:shift+=residual
        worst_error=max(worst_error,np.linalg.norm(residual,axis=1).max())
        if lean_on_runner:revised=np.concatenate((rot[:,:1],revised),axis=1)
        q=Rotation.from_matrix(revised.reshape(-1,3,3)).as_quat().reshape(len(tt),len(bones),4)
        old=raw[:,bones];q=np.where((q*old).sum(-1,keepdims=True)<0,-q,q)*np.linalg.norm(old,axis=-1,keepdims=True)
        deltas[sl]=q-old;shifts[sl]=shift+pivot_shift
    q=p['local_quaternion'].copy()
    q[:,bones]+=deltas[native]
    q/=np.linalg.norm(q,axis=-1,keepdims=True)
    edit=with_local_quaternions(p,q,pelvis_world_m=p['pelvis_world_m']+shifts[native],
                                mass_plane_position_m=target['mass_plane_position_m'],
                                mass_plane_velocity_m_s=target['mass_plane_velocity_m_s'],
                                mass_plane_reference_sha256=_sha256(reference),
                                mass_runner_reads_sha256=_sha256(plants),mass_runner_plan_sha256=_sha256(path))
    if np.min((edit['local_quaternion']*q).sum(-1))<0:
        raise ValueError('The supported pose crossed an ambiguous quaternion branch')
    def bare(packet):
        return ProgrammeMotion({k:v for k,v in packet.items() if not k.startswith(('contact_curve_','mass_plane_','mass_height_'))}).rot
    old,new=bare(p),bare(edit)
    delta=deltas.copy();rate=np.gradient(deltas,times,axis=0,edge_order=2)
    for start in range(0,len(times),256):
        sl=slice(start,start+256);tt=times[sl]
        delta[sl]-=new(tt)[:,bones]-old(tt)[:,bones]
        rate[sl]-=new(tt,1)[:,bones]-old(tt,1)[:,bones]
    delta[native]=0.;rate[[0,-1]]=0.
    edit.update(stance_ik_curve_pts=clock,stance_ik_curve_joints=bones,stance_ik_curve_delta=delta,stance_ik_curve_rate=rate)
    if clearance_trial is not None:
        edit['mass_runner_clearance_trial_sha256']=_sha256(clearance_trial)
        edit['mass_runner_clearance_base_sha256']=_sha256(baseline)
        if unresolved_trial is not None:edit['mass_runner_unresolved_sha256']=_sha256(unresolved_trial)
    if travel_guide is not None:
        edit['mass_runner_travel_guide_sha256']=_sha256(travel_guide)
    if 'mass_height_flight_reads_sha256' in target:
        edit.update({key:value for key,value in target.items() if key.startswith('mass_height_')})
    else:
        cache=out/'source_motion'/('mass_height_'+_sha256(reference)[:16]+'.npz')
        edit.update(build(reference,pts[0],pts[-1],cache))
    synchronize_native_root(edit)
    dest=path.with_name(version+'.npz');write_packet(dest,**edit)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'coupled_horizontal_mass_and_runners',path=str(dest),native=len(t),samples=len(times),
        max_mass_closure_m=float(worst_error),max_loaded_height_change_m=float(worst_ice))
    return dest


def _remove_subframe_stance(packet,regions):
    """Replace the old sub-exposure leg correction inside a filmed stance."""
    intervals=[]
    for region in regions:
        side=('left','right').index(region['moving_stance'])
        intervals.append((*region['range'],[1+side,4+side,7+side]))
    return _remove_subframe_controls(packet,intervals)


def _remove_subframe_controls(packet,intervals):
    """Feather out old between-exposure quaternion corrections on re-fitted bones."""
    from .programme_held_pose import ease
    result=dict(packet)
    for prefix,dk,rk in [('contact_curve','quat_delta','quat_rate'),('stance_ik_curve','delta','rate')]:
        clock=packet[prefix+'_pts']*float(packet['time_base'][0])/packet['time_base'][1]
        bones=packet[prefix+'_joints']
        delta=packet[prefix+'_'+dk].copy();rate=packet[prefix+'_'+rk].copy()
        for a,b,replaced in intervals:
            weight=lambda t: ease((t-a)/.06)*ease((b-t)/.06)
            keep=np.flatnonzero((clock>=a)&(clock<=b))
            s=clock[keep];gain=weight(s)
            derivative=(weight(s+.000001)-weight(s-.000001))/.000002
            target=np.ix_(keep,np.flatnonzero(np.isin(bones,replaced)))
            rate[target]=rate[target]*(1-gain[:,None,None])-delta[target]*derivative[:,None,None]
            delta[target]*=1-gain[:,None,None]
        result[prefix+'_'+dk]=delta;result[prefix+'_'+rk]=rate
    return result


def _filmed_runner_target(guide,cam,region,seconds):
    """Track the photographed steel along the ice through its change of aspect."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation, RotationSpline
    from .programme_motion_overlay import optical
    from .programme_world_player import equipment
    p=guide.packet;side=('left','right').index(region['moving_stance']);ankle=7+side
    a,b=region['range']
    if region['contact'][region['moving_stance']]!=[a,b]:
        raise ValueError('A grounded rocker needs an explicitly filmed support interval')
    ix=np.flatnonzero((guide.times>=a-.041)&(guide.times<=b+.041)&(cam.shot_ids==region['shot']))
    native=guide.times[ix];old=guide(native);r=old['rotations'][:,ankle];j=old['joints'][:,ankle]
    rail=equipment(p)[side,14:];marks=p['mount_local_m'][side,3:]
    rows=[v for v in region['rows'] if v['role']=='fit' and v['material']==region['moving_stance']+'_rail']
    take=np.searchsorted(p['pts'][ix],[v['pts'] for v in rows])
    if len(take)<3 or not np.array_equal(p['pts'][ix][take],[v['pts'] for v in rows]):
        raise ValueError('Missing source-clock blade segments')
    pixels=np.array([v['uv'] for v in rows]).reshape(-1,2,2)
    points=pixels[:,:1]+np.linspace(0,1,7)[None,:,None]*(pixels[:,1:]-pixels[:,:1])
    n=len(ix)
    lean=region.get('fit_boot_lean',False);width=5 if lean else 3
    prior=np.array([.075,.075,.40,.36,.38][:width]);smooth=np.array([.0035,.0035,.035,.035,.035][:width])
    noise=np.array([v.get('reading_radius_px',4.) for v in rows])[:,None,None] if lean else 4.
    if lean:prior[:2]=.025
    leather=equipment(p)[side,:14]
    def placed(params):
        x=params.reshape(n,width)
        yaw=np.column_stack((np.zeros((n,2)),x[:,2]))
        rotation=Rotation.from_rotvec(yaw).as_matrix()@r
        if lean:
            tilt=np.column_stack((x[:,3],np.zeros(n),x[:,4]))
            rotation=rotation@Rotation.from_rotvec(tilt).as_matrix()
        xyz=j.copy();xyz[:,:2]+=x[:,:2]
        xyz[:,2]=.0006-(rotation[:,2]@rail.T).min(1)
        return xyz,rotation
    def residual(params):
        x=params.reshape(n,width);xyz,rotation=placed(params)
        steel=xyz[:,None]+np.einsum('nij,vj->nvi',rotation,marks)
        image=optical(steel[take],cam.midpoint,ix[take],cam.info['metres_per_scene_unit'])
        vector=np.diff(image,axis=1)
        difference=points[:,:,None]-image[:,None,:-1]
        station=np.clip((difference*vector[:,None]).sum(3)/np.maximum((vector**2).sum(2)[:,None],.01),0,1)
        error=difference-station[:,:,:,None]*vector[:,None]
        best=(error**2).sum(3).argmin(2)[:,:,None,None]
        nearest=np.take_along_axis(error,best,axis=2).squeeze(2)
        cost=np.r_[(nearest/noise).ravel(),(x/prior).ravel(),(np.diff(x,n=2,axis=0)/smooth).ravel()]
        if lean:
            clearance=xyz[:,2,None]+rotation[:,2]@leather.T
            cost=np.r_[cost,np.minimum(clearance-.0015,0).ravel()/.0016]
        return cost
    solved=least_squares(residual,np.zeros(n*width),ftol=1e-5)
    if not solved.success:raise ValueError('Visible runner did not converge')
    position,rotation=placed(solved.x)
    query=np.clip(seconds,native[0],native[-1])
    orientation=RotationSpline(native,Rotation.from_matrix(rotation))(query).as_matrix()
    target=CubicSpline(native,position,axis=0)(query)
    target[:,2]=.0006-(orientation[:,2]@rail.T).min(1)
    return side,target,orientation


def rocker_readings(file):
    doc=json.loads(file.read_text(encoding='utf8'))
    current=doc;seen={file.resolve()};regions=list(doc['regions'])
    while 'previous_rocker_file' in current:
        parent=file.with_name(current['previous_rocker_file'])
        if parent.resolve() in seen or _sha256(parent)!=current['previous_rocker_sha256']:
            raise ValueError('Changed or cyclic photographed rocker history')
        seen.add(parent.resolve());current=json.loads(parent.read_text(encoding='utf8'))
        if current['source_sha256']!=doc['source_sha256'] or current['time_base']!=doc['time_base']:
            raise ValueError('The previous rocker uses a different film or clock')
        regions=current['regions']+regions
    return doc,regions


def retain_filmed_ankles(out,path,references,observations,version,*,grounded_registration=None):
    """Keep the two previously fitted skate paths while a new upper body follows the mass curve."""
    from scipy.spatial.transform import Rotation
    from .programme_mass_height import synchronize_native_root
    from .programme_held_pose import blend_rotation,ease
    from .programme_world_ik import planted_leg
    from .programme_world_motion import evaluate_fk,quat_matrices,with_local_quaternions
    model=ProgrammeMotion(path);p=model.packet;clock=p['stance_ik_curve_pts'];bones=p['stance_ik_curve_joints']
    if len(references)!=2:raise ValueError('Expected the left and right skate references')
    guides=[ProgrammeMotion(ref) for ref in references]
    for guide in guides:
        for key in ('pts','time_base','source_sha256','camera_sha256','rest','parents','mount_local_m','betas'):
            np.testing.assert_array_equal(p[key],guide.packet[key])
    doc=json.loads(observations.read_text(encoding='utf8'))
    if str(p['source_sha256'])!=doc['source_sha256']:raise ValueError('Skate intervals belong to another film')
    np.testing.assert_array_equal(p['time_base'],doc['time_base'])
    if grounded_registration is not None:
        doc,_=rocker_readings(observations)
        if 'previous_rocker_sha256' in doc and doc['previous_rocker_sha256']!=str(p['grounded_rocker_reads_sha256']):
            raise ValueError('Previous filmed support does not match the source pose')
        rec,pts,_,camera=calibration(grounded_registration)
        np.testing.assert_array_equal(pts,p['pts'])
        if rec['camera']['sha256']!=str(p['camera_sha256']) or rec['source']['sha256']!=doc['source_sha256']:
            raise ValueError('Wrong source or camera for the filmed runner')
        p=_remove_subframe_stance(p,doc['regions'])
        model=ProgrammeMotion(p)
    t=clock*(float(p['time_base'][0])/p['time_base'][1]);windows=[];gain=np.zeros(len(t))
    for region in doc['regions']:
        if not region['rows']:raise ValueError('Retaining a skate path requires filmed material')
        lo,hi=region['range']
        if not t[0]<=lo<hi<=t[-1]:raise ValueError('Skate interval is outside the body motion')
        weight=ease((t-lo)/.09)*ease((hi-t)/.09);gain=np.maximum(gain,weight);windows.append([lo,hi])
    use=gain>0
    # Include the entire neighbourhood on which a changed Hermite tangent acts.
    ix=np.flatnonzero(np.convolve(use.astype(int),np.ones(65,int),'same')>0);tt=t[ix]
    raw=model.rot(tt);local=quat_matrices(raw);state=model(tt);j=state['joints'];r=state['rotations']
    target=[];orientation=[]
    for s,guide in enumerate(guides):
        old=guide(tt);ankle=7+s
        target.append(j[:,ankle]+gain[ix,None]*(old['joints'][:,ankle]-j[:,ankle]))
        orientation.append(blend_rotation(r[:,ankle],old['rotations'][:,ankle],gain[ix,None]))
    keep_branch=np.ones((len(tt),2),bool)
    fit_side=np.full((len(tt),2),grounded_registration is None,bool)
    if grounded_registration is not None:
        for region in doc['regions']:
            side=('left','right').index(region['moving_stance'])
            _,position,turn=_filmed_runner_target(guides[side],camera,region,tt)
            a,b=region['range'];w=ease((tt-a)/.06)*ease((b-tt)/.06)
            target[side]+=w[:,None]*(position-target[side])
            orientation[side]=blend_rotation(orientation[side],turn,w[:,None])
            # A near-extended knee has two solutions for an identical skate.
            # Following the nearest old solution can reverse the hinge mid-turn.
            keep_branch[w>0,side]=False
            fit_side[w>0,side]=True
    result=local.copy();move=np.zeros((len(tt),3))
    for _ in range(16):
        for s in (0,1):
            take=fit_side[:,s]
            if not take.any():continue
            hip,knee,ankle=1+s,4+s,7+s
            shift=j[:,ankle]-target[s]+move
            thigh,bend,_=planted_leg(local,r,j,p['rest'],s,shift,keep_knee_branch=keep_branch[:,s],preserve_target_height=True)
            result[take,hip]=thigh[take];result[take,knee]=bend[take]
            result[take,ankle]=(r[take,0]@thigh[take]@bend[take]).transpose(0,2,1)@orientation[s][take]
        _,_,_,mass=evaluate_fk(j[:,0],result,p,p['mount_local_m'])
        move=state['com']-mass
    selected=[1,2,4,5,7,8];slots=np.searchsorted(bones,selected)
    np.testing.assert_array_equal(bones[slots],selected)
    new=Rotation.from_matrix(result[:,selected].reshape(-1,3,3)).as_quat().reshape(len(tt),6,4)
    parent=raw[:,selected];new*=np.where((parent*new).sum(-1,keepdims=True)<0,-1,1)
    native=np.flatnonzero(np.isin(clock[ix],p['pts'])&use[ix]);rows=np.searchsorted(p['pts'],clock[ix[native]])
    q=p['local_quaternion'].copy();q[np.ix_(rows,selected)]=new[native]
    update=with_local_quaternions(p,q);baseline=ProgrammeMotion(update)
    expected=new*np.linalg.norm(parent,axis=-1,keepdims=True)
    expected[~use[ix]]=parent[~use[ix]]
    increment=expected-baseline.rot(tt)[:,selected]
    at_native=np.isin(clock[ix],p['pts'])
    np.testing.assert_allclose(increment[at_native],0,atol=1e-8,rtol=0);increment[at_native]=0.
    delta=p['stance_ik_curve_delta'].copy();rate=p['stance_ik_curve_rate'].copy()
    for group in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1):
        np.testing.assert_allclose(increment[group[[0,1,-2,-1]]],0,atol=1e-10,rtol=0)
        delta[np.ix_(ix[group],slots)]+=increment[group]
        rate[np.ix_(ix[group],slots)]+=np.gradient(increment[group],tt[group],axis=0,edge_order=2)
    update.update(stance_ik_curve_delta=delta,stance_ik_curve_rate=rate)
    synchronize_native_root(update);outside=~np.isin(p['pts'],clock[ix])
    for key in ('pelvis_world_m','pelvis_velocity_offset_m_s'):update[key][outside]=p[key][outside]
    fitted=ProgrammeMotion(update);actual=fitted(tt);core=gain[ix]>.999
    if not core.any():raise ValueError('Skate intervals contain no fully observed interior')
    offsets=np.stack([actual['joints'][:,7+s]-target[s] for s in (0,1)],1)
    offsets[~fit_side]=0.
    update['filmed_ankle_retention_guides_sha256']=np.array([_sha256(ref) for ref in references])
    update['filmed_ankle_retention_reads_sha256']=_sha256(observations)
    if grounded_registration is not None:
        update['grounded_rocker_reads_sha256']=_sha256(observations)
        update['grounded_rocker_reads_name']=observations.name
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'local_mass_and_filmed_skates',parameter_sha256=_sha256(dest),parent_sha256=_sha256(path),
        source_intervals=windows,maximum_ankle_displacement_m=np.abs(offsets[core]).max(0).tolist())
    return dest


def review(path,reference,samples=9):
    """Check fitted material accelerations against the guide and finite differences."""
    from .programme_world_player import dump
    model=ProgrammeMotion(path)
    before=ProgrammeMotion(reference)
    if str(model.packet['mass_plane_reference_sha256'])!=_sha256(reference):
        raise ValueError('Horizontal review requires the actual fitted parent')
    t=model.times
    np.testing.assert_array_equal(t,before.times)
    fractions=np.linspace(0,1,samples)
    fractions[[0,-1]]=[1e-7,1-1e-7]
    sampled=(t[:-1,None]+np.diff(t)[:,None]*fractions).ravel()
    stats=[]
    for motion in (before,model):
        a=np.concatenate([motion.com_acceleration(sampled[k:k+192])[:,:2] for k in range(0,len(sampled),192)])
        norm=np.linalg.norm(a,axis=1)
        peak=norm.reshape(-1,samples).max(1)
        stats.append(dict(median_m_s2=float(np.median(norm)),p99_m_s2=float(np.percentile(norm,99)),
                          max_m_s2=float(norm.max()),worst_source_s=float(sampled[norm.argmax()]),
                          intervals_over_40_m_s2=int((peak>40).sum())))
    probes=t[:-1:11]+np.diff(t)[::11]*.39
    h=2.e-5
    finite=(model(probes-h)['com']-2*model(probes)['com']+model(probes+h)['com'])/(h*h)
    difference=np.linalg.norm((finite-model.com_acceleration(probes))[:,:2],axis=1)
    native=model(t)['joints'][:,0]
    if not np.allclose(native,model.packet['pelvis_world_m'],atol=1e-9,rtol=0):
        raise ValueError('Recorded native pelvis and evaluated horizontal motion differ')
    report=dict(source_sha256=str(model.packet['source_sha256']),parameter_sha256=_sha256(path),
                reference_sha256=_sha256(reference),samples=len(sampled),before=stats[0],after=stats[1],
                finite_difference_step_s=h,finite_difference_samples=len(probes),max_fd_difference_m_s2=float(difference.max()),
                max_native_pelvis_change_m=float(np.linalg.norm(native-before.packet['pelvis_world_m'],axis=1).max()))
    folder=path.with_suffix('')
    folder.mkdir(exist_ok=True)
    dump(folder/'horizontal_mass_fit_review.json',report)
    return report
