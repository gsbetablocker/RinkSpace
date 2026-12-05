"""Place filmed single-support intervals along their calibrated camera rays."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, minimize

from .programme_height_support import acceleration_controls, minima, floor_observations


def filmed_floor(reg,out,path,reads,version,*,fit_steel=False,base_flights=None,brush_files=()):
    """Initialize depth from whole-shoe contact in observed glides before fitting the mass."""
    from scipy.ndimage import gaussian_filter1d
    from .action_clip_input import _sha256
    from .programme_held_pose import ease
    from .programme_height_support import filmed_flights
    from .programme_world_ik import unit,swing
    from .programme_seed import write_packet,log
    from .programme_world_fit import calibration
    from .programme_world_motion import ProgrammeMotion,with_local_quaternions,make_quat
    from .programme_world_player import equipment
    rec,pts,_,cam=calibration(reg);m=ProgrammeMotion(path);p=m.packet
    doc=floor_observations(reads)
    if (doc['source_sha256']!=rec['source']['sha256'] or str(p['source_sha256'])!=doc['source_sha256']
            or str(p['camera_sha256'])!=rec['camera']['sha256'] or 'mass_plane_position_m' in p):
        raise ValueError('The contact initialization needs the registered photographed pose before mass fitting')
    np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(p['time_base'],doc['time_base'])
    t=m.times;use=np.zeros(len(t));observed_glide=np.zeros(len(t));scale=cam.info['metres_per_scene_unit']
    for event in doc['ground']:
        a,b=event['range'];indices=np.searchsorted(pts,event['observed_pts'])
        np.testing.assert_array_equal(pts[indices],event['observed_pts'])
        if not np.all(cam.shot_ids[indices]==event['shot']):raise ValueError('Wrong shot for the support readings')
        w=ease((t-a+.32)/.32)*ease((b+.32-t)/.32)*(cam.shot_ids==event['shot'])
        use=np.maximum(use,w)
        observed_glide=np.maximum(observed_glide,ease((t-a+.06)/.06)*ease((b+.06-t)/.06)*(cam.shot_ids==event['shot']))
    for event in doc.get('exclude_glide_inference',[]):
        a,b=event['range']
        use*=1-ease((t-a+.06)/.06)*ease((b+.06-t)/.06)*(cam.shot_ids==event['shot'])
    use=np.maximum(use,observed_glide)
    flights=doc['flights']
    if base_flights is not None:
        if _sha256(base_flights)!=str(p['ballistic_reads_sha256']):
            raise ValueError('Original flight observations do not match this pose')
        flights=filmed_flights(base_flights,reads,{**p,'filmed_floor_reads_sha256':_sha256(reads)})
    for e in flights:
        # Both feet are off the ice between these source exposures.
        use*=1-ease((t-e['off'][0])/(e['off'][1]-e['off'][0]))*ease((e['on'][1]-t)/(e['on'][1]-e['on'][0]))
    shell=equipment(p)[:,:14];rails=p['mount_local_m'][:,3:];sole=np.concatenate((shell,rails),1)
    q=p['local_quaternion'].copy()
    if fit_steel:
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve
        from .programme_ice_brush import materials,surface
        tissue=[materials(p,s,s) for s in (0,1)]
        steel_axis=unit(rails[:,-1]-rails[:,0]);up=p['mount_local_m'][:,0]-rails.mean(1)
        upright=unit(up-steel_axis*(up*steel_axis).sum(1,keepdims=True))
        hand_z=[];knee_z=[];release_hand=np.zeros((len(t),2))
        import json
        for file in brush_files:
            brush=json.loads(file.read_text(encoding='utf8'))
            if brush['source_sha256']!=doc['source_sha256']:raise ValueError('Different original for hand and blade support')
            np.testing.assert_array_equal(brush['time_base'],doc['time_base'])
            a,b=brush['hand_on_ice_s'];side=('left','right').index(brush['hand'])
            taper=ease((t-a+.16)/.16)*ease((b+.16-t)/.16)*(cam.shot_ids==brush['shot'])
            release_hand[:,side]=np.maximum(release_hand[:,side],taper)
    low=[];centres=[]
    for a in range(0,len(t),256):
        sl=slice(a,a+256);state=m(t[sl]);orientation=state['rotations'][:,[7,8]]
        if fit_steel:
            # When bank or pitch puts leather below every steel station, turn
            # the loaded shoe towards its sole normal only as far as needed.
            old=orientation[:,:,2,:];lo=np.zeros(old.shape[:2]);hi=np.ones_like(lo)
            def clearance(normals):
                return (np.einsum('nsj,skj->nsk',normals,shell).min(2)
                        -np.einsum('nsj,skj->nsk',normals,rails).min(2))
            bad=clearance(old)<.0015
            steel=state['skates'][:,:,3:,2].min(2)
            leather=state['joints'][:,[7,8],2]+np.einsum('nsj,skj->nsk',old,shell).min(2)
            load=ease((.045-np.minimum(steel,leather)+steel.min(1,keepdims=True))/.035)
            for _ in range(15):
                mid=(lo+hi)*.5;trial=unit((1-mid[:,:,None])*old+mid[:,:,None]*upright)
                feasible=clearance(trial)>=.0015
                lo,hi=np.where(feasible,lo,mid),np.where(feasible,mid,hi)
            # Turning a loaded shoe around its ankle can raise its steel
            # enough for the other boot's leather to become the lowest point.
            # Recheck both shoes before placing the skater on the new plane.
            ankle=state['joints'][:,[7,8],2]
            for _ in range(4):
                mix=hi*use[sl,None]*load*bad
                normal=unit((1-mix[:,:,None])*old+mix[:,:,None]*upright)
                new_rail=ankle+np.einsum('nsj,skj->nsk',normal,rails).min(2)
                new_leather=ankle+np.einsum('nsj,skj->nsk',normal,shell).min(2)
                needed=ease((.015+new_rail.min(1,keepdims=True)-new_leather)/.012)
                load=np.maximum(load,needed)
            orientation=orientation@swing(normal.reshape(-1,3),old.reshape(-1,3)).reshape(orientation.shape)
            local=state['rotations'][:,[4,5]].swapaxes(-1,-2)@orientation
            new=make_quat(local);q[sl,7:9]=np.where((new*q[sl,7:9]).sum(2,keepdims=True)<0,-new,new)
            patches=[surface(state,p,material)[:,:,2] for material in tissue]
            hand_z.extend(np.column_stack([v[:,:mat[-2]].min(1) for mat,v in zip(tissue,patches)]))
            knee_z.extend(np.minimum.reduce([v[:,mat[-2]:].min(1) for mat,v in zip(tissue,patches)]))
        foot=state['joints'][:,[7,8],None]+np.einsum('nsij,skj->nski',orientation,sole)
        foot=foot.reshape(len(foot),-1,3);bottom=foot[np.arange(len(foot)),foot[:,:,2].argmin(1)]
        low.extend(bottom[:,2]);centres.extend(bottom)
    centres=np.asarray(centres);low=np.asarray(low);ray=centres-cam.camera_centres(np.arange(len(t)))*scale
    if np.any(ray[use>.001,2]>=-.15):raise ValueError('Sightline cannot determine depth against this ice plane')
    dz=-np.maximum(0.,low-.0008)*use
    if fit_steel:
        dz=np.maximum((.0008-low)*use,-low-.0005)
        hands=np.asarray(hand_z)
        hands+=release_hand*np.maximum(0.,low[:,None]-hands)
        tissue_limit=np.minimum(hands.min(1),knee_z)
        dz=np.maximum(dz,-np.maximum(0.,tissue_limit-.001))
    shift=dz[:,None]*ray/np.minimum(ray[:,2,None],-.15)
    # Image depth is poorly conditioned on a low grazing ray. Smooth its
    # in-plane component within each camera shot. The registered ice height
    # is much better constrained than the transverse shape of a single boot.
    for shot in dict.fromkeys(cam.shot_ids):
        ix=np.flatnonzero(cam.shot_ids==shot)
        if fit_steel:
            # Resolve monocular depth using the ice, image error and the
            # velocity of the whole skater. A low camera alone can imply a
            # multi-metre displacement for a few centimetres of sole height.
            _,J=cam.with_jacobian(centres[ix,None]/scale,ix);J=J[:,0]/scale
            azimuth=unit(ray[ix,:2]);image=(J[:,:,:2]@azimuth[:,:,None]).squeeze(2)/6.
            target=-J[:,:,2]*dz[ix,None]/6.;n=len(ix);dt=np.median(np.diff(t[ix]))
            first=diags((-np.ones(n-1),np.ones(n-1)),(0,1),shape=(n-1,n))/(dt*1.6)
            second=diags((np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)),(0,1,2),shape=(n-2,n))/(dt**2*6.)
            precision=(image*image).sum(1)+1/.45**2
            system=diags(precision)+first.T@first+second.T@second
            amplitude=spsolve(system.tocsc(),(image*target).sum(1))
            shift[ix,:2]=azimuth*amplitude[:,None]
        else:
            shift[ix,:2]=gaussian_filter1d(shift[ix,:2],2.,axis=0,mode='nearest')
    dest=path.with_name(version+'.npz')
    write_packet(dest,**with_local_quaternions(p,q,pelvis_world_m=p['pelvis_world_m']+shift,
                              **({'floor_hand_release_sha256':[_sha256(file) for file in brush_files]} if brush_files else {}),
                              filmed_floor_reads_sha256=_sha256(reads),filmed_floor_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'filmed_glide_ice_plane',path=str(dest),native_observed_or_interpolated=int((use>.999).sum()),
        max_lowering_m=float(-dz.min()),max_horizontal_change_m=float(np.linalg.norm(shift[:,:2],axis=1).max()))
    return dest


def place(packet, motion, camera, scale, support, flights, *, image_depth=None):
    """Return a smooth shared depth change, retaining the airborne mass and positive support."""
    z=packet['mass_height_position_m'].copy()
    v=packet['mass_height_velocity_m_s'].copy()
    az=packet['mass_height_acceleration_m_s2'].copy()
    xy=packet['mass_plane_position_m'].copy()
    vxy=packet['mass_plane_velocity_m_s'].copy()
    t=motion.times
    ht=packet['mass_height_pts']*(packet['time_base'][0]/packet['time_base'][1])
    native=np.zeros((len(t),3))
    reports=[]
    for row in support:
        a,b=row['source_s'];side=int(row['foot']=='right')
        fit=(t>=a-1e-8)&(t<=b+1e-8);states=motion(t[fit])
        z_steel=states['skates'][:,side,3:,2].min(1)
        depth=max(0.,float(np.median(z_steel))-.001)
        if image_depth is not None:
            depth+=image_depth.get(row['action'],0.)
        if depth<.007:
            continue
        i=np.flatnonzero(fit)[len(z_steel)//2]
        direction=motion(t[i:i+1])['skates'][0,side,4]-camera.camera_centres([i])[0]*scale
        ray=direction/direction[2]
        pad=.86 if image_depth is None else max(.86,2.*np.sqrt(depth*np.linalg.norm(ray)))
        first=a-pad;last=b+pad
        for event in flights:
            off,on=event['off'][0],event['on'][1]
            if b<off:last=min(last,off-.025)
            if a>on:first=max(first,on+.025)
        # Put all basis breaks on the native clock. A cubic correction then
        # has linear acceleration throughout every stored quintic interval.
        ids=np.flatnonzero((t>=first)&(t<=last))
        ids=ids[camera.shot_ids[ids]==camera.shot_ids[i]]
        knots=np.r_[t[ids[0]],t[ids[0]],t[ids[0]],t[ids[::5]],t[ids[-1]]]
        knots=np.r_[knots[:3],np.unique(knots[3:]),[t[ids[-1]]]*3]
        n=len(knots)-4
        if n<=6:continue
        curve=BSpline(knots,np.eye(n)[:,3:-3],3,extrapolate=False)
        sel=np.flatnonzero((ht>=t[ids[0]]-1e-9)&(ht<=t[ids[-1]]+1e-9))
        h=np.diff(ht[sel]);time=ht[sel].clip(t[ids[0]],t[ids[-1]])
        B,D,A=[curve(time,d) for d in range(3)]
        base=acceleration_controls(z[sel],v[sel],az[sel[:-1]],h)
        mix=np.linspace(0.,1.,4)[None,:,None]
        design=((1-mix)*A[:-1,None]+mix*A[1:,None]).reshape(-1,n-6)
        lower=np.maximum(np.minimum(0.,-9.797-base.ravel()),-9./np.linalg.norm(ray))
        upper=np.full(len(lower),9./np.linalg.norm(ray))
        on=(time>=a-1e-8)&(time<=b+1e-8)
        obs=np.vstack((B[on]/.006,.16*B/.025,.12*D/.1,.34*A/.8))
        y=np.r_[np.full(on.sum(),-depth/.006),np.zeros(3*len(time))]
        gram=obs.T@obs;rhs=obs.T@y
        factor=max(1.,np.linalg.norm(rhs))
        sol=minimize(lambda x:(.5*x@gram@x-rhs@x)/factor,np.zeros(n-6),
            jac=lambda x:(gram@x-rhs)/factor,
            bounds=[(-1.35*depth,.15*depth)]*(n-6),
            constraints=[LinearConstraint(design,lower,upper)],method='SLSQP',
            options=dict(ftol=1e-10,maxiter=180))
        if not sol.success:raise ValueError('Cannot reconcile photographed support depth: '+sol.message)
        x=sol.x
        z[sel]+=B@x;v[sel]+=D@x
        a_shift=A@x;az[sel[:-1]]+=np.column_stack((a_shift[:-1],a_shift[1:]))
        tested=minima(acceleration_controls(z[sel],v[sel],az[sel[:-1]],h))
        if tested.min()<-9.80666:raise ValueError('Negative support force after depth change')
        sh=curve(t[ids])@x
        native[ids]+=sh[:,None]*ray
        xy[ids]+=sh[:,None]*ray[:2]
        vxy[ids]+=(curve(t[ids],1)@x)[:,None]*ray[:2]
        reports.append(dict(action=row['action'],interval=[first,last],maximum_depth_shift_m=float(-sh.min())))
    packet.update(mass_plane_position_m=xy,mass_plane_velocity_m_s=vxy,mass_height_position_m=z,
                  mass_height_velocity_m_s=v,mass_height_acceleration_m_s2=az)
    return native,reports

