"""Certify the minimum acceleration of the stored quintic height on support intervals."""
import json
import numpy as np
from scipy.optimize import linprog

from .action_clip_input import _sha256
from .programme_seed import log,write_packet
from .programme_world_motion import ProgrammeMotion


def floor_observations(file):
    doc=json.loads(file.read_text(encoding='utf8'))
    child=doc;seen={file.resolve()}
    while 'previous_floor_file' in child:
        parent=file.with_name(child['previous_floor_file'])
        if parent.resolve() in seen or _sha256(parent)!=child['previous_floor_sha256']:
            raise ValueError('The earlier filmed glide readings changed or form a loop')
        seen.add(parent.resolve())
        previous=json.loads(parent.read_text(encoding='utf8'))
        if (previous['source_sha256']!=doc['source_sha256'] or previous['time_base']!=doc['time_base']
                or previous['base_airborne_sha256']!=doc['base_airborne_sha256']):
            raise ValueError('Incompatible earlier ice-contact readings')
        doc['ground']=[*previous['ground'],*doc['ground']]
        doc['flights']=[*previous['flights'],*doc['flights']]
        doc['exclude_glide_inference']=[*previous.get('exclude_glide_inference',[]),*doc.get('exclude_glide_inference',[])]
        child=previous
    for glide in doc['ground']:
        if 'material_reads_file' in glide:
            source=file.with_name(glide['material_reads_file'])
            if _sha256(source)!=glide['material_reads_sha256']:
                raise ValueError('The photographed stance marks changed')
            marks=json.loads(source.read_text(encoding='utf8'))
            if marks['source_sha256']!=doc['source_sha256'] or marks['time_base']!=doc['time_base']:
                raise ValueError('The stance marks use a different original or clock')
            exposures={r['pts'] for g in marks['regions'] if g['shot']==glide['shot']
                       for r in g['rows'] if r['material']==glide['runner_side']+'_collar'}
            if not set(glide['observed_pts']).issubset(exposures):
                raise ValueError('Missing photographed support shoe on the specified exposure')
    return doc


def filmed_flights(flights,extra,packet):
    base=json.loads(flights.read_text(encoding='utf8'))
    if extra is None:return base['flights']
    doc=floor_observations(extra)
    if (doc['source_sha256']!=base['source_sha256'] or doc['base_airborne_sha256']!=_sha256(flights)
            or _sha256(extra)!=str(packet['filmed_floor_reads_sha256'])):
        raise ValueError('The additional flight must be tied to this original and its measured supports')
    np.testing.assert_array_equal(doc['time_base'],packet['time_base'])
    for event in doc['flights']:
        a,b=event['off'];c,d=event['on']
        scale=doc['time_base'][1]/doc['time_base'][0]
        written=np.asarray(event['source_pts'])
        if not (a<b<c<d and np.all(np.isin(written,packet['pts'])) and
                np.all(np.isin(np.rint(np.array([a,b,c,d])*scale).astype(int),written))):
            raise ValueError('Additional flight brackets must be observed native exposures')
    combined=sorted([*base['flights'],*doc['flights']],key=lambda e:e['off'][0])
    if any(l['on'][1]>=r['off'][0] for l,r in zip(combined,combined[1:])):
        raise ValueError('Overlapping filmed flight intervals')
    return combined


def fit_filmed_height(reg,out,path,reference,flights,version,*,ground_reads=None,extra=None):
    """Fit a C2 mass height, retaining photographed flight heights and nonnegative ice reaction."""
    import clarabel
    from scipy import sparse
    from scipy.interpolate import BSpline
    from .programme_world_fit import calibration

    rec,pts,_,camera=calibration(reg)
    parent=ProgrammeMotion(reference);plan=ProgrammeMotion(path);p=plan.packet
    if str(p['mass_plane_reference_sha256'])!=_sha256(reference):
        raise ValueError('Horizontal and vertical mass fits need the same filmed reference')
    doc=json.loads(flights.read_text(encoding='utf8'))
    if not (str(p['source_sha256'])==doc['source_sha256']==rec['source']['sha256']
            and str(p['camera_sha256'])==rec['camera']['sha256']
            and _sha256(flights)==str(parent.packet['ballistic_reads_sha256'])):
        raise ValueError('Mass height requires the original airborne observations and camera')
    np.testing.assert_array_equal(parent.packet['pts'],pts)
    np.testing.assert_array_equal(p['time_base'],doc['time_base'])
    t=parent.times;n=len(t);gravity=9.80665
    events=filmed_flights(flights,extra,p)
    if ('mass_plane_extra_flight_sha256' in p) != (extra is not None) or (extra is not None and str(p['mass_plane_extra_flight_sha256'])!=_sha256(extra)):
        raise ValueError('Vertical and horizontal fits need the same complete airborne observations')
    bounds=np.array([(e['off'][1],e['on'][0]) for e in events])
    ends=np.rint(bounds.ravel()*p['time_base'][1]/p['time_base'][0]).astype(pts.dtype)
    np.testing.assert_array_equal(pts[np.searchsorted(pts,ends)],ends)
    clock=np.unique(np.r_[pts[::2],pts[-1],ends])
    breaks=clock*float(p['time_base'][0])/p['time_base'][1]
    knots=np.r_[[t[0]]*3,breaks,[t[-1]]*3]
    controls=len(knots)-4

    def basis(times,order):
        k=3;kn=knots;operator=sparse.eye(controls,format='csr')
        for _ in range(order):
            size=len(kn)-k-1
            factor=k/(kn[k+1:-1]-kn[1:size])
            operator=sparse.diags((-factor,factor),(0,1),shape=(size-1,size))@operator
            kn=kn[1:-1];k-=1
        return BSpline.design_matrix(times,kn,k)@operator

    B=basis(t,0);D=basis(breaks,2);jerk=basis(.5*(breaks[1:]+breaks[:-1]),3)
    state=parent(t);z0=state['com'][:,2]
    scale=camera.info['metres_per_scene_unit']
    _,jac=camera.with_jacobian(state['com'][:,None]/scale,np.arange(n))
    weight=np.hypot(np.linalg.norm(jac[:,0,:,2],axis=1)/scale/6.,1/.04)
    obs=sparse.diags(weight)@B
    H=obs.T@obs+D.T@D/12.**2+jerk.T@jerk/150.**2
    q=-obs.T@(weight*z0)
    airborne=np.any((breaks[:,None]>=bounds[:,0]-1e-8)&(breaks[:,None]<=bounds[:,1]+1e-8),axis=1)
    edge=np.searchsorted(pts,ends)
    eq=sparse.vstack([D[airborne],B[edge]])
    rhs_eq=np.r_[np.full(int(airborne.sum()),-gravity),z0[edge]]
    # A near-extended loaded leg has little vertical reach left. A soft
    # upper bound exposes incompatible observations without moving the ice.
    legs=np.linalg.norm(p['rest'][[4,5]]-p['rest'][[1,2]],axis=1)+np.linalg.norm(p['rest'][[7,8]]-p['rest'][[4,5]],axis=1)
    slack=legs-(state['joints'][:,[1,2],2]-state['joints'][:,[7,8],2])
    floor=state['skates'][:,:,3:,2].min(2)<.018
    cap=np.where(floor,.68*np.maximum(0,slack)+.0015,np.inf).min(1)
    hard=np.array([],int);hard_cap=np.array([])
    if ground_reads is not None:
        ground=json.loads(ground_reads.read_text(encoding='utf8'))
        if (ground['source_sha256']!=doc['source_sha256']
                or _sha256(ground_reads) not in p['subframe_support_reads_sha256']):
            raise ValueError('Unmatched photographed jump runner contacts')
        np.testing.assert_array_equal(ground['time_base'],p['time_base'])
        bound=np.full(n,np.inf)
        for event in ground['jumps']:
            for hold in event['ground']:
                lo,hi=hold['range'];side=int(hold['side']=='right');on=(t>=lo-1e-9)&(t<=hi+1e-9)
                bound[on]=np.minimum(bound[on],.58*np.maximum(0,slack[on,side])+.0005)
        if extra is not None:
            for event in floor_observations(extra)['ground']:
                lo,hi=event['range'];ix=np.flatnonzero((t>=lo-1e-8)&(t<=hi+1e-8))
                side=state['skates'][ix,:,3:,2].min(2).argmin(1)
                bound[ix]=np.minimum(bound[ix],.58*np.maximum(0,slack[ix,side])+.0005)
        hard=np.flatnonzero(np.isfinite(bound));hard_cap=z0[hard]+bound[hard]
        # The camera records the blade contact and flight time. Endpoint
        # mass heights are estimates from the body pose and can be revised.
        eq=D[airborne];rhs_eq=np.full(int(airborne.sum()),-gravity)
        H+=B[edge].T@B[edge]/.014**2
        q-=B[edge].T@z0[edge]/.014**2
    limited=np.flatnonzero(cap<.075);u=len(limited)
    H=sparse.block_diag((H,sparse.eye(u)/.002**2),format='csc');q=np.r_[q,np.zeros(u)]
    constraints=sparse.vstack((sparse.hstack((eq,sparse.csr_matrix((eq.shape[0],u)))),
                               sparse.hstack((-D[~airborne],sparse.csr_matrix(((~airborne).sum(),u)))),
                               sparse.hstack((B[hard],sparse.csr_matrix((len(hard),u)))),
                               sparse.hstack((B[limited],-sparse.eye(u))),
                               sparse.hstack((sparse.csr_matrix((u,controls)),-sparse.eye(u)))),format='csc')
    rhs=np.r_[rhs_eq,np.full((~airborne).sum(),gravity-.001),hard_cap,z0[limited]+cap[limited],np.zeros(u)]
    settings=clarabel.DefaultSettings();settings.verbose=False
    result=clarabel.DefaultSolver(sparse.triu(H,format='csc'),q,constraints,rhs,
             [clarabel.ZeroConeT(len(rhs_eq)),clarabel.NonnegativeConeT(len(rhs)-len(rhs_eq))],settings).solve()
    if str(result.status) not in ('Solved','AlmostSolved'):raise ValueError('Constrained vertical mass fit '+str(result.status))
    curve=BSpline(knots,np.asarray(result.x[:controls]),3)
    acc=curve(breaks,2)
    if acc.min()<-gravity-1e-4:raise ValueError('Mass fit requires a downward ice reaction')
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,mass_height_pts=clock,mass_height_position_m=curve(breaks),
                             mass_height_velocity_m_s=curve(breaks,1),mass_height_acceleration_m_s2=np.stack((acc[:-1],acc[1:]),1),
                             mass_height_reference_sha256=_sha256(reference),mass_height_flight_reads_sha256=_sha256(flights),
                             **({'mass_height_ground_reads_sha256':_sha256(ground_reads)} if ground_reads is not None else {}),
                             **({'mass_height_extra_flight_sha256':_sha256(extra),'mass_height_extra_flight_file':extra.name} if extra is not None else {})))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_mass_height_and_ice_reaction',path=str(dest),source=_sha256(reference),
        max_native_height_change_m=float(np.max(abs(curve(t)-z0))),height_change_p99_m=float(np.percentile(abs(curve(t)-z0),99)),
        min_vertical_acceleration_m_s2=float(acc.min()),max_vertical_acceleration_m_s2=float(acc.max()))
    return dest


def acceleration_controls(z,v,a,h):
    return np.column_stack((a[:,0],20/h**2*(np.diff(z)-h*(3*v[:-1]+2*v[1:])/5)+a[:,1]-2*a[:,0],
                            20/h**2*(-np.diff(z)+h*(2*v[:-1]+3*v[1:])/5)+a[:,0]-2*a[:,1],a[:,1]))


def reconcile_clearance(out,path,version,windows):
    """Reduce reaction at measured model clearances without assigning a contact or flight label."""
    import clarabel
    from scipy import sparse
    from scipy.interpolate import BSpline
    from .programme_mass_height import synchronize_native_root

    motion=ProgrammeMotion(path);p=dict(motion.packet);sha=_sha256(path)
    for key in ('mass_plane_position_m','mass_plane_velocity_m_s','mass_height_position_m',
                'mass_height_velocity_m_s','mass_height_acceleration_m_s2'):
        p[key]=p[key].copy()
    folder=path.with_suffix('');sample_file=folder/'mass_support_samples.npz'
    report=json.loads((folder/'mass_ground_contact_review.json').read_text(encoding='utf8'))
    if report['parameter_sha256']!=sha or report['between_exposures']['samples_sha256']!=_sha256(sample_file):
        raise ValueError('Unmatched sampled support or parameters')
    with np.load(sample_file) as data:
        if str(data['parameter_sha256'])!=sha or str(data['source_sha256'])!=str(p['source_sha256']):
            raise ValueError('Sampled material heights belong to another model')
        times=data['source_s'];height=data['body_and_gear_minimum_m'];allowed=data['outside_flight_brackets']
    native=motion.times;clock=p['mass_height_pts'];vertical=clock*float(p['time_base'][0])/p['time_base'][1]
    common=vertical[np.isin(clock,p['pts'])]
    if np.diff(times).max()>.005001:raise ValueError('Clearance needs between-exposure material geometry')
    gravity=9.80665;settings=clarabel.DefaultSettings();settings.verbose=False
    settings.tol_gap_abs=1e-9;settings.tol_feas=1e-9
    changed=np.zeros(len(native),bool);records=[];previous_end=-np.inf
    for lo,hi in sorted(windows):
        breaks=common[(common>=lo-1.e-8)&(common<=hi+1.e-8)]
        if len(breaks)<8 or hi<=lo or breaks[0]<=previous_end:
            raise ValueError('Invalid or overlapping clearance refinement intervals')
        previous_end=breaks[-1]
        reg=(times>=breaks[0]-1.e-8)&(times<=breaks[-1]+1.e-8)
        if not np.all(allowed[reg]):raise ValueError('Clearance refinement overlaps a documented flight')
        t=np.clip(times[reg],breaks[0],breaks[-1]);gap=height[reg]
        reaction=motion.com_acceleration(t)+[0.,0.,gravity]
        knots=np.r_[[breaks[0]]*3,breaks,[breaks[-1]]*3];n=len(knots)-4
        # The first and last three zero coefficients fix position, speed and acceleration.
        basis=BSpline(knots,np.eye(n)[:,3:-3]*.001,3)
        pos=basis(t);vel=basis(t,1);acc=basis(t,2);jerk=basis(t,3)
        vi=np.flatnonzero((vertical>=breaks[0])&(vertical<=breaks[-1]));dt=np.diff(vertical[vi])
        original=acceleration_controls(p['mass_height_position_m'][vi],p['mass_height_velocity_m_s'][vi],
                                       p['mass_height_acceleration_m_s2'][vi[:-1]],dt)
        edge=basis(vertical[vi],2)
        # The cubic position adjustment adds a linear acceleration on each height segment.
        control=np.stack((edge[:-1],(2*edge[:-1]+edge[1:])/3,(edge[:-1]+2*edge[1:])/3,edge[1:]),1)
        weight=np.clip((gap-.003)/.014,0,1)
        target=acc*weight[:,None]/.22
        curves=[]
        for axis in range(3):
            grounded=np.clip((.014-gap)/.012,0,1)
            position_scale=(.005/(1+4*grounded)) if axis==2 else np.full(len(t),.005)
            M=np.vstack((pos/position_scale[:,None],vel/.22,acc/4.0,jerk/150.,target))
            q=target.T@(reaction[:,axis]*weight/.22)
            # Limit changes to the native photographic geometry and to existing ice contacts.
            bound=.012 if axis!=2 else .006-.00525*grounded
            G=np.vstack((pos,-pos));rhs=np.broadcast_to(bound,t.shape);rhs=np.r_[rhs,rhs]
            if axis==2:
                G=np.vstack((G,-control.reshape(-1,n-6)))
                rhs=np.r_[rhs,np.maximum(0.,original.ravel()+gravity)]
            result=clarabel.DefaultSolver(sparse.triu(sparse.csc_matrix(M.T@M),format='csc'),q,
                    sparse.csc_matrix(G),rhs,[clarabel.NonnegativeConeT(len(rhs))],settings).solve()
            if str(result.status) not in ('Solved','AlmostSolved'):
                raise ValueError('Clearance dynamics fit '+str(result.status))
            curves.append(np.asarray(result.x))
        coef=np.stack(curves,1);ni=np.flatnonzero((native>=breaks[0])&(native<=breaks[-1]))
        p['mass_plane_position_m'][ni]+=(basis(native[ni])@coef)[:,:2]
        p['mass_plane_velocity_m_s'][ni]+=(basis(native[ni],1)@coef)[:,:2]
        dz=basis(vertical[vi])@coef[:,2];dv=basis(vertical[vi],1)@coef[:,2];da=edge@coef[:,2]
        p['mass_height_position_m'][vi]+=dz;p['mass_height_velocity_m_s'][vi]+=dv
        p['mass_height_acceleration_m_s2'][vi[:-1]]+=np.column_stack((da[:-1],da[1:]))
        changed[ni]=True
        records.append(dict(source_s=[float(breaks[0]),float(breaks[-1])],
                            maximum_translation_m=np.abs(pos@coef).max(0).tolist()))
    if not records:raise ValueError('No intervals for clearance refinement')
    synchronize_native_root(p)
    for key in ('pelvis_world_m','pelvis_velocity_offset_m_s'):
        p[key][~changed]=motion.packet[key][~changed]
    p['clearance_dynamics_parent_sha256']=sha;p['clearance_dynamics_sample_sha256']=_sha256(sample_file)
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as data:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(data))
    log(out,'clearance_conditioned_mass_dynamics',parameter_sha256=_sha256(dest),parent_sha256=sha,intervals=records)
    return dest


def minima(c):
    # A cubic Bezier acceleration can have up to two interior extrema.
    a=-c[:,0]+3*c[:,1]-3*c[:,2]+c[:,3]
    b=3*(c[:,0]-2*c[:,1]+c[:,2]);d=3*(c[:,1]-c[:,0])
    result=np.minimum(c[:,0],c[:,3]);disc=4*b*b-12*a*d
    for direction in (-1,1):
        root=np.zeros(len(c));quadratic=(abs(a)>1.e-9)&(disc>=0)
        np.divide(-2*b+direction*np.sqrt(np.maximum(disc,0)),6*a,out=root,where=quadratic)
        linear=(abs(a)<=1.e-9)&(abs(b)>1.e-9);np.divide(-d,2*b,out=root,where=linear)
        u=np.clip(root,0,1);y=((a*u+b)*u+d)*u+c[:,0]
        result=np.minimum(result,y)
    return result


def review_filmed_height(reg,path,flights,ground_reads,spin_reads):
    """Check continuous vertical reaction and airborne acceleration across every height segment."""
    from .programme_seed import read_binding
    from .programme_world_player import dump,equipment
    from .programme_world_flight import angular_variation
    model=ProgrammeMotion(path);p=model.packet
    record,pts,_,_=read_binding(reg)
    if (record['source']['sha256']!=str(p['source_sha256']) or
            record['camera']['sha256']!=str(p['camera_sha256'])):
        raise ValueError('The ice reaction and runner review requires the registered original and camera')
    np.testing.assert_array_equal(pts,p['pts'])
    bindings={f.name:_sha256(f) for f in (flights,ground_reads,spin_reads)}
    if (bindings[flights.name]!=str(p['mass_height_flight_reads_sha256'])
            or bindings[spin_reads.name]!=str(p['mass_runner_reads_sha256'])
            or ('mass_height_ground_reads_sha256' in p and bindings[ground_reads.name]!=str(p['mass_height_ground_reads_sha256']))):
        raise ValueError('The mass curve and review use different filmed contacts')
    records=[json.loads(f.read_text(encoding='utf8')) for f in (flights,ground_reads,spin_reads)]
    for doc in records:
        if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Incorrect mass support review footage')
        np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    clock=p['mass_height_pts'];t=clock*float(p['time_base'][0])/p['time_base'][1]
    c=acceleration_controls(p['mass_height_position_m'],p['mass_height_velocity_m_s'],p['mass_height_acceleration_m_s2'],np.diff(t))
    low=minima(c);high=-minima(-c);on=np.ones(len(low),bool);air=[];g=9.80665
    extra=reg.with_name(str(p['mass_height_extra_flight_file'])) if 'mass_height_extra_flight_file' in p else None
    if extra is not None:bindings[extra.name]=_sha256(extra)
    for entry in filmed_flights(flights,extra,p):
        a,b=entry['off'][1],entry['on'][0]
        inside=(t[:-1]>=a-1e-8)&(t[1:]<=b+1e-8);on[inside]=False
        sub=np.arange(round(a*200),round(b*200)+1)/200
        state=model(sub)
        shoe=state['joints'][:,[7,8],None]+np.einsum('nsij,svj->nsvi',state['rotations'][:,[7,8]],equipment(p))
        clearance=shoe[:,:,:,2].min((1,2))
        air.append(dict(name=entry['name'],source_s=[a,b],intervals=int(inside.sum()),
                        takeoff_bracket_s=entry['off'],landing_bracket_s=entry['on'],
                        evidence=entry.get('evidence','filmed_contact_brackets'),
                        whole_shoe_minimum_m=float(clearance.min()),whole_shoe_peak_clearance_m=float(clearance.max()),
                        relative_angular_momentum_rms=angular_variation(model,sub)['relative_vector_rms'],
                        maximum_vertical_gravity_error_m_s2=float(max(abs(low[inside]+g).max(),abs(high[inside]+g).max()))))
    planted=[]
    for category,doc in zip(('jumps','spins'),records[1:]):
        for event in doc[category]:
            for hold in event['ground']:
                a,b=hold['range'];side=int(hold['side']=='right');step=p['time_base'][0]/p['time_base'][1]
                times=np.arange(round(a/step),round(b/step)+1,int(np.gcd.reduce(np.diff(p['pts'])))//4)*step
                rail=model(times)['skates'][:,side,3:,2].min(1)
                planted.append(dict(name=event['name'],side=hold['side'],source_s=[a,b],samples=len(times),
                                    minimum_steel_m=float(rail.min()),maximum_steel_m=float(rail.max())))
    supported=np.flatnonzero(on);worst=supported[np.argmin(low[on])]
    glides=[]
    if extra is not None:
        blade_edges=equipment(p)[:,14:]
        for event in floor_observations(extra)['ground']:
            a,b=event['range']
            times=np.arange(round(a*200),round(b*200)+1)/200
            pose=model(times)
            side=event.get('runner_side')
            feet=[('left','right').index(side)] if side is not None else [0,1]
            steel=pose['skates'][:,feet,3:,2].min((1,2))
            edges=pose['joints'][:,[7,8],2,None]+np.einsum('nsj,svj->nsv',pose['rotations'][:,[7,8],2],blade_edges)
            edge=edges[:,feet].min((1,2))
            observed=np.isin(np.rint(times*p['time_base'][1]/p['time_base'][0]).astype(np.int64),event['observed_pts'])
            if not observed.any():
                raise ValueError('No filmed blade exposure in the registered glide range')
            peak=np.argmax(edge)
            glides.append(dict(shot=event['shot'],source_s=[a,b],source_observed_pts=event['observed_pts'],runner_side=side,
                               minimum_steel_m=float(steel.min()),maximum_steel_m=float(steel.max()),
                               median_steel_m=float(np.median(steel)),samples=len(times),
                               peak_blade_edge_source_s=float(times[peak]),maximum_blade_edge_m=float(edge[peak]),
                               observed_blade_edge_m=edge[observed].tolist(),
                               observed_blade_edge_pts=np.rint(times[observed]*p['time_base'][1]/p['time_base'][0]).astype(np.int64).tolist()))
    report=dict(parameter_sha256=_sha256(path),source_sha256=str(p['source_sha256']),camera_sha256=str(p['camera_sha256']),
                reads_sha256=bindings[flights.name],read_files_sha256=bindings,intervals=len(low),
                support_intervals=len(supported),minimum_supported_vertical_acceleration_m_s2=float(low[on].min()),
                maximum_supported_vertical_acceleration_m_s2=float(high[on].max()),
                minimum_support_source_interval_s=t[worst:worst+2].tolist(),
                intervals_requiring_downward_ice_force=int(np.sum(low[on]<-g-1e-5)),
                confirmed_air=air,measured_runner_support=planted,additional_glide_support=glides)
    folder=path.with_suffix('');folder.mkdir(exist_ok=True)
    dump(folder/'continuous_mass_support_review.json',report)
    return report


def _sampled_surface_height(m,t):
    """Lowest posed skin or rigid skate point evaluated at arbitrary source times."""
    import torch
    from .body_prior import SMPLX_MODEL
    from .programme_world_motion import quat_matrices
    from .programme_world_player import equipment
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    p=m.packet;gear=equipment(p);rest=T(p['rest'])
    with np.load(SMPLX_MODEL) as z:
        shape=T(z['v_template']+np.einsum('vck,k->vc',z['shapedirs'][:,:,:10],p['betas']))
        basis=T(z['posedirs'].reshape(-1,486).T.copy());weights=T(z['weights'])
    ident=T(np.eye(3));low=[]
    with torch.inference_mode():
        for k in range(0,len(t),96):
            time=t[k:k+96];s=m(time);local=T(quat_matrices(m.rot(time)))
            row=T(s['rotations'][:,:,2]);jz=T(s['joints'][:,:,2])
            translate=jz-(row*rest).sum(2)
            transform=torch.cat((row,translate[:,:,None]),2)
            skin=shape+((local[:,1:]-ident).flatten(1)@basis).reshape(len(time),-1,3)
            mixed=weights@transform
            skin_z=((mixed[:,:,:3]*skin).sum(2)+mixed[:,:,3]).amin(1).cpu().numpy()
            hardware=s['joints'][:,[7,8],2,None]+np.einsum('nsj,svj->nsv',s['rotations'][:,[7,8],2],gear)
            low.extend(np.minimum(skin_z,hardware.min((1,2))))
    return np.asarray(low)


def review_support_geometry(reg,path,flights,*,subdivisions=1):
    """Locate modeled ice reactions with a visible gap below the entire body and skates."""
    from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
    from .programme_world_player import dump
    from .programme_seed import read_binding
    record,pts,_,_=read_binding(reg)
    m=ProgrammeMotion(path);sha=_sha256(path)
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    if cat.variants[0]['parameter_sha256']!=sha:raise ValueError('Wrong posed mesh for ice support')
    seq=CachedSequence.from_variant(cat,cat.variants[0]);np.testing.assert_array_equal(pts,m.packet['pts'])
    np.testing.assert_array_equal(pts,cat.pts)
    original=json.loads(flights.read_text(encoding='utf8'));t=m.times
    if original['source_sha256']!=record['source']['sha256'] or str(m.packet['camera_sha256'])!=record['camera']['sha256']:
        raise ValueError('Wrong filmed flights or camera for the contact check')
    excluded=np.zeros(len(t),bool)
    extra=reg.with_name(str(m.packet['mass_height_extra_flight_file'])) if 'mass_height_extra_flight_file' in m.packet else None
    events=filmed_flights(flights,extra,m.packet)
    for event in events:
        excluded|=(t>=event['off'][0]-.025)&(t<=event['on'][1]+.025)
    low=[];force=[]
    for start in range(0,len(t),128):
        sl=slice(start,start+128)
        low.extend(np.minimum(seq.vertices[sl,:,2].min(1),seq.state['gear'][sl,:,:,2].min((1,2))))
        force.extend(np.linalg.norm(m.com_acceleration(t[sl])+[0,0,9.80665],axis=1))
    low=np.asarray(low);force=np.asarray(force)
    reaction=(force>2.)&~excluded
    flagged=np.flatnonzero(reaction&(low>.020))
    intervals=[]
    for g in np.split(flagged,np.flatnonzero(np.diff(flagged)>1)+1):
        if not len(g):continue
        i=g[np.argmax(low[g])]
        intervals.append(dict(source_s=t[g[[0,-1]]].tolist(),frames=len(g),peak_source_s=float(t[i]),
                              peak_gap_m=float(low[i]),reaction_at_peak_m_s2=float(force[i])))
    report=dict(parameter_sha256=sha,camera_sha256=record['camera']['sha256'],source_sha256=original['source_sha256'],
                reads_sha256=_sha256(flights),native_frames=len(t),excluded_flight_and_transition_frames=int(excluded.sum()),
                minimum_specific_reaction_m_s2=2.,frames_by_minimum_gap_m={
                    str(h):int(np.sum(reaction&(low>h))) for h in (.01,.02,.05,.10)},intervals=intervals)
    if not isinstance(subdivisions,int) or subdivisions<1:
        raise ValueError('Expected a positive number of samples per exposure interval')
    if subdivisions>1:
        sample=np.r_[np.linspace(t[:-1],t[1:],subdivisions,endpoint=False,axis=1).ravel(),t[-1]]
        height=_sampled_surface_height(m,sample)
        np.testing.assert_allclose(height[::subdivisions],low,rtol=0,atol=.00015)
        reaction=np.concatenate([np.linalg.norm(m.com_acceleration(sample[k:k+256])+[0,0,9.80665],axis=1)
                                 for k in range(0,len(sample),256)])
        use=np.ones(len(sample),bool)
        for event in events:use&=(sample<event['off'][0]-.025)|(sample>event['on'][1]+.025)
        loaded=use&(reaction>2.)
        peak=np.flatnonzero(loaded)[np.argmax(height[loaded])] if loaded.any() else None
        sample_file=path.with_suffix('')/'mass_support_samples.npz'
        write_packet(sample_file,source_s=sample,body_and_gear_minimum_m=height,specific_reaction_m_s2=reaction,
                     outside_flight_brackets=use,parameter_sha256=sha,source_sha256=original['source_sha256'])
        report['between_exposures']=dict(subdivisions=subdivisions,samples=len(sample),
            maximum_spacing_s=float(np.diff(sample).max()),samples_by_minimum_gap_m={
                str(h):int(np.sum(loaded&(height>h))) for h in (.01,.02,.05,.10)},
            peak_loaded_gap_m=None if peak is None else float(height[peak]),
            peak_source_s=None if peak is None else float(sample[peak]),samples_sha256=_sha256(sample_file))
    dump(path.with_suffix('')/'mass_ground_contact_review.json',report)
    return report


def repair(out,path,flights,version):
    m=ProgrammeMotion(path);p=dict(m.packet);clock=p['mass_height_pts']
    t=clock*(float(p['time_base'][0])/p['time_base'][1]);dt=np.diff(t)
    doc=json.loads(flights.read_text(encoding='utf8'))
    if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Different source for airborne clearance')
    z=p['mass_height_position_m'].copy();v=p['mass_height_velocity_m_s'].copy();a=p['mass_height_acceleration_m_s2'].copy()
    supported=np.ones(len(dt),bool)
    for e in doc['flights']:
        supported&=~((t[:-1]>=e['off'][1]-1e-7)&(t[1:]<=e['on'][0]+1e-7))
    controls=acceleration_controls(z,v,a,dt);prior=minima(controls);bad=np.flatnonzero(supported&(prior<-9.80665-1e-5));changes=[]
    for group in np.split(bad,np.flatnonzero(np.diff(bad)>22)+1):
        if not len(group):continue
        first=max(0,group[0]-8);last=min(len(dt),group[-1]+9);ix=np.arange(first,last+1);intervals=ix[:-1]
        h=dt[intervals];N=len(ix);Z=z[ix];V=v[ix];acc=a[intervals].copy()
        acc[supported[intervals]]=np.maximum(acc[supported[intervals]],-9.799)
        u=np.linspace(0.,1.,65)
        cubic=np.stack(((1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3))
        def evaluated(z_k,v_k,a_k):
            return (acceleration_controls(z_k,v_k,a_k,h)@cubic).ravel()
        base=evaluated(Z,V,acc)
        # Normalize decisions to millimetres and centimes/sec for conditioning.
        cols=[]
        for i in range(2*N):
            dz=np.zeros(N);dv=np.zeros(N)
            if i<N:dz[i]=.001
            else:dv[i-N]=.01
            cols.append(evaluated(dz,dv,np.zeros_like(acc)))
        A=np.stack(cols,axis=1);sel=np.repeat(supported[intervals],len(u));A=A[sel];raw=base[sel]
        eye=np.eye(2*N);zero=np.zeros_like(A)
        system=np.vstack((np.c_[-A,zero],np.c_[A,zero],np.c_[eye,-eye],np.c_[-eye,-eye]))
        rhs=np.r_[raw+9.799,np.maximum(raw,35.)-raw,np.zeros(4*N)]
        bounds=[(0.,0.) if k in (0,N-1) or clock[i] in p['pts'] else (-.5,.5) for k,i in enumerate(ix)]
        bounds += [(0,0)]+[(-12,12)]*(N-2)+[(0,0)]+[(0,None)]*(2*N)
        sol=linprog(np.r_[np.zeros(2*N),np.full(N,6.),np.ones(N)],A_ub=system,b_ub=rhs,bounds=bounds,method='highs')
        if not sol.success:raise ValueError('Cannot reconcile vertical mass at '+str(t[group[0]]))
        dz=sol.x[:N]*.001;dv=sol.x[N:2*N]*.01
        z[ix]+=dz;v[ix]+=dv;a[intervals]=acc
        changes.append(dict(source_s=t[[first,last]].tolist(),before=float(prior[group].min()),max_knot_change_mm=float(abs(dz).max()*1000),max_velocity_change_m_s=float(abs(dv).max())))
    after=minima(acceleration_controls(z,v,a,dt))
    if after[supported].min()<-9.80665-1e-5:raise ValueError('Unresolved negative support force')
    p.update(mass_height_position_m=z,mass_height_velocity_m_s=v,mass_height_acceleration_m_s2=a,height_support_parent_sha256=_sha256(path))
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as data:write_packet(dest.with_name(version+'_phase.npz'),**dict(data))
    log(out,'vertical_bernstein_support_minimum',path=str(dest),parent=_sha256(path),analysed_intervals=int(supported.sum()),
        minimum_before_m_s2=float(prior[supported].min()),minimum_after_m_s2=float(after[supported].min()),adjustments=changes)
    return dest

