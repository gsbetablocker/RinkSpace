"""Constrain vertical whole-system acceleration while retaining source and ice contacts."""
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack

from .action_clip_input import _sha256
from .programme_boot_ground import heights
from .programme_seed import write_packet, log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def translation_matrices(times, fractions, *, quarters=False):
    """Height and acceleration for cubic Hermite knots and a zero-tangent midpoint bump."""
    dt = np.diff(times)
    n = len(times)
    interval = np.repeat(np.arange(n-1), len(fractions))
    u = np.tile(fractions, n-1)
    h = dt[interval]
    cols = np.stack((interval, interval+1, n+interval, n+interval+1, 2*n+interval), axis=1)
    rows = np.repeat(np.arange(len(u)), 5)
    def matrix(terms):
        return coo_matrix((np.stack(terms, axis=1).ravel(), (rows, cols.ravel())),
                          shape=(len(u), 3*n-1)).tocsr()
    pos = matrix([1-3*u*u+2*u**3, 3*u*u-2*u**3, h*(u-2*u*u+u**3),
                  h*(u**3-u*u), 16*u*u*(1-u)**2])
    acc = matrix([(12*u-6)/h**2, (6-12*u)/h**2, (6*u-4)/h,
                  (6*u-2)/h, 32*(1-6*u+6*u*u)/h**2])
    if quarters:
        from .programme_world_motion import quarter_translation_basis
        pos_blocks=[pos];acc_blocks=[acc]
        for poly in quarter_translation_basis():
            shape=(len(u),n-1);idx=(np.arange(len(u)),interval)
            pos_blocks.append(coo_matrix((poly(u),idx),shape=shape))
            acc_blocks.append(coo_matrix((poly.deriv(2)(u)/h**2,idx),shape=shape))
        pos=hstack(pos_blocks,format='csr');acc=hstack(acc_blocks,format='csr')
    return pos, acc


def review(path, flights, *, choreography=None):
    motion=ProgrammeMotion(path)
    doc=json.loads(flights.read_text(encoding='utf8'))
    source=str(motion.packet['source_sha256'])
    if doc['source_sha256']!=source:
        raise ValueError('Gravity review uses flight brackets from a different original')
    np.testing.assert_array_equal(doc['time_base'],motion.packet['time_base'])
    times=motion.times
    fractions=np.r_[1e-7,(np.arange(16)+.5)/16,1-1e-7]
    sample=(times[:-1,None]+np.diff(times)[:,None]*fractions).ravel()
    vertical=np.concatenate([motion.com_acceleration(sample[i:i+256])[:,2] for i in range(0,len(sample),256)])
    minimum=vertical.reshape(len(times)-1,len(fractions)).min(1)
    air=np.zeros(len(minimum),bool)
    for event in doc['flights']:
        air|=(times[:-1]>=event['off'][1]-1e-8)&(times[1:]<=event['on'][0]+1e-8)
    supplement={}
    if choreography is not None:
        evidence=json.loads(choreography.read_text(encoding='utf8'))
        referenced=_sha256(choreography)
        if referenced!=str(motion.packet['step_action_source_sha256']) or evidence['source_sha256']!=source:
            raise ValueError('Different source for the choreographic flight')
        off,on=map(float,motion.packet['choreographic_flight_seconds'])
        observed=evidence['split_jump_brackets']
        if not (observed['off'][0]<=off<=observed['off'][1] and observed['on'][0]<=on<=observed['on'][1]):
            raise ValueError('Fitted flight outside the source brackets')
        air|=(times[:-1]>=off-1e-8)&(times[1:]<=on+1e-8)
        supplement=dict(choreographic_source_sha256=referenced,choreographic_flight_brackets=observed,
                        fitted_choreographic_flight_s=[off,on])
    def interval_summary(mask):
        result=[]
        for limit in (-9.80665,-15.,-30.):
            indices=np.flatnonzero(mask&(minimum<limit))
            groups=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
            worst=sorted((float(minimum[g].min()),float(times[g[0]]),float(times[g[-1]+1])) for g in groups if len(g))
            result.append(dict(limit_m_s2=limit,intervals=len(indices),groups=len(worst),worst=worst[:20]))
        return result
    z=motion(times)['com'][:,2]
    span={}
    for lag in (1,2,3,5):
        left=times[lag:-lag]-times[:-2*lag];right=times[2*lag:]-times[lag:-lag]
        acc=2*((z[2*lag:]-z[lag:-lag])/right-(z[lag:-lag]-z[:-2*lag])/left)/(left+right)
        span[str(round(np.median(left)*1000))]=dict(min_m_s2=float(acc.min()),below_minus_g=int((acc < -9.80665).sum()),
                                                    near_worst_source_s=float(times[lag+np.argmin(acc)]))
    report=dict(parameter_sha256=_sha256(path),source_sha256=source,reads_sha256=_sha256(flights),
                samples=len(sample),native_intervals=len(minimum),finite_difference_half_span_ms=span,
                interval_minima=interval_summary(np.ones(len(minimum),bool)),
                outside_confirmed_air=interval_summary(~air),confirmed_air_native_intervals=int(air.sum()),**supplement)
    (path.with_suffix('')/'gravity_review.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report




def fit(reg, out, path, flights, contacts, version, *, refine=False,plants=None,quarters=False,
        repair_floor=False,glide_reads=None,named_leg_support=None):
    record, pts, _, cam = calibration(reg)
    fn = ProgrammeMotion(path)
    p = fn.packet
    np.testing.assert_array_equal(pts, p['pts'])
    source = record['source']['sha256']
    if str(p['source_sha256']) != source or str(p['camera_sha256']) != record['camera']['sha256']:
        raise ValueError('Source or camera mismatch in gravity fit')
    docs = [json.loads(file.read_text(encoding='utf8')) for file in [flights, *contacts]]
    if any(doc['source_sha256'] != source for doc in docs):
        raise ValueError('Different source in photographed contact timings')
    times = fn.times
    subdivisions=32 if refine else 16
    fractions = np.r_[1e-7, np.arange(1,subdivisions)/subdivisions, 1-1e-7]
    t = times[:-1,None]+np.diff(times)[:,None]*fractions
    flat = t.ravel()
    az = np.concatenate([fn.com_acceleration(flat[i:i+256])[:,2] for i in range(0,len(flat),256)]).reshape(t.shape)
    shell, steel, _ = heights(fn, flat)
    floor = np.minimum(shell.min(1), steel.min(1)).reshape(t.shape)
    airborne = np.zeros(len(t), bool)
    for e in docs[0]['flights']:
        a,b = e['off'][1], e['on'][0]
        airborne |= (times[:-1] >= a-1e-8) & (times[1:] <= b+1e-8)
    protected = np.zeros(t.shape, bool)
    for doc in docs[1:]:
        for segment in doc.get('knee_contacts', []):
            a,b = segment['range']
            protected |= (t >= a) & (t <= b)
        for key in ('hand_on_ice_s','knee_on_ice_s'):
            interval = doc.get(key)
            if isinstance(interval,list) and len(interval)==2 and all(isinstance(x,(float,int)) for x in interval):
                protected |= (t>=interval[0]) & (t<=interval[1])
    scale = cam.info['metres_per_scene_unit']
    sensitivity = []
    for start in range(0,len(times),128):
        rows = np.arange(start,min(start+128,len(times)))
        state = fn(times[rows])
        points = np.concatenate((state['joints'][:,:22],state['skates'].reshape(len(rows),12,3)),axis=1)
        _, jac = cam.with_jacobian(points/scale,rows)
        sensitivity.extend(np.linalg.norm(jac[:,:,:,2]/scale,axis=2).max(1))
    pixel = np.interp(flat,times,sensitivity).reshape(t.shape)
    bound = np.minimum(.022,(3. if refine else 2.5)/np.maximum(1,pixel))
    lower = np.maximum(-bound,np.minimum(0,-.0034-floor))
    upper = np.where(floor<=.012,np.minimum(bound,.0035),bound)
    if repair_floor:
        # A support-force correction can also remove an existing small
        # penetration. Use the same continuous translation and floor limits
        # in both constraints instead of applying successive vertical lifts.
        below = floor < -.0048
        lower[below] = np.maximum(lower[below],-.0034-floor[below])
    if refine:
        # A further subframe correction may not lift an already elevated
        # stance or spend the same near-ice clearance a second time.
        upper=np.where(floor<.015,np.minimum(upper,np.maximum(0,.004-floor)),upper)
    lower[protected] = np.maximum(lower[protected],-.0008)
    upper[protected] = np.minimum(upper[protected],.0008)
    support_sections=[]
    if plants is not None:
        plant_doc=json.loads(plants.read_text(encoding='utf8'))
        if plant_doc['source_sha256']!=source or str(p['plant_ground_reads_sha256'])!=_sha256(plants):
            raise ValueError('Force fit uses different planted skate observations')
        for event in plant_doc['jumps']:
            for contact in event['ground']:
                support_sections.append((*contact['range'],contact['side'],False))
    if glide_reads is not None:
        glides=json.loads(glide_reads.read_text(encoding='utf8'))
        if glides['source_sha256']!=source or _sha256(glide_reads)!=str(p['glide_source_sha256']):
            raise ValueError('Glide support belongs to another source or fit')
        for shot,side in sorted({(q['shot'],q['foot']) for q in glides['samples']}):
            ticks=sorted(q['pts'] for q in glides['samples'] if (q['shot'],q['foot'])==(shot,side))
            seconds=np.asarray(ticks)*p['time_base'][0]/p['time_base'][1]
            for group in np.split(seconds,np.flatnonzero(np.diff(seconds)>.4)+1):
                support_sections.append((group[0],group[-1],side,False))
        for drag in glides.get('drag_contacts',[]):
            support_sections.append((*drag['range'],drag['foot'],True))
    if named_leg_support is not None:
        role=json.loads(named_leg_support.read_text(encoding='utf8'))
        if role['source_sha256']!=source or _sha256(named_leg_support)!=str(p['knee_roles_sha256']):
            raise ValueError('The named supporting leg belongs to another film or motion')
        support_sections.append((*role['named_source_s'],role['support'],False))
    heights_by_side=steel.reshape(*t.shape,2)
    shell_by_side=shell.reshape(*t.shape,2)
    for a,b,side,include_shell in support_sections:
        on=(t>=a-1e-8)&(t<=b+1e-8)
        height=heights_by_side[:,:,('left','right').index(side)][on]
        if include_shell:
            height=np.minimum(height,shell_by_side[:,:,('left','right').index(side)][on])
        upper[on]=np.minimum(upper[on],np.maximum(0,.0025-height))
        lower[on]=np.maximum(lower[on],np.minimum(0,-.0025-height))
    dp = np.zeros(len(times)); dv = dp.copy(); mid = dp[:-1].copy()
    quarts=np.zeros((len(t),2))
    groups = []; g = 9.80665
    valid=np.arange(len(t)) if refine else np.flatnonzero(~airborne)
    for area in np.split(valid,np.where(np.diff(valid)>1)[0]+1):
        # The higher-order basis is used to correct actual negative support
        # forces. Joining all nearly ballistic but feasible intervals into
        # the same LP also perturbs distant source-supported motion.
        needs=(np.min(az,axis=1)<(-g if quarters else -g-.006))&~airborne
        if repair_floor:
            needs|=(floor.min(1)<-.0048)&~airborne
        if refine:
            # The velocity on departure need not be fixed by the original
            # fitted endpoint heights. An affine translation of the whole
            # airborne core preserves its measured acceleration exactly.
            air=np.flatnonzero(airborne)
            for core in np.split(air,np.where(np.diff(air)>1)[0]+1):
                if len(core) and needs[max(0,core[0]-20):min(len(needs),core[-1]+21)].any():
                    needs[core]=True
        bad=area[needs[area]]
        for group in np.split(bad,np.flatnonzero(np.diff(bad)>20)+1):
            if not len(group):continue
            lo = max(int(area[0]),int(group[0])-10); hi = min(int(area[-1]),int(group[-1])+10)
            rows = np.arange(lo,hi+2); sl = slice(lo,hi+1); n = len(rows)
            P,A = translation_matrices(times[rows],fractions,quarters=quarters)
            # Local corrections and their derivatives join exactly, including next to flights.
            k = P.shape[1]; num = n-1
            repeat = csr_matrix((np.ones(P.shape[0]),(np.arange(P.shape[0]),np.repeat(np.arange(num),len(fractions)))),shape=(P.shape[0],num))
            ident = eye(k,format='csr')
            def assemble(left,absolute=None,slack=None,maximum=None):
                nr = left.shape[0]
                return hstack((left,csr_matrix((nr,k)) if absolute is None else absolute,
                               csr_matrix((nr,num)) if slack is None else slack,
                               csr_matrix((nr,1)) if maximum is None else maximum),format='csr')
            raw = az[sl].ravel()
            mat = vstack([assemble(-A,slack=-repeat),assemble(A),
                          assemble(P),assemble(-P),assemble(ident,-ident),assemble(-ident,-ident),
                          assemble(csr_matrix((num,k)),slack=eye(num),maximum=-np.ones((num,1)))],format='csr')
            air_mask=np.repeat(airborne[sl],len(fractions))
            rhs = np.r_[np.where(air_mask,0,raw+9.77),np.maximum(38,raw)-raw,
                        upper[sl].ravel(),-lower[sl].ravel(),np.zeros(2*k+num)]
            eq=None; eq_rhs=None
            if np.any(air_mask):
                # Five distinct roots suffice for the quartic acceleration
                # including quarter controls. Three suffice for the midpoint basis.
                select=np.zeros(t[sl].shape,bool)
                select[:,np.linspace(0,len(fractions)-1,5 if quarters else 3).astype(int)]=True
                eq=assemble(A[air_mask&select.ravel()]);eq_rhs=np.zeros(eq.shape[0])
            if refine:
                mat=vstack([mat,assemble(-A)],format='csr')
                rhs=np.r_[rhs,raw-np.minimum(raw,-9.77)]
            offsets=k-2*n
            bounds=[(-.023,.023)]*n+[(-2.,2.)]*n+[(-.015,.015)]*offsets
            for b in (0,n-1,n,2*n-1):bounds[b]=(0,0)
            costs=np.r_[np.zeros(k),np.full(n,2.),np.full(n,.05),np.full(offsets,2.),np.ones(num),max(1.,num*.15)]
            result=linprog(costs,A_ub=mat,b_ub=rhs,A_eq=eq,b_eq=eq_rhs,
                           bounds=bounds+[(0,None)]*(k+num+1),method='highs')
            if not result.success:
                interval=times[rows[[0,-1]]].tolist()
                log(out,'vertical_force_fit_failed',parent_sha256=_sha256(path),version=version,
                    source_s=interval,solver_message=result.message)
                raise RuntimeError(f'Vertical force fit failed over source seconds {interval}: {result.message}')
            x=result.x[:k];dp[rows]=x[:n];dv[rows]=x[n:2*n];mid[sl]=x[2*n:2*n+num]
            if quarters:quarts[sl]=x[2*n+num:].reshape(2,num).T
            after=raw+A@x
            groups.append(dict(source_s=times[rows[[0,-1]]].tolist(),min_before=float(raw.min()),min_after=float(after.min()),
                               max_image_shift_px=float(np.max(np.abs(P@x)*pixel[sl].ravel()))))
    root=p['pelvis_world_m'].copy();root[:,2]+=dp
    tangent=p.get('pelvis_velocity_offset_m_s',np.zeros_like(root)).copy()
    tangent[:,2]+=dv-np.gradient(dp,times,edge_order=2)
    middle=p.get('pelvis_midpoint_offset_m',np.zeros_like(root[:-1])).copy();middle[:,2]+=mid
    dest=path.with_name(version+'.npz')
    update=dict(p,pelvis_world_m=root,pelvis_velocity_offset_m_s=tangent,pelvis_midpoint_offset_m=middle,
                gravity_parent_sha256=_sha256(path),gravity_flight_sha256=_sha256(flights))
    if quarters:
        quarter=p.get('pelvis_quarter_offset_m',np.zeros((len(t),2,3))).copy()
        quarter[:,:,2]+=quarts;update['pelvis_quarter_offset_m']=quarter
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'whole_motion_vertical_force',parameter_sha256=_sha256(dest),groups=groups)
    return dest
