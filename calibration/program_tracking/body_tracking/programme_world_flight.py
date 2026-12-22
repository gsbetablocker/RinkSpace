"""Source-bracketed flight transitions from the continuous bilateral blade and COM curves."""
import numpy as np
from scipy.optimize import minimize_scalar


def registered_event(fn, event):
    names = list(fn.packet.get('filmed_jump_names', ()))
    if event['name'] not in names:
        return event
    index = names.index(event['name'])
    brackets = fn.packet['filmed_jump_brackets_s'][index]
    times = fn.packet['filmed_jump_transitions_s'][index]
    if not (brackets[0,0] <= times[0] <= brackets[0,1] < brackets[1,0] <= times[1] <= brackets[1,1]):
        raise ValueError('Jump transition falls outside its source bracket')
    return dict(event, takeoff=brackets[0].tolist(), landing=brackets[1].tolist(),
                source_transition_s=times.tolist())


def edge(fn, interval, direction, foot=None, airborne=None, fixed_time=None):
    lo, hi = interval
    # Fit the observed support level and takeoff/landing slope together. The soft
    # contact baseline is local to the same blade, not z=0 or a hard height cutoff.
    samples = np.arange(lo-.15, hi+.151, .01)
    skates=fn(samples)['skates'][:,:,3:,2]
    bottom=skates.min(axis=(1,2)) if foot is None else skates[:,('left','right').index(foot)].min(axis=1)
    centre = (lo+hi)*.5
    if airborne is not None:
        # COM acceleration can locate a change of support when the departure
        # toe leaves after the other blade or the landing knee absorbs the load.
        # Estimate the airborne velocity from the unambiguous part of the jump.
        ca,cb=airborne;tref=.5*(ca+cb);core=np.linspace(ca,cb,17)
        core_y=fn(core)['com'][:,2]+.5*9.80665*(core-tref)**2
        dt=samples-tref;seen=fn(samples)['com'][:,2]+.5*9.80665*dt**2
    def profile(t, details=False):
        x = direction*(samples-t)
        ground = np.minimum(x, 0.)
        air = np.maximum(x, 0.)
        design = np.stack((np.ones_like(x),ground,air,air**2),axis=1)
        weights = np.exp(-.5*((samples-centre)/.13)**2)
        # Robustly predict the physical change of slope. Ridges penalize
        # implausible ground drift, flight curvature and a negative release speed.
        regs = np.diag([0.,.080,.008,.003])
        for _ in range(4):
            coeff = np.linalg.solve(design.T@(weights[:,None]*design)+regs.T@regs,
                                    design.T@(weights*bottom))
            err = design@coeff-bottom
            weights = np.exp(-.5*((samples-centre)/.13)**2)/np.maximum(1.,abs(err)/.027)
        objective = np.sum(weights*err**2)+np.sum((regs@coeff)**2)+.06*min(coeff[2],0)**2
        if airborne is not None:
            ground_scaled=ground/.16
            A=np.column_stack((np.ones_like(dt),dt,ground_scaled**2,ground_scaled**3))
            core_design=np.column_stack((np.ones_like(core),core-tref,0*core,0*core))
            all_A=np.vstack((A,core_design,np.diag([0.,0.,.022,.04])))
            all_y=np.r_[seen,core_y,np.zeros(4)];coef=np.linalg.lstsq(all_A,all_y,rcond=None)[0]
            objective+=2.4*(np.sum((all_A@coef-all_y)**2)+.002*min(coef[2],0)**2)
        if details:
            return dict(estimated_source_s=round(t,4),local_support_height_m=round(float(coeff[0]),4),
                        emerging_speed_m_s=round(float(coeff[2]),3),
                        model_rms_m=round(float(np.sqrt(np.average(err**2,weights=weights))),4),
                        bracket_edge=bool(min(hi-t,t-lo)<.003),blade=foot or 'bilateral minimum')
        return objective
    if fixed_time is not None:
        if not lo <= fixed_time <= hi:
            raise ValueError('Contact time outside filmed exposures')
        return fixed_time, dict(profile(fixed_time, True), timing='source steel and continuous motion')
    grid=np.linspace(lo,hi,25)
    best=int(np.argmin([profile(t) for t in grid]))
    refined=minimize_scalar(profile,bounds=(grid[max(0,best-1)],grid[min(24,best+1)]),method='bounded')
    time=float(min([lo,hi,refined.x],key=profile))
    return time,profile(time,True)


def dynamics(fn,event):
    event=registered_event(fn,event)
    core=(event['takeoff'][1],event['landing'][0])
    t0,t1=event.get('source_transition_s',(None,None))
    off,start=edge(fn,event['takeoff'],1,event.get('takeoff_foot'),core,t0)
    on,end=edge(fn,event['landing'],-1,event.get('landing_foot'),core,t1)
    times=np.linspace(off,on,101)
    com=fn(times)['com'];xy=com[-1,:2]-com[0,:2]
    interp=times-off;alpha=interp/(on-off)
    parabola=(1-alpha[:,None])*com[0]+alpha[:,None]*com[-1]
    parabola[:,2]+=.5*9.80665*interp*(on-times)
    difference=np.linalg.norm(parabola-com,axis=1)
    core=np.linspace(event['takeoff'][1],event['landing'][0],61)
    spread=angular_variation(fn,core)
    # Refine the highest sampled neighbourhood on the continuous mass curve.
    peak=int(np.argmax(com[:,2]))
    refined=minimize_scalar(lambda t: -fn([t])['com'][0,2],
                            bounds=(times[max(0,peak-1)],times[min(len(times)-1,peak+1)]),method='bounded')
    peak_time=max((off,on,float(refined.x)),key=lambda t:fn([t])['com'][0,2])
    rise=float(fn([peak_time])['com'][0,2]-com[0,2])
    return dict(takeoff=start,landing=end,com_apex_source_s=round(peak_time,5),
                observed_source_brackets_s=[event['takeoff'],event['landing']],
                airtime_s=round(on-off,4),com_horizontal_range_m=round(float(np.linalg.norm(xy)),3),
                com_rise_from_takeoff_m=round(rise,3),
                full_flight_ballistic_rms_m=round(float(np.sqrt(np.mean(difference**2))),4),
                full_flight_ballistic_max_m=round(float(difference.max()),4),angular_momentum=spread)


def angular_variation(fn,times):
    if hasattr(fn,'specific_angular_momentum'):
        return fn.specific_angular_momentum(times)
    from .programme_world_player import equipment
    from .segment_mass_proxy import tetraVolumeProperties
    from .centroidal_physics_diagnostics import centroidal_momentum
    state,v,omega,_=fn.velocities(times);source=fn.packet
    ids=source['mass_ids'];offset=source['mass_offsets'];mass=source['mass_fraction'];inertia=source['mass_inertia']
    if ('relative_mass_per_skate' not in source and
            'skate_relative_mass_assumed' not in source):
        gear=[tetraVolumeProperties(x) for x in equipment(source)]
        ids=np.r_[ids,7,8];offset=np.vstack([offset,*[g[1] for g in gear]])
        inertia=np.concatenate([inertia,np.stack([g[2] for g in gear])])
        mass=np.r_[mass,.02,.02]/1.04
    R=state['rotations'][:,ids];lever=(R@offset[:,:,None]).squeeze(-1)
    vel=v[:,ids]+np.cross(omega[:,ids],lever)
    out=centroidal_momentum(centres_world_m=state['joints'][:,ids]+lever,velocity_world_mps=vel,
                            rotation_world_from_segment=R,omega_world_radps=omega[:,ids],
                            segment_mass_fractions=mass,unit_mass_inertia_segment_m2=inertia)
    H=out['specific_angular_momentum_world_m2ps'];middle=H.mean(0)
    return dict(mean_world_m2_s=middle.round(4).tolist(),relative_vector_rms=float(
        np.sqrt(np.mean(np.sum((H-middle)**2,axis=1)))/max(np.linalg.norm(middle),1e-8)),
        relative_mass_per_skate=float(np.asarray(source.get('relative_mass_per_skate',
                            source.get('skate_relative_mass_assumed',.02))).ravel()[0]))
