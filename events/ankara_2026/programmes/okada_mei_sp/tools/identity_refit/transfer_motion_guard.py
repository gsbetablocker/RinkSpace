"""Remove unsupported short reversals introduced by fitting blade contact to individual frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, distance_transform_edt

from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve, _exp, _log
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from compare import bind, ranges
from joint_source_objective import material_points
from opening_support import samples
from source_joint_refit import POLICY, log, save
from source_review import digest


def emit_path(ref, curve, times):
    ref.absolute_curve = curve
    ends = material_points(ref.binding)[[3, 4]]
    pieces = []
    for start in range(0, len(times), 1800):
        t = times[start:start+1800]
        state = fk_state(ref, ref.at(t), np.zeros((len(t),69)))
        pieces.append((state['O'][:,:,None]+np.einsum('nfij,kj->nfki',state['R'],ends))*ref.binding.ratio)
    return np.concatenate(pieces)


def impulses(xyz):
    accel = np.linalg.norm(np.diff(xyz, 2, axis=0)*400**2, axis=-1).max(2)
    # Detect direction reversals over two adjacent 20 ms intervals. Ignore a
    # momentarily stationary endpoint whose direction is poorly defined.
    first = (xyz[8:-8]-xyz[:-16])*50.
    last = (xyz[16:]-xyz[8:-8])*50.
    speeds = np.minimum(np.linalg.norm(first,axis=-1),np.linalg.norm(last,axis=-1))
    cosine = (first*last).sum(-1)/np.maximum(1.e-7,np.linalg.norm(first,axis=-1)*np.linalg.norm(last,axis=-1))
    turn = np.zeros_like(accel,dtype=bool)
    turn[7:-7] = ((cosine<-.18)&(speeds>.8)).any(2)
    return accel,turn


def run(prepared, parent, warm, timeline, output, alternate=None):
    output.mkdir(exist_ok=True,parents=True)
    log(output,'start',parent=str(parent),warm=str(warm),timeline=str(timeline))
    ref,cam,_,_,packet=bind(prepared,warm/'source.json',warm/'candidate.npz')
    with np.load(parent/'candidate.npz') as z:
        base=curve_from_packet(z)
    current=curve_from_packet(packet)
    np.testing.assert_array_equal(base.knots,current.knots)
    pts=ref.p['pts']
    start=pts[0]/12800
    t=np.arange((len(pts)-1)*8+1)/400.
    shots=cam.shot_ids[np.minimum(np.rint(t*50).astype(int),len(pts)-1)]
    same=shots[2:]==shots[:-2]
    review=json.loads(timeline.read_text('utf8'))
    assert digest(warm/'source.json')==str(packet['source_evidence_sha256'])
    source=json.loads((warm/'source.json').read_text('utf8'))
    source['transfer_temporal_review']=dict(warm=digest(warm/'candidate.npz'),reference=digest(parent/'candidate.npz'),
        timeline=digest(timeline),sample_hz=400,guard='Fixed heel and toe acceleration and two-sided 20ms direction; only the fit increment may be damped.')
    if alternate is not None:
        # Two source-identified support periods regressed in the coupled fit.
        # Use continuous rotations from the better full-body trajectories through
        # each window, including neighbours; inspect the physical speeds again below.
        records=[]
        stamps=(current.knots[1:-3]+current.knots[2:-2]+current.knots[3:-1])/3+start
        q=json.loads((warm/'transfer_checks.json').read_text('utf8'))
        altq=json.loads((alternate/'transfer_checks.json').read_text('utf8'))
        assert q['after']==digest(warm/'candidate.npz') and altq['after']==digest(alternate/'candidate.npz')
        for a,b,folder in [(67.10,67.24,alternate),(149.92,150.34,parent)]:
            row=next(v for v in q['stance'] if v['first_pts']==round(a*12800) and v['last_pts']==round(b*12800))
            altrow=next(v for v in altq['stance'] if v['first_pts']==row['first_pts'])
            slip=altrow['measured']['side'][1] if folder==alternate else row['measured']['side'][0]
            assert slip<row['measured']['side'][1]
            with np.load(folder/'candidate.npz') as alt:
                route=curve_from_packet(alt)
            np.testing.assert_equal(current.knots,route.knots)
            u=np.clip(1.-np.maximum.reduce([a-.12-stamps,stamps-(b+.12),stamps*0])/.50,0.,1.)
            blend=u**3*(10-15*u+6*u**2);ix=blend>0
            p=current.position_controls.copy();r=current.rotation_controls.copy()
            p[ix]+=blend[ix,None]*(route.position_controls[ix]-p[ix])
            inc=_log(r[ix].swapaxes(-1,-2)@route.rotation_controls[ix])
            r[ix]=r[ix]@_exp(blend[ix,None,None]*inc)
            exact=blend==1.;p[exact]=route.position_controls[exact];r[exact]=route.rotation_controls[exact]
            nxt=AbsoluteMotionCurve(current.knots,p,r,current.edge_reference_quaternion)
            nxt.check_continuous_edge_update(current);current=nxt
            records.append(dict(seconds=[a,b],foot=row['foot'],donor=digest(folder/'candidate.npz'),
                                formerly=row['measured']['side'][1],donor_transverse_p95_mps=slip))
        source['transfer_temporal_review']['recovered_source_windows']=records
        log(output,'recovered_two_source_windows',segments=records)
    (output/'source.json').write_text(json.dumps(source,ensure_ascii=False,separators=(',',':')),'utf8')
    reference=emit_path(ref,base,t)
    before,old_reverse=impulses(reference)
    nearby=maximum_filter1d(before,33,axis=0)
    allowed=np.maximum(45.,np.minimum(nearby*1.55+9.,nearby+28.))
    old_reverse=maximum_filter1d(old_reverse.astype('u1'),33,axis=0).astype(bool)
    g=(base.knots[1:-3]+base.knots[2:-2]+base.knots[3:-1])/3
    delta_p=current.position_controls-base.position_controls
    delta_r=_log(base.rotation_controls.swapaxes(-1,-2)@current.rotation_controls)
    values=np.concatenate([delta_p[:,None],delta_r],axis=1)
    fixed=np.zeros(len(g),bool)
    fixed[np.unique(base.basis_sparse(samples(ref,POLICY)).indices)]=True
    for row in review['flight_interiors']:
        mask=(pts>=row['first_pts'])&(pts<=row['last_pts'])
        fixed[np.unique(base.basis_sparse(ref.times[mask]).indices)]=True
    # These controls coincide numerically; keep their original update intact.
    knots=np.unique(base.knots[3:-3]);width=np.diff(knots)
    small=width<=64*np.spacing(np.maximum(1.,abs(knots[:-1])))
    if small.any():
        fixed[np.unique(base.basis_sparse(knots[:-1][small]+width[small]*.5).indices)]=True
    flat=values.reshape(len(g),-1);spaced=np.arange(len(pts)*4+1)/200.
    regular=np.stack([np.interp(spaced,g,v) for v in flat.T],1)
    gshot=cam.shot_ids[np.clip(np.rint(g*50).astype(int),0,len(pts)-1)]
    gidx=np.clip(np.rint(g*400).astype(int)-1,0,len(t)-3)
    anchor=values.copy();accepted=current;best_curve=current;best=np.inf;record=[]
    for it,(sigma,retain) in enumerate([(.075,1.),(.105,.92),(.13,.76),(.15,.44),(.17,.10),(.20,0.)]):
        xyz=emit_path(ref,accepted,t)
        acc,reverse=impulses(xyz)
        high=(acc>allowed)&same[:,None]
        wrong=reverse&~old_reverse&(acc>32.)&same[:,None]
        flagged=(high|wrong).any(1)
        weight=np.maximum(acc-allowed,0.)*same[:,None]+12*wrong
        score=float(np.sum(weight**2))
        log(output,'trajectory_check',iteration=it,flagged_subframes=int(flagged.sum()),excess_energy=score)
        if it==0:initial=acc.copy();initial_wrong=wrong.copy()
        if score>=best*.998:
            accepted=best_curve
            if record:record.pop()
            break
        best=score;best_curve=accepted
        if not flagged.any():break
        # Smooth the increment on physical time, independently in each camera shot.
        # Exact original pose and sources remain available throughout the process.
        smooth=np.zeros_like(flat);blend=np.zeros(len(g))
        for sid in np.unique(gshot):
            ig=np.flatnonzero(gshot==sid);current_shot=shots[1:-1]==sid
            hit=flagged&current_shot
            if not hit.any():continue
            grid=np.where((spaced>=max(0.,g[ig[0]]-.003))&(spaced<=g[ig[-1]]+.003))[0]
            filtered=gaussian_filter1d(regular[grid],sigma*200,axis=0,mode='nearest')
            smooth[ig]=np.stack([np.interp(g[ig],spaced[grid],v) for v in filtered.T],axis=1)
            dist=distance_transform_edt(~hit)[gidx[ig]]/400.
            u=np.clip((.60-dist)/.40,0.,1.)
            blend[ig]=u**3*(10-15*u+6*u**2)
        blend[fixed]=0.
        nxt=anchor+blend[:,None,None]*(retain*smooth.reshape(values.shape)-anchor)
        b=blend>0
        pos=accepted.position_controls.copy();rot=accepted.rotation_controls.copy()
        pos[b]=base.position_controls[b]+nxt[b,0]
        rot[b]=base.rotation_controls[b]@_exp(nxt[b,1:])
        trial=AbsoluteMotionCurve(base.knots,pos,rot,base.edge_reference_quaternion)
        trial.check_continuous_edge_update(accepted)
        anchor=nxt;accepted=trial
        record.append(dict(sigma_s=sigma,retain_increment=retain,affected_controls=int(b.sum())))
    final,new_reverse=impulses(emit_path(ref,accepted,t))
    final_wrong=new_reverse&~old_reverse&(final>32.)&same[:,None]
    if np.sum((np.maximum(final-allowed,0.)*same[:,None]+12*final_wrong)**2)>best:
        accepted=best_curve
        if record:record.pop()
        final,new_reverse=impulses(emit_path(ref,accepted,t))
    # Near a nonuniform knot, smoothing at control locations can simply move a
    # pulse to the next control. Back off the spatial correction of all linked
    # segments together, checking the resulting physical trajectory every time.
    while True:
        wrong=new_reverse&~old_reverse&(final>32.)&same[:,None]
        excess=np.maximum(final-allowed,0.)*same[:,None]
        score=float(np.sum((excess+12*wrong)**2))
        hit=((excess>0)|wrong).any(1)
        if not hit.any():break
        p=accepted.position_controls-base.position_controls
        r=_log(base.rotation_controls.swapaxes(-1,-2)@accepted.rotation_controls)
        for retain,width in ((.64,.65),(.35,.95),(0.,1.55)):
            gain=np.ones(len(g))
            for sid in np.unique(gshot):
                markers=hit&(shots[1:-1]==sid)
                if not markers.any():continue
                at=np.flatnonzero(gshot==sid)
                dist=distance_transform_edt(~markers)[gidx[at]]/400.
                u=np.clip((width+.16-dist)/width,0.,1.)
                gain[at]-=(1-retain)*u**3*(10-15*u+6*u**2)
            gain[fixed]=1.
            ix=gain<1.
            newp=accepted.position_controls.copy();newr=accepted.rotation_controls.copy()
            newp[ix]=base.position_controls[ix]+p[ix]*gain[ix,None]
            newr[ix]=base.rotation_controls[ix]@_exp(r[ix]*gain[ix,None,None])
            trial=AbsoluteMotionCurve(base.knots,newp,newr,base.edge_reference_quaternion)
            trial.check_continuous_edge_update(accepted)
            a,reverse=impulses(emit_path(ref,trial,t))
            wrong=reverse&~old_reverse&(a>32.)&same[:,None]
            newscore=float(np.sum((np.maximum(a-allowed,0.)*same[:,None]+12*wrong)**2))
            if newscore<score*.995:
                final,new_reverse,accepted=a,reverse,trial
                record.append(dict(retain_increment=retain,shoulder_s=width,affected_controls=int(ix.sum())))
                log(output,'local_temporal_backoff',before=score,after=newscore,retain_increment=retain)
                break
        else:break
    after_reverse=new_reverse&~old_reverse&(final>32.)&same[:,None]
    focus=(initial>allowed)|initial_wrong
    compared=[]
    for run in ranges((focus.any(1)&same),np.rint((start+t[1:-1])*12800).astype(int)):
        use=(start+t[1:-1]>=run['first_pts']/12800-.00005)&(start+t[1:-1]<=run['last_pts']/12800+.00005)
        idx=np.where(use[:,None]&focus)
        if not len(idx[0]):continue
        pk=np.argmax(initial[idx]);i,f=idx[0][pk],idx[1][pk]
        compared.append(dict(pts=run['first_pts'],end_pts=run['last_pts'],peak_s=round(float(start+t[i+1]),4),foot=int(f),
            baseline=float(before[i,f]),contact_fit=float(initial[i,f]),after=float(final[i,f])))
    result=dict(stages=record,segments=compared,originally_flagged_subframes=int((focus.any(1)&same).sum()),
        remaining_flagged_subframes=int((((final>allowed)|after_reverse).any(1)&same).sum()),
        before_reversals=int(initial_wrong.any(1).sum()),after_reversals=int(after_reverse.any(1).sum()))
    (output/'temporal_review.json').write_text(json.dumps(result,indent=1),'utf8')
    ref.absolute_curve=accepted
    changed=np.any(accepted.position_controls!=base.position_controls,axis=1)|np.any(accepted.rotation_controls!=base.rotation_controls,axis=(1,2,3))
    B=base.basis_sparse(ref.times)[:,changed];B.eliminate_zeros()
    rr=[[q['first_pts'],q['last_pts']] for q in ranges(B.getnnz(axis=1)>0,pts)]
    save(output,'candidate.npz',packet,accepted,ref,dict(stage='source_weight_transfer',parent_sha256=digest(parent/'candidate.npz'),
        warm_sha256=digest(warm/'candidate.npz'),changed_ranges_pts=rr,physics_hz=400,temporal_sha256=digest(output/'temporal_review.json')))
    log(output,'complete',remaining=result['remaining_flagged_subframes'],before=result['originally_flagged_subframes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','parent','warm','timeline','output'):
        parser.add_argument(name,type=lambda v:Path(v).resolve())
    parser.add_argument('--alternate',type=lambda v:Path(v).resolve())
    run(**vars(parser.parse_args()))
