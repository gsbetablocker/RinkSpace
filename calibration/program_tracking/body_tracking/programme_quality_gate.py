"""Conservative whole-programme routing of continuous articulated proposals."""
import numpy as np
from scipy.ndimage import maximum_filter1d

from .programme_world_motion import ProgrammeMotion, with_local_quaternions
from pathlib import Path
import json
import time
from typing import cast

LEGS=(1,2,4,5,7,8)
ARMS=(13,14,16,17,18,19,20,21)

def route_cells(pts,times,shots,flagged,events):
    """Keep each historical failure block intact, and account for every remaining exposure."""
    n=len(pts); marked=np.zeros(n,int)
    for j,row in enumerate(flagged,1):
        ticks=[row['first_pts'],row['last_pts']];a,b=np.searchsorted(pts,ticks)
        if b>=n or a>b or list(pts[[a,b]])!=ticks or np.any(marked[a:b+1]):raise ValueError('Invalid/overlapping source block')
        marked[a:b+1]=j
    edges=set([0,n,*list(np.flatnonzero(np.diff(marked))+1)])
    for i in np.flatnonzero(shots[:-1]!=shots[1:])+1:
        if not marked[i] and not marked[i-1]:edges.add(i)
    for e in events.get('rotations',[]):
        for x in e['range']:
            i=np.searchsorted(times,x)
            if 0<i<n and not marked[i] and not marked[i-1]:edges.add(i)
    stops=sorted(edges);cells=[];gain=np.zeros(n)
    for a,b in zip(stops,stops[1:]):
        cells.append((int(a),int(b),'flagged' if marked[a] else 'remainder'))
        if b-a<=4:continue
        # Two untouched neighbouring controls isolate the continuous Hermite support.
        d=np.minimum(times[a:b]-times[a+1],times[b-2]-times[a:b]);x=np.clip(d/.08,0,1)
        gain[a:b]=x**3*(10-15*x+6*x*x)
    protected=np.zeros(n,bool)
    for ev in events.get('flights',[]):
        protected|=(times>=ev['takeoff'][0])&(times<=ev['landing'][1])
    gain[maximum_filter1d(protected.astype(np.uint8),5,mode='nearest')>0]=0
    return cells,gain


def support_weight(t,holds):
    """C2 union of filmed stance ranges; derivative is used at native knots."""
    w=np.zeros_like(t);v=np.zeros_like(t)
    for hold in holds:
        a,b=hold['range'];u=np.clip(1-np.maximum(a-t,t-b)/.20,0,1)
        g=u**3*(10-15*u+6*u*u);gd=30*u*u*(1-u)**2*np.sign((a+b)/2-t)/.20
        v=v*(1-g)+(1-w)*gd;w=w+(1-w)*g
    return w,v


def model_with_support_mass(reference,q,holds):
    """Re-express the baseline model COM-Z on labelled supports only (not a force measurement).

    Use existing SI-time native, tangent and three cardinal subframe translations.
    All geometry, including the displaced boots, must subsequently be re-evaluated.
    """
    p=reference.packet;t=reference.times
    if any(k in p for k in ('mass_plane_position_m','contact_curve_pts','stance_ik_curve_pts','fixed_pose_from_pts')):
        raise ValueError('Cannot replace independently constrained root/stance curves')
    pkt=with_local_quaternions(p,q);bare=ProgrammeMotion(pkt)
    if not holds or np.array_equal(pkt['local_quaternion'],p['local_quaternion']):return bare
    gain,dgain=support_weight(t,holds);ii=np.flatnonzero(gain>0)
    if not len(ii):return bare
    dp=np.zeros(len(t));dv=dp.copy()
    for k in range(0,len(ii),192):
        ix=ii[k:k+192];base,vs=reference.com_height_velocity(t[ix]);trial,vt=bare.com_height_velocity(t[ix])
        dp[ix]=gain[ix]*(base-trial);dv[ix]=gain[ix]*(vs-vt)+dgain[ix]*(base-trial)
    pkt['pelvis_world_m']=p['pelvis_world_m'].copy();pkt['pelvis_world_m'][:,2]+=dp
    zero=np.zeros_like(pkt['pelvis_world_m']);off=p.get('pelvis_velocity_offset_m_s',zero).copy()
    off[:,2]+=dv-np.gradient(dp,t,edge_order=2);pkt['pelvis_velocity_offset_m_s']=off
    ref_t=pkt['pelvis_world_m'];mid=p.get('pelvis_midpoint_offset_m',np.zeros_like(ref_t[:-1])).copy()
    quarters=p.get('pelvis_quarter_offset_m',np.zeros((len(t)-1,2,3))).copy();segments=np.flatnonzero((gain[1:]>0)|(gain[:-1]>0))
    for frac in (.5,.25,.75):
        current=ProgrammeMotion(pkt)
        for k in range(0,len(segments),256):
            ix=segments[k:k+256];ts=t[ix]+frac*np.diff(t)[ix];c0=bare(ts)['com'][:,2];c1=reference(ts)['com'][:,2]
            gap=c0+support_weight(ts,holds)[0]*(c1-c0)-current(ts)['com'][:,2]
            if frac==.5:mid[ix,2]+=gap
            else:quarters[ix,int(frac>.5),2]+=gap
        if frac==.5:pkt['pelvis_midpoint_offset_m']=mid
        else:pkt['pelvis_quarter_offset_m']=quarters
    return ProgrammeMotion(pkt)


def source_guard(before,after,lo,hi,branch,moved,*,active=None,times=None) -> dict:
    """Evaluate each observed material independently; no compensation across families."""
    scores={};veto=[];coverage=[set(),set()];observed=[set(),set()];gains=[]
    for name,(ii,raw) in before.items():
        use=(ii>=lo)&(ii<hi)
        if not use.any():continue
        jj,tr=after[name];np.testing.assert_array_equal(jj,ii);a=raw[use];b=tr[use];d=b-a
        qr=np.percentile(d,90);d90=np.percentile(b,90)-np.percentile(a,90);peak=d.max();avg=d.mean()
        human=name.startswith(('manual_','dev_boot_'));flow='flow_' in name and not 'steel_flow' in name and not 'free_boot_flow' in name
        # These are proposal error budgets in original pixels, not claims about annotation accuracy.
        # In particular do not reject all motion because of a single marginal detector extremum.
        tol,limit=(1.,3.) if flow and human else (1.5,4.) if human else (2.,12.) if flow else (2.5,18.)
        if d90>tol or peak>limit or (len(d)>=6 and qr>1.8*tol):veto.append(name)
        side=0 if 'left' in name else 1 if 'right' in name else None
        isarm='wrist' in name or 'elbow' in name
        gear=any(k in name for k in ('boot','rail','steel','fragment','track_'))
        if side is not None and ((branch=='legs' and gear) or (branch=='arms' and isarm)):
            if human or name.startswith(('fragment_','track_')) or (branch=='arms' and name.startswith('pose_')):
                if human or len(np.unique(ii[use]))>=3:
                    coverage[side].add(name);observed[side].update(ii[use].tolist())
        if (branch=='arms' and isarm) or (branch=='legs' and (gear or 'knee' in name or 'ankle' in name)):
            if not flow:gains.append(float(-avg))
        scores[name]=dict(n=len(a),mean_a=float(a.mean()),mean_b=float(b.mean()),p90_a=float(np.percentile(a,90)),p90_b=float(np.percentile(b,90)),max_increase=float(peak))
    fractions=[]
    for s,used in enumerate(observed):
        if active is None or times is None or not moved[s]:fractions.append(float(bool(used)));continue
        u=times[lo:hi][active[:,s]];v=times[sorted(used)]
        if not len(u) or not len(v):fractions.append(0.);continue
        ii=np.searchsorted(v,u);gap=np.minimum(abs(v[ii.clip(0,len(v)-1)]-u),abs(v[(ii-1).clip(0,len(v)-1)]-u))
        fractions.append(float(np.mean(gap<=.16)))
    return dict(supported=all(not move or frac>=.5 for move,frac in zip(moved,fractions)),local_evidence_fraction=fractions,coverage=[sorted(c) for c in coverage],
                veto=veto,source_gain=max(gains,default=0.),groups=scores)


def restore_qualified_leg_cells(q,previous,cells,keep):
    out=q.copy()
    for (a,b,_),take in zip(cells,keep,strict=True):
        if take:out[a:b,LEGS]=previous[a:b,LEGS]
    return out


def combine(reference,inputs,cells,gain,weights,holds,alternate=None):
    """Shortest-sheet quaternion blending, with no instantaneous per-frame candidate switches."""
    q0=reference.packet['local_quaternion'];q=q0.copy()
    for label,joints in [('legs',LEGS),('arms',ARMS)]:
        if label not in inputs:continue
        amount=np.zeros(len(q))
        for (a,b,_),f in zip(cells,weights[label],strict=True):amount[a:b]=f*gain[a:b]
        ix=np.flatnonzero(amount>0)
        if not len(ix):continue
        where=np.ix_(ix,joints);orig=q0[where];target=inputs[label][where];target=target*np.where((target*orig).sum(-1)<0,-1.,1.)[:,:,None]
        v=orig+(target-orig)*amount[ix,None,None];v/=np.linalg.norm(v,axis=-1,keepdims=True)
        q[where]=np.where((np.linalg.norm(target-orig,axis=-1)<1e-12)[:,:,None],orig,v)
    if alternate is not None:q=restore_qualified_leg_cells(q,alternate[0],cells,alternate[1])
    return model_with_support_mass(reference,q,holds)


def movement(m,reference,lo,hi,branch):
    q=m.packet['local_quaternion'][lo:hi];p=reference.packet['local_quaternion'][lo:hi];bones=LEGS if branch=='legs' else ARMS
    d=np.minimum(np.linalg.norm(q[:,bones]-p[:,bones],axis=-1),np.linalg.norm(q[:,bones]+p[:,bones],axis=-1))
    return np.column_stack([(d[:,s::2]>1e-6).any(axis=1) for s in (0,1)])


def assemble(manifest,lower,upper,output,ledger,*,negative_only=False,suppress=(),fallback=None):
    from .action_clip_input import _sha256
    from .programme_quality_evidence import Evidence,load
    from .programme_quality_signals import physical_guard,signals
    from .programme_seed import write_packet
    from .programme_world_fit import calibration
    manifest=Path(manifest).resolve();spec=load(manifest);work=Path(spec['directory']);logpath=manifest.parent/'assembly.jsonl'
    def record(stage,**extra):
        with logpath.open('a',encoding='utf8') as out:out.write(json.dumps(dict(time=time.time(),stage=stage,ledger=str(ledger),**extra),allow_nan=False)+'\n')
    if Path(ledger).exists() or (not negative_only and Path(output).exists()):raise FileExistsError('Use a new candidate and decision ledger')
    paths={k:Path(v['path']) for k,v in spec['identities'].items()}
    for k,path in paths.items():
        if _sha256(path)!=spec['identities'][k]['sha256']:raise ValueError(f'Input changed: {k}')
    parent=ProgrammeMotion(paths['baseline']);par=cast(dict,parent.packet);ticks=par['pts'];events=load(paths['events']);reg=paths['scene_camera'];rec,clock,_,cam=calibration(reg)
    np.testing.assert_array_equal(ticks,clock)
    for k in ('source','camera'):
        if rec[k]['sha256']!=str(par[k+'_sha256']):raise ValueError('Parent not bound to current '+k)
    reserved=load(paths['reservations']);mask=np.zeros(len(ticks),bool)
    if reserved['source_sha256']!=rec['source']['sha256']:raise ValueError('Incorrect reserved source')
    np.testing.assert_array_equal(par['time_base'],reserved['time_base'])
    for row in reserved['windows']:mask|=(ticks>=row['protect_first_pts'])&(ticks<=row['protect_last_pts'])
    routes=load(paths['route'])
    if routes['baseline']!=_sha256(paths['baseline']):raise ValueError('Wrong previous proposal blocks')
    cells,gain=route_cells(ticks,parent.times,cam.shot_ids,routes['blocks'],events)
    inputs={};hashes={}
    for branch,path,bones in [('legs',lower,LEGS),('arms',upper,ARMS)]:
        if not path:continue
        proposal=cast(dict,ProgrammeMotion(path).packet)
        for k in par:
            if k!='local_quaternion' and not np.array_equal(par[k],proposal[k]):raise ValueError('Unexpected proposal edit: '+k)
        orig=par['local_quaternion'];q=proposal['local_quaternion'];other=np.setdiff1d(np.arange(orig.shape[1]),bones)
        if q.shape!=orig.shape or not np.isfinite(q).all() or np.max(abs(np.linalg.norm(q,axis=-1)-1))>1.e-6:raise ValueError('Invalid candidate joint rotations')
        if np.minimum(np.linalg.norm(q[:,other]-orig[:,other],axis=-1),np.linalg.norm(q[:,other]+orig[:,other],axis=-1)).max()>2e-6:
            raise ValueError('Proposal changed unowned bone')
        inputs[branch]=q;hashes[branch]=_sha256(path)
    if not inputs:raise ValueError('No fitted proposals')
    record('start',branches=hashes,protected=int(mask.sum()),native=len(ticks),blocks=len(cells),mode='failed previous control' if negative_only else 'next candidate')
    ev=Evidence(work,reg,paths['selection_film'],paths['previous_pairs'],mask,events,ticks,cam,parent)
    basefilm=ev.errors(parent);basephys=signals(parent,events);assert all(not mask[i].any() for i,_ in basefilm.values())
    holds=events.get('spin_holds',[])+events.get('landing_support',[])
    weights={key:np.zeros(len(cells)) for key in ('legs','arms')};history=[];decisions={};blocked=set(suppress)
    use_fallback=np.zeros(len(cells),bool);previous=None;fallback_sha=None
    if fallback:
        previous=ProgrammeMotion(fallback);fp=cast(dict,previous.packet);fallback_sha=_sha256(fallback)
        if (str(fp.get('quality_baseline_sha256'))!=_sha256(paths['baseline']) or str(fp.get('quality_selection_sha256'))!=_sha256(manifest) or
                str(fp.get('quality_reservation_sha256'))!=_sha256(paths['reservations']) or 'quality_arms_sha256' in fp):raise ValueError('Fallback must be a previously gated legs-only proposal on identical evidence')
        np.testing.assert_array_equal(fp['pts'],ticks)
        oq=par['local_quaternion'];fq=fp['local_quaternion'];immutable=np.flatnonzero(gain==0)
        if np.minimum(np.linalg.norm(oq[immutable]-fq[immutable],axis=-1),np.linalg.norm(oq[immutable]+fq[immutable],axis=-1)).max()>2e-10:raise ValueError('Fallback control changed frozen joins')
    alt=None if previous is None else (cast(dict,previous.packet)['local_quaternion'],use_fallback)
    def item(state,film,phys,index,branch) -> dict:
        a,b,_=cells[index];activity=movement(state,parent,a,b,branch)&(~mask[a:b,None]);moved=activity.any(0).tolist()
        if not any(moved):return dict(changed=False,eligible=False,reasons=['no_changed_control'])
        src=source_guard(basefilm,film,a,b,branch,moved,active=activity,times=parent.times);dyn=physical_guard(basephys,phys,a,b,~mask)
        reasons=list(src['veto'])+list(dyn['veto'])
        if not src['supported']:reasons.append('missing_local_material')
        positive=src['source_gain']>=.18 or (branch=='legs' and dyn['gain_mm']>=1.5)
        if not positive:reasons.append('no_resolved_gain')
        if index in blocked:reasons.append('retained_after_surface_review')
        return dict(changed=True,eligible=not reasons,reasons=reasons,moved_sides=moved,source=src,action=dyn)
    def evaluate(state):return ev.errors(state),signals(state,events)
    if negative_only:
        state=ProgrammeMotion(lower);film,phys=evaluate(state)
        checks=[item(state,film,phys,i,'legs') for i in range(len(cells))];history.append(dict(stage='unaltered_failed_trial',results=checks))
    else:
        for branch in ('legs','arms'):
            if branch not in inputs:continue
            found=np.zeros(len(cells));trials=[]
            for amount in (1.,.5,.25):
                w=dict(weights);w[branch]=np.full(len(cells),amount);m=combine(parent,inputs,cells,gain,w,holds,alt);film,phys=evaluate(m)
                checks=[item(m,film,phys,i,branch) for i in range(len(cells))];trials.append(dict(weight=amount,results=checks))
                for i,ch in enumerate(checks):
                    if found[i]==0 and ch['eligible']:found[i]=amount
                record('branch_score',branch=branch,weight=amount,passing=sum(c['eligible'] for c in checks),accepted_so_far=int((found>0).sum()))
            weights[branch]=found;history.append(dict(stage=branch,trials=trials))
            if branch=='legs' and previous is not None:
                film,phys=evaluate(previous);checks=[item(previous,film,phys,i,'legs') for i in range(len(cells))]
                for i,ch in enumerate(checks):
                    if not found[i] and ch['eligible']:use_fallback[i]=True;weights['legs'][i]=1.
                history.append(dict(stage='already_screened_alternative_if_new_fit_unavailable',results=checks))
        # Re-evaluate the assembled interpolant, both chains together. Remove entire
        # intervals when the other chain or a subframe join invalidates a prior check.
        while True:
            state=combine(parent,inputs,cells,gain,weights,holds,alt);film,phys=evaluate(state);changed=False;decisions={}
            for branch in inputs:
                checks=[item(state,film,phys,i,branch) for i in range(len(cells))];decisions[branch]=checks
                for i,ch in enumerate(checks):
                    if weights[branch][i] and not ch['eligible']:
                        record('assembly_veto',cell=i,branch=branch,reasons=ch['reasons']);weights[branch][i]=0;changed=True
                        if branch=='legs':use_fallback[i]=False
            if not changed:break
        packet=dict(state.packet,quality_baseline_sha256=_sha256(paths['baseline']),quality_mass_policy='reference_z_on_source_supports',quality_selection_sha256=_sha256(manifest),quality_reservation_sha256=_sha256(paths['reservations']))
        for branch,h in hashes.items():packet['quality_'+branch+'_sha256']=h
        if fallback_sha:packet['quality_qualified_alternative_sha256']=fallback_sha
        write_packet(Path(output),**packet)
    doc=dict(baseline=_sha256(paths['baseline']),candidate=None if negative_only else _sha256(output),proposals=hashes,selection_sha256=_sha256(manifest),
             protected_native=int(mask.sum()),source_families=ev.hashes,source_role='development only; reserved original pixels never consumed',
             qualified_alternative_sha256=fallback_sha,cells=[dict(id=i,first_pts=int(ticks[a]),last_pts=int(ticks[b-1]),range_s=parent.times[[a,b-1]].tolist(),kind=k,shots=list(np.unique(cam.shot_ids[a:b])),qualified_lower_alternative=bool(use_fallback[i]),weights={branch:float(weights[branch][i]) for branch in inputs}) for i,(a,b,k) in enumerate(cells)],
             comparisons=history,final_decisions=decisions)
    with Path(ledger).open('x',encoding='utf8') as f:json.dump(doc,f,ensure_ascii=False,allow_nan=False)
    record('completed',candidate=doc['candidate'],output=str(output),accepted={k:int(np.count_nonzero(w)) for k,w in weights.items()});return doc


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--lower',type=Path);p.add_argument('--upper',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--ledger',type=Path,required=True);p.add_argument('--negative-only',action='store_true');p.add_argument('--suppress',type=int,nargs='*',default=())
    p.add_argument('--fallback',type=Path,help='Bound, previously screened legs-only control; rechecked on combination')
    args=p.parse_args()
    if not args.negative_only and not args.output:p.error('--output required for an actual candidate')
    assemble(**vars(args))
