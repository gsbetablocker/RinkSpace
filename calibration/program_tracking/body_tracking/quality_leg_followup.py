"""Source-conditioned leg correction: compact world-ankle chart with continuous-time geometry barriers.

Run from the repository root in the body environment, with --manifest pointing at selection_inputs.json.
Development measurements only. The final router and all of its budgets are imported, not adjusted here.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation


TARGET=(57,75,79,99)


def source_support(t,anchors,reach,flat):
    if not len(anchors):return np.zeros(len(t))
    dist=np.min(np.abs(np.asarray(t)[:,None]-np.asarray(anchors)[None,:]),axis=1)
    u=np.clip((reach-dist)/(reach-flat),0,1)
    return u**3*(10-15*u+6*u*u)


def lower_allowance(z):
    """Native AND sub-exposure floor: no deeper at a marginal crossing, limited deflection elsewhere."""
    z=np.asarray(z)
    return np.where(z<-.02,z-.0001,np.minimum(z,np.maximum(-.019,z-.0005))).clip(max=-.001)


def solve_foot(parent,cam,ev,cache,cell,side,anchors,underside,log,device,steps):
    import torch
    from .quality_leg import mat,angle_quat,spline_basis,hardware
    from .programme_world_motion import quat_matrices
    from .programme_quality_gate import LEGS
    from .paired_kinematics import quarter_clock
    from .programme_quality_evidence import project
    from .programme_boot_ground import rendered_clearance_points
    lo,hi,_=cell;tid=np.arange(lo-3,hi+3);t=parent.times;tt=t[tid];p=parent.packet;n=len(tt);sname=('left','right')[side];base=parent(tt);H,K,A=1+side,4+side,7+side
    assert not cache['blocked'][tid].any();ids=np.arange(lo,hi);scale=cam.info['metres_per_scene_unit'];gate=source_support(tt,anchors,.22,.065);gate*=source_support(tt,tt[5:-5],.041,.0001);gate[:5]=0;gate[-5:]=0
    support=np.flatnonzero(gate>0);before=base['rotations'];qq=p['local_quaternion'][tid][:,[H,K,A]];rk=quat_matrices(qq);P=before[:,0];hf=before[:,H];sf=before[:,K];af=before[:,A];rest=p['rest'];kn,b=spline_basis(tt,.085);raw=np.zeros((n,int(kn.max()+1)));np.add.at(raw,(np.arange(n)[:,None],kn),b);raw*=gate[:,None];raw=raw[:,raw.max(0)>1e-6];knt=raw.shape[1]
    def T(x):return torch.as_tensor(np.asarray(x),dtype=torch.float64,device=device)
    def I(x):return torch.as_tensor(np.asarray(x),dtype=torch.long,device=device)
    def mv(m,v):return (m@v[...,None]).squeeze(-1)
    def qnorm(z):return z/z.norm(dim=-1,keepdim=True)
    def qprod(a,b):
        return torch.cat((a[...,3:]*b[...,:3]+b[...,3:]*a[...,:3]+torch.cross(a[...,:3],b[...,:3],dim=-1),a[...,3:]*b[...,3:]-(a[...,:3]*b[...,:3]).sum(-1,keepdim=True)),-1)
    def conj(z):return torch.cat((-z[...,:3],z[...,3:]),dim=-1)
    def qr(m):return T(Rotation.from_matrix(m).as_quat())
    # Independent absolute foot turn: shin rotation must not rotate the boot unless its own evidence supports that change.
    rootQ=qr(P);hipQ=qr(hf);footQ=qr(af);baseQ=T(qq);M=T(raw);ctrl=torch.nn.Parameter(T(np.zeros((knt,7))));s1=T(rest[K]-rest[H]);s2=T(rest[A]-rest[K]);qlo=I(np.arange(len(tt)));nr=torch.arange(n,device=device);hip0=T(base['joints'][:,H]);j0=T(base['joints'][:,K]);a0=T(base['joints'][:,A]);f0=T(af);primary=T([.11,.11,.11,.17,.33,.33,.33]);cl=T(cache['cloud'][side]);uv0=T(cache['proj'][tid,side,:,:2]);jder=cam.with_jacobian(base['joints'][:,[K,A]]/scale,tid)[1]/scale;J=T(jder);oldgear=T(base['skates'][:,side]);twos=T(p['mount_local_m'][side]);dense=quarter_clock(tt);qs=parent(dense);baseXYZ=T(qs['joints'][:,H]);rootR=T(qs['rotations'][:,0]);index=np.searchsorted(tt,dense,side='right').clip(1,n-1)-1;f=(dense-tt[index])/(tt[index+1]-tt[index]);dt=np.diff(tt);dw=T(np.column_stack((2*f**3-3*f*f+1,(f**3-2*f*f+f)*dt[index],-2*f**3+3*f*f,(f**3-f*f)*dt[index])));di=I(index);hdt=T(tt[2:]-tt[:-2])[:,None,None]
    shell,steel=rendered_clearance_points(p);gear,dim=hardware(p);geo=np.vstack([steel[side],shell[side],*[v[side] for k,v in gear.items() if k in ('toe_pick_head','front_post','rear_post','heel_block')]]);gpts=T(geo);split=(steel.shape[1],steel.shape[1]+shell.shape[1]);keep=I(np.flatnonzero((dense>=t[lo])&(dense<t[hi])));basez=qs['joints'][:,A,2,None]+np.einsum('ni,vi->nv',qs['rotations'][:,A,2],geo);baselevel=np.stack([basez[:,:split[0]].min(1),basez[:,split[0]:split[1]].min(1)],1);lb=T(lower_allowance(baselevel));level0=T(baselevel);oldK=T(qs['joints'][:,K]);oldA=T(qs['joints'][:,A]);oldB=T(qs['skates'][:,side,3:]);ds=float(np.median(np.diff(dense)));on=T((gate>0).astype(float));active_ids=I(support)
    def pose():
        u=M@torch.tanh(ctrl)*primary;qH=qprod(baseQ[:,0],angle_quat(u[:,:3]));qK=qprod(baseQ[:,1],angle_quat(u[:,3:4]*T([1.,0,0])));qW=qprod(footQ,angle_quat(u[:,4:]));qA=qprod(conj(qprod(qprod(rootQ,qH),qK)),qW);qA=torch.where((qA*baseQ[:,2]).sum(-1,keepdim=True)<0,-qA,qA);q=torch.stack([qH,qK,qA],1);q=qnorm(q);q=baseQ+(q-baseQ)*(on[:,None,None]);q=qnorm(q);v=(q[2:]-q[:-2])/hdt;v=torch.cat((v[:1],v,v[-1:]));v=v-q*(q*v).sum(-1,keepdim=True);den=qnorm(dw[:,0,None,None]*q[di]+dw[:,1,None,None]*v[di]+dw[:,2,None,None]*q[di+1]+dw[:,3,None,None]*v[di+1]);r=mat(den);rh=rootR@r[:,0];rs=rh@r[:,1];ra=rs@r[:,2];jk=baseXYZ+mv(rh,s1);ja=jk+mv(rs,s2);dn=ja[::4]-a0;dk=jk[::4]-j0;dv=dn[:,None]+torch.einsum('nij,vj->nvi',ra[::4]-f0,cl);uv=uv0+torch.cat((mv(J[:,0],dk)[:,None],mv(J[:,1],dn)[:,None],mv(J[:,1,None],dv)),1);z=ja[:,2,None]+torch.einsum('ni,ji->nj',ra[:,2],gpts);levels=torch.stack([z[:,:split[0]].amin(1),z[:,split[0]:split[1]].amin(1)],1);rigid=ja[:,None]+torch.einsum('nij,vj->nvi',ra,twos[3:]);return q,u,uv,dk,dn,levels,z[:,split[1]:].amin(1),rigid,jk,ja
    # All original gate evidence at this side, including adjacent and moving materials, retain the frozen parent association.
    pts=p['pts'];src=[];flows=[];line=[];families=cache['families'].tolist();norm=[]
    def pt(i,slot,y,name,sigma,weight):src.append((i-lo+3,slot,y,name,sigma,weight))
    def fl(i,b,slot,y,name,sigma,weight):flows.append((i-lo+3,b-lo+3,slot,y,name,sigma,weight))
    def li(i,y,name,sigma,weight):
        for v in np.asarray(y).reshape(-1,2):line.append((i-lo+3,v,name,sigma,weight/len(np.asarray(y).reshape(-1,2))))
    def slot_of(name):
        if sname not in name:return None
        return 0 if 'knee' in name else 1 if 'ankle' in name else 9 if name=='cut_right_boot' else 8 if 'boot' in name else 6 if name.endswith('steel') else None
    for i in ids:
        if not ev.valid[i]:continue
        for nm,slot,j in [('knee',0,13+side),('ankle',1,15+side)]:
            r=ev.raw[i,j];pa=ev.raw[i-1,j];sig=7.;quality=lambda z:np.isfinite(z).all() and z[2]>2.5 and (z[:2]>3).all() and (z[:2]<[1917,1077]).all()
            if quality(r):
                pt(i,slot,r[:2],'machine_'+nm,sig,1.2)
                if quality(pa) and ev.shots[i]==ev.shots[i-1] and ev.valid[i-1]:fl(i,i-1,slot,r[:2]-pa[:2],'motion_'+nm,4,1)
        for nm,(x,wt) in ev.uvtrack.items():
            if wt[i,side]>.5:
                pt(i,8,x[i,side],'track_'+nm,7,1)
                if wt[i-1,side]>.5 and ev.shots[i]==ev.shots[i-1] and ev.valid[i-1]:fl(i,i-1,8,x[i,side]-x[i-1,side],'track_move',4,1)
        for nm,(x,wt) in dict(ev.line,corroborated=(ev.machine_line,ev.machine_ok)).items():
            if wt[i,side]>.5:li(i,x[i,side],'rail_'+nm,6,2.)
    for ri,row in enumerate(ev.rows):
        i=ev.clock.index(row['pts']);b0=ev.clock.index(row.get('end_pts',row['pts']));
        if not (lo<=i<hi):continue
        if row['op']=='rail' and row['keys']==[sname+'_rail']:li(i,row['source'],'manual_visible',3.5,15);continue
        if row['op']=='unordered':
            for name,obs in zip(ev.associations[ri],row['source']):
                slot=slot_of(name)
                if slot is not None:pt(i,slot,obs,'manual_unordered',4,22)
        else:
            slot=slot_of(row['keys'][0]);
            if slot is None:continue
            if row['op']=='flow':fl(b0,i,slot,row['source'],'manual_flow',2.7,12)
            elif row['op']=='point':pt(i,slot,row['source'],'manual_'+row['dataset'],4,22)
    for ri,row in enumerate(ev.extra_pairs):
        ii=np.searchsorted(pts,row['ticks']);
        if not np.all((ii>=lo)&(ii<hi)):continue
        for sd,m in zip(ev.associations['pair',ri],row['marks']):
            if sd!=side:continue
            for i,y in zip(ii,m['uv']):pt(i,8,y,'dev_pair',4,28)
            fl(ii[1],ii[0],8,np.diff(m['uv'],axis=0)[0],'dev_pair_flow',2.7,14)
    if underside:
        for r in underside:
            i=np.searchsorted(pts,r['pts']);li(i,r['uv'],'manual_underside',4,25)
    for k in np.flatnonzero(np.isin(cache['p_i'],ids)&(cache['p_s']==side)):
        fam=families[cache['p_family'][k]];i=cache['p_i'][k]
        if fam in ('steel_ridge','lower_outline'):norm.append((i-lo+3,cache['p_ids'][k],cache['p_bary'][k],cache['p_target'][k],cache['p_normal'][k],fam,cache['p_wt'][k]))
        elif fam in ('machine_toe','machine_heel'):pt(i,3 if 'toe' in fam else 4,cache['p_target'][k],fam,8,1.)
    def pack(seq,kind):
        if not seq:return None
        cols=list(zip(*seq));ints=2 if kind=='pos' else 3 if kind=='flow' else 1;offset=ints;names=cols[offset+1];sig=T(cols[offset+2]);wt=T(cols[offset+3]);allow=T([(.38 if nm.startswith(('dev_','manual_')) else 1.2 if 'motion' in nm or 'flow' in nm else 1.6) for nm in names]);return tuple([I(x) for x in cols[:ints]]+[T(cols[offset]),sig,wt,allow])
    inputs={n:pack(data,n) for n,data in [('pos',src),('flow',flows),('line',line)]};edge=None
    if norm:
        ni,nk,nb,nt,nn,names,nw=zip(*norm);edge=(I(ni),I(nk),T(nb),T(nt),T(nn),T(nw))
    def errors(x):
        vals={}
        if inputs['pos']:
            i,k,y,_,_,_=inputs['pos'];vals['pos']=(x[i,k]-y).norm(dim=-1)
        if inputs['flow']:
            i,b,k,y,_,_,_=inputs['flow'];vals['flow']=(x[i,k]-x[b,k]-y).norm(dim=-1)
        if inputs['line']:
            i,y,_,_,_=inputs['line'];ends=x[i,5:8];seg=ends[:,1:]-ends[:,:-1];v=y[:,None]-ends[:,:-1];a=(v*seg).sum(-1)/seg.square().sum(-1).clamp_min(.001);vals['line']=(v-a.clamp(0,1)[...,None]*seg).norm(dim=-1).amin(1)
        if edge:
            i,k,b,y,no,_=edge;vals['edge']=(((x[i[:,None],k]*b[...,None]).sum(1)-y)*no).sum(-1).abs()
        return vals
    initial=errors(uv0);bounds=dict(pos=2.2,flow=2.4,line=1.35,edge=.55);opt=torch.optim.Adam([ctrl],lr=.055);best=None;bestval=np.inf;ret=None;t0=time.monotonic()
    for it in range(steps+1):
        q,u,x,dk,da,z,solid,blade,jk,ja=pose();terms={};es=errors(x);barrier=[]
        for name,e in es.items():
            if name=='edge':sig=4.5;wt=edge[-1]*.10;al=1.5
            else:sig,wt,al=inputs[name][-3:]
            terms[name]=(2*((1+(e/sig).square()).sqrt()-1)*wt).sum()/n
            violation=(e-initial[name]-al).relu();barrier.append(violation.amax());terms[name+'_cross_material']=(violation.square()*wt).sum()/n*3+violation.amax().square()*.55
        zfail=(lb[keep]-z[keep]).relu();terms['per_time_rail_shell']=(zfail/.0010).square().mean()*12+(zfail.amax()/.0010).square()*1.3
        terms['raise_submerged']=(((-z[keep]-.008).relu()/.026).square()*T([2.1,.5])).mean()*1.3
        terms['aux_hardware']=(((-solid[keep]-.011).relu()/.032).square()).mean()*.45
        db=blade-oldB;dspeed=torch.diff(db,dim=0)/ds;dacc=torch.diff(db,n=2,dim=0)/ds**2;bodyacc=torch.diff(torch.cat([(jk-oldK)[:,None],(ja-oldA)[:,None]],1),n=2,dim=0)/ds**2
        terms['speed']=(dspeed.norm(dim=-1)/.72).square().mean()+((dspeed.norm(dim=-1)-.85).relu()/.4).square().mean();terms['accel']=(dacc.norm(dim=-1)/17.).square().mean()+(bodyacc.norm(dim=-1)/12.).square().mean();terms['3d_attitude']=(u[:,:4]/.12).square().mean()+.8*(u[:,4:]/.28).square().mean()+.5*(torch.diff(u,n=2,dim=0)/.027).square().mean();terms['trusted_depth']=(da.norm(dim=-1)/.052).square().mean()+.6*(dk.norm(dim=-1)/.031).square().mean()
        if underside:
            # Enforce photographed midpoint world path AND its three-axis attitude, not an opposing hip/ankle cancellation.
            terms['cut_mid_velocity']=(dspeed[:,1].norm(dim=-1)/.30).square().mean()*2;terms['cut_mid_position']=(db[:,1].norm(dim=-1)/.022).square().mean();terms['cut_bank_twist']=(torch.diff(u[:,4:],dim=0)/.055).square().mean()
        loss=sum(terms.values());v=float(loss.detach());dmax=float(zfail.max().detach());over=float(torch.stack(barrier).max().detach());
        if not np.isfinite(v):raise ValueError('nonfinite posture trial')
        # Iterates with gross geometric or image-domain violation do not displace a feasible numerical proposal.
        merit=v+max(0,dmax-.0003)*1250+max(0,over-.5)*1.3
        take=merit<bestval
        if take:bestval=merit;best=it;ret=q.detach().cpu().numpy()
        log('pose_trial',side=sname,source_range=t[[lo,hi-1]].tolist(),device=device,step=it,terms={nm:round(float(tn.detach()),7) for nm,tn in terms.items()},objective=v,accepted_best=bool(take),worst_geometry_deficit_m=dmax,worst_extra_photo_px=over,elapsed_s=time.monotonic()-t0,blocks=knt,damping=None,lr=opt.param_groups[0]['lr'],domain_failures=0)
        if it==steps:break
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([ctrl],15);opt.step()
        if it in (int(.45*steps),int(.75*steps),int(.92*steps)):opt.param_groups[0]['lr']*=.42
    keepi=(gate>0)&(tid>=lo)&(tid<hi);return tid[keepi],ret[keepi],dict(side=sname,anchors=list(map(float,anchors)),source_range=t[tid[keepi][[0,-1]]].tolist(),native_controls=int(keepi.sum()),fit_observations=dict(points=len(src),flow=len(flows),fragments=len(line),outline_normal=len(norm)),best_step=best,curve_knots=knt)


def run(specpath,steps=125,device='cuda'):
    from .programme_quality_evidence import Evidence,load
    from .programme_quality_gate import route_cells,combine,source_guard,movement,LEGS
    from .programme_quality_signals import signals,physical_guard
    from .programme_world_motion import ProgrammeMotion
    from .programme_world_fit import calibration
    from .quality_leg import reserved_mask
    from .action_clip_input import _sha256
    import hashlib,uuid
    spec=load(specpath);qdir=specpath.resolve().parent;w=Path(spec['directory']);F=w/'full_world';orig=F/'jin_quality_leg_1128.npz';dest=F/'jin_quality_leg_refined_1128.npz';run_id=str(uuid.uuid4());logfile=qdir/'lower_followup.jsonl';started=time.monotonic()
    def log(stage,**data):
        payload=dict(stage=stage,run=run_id,time=time.time(),elapsed=time.monotonic()-started,candidate=str(dest),**data)
        with logfile.open('a',encoding='utf8') as h:h.write(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n')
        if stage!='pose_trial':print(stage,{k:v for k,v in data.items() if k not in ['terms']},flush=True)
    log('start',device=device,main_log=str(logfile),original=str(orig));paths={k:Path(v['path']) for k,v in spec['identities'].items()}
    for k,path in paths.items():assert _sha256(path)==spec['identities'][k]['sha256']
    assembly=load(qdir/'assembly.json');assert _sha256(orig)==assembly['proposals']['legs'];assert assembly['selection_sha256']==_sha256(specpath);olds=ProgrammeMotion(orig);parent=ProgrammeMotion(paths['baseline']);p=parent.packet;pts=p['pts'];rec,clock,_,cam=calibration(paths['scene_camera']);np.testing.assert_array_equal(clock,pts);assert all(str(p[k+'_sha256'])==rec[k]['sha256'] for k in ('source','camera'));events=load(paths['events']);mask=reserved_mask(pts,cam.shot_ids,load(paths['reservations']));assert mask.sum()==assembly['protected_native']==247;cuts,gain=route_cells(pts,parent.times,cam.shot_ids,load(paths['route'])['blocks'],events);original_q=olds.packet['local_quaternion'];q=original_q.copy();ev=Evidence(w,paths['scene_camera'],paths['selection_film'],paths['previous_pairs'],mask,events,pts,cam,parent);film0=ev.errors(parent);phy0=signals(parent,events);assert all(not mask[i].any() for i,e in film0.values());log('bound_original_gate',device='CPU',cells=len(cuts),reserved=int(mask.sum()),baseline_sha256=_sha256(paths['baseline']),original_sha256=_sha256(orig),reservation_sha256=_sha256(paths['reservations']),gate_families=len(film0));cachepath=qdir/'lower_evidence.npz';lh=load(qdir/'lower_inputs.json');assert _sha256(cachepath)==lh['cache_sha256'] and lh['reserved_sha256']==_sha256(paths['reservations']);
    with np.load(cachepath) as z:cache=dict(z)
    np.testing.assert_array_equal(cache['blocked'],mask);under=load(qdir/'lower_cut_underside.json');assert under['source_sha256']==rec['source']['sha256'];footfits={};targetmask=np.zeros(len(pts),bool);holds=events.get('spin_holds',[])+events.get('landing_support',[])
    for ci in TARGET:
        lo,hi,_=cuts[ci];cell=assembly['cells'][ci];assert cell['id']==ci and cell['weights']['legs']==0 and [cell['first_pts'],cell['last_pts']]==pts[[lo,hi-1]].tolist();targetmask[lo:hi]=True;q[lo:hi,LEGS]=p['local_quaternion'][lo:hi,LEGS];footfits[ci]=[];ids=np.arange(lo,hi);assert not mask[lo:hi].any();uc=[r for r in under['rows'] if pts[lo]<=r['pts']<=pts[hi-1]]
        for s,foot in enumerate(('left','right')):
            rows=uc if (foot==under['side']) else [];anchors=set();
            if uc:
                anchors.update(parent.times[ev.clock.index(r['pts'])] for r in rows)
            else:
                for ri,r in enumerate(ev.extra_pairs):
                    if s in ev.associations['pair',ri]:anchors.update(parent.times[ev.clock.index(pt)] for pt in r['ticks'] if pts[lo]<=pt<=pts[hi-1])
                for ri,r in enumerate(ev.rows):
                    if not pts[lo]<=r['pts']<=pts[hi-1] or r['op'] not in ('point','unordered'):continue
                    keys=ev.associations[ri] if r['op']=='unordered' else r['keys']
                    if any(foot in k and 'boot' in k for k in keys):anchors.add(parent.times[ev.clock.index(r['pts'])])
            if not anchors:continue
            ix,newq,stat=solve_foot(parent,cam,ev,cache,cuts[ci],s,sorted(anchors),rows,log,device,steps);q[np.ix_(ix,[1+s,4+s,7+s])]=newq;footfits[ci].append(stat);log('fitted_physical_foot',cell=ci,**stat)
    def write(path,raw):
        temp=qdir/'lower_followup_pending.npz';packet=dict(p,local_quaternion=raw);ProgrammeMotion(packet)
        with temp.open('wb') as fh:np.savez_compressed(fh,**packet)
        temp.replace(path)
    rawpath=qdir/'lower_followup_raw.npz';write(rawpath,q);log('joint_trial_saved',device='CPU',raw=str(rawpath),sha256=_sha256(rawpath))
    original_tests={k:[] for k in TARGET};
    for tt in assembly['comparisons'][0]['trials']:
        for k in TARGET:original_tests[k].append(dict(weight=tt['weight'],eligible=tt['results'][k]['eligible'],reasons=tt['results'][k]['reasons']))
    def test_all(raw,focus,stage):
        out={k:[] for k in focus};weights=np.zeros(len(cuts));inp={'legs':raw};
        for amount in (.25,.5,1.):
            weights[:]=amount;state=combine(parent,inp,cuts,gain,{'legs':weights},holds);f=ev.errors(state);ph=signals(state,events)
            for k in focus:
                a,b,_=cuts[k];active=movement(state,parent,a,b,'legs')&~mask[a:b,None];moved=active.any(0).tolist();src=source_guard(film0,f,a,b,'legs',moved,active=active,times=parent.times);dyn=physical_guard(phy0,ph,a,b,~mask);why=list(src['veto'])+list(dyn['veto']);
                if not any(moved):why.append('no_changed_control')
                if not src['supported']:why.append('missing_local_material')
                if src['source_gain']<.18 and dyn['gain_mm']<1.5:why.append('no_resolved_gain')
                out[k].append(dict(weight=amount,passed=not why,reasons=why,moved_sides=moved,source=src,physics=dyn));log('literal_complete_cell_gate',phase=stage,device='CPU',weight=amount,cell=k,passed=not why,reasons=why,physics_gain_mm=dyn['gain_mm'],source_gain_px=src['source_gain'],range_s=parent.times[[a,b-1]].tolist())
        return out
    result=test_all(q,TARGET,'fresh_bilateral_or_observed_side');alternatives={};resolved={k:max([it['weight'] for it in result[k] if it['passed']]+[0]) for k in TARGET};remaining=[k for k in TARGET if not resolved[k] and len(footfits[k])==2];chosen={k:('observed_feet' if resolved[k] else 'parent') for k in TARGET}
    for side in (0,1):
        if not remaining:break
        rq=q.copy();other=[1+1-side,4+1-side,7+1-side]
        for k in remaining:
            a,b,_=cuts[k];rq[a:b,other]=p['local_quaternion'][a:b,other]
        alt=test_all(rq,remaining,'one_observed_foot_'+str(side));alternatives[str(side)]=alt
        for k in tuple(remaining):
            best=max([it['weight'] for it in alt[k] if it['passed']]+[0]);
            if best:
                a,b,_=cuts[k];q[a:b]=rq[a:b];resolved[k]=best;chosen[k]=('left','right')[side];remaining.remove(k)
    for k in TARGET:
        if not resolved[k]:
            a,b,_=cuts[k];q[a:b]=p['local_quaternion'][a:b]
    write(dest,q);loaded=ProgrammeMotion(dest);assert np.array_equal(loaded.packet['local_quaternion'][~targetmask],original_q[~targetmask]);
    for k,v in p.items():
        if k!='local_quaternion':np.testing.assert_array_equal(loaded.packet[k],v)
    np.testing.assert_array_equal(loaded.packet['local_quaternion'][:,np.setdiff1d(np.arange(55),LEGS)],p['local_quaternion'][:,np.setdiff1d(np.arange(55),LEGS)]);flights=[]
    for e in events['flights']:
        t=parent.times;u=np.flatnonzero((t>=e['takeoff'][0]-.26)&(t<=e['landing'][1]+.26));ts=np.r_[t[u],(t[u[:-1]]+t[u[1:]])*.5];st=loaded.velocities(ts);base=parent.velocities(ts);delta=float(np.max(abs(st[0]['joints']-base[0]['joints'])));speed=float(np.max(abs(st[-1]-base[-1])));assert delta==speed==0;flights.append(dict(name=e['name'],samples=len(ts),max_body_change_m=delta,max_blade_speed_change_m_s=speed))
    selected_test=test_all(q,TARGET,'reloaded_export') if any(s!='observed_feet' for s in chosen.values()) else result
    for k in TARGET:
        assert max([v['weight'] for v in selected_test[k] if v['passed']]+[0])==resolved[k]
    doc=dict(parent=_sha256(paths['baseline']),original_lower_sha256=_sha256(orig),refined_sha256=_sha256(dest),selection_sha256=_sha256(specpath),reservation_sha256=_sha256(paths['reservations']),reserved=247,assembly_sha256=_sha256(qdir/'assembly.json'),gate_sha256={nm:_sha256(Path(__file__).with_name(nm+'.py')) for nm in ('programme_quality_gate','programme_quality_evidence','programme_quality_signals')},fit_by_cell=footfits,original_gate=original_tests,constrained_joint_gate=result,unilateral_gate=alternatives,output_gate=selected_test,selected_max_weight=resolved,selected_physical_feet=chosen,outside_target_original_bit_equal=True,nonrotation_fields_equal=len(p)-1,flights=flights,source='Development only; original evidence/kinematic gates are not a blind final evaluation. No reads from frozen*. 247 PTS padding removed in original two readers.',candidate=str(dest),raw_proposal=str(rawpath),time_s=time.monotonic()-started)
    (qdir/'lower_followup.json').write_text(json.dumps(doc,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');log('complete',device='CPU',sha256=doc['refined_sha256'],selected=resolved,original_bit_equal_elsewhere=True);return doc


def audit_replay(specpath):
    """Replay the unmodified public assembler in a private directory, then compare its actual output."""
    import shutil
    from .programme_quality_gate import assemble,LEGS
    from .programme_quality_evidence import load,project
    from .programme_world_motion import ProgrammeMotion
    from .programme_world_fit import calibration
    from .programme_boot_ground import rendered_clearance_points
    from .paired_kinematics import quarter_clock
    from .action_clip_input import _sha256
    q=specpath.resolve().parent;w=q.parent;f=w/'full_world';trial=f/'jin_quality_leg_refined_1128.npz';report=load(q/'lower_followup.json');assert _sha256(trial)==report['refined_sha256'];original=load(q/'assembly.json');sub=q/'lower_followup_gate';sub.mkdir(exist_ok=True);dup=sub/'selection_inputs.json';gatefile=sub/'lower_gate_decisions.json';out=sub/'lower_combination_check.npz';upper=f/'jin_quality_arm_1128.npz';control=f/'jin_quality_gate_control_1128.npz'
    if not dup.exists():shutil.copyfile(specpath,dup)
    assert _sha256(dup)==_sha256(specpath)==original['selection_sha256'];assert _sha256(upper)==original['proposals']['arms'] and _sha256(control)==original['qualified_alternative_sha256'];
    if not gatefile.exists():assemble(dup,trial,upper,out,gatefile,fallback=control)
    doc=load(gatefile);assert doc['proposals']=={'legs':report['refined_sha256'],'arms':_sha256(upper)} and doc['selection_sha256']==_sha256(dup) and doc['candidate']==_sha256(out);assert doc['protected_native']==247;cells=doc['cells'];oldraw=ProgrammeMotion(f/'jin_quality_leg_1128.npz');oldasm=ProgrammeMotion(f/'jin_quality_assembly_1128.npz');assert _sha256(f/'jin_quality_assembly_1128.npz')==original['candidate'];new=ProgrammeMotion(out);parent=ProgrammeMotion(f/'world_jin463.npz');newraw=ProgrammeMotion(trial);pts=parent.packet['pts'];t=parent.times;tt=quarter_clock(t);in_target=np.zeros(len(tt),bool);cntrl=np.zeros(len(t),bool);rows={};outside_decision_same=True
    for i,c in enumerate(cells):
        if i not in TARGET:
            old=original['cells'][i];outside_decision_same &= c['weights']==old['weights'] and c['qualified_lower_alternative']==old['qualified_lower_alternative'];continue
        a,b=np.searchsorted(pts,[c['first_pts'],c['last_pts']]);cntrl[a:b+1]=True;in_target[4*a:4*(b+1)]=True;alltr=doc['comparisons'][0]['trials'];res={str(v['weight']):dict(eligible=v['results'][i]['eligible'],reasons=v['results'][i]['reasons']) for v in alltr};original_gate=report['output_gate'][str(i)];
        for r in original_gate:assert res[str(r['weight'])]=={'eligible':r['passed'],'reasons':r['reasons']}
        de=doc['final_decisions']['legs'][i];r0=parent.packet['local_quaternion'];rq=newraw.packet['local_quaternion'];dd=np.linalg.norm(rq[a:b+1][:,LEGS]-r0[a:b+1][:,LEGS],axis=-1);ns=[]
        for s in (0,1):
            active=(dd[:,s::2]>1e-6).any(1);idx=np.flatnonzero(active);ns.append(dict(side=('left','right')[s],count=int(active.sum()),spans=[] if not len(idx) else [t[[a+g[0],a+g[-1]]].tolist() for g in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)]))
        rows[str(i)]=dict(range_s=c['range_s'],raw_native_per_side=ns,actual_merged_weights=c['weights'],qualified_fallback=c['qualified_lower_alternative'],frozen_gate_results=res,final_recheck=de)
    outside_native=np.flatnonzero(~cntrl);np.testing.assert_array_equal(oldraw.packet['local_quaternion'][outside_native],newraw.packet['local_quaternion'][outside_native]);np.testing.assert_array_equal(newraw.packet['local_quaternion'][:,np.setdiff1d(np.arange(55),LEGS)],parent.packet['local_quaternion'][:,np.setdiff1d(np.arange(55),LEGS)]);max_out=dict(joints_m=0.,blade_m=0.,com_m=0.,blade_speed_m_s=0.)
    for j in range(0,len(tt),240):
        v=tt[j:j+240][~in_target[j:j+240]]
        if not len(v):continue
        a=oldasm.velocities(v);b=new.velocities(v)
        for key,aa,bb in [('joints_m',a[0]['joints'],b[0]['joints']),('blade_m',a[0]['skates'],b[0]['skates']),('com_m',a[0]['com'],b[0]['com']),('blade_speed_m_s',a[-1],b[-1])]:max_out[key]=max(max_out[key],float(np.abs(aa-bb).max()))
    flights=[];manifest=load(specpath);event=load(manifest['identities']['events']['path']);
    for e in event['flights']:
        v=tt[(tt>=e['takeoff'][0]-.26)&(tt<=e['landing'][1]+.26)];a=parent.velocities(v);z=newraw.velocities(v);flights.append(dict(name=e['name'],quarter_samples=len(v),max_joint_m=float(abs(a[0]['joints']-z[0]['joints']).max()),max_com_m=float(abs(a[0]['com']-z[0]['com']).max()),max_steel_velocity_m_s=float(abs(a[-1]-z[-1]).max())))
    cam=calibration(Path(manifest['identities']['scene_camera']['path']))[-1];proxy=load(manifest['identities']['selection_film']['path'])['proxies'];sample_t=np.array([107.90,107.94,134.66,134.74,134.82,135.12,135.42,135.46,139.92,171.06,171.08,171.20,171.22,171.24,177.56]);ii=np.searchsorted(pts,np.rint(sample_t*12800));z0=rendered_clearance_points(parent.packet)[1];marks=[];cutsrc=load(q/'lower_cut_underside.json');cut_src_index={r['pts']:r for r in cutsrc['rows']}
    for fn in (parent,oldasm,new):
        uv=project(fn,cam,ii,proxy);st=fn(t[ii]);r=st['rotations'][:,[7,8]];p3=st['skates'];rr=p3[:,:,5]-p3[:,:,3];low=st['joints'][:,[7,8],2]+np.einsum('nsj,sij->nsi',r[:,:,2],z0).min(2);pts2=uv[:,22:34].reshape(-1,2,6,2);tbl=[]
        for k,i in enumerate(ii):
            axis=rr[k,0];g=pts2[k,0,3:];uvdir=g[-1]-g[0];entry=dict(source_s=float(t[i]),pts=int(pts[i]),shoe_mean_uv=pts2[k,:,:3].mean(1).tolist(),left_blade_image_chord_xy=uvdir.tolist(),left_rigid_ankle_R_world=r[k,0].tolist(),left_blade_horizontal_heading_deg=float(np.rad2deg(np.arctan2(axis[1],axis[0]))),left_blade_world_pitch_deg=float(np.rad2deg(np.arctan2(axis[2],np.linalg.norm(axis[:2])))),left_boot_transverse_bank_deg=float(np.rad2deg(np.arcsin(np.clip(r[k,0,2,0],-1,1)))),left_mid_xyz_m=p3[k,0,4].tolist(),both_rail_min_m=low[k].tolist())
            if int(pts[i]) in cut_src_index:
                obs=np.array(cut_src_index[int(pts[i])]['uv']);segments=np.diff(g,axis=0);v=obs[:,None]-g[:-1];f0=np.clip((v*segments).sum(-1)/(segments**2).sum(-1).clip(1e-6),0,1);entry['blurred_inside_fragment_px']=np.linalg.norm(v-f0[...,None]*segments,axis=-1).min(1).tolist()
            tbl.append(entry)
        marks.append(tbl)
    res=dict(refined_sha256=_sha256(trial),original_lower_sha256=_sha256(f/'jin_quality_leg_1128.npz'),official_assembly_sha256=_sha256(out),ledger_sha256=_sha256(gatefile),unchanged_manifest_sha256=_sha256(dup),source_guarded_native=doc['protected_native'],actual_original_combine=rows,other_116_decisions_unchanged=outside_decision_same,unchanged_raw_controls_outside_target=len(outside_native),outside_four_combined_dense_samples=int((~in_target).sum()),outside_four_combined_max=max_out,flight_guard_with_neighbours=flights,focused_same_pts=dict(parent463=marks[0],previous_combined=marks[1],refined_combined=marks[2]),note='Replay only; no designation. Tagged 3D ankle orientation, conditional ice height and image chord are different tests.');
    verification_path=q/'lower_followup_gate.json';verification_path.write_text(json.dumps(res,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');report['unmodified_assembly_replay']=dict(audit_path=str(verification_path),audit_sha256=_sha256(verification_path),full_ledger=str(gatefile),full_ledger_sha256=_sha256(gatefile),parameter_sha256=res['official_assembly_sha256'],other_116_decisions_unchanged=outside_decision_same,outside_four_combined_max=max_out,scored_weights={i:rows[str(i)]['actual_merged_weights'] for i in TARGET});(q/'lower_followup.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');
    with (q/'lower_followup.jsonl').open('a',encoding='utf8') as fh:fh.write(json.dumps(dict(stage='unmodified_assemble_verified',time=time.time(),device='CPU',sha256=res['refined_sha256'],assembly_sha256=res['official_assembly_sha256'],selected={i:rows[str(i)]['actual_merged_weights'] for i in TARGET},outside_changes=max_out))+ '\n')
    print('verified original assembler',res['refined_sha256'],res['other_116_decisions_unchanged'],max_out,flush=True);return res


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--manifest',type=Path,required=True);cli.add_argument('--steps',type=int,default=125);cli.add_argument('--device',default='cuda');cli.add_argument('--audit',action='store_true');args=cli.parse_args();audit_replay(args.manifest) if args.audit else run(args.manifest,args.steps,args.device)
