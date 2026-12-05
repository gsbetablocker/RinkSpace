"""Continuous lower-limb-only proposal on the source-native ProgrammeMotion chart."""
import numpy as np


def reserved_mask(pts, shots, reservation):
    pts, shots = np.asarray(pts), np.asarray(shots)
    result = np.zeros(len(pts), bool)
    for r in reservation['windows']:
        a, b = r['protect_first_pts'], r['protect_last_pts']
        if b < a or not np.isin([a, b], pts).all():
            raise ValueError('Unbound protection PTS')
        use = (pts >= a) & (pts <= b)
        if not np.all(shots[use] == r['shot']):
            raise ValueError('Unbound protection shot')
        result |= use
    return result


def track_allowed(allowed, end, step):
    end, step = np.asarray(end), np.asarray(step)
    start = end-step
    if np.any(start < 0) or np.any(step < 0) or np.any(end >= len(allowed)):
        raise ValueError('Unbound temporal track')
    bad = np.r_[0, np.cumsum(~np.asarray(allowed, dtype=bool))]
    return bad[end+1] == bad[start]


def spline_basis(times, spacing):
    u=(np.asarray(times)-times[0])/spacing;k=np.floor(u).astype(int);f=u-k
    return k[:,None]+np.arange(4),np.stack(((1-f)**3,3*f**3-6*f*f+4,-3*f**3+3*f*f+3*f+1,f**3),1)/6


def hardware(packet):
    """Additional mounted engineering geometry, never substituted into the saved packet."""
    from .programme_skate_assembly import assembly
    from .programme_boot_ground import rendered_clearance_points
    from scipy.spatial import ConvexHull
    m=packet['mount_local_m'].mean(0);shell=packet['boot_shell_local_m'];rear=m[2,2]-.010;length=m[1,2]-rear
    dim=[length,float(np.median(np.ptp(shell[:,:,0],axis=1))),m[0,1]-m[1,1],m[1,1]-m[4,1],rear-m[3,2],m[5,2]-m[1,2]]
    out=assembly(packet,dim);groups={};pre_shell,pre_rail=rendered_clearance_points(packet);groups['registered_shell']=pre_shell;groups['registered_rail']=pre_rail
    for name in np.unique(out['skate_mesh_parts']):
        v=out['skate_mesh_local_m'][:,np.unique(out['skate_mesh_faces'][out['skate_mesh_parts']==name])];ids=np.unique(np.concatenate([ConvexHull(x).vertices for x in v]));groups[str(name)]=v[:,ids]
    return groups,dim


def angle_quat(v):
    import torch
    # sinc is finite and differentiable at zero. All quaternions are xyzw as in scipy/ProgrammeMotion.
    theta=torch.linalg.vector_norm(v,dim=-1,keepdim=True);return torch.cat((.5*torch.sinc(theta/(2*torch.pi))*v,torch.cos(.5*theta)),-1)


def product(a,b):
    import torch
    return torch.cat((a[...,3:]*b[...,:3]+b[...,3:]*a[...,:3]+torch.cross(a[...,:3],b[...,:3],dim=-1),a[...,3:]*b[...,3:]-(a[...,:3]*b[...,:3]).sum(-1,keepdim=True)),-1)


def mat(q):
    import torch
    x,y,z,w=q.unbind(-1);return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def spin_guard(model,spin,T,I):
    """One-sided derivative of change in COM from the *exported* normalized Hermite chain, including toe & equipment mass."""
    import torch
    t=model.times;ex=np.flatnonzero(spin);h=.00030;ix=np.repeat(ex,2);dr=np.tile([-1,1],len(ex));ts=(t[ix,None]+np.arange(3)*h*dr[:,None]).ravel();base=model.packet;rest=base['rest'];legs=np.array([[1,4,7],[2,5,8]])
    sec=np.searchsorted(t,ts,side='right').clip(1,len(t)-1)-1;dt=np.diff(t);f=(ts-t[sec])/dt[sec];raw=model.rot(ts);rn=np.linalg.norm(raw,axis=-1,keepdims=True);R=mat(T(raw[:,0]/rn[:,0],True));toe=mat(T(raw[:,[10,11]]/rn[:,[10,11]],True));orig=T(raw[:,legs]/rn[:,legs],True);ids=base['mass_ids'];mf=base['mass_fraction'];mo=base['mass_offsets'];w0=[];w1=[];w2=[];toff=[]
    for s in range(2):
        H,K,A,To=1+s,4+s,7+s,10+s
        mass=lambda j:mf[ids==j].sum();weight=lambda j:(mf[ids==j,None]*mo[ids==j]).sum(0)
        w0.append(weight(H)+(mass(K)+mass(A)+mass(To))*(rest[K]-rest[H]));w1.append(weight(K)+(mass(A)+mass(To))*(rest[A]-rest[K]));w2.append(weight(A)+mass(To)*(rest[To]-rest[A]));toff.append(weight(To))
    def mv(m,v):return (m@v[...,None]).squeeze(-1)
    h0=T(w0,True);h1=T(w1,True);h2=T(w2,True)+mv(toe,T(toff,True));R=R[:,None]
    def mass(q):
        ro=mat(q);r0=R@ro[:,:,0];r1=r0@ro[:,:,1];r2=r1@ro[:,:,2];return (mv(r0,h0)+mv(r1,h1)+mv(r2,h2))[...,2].sum(1)
    m0=mass(orig);index=I(sec);ww=T(np.stack([2*f**3-3*f*f+1,(f**3-2*f*f+f)*dt[sec],-2*f**3+3*f*f,(f**3-f*f)*dt[sec]],1),True)[:,:,None,None,None];dt=T(t[2:]-t[:-2],True)[:,None,None,None];assert np.max(abs(np.diff(np.diff(t))))<1e-10
    left=np.where(dr<0,np.nextafter(t[ix],-np.inf),t[ix]);acc=T(np.concatenate([model.com_acceleration(zz)[:,2] for zz in np.array_split(left,max(1,len(left)//180))]),True)
    def evaluate(q):
        q=q.to(torch.float64);q=q/q.norm(dim=-1,keepdim=True);vel=(q[2:]-q[:-2])/dt;vel=torch.cat((vel[:1],vel,vel[-1:]));vel=vel-q*(q*vel).sum(-1,keepdim=True);qr=(ww[:,0]*q[index]+ww[:,1]*vel[index]+ww[:,2]*q[index+1]+ww[:,3]*vel[index+1]);qr=qr/qr.norm(dim=-1,keepdim=True);delta=(mass(qr)-m0).reshape(-1,3);a=acc+(delta[:,0]-2*delta[:,1]+delta[:,2])/(h*h);return a,acc
    return evaluate


def fit(model,cam,d,meta,dest,log,steps,device):
    import torch,time
    from scipy.ndimage import gaussian_filter1d,maximum_filter1d
    from .action_clip_input import _sha256
    from .programme_world_motion import quat_matrices,ProgrammeMotion
    def T(x,double=False):return torch.as_tensor(np.asarray(x),device=device,dtype=torch.float64 if double else torch.float32)
    def I(x):return torch.as_tensor(np.asarray(x),device=device,dtype=torch.long)
    def mv(m,v):return (m@v[...,None]).squeeze(-1)
    n=len(model.times);p=model.packet;legs=np.array([[1,4,7],[2,5,8]]);cloud=d['cloud'];uv=d['proj'][...,:2];family=d['families'].tolist();t=model.times;st=model(t);j=st['joints'];R=st['rotations'];groups,dimensions=hardware(p);cl=np.concatenate(list(groups.values()),axis=1);geometry_slices=[];off=0
    for name,v in groups.items():geometry_slices.append((name,slice(off,off+v.shape[1])));off+=v.shape[1]
    oldlevel=j[:,[7,8],2,None]+np.einsum('nsi,svi->nsv',R[:,[7,8],2],cl);oldlow=oldlevel.min(2);knot,basis=spline_basis(t,.080);seed=np.clip((-.012-oldlow)/.028,0,1)
    vobs=uv[d['p_i'][:,None],d['p_s'][:,None],d['p_ids']];res=(vobs*d['p_bary'][...,None]).sum(1)-d['p_target'];err=np.linalg.norm(res,axis=-1);normal=(d['p_normal']!=0).any(1);err[normal]=abs((res[normal]*d['p_normal'][normal]).sum(1));all_names=np.array(family)[d['p_family']];mach=np.char.startswith(all_names,'machine_');soft=np.where(mach,np.clip((err-15)/22,0,1)*.55,np.clip((err-4)/12,0,1));np.maximum.at(seed,(d['p_i'],d['p_s']),soft)
    seed=np.maximum(seed,np.clip((oldlow-.040)/.070,0,1)*d['plant']);gate=gaussian_filter1d(maximum_filter1d(seed,9,axis=0),2.0,axis=0);gate[gate<.07]=0
    # Flight controls and neighbouring knots are identically copied; a source reservation is not a pose lock.
    from scipy.ndimage import distance_transform_edt
    shoulder=np.clip((distance_transform_edt(~d['protected'])-2)/7,0,1);gate*=((3-2*shoulder)*shoulder**2)[:,None];spinamp=gaussian_filter1d(maximum_filter1d(d['spin'].astype(float),15),3);gate*=1-.70*spinamp[:,None]
    # Never infer a new stance from the hidden side of the near boards.
    feet=np.asarray(cam.shot_ids);board=(feet=='s19')|(feet=='s20');occluded=board & ~d['visible'].any(1)&~d['blocked'];phi=np.clip((distance_transform_edt(~occluded)-1)/5,0,1);gate*=((3-2*phi)*phi**2)[:,None]
    if not np.any(gate):raise ValueError('No supported correction')
    jac=[];scale=cam.info['metres_per_scene_unit'];xyz=np.stack((j[:,[4,5]],j[:,[7,8]]),2)
    for a in range(0,n,256):
        ii=np.arange(a,min(a+256,n));J=cam.with_jacobian(xyz[ii].reshape(len(ii),4,3)/scale,ii)[1]/scale;jac.extend(J.reshape(len(ii),2,2,2,3))
    jac=T(jac);baseuv=T(uv);qq=T(p['local_quaternion'][:,legs],True);rr=T(R[:,0,None],True);hip=T(j[:,[1,2]],True);rest=p['rest'];seg1=T(rest[[4,5]]-rest[[1,2]],True);seg2=T(rest[[7,8]]-rest[[4,5]],True);g=T(gate);kn=I(knot);bs=T(basis)[:,:,None,None];ctrl=torch.nn.Parameter(T(np.zeros((knot.max()+1,2,7))));amp=T([.14,.14,.14,.20,.36,.32,.32]);base_cloud=T(cloud);geo=T(cl);aux=T(d['plant']);G0=T(R[:,[7,8]]);J0=T(j[:,[4,5]]);A0=T(j[:,[7,8]]);basegear=T(st['skates']);dry=spin_guard(model,d['spin'],T,I);weights=dict(machine_knee=1.1,machine_ankle=.7,machine_toe=.6,machine_heel=.65,lower_outline=.095,steel_ridge=.22,dev_pair=85.,dev_s18=68.,cut_steel=45.,cut_left_knee=30.,cut_right_boot=24.,sit_boot=12.,free_boot=12.,free_knee=18.,named_ends=17.,named_toe=18.,named_visible_rail=20.,twizzle_rail=16.)
    def arrays(tag):
        return {k[len(tag)+1:]:(I(v) if v.dtype.kind in 'iu' else T(v)) for k,v in d.items() if k.startswith(tag+'_')}
    pp=arrays('p');ff=arrays('f');rf=arrays('r');fw=T([weights[nm] for nm in family]);i,s=pp['i'],pp['s'];pi=pp['ids'];pb=pp['bary'];pw=pp['wt']*fw[pp['family']];isnorm=(pp['normal']!=0).any(1);fi=ff['i'];fb=ff['b'];fs=ff['s'];fid=ff['ids'];fa=ff['bary0'];fe=ff['bary1'];ft=ff['target'];flowfit=ff['step']==1
    def bary(x,ids,side,idx,coeff):return (x[ids[:,None],side[:,None],idx]*coeff[...,None]).sum(1)
    opt=torch.optim.Adam([ctrl],lr=.065);knorm=1/n;device_name=torch.cuda.get_device_name() if device.startswith('cuda') else 'CPU';dev='GPU '+device_name if device.startswith('cuda') else 'CPU';dt=T(np.diff(t))[:,None,None,None];tweight=T(np.where((t>=170.52)&(t<=171.72),7.,1.))
    def robust(x):return 2*(torch.sqrt(1+x)-1)
    def calc():
        v=(torch.tanh(ctrl[kn])*bs).sum(1)*amp*g[...,None];knee=torch.stack([v[...,3],v[...,3]*0,v[...,3]*0],-1);angle=torch.stack([v[...,:3],knee,v[...,4:]],2);q=product(qq,angle_quat(angle.double()));ld=mat(q);h=rr@ld[:,:,0];k=h@ld[:,:,1];f=k@ld[:,:,2];kne=hip+mv(h,seg1);ank=kne+mv(k,seg2);dk=kne.float()-J0;da=ank.float()-A0;drot=f.float()-G0;dv=da[:,:,None]+torch.einsum('nsij,svj->nsvi',drot,base_cloud);delta=torch.cat((dk[:,:,None],da[:,:,None],dv),2);screen=torch.cat((mv(jac[:,:,0,None],dk[:,:,None]),mv(jac[:,:,1,None],delta[:,:,1:])),2);xy=baseuv+screen
        delta=bary(xy,i,s,pi,pb)-pp['target'];e2=torch.where(isnorm,(delta*pp['normal']).sum(-1).square(),delta.square().sum(-1));rv=robust(e2/pp['sigma'].square())*pw;out={}
        for ffam,name in enumerate(family):
            if name not in ('twizzle_rail','named_visible_rail'):out[name]=rv[pp['family']==ffam].sum()*knorm
        i0,s0=rf['i'],rf['s'];ends=xy[i0,s0,5:8];B=ends[:,1:]-ends[:,:-1];V=rf['target'][:,None]-ends[:,:-1];frac=((B*V).sum(-1)/B.square().sum(-1).clamp_min(.01)).clamp(0,1);r2=(V-frac[...,None]*B).square().sum(-1).amin(1);out['finite_visible_steel']=(robust(r2/rf['sigma'].square())*rf['wt']*fw[rf['family']]).sum()*knorm
        flow=bary(xy,fi,fs,fid,fe)-bary(xy,fb,fs,fid,fa)-ft;stable=(ft.norm(dim=-1)<3).float();out['leather_20ms']=(robust(flow[flowfit].square().sum(-1)/2.5**2)*(.16+.32*stable[flowfit])).sum()*knorm
        z=ank[...,2,None].float()+torch.einsum('nsj,svj->nsv',f[...,2,:].float(),geo);per=torch.stack([z[:,:,sl].amin(-1) for _,sl in geometry_slices],-1);low=per.amin(-1);rail=per[...,1];mid=basegear[:,:,4]+dv[:,:,4];out['solid_hardware']=(robust(((-low-.006).relu()/.018).square())*2.7).sum()*knorm;out['filmed_support']=(aux*robust(((rail-.027).relu()/.021).square())).sum()*knorm;out['support_mid']=(aux*robust(((mid[...,2]-.045).relu()/.028).square())).sum()*knorm
        dr2=torch.diff(dv[:,:,3:6],n=2,dim=0);world=basegear[:,:,3:]+dv[:,:,3:6];speed=(world[1:]-world[:-1])/dt;oldv=(basegear[1:,:,3:]-basegear[:-1,:,3:])/dt;out['blade_speed']=(robust(((speed-oldv).norm(dim=-1)/.95).square())*tweight[1:,None,None]).mean()*1.4;out['blade_accel']=robust((dr2.norm(dim=-1)/.004).square()).mean()*1.5;out['blade_impulse']=robust((torch.diff(world,n=2,dim=0).norm(dim=-1).sub(.018).relu()/.009).square()).mean()*.18
        nk=torch.diff(dk,n=2,dim=0);out['knee_curvature']=robust((nk.norm(dim=-1)/.0026).square()).mean()*.7;out['angle_trust']=(v/T([.06,.055,.055,.09,.14,.13,.14])).square().mean()*1.3;out['material_trust']=robust((screen[:,:,3:8].norm(dim=-1)/5).square()).mean()*.48;out['knee_trust']=robust((dk.norm(dim=-1)/.021).square()).mean()*.6
        out['angle_smooth']=(torch.diff(v,n=2,dim=0)/.013).square().mean()+.15*(torch.diff(v,dim=0)/.025).square().mean();ac,base_ac=dry(q);bad=(torch.minimum(base_ac,base_ac*0-10.)-ac-.12).relu();out['spin_com_right_left']=48*bad.square().mean()+.018*bad.square().max();return sum(out.values()),out,q,v
    log('solve_layout',device=dev,precisions='FP32 source/FP64 quaternion+Hermite mass',n=n,active_controls=int((gate>0).sum()),cubic_knots=ctrl.shape[0],dimensions=dimensions,geometry={nm:sl.stop-sl.start for nm,sl in geometry_slices},rows={'point_normal':len(i),'flow':int(flowfit.sum()),'finite_steel':len(rf['i']),'spin_one_sided':int(d['spin'].sum()*2)},reserved_sha256=meta['reserved_sha256'],reserved_native=int(d['blocked'].sum()),candidate=str(dest),domain_failures=0)
    def snapshot(q):
        outq=p['local_quaternion'].copy();qqq=q.detach().cpu().numpy();active=gate>0
        for s in (0,1):outq[np.ix_(np.flatnonzero(active[:,s]),legs[s])]=qqq[active[:,s],s]
        packet=dict(p,local_quaternion=outq);ProgrammeMotion(packet)
        # In write scope only the named NPZ may be present in F. Stage in Q on the same drive, then atomically replace.
        tmp=dest.parent.parent/'quality_1128'/'lower_pending.npz';
        with tmp.open('wb') as h:np.savez_compressed(h,**packet)
        tmp.replace(dest);return _sha256(dest)
    best=1e300;bestq=None;last=None
    for epoch in range(steps+1):
        tic=time.monotonic();loss,parts,q,v=calc();value=float(loss.detach());finite=np.isfinite(value)
        if not finite:log('domain_failure',device=dev,step=epoch,reason='non-finite objective',candidate=str(dest));raise FloatingPointError('Non-finite leg trial')
        accepted=value<best
        if accepted:best=value;bestq=q.detach().clone()
        log('iteration',device=dev,step=epoch,objective=value,terms={k:round(float(vv.detach()),8) for k,vv in parts.items()},elapsed_eval_s=time.monotonic()-tic,accepted_best=bool(accepted),proposal='Adam (non-monotone trial allowed); saved output is best evaluated objective',lr=opt.param_groups[0]['lr'],damping=None,domain_failures=0,blocks=ctrl.shape[0],candidate=str(dest))
        if epoch in (8,steps):
            sha=snapshot(bestq);log('checkpoint' if epoch<steps else 'fit_complete',device=dev,step=epoch,best=best,sha256=sha,candidate=str(dest))
        if epoch==steps:break
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([ctrl],4.0);opt.step()
        if epoch in (int(.52*steps),int(.80*steps)):opt.param_groups[0]['lr']*=.45
    return dest


def main():
    import argparse, json, time, uuid
    from pathlib import Path
    from .programme_world_motion import ProgrammeMotion
    from .programme_world_fit import calibration
    from .action_clip_input import _sha256
    from .quality_leg_evidence import prepare
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('prepare','fit','polish','select','review'));cli.add_argument('--programme',type=Path,required=True);cli.add_argument('--work',type=Path,required=True);cli.add_argument('--steps',type=int,default=88);cli.add_argument('--device',default='cuda');args=cli.parse_args();a=args.programme.resolve();w=args.work.resolve();q=w/'quality_1128';q.mkdir(exist_ok=True);F=w/'full_world';base=F/'world_jin463.npz';dest=F/'jin_quality_leg_1128.npz';logfile=q/'lower.jsonl';run=str(uuid.uuid4());start=time.monotonic()
    def log(stage,**row):
        payload=dict(stage=stage,run=run,elapsed_s=round(time.monotonic()-start,4),**row)
        with logfile.open('a',encoding='utf8') as h:h.write(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n')
        if stage not in ('iteration','trial'):print(stage,flush=True)
    log('start',phase=args.stage,log=str(logfile),device='CPU',parent=str(base),candidate=str(dest));reg=a/'s14_boards_1118.json';rec,pts,_,cam=calibration(reg);model=ProgrammeMotion(base);np.testing.assert_array_equal(pts,model.packet['pts']);assert all(str(model.packet[k+'_sha256'])==rec[k]['sha256'] for k in ('source','camera'))
    cache=q/'lower_evidence.npz';header=q/'lower_inputs.json';reserved_hash=_sha256(q/'reserved_pts.json');evidence_code=_sha256(Path(__file__).with_name('quality_leg_evidence.py'))
    if args.stage=='prepare':
        arr,meta=prepare(a,w,model,cam,log);meta.update(parent_sha256=_sha256(base),reserved_sha256=reserved_hash,code_sha256=evidence_code)
        with cache.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**arr)
        cache.with_suffix('.tmp').replace(cache);meta['cache_sha256']=_sha256(cache);header.write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding='utf8');log('prepared',device='CPU',rows={k:len(arr[k+'_i']) for k in ('p','m','f','r')},cache_sha256=meta['cache_sha256']);return
    meta=json.loads(header.read_text(encoding='utf8'));assert meta['parent_sha256']==_sha256(base) and meta['reserved_sha256']==reserved_hash and meta['code_sha256']==evidence_code and meta['cache_sha256']==_sha256(cache)
    with np.load(cache) as z:arr=dict(z)
    if args.stage=='fit':fit(model,cam,arr,meta,dest,log,args.steps,args.device)
    elif args.stage=='polish':
        from .quality_leg_cut import polish
        polish(reg,cam,model,arr,dest,q,log)
    elif args.stage=='select':
        from .quality_leg_cut import select_trial
        select_trial(cam,model,arr,dest,q,log)
    else:
        from .quality_leg_review import review
        review(model,cam,arr,meta,dest,q,log)


if __name__=='__main__':main()
