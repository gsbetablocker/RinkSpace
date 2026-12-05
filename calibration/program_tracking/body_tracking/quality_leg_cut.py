"""Jointly fit the loaded shoe's direction, centre, support and knee at a change of viewpoint."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation


def level_seed(axis):
    a=axis/np.linalg.norm(axis,axis=1,keepdims=True);b=a.copy();b[:,2]=0;b/=np.linalg.norm(b,axis=1,keepdims=True).clip(1e-9);cross=np.cross(a,b);v=np.linalg.norm(cross,axis=1,keepdims=True);return Rotation.from_rotvec(cross/v.clip(1e-9)*np.arctan2(v,(a*b).sum(1,keepdims=True))).as_matrix()


def polish(reg,cam,base,arr,dest,qdir,log):
    import torch,time
    from .quality_leg import angle_quat,mat,spline_basis,hardware
    from .quality_leg_evidence import projection
    from .programme_world_motion import ProgrammeMotion,make_quat,quat_matrices
    from .action_clip_input import _sha256
    path=qdir/'lower_cut_underside.json';read=json.loads(path.read_text(encoding='utf8'));m=ProgrammeMotion(dest);p=m.packet;t=m.times;clock=p['pts'];new0=_sha256(dest);rows=read['rows'];assert read['source_sha256']==str(p['source_sha256']) and read['time_base']==p['time_base'].tolist()
    ids=np.flatnonzero((t>=170.70)&(t<=171.68));assert not arr['blocked'][ids].any();ev=np.array([np.searchsorted(clock,r['pts']) for r in rows]);np.testing.assert_array_equal(clock[ev],[r['pts'] for r in rows]);assert (cam.shot_ids[ev]==read['shot']).all() and not arr['blocked'][ev].any()
    uv=projection(m,cam,arr['cloud'])[ids,0,:,:2];s=m(t[ids]);j=s['joints'];R=s['rotations'];l=quat_matrices(p['local_quaternion'][ids]);r0=R[:,7];hip=j[:,1];ank=j[:,7];knee=j[:,4];dt=np.diff(t[ids]);g=np.asarray(s['skates'][:,0]);tt=t[ids];n=len(tt);scale=cam.info['metres_per_scene_unit'];_,jac=cam.with_jacobian(j[:,[4,7]]/scale,ids);jac=jac/scale;cloth=arr['cloud'][0];geom,_=hardware(p);sh=np.concatenate([x[0] for x in geom.values()]);geom_slices=np.cumsum([0]+[x.shape[1] for x in geom.values()]);
    def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
    gate=smooth((tt-170.78)/.18)*smooth((171.60-tt)/.17);knot,coef=spline_basis(tt,.050);K=int(knot.max()+1);M=np.zeros((n,K));np.add.at(M,(np.arange(n)[:,None],knot),coef)
    seed=level_seed(g[:,5]-g[:,3]);seedrot=Rotation.from_matrix(r0.transpose(0,2,1)@seed@r0).as_rotvec();seedrot*= (smooth((tt-171.03)/.07)*smooth((171.44-tt)/.10))[:,None];start=np.zeros((K,7));start[:,4:]=np.linalg.lstsq(M,seedrot,rcond=1.e-8)[0];dev='cuda';dtype=torch.float64
    def T(x):return torch.as_tensor(np.asarray(x),dtype=dtype,device=dev)
    def I(x):return torch.as_tensor(np.asarray(x),dtype=torch.long,device=dev)
    def mv(a,v):return (a@v[...,None]).squeeze(-1)
    def make_r(v):return mat(angle_quat(v))
    def sq(z):return z.square().sum(-1)
    def robust(x):return 2*(torch.sqrt(1+x)-1)
    def vec(e):return robust(sq(e)).mean()
    mu=T(M);tgate=T(gate[:,None]);C=torch.nn.Parameter(T(start));oldrot=T(r0);H0=T(R[:,1]);K0=T(l[:,4]);sz0=T(p['rest'][4]-p['rest'][1]);sz1=T(p['rest'][7]-p['rest'][4]);basecloud=T(cloth);camjac=T(jac);pix=T(uv);j0,k0,a0=T(hip),T(knee),T(ank);pts0=T(g);hardware_pts=T(sh);oi=I(ev-ids[0]);obs=T([r['uv'] for r in rows]);limits=T([r['v_band'] for r in rows]);wsec=T(smooth((tt-170.85)/.2)*smooth((171.52-tt)/.16));mid0=base(t[ids])['skates'][:,0,4];vel_ref=T(np.diff(mid0,axis=0));parms=p['local_quaternion'];part=[]
    for name,weight in [('machine_knee',1),('machine_ankle',1.6),('machine_toe',2.2),('machine_heel',2.2),('cut_steel',55),('cut_left_knee',35),('lower_outline',.07),('steel_ridge',.16)]:
        fm=arr['families'].tolist().index(name);keep=(arr['p_family']==fm)&(arr['p_s']==0)&np.isin(arr['p_i'],ids);ii=I(arr['p_i'][keep]-ids[0]);part.append((name,ii,I(arr['p_ids'][keep]),T(arr['p_bary'][keep]),T(arr['p_target'][keep]),T(arr['p_normal'][keep]),T(arr['p_sigma'][keep]),T(arr['p_wt'][keep])*weight))
    fl=json.loads((qdir.parent/'penultimate_entry_1125/same_camera_flow.json').read_text(encoding='utf8'));assert fl['source_sha256']==read['source_sha256'];flow=[r for r in fl['rows'] if r['role']=='fit' and r['kind']==4 and np.isin([r['pts'],r['end_pts']],clock[ids]).all()];bi=np.searchsorted(clock,[r['pts'] for r in flow]);ei=np.searchsorted(clock,[r['end_pts'] for r in flow]);assert np.all(cam.shot_ids[bi]==cam.shot_ids[ei]);bf,ef=I(bi-ids[0]),I(ei-ids[0]);fo=T([r['duv'] for r in flow]);lr=.022;opt=torch.optim.Adam([C],lr=lr)
    def evaluate():
        u=(mu@C)*tgate;h=H0@make_r(u[:,:3]);k=h@K0@make_r(u[:,3:4]*T([1,0,0]));f=oldrot@make_r(u[:,4:]);kn=j0+mv(h,sz0);an=kn+mv(k,sz1);dkn=kn-k0;da=an-a0;dc=da[:,None]+torch.einsum('nij,kj->nki',f-oldrot,basecloud);dp=torch.cat((mv(camjac[:,0],dkn)[:,None],mv(camjac[:,1],da)[:,None],mv(camjac[:,1,None],dc)),1);x=pix+dp;rail=x[:,5:8];middle=pts0[:,4]+dc[:,4];z=an[:,2,None]+torch.einsum('nj,kj->nk',f[:,2],hardware_pts);low=z.amin(-1);terms={}
        for name,ii,idx,bary,target,normal,sigma,wt in part:
            v=(x[ii[:,None],idx]*bary[...,None]).sum(1)-target;rs=torch.where(normal.norm(dim=-1)>.5,(v*normal).sum(-1).square(),sq(v));terms[name]=(robust(rs/sigma.square())*wt).sum()/n
        v=obs[:,:,None]-rail[oi,None,:-1];seg=(rail[oi,1:]-rail[oi,:-1])[:,None];frac=((v*seg).sum(-1)/sq(seg).clamp_min(.1)).clamp(0,1);distance=sq(v-frac[...,None]*seg).amin(-1);terms['blurred_visible_segment']=10*robust(distance/6.**2).mean();rv=rail[oi,:,1];ex=(limits[:,0:1]-rv).relu()+(rv-limits[:,1:2]).relu();terms['vertical_evidence_band']=5*robust((ex/7).square()).mean();terms['hardware']=6*(wsec*robust(((-low-.004).relu()/.009).square())).mean();terms['loaded_rocker']=3*(wsec*robust(((middle[:,2]-.019).relu()/.011).square())).mean();terms['depth_trust']=.38*vec(da/.035)+.5*vec(dkn/.016);terms['rotation']=.06*vec(u[:,4:]/.48)+.2*vec(u[:,:4]/.12);terms['angle_jerk']=.20*vec(torch.diff(u,n=2,dim=0)/.048);terms['blade_motion']=4*vec((torch.diff(middle,dim=0)-vel_ref)/.009)+.9*vec(torch.diff(dc[:,3:6],n=2,dim=0)/.0055);terms['source_steel_velocity']=4*vec((x[ef,6]-x[bf,6]-fo)/3);return sum(terms.values()),terms,torch.stack([T(R[:,0]).transpose(-1,-2)@h,h.transpose(-1,-2)@k,k.transpose(-1,-2)@f],1)
    best=1e300;bestL=None;log('cut_layout',device='GPU NVIDIA',blocks=K,pts=clock[ids[[0,-1]]].tolist(),source=path.as_posix(),sha256=_sha256(path),parent_stage_sha256=new0,fit_velocity=len(flow),new_source_rows=len(oi),photo_reserved=0,step_domain='hip x3, knee hinge, free global ankle x3; independent rigid direction and hip+knee anchoring');
    for it in range(161):
        starttime=time.monotonic();loss,terms,L=evaluate();v=float(loss.detach());accepted=v<best
        if not np.isfinite(v):raise ValueError('Nonfinite cut pose')
        if accepted:best=v;bestL=L.detach().cpu().numpy()
        log('iteration',phase='cut_joint_FK',step=it,objective=v,terms={k:round(float(z.detach()),7) for k,z in terms.items()},accepted_best=bool(accepted),lr=opt.param_groups[0]['lr'],damping=None,domain_failures=0,device='GPU NVIDIA',blocks=K,elapsed_eval_s=time.monotonic()-starttime,candidate=str(dest));
        if it==160:break
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([C],45);opt.step()
        if it in (85,136):opt.param_groups[0]['lr']*=.4
    qnew=parms.copy();jj=[1,4,7];active=gate>0;take=np.ix_(ids[active],jj);newq=make_quat(bestL[active]);old=qnew[take];qnew[take]=np.where((newq*old).sum(-1,keepdims=True)<0,-newq,newq);packet=dict(p,local_quaternion=qnew);ProgrammeMotion(packet);trial=qdir/'lower_cut_trial.npz';
    with trial.open('wb') as fh:np.savez_compressed(fh,**packet)
    log('cut_trial_written',device='CPU',path=str(trial),sha256=_sha256(trial),source_sha256=_sha256(path),fit_best=best,controls=int(active.sum()));return trial


def select_trial(cam,base,d,dest,q,log):
    """Choose by cut development material, native/fractional physics and invariants; no protected image checks."""
    from .action_clip_input import _sha256
    from .quality_leg import hardware
    from .quality_leg_review import kinematics
    from .programme_world_motion import ProgrammeMotion
    from .programme_motion_overlay import project_material
    trial=q/'lower_cut_trial.npz';first=ProgrammeMotion(dest);nextm=ProgrammeMotion(trial);clock=base.packet['pts'];t=base.times;ids=np.flatnonzero((t>=170.52)&(t<=171.72));s=first.packet;e=nextm.packet
    assert set(s)==set(e)
    for k in s:
        if k!='local_quaternion':np.testing.assert_array_equal(s[k],e[k])
    bones=[1,4,7];lock=np.setdiff1d(np.arange(55),bones);np.testing.assert_array_equal(s['local_quaternion'][:,lock],e['local_quaternion'][:,lock]);mask=(t>170.78)&(t<171.60);np.testing.assert_array_equal(s['local_quaternion'][~mask],e['local_quaternion'][~mask]);assert not d['blocked'][ids].any()
    r=json.loads((q/'lower_cut_underside.json').read_text(encoding='utf8'));xx=np.searchsorted(clock,[row['pts'] for row in r['rows']]);photo=np.array([row['uv'] for row in r['rows']]);band=np.array([row['v_band'] for row in r['rows']]);geom,_=hardware(s);railcol=list(geom).index('registered_rail');dense=np.r_[np.column_stack([t[ids[:-1]]+v*np.diff(t[ids]) for v in [0,.25,.5,.75]]).ravel(),t[ids[-1]]];stats=[]
    for fn in [base,first,nextm]:
        uv=project_material(cam,fn,xx,lambda state:state['skates'][:,0,3:])[...,:2];g=uv[:,1:]-uv[:,:-1];z=photo[:,:,None]-uv[:,None,:-1];a=(g[:,None]*z).sum(-1)/np.maximum(.1,(g*g).sum(-1)[:,None]);dist=np.linalg.norm(z-a.clip(0,1)[...,None]*g[:,None],axis=-1).min(-1);dh=np.maximum(0,band[:,:1]-uv[:,:,1])+np.maximum(0,uv[:,:,1]-band[:,1:]);res=kinematics(fn,dense,geom);rl=res['z'][:,:,railcol];where=np.argmin(abs(dense-171.22));midx=np.argmin(abs(dense-171.08));steps=np.linalg.norm(np.diff(res['mid'][midx+4*np.array([-2,-1,0,1]),0,:2],axis=0),axis=1)
        eligible=(d['p_s']==0)&np.isin(d['p_i'],ids)&(d['p_family']==d['families'].tolist().index('cut_steel'));i=d['p_i'][eligible];src=d['p_target'][eligible];exact=project_material(cam,fn,i,lambda state:state['skates'][:,0,4,None])[:,0,:2];e1=np.linalg.norm(exact-src,axis=-1);stats.append(dict(development_stroke_p50_px=float(np.median(dist)),development_stroke_p90_px=float(np.percentile(dist,90)),max_outside_blur_band_px=float(dh.max()),fit_loaded_mid_p50_px=float(np.median(e1)),fit_loaded_mid_p90_px=float(np.percentile(e1,90)),min_left_rail_quarter_m=float(rl[:,0].min()),native_rail_below_2cm=int((rl[::4]<-.02).any(1).sum()),left_cut_steps_m=steps.tolist(),z17122_rail_and_mid_m=[float(rl[where,0]),float(res['mid'][where,0,2])],left_speed_max_m_s=float(res['speed'][:,0].max())))
    parent,old,new=stats;tests={'better_visible_underside':new['development_stroke_p90_px']<old['development_stroke_p90_px'],'better_low_rail':new['min_left_rail_quarter_m']>old['min_left_rail_quarter_m']+.02,'still_fits_loaded_mid':new['fit_loaded_mid_p90_px']<max(6.,parent['fit_loaded_mid_p90_px']),'glide_not_stopped':min(new['left_cut_steps_m'])>.75*min(parent['left_cut_steps_m']),'no_large_new_impulse':new['left_speed_max_m_s']<1.35*parent['left_speed_max_m_s']};use=all(tests.values());h=[_sha256(dest),_sha256(trial)];out=dict(parent463=parent,first_proposal=old,cut_trial=new,first_proposal_sha256=h[0],trial_sha256=h[1],tests=tests,selected=use,rows=r,source_sha256=_sha256(q/'lower_cut_underside.json'),protected_source_used=False);(q/'lower_cut_comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');
    if use:trial.replace(dest)
    log('cut_selection',device='CPU',tests=tests,selected=use,sha256=_sha256(dest),candidate=str(dest));print(json.dumps(out['tests']),flush=True);return out
