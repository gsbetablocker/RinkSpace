"""Smooth and source-fit actual upper limb joint rotations throughout the Lutz turn."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment
from calibration.program_tracking.body_tracking.rebuild_exposure_body import moving_projection
from whole_pose_audit import BASE,OUT,SurfaceAudit,log
from whole_pose_repair import E,save,farthest
from whole_pose_source import baseline
from runner_image_review import WORK,read_json,digest,write
from query_single_motion import ProgrammeMotion
from visual_body_controls import Projection,rotate,T
import review_single_motion as video


IDS=np.array([13,14,16,17,18,19,20,21])


def quaternions(r):
    q=Rotation.from_matrix(r.reshape(-1,3,3)).as_quat().reshape(*r.shape[:-2],4)
    for i in range(1,len(q)):q[i]*=np.where((q[i-1]*q[i]).sum(-1,keepdims=True)<0,-1.,1.)
    return q


def original_arm_targets(current,times):
    """Retarget the observed original wrists onto the corrected moving thorax."""
    from calibration.program_tracking.body_tracking.continuous_skate_mount import _unit
    def turn(a,b):
        a=_unit(a);b=_unit(b);v=np.cross(a,b);sn=np.linalg.norm(v,axis=-1)
        return Rotation.from_rotvec((_unit(v)*np.arctan2(sn,(a*b).sum(-1))[...,None]).reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
    def pose(m):
        q=m(times,surface=False);r=q['body_local_rotation'];g=np.empty((len(times),22,3,3))
        g[:,0]=q['root_rotation']
        for n,parent in enumerate((0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19),1):
            g[:,n]=g[:,parent]@r[:,n-1]
        return q['native22_m'],g
    j,g=pose(ProgrammeMotion(BASE));j1,g1=pose(current)
    sh=j1[:,13:15]+j[:,16:18]-j[:,13:15]
    upper=j[:,18:20]-j[:,16:18];lower=j[:,20:22]-j[:,18:20]
    a=np.linalg.norm(upper,axis=-1);b=np.linalg.norm(lower,axis=-1)
    end=j[:,20:22]-sh;axis=_unit(end);dist=np.clip(np.linalg.norm(end,axis=-1),abs(a-b)+1.e-5,a+b-1.e-5)
    along=(dist**2+a**2-b**2)/(2*dist);guide=j[:,18:20]-sh
    radial=_unit(guide-axis*(axis*guide).sum(-1,keepdims=True))
    u=axis*along[...,None]+radial*np.sqrt(np.maximum(0.,a*a-along*along))[...,None]
    l=axis*dist[...,None]-u
    collar=g[:,13:15];shoulder=turn(upper,u)@g[:,16:18];elbow=turn(lower,l)@g[:,18:20]
    parent=np.concatenate([np.repeat(g1[:,9:10],2,axis=1),collar,shoulder,elbow],axis=1)
    world=np.concatenate([collar,shoulder,elbow,g[:,20:22]],axis=1)
    return quaternions(parent.swapaxes(-2,-1)@world)


def run():
    shoulder='--shoulder' in sys.argv
    pixels_only='--pixels' in sys.argv
    retarget='--retarget' in sys.argv
    src=OUT/'programme_final'
    dest=OUT/('joint_replay' if retarget else 'source_checked_motion' if pixels_only else 'lutz_full_programme' if shoulder else 'final_motion')
    m=ProgrammeMotion(src);mount=m.ref.continuous_skate_mount
    all_t=m.pts/12800;ids=np.flatnonzero((all_t>=116.64)&(all_t<=119.04));t=all_t[ids];n=len(t)
    dt=.005;dense=np.arange(round(t[0]/dt),round(t[-1]/dt)+1)*dt
    clock=dense-m.start
    def original(sec):
        r=m(sec,surface=False)['body_local_rotation'][:,IDS-1];return quaternions(r)
    q0=original(dense);near=original(np.r_[dense[0]-.0001,dense[0]+.0001,dense[-1]-.0001,dense[-1]+.0001])
    for i,j in enumerate([0,0,-1,-1]):near[i]*=np.where((near[i]*q0[j]).sum(-1,keepdims=True)<0,-1.,1.)
    d1=np.stack([near[1]-near[0],near[3]-near[2]])/.0002
    phase=np.clip(np.minimum(dense-dense[0],dense[-1]-dense)/.17,0,1)
    phase=phase*phase*(3-2*phase)
    with np.load(src/'candidate.npz') as z:
        x=z['csk_anatomy_controls'];bones=z['csk_anatomy_bones'];extra={k[4:]:z[k] for k in ('csk_pelvis_seconds','csk_pelvis_offset_m')}
    with np.load(OUT/'programme_final_scan.npz') as z:native=dict(z)
    with np.load(OUT/'programme_final_half.npz') as z:half=dict(z)
    with np.load(OUT/'baseline_scan.npz') as z:old=z['counts'][ids]
    with np.load(OUT/'original_half.npz') as z:oldhalf=z['counts'][ids[:-1]]
    with np.load(src/'result.npz') as z:
        J=z['native22_world_mid'][ids];G=z['native_body_FK_world_R_mid'][ids];CO=z['COCO_world_mid'][ids];UV=z['COCO_uv'][ids]
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:det=z['raw'][ids,:17]
    chosen=[5,6,7,8,9,10];owners=[16,17,18,19,20,21]
    proj=Projection(m);bias=T(UV[:,chosen])-proj.proj(T(CO[:,chosen])/proj.ratio,ids)
    offsets=T((G[:,owners].swapaxes(-1,-2)@(CO[:,chosen]-J[:,owners])[...,None])[...,0])
    confid=np.nan_to_num(np.clip((det[:,chosen,2]-.7)/1.7,0,1))
    err=np.linalg.norm(UV[:,chosen]-det[:,chosen,:2],axis=-1);confid*=np.isfinite(err)&(err<65)
    obs=T(np.nan_to_num(det[:,chosen,:2]));w=T(confid)
    parent=T(G[:,9,None]);P=T(J[:,[13,14]])
    rest=m.ref.body.J*m.ref.body.scale*m.ref.binding.ratio
    steps=T(np.stack([rest[[16,17]]-rest[[13,14]],rest[[18,19]]-rest[[16,17]],rest[[20,21]]-rest[[18,19]]]))
    mesh=m.ref.binding.surface;labels=skin_assignment(mesh)
    pick=np.array([farthest(mesh.shaped,np.flatnonzero(labels==j),20) for j in [18,19,20,21]])
    trunk=np.flatnonzero(np.isin(labels,[0,3,6,9,12,15]))
    locals_=[];anchors=[];normals=[]
    for block in np.array_split(np.arange(n),12):
        for j,skin in zip(block,m(t[block],surface=True)['body_vertices_m']):
            v=skin[pick];locals_.append((G[j,owners[2:],None].swapaxes(-1,-2)@(v-J[j,owners[2:],None])[...,None])[...,0])
            _,near=cKDTree(skin[trunk]).query(v.reshape(-1,3),k=10)
            region=skin[trunk[near]];c=region.mean(1);rel=region-c[:,None]
            normal=np.linalg.eigh(rel.transpose(0,2,1)@rel)[1][:,:,0]
            normal*=np.sign(((c-J[j,labels[trunk[near[:,0]]]])*normal).sum(1))[:,None]
            anchors.append(c.reshape(4,20,3));normals.append(normal.reshape(4,20,3))
    hand=T(np.array(locals_));A=T(np.array(anchors));N=T(np.array(normals))
    def fk(r):
        c=parent@r[:,:2];sh=P+rotate(c,steps[0]);u=c@r[:,2:4]
        el=sh+rotate(u,steps[1]);v=u@r[:,4:6];wr=el+rotate(v,steps[2]);end=v@r[:,6:8]
        pos=torch.cat([sh,el,wr],1);g=torch.cat([u,v,end],1)
        points=pos[:,2:,None]+rotate(g[:,2:,None],hand)
        return proj.proj((pos+rotate(g,offsets))/proj.ratio,ids)+bias,((points-A)*N).sum(-1),wr
    def mat(q):return Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(len(q),8,3,3)
    native_base=T(mat(q0[::4]));_,d0,wr0=fk(native_base)
    cache=Path(read_json(BASE/'player_mesh_check.json')['cache'])
    with np.load(cache/'state.npz') as z:
        surf=SurfaceAudit(m,{k:z[k][:1] if k in ('skate_lower','skate_upper') else z[k]
                     for k in ('skate_lower','skate_upper','skate_lower_faces','skate_upper_faces')})
    vid=video;vid.start_worker(src);pixels=baseline()[ids]
    flight=(dense>=117.19)&(dense<=117.77);win=(t>=116.74)&(t<=118.98)
    original_native=native['counts'][ids];original_half=half['counts'][ids[:-1]]
    def assess(q,label):
        for mt in (mount,vid.motion.ref.continuous_skate_mount):mt.set_arm_motion(clock,q,d1)
        sc=[];obs2=[];uv=[];halfcounts=[]
        for i0 in range(0,n,6):
            use=ids[i0:i0+6]
            for sec,acc in ((all_t[use],sc),((all_t[use[use<ids[-1]]]+all_t[use[use<ids[-1]]+1])*.5,halfcounts)):
                if not len(sec):continue
                val=m(sec,surface=True)
                v=np.concatenate([val['body_vertices_m'],val['shoe_lower_m'][:,0],val['shoe_upper_m'][:,0],val['shoe_lower_m'][:,1],val['shoe_upper_m'][:,1]],1)
                acc.extend(surf.scan(v)[0])
            tt=m.ref.times[use,None]+np.linspace(-.5,.5,5)*m.camera.readout_times(use)[:,None]
            xyz=m.ref.world(m.ref.at(tt.ravel()))['coco'].reshape(len(use),5,17,3)
            uv.extend(moving_projection(m.camera,xyz,use)['uv'])
            for j,mask in zip(use,vid.renderer.masks(use)):
                ob,ms,iou=vid.source_residual(j,mask);obs2.append([*ob.ravel(),*ms.ravel(),iou])
        sc=np.array(sc);hc=np.array(halfcounts);a=np.array(obs2);fg=np.nan_to_num(a[:,-1]-pixels[:,-1])
        rg=((np.nan_to_num(a[:,:4]-pixels[:,:4])>1e-7)|(a[:,4:8]>pixels[:,4:8])|(np.isfinite(pixels[:,:4])&~np.isfinite(a[:,:4]))).any(1)
        new=(~old.any(1)&sc.any(1));nh=~oldhalf.any(1)&hc.any(1)
        e=np.linalg.norm(np.asarray(uv)-det[:,:,:2],axis=-1);p90=float(np.percentile(e[(det[:,:,2]>.9)&win[:,None]],90))
        bounds=m(dense[flight],surface=False);r=bounds['body_local_rotation'];com=bounds['system_com_m']
        from whole_flight_balance import parabola
        rms=float(100*np.sqrt(np.mean(np.sum((com-parabola(dense[flight],com))**2,1))))
        omg=Rotation.from_matrix((r[:-4].swapaxes(-1,-2)@r[4:]).reshape(-1,3,3)).as_rotvec().reshape(len(r)-4,21,3)
        step=np.rad2deg(np.linalg.norm(omg[4:]-omg[:-4],axis=-1))
        info=dict(label=label,jerk=float(step.max()),p95=float(np.percentile(step,95)),body_p90=p90,
                  gear=np.flatnonzero(rg).tolist(),new=np.flatnonzero(new).tolist(),mid=np.flatnonzero(nh).tolist(),
                  iou=float(fg[win].mean()),low=float(fg.min()),fg_bad=np.flatnonzero(fg<-.018).tolist(),com=rms,
                  native_crossings=int(sc.sum()),half_crossings=int(hc.sum()))
        log('absolute arm motion',**info)
        return info,sc,hc
    choices=[]
    def record(q,label):
        info,sc,hc=assess(q,label)
        np.savez_compressed(OUT/('upper_'+label+'.npz'),q=q,sc=sc,hc=hc,clock=clock,d1=d1)
        choices.append((q,info,sc,hc))
    resume='--resume' in sys.argv
    if retarget:
        with np.load(OUT/'source_checked_motion/candidate.npz') as z:qref=z['csk_arm_quaternion']
        prior=original_arm_targets(m,dense)
        prior*=np.where((prior*qref).sum(-1,keepdims=True)<0,-1.,1.)
        prior=gaussian_filter1d(prior,1.6,axis=0,mode='nearest');prior/=np.linalg.norm(prior,axis=-1,keepdims=True)
        def wrist_error(path):
            with np.load(path/'result.npz') as z:uv=z['COCO_uv'][ids,9:11]
            return np.linalg.norm(uv-det[:,9:11,:2],axis=-1)
        wt=np.clip((wrist_error(OUT/'source_checked_motion')-wrist_error(BASE)+1)/8,0,1)
        wt=np.nan_to_num(wt)*(det[:,9:11,2]>.9)
        from scipy.ndimage import maximum_filter1d
        weight=gaussian_filter1d(maximum_filter1d(wt,3,axis=0),.8,axis=0)
        coverage=np.stack([np.interp(dense,t,w) for w in weight.T],axis=1)
        for strength in (.4,.68,.9):
            g=np.tile(coverage,(1,4))*phase[:,None]*strength
            q=qref+g[:,:,None]*(prior-qref);q/=np.linalg.norm(q,axis=-1,keepdims=True)
            record(q,'retarget_'+str(strength))
        record(qref,'retarget_parent')
    if pixels_only:
        # Fit the elbow and wrist to their own camera readings while retaining
        # the accepted collar motion and the measured hand/trunk clearance.
        from scipy.interpolate import CubicSpline
        with np.load(OUT/'lutz_full_programme/candidate.npz') as z:qref=z['csk_arm_quaternion']
        record(qref,'pixel_parent')
        seed=T(mat(qref[::4]));u0,ds,wr0=fk(seed)
        screen=(u0-obs).norm(dim=-1).detach()
        reads=T((det[:,chosen,2]>.9)&np.isfinite(err)&(err<65))
        reads*=torch.tensor([.05,.05,1.2,1.2,2.,2.],device='cuda')
        gate=T(phase[::4])[:,None,None]
        for cap in (.055,.105,.18):
            v=torch.nn.Parameter(torch.zeros((n,6,3),device='cuda'))
            opt=torch.optim.Adam([v],lr=.075)
            for k in range(145):
                dv=cap*torch.tanh(v)*gate
                du=torch.cat([torch.zeros_like(dv[:,:2]),dv],1);r=seed@E(du)
                u,ds1,wr=fk(r);e=(u-obs).norm(dim=-1)
                cost=((torch.sqrt(1+e.square())+1.8*torch.relu(e-9.))*reads).mean()
                cost+=4*torch.relu(e-screen-1.).mul(reads).mean()
                cost+=25*dv.square().mean()+1800*dv.diff(n=2,dim=0).square().mean()+100*dv.diff(dim=0).square().mean()
                clearance=torch.relu(torch.minimum(ds.detach(),torch.full_like(ds,.004))-ds1)
                cost+=40000*clearance.square().amax(-1).mean()+18000*clearance.square().mean()
                opt.zero_grad();cost.backward();opt.step()
                if k in (73,115):opt.param_groups[0]['lr']*=.4
            de=CubicSpline(t,du.detach().cpu().numpy(),bc_type='clamped')(dense)*phase[:,None,None]
            rot=mat(qref)@Rotation.from_rotvec(de.reshape(-1,3)).as_matrix().reshape(len(de),8,3,3)
            q=quaternions(rot);q*=np.where((q[:1]*qref[:1]).sum(-1,keepdims=True)<0,-1.,1.)
            record(q,'pixel_'+str(cap))
    if shoulder:
        # Preserve the accepted pose outside the right shoulder reversal.
        # An elbow counter-rotation can preserve the observed forearm direction.
        with np.load(OUT/'final_motion/candidate.npz') as prior:qref=prior['csk_arm_quaternion']
        qsm=gaussian_filter1d(qref[:,3],3.5,axis=0,mode='nearest')
        qsm/=np.linalg.norm(qsm,axis=-1,keepdims=True)
        g=np.clip((.125-abs(dense-117.66))/.065,0.,1.);g=g*g*(3-2*g)
        with np.load(OUT/'upper_fit_3.4_1.0.npz') as fitted:qfit=fitted['q']
        for amount in (.16,.3,.45):
            target=qref+(qfit-qref)*amount
            target/=np.linalg.norm(target,axis=-1,keepdims=True)
            record(target,'shoulder_region_'+str(amount))
        for gain,release in ((.6,0.),(.85,.40),(1.,0.),(.35,.75),(.25,0.)):
            q=qref.copy()
            q[:,3]+=(qsm-q[:,3])*(gain*g[:,None]);q[:,3]/=np.linalg.norm(q[:,3],axis=1,keepdims=True)
            a=Rotation.from_quat(q[:,3]);b=Rotation.from_quat(qref[:,3])
            elbow=Rotation.from_rotvec(release*(a.inv()*b).as_rotvec())*Rotation.from_quat(qref[:,5])
            new=elbow.as_quat();q[:,5]=new*np.where((new*qref[:,5]).sum(-1,keepdims=True)<0,-1.,1.)
            record(q,f'shoulder_{gain}_{release}')
    for sigma in (() if resume or shoulder or pixels_only or retarget else (3.4,5.5,8.)):
        sm=gaussian_filter1d(q0,sigma,axis=0,mode='nearest');sm/=np.linalg.norm(sm,axis=-1,keepdims=True)
        sm=q0+phase[:,None,None]*(sm-q0);sm/=np.linalg.norm(sm,axis=-1,keepdims=True)
        record(sm,'smooth_'+str(sigma))
        seed=T(mat(sm[::4]));gate=T(phase[::4])[:,None,None]
        for strength in (1.,3.):
            v=torch.nn.Parameter(torch.zeros((n,8,3),device='cuda'));opt=torch.optim.Adam([v],lr=.018)
            for k in range(145):
                du=.42*torch.tanh(v)*gate;R=seed@E(du);u,dist,wr=fk(R)
                err=(u-obs).norm(dim=-1);D=R[:-1].transpose(-1,-2)@R[1:]
                accel=(D[1:]-D[:-1]).square().sum((-1,-2))
                clearance=torch.relu(torch.minimum(d0+.0015,torch.full_like(d0,.004))-dist)
                L=(torch.sqrt(1+err**2)*w+.55*torch.relu(err-10)*w).mean()
                L+=strength*(45*accel.mean()+30*accel.amax(1).mean())+12*du.square().mean()+50*du.diff(dim=0).square().mean()
                L+=23000*clearance.square().amax(-1).mean()+9000*clearance.square().mean()
                L+=1300*(wr.diff(n=2,dim=0)).square().mean()
                opt.zero_grad();L.backward();opt.step()
                if k in (70,116):opt.param_groups[0]['lr']*=.4
            from scipy.interpolate import CubicSpline
            de=CubicSpline(t,du.detach().cpu().numpy(),bc_type='clamped')(dense)*phase[:,None,None]
            r=mat(sm)@Rotation.from_rotvec(de.reshape(-1,3)).as_matrix().reshape(len(de),8,3,3)
            q=quaternions(r);q*=np.where((q[:1]*q0[:1]).sum(-1,keepdims=True)<0,-1.,1.)
            record(q,f'fit_{sigma}_{strength}')
    # Penalize a newly intersecting exposure throughout its footprint. Use
    # the minimum local departure from the smooth candidate that clears it.
    def objective(info):return info['jerk']*.12+info['p95']*.3+info['body_p90']*2+4*info['com']
    def allowed(i):
        return not(i['new'] or i['mid'] or i['gear']) and i['iou']>=-.001 and i['low']>=-.019 and i['com']<.65
    if resume:
        from scipy.ndimage import maximum_filter1d
        r=mat(q0)
        dr=Rotation.from_matrix((r[:-4].swapaxes(-1,-2)@r[4:]).reshape(-1,3,3)).as_rotvec().reshape(-1,8,3)
        severity=np.pad(np.rad2deg(np.linalg.norm(dr[4:]-dr[:-4],axis=-1)),((4,4),(0,0)),mode='edge')
        gate=gaussian_filter1d(maximum_filter1d(np.clip((severity-8)/10,0,1),size=23,axis=0),4,axis=0)
        for label in ('local_9_0','local_10_0','fit_3.4_1.0'):
            with np.load(OUT/('upper_'+label+'.npz')) as previous:prior=previous['q']
            for strength in (.8,1.):
                q=q0+(prior-q0)*(gate*strength)[:,:,None]
                q/=np.linalg.norm(q,axis=-1,keepdims=True)
                record(q,'target_'+label+'_'+str(strength))
        record(q0,'reference')
    shortlist=sorted(choices,key=lambda z:objective(z[1])+len(z[1]['gear'])+len(z[1]['new'])+len(z[1]['mid']))
    for q,info,_,_ in ([] if shoulder else shortlist[:3]):
        for k in range(4):
            if allowed(info):break
            b=np.r_[t[info['new']],t[info['gear']],t[info['mid']]+.01,t[info['fg_bad']]]
            if not len(b):break
            nearest=np.min(abs(dense[:,None]-b),axis=1)
            blend=np.clip((nearest-.024)/.080,0,1);blend=blend*blend*(3-2*blend)
            anchor=qref if pixels_only or retarget else q0
            q=anchor+blend[:,None,None]*(q-anchor);q/=np.linalg.norm(q,axis=-1,keepdims=True)
            name=f"{'retarget_local' if retarget else 'pixel_local' if pixels_only else 'target_local' if resume else 'local'}_{len(choices)}_{k}";record(q,name);info=choices[-1][1]
    eligible=[row for row in choices if allowed(row[1])]
    if not eligible:raise ValueError('No source-supported continuous arm solution')
    if retarget:eligible=[row for row in eligible if row[1]['jerk']<45. and row[1]['p95']<19.2]
    q,info,sc,hc=min(eligible,key=lambda v:v[1]['body_p90'] if pixels_only or retarget else objective(v[1]))
    save(x,bones,dest,dict(extra,arm_seconds=clock,arm_quaternion=q,arm_quaternion_d1=d1))
    key=digest(dest/'candidate.npz');native['counts'][ids]=sc;half['counts'][ids[:-1]]=hc
    for suffix,packet in [('scan',native),('half',half)]:
        packet.update(model=key);np.savez_compressed(OUT/(dest.name+'_'+suffix+'.npz'),**packet)
    write(dest/'lutz_upper_selection.json',info)


if __name__=='__main__':run()
