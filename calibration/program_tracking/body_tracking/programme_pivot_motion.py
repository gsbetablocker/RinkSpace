"""Fit support travel to the film, independently of single-view body-depth estimates."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk


def ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)


def restore_knee_plane(out,path,version):
    """Rebuild a reversed hinge on its reachable circle while keeping the skate fixed."""
    from scipy.ndimage import distance_transform_edt
    from .programme_world_ik import unit,swing
    fn=ProgrammeMotion(path);p=fn.packet;rest=p['rest'];full=p['local_quaternion']
    loc=quat_matrices(full);result=full.copy()
    j,R,g,_=evaluate_fk(p['pelvis_world_m'],loc,p,p['mount_local_m'])
    for s in (0,1):
        hip,knee,ankle=1+s,4+s,7+s
        reversed_hinge=np.arctan2(loc[:,knee,2,1],loc[:,knee,1,1])<np.deg2rad(-4.5)
        if not np.any(reversed_hinge):continue
        distance=distance_transform_edt(~reversed_hinge)
        blend=ease((9-distance)/7);ix=np.flatnonzero(blend>0)
        u=rest[knee]-rest[hip];v=rest[ankle]-rest[knee];a,b=unit(u),unit(v)
        ca=a[1]*b[1]+a[2]*b[2];sa=a[2]*b[1]-a[1]*b[2]
        reach=j[ix,ankle]-j[ix,hip];length=np.linalg.norm(reach,axis=1)
        l1,l2=np.linalg.norm(u),np.linalg.norm(v)
        cosine=(length**2-l1**2-l2**2)/(2*l1*l2)
        angle=np.arctan2(sa,ca)+np.arccos(np.clip((cosine-a[0]*b[0])/np.hypot(ca,sa),-1,1))
        hinge=Rotation.from_rotvec(np.c_[angle,0*angle,0*angle]).as_matrix()
        old_thigh,old_shank=R[ix,hip],R[ix,knee]
        thigh=swing((old_thigh@(u+hinge@v)[:,:,None]).squeeze(-1),reach)@old_thigh
        shank=thigh@hinge;axis=unit(reach)
        def pole(vector):return unit(vector-(axis*vector).sum(1)[:,None]*axis)
        start=pole(old_thigh@u);end=pole(thigh@u)
        delta=np.arctan2((np.cross(start,end)*axis).sum(1),(start*end).sum(1))
        for group in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)>1)+1):
            delta[group]=np.unwrap(delta[group])
        w=blend[ix,None];pole_rot=Rotation.from_rotvec(axis*(w*delta[:,None])).as_matrix()
        x=(length**2+l1**2-l2**2)/(2*length);height=np.sqrt(np.maximum(l1**2-x**2,0))
        upper=x[:,None]*axis+height[:,None]*(pole_rot@start[:,:,None]).squeeze(-1)
        def align(old,new,bone,direction):
            omega=Rotation.from_matrix(old.transpose(0,2,1)@new).as_rotvec()
            mixed=old@Rotation.from_rotvec(w*omega).as_matrix()
            return swing(mixed@bone,direction)@mixed
        upper_rot=align(old_thigh,thigh,u,upper);lower_rot=align(old_shank,shank,v,reach-upper)
        local=np.stack((R[ix,0].transpose(0,2,1)@upper_rot,upper_rot.transpose(0,2,1)@lower_rot,
                        lower_rot.transpose(0,2,1)@R[ix,ankle]),axis=1)
        js=[hip,knee,ankle];q=make_quat(local);old=full[np.ix_(ix,js)]
        result[np.ix_(ix,js)]=np.where((q*old).sum(-1,keepdims=True)<0,-q,q)
    _,_,after,_=evaluate_fk(p['pelvis_world_m'],quat_matrices(result),p,p['mount_local_m'])
    np.testing.assert_allclose(g,after,rtol=0,atol=.00015)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(p,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'restored_knee_plane',path=str(dest),source=_sha256(path),sha256=_sha256(dest))
    return dest


def hidden_stance(out,path,events,version,*,stance_reference=None):
    """Reconstruct a two-foot hold only while both knees and skates are below frame."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    fn=ProgrammeMotion(path);packet=fn.packet
    data=json.loads(events.read_text(encoding='utf8'))
    crop=next(e for e in data['lower_body_crop'] if e.get('both_boots_below_image') and 'standing_until' in e)
    ix=np.flatnonzero((fn.times>=crop['range'][0])&(fn.times<crop['knees_below_until']))
    t=fn.times[ix];root=packet['pelvis_world_m'][ix];mount=packet['mount_local_m']
    original=quat_matrices(packet['local_quaternion'][ix])
    joints,global_rot,gear,_=evaluate_fk(root,original,packet,mount)
    first_pose=original[:1]
    if stance_reference is not None:
        with np.load(stance_reference) as ref:
            np.testing.assert_array_equal(ref['pts'],packet['pts'])
            np.testing.assert_allclose(ref['mount_local_m'],mount)
            first_pose=quat_matrices(ref['local_quaternion'][ix[:1]])
    initial_joint,initial_world,initial_gear,_=evaluate_fk(root[:1],first_pose,packet,mount)
    rest=packet['rest'];end=crop['standing_until']
    follow=ease((t-end)/.48);tail=ease((t-crop['knees_below_until']+.48)/.48)
    yaw=np.unwrap(np.arctan2(original[:,0,1,0],original[:,0,0,0]))
    yaw=gaussian_filter1d(yaw,4,mode='nearest')
    turn=Rotation.from_rotvec(np.column_stack((0*yaw,0*yaw,(yaw-yaw[0])*follow))).as_matrix()
    # During the hold use the stance under the initial hips. Once she starts
    # to turn, carry that stance with her horizontal pelvis and gradual yaw.
    skate_origin=initial_gear[0,:,4]-root[0]
    lateral=joints[:,1]-joints[:,2];lateral[:,2]=0
    lateral/=np.linalg.norm(lateral,axis=1,keepdims=True).clip(.001)
    skate_origin+=np.array([1.,-1.])[:,None]*.015*lateral[0]
    centre=(turn[:,None]@skate_origin[:,:,None]).squeeze(-1)+root[0]
    centre[:,:,:2]+=follow[:,None,None]*(root[:,None,:2]-root[0,:2])
    centre[:,:,2]=np.maximum(.012,initial_gear[0,:,4,2])
    ankle_world=turn[:,None]@initial_world[0,[7,8]]
    def T(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
    hip=T(joints[:,[1,2]]);hips=T(original[:,0,None])
    first=T(rest[[4,5]]-rest[[1,2]]);second=T(rest[[7,8]]-rest[[4,5]])
    desired=T(centre);boot_rot=T(ankle_world);rocker=T(mount[:,4])
    side_axis=T(lateral);neutral_width=np.clip((initial_joint[0,4]-initial_joint[0,5])@lateral[0],.16,.20)
    blend=1-tail
    # Fit a few slowly varying controls. Near full extension an analytical
    # framewise IK pole can flip when a subpixel residual changes sign.
    control=np.arange(-10,len(ix)+15,5)
    distance=(np.arange(len(ix))[:,None]-control[None,:])/4.
    basis=np.exp(-.5*distance**2);basis=T(basis/basis.sum(1,keepdims=True))
    latent=torch.nn.Parameter(T(np.zeros((len(control),2,4))))
    thigh_prior=T(first_pose[0,[1,2]]);joint_indices=[1,2,4,5,7,8]
    opt=torch.optim.Adam([latent],lr=.038)
    def pose():
        c=torch.einsum('nk,ksd->nsd',basis,latent)
        thigh=thigh_prior@axis_angle_to_matrix(c[:,:,:3])
        # Positive flexion about the local anatomical knee hinge.
        flex=.012+torch.nn.functional.softplus(c[:,:,3]-1.45)
        knee=axis_angle_to_matrix(torch.stack((flex,0*flex,0*flex),-1))
        upper=hips@thigh;shank=upper@knee
        kn=hip+(upper@first[:,:,None]).squeeze(-1)
        ankle=kn+(shank@second[:,:,None]).squeeze(-1)
        runner=ankle+(boot_rot@rocker[:,:,None]).squeeze(-1)
        local_ankle=shank.transpose(-1,-2)@boot_rot
        return c,thigh,knee,local_ankle,kn,runner
    for step in range(230):
        c,thigh,knee,ank,kn,runner=pose();err=runner-desired
        loss=(err[:,:,:2]/.019).square().mean()+(err[:,:,2]/.035).square().mean()
        knee_width=((kn[:,0]-kn[:,1])*side_axis).sum(-1)
        loss+=2.4*(torch.relu(neutral_width-knee_width)/.010).square().mean()
        loss+=.7*(torch.diff(runner-desired,n=1,dim=0)/.004).square().mean()
        loss+=.9*(torch.diff(kn,n=2,dim=0)/.0025).square().mean()
        loss+=.35*(torch.diff(c,n=2,dim=0)/.012).square().mean()+.12*c[:,:,:3].square().mean()/.25**2
        opt.zero_grad();loss.backward();opt.step()
        if step in (125,190):
            for g in opt.param_groups:g['lr']*=.4
    with torch.no_grad():_,thigh,knee,ank,_,_=pose()
    target=torch.cat((thigh,knee,ank),1).cpu().numpy();old=original[:,joint_indices]
    diff=Rotation.from_matrix((old.transpose(0,1,3,2)@target).reshape(-1,3,3)).as_rotvec().reshape(len(ix),6,3)
    mat=old@Rotation.from_rotvec((blend[:,None,None]*diff).reshape(-1,3)).as_matrix().reshape(old.shape)
    result=packet['local_quaternion'].copy();q=make_quat(mat);ref=result[np.ix_(ix,joint_indices)]
    q*=np.where((q[0]*ref[0]).sum(1)<0,-1.,1.)[None,:,None];result[np.ix_(ix,joint_indices)]=q
    if np.any((result[1:]*result[:-1]).sum(-1)<0):result=make_quat(quat_matrices(result))
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'offscreen_stance',path=str(dest),source=_sha256(path),sha256=_sha256(dest))
    return dest


def steady_material_hold(out,path,events,version,*,reference=None):
    """Redistribute the inferred standing leg flexion around slowly moving runners."""
    from scipy.ndimage import maximum_filter1d
    from .programme_world_ik import unit,basis
    fn=ProgrammeMotion(path);packet=fn.packet;rest=packet['rest']
    crop=next(x for x in json.loads(events.read_text(encoding='utf8'))['lower_body_crop'] if x.get('both_boots_below_image'))
    end=crop['standing_until'];ix=np.flatnonzero((fn.times>=crop['range'][0])&(fn.times<min(end+.48,crop['knees_below_until'])))
    t=fn.times[ix];hold=t<=end;blend=1-ease((t-end)/.48)
    seed=packet['local_quaternion'][ix]
    if reference is not None:
        with np.load(reference) as ref:
            np.testing.assert_array_equal(ref['pts'],packet['pts'])
            np.testing.assert_array_equal(ref['pelvis_world_m'][ix],packet['pelvis_world_m'][ix])
            seed=ref['local_quaternion'][ix]
    loc=quat_matrices(seed);j,R,g,_=evaluate_fk(packet['pelvis_world_m'][ix],loc,packet,packet['mount_local_m'])
    corrected=loc.copy()
    for s in (0,1):
        hip,knee,ankle=1+s,4+s,7+s;A=j[:,hip];B=j[:,knee]
        rock=g[:,s,4];target=gaussian_filter1d(rock,6,axis=0,mode='nearest')
        held=gaussian_filter1d(rock[hold],6,axis=0,mode='nearest')
        target[hold]=held;target[~hold]=held[-1]+target[~hold]-target[np.flatnonzero(hold)[-1]+1]
        leg_up=rest[knee]-rest[hip];leg_low=rest[ankle]-rest[knee]
        L1,L2=np.linalg.norm(leg_up),np.linalg.norm(leg_low)
        offset=j[:,ankle]-rock;xy=target[:,:2]+offset[:,:2]-A[:,:2]
        lower=A[:,2]-np.sqrt(np.maximum((L1+L2-.007)**2-np.sum(xy**2,axis=1),.0001))-offset[:,2]
        # Choose a softly varying reachable height. The ice-plane datum has
        # centimetre-scale uncertainty; vertical equality to zero is unnecessary.
        envelope=gaussian_filter1d(maximum_filter1d(lower,13),3,mode='nearest')
        level=max(np.median(rock[hold,2]),lower[hold].max()+.002)
        lift=ease((t-end+.19)/.36)
        target[:,2]=(1-lift)*level+lift*np.maximum(target[:,2],envelope+.002)
        target[:,2]=.002*np.logaddexp(target[:,2]/.002,(lower+.001)/.002)
        C=target+offset;v=C-A;length=np.linalg.norm(v,axis=1);axis=unit(v)
        x=(length**2+L1**2-L2**2)/(2*length);h=np.sqrt(np.maximum(L1**2-x**2,1e-8))
        pole=B-A;pole=unit(pole-axis*(pole*axis).sum(1)[:,None])
        u=x[:,None]*axis+h[:,None]*pole;v1=v-u
        a,b=unit(leg_up),unit(leg_low)
        ca=a[1]*b[1]+a[2]*b[2];sa=a[2]*b[1]-a[1]*b[2]
        cosine=((unit(u)*unit(v1)).sum(1)-a[0]*b[0])/np.hypot(ca,sa)
        flex=np.arctan2(sa,ca)+np.arccos(cosine.clip(-1,1))
        bend=Rotation.from_rotvec(np.column_stack((flex,0*flex,0*flex))).as_matrix()
        upper=basis(u,v1)@basis(np.broadcast_to(leg_up,u.shape),bend@leg_low).transpose(0,2,1)
        wanted=(R[:,0].transpose(0,2,1)@upper,bend,(upper@bend).transpose(0,2,1)@R[:,ankle])
        for b0,z in zip((hip,knee,ankle),wanted):
            diff=Rotation.from_matrix(loc[:,b0].transpose(0,2,1)@z).as_rotvec()
            corrected[:,b0]=loc[:,b0]@Rotation.from_rotvec(diff*blend[:,None]).as_matrix()
    q=packet['local_quaternion'].copy();bones=[1,2,4,5,7,8]
    updated=make_quat(corrected[:,bones]);old=q[np.ix_(ix,bones)]
    q[np.ix_(ix,bones)]=np.where((updated*old).sum(2,keepdims=True)<0,-updated,updated)
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=q))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'continuous_standing_skates',path=str(dest),sha256=_sha256(dest),source=_sha256(path));return dest


def smooth_track(time,samples,values):
    idx=np.searchsorted(time,samples-.000001).clip(0,len(time)-1)
    count=np.bincount(idx,minlength=len(time));n=len(time)
    d1=diags([-1.,1.],[0,1],shape=(n-1,n));d2=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n))
    result=[]
    for y in values.T:
        weights=np.ones(len(idx))
        for _ in range(4):
            w=np.bincount(idx,weights,minlength=n)
            # One revolution can move the visible rocker around its pivot.
            # Resolve the travel over successive revolutions, keeping the
            # instantaneous orbit in the rigid shoe and joint rotations.
            normal=diags(w+1.e-9)+4*d1.T@d1+52000*d2.T@d2
            v=spsolve(normal.tocsc(),np.bincount(idx,weights*y,minlength=n))
            weights=1/np.maximum(1.,np.abs(v[idx]-y)/.22)
        result.append(v)
    return np.stack(result,1)


def spin_pelvis(reg,out,path,events,version,*,balance_reach=False):
    """Resolve the pelvis in the measured spin phase while holding both skates and chest fixed."""
    from scipy.ndimage import minimum_filter1d
    from .programme_world_ik import swing,unit
    fn=ProgrammeMotion(path);packet=fn.packet;rest=packet['rest'];mount=packet['mount_local_m']
    record,pts,shots,cam=calibration(reg);np.testing.assert_array_equal(pts,packet['pts'])
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phase=z['phase'];ph=dict(z)
    root=packet['pelvis_world_m'].copy();quat=packet['local_quaternion'].copy();sections=[]
    for event in json.loads(events.read_text(encoding='utf8'))['rotations']:
        if event['kind']!='spin':continue
        a,b=event['range'];rows=np.flatnonzero((fn.times>=a)&(fn.times<=b)&np.isfinite(phase))
        if len(rows)<8:continue
        p=phase[rows];axis=Rotation.from_rotvec(np.column_stack((p*0,p*0,p))).as_matrix()
        old=quat_matrices(quat[rows]);j,R,g,_=evaluate_fk(root[rows],old,packet,mount)
        measured=make_quat(axis.transpose(0,2,1)@R[:,0])
        trend=gaussian_filter1d(measured,2.8,axis=0,mode='nearest')
        target=axis@quat_matrices(trend)
        delta=Rotation.from_matrix(R[:,0].transpose(0,2,1)@target).as_rotvec()
        smooth=ease((fn.times[rows]-a)/.12)*ease((b-fn.times[rows])/.12)
        upper_len=np.linalg.norm(rest[[4,5]]-rest[[1,2]],axis=1)
        lower_len=np.linalg.norm(rest[[7,8]]-rest[[4,5]],axis=1)
        def anchors(amount):
            orient=R[:,0]@Rotation.from_rotvec(delta*amount[:,None]).as_matrix()
            centre=j[:,3]-(orient@(rest[3]-rest[0]))
            hips=centre[:,None]+(orient[:,None]@(rest[[1,2]]-rest[0])[:,:,None]).squeeze(-1)
            return orient,centre,hips
        # Keep both old ankle centres reachable at every source exposure.
        # Leave room for the existing knee bend even near full extension.
        reach=np.linalg.norm(j[:,[7,8]]-j[:,[1,2]],axis=2)
        maximum=np.maximum(reach,upper_len+lower_len-.002)
        lo=np.zeros(len(rows));hi=smooth.copy()
        for _ in range(16):
            trial=(lo+hi)/2;_,_,hips=anchors(trial)
            feasible=(np.linalg.norm(hips-j[:,[7,8]],axis=2)<=maximum+1e-12).all(1)
            lo=np.where(feasible,trial,lo);hi=np.where(feasible,hi,trial)
        # A neighbouring straight leg should reduce nearby corrections
        # continuously, not reset the pelvis on a single exposure.
        amount=np.minimum(lo,gaussian_filter1d(minimum_filter1d(lo,5),1.2,mode='nearest'))
        orient,centre,hips=anchors(amount)
        if balance_reach:
            # A straight support leg can prevent nearly every change of
            # orientation about the chest. Translate the pelvis the minimum
            # distance into both ankle-reach spheres, keeping the runners fixed.
            amount=smooth
            for _ in range(5):
                orient,centre,hips=anchors(amount);shift=np.zeros_like(centre)
                for _ in range(12):
                    for side in (0,1):
                        v=hips[:,side]+shift-j[:,7+side];length=np.linalg.norm(v,axis=1)
                        shift-=unit(v)*np.maximum(0,length-maximum[:,side])[:,None]
                limit=np.maximum(1,np.linalg.norm(shift,axis=1)/.015)
                if limit.max()<1.001:break
                amount/=gaussian_filter1d(limit,1,mode='nearest').clip(1)
            centre+=shift;hips+=shift[:,None]
        current=old.copy();current[:,0]=orient
        current[:,3]=orient.transpose(0,2,1)@R[:,3]
        for s in (0,1):
            hip,knee,ankle=1+s,4+s,7+s
            origin=hips[:,s];end=j[:,ankle];old_thigh=j[:,knee]-j[:,hip];old_shin=end-j[:,knee]
            direction=unit(end-origin);prior_dir=unit(end-j[:,hip]);line=np.linalg.norm(end-origin,axis=1)
            L1,L2=upper_len[s],lower_len[s];x=(line**2+L1**2-L2**2)/(2*line)
            height=np.sqrt(np.maximum(0,L1**2-x**2))
            pole=old_thigh-prior_dir*(old_thigh*prior_dir).sum(1)[:,None]
            pole=unit((swing(prior_dir,direction)@pole[:,:,None]).squeeze(-1))
            thigh=direction*x[:,None]+pole*height[:,None];shin=end-origin-thigh
            femur=swing(old_thigh,thigh)@R[:,hip];tibia=swing(old_shin,shin)@R[:,knee]
            current[:,hip]=orient.transpose(0,2,1)@femur
            current[:,knee]=femur.transpose(0,2,1)@tibia
            current[:,ankle]=tibia.transpose(0,2,1)@R[:,ankle]
        if balance_reach:
            start=centre+orient@(rest[3]-rest[0])
            first=j[:,6]-j[:,3];second=j[:,9]-j[:,6];end=j[:,9]
            dir0=unit(end-j[:,3]);axis1=unit(end-start)
            l1,l2=np.linalg.norm(rest[6]-rest[3]),np.linalg.norm(rest[9]-rest[6])
            reach=np.linalg.norm(end-start,axis=1).clip(abs(l1-l2)+1.e-5,l1+l2-1.e-5)
            x=(l1*l1-l2*l2+reach**2)/(2*reach);h=np.sqrt(np.maximum(0,l1*l1-x*x))
            pole=first-dir0*(first*dir0).sum(1)[:,None];pole=unit((swing(dir0,axis1)@pole[:,:,None]).squeeze(-1))
            v=x[:,None]*axis1+h[:,None]*pole;v2=reach[:,None]*axis1-v
            r1=swing(first,v)@R[:,3];r2=swing(second,v2)@R[:,6]
            current[:,3]=orient.transpose(0,2,1)@r1
            current[:,6]=r1.transpose(0,2,1)@r2;current[:,9]=r2.transpose(0,2,1)@R[:,9]
        jj,_,gg,_=evaluate_fk(centre,current,packet,mount)
        err=abs(gg-g).max();chest=jj[:,9]-j[:,9]
        uv=cam.project(jj[:,[15,20,21]]/cam.info['metres_per_scene_unit'],rows)
        uv0=cam.project(j[:,[15,20,21]]/cam.info['metres_per_scene_unit'],rows)
        if err>3e-6:raise ValueError(f'Spin correction moved a runner by {err}')
        root[rows]=centre;updated=make_quat(current)
        quat[rows]=np.where((updated*quat[rows]).sum(2,keepdims=True)<0,-updated,updated)
        sections.append(dict(name=event['name'],native_skate_max_m=float(err),mean_fraction=float(amount.mean()),
                             upper_max_m=float(np.linalg.norm(chest,axis=1).max()),upper_max_px=float(np.linalg.norm(uv-uv0,axis=2).max())))
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,pelvis_world_m=root,local_quaternion=quat))
    write_packet(dest.parent/(version+'_phase.npz'),**ph)
    log(out,'spin_frame_from_film',path=str(dest),sha256=_sha256(dest),source=_sha256(path),sections=sections);return dest


def seed(reg,out,path,observations):
    record,pts,shots,cam=calibration(reg);scale=cam.info['metres_per_scene_unit'];fn=ProgrammeMotion(path);pack=fn.packet
    evidence=json.loads(observations.read_text(encoding='utf8'))
    if evidence['source_sha256']!=record['source']['sha256']:raise ValueError('Wrong source for measured travel')
    t=fn.times;p=pack['pelvis_world_m'];rot=quat_matrices(pack['local_quaternion']);mount=pack['mount_local_m']
    j,R,gear,_=evaluate_fk(p,rot,pack,mount);C=cam.midpoint['centre']*scale
    rows=[v for v in evidence['rows'] if v['role']=='fit'];ii=np.searchsorted(pts,[v['pts'] for v in rows])
    uv=np.array([v['uv'] for v in rows]);both=np.array([v['side']=='both' for v in rows])
    xyz=p[ii].copy();xyz[:,2]=.012
    for _ in range(6):
        projected,J=cam.with_jacobian(xyz[:,None]/scale,ii)
        xyz[:,:2]+=np.linalg.solve(J[:,0,:,:2]/scale,(uv-projected[:,0])[:,:,None]).squeeze(-1)
    # The last close view and the following wide view observe the same two
    # skates almost simultaneously. Both native rays determine the anchor.
    k=both;anchor=xyz[k].mean(0)
    for _ in range(5):
        y,J=cam.with_jacobian(np.broadcast_to(anchor/scale,(k.sum(),1,3)).copy(),ii[k])
        anchor+=np.linalg.lstsq(J[:,0].reshape(-1,3)/scale,(uv[k]-y[:,0]).ravel(),rcond=None)[0]
    ray=p-C;forward=ray[:,:2]/np.linalg.norm(ray[:,:2],axis=1,keepdims=True)
    corr=np.zeros_like(p);mat=rot.copy();opening=np.where(cam.shot_ids==shots[0])[0];end=opening[-1]
    # At the cut the pelvis has its own measured offset from the paired blades.
    mid=gear[end,:,4].mean(0);cut_p=anchor+(p[end]-mid)
    depth=((cut_p[:2]-p[opening,:2])*forward[opening]).sum(1)
    direction=ray[opening]/np.linalg.norm(ray[opening,:2],axis=1,keepdims=True)
    correction=depth[:,None]*direction
    # End at the already continuous two-camera solution. Its vertical level
    # is a soft ice/contact estimate and is not forced to a metric zero.
    correction-=correction[-1]*ease((t[opening]-t[end]+.40)/.40)[:,None]
    corr[opening]=correction
    root=p+corr
    stature=ease((t[end]-.80-t[opening])/.38)
    shoulders=R[opening,9,:,0].copy();shoulders[:,2]=0
    heading=np.unwrap(np.arctan2(shoulders[:,1],shoulders[:,0]))
    heading=gaussian_filter1d(heading,5,mode='nearest')
    left=np.stack((np.cos(heading),np.sin(heading),0*heading),1)
    up=np.broadcast_to([0.,0.,1.],left.shape);flat=np.stack((left,up,np.cross(left,up)),2)
    neutral=flat.copy()
    def blend(A,B,w):
        shape=A.shape
        step=Rotation.from_matrix((A.transpose(0,2,1)@B)).as_rotvec()
        return A@Rotation.from_rotvec(w[:,None]*step).as_matrix().reshape(shape)
    mat[opening,0]=blend(rot[opening,0],neutral,stature)
    mat[opening,3]=mat[opening,0].transpose(0,2,1)@R[opening,3]
    for foot in (0,1):
        hip,knee,ankle=1+foot,4+foot,7+foot
        def hinge(angle):
            return Rotation.from_rotvec(np.tile([angle,0.,0.],(len(heading),1))).as_matrix()
        sign=1 if foot==0 else -1
        relaxed=hinge(-.14)@Rotation.from_rotvec(np.tile([0.,.10*sign,.045*sign],(len(heading),1))).as_matrix()
        mat[opening,hip]=blend(rot[opening,hip],relaxed,stature)
        mat[opening,knee]=blend(rot[opening,knee],hinge(.27),stature)
        ankleR=flat@Rotation.from_rotvec(np.tile([0.,.10*sign,0.],(len(heading),1))).as_matrix()
        hip_to_knee=mat[opening,0]@mat[opening,hip]@mat[opening,knee]
        mat[opening,ankle]=blend(rot[opening,ankle],hip_to_knee.transpose(0,2,1)@ankleR,stature)
    # Convert the visible support readings to a moving, shallow-angle depth
    # reference. Keep camera-transverse position and the transfer between feet.
    events=evidence['spins'];core=[];contacts=np.full((len(t),2),0.)
    for e in events:
        a,b=e['range'];idx=np.where((t>=a)&(t<=b))[0];sel=(t[ii]>=a)&(t[ii]<=b)
        side=np.interp(t[idx],e['support_times'],e['right_weight'])
        station=(1-side[:,None])*gear[idx,0,4]+side[:,None]*gear[idx,1,4]
        pivot=smooth_track(t[idx],t[ii[sel]],xyz[sel,:2])
        src=station-C[idx];h=src[:,:2]/np.linalg.norm(src[:,:2],axis=1,keepdims=True)
        dr=((pivot-station[:,:2])*h).sum(1)
        # Suppress per-exposure contour/pitch noise in depth. The source can
        # still move the pivot across the rink perpendicular to this direction.
        dr=gaussian_filter1d(dr,4.2,mode='nearest')
        adjust=dr[:,None]*src/np.linalg.norm(src[:,:2],axis=1,keepdims=True)
        core.append((idx,adjust));contacts[idx,0]=1-side;contacts[idx,1]=side
    merged=np.concatenate([g[0] for g in core]);moves=np.concatenate([g[1] for g in core])
    first,last=merged[0],merged[-1];shot_idx=np.flatnonzero(cam.shot_ids==cam.shot_ids[first])
    if np.any(cam.shot_ids[merged]!=cam.shot_ids[first]):raise ValueError('Spin-travel guide crosses a camera cut')
    start=t[shot_idx[0]];w=ease((t[shot_idx]-start)/max(.02,t[first]-start))
    # After the last spin retain the depth correction along this camera's
    # rolling sightline through the exit; there is no rebound to the old depth.
    for k in range(3):corr[shot_idx,k]=w*np.interp(t[shot_idx],t[merged],moves[:,k])
    root=p+corr
    return root,mat,contacts,opening,dict(cut_anchor=anchor,fit_ground_xy=xyz,fit_pts=pts[ii],translation=corr)


def fit(reg,out,path,observations,events,version,*,iterations=260,material=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_source_motion import JOINTS
    from .programme_world_stability import glide,glide_cost,momentum_cost
    old=ProgrammeMotion(path);pack=old.packet;t=old.times;n=len(t);frames=np.arange(n)
    root,mat,contacts,opening,info=seed(reg,out,path,observations)
    doc,pts,shots,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    event=json.loads(events.read_text(encoding='utf8'));marks=json.loads(observations.read_text(encoding='utf8'))
    p0=pack['pelvis_world_m'];orig=quat_matrices(pack['local_quaternion']);mount=pack['mount_local_m']
    j0,RR,g0,com0=evaluate_fk(p0,orig,pack,mount)
    j,R,g,_=evaluate_fk(root,mat,pack,mount)
    hand=[27,30,33,36,39,42,45,48,51,54];wrists=np.repeat([20,21],5)
    uv=[];raw=[]
    for shot in shots:
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:
            uv.append(np.concatenate((z['joint55_uv'][:,:22],z['skate6_uv'].reshape(-1,12,2),z['joint55_uv'][:,hand]),1))
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:raw.append(z['whole'])
    base_uv=np.concatenate(uv);raw=np.concatenate(raw)
    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    def I(v):return torch.as_tensor(v,device='cuda',dtype=torch.long)
    def concat(j,g):return np.concatenate((j[:,:22],g.reshape(n,12,3),j[:,hand]),1)
    native=concat(j0,g0);adjusted=concat(j,g)
    current,J=cam.with_jacobian(adjusted/scale,frames)
    current+=base_uv-cam.project(native/scale,frames)
    tau=cam.readout_times(frames);row=np.clip(current[:,:,1]/1079-.5,-.5,.5)
    speed=np.gradient(adjusted-native,t,axis=0)
    for idx in np.flatnonzero(cam.shot_ids[1:]!=cam.shot_ids[:-1]):
        speed[idx]=((adjusted-native)[idx]-(adjusted-native)[idx-1])/.02
        speed[idx+1]=((adjusted-native)[idx+2]-(adjusted-native)[idx+1])/.02
    current+=(J@(speed*tau[:,None,None]*row[:,:,None])[:,:,:,None]).squeeze(-1)/scale
    J=T(J/scale);current=T(current);row=T(row*tau[:,None]);reference=T(adjusted-root[:,None]);base_uv=T(base_uv)
    data=np.concatenate((j[:,:22],g.reshape(n,12,3)),1)
    vmask=np.stack([((v[:,0]>=0)&(v[:,0]<1920)&(v[:,1]>=0)&(v[:,1]<1080)) for v in uv[0].transpose(1,0,2)],1)
    photo_weight=np.ones((n,44));photo_weight[opening]=vmask.astype(float)
    # The early close-up cannot see the lower legs. Preserve the identifiable
    # upper body while allowing a resting stance to replace unseen leg cycles.
    lower=[4,5,7,8,10,11,*range(22,34)]
    photo_weight[np.ix_(opening[t[opening]<34.54],lower)]=0.
    if event.get('footwear_appearance',{}).get('coverage')=='tights_over_cuff':
        photo_weight[:,[22,28]]=0.  # The physical collar is under the tights.
    photo_weight=T(photo_weight);scales=T([4.3]*22+[2.6]*12+[4.6]*10)
    moving_ids=np.r_[JOINTS,np.arange(22,34)]
    with np.load(path.with_suffix('')/'source_motion.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong motion evidence for source nodes')
        np.testing.assert_array_equal(pts,z['pts'])
        observations_time=[(lag,T(z[key]),T(z[weight])) for lag,key,weight in [(1,'motion','weight'),(4,'lag4','weight4')]]
    if material:
        with np.load(path.with_suffix('')/'material_paths.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong native paths')
            np.testing.assert_array_equal(z['pts'],pts);film=T(z['uv']);film_weight=T(z['weight'])*photo_weight[:,moving_ids]
        with np.load(path.with_suffix('')/'support_templates.npz') as z:
            support_target=T(z['uv']);support_weight=T(z['quality'])
        with np.load(out/'subject_review/free_boot_flow.npz') as z:
            free_target=T(z['uv']);free_weight=T(z['quality'])
        # Deep contacts found on actual SMPL-X triangles in the parent pose.
        # Keep a normal separation between corresponding material points
        # while the limbs move to their source-measured image trajectories.
        with np.load(path.with_suffix('')/'surface_interior.npz') as z:
            valid=(z['gap']<-.005)&(z['joint'].max(1)<22)
            cf=I(z['frames'][valid]);cb=I(z['joint'][valid]);off=T(z['offset'][valid]);normal=T(z['normal'][valid])
        member=torch.arange(len(cf),device='cuda')
    with np.load(out/'subject_review/named_steel_flow.npz') as z:
        np.testing.assert_array_equal(pts,z['pts']);rail=T(np.nan_to_num(z['curve']));rail_w=T(z['quality'])
    markers=[v for v in marks['rows'] if v['role']=='fit'];mf=I(np.searchsorted(pts,[v['pts'] for v in markers]))
    ms=T([.5 if v['side']=='both' else float(v['side']=='right') for v in markers]);muv=T([v['uv'] for v in markers])
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    rates=np.zeros(n-1)
    for e in event['rotations']:
        a,b=e['range'];idx=frames[(t>=a)&(t<=b)&np.isfinite(phases['phase'])]
        if len(idx)<3:continue
        near=np.arange(max(0,idx[0]-9),min(n-1,idx[-1]+9))
        rates[near]=np.interp(near+.5,idx,np.gradient(np.unwrap(phases['phase'][idx])))*ease(np.minimum(near-idx[0]+9,idx[-1]+9-near)/9)
    yaw=np.r_[0,np.cumsum(rates)];turn=T(Rotation.from_rotvec(np.c_[yaw*0,yaw*0,-yaw]).as_matrix())
    world0=T(root);matrix=T(mat[:,:22]);boot=T(mount)
    tips=T(np.einsum('ntji,ntj->nti',R[:,wrists],j[:,hand]-j[:,wrists]))
    parents=pack['parents'][:22];rest=pack['rest'];level=[[0]]
    while level[-1]:level.append([i for i in range(1,22) if parents[i] in level[-1]])
    layers=[(ch,[pa.index(parents[k]) for k in ch],T(rest[ch]-rest[parents[ch]])) for pa,ch in zip(level,level[1:]) if ch]
    order=np.argsort(np.concatenate(level[:-1]))
    delta=torch.nn.Parameter(T(np.zeros((n,22,3))));dp=torch.nn.Parameter(T(np.zeros((n,3))))
    mask=np.ones((22,3));mask[[10,11]]=0;mask[[4,5],1:]=0;mask=T(mask)
    angle0=T(np.arctan2(mat[:,[4,5],2,1],mat[:,[4,5],1,1]))
    mass_ids=pack['mass_ids'];mass=T(pack['mass_fraction']);offset=T(pack['mass_offsets']);inertia=T(pack['mass_inertia'])
    air=[frames[(t>=e['takeoff'][1])&(t<=e['landing'][0])] for e in event['flights']];ia=np.concatenate(air)
    support=contacts.copy();support[opening]=ease((35.46-t[opening])/.4)[:,None]
    sup=T(support);raw_stance=T(ease((34.82-t)/.42))
    slide,station,_=glide(g0,p0,t,event);slide[opening]=0;slide=T(slide);station=T(station)
    critical=np.where((np.abs(info['translation']).max(1)>.035)|np.isin(frames,opening))[0]
    max_delta=np.full(n,.17);max_delta[critical]=.68
    prior=T(max_delta[:,None]);opt=torch.optim.Adam([{'params':[delta],'lr':.018},{'params':[dp],'lr':.006}])
    open_id=I(opening);region=I(critical);com_ref=T(com0-p0)
    real_bone=[18,19,20,21,4,5,7,8]
    real_obs=raw[:,[7,8,9,10,13,14,15,16]]
    real_score=np.clip((np.nan_to_num(real_obs[:,:,2])-1.85)/2.8,0,1)
    signal=T(np.nan_to_num(real_obs[:,:,:2]));confidence=T(real_score)
    confidence*=torch.exp(-.5*((signal-base_uv[:,real_bone]).norm(dim=2)/35.)**2)
    body_track=[4,5,7,8,15,18,19,20,21,22,23,25,27,28,29,31,33]
    sigma_world=T(np.where(np.isin(frames,critical),.18,.042))
    angle_weights=T(np.where(np.isin(np.arange(22),[3,6,9,12]),1.8,1.))
    ident=torch.eye(3,device='cuda')
    for it in range(iterations):
        local=matrix@axis_angle_to_matrix(delta*mask);pos=[dp[:,None]];rotations=[local[:,:1]]
        for child,idx,bone in layers:
            parent=rotations[-1][:,idx];pos.append(pos[-1][:,idx]+(parent@bone[:,:,None]).squeeze(-1));rotations.append(parent@local[:,child])
        body=torch.cat(pos,1)[:,order];ori=torch.cat(rotations,1)[:,order]
        skates=body[:,[7,8],None]+(ori[:,[7,8],None]@boot[:,:,:,None]).squeeze(-1)
        fingers=body[:,wrists]+(ori[:,wrists]@tips[:,:,:,None]).squeeze(-1)
        all_nodes=torch.cat((body,skates.flatten(1,2),fingers),1)
        d=all_nodes-reference
        velocity=torch.cat((d[1:2]-d[:1],.5*(d[2:]-d[:-2]),d[-1:]-d[-2:-1]))/.02
        uv=current+(J@(d+row[:,:,None]*velocity)[:,:,:,None]).squeeze(-1)
        miss=((uv-base_uv)/scales[None,:,None]).square().sum(2)
        repro=(torch.sqrt(1+miss)-1)*photo_weight
        loss=1.2*repro.mean()+.45*repro.amax(1).mean()+1.0*repro[region].mean()+.34*repro[region].amax(1).mean()
        if material:loss=loss*.61
        for lag,flow,certainty in observations_time:
            seen=certainty[lag:]*photo_weight[lag:,moving_ids]*photo_weight[:-lag,moving_ids]
            # Every seventh arrival is reserved for measuring residual image
            # motion separately from the training links.
            if not material or lag==4:seen=seen*T((frames[lag:]%7!=0).astype(float))[:,None]
            err=(uv[lag:,moving_ids]-uv[:-lag,moving_ids]-flow[lag:]).square().sum(2)
            loss+=(2.3 if lag==1 else 1.32)*(3 if material else 1)*(seen*(torch.sqrt(1+err/(1.75 if lag==1 else 2.8)**2)-1)).sum()/seen.sum().clamp_min(1)
        limbs=(uv[:,real_bone]-signal).square().sum(2)
        loss+=.65*(confidence*(torch.sqrt(1+limbs/5.5**2)-1)).sum()/confidence.sum().clamp_min(1)
        projected=uv[:,22:34].reshape(n,2,6,2);pred=projected[:,:,3:]
        line=pred[:,:,1:]-pred[:,:,:-1];gap=rail[:,:,:,None]-pred[:,:,None,:-1]
        u=((gap*line[:,:,None]).sum(-1)/line.square().sum(-1)[:,:,None].clamp_min(.1)).clamp(0,1)
        res=(gap-u[:,:,:,:,None]*line[:,:,None]).square().sum(-1).amin(3)
        loss+=1.55*(rail_w[:,:,None]*(torch.sqrt(1+res/4)-1)).sum()/(5*rail_w.sum()).clamp_min(1)
        measured=(1-ms[:,None])*pred[mf,0,1]+ms[:,None]*pred[mf,1,1]
        loss+=1.3*(torch.sqrt(1+(measured-muv).square().sum(1)/4.0**2)-1).mean()
        if material:
            residual=(uv[:,moving_ids]-film).square().sum(2)
            loss+=6.8*(film_weight*(torch.sqrt(1+residual/2.8**2)-1)).sum()/film_weight.sum()
            residual=(pred[:,:,1]-support_target).square().sum(2)
            loss+=3.8*(support_weight*(torch.sqrt(1+residual/3.8**2)-1)).sum()/support_weight.sum()
            residual=(projected[:,:,:3].mean(2)-free_target).square().sum(2)
            loss+=1.2*(free_weight*(torch.sqrt(1+residual/5.0**2)-1)).sum()/free_weight.sum().clamp_min(1)
            loss+=1.4*(rail_w[:,:,None]*(torch.sqrt(1+res/2.3**2)-1)).sum()/(5*rail_w.sum()).clamp_min(1)
            v=body[cf[:,None],cb]+(ori[cf[:,None],cb]@off[:,:,:,None]).squeeze(-1)
            normal_world=(ori[cf,cb[:,1]]@normal[:,:,None]).squeeze(-1)
            gap=((v[:,0]-v[:,1])*normal_world).sum(1)
            loss+=torch.relu(.009-gap).square().mean()/.013**2
        # Smooth in the rotating athlete frame, while preserving the observed
        # translation of the whole body and the source phase of fast jumps.
        co=(turn[:,None]@(all_nodes[:,body_track]-dp[:,None])[:,:,:,None]).squeeze(-1)
        acc=torch.diff(co,n=2,dim=0);jerk=torch.diff(acc,dim=0)
        loss+=acc.square().sum(2).mean()/.008**2+jerk.square().sum(2).mean()/.0045**2
        excess=torch.relu(acc.norm(dim=2)-.027).amax(1)
        loss+=.40*excess.square().mean()/.010**2+.18*torch.topk(excess,60).values.square().mean()/.023**2
        step=local[1:]@local[:-1].transpose(-1,-2)
        loss+=.58*(torch.diff(step,dim=0).square().sum((-1,-2))*angle_weights).mean()/(2*.078**2)
        loss+=.21*((step-ident).square().sum((-1,-2))*angle_weights).mean()/(2*.16**2)
        loss+=.50*(delta.square().sum(-1)/prior.square()).mean()+.6*(dp.square().sum(-1)/sigma_world.square()).mean()
        root_acc=torch.diff(world0+dp,n=2,dim=0)
        loss+=.9*root_acc.square().sum(1).mean()/.0035**2
        steel=skates+world0[:,None,None]
        h=steel[:,:,3:,2].amin(2);floor=torch.relu(h.abs()-.034)**2
        loss+=2.0*(sup*floor).sum()/sup.sum().clamp_min(1)/.018**2
        if material:
            # Permit rocking and ankle flexion, but not a planted skate
            # balancing steeply on an end throughout an ordinary spin.
            rise=(steel[:,:,5,2]-steel[:,:,3,2]).abs()
            planted=torch.maximum(sup,slide*.75)
            loss+=2.3*(planted*torch.relu(rise-.056).square()).sum()/planted.sum().clamp_min(1)/.022**2
            loss+=1.5*(sup*torch.relu(h.abs()-.029).square()).sum()/sup.sum().clamp_min(1)/.016**2
        shoes=steel[:,:,4]
        still=torch.diff(shoes[open_id],dim=0);hidden=raw_stance[open_id][1:]
        loss+=(hidden[:,None]*torch.relu(still.norm(dim=2)-.010).square()).mean()/.012**2
        loss+=.8*glide_cost(steel,slide,station,.02)
        centre=(mass[None,:,None]*(body[:,mass_ids]+(ori[:,mass_ids]@offset[:,:,None]).squeeze(-1))).sum(1)
        loss+=(centre[ia]-com_ref[ia]).square().sum(1).mean()/.005**2+.24*momentum_cost(body,ori,mass_ids,offset,mass,inertia,air)
        loss+=.75*(uv[ia,22:34]-base_uv[ia,22:34]).square().sum(2).mean()/2.6**2
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():delta[:,[4,5],0]=torch.minimum(torch.maximum(delta[:,[4,5],0],.001-angle0),2.90-angle0)
        if it in (0,80,170,230):log(out,'pivot_and_material_fit',frames=n,iteration=it,loss=float(loss.detach()),source_photo=float(repro.mean().detach()))
        if it in (int(iterations*.46),int(iterations*.72),int(iterations*.89)):
            for group in opt.param_groups:group['lr']*=.50
    result=mat.copy();result[:,:22]=(matrix@axis_angle_to_matrix(delta*mask)).detach().cpu().numpy()
    destination=path.parent/(version+'.npz')
    write_packet(destination,**dict(pack,pelvis_world_m=root+dp.detach().cpu().numpy(),local_quaternion=make_quat(result)))
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    destination.with_suffix('').mkdir(exist_ok=True)
    write_packet(destination.with_suffix('')/'pivot_seed.npz',**info,source_sha256=doc['source']['sha256'])
    log(out,'pivot_and_material_complete',frames=n,path=str(destination),sha256=_sha256(destination))
    return destination
