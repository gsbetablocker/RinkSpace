"""Fit the photographed spin poses in a frame rotating about the measured stance."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .action_clip_input import _sha256
from .programme_pose_evidence import source_agreement
from .programme_seed import log, write_packet
from .programme_world_fit import calibration, source_inputs
from .programme_rotation_fit import rotz, posture_phase
from .programme_world_motion import ProgrammeMotion, evaluate_fk, quat_matrices, make_quat


def episodes(document):
    windows = []
    for e in document['spin_holds']:
        a, b = e['range']
        if windows and e['support'] == windows[-1]['support'] and a - windows[-1]['range'][1] < .18:
            windows[-1]['range'][1] = b
        else:
            windows.append(dict(support=e['support'], range=[a,b]))
    return windows


def initialize_filmed_limb(reg,out,path,guide_path,reads,version,side,window,core):
    """Restore an observed free-leg arc from a source-bound fit with unchanged stance."""
    fn=ProgrammeMotion(path);guide=ProgrammeMotion(guide_path);p=fn.packet
    rec,pts,_,cam=calibration(reg);doc=json.loads(reads.read_text(encoding='utf8'))
    for key in ('pts','camera_sha256','source_sha256','rest','betas','mount_local_m'):
        np.testing.assert_array_equal(p[key],guide.packet[key])
    np.testing.assert_array_equal(p['pts'],pts)
    if doc['source_sha256']!=str(p['source_sha256']) or rec['source']['sha256']!=doc['source_sha256']:
        raise ValueError('Free-leg evidence and guide must use the same original')
    start,end=window;a,b=core
    if not start<a<b<end or side not in (0,1):raise ValueError('Invalid correction window or side')
    rows=np.flatnonzero((fn.times>start)&(fn.times<end));t=fn.times[rows]
    if len(set(cam.shot_ids[rows]))!=1:raise ValueError('Free-leg guide spans a camera change')
    u=np.clip(np.minimum((t-start)/(a-start),(end-t)/(end-b)),0,1);u=u**3*(10-15*u+6*u*u)
    current=fn(t)['rotations'];target=guide(t)['rotations'];q=p['local_quaternion'].copy()
    parent=current[:,0]
    for joint in (1+side,4+side,7+side):
        delta=Rotation.from_matrix(current[:,joint].swapaxes(-1,-2)@target[:,joint]).as_rotvec()
        rotation=current[:,joint]@Rotation.from_rotvec(u[:,None]*delta).as_matrix()
        local=Rotation.from_matrix(parent.swapaxes(-1,-2)@rotation).as_quat()
        q[rows,joint]=np.where((q[rows,joint]*local).sum(1,keepdims=True)<0,-local,local)
        parent=rotation
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(2,keepdims=True)<0,-1.,1.),axis=0)
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q,layback_parent_sha256=_sha256(path),
                             layback_guide_sha256=_sha256(guide_path),free_leg_source_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'source_free_leg_arc',sha256=_sha256(dest),window=window,core=core,side=side)
    return dest


def film_phase(t, whole, stance, old):
    # Frequency is measured from signed horizontal image displacements. A
    # free skate and a head keep their period when the pelvis foreshortens.
    base = whole[:, 15+stance, 0]
    channels = np.stack([whole[:, k, 0]-base for k in [0, 15+1-stance, 7, 8, 5, 6]], axis=1)
    channels = median_filter(channels, size=(3,1), mode='nearest')
    channels -= gaussian_filter1d(channels, 17, axis=0, mode='nearest')
    envelope = np.sqrt(gaussian_filter1d(channels**2, 18, axis=0, mode='nearest')).clip(10)
    x = np.clip(channels / envelope, -2.4, 2.4)
    weight = np.minimum(1, envelope / 55)**2 * [1.5, 1.7, .45, .45, .65, .65]
    hz = np.arange(.70, 4.51, .035)
    wave = np.exp(-2j*np.pi*(t-t[0])[:,None]*hz)
    amp = gaussian_filter1d(x[:,:,None]*wave[:,None], 20., axis=0, mode='nearest')
    power = (abs(amp)**2*weight[:,:,None]).sum(1)
    best = gaussian_filter1d(hz[power.argmax(1)], 6., mode='nearest')
    theta = np.cumsum(2*np.pi*best*np.median(np.diff(t)))
    offset = np.angle(np.sum(np.exp(1j*(old[:12]-theta[:12]))))
    theta += offset
    use = dict(range=[float(t[0]),float(t[-1])],support=['left','right'][stance])
    return posture_phase(t,theta,whole,[use])


def evidence(reg, out, parent, tracks, holds, destination):
    doc, pts, shots, cam = calibration(reg)
    src = source_inputs(out,shots,pts)
    with np.load(tracks) as z:
        np.testing.assert_array_equal(pts,z['pts'])
        if str(z['source_sha256'])!=doc['source']['sha256'] or str(z['events_sha256'])!=_sha256(holds):
            raise ValueError('Unbound spin source tracks')
        uv, quality = z['uv'],z['quality']
    source_agreement(out,shots,pts,src,parent,uv,quality)
    with np.load(parent.parent/(parent.stem+'_phase.npz')) as z:
        np.testing.assert_array_equal(pts,z['pts'])
        phase=z['phase'].copy()
    seconds=pts/12800.
    source=src['whole']
    all_holds=json.loads(holds.read_text(encoding='utf8'))
    if all_holds['source_sha256']!=doc['source']['sha256']:
        raise ValueError('Wrong spin reads for source')
    for shot in shots:
        ix=np.flatnonzero(cam.shot_ids==shot)
        with np.load(out/'subject_review'/(shot+'_fullview.npz')) as z:
            np.testing.assert_array_equal(pts[ix],z['pts'])
            views=z['raw']
        for e in episodes(all_holds):
            a,b=e['range']
            ids=np.flatnonzero((seconds[ix]>=a)&(seconds[ix]<=b))
            if not len(ids):continue
            if len(ids)<8:raise ValueError('Spin phase interval too short')
            stance=int(e['support']=='right')
            frames=ix[ids]
            # Only assign by height when both boot detections are separated
            # and at least half the independent image orientations agree.
            v=views[ids];box=src['boxes'][frames]
            height=(box[:,3]-box[:,1]).clip(60)
            confidence=expit((v[:,:,[15,16],2]-4.2)/1.05)
            separated=(abs(v[:,:,15,1]-v[:,:,16,1])>height[:,None]*.16)&(confidence.min(2)>.35)
            lower=(v[:,:,16,1]>v[:,:,15,1]).astype(int)
            for physical in (0,1):
                which=lower if physical==stance else 1-lower
                groups=np.array([[13,15,17,18,19],[14,16,20,21,22]])
                chosen=v[np.arange(len(ids))[:,None,None],np.arange(v.shape[1])[None,:,None],groups[which]]
                points=chosen[:,:,:, :2];weights=separated[:,:,None]*expit((chosen[:,:,:,2]-4.2)/1.05)
                w=weights.copy()
                for _ in range(3):
                    centre=(w[...,None]*points).sum(1)/w.sum(1).clip(.001)[...,None]
                    err=np.linalg.norm(points-centre[:,None],axis=-1)
                    w=weights/np.maximum(1,err/10)**2
                valid=(separated.sum(1)>=max(2,v.shape[1]//2))[:,None] & (w.sum(1)>1.)
                obs=source[frames[:,None],groups[physical]].copy()
                obs[:,:,:2]=np.where(valid[:,:,None],centre,obs[:,:,:2])
                obs[:,:,2]=np.where(valid,np.minimum(.98,w.sum(1)/3.),obs[:,:,2])
                source[frames[:,None],groups[physical]]=obs
            phase[frames]=film_phase(seconds[frames],source[frames],stance,phase[frames])
            log(out,'measured_spin_phase',shot=shot,range=[a,b],
                revolutions=float((phase[frames[-1]]-phase[frames[0]])/(2*np.pi)))
    write_packet(destination,pts=pts,whole=source,phase=phase,source_sha256=doc['source']['sha256'],
        parent_sha256=_sha256(parent),texture_sha256=_sha256(tracks),holds_sha256=_sha256(holds),
        view_sha256=[_sha256(out/'subject_review'/(s+'_fullview.npz')) for s in shots])


def fit(reg, out, parent, pose_file, tracks_file, holds_file, version, *, events_file=None):
    import torch
    from scipy.interpolate import BSpline
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_pivot_motion import ease

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    def err(v, sigma):
        return torch.sqrt(1+(v/sigma).square().sum(-1))-1

    doc, pts, _, cam=calibration(reg)
    motion=ProgrammeMotion(parent);p=motion.packet;t=motion.times
    with np.load(pose_file) as z, np.load(tracks_file) as tr:
        for layer in (z,tr,p):
            np.testing.assert_array_equal(pts,layer['pts'])
            if str(layer['source_sha256'])!=doc['source']['sha256']:raise ValueError('Wrong film')
        if str(z['texture_sha256'])!=_sha256(tracks_file) or str(z['holds_sha256'])!=_sha256(holds_file):
            raise ValueError('Spin observations disagree')
        photo,phase,tracked,quality=z['whole'],z['phase'],tr['uv'],tr['quality']
    if str(p['camera_sha256'])!=doc['camera']['sha256']:raise ValueError('Wrong camera for spin')
    shape=json.loads(holds_file.read_text(encoding='utf8'))
    flights=[]
    if events_file is not None:
        actions=json.loads(events_file.read_text(encoding='utf8'))
        if actions['source_sha256']!=doc['source']['sha256']:raise ValueError('Wrong flight timing')
        flights=actions['flights']
    local=quat_matrices(p['local_quaternion']);root=p['pelvis_world_m']
    rest=p['rest'];parents=p['parents'];mount=T(p['mount_local_m'])
    joints,gr,boots,_=evaluate_fk(root,local,p,p['mount_local_m'])
    edited=local.copy();pelvis=root.copy()
    levels=[];ordered=[0];prev=[0]
    while prev:
        children=[i for i in range(1,22) if parents[i] in prev]
        if children:levels.append(([prev.index(parents[i]) for i in children],children,T(rest[children]-rest[parents[children]])))
        ordered.extend(children);prev=children
    reorder=np.argsort(ordered);scale=cam.info['metres_per_scene_unit']
    body_ids=[16,17,18,19,20,21,1,2,4,5,7,8]
    for event in episodes(shape):
        a,b=event['range'];s=int(event['support']=='right');f=1-s
        for flight in flights:
            if flight['takeoff'][0]<=a<flight['landing'][1]:
                a=flight['landing'][1]
        ix=np.flatnonzero((t>=a)&(t<=b));n=len(ix)
        if len(set(cam.shot_ids[ix]))!=1 or not np.isfinite(phase[ix]).all():raise ValueError('Missing spin camera or phase')
        shot=str(cam.shot_ids[ix[0]]);shot_rows=np.flatnonzero(cam.shot_ids==shot)
        with np.load(parent.with_suffix('')/(shot+'.npz')) as z:
            np.testing.assert_array_equal(pts[shot_rows],z['pts'])
            si=ix-shot_rows[0]
            uv0=np.concatenate((z['joint55_uv'][si,:22],z['skate6_uv'][si].reshape(n,12,2)),axis=1)
        reference=np.concatenate((joints[ix,:22],boots[ix].reshape(n,12,3)),axis=1)
        _,jac=cam.with_jacobian(reference/scale,ix);J=T(jac/scale)
        uv=T(uv0);old=T(reference);row=T(cam.readout_times(ix))[:,None]*(uv[:,:,1]/1079-.5).clamp(-.5,.5)
        axis=rotz(phase[ix]);inv=axis.swapaxes(1,2)
        # The common camera fixes the support footprint. Use native foot
        # pixels to correct the previous contact point on the ice plane.
        marks=photo[ix,17+3*s:20+3*s]
        observed=marks[:,:,:2].mean(1)
        old_foot=uv0[:,22+6*s+1:22+6*s+3].mean(1)
        old_contact=boots[ix,s,4].copy();plane=old_contact.copy();plane[:,2]=0
        predicted,deriv=cam.with_jacobian(plane[:,None]/scale,ix)
        contact_uv=uv0[:,22+6*s+4]+observed-old_foot
        xyshift=np.linalg.solve(deriv[:,0,:,:2]/scale,(contact_uv-predicted[:,0])[:,:,None])[:,:,0]
        xyshift*=np.minimum(1,.26/np.linalg.norm(xyshift,axis=1).clip(.001))[:,None]
        use=(marks[:,:,2].min(1)>.25)&(observed[:,1]>2)&(observed[:,1]<1077)
        plane[use,:2]+=xyshift[use]
        pivot=T(gaussian_filter1d(median_filter(plane,size=(5,1),mode='nearest'),5.,axis=0,mode='nearest'))
        base=local[ix,:22].copy();base[:,0]=inv@base[:,0]
        # Project a local temporally weighted mean onto SO(3). This avoids
        # ambiguous signs in the foreshortened monocular parent rotations.
        avg=gaussian_filter1d(base,8.,axis=0,mode='nearest');U,_,V=np.linalg.svd(avg)
        U[:,:,:,-1]*=np.linalg.det(U@V)[:,:,None]
        seed=T(U@V);ax=T(axis);rot_inv=T(inv)
        u=np.arange(n)/5.
        B=BSpline.design_matrix(u,np.arange(-3,int(np.floor(u[-1]))+5),3).tocsr()
        idx=torch.as_tensor(B.indices.reshape(-1,4),device='cuda',dtype=torch.long)
        basis=T(B.data.reshape(-1,4))
        delta=torch.nn.Parameter(torch.zeros((B.shape[1],22,3),device='cuda'))
        offset=torch.nn.Parameter(torch.zeros((B.shape[1],2),device='cuda'))
        opt=torch.optim.Adam([delta,offset],lr=.024)
        target=T(photo[ix,5:17,:2]);vis=T(photo[ix,5:17,2].clip(0,1)**2)
        vis*=T([1.,1.,1.,1.,1.1,1.1,.65,.65,1.4,1.4,2.,2.])
        # Two coincident wrists carry only one image location.
        duplicate=(target[:,4]-target[:,5]).norm(dim=1)<12
        for hand in (0,1):
            far=(target[:,4+hand]-uv[:,20+hand]).norm(dim=1)>(target[:,5-hand]-uv[:,21-hand]).norm(dim=1)+22
            vis[:,4+hand]*=torch.where(duplicate&far,.08,1.)
        shoe=T(photo[ix,17:23].reshape(n,2,3,3))
        shoe_target=torch.stack((shoe[:,:,:2].mean(2),shoe[:,:,2]),2)
        observed_track=T(tracked[ix,f]);tracked_w=T(quality[ix,f]**1.4)
        photo_track=shoe_target[:,f,:,:2].mean(1)
        conflict=(observed_track-photo_track).norm(dim=1)>38
        shoe_target[:,f,:,2]*=torch.where((tracked_w>.3)&conflict,.16,1.)[:,None]
        caught=np.zeros(n,bool)
        for e in shape['spin_holds']:
            if e['form']=='catch':caught|=(t[ix]>=e['range'][0]+.18)&(t[ix]<=e['range'][1]-.12)
        caught=T(caught);is_camel=T(np.logical_or.reduce([(t[ix]>=e['range'][0]+.20)&(t[ix]<=e['range'][1]-.20) for e in shape['spin_holds'] if e['form']=='camel']))
        for it in range(360):
            d=(basis[:,:,None,None]*delta[idx]).sum(1);off=(basis[:,:,None]*offset[idx]).sum(1)
            orient=seed@axis_angle_to_matrix(d)
            rot=torch.cat(((ax@orient[:,0])[:,None],orient[:,1:]),1)
            r=[rot[:,:1]];j=[torch.zeros((n,1,3),device='cuda')]
            for pr,ch,v in levels:
                R=r[-1][:,pr];j.append(j[-1][:,pr]+(R@v[:,:,None]).squeeze(-1));r.append(R@rot[:,ch])
            R=torch.cat(r,1)[:,reorder];xyz=torch.cat(j,1)[:,reorder]
            gear=xyz[:,[7,8],None]+(R[:,[7,8],None]@mount[:,:,:,None]).squeeze(-1)
            stance=gear[:,s,4]
            low=gear[:,s,3:,2].amin(1)
            shift=pivot+torch.cat((off,torch.zeros_like(low[:,None])),1)-torch.cat((stance[:,:2],low[:,None]),1)
            xyz=xyz+shift[:,None];gear=gear+shift[:,None,None]
            nodes=torch.cat((xyz,gear.reshape(n,12,3)),1);dx=nodes-old
            im=uv+(J@(dx+row[:,:,None]*torch.gradient(dx,spacing=.02,dim=0)[0])[...,None]).squeeze(-1)
            guv=im[:,22:].reshape(n,2,6,2)
            loss=3.0*(vis*err(im[:,body_ids]-target,4.)).mean()
            loss+=2.8*(shoe_target[:,:,:,2].square()*err(guv[:,:,1:3]-shoe_target[:,:,:,:2],4.)).mean()
            loss+=3.2*(tracked_w*err(guv[:,f,:3].mean(1)-observed_track,3.4)).mean()
            loss+=.4*err(off,.035).mean()+.5*torch.diff(off,n=2,dim=0).square().mean()/.002**2
            # In the turn frame an actual extended leg changes pose slowly.
            rel=(rot_inv[:,None]@(nodes[:,[4,5,7,8,18,19,20,21,25,27,31,33]]-shift[:,None])[...,None]).squeeze(-1)
            loss+=1.8*torch.diff(rel,n=2,dim=0).square().sum(-1).mean()/.006**2
            loss+=.65*torch.diff(rel,dim=0).square().sum(-1).mean()/.039**2
            steps=orient[:-1].transpose(-1,-2)@orient[1:]
            loss+=.9*torch.diff(steps,dim=0).square().sum((-1,-2)).mean()/.016**2
            loss+=.35*(steps-torch.eye(3,device='cuda')).square().sum((-1,-2)).mean()/.064**2
            loss+=.24*d.square().sum(-1).mean()/.48**2
            bend=torch.atan2(rot[:,4:6,2,1],rot[:,4:6,1,1]);hinge=rot[:,4:6,0,0]
            loss+=2.5*torch.relu(-bend-.02).square().mean()/.045**2+.9*torch.relu(.992-hinge).square().mean()/.025**2
            loss+=.58*(is_camel*torch.relu(bend[:,f]-.55).square()).mean()/.18**2
            loss+=.35*(torch.relu(bend[:,s]-.58).square()).mean()/.20**2
            gap=(xyz[:,20:22,None]-gear[:,None,f,3:]).norm(dim=-1).amin((1,2))
            loss+=1.2*(caught*torch.relu(gap-.105).square()).mean()/.07**2
            opt.zero_grad();loss.backward();opt.step()
            if it in (165,248,306,340):opt.param_groups[0]['lr']*=.5
        if not torch.isfinite(loss):raise ValueError('Invalid spin bundle')
        mix=ease(np.minimum(t[ix]-a,b-t[ix])/.23)
        dest=rot.detach().cpu().numpy()
        relative=make_quat(local[ix,:22].swapaxes(-1,-2)@dest)
        # Select the short geodesic at both endpoints of the blend.
        relative=np.where(relative[:,:,-1:]<0,-relative,relative)
        angles=Rotation.from_quat(relative.reshape(-1,4)).as_rotvec().reshape(n,22,3)
        edited[ix,:22]=local[ix,:22]@Rotation.from_rotvec((mix[:,None,None]*angles).reshape(-1,3)).as_matrix().reshape(n,22,3,3)
        pelvis[ix]+=(shift.detach().cpu().numpy()-root[ix])*mix[:,None]
        log(out,'native_rotating_bundle',shot=shot,range=[a,b],frames=n,loss=float(loss.detach()))
    dest=parent.parent/(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=make_quat(edited),pelvis_world_m=pelvis,spin_bundle_pose_sha256=_sha256(pose_file),
        spin_bundle_parent_sha256=_sha256(parent),spin_bundle_reads_sha256=_sha256(holds_file),
        spin_bundle_flight_sha256=_sha256(events_file) if events_file else ''))
    with np.load(parent.parent/(parent.stem+'_phase.npz')) as z:phasor=dict(z)
    write_packet(parent.parent/(version+'_phase.npz'),**dict(phasor,phase=phase))
    return dest


def mounted_reach(track, packet, records, interval, stance, *, close_read_mm,
                  depth_shift=0., knot_time=.72, edge_angle=None):
    """Estimate a held split directly from the revolving material reads.

    Infer individual boot poses in the frame of the supporting foot without
    imposing leg lengths, hip placement or wrist/grip constraints. The input
    body supplies only smooth initial phase and a camera-depth prior. Use the
    resulting separation to test how much extension a shaped skeleton needs.
    """
    from scipy.optimize import least_squares
    from scipy.interpolate import CubicSpline
    from .skate_template import build_skate, edge_tangent
    from .programme_filmed_boot_fit import PROFILE_NAMES, filmed_parameters, filmed_material, optical_batch

    mo = ProgrammeMotion.from_exposures(track,packet)
    k, h = stance, 1-stance
    axis = mo.motion_axis
    left, right = map(int, interval)
    g = np.arange(left,right+1)
    t = mo.times[g]
    body = mo(t)
    sho = body['rotations'][:,7:9] @ packet['shoe_mount_basis']
    phi = np.unwrap(np.arctan2(sho[:,k,1,0],sho[:,k,0,0]))
    rate = gaussian_filter1d(np.gradient(phi,t), 2.5, mode='nearest')
    phase = np.r_[0, np.cumsum(np.diff(t)*.5*(rate[:-1]+rate[1:]))]
    phase += np.median(phi-phase)
    center = gaussian_filter1d(body['com'][:,:2], 2., axis=0)
    who = {(int(track.frame[i]), int(track.pts[i]), str(track.shot[i])): i
           for i in np.flatnonzero((axis.row_to_state>=left)&(axis.row_to_state<=right))}
    selected = []
    for r in records:
        key = (int(r['frame']),int(r['pts']),str(r['shot']))
        if key in who:
            selected.append((who[key],'LR'.index(r['side']),PROFILE_NAMES.index(r['point']),
                             float(r['u']),float(r['v']),float(r['sigma_px'])))
    data = np.asarray(selected)
    row, foot, point = data[:,:3].astype(int).T
    i = axis.row_to_state[row]-left
    if min(np.bincount(foot,minlength=2)) < 10:
        raise ValueError('Need material observations of both mounted skates')
    mu = data[:,3:5]
    sigma = np.hypot(data[:,5],2.2)
    cam = track.c[row]
    along = center[i]-cam[:,:2]
    along /= np.linalg.norm(along,axis=1,keepdims=True)
    across = np.stack([-along[:,1],along[:,0]],1)
    par = filmed_parameters(json.loads(str(packet['assembly_registration_json'])))
    template = build_skate(par)
    mat = filmed_material(par,packet['skate_dimensions_m'][2])
    for name,offset in close_read_mm.items():
        mat[PROFILE_NAMES.index(name)] += np.asarray(offset)*.001
    a = packet['shoe_anchor_local_m']
    reverse = Rotation.from_euler('Z',-phase[:,None]).as_matrix()
    off = body['joints'][:,7+k,:2] - center
    orbit = np.median((reverse[:,:2,:2]@off[:,:,None])[:,:,0],axis=0)
    rel = body['joints'][:,7+h] - body['joints'][:,7+k]
    sep = np.median((reverse@rel[:,:,None])[:,:,0],axis=0)
    turn = Rotation.from_matrix(reverse @ sho[:,h]).mean().as_matrix()
    p0 = np.r_[0.,depth_shift,0.,orbit, .065,0.,sep, np.zeros(3)]
    std = np.r_[.060, .20, .25, .07, .07, .054, .070, .15, .15, .15, .56, .56, .56]
    if edge_angle is not None:
        p0[5] = np.radians(edge_angle)
        std[5] = np.radians(.28)
    knots = np.linspace(t[0],t[-1],max(3,int(np.ceil(np.ptp(t)/knot_time))+1))
    basis = CubicSpline(knots,np.eye(len(knots)),bc_type='natural')(t)
    select = np.array([0,1,2,5,7,8,9,10,11,12])
    variable = np.array([.018,.047,.135,.015,.048,.048,.019,.09,.09,.09])
    if edge_angle is not None:
        variable[3] *= .1
    tau = variable[:,None]*np.eye(len(std))[select]
    def solution(x):
        m = len(std)
        params = p0+std*x[:m]+(basis@x[m:].reshape(len(knots),-1))@tau
        yaw = Rotation.from_euler('Z',(phase+params[:,2])[:,None]).as_matrix()
        stance_R = yaw @ Rotation.from_euler('YX',params[:,5:7]).as_matrix()
        free_R = yaw @ Rotation.from_rotvec(params[:,10:]).as_matrix() @ turn
        cp, _, _ = edge_tangent(template,stance_R)
        ank = np.zeros((len(g),3))
        ank[:,:2] = center + (yaw[:,:2,:2] @ params[:,3:5,None])[:,:,0]
        ank[:,2] = -np.sum(stance_R[:,2]*(cp-a[k]),axis=1)
        step = (yaw @ params[:,7:10,None])[:,:,0]
        P = ank[i]+step[i]*(foot==h)[:,None]
        P[:,:2] += params[i,:1]*across+params[i,1:2]*along
        B = np.where((foot==k)[:,None,None],stance_R[i],free_R[i])
        pred = optical_batch(cam,P[:,None]+(mat[point]-a[foot])[:,None,:]@B.transpose(0,2,1))[:,0]
        return pred,params,ank[:,2],stance_R,free_R,step
    def residual(x):
        pred,pars,*_ = solution(x)
        e = (pred-mu)/sigma[:,None]
        edge = np.minimum(pars[:,5]+.02,.0)+np.maximum(pars[:,5]-.155,.0)
        soft = e * np.sqrt(2./(np.sqrt(1.+(e/2.)**2)+1.))
        return np.r_[soft.ravel(),x,edge/.024]
    res = least_squares(residual,np.zeros(len(std)+len(knots)*len(select)),
                        ftol=2.e-7, max_nfev=70)
    pred,pars,az,sr,fr,step = solution(res.x)
    max_len = np.linalg.norm(np.diff(packet['rest'][[7,4,1,2,5,8]],axis=0),axis=1).sum()
    return dict(row=row, foot=foot, point=point, measurements=mu, error_px=pred-mu,
                leg_span_m=np.linalg.norm(step,axis=1), chain_length_m=np.asarray(max_len),
                phase=phase+pars[:,2], tilt=pars[:,5], ankle_z_m=az, step_m=step,
                free_R=fr, stance_R=sr, depth_m=pars[:,1], axis_ns=axis.time_ns[g],
                cost=np.asarray(res.cost), nfev=np.asarray(res.nfev))

