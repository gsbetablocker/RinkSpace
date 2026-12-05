"""Check the rigid boot shell and steel together against the registered ice plane."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import maximum_filter1d

from .action_clip_input import _sha256
from .programme_ice_brush import materials, material_transport, surface
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices
from .programme_world_player import equipment


def rendered_clearance_points(packet):
    """Vertices sufficient for the exact lower envelope of the delivered rigid shoe."""
    if 'skate_mesh_local_m' in packet:
        from scipy.spatial import ConvexHull
        vertices=packet['skate_mesh_local_m'];faces=packet['skate_mesh_faces']
        steel=np.isin(packet['skate_mesh_parts'],['steel_runner','toe_pick_head'])
        if not steel.any() or steel.all():raise ValueError('Unidentified rigid steel/shell material')
        def hull(mask):
            material=vertices[:,np.unique(faces[mask])]
            indices=np.unique(np.concatenate([ConvexHull(v).vertices for v in material]))
            return material[:,indices]
        return hull(~steel),hull(steel)
    geom=equipment(packet)
    # Each side is exactly piecewise linear between the rear, middle and front stations.
    return geom[:,:14],geom[:,14+np.array([0,8,16,17,25,33])]


def heights(fn,t,*,rendered=False):
    if rendered:shell,edge=rendered_clearance_points(fn.packet)
    else:shell,edge=equipment(fn.packet)[:,:14],fn.packet['mount_local_m'][:,3:]
    low=[];steel=[];ankle=[]
    for a in range(0,len(t),128):
        state=fn(t[a:a+128])
        j=state['joints'][:,[7,8]]
        r=state['rotations'][:,[7,8]]
        boot=j[:,:,None]+np.einsum('nfij,fvj->nfvi',r,shell)
        low.extend(boot[:,:,:,2].min(2))
        steel.extend(j[:,:,2]+np.einsum('nfj,fvj->nfv',r[:,:,2],edge).min(2))
        ankle.extend(j[:,:,2])
    return tuple(map(np.asarray,(low,steel,ankle)))


def review(path):
    fn=ProgrammeMotion(path);p=fn.packet
    t=np.linspace(fn.times[0],fn.times[-1],4*(len(fn.times)-1)+1)
    shell,steel,ankle=heights(fn,t)
    doc=dict(parameter_sha256=_sha256(path),source_sha256=str(p['source_sha256']),
             surface='Two rigid shells (14 vertices each) and three lower-edge nodes per steel; heights in model metres.',
             native=len(fn.times),sample_step_s=.005,exposures_and_quarters=len(t),feet={})
    for i,foot in enumerate(('left','right')):
        row={}
        for name,values in [('shell',shell[:,i]),('steel',steel[:,i]),('ankle',ankle[:,i])]:
            k=values.argmin()
            row[name]=dict(min_m=float(values[k]),minimum_source_s=float(t[k]),
                           native_below_2cm=int((values[::4]<-.02).sum()),
                           native_below_5mm=int((values[::4]<-.005).sum()),
                           all_times_below_5mm=int((values<-.005).sum()))
        doc['feet'][foot]=row
    folder=path.with_suffix('');folder.mkdir(exist_ok=True)
    (folder/'boot_ground_review.json').write_text(json.dumps(doc,indent=2),encoding='utf8')
    return doc


def fit_interpolated_clearance(out, path, version, *, support_reads=()):
    """Keep the articulated rigid boot above the ice between camera exposures."""
    from .programme_world_ik import planted_leg

    motion = ProgrammeMotion(path)
    p = motion.packet
    ticks = p['pts']
    replaces_curve = 'contact_curve_pts' in p
    if replaces_curve:
        controls = {k for k in p if k.startswith('contact_curve_')}
        owned = {'contact_curve_pts','contact_curve_joints','contact_curve_quat_delta',
                 'contact_curve_quat_rate','contact_curve_root_delta','contact_curve_root_rate'}
        if ('subframe_boot_ice_parent_sha256' not in p or controls != owned
                or np.any(p['contact_curve_root_delta']) or np.any(p['contact_curve_root_rate'])):
            raise ValueError('An independent sub-exposure contact curve must be composed with this fit')
        # Recompute this same floor correction from the updated native legs.
        # A previous between-exposure adjustment belongs to the previous pose.
        p = {key: value for key, value in p.items() if key not in controls}
        motion = ProgrammeMotion(p)
    step = np.diff(ticks)
    if not np.all(step == step[0]) or step[0] % 8:
        raise ValueError('The source clock must represent eighths of each native exposure')
    dense = np.arange(ticks[0], ticks[-1]+1, step[0]//8)
    times = dense * p['time_base'][0] / p['time_base'][1]
    shell, steel, _ = heights(motion, times)
    level = np.minimum(shell, steel)
    support=np.zeros_like(level,dtype=float)
    for file in support_reads:
        source=json.loads(file.read_text(encoding='utf8'))
        if source['source_sha256']!=str(p['source_sha256']):raise ValueError('Different film for subframe support')
        np.testing.assert_array_equal(source['time_base'],p['time_base'])
        for action in [*source.get('spins',[]),*source.get('jumps',[])]:
            for contact in action['ground']:
                a,b=contact['range'];s=('left','right').index(contact['side'])
                gain=ease((times-a+.012)/.012)*ease((b+.012-times)/.012)
                support[:,s]=np.maximum(support[:,s],gain)
    bad = (level < -.0015).any(1)
    # A low shell can lift a previously grounded runner when floor clearance
    # is restored. Include that case in the roll solve at the same instant.
    supported_error=np.maximum(steel,steel-np.minimum(0.,shell))
    bad|=((supported_error>.0010)&(support>0)).any(1)
    if not bad.any():
        if replaces_curve:
            dest = path.with_name(version+'.npz')
            write_packet(dest, **dict(p, subframe_boot_ice_parent_sha256=_sha256(path)))
            with np.load(path.with_name(path.stem+'_phase.npz')) as archive:
                write_packet(dest.with_name(version+'_phase.npz'), **dict(archive))
            return dest
        return path
    # Include adjacent original exposures so velocity corrections taper to zero.
    active = maximum_filter1d(bad.astype(np.uint8), 33, mode='nearest').astype(bool)
    begin, end = np.flatnonzero(active)[[0, -1]]
    begin = max(0, (begin//8-1)*8)
    end = min(len(dense)-1, ((end+7)//8+1)*8)
    index = np.arange(begin, end+1)
    included = active[index] | (index % 8 == 0)
    index = index[included]
    clock = dense[index]
    t = times[index]
    bones = np.array([1, 2, 4, 5, 7, 8])
    base = motion.rot(t)
    local = quat_matrices(base / np.linalg.norm(base, axis=2, keepdims=True))
    changed = local[:, bones].copy()
    for side in range(2):
        # Smooth positive part of the lift. Limit it to the affected materials.
        z = level[index, side]
        weight = maximum_filter1d((level[:, side] < -.0015).astype(float), 29)[index]
        lift = .0006*np.logaddexp(0, (.0003-z)/.0006)*weight
        supported=(support[index,side]>0)&(supported_error[index,side]>.0007)
        rows = np.flatnonzero((lift > 1e-7)|supported)
        if not len(rows):
            continue
        state = motion(t[rows])
        offset = np.zeros((len(rows), 3))
        offset[:, 2] = -lift[rows]
        turn=np.broadcast_to(np.eye(3),(len(rows),3,3)).copy()
        sr=np.flatnonzero(supported[rows])
        if len(sr):
            # A fixed camera exposure can show a sound roll while interpolating
            # to its neighbour places the leather below the steel. Rotate about
            # the photographed runner before seating it. Keep the distal blade
            # geometry, length and sole rigid throughout.
            from scipy.spatial.transform import Rotation
            from .programme_world_ik import unit
            r=state['rotations'][sr,7+side];ank=state['joints'][sr,7+side]
            boot=ank[:,None]+np.einsum('nij,vj->nvi',r,equipment(p)[side,:14])
            rail=state['skates'][sr,side,3:];pivot=rail[np.arange(len(sr)),rail[:,:,2].argmin(1)]
            axis=unit(rail[:,-1]-rail[:,0]);baseline=rail[:,:,2].min(1)
            chosen=np.zeros(len(sr));current=np.maximum(0.,.0015-(boot[:,:,2].min(1)-baseline))**2/.001**2
            for degrees in (2,-2,4,-4,7,-7,11,-11,16,-16,24,-24,35,-35,50,-50):
                probe=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()
                bz=pivot[:,2,None]+np.einsum('ni,nvi->nv',probe[:,2],boot-pivot[:,None])
                rz=pivot[:,2,None]+np.einsum('ni,nvi->nv',probe[:,2],rail-pivot[:,None])
                err=np.maximum(0.,.0015-(bz.min(1)-rz.min(1)))**2/.001**2+(degrees/24.)**2
                choose=err<current;chosen[choose]=degrees;current=np.minimum(current,err)
            gain=support[index[rows[sr]],side]
            turn[sr]=Rotation.from_rotvec(axis*np.deg2rad(chosen*gain)[:,None]).as_matrix()
            rotated=turn[sr]
            new_ank=pivot+(rotated@(ank-pivot)[...,None])[...,0]
            rz=pivot[:,2,None]+np.einsum('ni,nvi->nv',rotated[:,2],rail-pivot[:,None])
            bz=pivot[:,2,None]+np.einsum('ni,nvi->nv',rotated[:,2],boot-pivot[:,None])
            shift=np.maximum(.00045-rz.min(1),.00015-bz.min(1))*gain
            new_ank[:,2]+=shift
            offset[sr]=ank-new_ank
        adjusted = planted_leg(local[rows], state['rotations'], state['joints'], p['rest'], side, offset,
                               keep_knee_branch=supported[rows])
        if len(sr):
            original=state['rotations'][:,7+side]
            adjusted=(*adjusted[:2],adjusted[2]@original.swapaxes(1,2)@turn@original)
        for col, value in zip((side, side+2, side+4), adjusted, strict=True):
            changed[rows, col] = value
    goal = make_quat(changed)
    goal *= np.where((goal*base[:, bones]).sum(2, keepdims=True)<0, -1, 1)
    native = np.flatnonzero(index % 8 == 0)
    q = p['local_quaternion'].copy()
    q[np.ix_(index[native]//8, bones)] = goal[native]
    q[1:] *= np.cumprod(np.where((q[1:]*q[:-1]).sum(2)<0, -1., 1.), axis=0)[:, :, None]
    update = dict(p, local_quaternion=q, subframe_boot_ice_parent_sha256=_sha256(path))
    update.pop('subframe_support_reads_sha256',None)
    if support_reads:update['subframe_support_reads_sha256']=np.array([_sha256(file) for file in support_reads])
    curve = ProgrammeMotion(update)
    raw = curve.rot(t)[:, bones]
    goal *= np.where((goal*raw).sum(2, keepdims=True)<0, -1, 1)
    delta = goal*np.linalg.norm(raw, axis=2, keepdims=True)-raw
    delta[native] = 0.
    rate = np.gradient(delta, t, axis=0, edge_order=2)
    rate[[0, -1]] = 0.
    zero = np.zeros((len(clock), 3))
    update.update(contact_curve_pts=clock, contact_curve_joints=bones,
                  contact_curve_quat_delta=delta, contact_curve_quat_rate=rate,
                  contact_curve_root_delta=zero, contact_curve_root_rate=zero)
    candidate = ProgrammeMotion(update)
    after = np.minimum(*heights(candidate, t)[:2])
    if after.min() < level[index].min()-1.e-4:
        raise ValueError('Sub-exposure fit worsened minimum boot clearance')
    dest = path.with_name(version+'.npz')
    write_packet(dest, **update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as archive:
        write_packet(dest.with_name(version+'_phase.npz'), **dict(archive))
    log(out, 'subframe_boot_clearance', parameter_sha256=_sha256(dest), sample_step_s=float(times[1]-times[0]),
        source_ticks=len(clock), minimum_before_m=float(level.min()), minimum_after_m=float(after.min()))
    return dest


def seat_supported_runner(reg, out, path, observations, version, *, preserve_spin_pose=False):
    """Roll the boot about its visible steel before putting a photographed runner on the ice."""
    from scipy.spatial.transform import Rotation
    from .programme_world_ik import planted_leg, unit

    rec, pts, _, camera = calibration(reg)
    fn = ProgrammeMotion(path)
    p = fn.packet
    doc = json.loads(observations.read_text(encoding='utf8'))
    if doc['source_sha256'] != str(p['source_sha256']) or rec['source']['sha256'] != doc['source_sha256']:
        raise ValueError('Supported runner and camera must use the measured footage')
    np.testing.assert_array_equal(p['pts'],pts)
    np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    q = p['local_quaternion'].copy()
    geometry = np.concatenate((equipment(p)[:,:14], p['mount_local_m']), axis=1)
    angles = np.array([(r,b) for r in np.arange(-150,151,10) for b in (-18.,-9.,0.,9.,18.)])
    step_cost = ((angles[:,None,0]-angles[None,:,0])/11)**2 + ((angles[:,None,1]-angles[None,:,1])/7)**2
    radians = np.deg2rad(angles)
    results = []
    for event in [*doc.get('jumps',[]),*doc.get('spins',[])]:
        for contact in event['ground']:
            side = ('left','right').index(contact['side'])
            a,b = contact['range']
            rows = np.flatnonzero((fn.times>=a-.14-1e-8)&(fn.times<=b+.14+1e-8))
            t = fn.times[rows]
            if np.any(camera.shot_ids[rows]!=event['shot']):
                raise ValueError('Boot roll fit crosses a camera cut')
            state = fn(t)
            ankle = state['joints'][:,7+side]
            R = state['rotations'][:,7+side]
            boot = ankle[:,None]+np.einsum('nij,vj->nvi',R,geometry[side])
            runner = boot[:,-3:]
            support = (t>=a-1e-8)&(t<=b+1e-8)
            rel = boot[:,:14,2].min(1)-runner[:,:,2].min(1)
            if np.min(rel[support]) >= .001:
                continue
            # A negative relative clearance leaves the skater resting on the
            # leather even when the ankle height and projected steel seem right.
            axis = unit(runner[:,-1]-runner[:,0])
            pitch_axis = unit(np.cross(np.array([0.,0.,1.]),axis))
            alpha = ease((t-t[0])/.12)*ease((t[-1]-t)/.12)
            def turns(ax, angle):
                rv=ax[:,None,:]*(alpha[:,None]*angle[None,:])[:,:,None]
                return Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(len(t),len(angle),3,3)
            rotation = turns(pitch_axis,radians[:,1]) @ turns(axis,radians[:,0])
            node = runner[:,:,2].argmin(1)
            pivot = runner[np.arange(len(t)),node]
            trial = pivot[:,None,None]+np.einsum('ncij,nvj->ncvi',rotation,boot-pivot[:,None])
            clearance = trial[:,:,:14,2].min(2)-trial[:,:,-3:,2].min(2)
            disp = trial[:,:,14:]-boot[:,None,14:]
            _,J = camera.with_jacobian(boot[:,14:]/camera.info['metres_per_scene_unit'],rows)
            pixel = np.einsum('nvij,ncvj->ncvi',J/camera.info['metres_per_scene_unit'],disp)
            cost = .35*np.mean((pixel/7.)**2,axis=(2,3))
            cost += alpha[:,None]**2*((angles[:,0]/55)**2+(angles[:,1]/13)**2)
            cost += support[:,None]*(np.maximum(0.,.003-clearance)/.0010)**2*8
            best = cost[0].copy()
            parent = np.zeros(cost.shape,int)
            for i in range(1,len(t)):
                candidates = best[:,None]+step_cost
                parent[i] = candidates.argmin(0)
                best = cost[i]+candidates.min(0)
            indices = np.empty(len(t),int)
            indices[-1] = best.argmin()
            for i in range(len(t)-1,0,-1):
                indices[i-1] = parent[i,indices[i]]
            turn = rotation[np.arange(len(t)),indices]
            target = pivot+np.einsum('nij,nj->ni',turn,ankle-pivot)
            local = quat_matrices(q[rows])
            if preserve_spin_pose and event in doc.get('spins', []):
                # The common root can move a spinning athlete back onto the
                # photographed runner. Keep the filmed hip and knee angles.
                leg = [local[:,joint] for joint in (1+side,4+side,7+side)]
            else:
                leg = planted_leg(local,state['rotations'],state['joints'],p['rest'],side,ankle-target)
            chain = [leg[0],leg[1],leg[2] @ R.swapaxes(1,2) @ turn @ R]
            for joint,orient in zip((1+side,4+side,7+side),chain,strict=True):
                move = make_quat(orient)
                q[rows,joint] = np.where((move*q[rows,joint]).sum(1,keepdims=True)<0,-move,move)
            results.append(dict(action=event['name'], side=contact['side'],source_s=[a,b],
                original_relative_clearance_m=float(rel[support].min()),
                selected_relative_clearance_m=float(clearance[np.arange(len(t)),indices][support].min())))
    q[1:] *= np.cumprod(np.where((q[1:]*q[:-1]).sum(2)<0,-1.,1.),axis=0)[:,:,None]
    dest = path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q,supported_boot_roll_parent_sha256=_sha256(path),
                             supported_boot_roll_reads_sha256=_sha256(observations)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as archive:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(archive))
    log(out,'filmed_support_boot_roll',parameter_sha256=_sha256(dest),sections=results)
    return dest


def fit(reg,out,path,knees,support,plants,version,*,passes=360,refine=False,check_knees=False,trial=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.float32)

    record,pts,_,cam=calibration(reg)
    fn=ProgrammeMotion(path);p=fn.packet
    t=fn.times;scale=cam.info['metres_per_scene_unit']
    knee=np.zeros((len(t),2));planted=np.zeros_like(knee)
    if trial is None:
        knee_doc,spin_doc,plant_doc=[json.loads(Path(f).read_text(encoding='utf8')) for f in (knees,support,plants)]
        for source in (knee_doc,spin_doc,plant_doc):
            if source['source_sha256']!=record['source']['sha256']:
                raise ValueError('Different film for boot support')
        for row in knee_doc['knee_contacts']:
            a,b=row['range'];s=('left','right').index(row['side'])
            knee[(t>=a-1e-9)&(t<=b+1e-9),s]=1
        for row in spin_doc['spin_holds']:
            a,b=row['range'];s=('left','right').index(row['support'])
            planted[(t>=a)&(t<=b),s]=1
        for jump in plant_doc['jumps']:
            for row in jump['ground']:
                a,b=row['range'];s=('left','right').index(row['side'])
                planted[(t>=a)&(t<=b),s]=1
    else:
        np.testing.assert_array_equal(pts,p['pts'])
        if str(p['camera_sha256'])!=record['camera']['sha256'] or str(p['source_sha256'])!=record['source']['sha256']:
            raise ValueError('Ground trial and programme use different source or camera')
        planted=trial['planted']
    h,bh,_=heights(fn,t,rendered=trial is not None)
    mid=heights(fn,(t[:-1]+t[1:])*.5,rendered=trial is not None)
    threshold=.0048 if refine else .0015
    bad=(h<-threshold)|(bh<-(threshold if refine else .0025))
    if check_knees:
        for s in range(2):
            contact=np.flatnonzero(knee[:,s])
            if len(contact):
                target=materials(p,s,s)
                native=surface(fn(t[contact]),p,target)[:,target[3]:,2].min(1)
                bad[contact,s]|=np.abs(native)>.003
    half=(mid[0]<-(threshold if refine else .0025))|(mid[1]<-(threshold if refine else .003))
    margin=np.zeros_like(h)
    if refine:
        for fraction in (.25,.50,.75):
            middle=mid if fraction==.50 else heights(fn,t[:-1]+fraction*np.diff(t),rendered=trial is not None)
            middle_low=np.minimum(middle[0],middle[1])
            half|=middle_low<-threshold
            chord=(1-fraction)*np.minimum(h[:-1],bh[:-1])+fraction*np.minimum(h[1:],bh[1:])
            sag=(chord-middle_low).clip(0,.018)
            margin[:-1]=np.maximum(margin[:-1],sag)
            margin[1:]=np.maximum(margin[1:],sag)
    bad[1:]|=half;bad[:-1]|=half
    if trial is not None:bad&=trial['allowed'][:,None]
    ids=np.flatnonzero(bad.any(1))
    if not len(ids):
        raise ValueError('No boot ground violations to repair')
    groups=np.split(ids,np.flatnonzero(np.diff(ids)>14)+1)
    blocks=[];index=[];weights=[];basis_index=[];count=0
    affected_by_foot=maximum_filter1d(bad.astype(float),15,axis=0,mode='nearest')
    if trial is not None:affected_by_foot*=trial['allowed'][:,None]
    for g in groups:
        ix=np.arange(max(0,g[0]-6),min(len(pts),g[-1]+7))
        if len(ix)<3:continue
        u=np.arange(len(ix))/1.55
        B=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).tocsr()
        fade=np.ones(len(ix))
        if ix[0]>0:fade*=ease((ix-ix[0])/5)
        if ix[-1]<len(pts)-1:fade*=ease((ix[-1]-ix)/5)
        weights.extend(B.data.reshape(-1,4)*fade[:,None]);basis_index.extend(B.indices.reshape(-1,4)+count)
        count+=B.shape[1];index.extend(ix);blocks.append(len(ix))
    ix=np.asarray(index)
    if np.any(np.diff(ix)<=0):
        raise ValueError('Overlapping ground fit windows')
    n=len(ix)
    packed=fn(t[ix]);j=packed['joints'];R=packed['rotations'];base=quat_matrices(p['local_quaternion'][ix])
    old_j,old_r,local,rest=map(T,(j,R,base,p['rest']))
    geom=np.concatenate((equipment(p)[:,:14],p['mount_local_m']),axis=1)
    hardware=T(geom);origin=j[:,[7,8],None]+np.einsum('nfij,fvj->nfvi',R[:,[7,8]],geom)
    uv,der=cam.with_jacobian(origin.reshape(n,-1,3)/scale,ix)
    deriv=T(der.reshape(n,2,-1,2,3)/scale)
    origin=T(origin)
    floor=T(planted[ix]);knee_w=T(knee[ix]);involved=T(affected_by_foot[ix])
    film_rows=[];same_pair=np.empty(0,int)
    if trial is not None:
        ns,ne=rendered_clearance_points(p);rigid_cloud=T(np.concatenate([ns,ne],axis=1));shell_count=ns.shape[1]
        rowmap=dict(zip(ix,range(n)))
        film_rows=[(rowmap[i],s,v) for i,s,v in trial['film'] if i in rowmap and affected_by_foot[i,s]>0]
        if film_rows:
            fi,fs,ft=zip(*film_rows);fi=list(fi);fs=list(fs)
            film_res=T(uv.reshape(n,2,-1,2)[fi,fs,-2]-np.asarray(ft))
        same_pair=np.flatnonzero((np.diff(ix)==1)&(cam.shot_ids[ix[:-1]]==cam.shot_ids[ix[1:]]))
        log(out,'ground_blocks',variant=version,device=torch.cuda.get_device_name(0),blocks=len(groups),native=n,
            controls=count,named_fit_rows=len(film_rows),surface_vertices=[ns.shape[1],ne.shape[1]],min_parent_m=float(np.minimum(h,bh)[ix].min()))
    slack=T(margin[ix])
    # The knee scrape constrains the posed skin, including the effect of changing hip twist.
    ki=np.flatnonzero(knee[ix].any(1));skin_test=None
    bones=[1,2,4,5,7,8]
    if len(ki):
        m=[]
        for side in range(2):
            shaped,w,directions,head,_=materials(p,side,side)
            m.append((shaped[head:],w[head:],directions[:,3*head:]))
        split=len(m[0][0])
        mat=(np.concatenate([a[0] for a in m]),np.concatenate([a[1] for a in m]),np.concatenate([a[2] for a in m],axis=1))
        skin_test=material_transport(p,mat,bones,base[ki],local[ki],old_j[ki],old_r[ki],rest,T)
    triplet=np.flatnonzero(np.diff(ix[:-1],1)+np.diff(ix[1:],1)==2)
    ib=torch.as_tensor(np.asarray(basis_index),device='cuda',dtype=torch.long);wb=T(np.asarray(weights))
    ctrl=torch.nn.Parameter(torch.zeros((count,2,7),device='cuda'))
    opt=torch.optim.Adam([ctrl],lr=.025)
    y_floor=origin[:,:,-3:,2].amin(2).detach()
    hinge=T([1.,0.,0.])
    if trial is not None:
        gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True);gpu_start.record()
    for it in range(passes):
        angles=(ctrl[ib]*wb[:,:,None,None]).sum(1)*involved[:,:,None]
        pos={};rot={};loc={}
        for s in range(2):
            hip,k,a=1+s,4+s,7+s
            loc[hip]=local[:,hip]@axis_angle_to_matrix(angles[:,s,:3])
            rot[hip]=old_r[:,0]@loc[hip];pos[hip]=old_j[:,hip]
            pos[k]=pos[hip]+rot[hip]@(rest[k]-rest[hip])
            loc[k]=local[:,k]@axis_angle_to_matrix(angles[:,s,3:4]*hinge)
            rot[k]=rot[hip]@loc[k];pos[a]=pos[k]+rot[k]@(rest[a]-rest[k])
            rot[a]=old_r[:,a]@axis_angle_to_matrix(angles[:,s,4:])
            loc[a]=rot[k].transpose(-1,-2)@rot[a]
        ankle=torch.stack([pos[7],pos[8]],1)
        ar=torch.stack([rot[7],rot[8]],1)
        shell=ankle[:,:,None]+(ar[:,:,None]@hardware[...,None])[...,0]
        low=shell[:,:,:14,2].amin(2);rail=shell[:,:,-3:,2].amin(2)
        if trial is not None:
            rz=ankle[:,:,None,2]+torch.einsum('nfj,fvj->nfv',ar[:,:,2],rigid_cloud)
            low=rz[:,:,:shell_count].amin(2);rail=rz[:,:,shell_count:].amin(2)
        diff=shell-origin
        image=(deriv@diff[...,None])[...,0]
        loss=3.5*((slack+.0018-low).clamp_min(0)/.0015).square().mean()
        loss+=3.5*((slack*(1-floor)+.0012-rail).clamp_min(0)/.0015).square().mean()
        loss+=3.5*(floor*(rail/.0016).square()).mean()
        if trial is not None:floor_cost=loss.detach().clone()
        # Outside explicit support, an already near-ice steel may roll onto an edge.
        old_contact=(y_floor.abs()<.012)*(1-knee_w)*(1-floor)
        loss+=.8*(old_contact*((rail-y_floor.clamp_min(0))/.0045).square()).mean()
        if skin_test is not None:
            skin=skin_test({k:v[ki] for k,v in pos.items()},{k:v[ki] for k,v in rot.items()},{k:v[ki] for k,v in loc.items()})
            knee_z=torch.stack((skin[:,:split,2].amin(1),skin[:,split:,2].amin(1)),1)
            loss+=2.5*(knee_w[ki]*(knee_z/.0012).square()).sum()/knee_w[ki].sum().clamp_min(1)
        im=image[:,:,14:17].mean(2)
        loss+=2.5*(torch.sqrt(1+(im/3.8).square().sum(-1))-1).mean()
        loss+=1.6*(torch.sqrt(1+(image[:,:,-3:]/5.).square().sum(-1))-1).mean()
        if trial is not None:
            # Preserve the horizontal sliding path and the absolute photographed middle
            # without forcing a free blade to ice. Opposite endpoints remain free to pitch.
            centre=diff[:,:,-2];du=image[:,:,-2]
            loss+=1.8*(centre[:,:,:2]/.015).square().mean()+1.2*(du/3.8).square().mean()
            loss+=.7*((origin[:,:,-2,2].clamp_min(0)-shell[:,:,-2,2])/.014).square().mean()
            if len(same_pair):loss+=.8*((du[same_pair+1]-du[same_pair])/1.5).square().mean()
            if len(film_rows):
                loss+=1.4*(torch.sqrt(1+((film_res+du[fi,fs])/4.5).square().sum(-1))-1).sum()/n
        loss+=.28*(angles/.22).square().mean()
        knee_delta=torch.stack((pos[4],pos[5]),1)-old_j[:,[4,5]]
        loss+=.32*(knee_delta/.023).square().mean()
        flex=torch.stack([torch.atan2(loc[k][:,2,1],loc[k][:,1,1]) for k in [4,5]],1)
        loss+=2*((-flex-.060).clamp_min(0)/.03).square().mean()
        if len(triplet):
            acc=angles[triplet]+angles[triplet+2]-2*angles[triplet+1]
            loss+=.85*(acc/.018).square().mean()
            accel=diff[triplet]+diff[triplet+2]-2*diff[triplet+1]
            loss+=.45*(accel/.005).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if trial is not None:
            gpu_end.record();gpu_end.synchronize()
            log(out,'ground_step',variant=version,iteration=it,objective=float(loss.detach()),absolute_floor=float(floor_cost.detach()),
                minimum_m=float(torch.minimum(rail,low).min().detach()),step_size=opt.param_groups[0]['lr'],
                device_ms_since_start=gpu_start.elapsed_time(gpu_end),method='Adam, no LM damping or accept/reject')
        if it in [int(passes*x) for x in (.47,.73,.9)]:
            opt.param_groups[0]['lr']*=.50
    if not torch.isfinite(loss):raise ValueError('Invalid boot-ground solve')
    q=p['local_quaternion'].copy()
    for k,val in loc.items():
        change=np.ones(n,bool) if trial is None else affected_by_foot[ix,int(k in (2,5,8))]>0
        q[ix[change],k]=make_quat(val.detach().cpu().numpy())[change]
    sign=np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.);q[1:]*=np.cumprod(sign,axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    evidence={} if trial is None else dict(clearance_evidence_sha256=np.asarray(trial['evidence_hashes']),clearance_geometry='rendered_absolute')
    write_packet(dest,**dict(p,local_quaternion=q,boot_ground_parent_sha256=_sha256(path),**evidence))
    phase=path.with_name(path.stem+'_phase.npz')
    if phase.is_file():
        with np.load(phase) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'rigid_shell_ice_fit',reference=_sha256(path),parameter_sha256=_sha256(dest),native_window_frames=n)
    return dest
