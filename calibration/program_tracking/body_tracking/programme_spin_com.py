"""Reduce unsupported COM and support-runner impulses in source-confirmed spin holds."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix, diags, eye, kron, vstack

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def fit(reg, out, path, events, version):
    doc, pts, _, cam = calibration(reg)
    fn = ProgrammeMotion(path)
    p = fn.packet
    notes = json.loads(events.read_text(encoding='utf8'))
    if str(p['source_sha256']) != notes['source_sha256'] or notes['source_sha256'] != doc['source']['sha256']:
        raise ValueError('Different source for spin mechanics')
    np.testing.assert_array_equal(pts, p['pts'])
    result = p['pelvis_world_m'].copy()
    scale = cam.info['metres_per_scene_unit']
    windows = []
    for hold in notes['spin_holds']:
        a, b = hold['range']
        ids = np.flatnonzero((fn.times >= a) & (fn.times <= b))
        if len(np.unique(cam.shot_ids[ids])) != 1:
            raise ValueError('Split the source hold at the camera cut')
        n = len(ids)
        if n < 9:
            continue
        times = fn.times[ids]
        dt = np.median(np.diff(times))
        state = fn(times)
        com = state['com']
        support = state['skates'][:,int(hold['support']=='right'),4]
        points = np.concatenate((state['joints'],state['skates'].reshape(n,12,3)),1)
        uv, jac = cam.with_jacobian(points/scale,ids)
        ray = com - scale*cam.midpoint['centre'][ids]
        ray /= np.linalg.norm(ray,axis=1,keepdims=True)
        axes = np.stack((ray,np.broadcast_to([0.,0.,1.],ray.shape)),2)
        # Per-exposure bounds keep both steel traces and the entire pose at
        # their observed pixels. Perspective also constrains motion in depth.
        sensitivity = np.linalg.norm(jac @ axes[:,None] / scale,axis=2).max(axis=1)
        gravity = 9.80665
        load_spike = np.pad(np.diff(com[:,2],n=2)/dt**2 < -gravity,(1,1))
        active = maximum_filter1d(load_spike.astype(float),size=11)
        budget = np.array([.48,.34]) + active[:,None]*np.array([.74,.19])
        bounds = np.minimum([.11,.005],budget/np.maximum(sensitivity,.001))
        fade = np.clip(np.minimum(times-a,b-times)/.12,0,1)
        bounds *= (fade**3*(10-15*fade+6*fade**2))[:,None]
        bounds[:2] = bounds[-2:] = 0
        limit = np.maximum(bounds.ravel(),1.e-12)
        row = np.broadcast_to(np.arange(n*3).reshape(n,3,1),axes.shape)
        col = np.broadcast_to(np.arange(n*2).reshape(n,1,2),axes.shape)
        translation = coo_matrix((axes.ravel(),(row.ravel(),col.ravel())),shape=(3*n,2*n)).tocsr()
        d2 = diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)) / dt**2
        accel = kron(d2,eye(3),format='csr') @ translation
        # Retain the slower centripetal component of each photographed turn.
        # Both the mass centre and the planted rocker must benefit from a
        # common motion in the poorly observed camera-depth direction.
        desired = []
        terms = []
        for trajectory, noise in ((com,4.5),(support,6.0)):
            raw = d2 @ trajectory
            desired.append(((gaussian_filter1d(raw,1.8,axis=0,mode='nearest')-raw)/noise).ravel())
            terms.append(accel/noise)
        desired.append(np.zeros(3*n))
        terms.append(translation/.014)
        common = vstack(terms,format='csr')
        target = np.concatenate(desired)
        # Test several native lags. An isolated correction must not move a
        # downward pulse into the immediately preceding or following exposure.
        vertical_ops = []
        vertical_targets = []
        for lag, sigma in ((1,1.5),(2,1.15),(3,.95)):
            diff = diags([1.,-2.,1.],[0,lag,2*lag],shape=(n-2*lag,n))/(lag*dt)**2
            vertical_ops.append(diff @ translation[2::3]/sigma)
            vertical_targets.append((diff @ com[:,2]+gravity)/sigma)
        vertical = vstack(vertical_ops,format='csr')
        raw_z = np.concatenate(vertical_targets)
        below = raw_z < 0
        for _ in range(9):
            matrix = vstack((common,vertical[below]),format='csr')
            y = np.r_[target,-raw_z[below]]
            sol = lsq_linear(matrix,y,bounds=(-limit,limit),tol=1.e-7,lsmr_tol=1.e-7)
            if not sol.success:
                raise RuntimeError(sol.message)
            mask = raw_z + vertical @ sol.x < 0
            if np.array_equal(below,mask):
                break
            below = mask
        shift = (translation @ sol.x).reshape(n,3)
        shifted_uv = cam.project((points+shift[:,None])/scale,ids)
        delta = np.linalg.norm(uv-shifted_uv,axis=-1).max()
        if delta > 1.8:
            raise ValueError('Source projection exceeded the spin correction envelope')
        result[ids] += shift
        def stats(x):
            return dict(min_vertical_m_s2=float(x[:,2].min()),p95_accel_m_s2=float(np.percentile(np.linalg.norm(x,axis=1),95)))
        windows.append(dict(range=hold['range'],support=hold['support'],form=hold['form'],max_projection_shift_px=float(delta),
                            before=stats(d2@com),after=stats(d2@(com+shift))))
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=result,spin_com_source_sha256=_sha256(events)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:
        write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'source_spin_com',path=str(dest),parent=_sha256(path),sha256=_sha256(dest),windows=windows)
    return dest,windows


def refine_load(reg, out, path, events, version, *, trunk_windows=None):
    """Adjust the trunk and common translation where a supported spin falls faster than gravity."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.spatial.transform import Rotation
    from .programme_world_motion import quat_matrices

    doc, clock, _, camera = calibration(reg)
    notes = json.loads(events.read_text(encoding='utf8'))
    fn = ProgrammeMotion(path)
    packet = fn.packet
    np.testing.assert_array_equal(clock, packet['pts'])
    if notes['source_sha256'] != doc['source']['sha256'] or _sha256(events) != str(packet['spin_com_source_sha256']):
        raise ValueError('Spin support intervals belong to different inputs')
    scale = camera.info['metres_per_scene_unit']
    pelvis = packet['pelvis_world_m'].copy()
    quaternions = packet['local_quaternion'].copy()
    mass_ids = packet['mass_ids']
    parents = packet['parents']
    upper = np.zeros(len(parents),bool)
    upper[3] = True
    for i in range(4,len(parents)):
        upper[i] = upper[parents[i]]
    affected = np.r_[upper,np.zeros(12,bool)]
    def tensor(value):
        return torch.as_tensor(value,dtype=torch.float32,device='cuda')

    reviews = []
    holds=notes['spin_holds'] if trunk_windows is None else [dict(range=bounds) for bounds in trunk_windows]
    for hold in holds:
        ids = np.flatnonzero((fn.times>=hold['range'][0]) & (fn.times<=hold['range'][1]))
        if len(ids)<9:
            continue
        if len(np.unique(camera.shot_ids[ids]))!=1:
            raise ValueError('Split the observed spin hold at the camera cut')
        times = fn.times[ids]
        dt = np.median(np.diff(times))
        state = fn(times)
        centre = state['com']
        # A broad pulse and a single sharp native-sample reversal both occur
        # in these holds. Use a larger margin for the shorter difference.
        flagged = np.zeros(len(ids),bool)
        for lag,limit in ((1,-11.0),(2,-10.3),(3,-10.3)):
            if trunk_windows is not None:limit=-9.81
            acceleration = (centre[2*lag:,2]-2*centre[lag:-lag,2]+centre[:-2*lag,2])/(lag*dt)**2
            flagged[lag:-lag] |= acceleration < limit
        bad = np.flatnonzero(flagged)
        if not len(bad):
            continue
        groups = np.split(bad,np.flatnonzero(np.diff(bad)>24)+1)
        for group in groups:
            first, last = max(0,group[0]-12), min(len(ids),group[-1]+13)
            rows = ids[first:last]
            if len(rows)<9:
                continue
            positions = state['joints'][first:last]
            rotations = state['rotations'][first:last]
            boots = state['skates'][first:last].reshape(len(rows),12,3)
            nodes = np.concatenate((positions,boots),axis=1)
            pivot = positions[:,3]
            lever = tensor((nodes-pivot[:,None])*affected[None,:,None])
            mass_points = positions[:,mass_ids]+(rotations[:,mass_ids]@packet['mass_offsets'][:,:,None]).squeeze(-1)
            com_lever = tensor(np.einsum('nsc,s->nc',mass_points-pivot[:,None],
                                         packet['mass_fraction']*upper[mass_ids]))
            uv, jac = camera.with_jacobian(nodes/scale,rows)
            image_jac = tensor(jac/scale)
            base_com = tensor(centre[first:last]-centre[first])
            rays = centre[first:last]-camera.midpoint['centre'][rows]*scale
            ray = tensor(rays/np.linalg.norm(rays,axis=1,keepdims=True))
            edge = np.clip(np.minimum(np.arange(len(rows)),np.arange(len(rows))[::-1])/6,0,1)
            edge = tensor(edge**3*(10-15*edge+6*edge**2))[:,None]
            coeff = torch.nn.Parameter(tensor(np.zeros((len(rows),5))))
            opt = torch.optim.Adam([coeff],lr=.080)
            vertical = tensor([0.,0.,.008])
            def pose():
                x = torch.tanh(coeff)*edge
                translation = ray*x[:,0:1]*.075 + x[:,1:2]*vertical
                if trunk_windows is not None:translation=translation*0
                angle = x[:,2:]*.070
                rot = axis_angle_to_matrix(angle)
                displacement = translation[:,None]+(rot[:,None]@lever[:,:,:,None]).squeeze(-1)-lever
                com = base_com+translation+(rot@com_lever[:,:,None]).squeeze(-1)-com_lever
                return translation,angle,displacement,com
            for iteration in range(240):
                tr,angle,move,com = pose()
                image = (image_jac@move[:,:,:,None]).squeeze(-1)
                body_px = image[:,:55].norm(dim=-1)
                steel_px = image[:,55:].norm(dim=-1)
                loss = (body_px/2.5).square().mean()+(steel_px/1.25).square().mean()
                loss += 2*(torch.relu(body_px-3.5).square().mean()+torch.relu(steel_px-2.0).square().mean())
                loss += .6*(torch.relu(body_px-4.5).amax().square()+torch.relu(steel_px-2.6).amax().square())
                loss += .3*torch.diff(image,dim=0).square().mean()+.35*(angle/.04).square().mean()
                loss += .33*(torch.diff(move,n=2,dim=0)/.0035).square().mean()
                loss += .45*(torch.diff(tr,dim=0)/.006).square().mean()+.2*(tr/.035).square().mean()
                for lag in (1,2,3,4):
                    acc=(com[2*lag:,2]-2*com[lag:-lag,2]+com[:-2*lag,2])/(lag*dt)**2
                    violation=torch.relu(-9.55-acc)
                    penalty=violation.square().mean()+.14*violation.square().amax()
                    loss += penalty if trunk_windows is None else 5*penalty
                opt.zero_grad();loss.backward();opt.step()
                if iteration in (140,200):
                    opt.param_groups[0]['lr'] *= .35
            tr,angle,move,com = [x.detach().cpu().numpy() for x in pose()]
            delta_uv = np.linalg.norm(camera.project((nodes+move)/scale,rows)-uv,axis=-1)
            def minimum_acceleration(z):
                return min(float(((z[2*k:]-2*z[k:-k]+z[:-2*k])/(k*dt)**2).min()) for k in (1,2,3))
            old_min = minimum_acceleration(centre[first:last,2])
            new_min = minimum_acceleration(com[:,2])
            if (delta_uv[:,:55].max()>6 or delta_uv[:,55:].max()>3.6
                    or new_min<=old_min):
                continue
            pelvis[rows] += tr
            rel = quat_matrices(quaternions[rows,3])
            parent_R = rotations[:,parents[3]]
            local = parent_R.transpose(0,2,1) @ Rotation.from_rotvec(angle).as_matrix() @ parent_R @ rel
            quat = Rotation.from_matrix(local).as_quat()
            quat *= np.where((quat*quaternions[rows,3]).sum(1,keepdims=True)<0,-1.,1.)
            quaternions[rows,3] = quat
            reviews.append(dict(source_range=fn.times[rows[[0,-1]]].tolist(),
                                minimum_before=old_min,minimum_after=new_min,
                                body_px=float(delta_uv[:,:55].max()),skate_px=float(delta_uv[:,55:].max())))
    dest = path.parent/(version+'.npz')
    write_packet(dest,**dict(packet,pelvis_world_m=pelvis,local_quaternion=quaternions))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:
        write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    stage='source_supported_spin_load' if trunk_windows is None else 'whole_motion_trunk_load'
    log(out,stage,parent=_sha256(path),sha256=_sha256(dest),windows=reviews)
    return dest,reviews


def refine_between_exposures(reg, out, path, events, version):
    """Resolve short downward COM pulses in the exported Hermite function."""
    from scipy.interpolate import CubicHermiteSpline
    from scipy.sparse import csr_matrix

    doc, clock, _, cam=calibration(reg)
    fn=ProgrammeMotion(path)
    packet=fn.packet
    np.testing.assert_array_equal(clock,packet['pts'])
    notes=json.loads(events.read_text(encoding='utf8'))
    if notes['source_sha256']!=doc['source']['sha256'] or str(packet['spin_com_source_sha256'])!=_sha256(events):
        raise ValueError('Continuous spin review uses different source holds')
    root=packet['pelvis_world_m'].copy()
    scale=cam.info['metres_per_scene_unit']
    windows=[]
    for hold in notes['spin_holds']:
        a,b=hold['range']
        rows=np.flatnonzero((fn.times>=a)&(fn.times<=b))
        times=fn.times[rows];n=len(times)
        if n<9:
            continue
        if len(np.unique(cam.shot_ids[rows]))!=1:
            raise ValueError('Split the source spin at the camera cut')
        dt=np.median(np.diff(times))/4
        dense=times[0]+np.arange((n-1)*4+1)*dt
        z=fn(dense)['com'][:,2]
        # Translating the whole pose moves its mass centre by exactly the
        # same amount. Use the exported root spline's linear basis, with
        # zero edge knots and zero edge derivatives at either join.
        basis=np.eye(n)[:,2:-2]
        spline=CubicHermiteSpline(times,basis,np.gradient(basis,times,axis=0,edge_order=2))
        B=spline(dense)
        ops=[];rhs=[]
        for k,sigma in ((2,2.),(3,1.4),(4,.85),(8,.85),(12,.85)):
            diff=(B[k*2:]-2*B[k:-k]+B[:-k*2])/(k*dt)**2
            acc=(z[k*2:]-2*z[k:-k]+z[:-k*2])/(k*dt)**2
            ops.append(csr_matrix(diff/sigma));rhs.append((acc+9.68)/sigma)
        mat=vstack(ops,format='csr');raw=np.concatenate(rhs)
        if np.min(raw)>=0:
            continue
        st=fn(times);nodes=np.concatenate((st['joints'],st['skates'].reshape(n,12,3)),1)
        _,jac=cam.with_jacobian(nodes/scale,rows)
        sensitivity=np.linalg.norm(jac[:,:,:,2]/scale,axis=-1).max(1)[2:-2]
        bounds=np.minimum(.004, .83/sensitivity.clip(.01))
        # Penalise the displacement and its temporal variation directly in
        # the current camera, while retaining the slow support-foot motion.
        reg_xy=diags(sensitivity,format='csr')
        reg_d2=diags([1.,-2.,1.],[0,1,2],shape=(n-6,n-4),format='csr')/.0018
        regular=vstack((reg_xy,reg_d2),format='csr')
        mask=raw<0
        for _ in range(12):
            design=vstack((regular,mat[mask]),format='csr')
            target=np.r_[np.zeros(regular.shape[0]),-raw[mask]]
            sol=lsq_linear(design,target,bounds=(-bounds,bounds),tol=1.e-7,lsmr_tol=1.e-7)
            if not sol.success:
                raise RuntimeError(sol.message)
            residual=raw+mat@sol.x
            updated=residual<0
            if np.array_equal(updated,mask):
                break
            mask=updated
        if np.square(np.minimum(residual,0)).sum()>=np.square(np.minimum(raw,0)).sum():
            continue
        shift=basis@sol.x
        root[rows,2]+=shift
        windows.append(dict(range=hold['range'],maximum_root_change_m=float(np.abs(shift).max()),
                            maximum_native_image_shift_px=float(np.max(np.abs(sol.x)*sensitivity))))
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(packet,pelvis_world_m=root))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:
        write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'continuous_supported_spin_load',parent=_sha256(path),sha256=_sha256(dest),windows=windows)
    return dest,windows


def preserve_support_com_height(out,path,reference,window,version):
    """Transfer the reference COM height, knot velocity and midpoint height after a pose refit."""
    fn=ProgrammeMotion(path);parent=ProgrammeMotion(reference);p=fn.packet
    np.testing.assert_array_equal(p['pts'],parent.packet['pts'])
    if str(p['source_sha256'])!=str(parent.packet['source_sha256']):raise ValueError('Different COM source')
    rows=np.flatnonzero((fn.times>=window[0])&(fn.times<=window[1]))
    t=fn.times[rows];root=p['pelvis_world_m'].copy()
    def height(curve,clock):return curve(clock)['com'][:,2]
    def speed(curve):
        state,v,omega,_=curve.velocities(t);mass=p['mass_ids']
        arm=(state['rotations'][:,mass]@p['mass_offsets'][:,:,None]).squeeze(-1)
        return (v[:,mass,2]+np.cross(omega[:,mass],arm)[:,:,2])@p['mass_fraction']
    root[rows,2]+=height(parent,t)-height(fn,t)
    updated=dict(p,pelvis_world_m=root);staged=ProgrammeMotion(updated)
    tangent=p['pelvis_velocity_offset_m_s'].copy();tangent[rows,2]+=speed(parent)-speed(staged)
    updated['pelvis_velocity_offset_m_s']=tangent;staged=ProgrammeMotion(updated)
    mid=p['pelvis_midpoint_offset_m'].copy();half=(t[1:]+t[:-1])*.5
    mid[rows[:-1],2]+=height(parent,half)-height(staged,half)
    updated['pelvis_midpoint_offset_m']=mid;dest=path.with_name(version+'.npz')
    write_packet(dest,**updated)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'preserve_supported_com_height',path=str(dest),source=_sha256(path),reference=_sha256(reference),window=window)
    return dest


def refine_contact_tangents(reg,out,path,events,version,*,max_image_shift_px=.72):
    """Fit root positions and tangents jointly against supported, rotating COM dynamics."""
    from scipy.interpolate import CubicHermiteSpline
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix,hstack
    if not np.isfinite(max_image_shift_px) or max_image_shift_px<=0:
        raise ValueError('The source-image displacement bound must be positive and finite')
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    notes=json.loads(events.read_text(encoding='utf8'))
    if str(p['source_sha256'])!=notes['source_sha256'] or notes['source_sha256']!=doc['source']['sha256']:
        raise ValueError('Different source for supported COM')
    np.testing.assert_array_equal(pts,p['pts'])
    holds=np.asarray([v['range'] for v in notes['spin_holds']])
    active=np.any((fn.times[:,None]>=holds[:,0]-.105)&(fn.times[:,None]<=holds[:,1]+.105),axis=1)
    ids=np.flatnonzero(active);runs=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
    root=p['pelvis_world_m'].copy();tangent=p.get('pelvis_velocity_offset_m_s',np.zeros_like(root)).copy()
    middle=p.get('pelvis_midpoint_offset_m',np.zeros_like(root[1:])).copy()
    scale=cam.info['metres_per_scene_unit'];logs=[]
    for rows in runs:
        if len(np.unique(cam.shot_ids[rows]))!=1:raise ValueError('Support margins cross a camera cut')
        t=fn.times[rows];dt=np.median(np.diff(t));n=len(t)
        # Include both one-sided knot limits, since acceleration need not be
        # continuous on a C1 parameterisation. All other checks are subframes.
        fractions=np.r_[1.e-6,np.arange(1,32)/32,1.-1.e-6]
        dense=(t[:-1,None]+np.diff(t)[:,None]*fractions).ravel()
        az=np.concatenate([fn.com_acceleration(a)[:,2] for a in np.array_split(dense,int(np.ceil(len(dense)/256)))])
        inside=np.any((dense[:,None]>=holds[:,0])&(dense[:,None]<=holds[:,1]),axis=1)
        wanted=np.where(inside,-9.74,np.minimum(-9.74,az))
        if np.min(az-wanted)>-.02:continue
        I=np.eye(n)[:,2:-2];zero=np.zeros_like(I)
        spl=CubicHermiteSpline(t,np.hstack((I,zero)),np.hstack((np.gradient(I,t,axis=0),I/dt)))
        parent=np.repeat(np.arange(n-1),len(fractions));u=np.tile(fractions,n-1)
        def bumps(values):
            return csr_matrix((values,(np.arange(len(dense)),parent)),shape=(len(dense),n-1))
        B=hstack((csr_matrix(spl(dense)),bumps(16*(u*(1-u))**2)),format='csr')
        A=hstack((csr_matrix(spl(dense,2)),bumps(32*(1-6*u+6*u*u)/np.diff(t)[parent]**2)),format='csr')
        m=A.shape[1]
        state=fn(t);nodes=np.concatenate((state['joints'],state['skates'].reshape(n,12,3)),1)
        _,jac=cam.with_jacobian(nodes/scale,rows)
        sensitivity=np.linalg.norm(jac[:,:,:,2]/scale,axis=-1).max(1)
        limit=max_image_shift_px/np.maximum(1.,np.interp(dense,t,sensitivity))
        # x uses metres for both position and dt-scaled velocity. Epigraphs
        # bound the worst downward residual and minimise absolute edits.
        def constraints(mat,slack=0,absolute=None):
            return hstack((mat,csr_matrix((mat.shape[0],m)) if absolute is None else absolute,
                           csr_matrix(np.full((mat.shape[0],1),float(slack)))),format='csr')
        M=vstack((constraints(-A,-1),constraints(A),constraints(B),constraints(-B),
                  constraints(eye(m),absolute=-eye(m)),constraints(-eye(m),absolute=-eye(m))),format='csr')
        rhs=np.r_[az-wanted,np.maximum(az,14.)-az+5.,limit,limit,np.zeros(2*m)]
        bounds=np.r_[np.tile(max_image_shift_px/sensitivity[2:-2].clip(1.),2),
                     (.25*max_image_shift_px)/np.maximum(sensitivity[1:],sensitivity[:-1]).clip(1.)]
        ub=[(-b,b) for b in bounds]+[(0,None)]*m+[(0,None)]
        objective=np.r_[np.zeros(m),.04/(bounds*m),1.]
        sol=linprog(objective,A_ub=M,b_ub=rhs,bounds=ub,method='highs')
        if not sol.success:raise RuntimeError(sol.message)
        x=sol.x[:m];k=n-4;root[rows[2:-2],2]+=x[:k];tangent[rows[2:-2],2]+=x[k:2*k]/dt
        middle[rows[:-1],2]+=x[2*k:]
        logs.append(dict(source_s=[float(t[0]),float(t[-1])],min_before=float(az[inside].min()),
                         min_after=float((az+A@x)[inside].min()),max_image_shift_px=float((abs(B@x)*np.interp(dense,t,sensitivity)).max())))
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,pelvis_velocity_offset_m_s=tangent,pelvis_midpoint_offset_m=middle,
                             support_tangent_events_sha256=_sha256(events)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as zz:write_packet(dest.with_name(version+'_phase.npz'),**dict(zz))
    log(out,'continuous_support_acceleration',reference=_sha256(path),parameter_sha256=_sha256(dest),windows=logs)
    return dest,logs


def review(reg, reference, candidate, events):
    from .programme_world_player import dump

    notes = json.loads(events.read_text(encoding='utf8'))
    doc, clock, _, _ = calibration(reg)
    old, new = ProgrammeMotion(reference), ProgrammeMotion(candidate)
    for fn in (old,new):
        np.testing.assert_array_equal(clock,fn.packet['pts'])
        if str(fn.packet['source_sha256']) != notes['source_sha256'] or doc['source']['sha256'] != notes['source_sha256']:
            raise ValueError('Spin review uses different source footage')
    if str(new.packet['spin_com_source_sha256']) != _sha256(events):
        raise ValueError('Spin review uses different action labels')
    def read_projection(packet):
        samples = []
        stamps = []
        for shot in sorted(packet.with_suffix('').glob('s??.npz')):
            with np.load(shot) as z:
                stamps.extend(z['pts'])
                samples.append(np.concatenate((z['joint55_uv'],z['skate6_uv'].reshape(-1,12,2)),1))
        np.testing.assert_array_equal(stamps,clock)
        return np.concatenate(samples)
    delta = np.linalg.norm(read_projection(reference)-read_projection(candidate),axis=-1)
    rows = []
    for h in notes['spin_holds']:
        a,b=h['range']
        ix=(new.times>=a)&(new.times<=b)
        times = new.times[ix]
        r = dict(h,exposures=int(ix.sum()),body_image_change_px=float(delta[ix,:55].max()),
                 skate_image_change_px=float(delta[ix,55:].max()))
        for name,fn in [('before',old),('after',new)]:
            centers=fn(times)['com']
            metrics={}
            for lag in (1,2,3):
                dt=lag*np.median(np.diff(times))
                acc=(centers[2*lag:]-2*centers[lag:-lag]+centers[:-2*lag])/dt**2
                z=acc[:,2]
                metrics[f'{round(dt*1000)}ms_half_span']=dict(
                    min_vertical_m_s2=float(z.min()),p95_total_acceleration_m_s2=float(np.percentile(np.linalg.norm(acc,axis=1),95)),
                    count_below_minus_g=int((z < -9.80665).sum()),source_s_at_min=float(times[lag+int(z.argmin())]))
            r[name]=metrics
        # Sample the continuous function between source exposures as well.
        # Keep the 40/80/120 ms measurement spans and label the interpolated
        # times separately from native exposure counts.
        sample_dt=np.median(np.diff(times))/4
        dense_times=times[0]+sample_dt*np.arange(4*(len(times)-1)+1)
        dense_z=new(dense_times)['com'][:,2]
        r['continuous_model_vertical_acceleration']={}
        if 'support_tangent_events_sha256' in new.packet:
            if str(new.packet['support_tangent_events_sha256'])!=_sha256(events):raise ValueError('Different support times for tangent review')
            # Staggered 1 ms sample grid plus both sides of each native knot.
            fractions=np.r_[1.e-7,(np.arange(20)+.5)/20,1.-1.e-7]
            samples=(times[:-1,None]+np.diff(times)[:,None]*fractions).ravel()
            acc=np.concatenate([new.com_acceleration(chunk)[:,2] for chunk in np.array_split(samples,int(np.ceil(len(samples)/256)))])
            r['analytic_vertical_acceleration']=dict(samples=len(samples),min_m_s2=float(acc.min()),
                                                     source_s_at_min=float(samples[acc.argmin()]))
        for k in (4,8,12):
            dt=k*sample_dt
            acc=(dense_z[2*k:]-2*dense_z[k:-k]+dense_z[:-2*k])/dt**2
            r['continuous_model_vertical_acceleration'][f'{round(dt*1000)}ms_half_span']=dict(
                samples=len(acc),sample_interval_s=float(sample_dt),min_vertical_m_s2=float(acc.min()),
                source_s_at_min=float(dense_times[k+int(acc.argmin())]))
        rows.append(r)
    result=dict(source_sha256=notes['source_sha256'],parameter_sha256=_sha256(candidate),
                reference_sha256=_sha256(reference),events_sha256=_sha256(events),holds=rows)
    dump(candidate.with_suffix('')/'spin_com_review.json',result)
    return result
