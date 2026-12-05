"""Resolve a folded arm or skate against the photographed pose using its cached skin surfaces."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_held_pose import place_chain, unit
from .programme_mass_height import synchronize_native_root
from .programme_seed import write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices


def surface_gaps(points, triangles):
    """Nearest oriented skin patches, restricted to real triangles of the other limb."""
    centres = triangles.mean(1)
    normals = unit(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]))
    tree = cKDTree(centres)
    distances, indices = tree.query(points.reshape(-1, 3), k=1)
    offsets = points.reshape(-1, 3)-centres[indices]
    signed = np.einsum('ij,ij->i', offsets, normals[indices])
    # A limb section is open at the joint. Only its near surface provides
    # a local half-space, distant points on the other side of a seam do not.
    return np.where(distances < .145, signed, distances).reshape(points.shape[:-1])


def smooth_path(raw_cost, angles):
    transition = (np.linalg.norm(angles[:,None]-angles[None], axis=2)/.23)**2
    value = raw_cost[0].copy()
    previous = []
    for frame_cost in raw_cost[1:]:
        total = value[:, None]+transition
        ids = np.argmin(total, axis=0)
        previous.append(ids)
        value = frame_cost+total[ids, np.arange(len(angles))]
    path = [int(np.argmin(value))]
    for ids in reversed(previous):
        path.append(int(ids[path[-1]]))
    return gaussian_filter1d(angles[path[::-1]], 1.1, axis=0, mode='constant')


def clear_folds(reg, path, destination, window):
    model = ProgrammeMotion(path)
    p = model.packet
    _, pts, _, camera = calibration(reg)
    np.testing.assert_array_equal(pts, p['pts'])
    det = path.with_suffix('')
    cat = ResultCatalog(reg.parents[4], config=det/'player/viewer3d.json')
    variant = cat.variants[0]
    cache = CachedSequence.from_variant(cat, variant)
    digest = _sha256(path)
    with np.load(det/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=digest or variant['parameter_sha256']!=digest:
            raise ValueError('Surface and motion parameters differ')
        frames, parts, gap = z['frames'], z['part'], z['gap']
    with np.load(SMPLX_MODEL) as z:
        tri = z['f'].astype(int)
        segment = skin_assignment(SimpleNamespace(weights=z['weights']))
    labels = np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[segment]
    group = np.argmax(np.eye(10, dtype=np.int8)[labels[tri]].sum(1), axis=1)
    q = p['local_quaternion'].copy()
    native = (model.times[frames]>=window[0]) & (model.times[frames]<=window[1])
    for mover, obstacle in ((7,2),(7,6),(12,1)):
        use = (parts==mover).any(1) & (parts==obstacle).any(1) & (gap<-.024) & native
        bad = np.unique(frames[use])
        for run in np.split(bad,np.flatnonzero(np.diff(bad)>14)+1):
            if not len(run):
                continue
            rows = np.arange(max(run[0]-11,np.searchsorted(model.times,window[0])),min(run[-1]+12,np.searchsorted(model.times,window[1],side='right')))
            state = model(model.times[rows])
            joint, rot = state['joints'],state['rotations']
            local = quat_matrices(q[rows])
            centre = camera.camera_centres(rows)*camera.info['metres_per_scene_unit']
            if mover==7 and obstacle==2:
                local = route_elbow_past_thigh(p, joint, rot, local, centre)
                for bone in (17,19,21):
                    edit=Rotation.from_matrix(local[:,bone]).as_quat()
                    q[rows,bone]=edit*np.where((edit*q[rows,bone]).sum(1)<0,-1.,1.)[:,None]
                continue
            if mover==7:
                angles = np.linspace(-1.65,1.65,57)[:,None]
                axis = unit(joint[:,21]-joint[:,17])
                raw_points = np.unique(tri[group==7])[::4]
            else:
                a,b = np.meshgrid(np.arange(-48,49,8),np.arange(-40,41,8))
                angles = np.radians(np.column_stack((a.ravel(),b.ravel(),np.zeros(a.size))))
            costs=[]
            for n,frame in enumerate(rows):
                skin=np.asarray(cache.vertices[frame],float)
                if mover==7:
                    points=skin[raw_points]
                    # Shoulder seam near the torso is deliberately excluded.
                    points=points[np.linalg.norm(points-joint[n,17],axis=1)>.11]
                    rel=Rotation.from_rotvec(angles*axis[n]).as_matrix()
                    pivot=joint[n,17]
                else:
                    points=cache.state['gear'][frame,0]
                    rel=rot[n,7]@Rotation.from_rotvec(angles).as_matrix()@rot[n,7].T
                    pivot=joint[n,7]
                trial=pivot+np.einsum('aij,pj->api',rel,points-pivot)
                gaps=surface_gaps(trial,skin[tri[group==obstacle]])
                worst=np.maximum(0,.010-gaps.min(1))
                ray=unit(pivot-centre[n])
                move=trial-points
                img=np.linalg.norm(move-np.einsum('api,i->ap',move,ray)[:,:,None]*ray,axis=2).mean(1)
                cost=(worst/.006)**2 + (img/.040)**2 + .4*(angles**2).sum(1)
                if n<3 or n>=len(rows)-3:
                    cost+=200*(angles**2).sum(1)
                costs.append(cost)
            offsets=smooth_path(np.stack(costs),angles)
            if mover==7:
                # A common swivel about the shoulder-to-wrist line preserves
                # the hand centre. Counter-rotate the wrist to preserve grip.
                relative=Rotation.from_rotvec(offsets*axis).as_matrix()
                local[:,17]=rot[:,p['parents'][17]].swapaxes(-1,-2)@relative@rot[:,17]
                local[:,21]=(relative@rot[:,19]).swapaxes(-1,-2)@rot[:,21]
                bones=(17,21)
            else:
                local[:,7]=local[:,7]@Rotation.from_rotvec(offsets).as_matrix()
                bones=(7,)
            for bone in bones:
                edit=Rotation.from_matrix(local[:,bone]).as_quat()
                q[rows,bone]=edit*np.where((edit*q[rows,bone]).sum(1)<0,-1.,1.)[:,None]
    p['local_quaternion']=q
    original=p['pelvis_world_m'].copy()
    tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p)
    outside=(model.times<window[0]) | (model.times>window[1])
    p['pelvis_world_m'][outside]=original[outside]
    p['pelvis_velocity_offset_m_s'][outside]=tangent[outside]
    p['folded_limb_clearance_sha256']=digest
    write_packet(destination,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(destination.with_name(destination.stem+'_phase.npz'),**dict(phase))

def route_elbow_past_thigh(packet, joint, rot, local, cameras):
    """Preserve the pictured wrist while choosing an elbow route around the supporting thigh."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares
    n=len(joint)
    shoulder,elbow,wrist=joint[:,17],joint[:,19],joint[:,21]
    ray=unit(wrist-cameras)
    l1=np.linalg.norm(packet['rest'][17]-packet['rest'][19])
    l2=np.linalg.norm(packet['rest'][19]-packet['rest'][21])
    # Slowly varying depth and swivel avoid switching side on a single
    # exposure when the elbow and thigh overlap in the camera image.
    knots=np.unique(np.r_[0,np.arange(2,n-2,2),n-1])
    basis=CubicSpline(knots,np.eye(len(knots)),bc_type='clamped')(np.arange(n))[:,1:-1]
    nctrl=basis.shape[1]
    def evaluate(x):
        angle,depth=(basis@x.reshape(2,nctrl).T).T
        hand=wrist+ray*depth[:,None]
        towards=unit(hand-shoulder)
        length=np.linalg.norm(hand-shoulder,axis=1).clip(abs(l1-l2)+1.e-6,l1+l2-1.e-6)
        forward=(l1*l1-l2*l2+length**2)/(2*length)
        height=np.sqrt(np.maximum(0,l1*l1-forward**2))
        perp=unit(elbow-shoulder-towards*np.sum((elbow-shoulder)*towards,axis=1)[:,None])
        arm=shoulder+towards*forward[:,None]+height[:,None]*(np.cos(angle)[:,None]*perp+
                      np.sin(angle)[:,None]*np.cross(towards,perp))
        return arm,hand,angle,depth
    sample=np.linspace(.08,1,13)[None,:,None]
    def objective(x):
        arm,hand,angle,depth=evaluate(x)
        upper=shoulder[:,None]+sample*(arm-shoulder)[:,None]
        lower=arm[:,None]+sample*(hand-arm)[:,None]
        points=np.concatenate((upper,lower),1)
        radii=np.r_[np.linspace(.058,.045,13),np.linspace(.050,.032,13)]
        misses=[]
        for a,b,r0,r1 in [(2,5,.108,.064),(5,8,.065,.044)]:
            direction=joint[:,b]-joint[:,a]
            d=points-joint[:,a,None]
            along=np.clip(np.einsum('nki,ni->nk',d,direction)/np.sum(direction**2,axis=1)[:,None],0,1)
            near=joint[:,a,None]+direction[:,None]*along[:,:,None]
            gap=np.linalg.norm(points-near,axis=-1)-radii[None]-(r0+(r1-r0)*along)
            misses.append(np.maximum(0,.012-gap)/.004)
        change=arm-elbow
        across=change-ray*np.sum(change*ray,axis=1)[:,None]
        return np.concatenate([r.ravel() for r in (*misses,across/.045,angle/.80,depth/.055,
            np.diff(angle,2)/.055,np.diff(depth,2)/.004,np.diff(angle)/.27,np.diff(depth)/.027)])
    # Test both depth branches when the limb begins inside the thigh.
    best=None
    for sign in (-1.,1.):
        initial=np.r_[np.full(nctrl,.50*sign),np.full(nctrl,.035*sign)]
        solved=least_squares(objective,initial,bounds=(np.r_[np.full(nctrl,-2.2),np.full(nctrl,-.17)],
                             np.r_[np.full(nctrl,2.2),np.full(nctrl,.17)]),max_nfev=65)
        if best is None or solved.cost<best.cost:
            best=solved
    arm,hand,_,_=evaluate(best.x)
    place_chain(packet,joint[:,0],local,(17,19,21),hand,rot[:,21],arm)
    return local


def continuous_arm_route(reg, path, guide, dest, window):
    """Refit the elbow and wrist together through a fold with a continuous angular trajectory."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_held_pose import ease

    def T(value):
        return torch.as_tensor(value,dtype=torch.float32,device='cuda')
    def mv(matrix,vector):
        return (matrix@vector[...,None])[...,0]
    model=ProgrammeMotion(path)
    prior=ProgrammeMotion(guide)
    p=model.packet
    ids=np.flatnonzero((model.times>=window[0])&(model.times<=window[1]))
    t=model.times[ids]
    state=model(t)
    j=state['joints']
    reference=prior(t)
    selected=[17,19,21]
    source=reference['joints'][:,[19,21]]
    _,_,_,camera=calibration(reg)
    scale=camera.info['metres_per_scene_unit']
    _,jac=camera.with_jacobian(source/scale,ids)
    J=T(jac/scale)
    goal=T(source-j[:,0,None])
    gr=T(reference['rotations'][:,21])
    base=T(quat_matrices(prior.packet['local_quaternion'][ids][:,selected]))
    shape=p['rest']
    shoulder=T(j[:,17]-j[:,0])
    parent=T(state['rotations'][:,p['parents'][17]])
    d1=T(shape[19]-shape[17]);d2=T(shape[21]-shape[19])
    limb=T(j-j[:,0,None])
    time_gain=ease((t-t[0])/.18)*ease((t[-1]-t)/.18)
    gain=T(time_gain[:,None,None])
    dist=(t[:,None]-t[None,:])/.034
    mixing=np.exp(-.5*dist**2)
    B=T(mixing/mixing.sum(1,keepdims=True))
    delta=torch.nn.Parameter(torch.zeros((len(t),9),device='cuda'))
    opt=torch.optim.Adam([delta],lr=.023)
    fraction=T(np.linspace(.05,1,16))[None,:,None]
    radius=T(np.r_[np.linspace(.06,.049,16),np.linspace(.054,.037,16)])
    points=reference['joints'][:,40:55]-source[:,1,None]
    pads=T(np.einsum('nij,nkj->nki',reference['rotations'][:,21].transpose(0,2,1),points)[:,[2,5,8,11,14]])
    rail=T(state['skates'][:,0,3:]-j[:,0,None])
    grip_weight=T(ease((t-78.72)/.20))
    def compute():
        change=(B@delta).reshape(-1,3,3)*gain
        local=base@axis_angle_to_matrix(change)
        upper=parent@local[:,0]
        lower=upper@local[:,1]
        hand=lower@local[:,2]
        e=shoulder+mv(upper,d1)
        w=e+mv(lower,d2)
        return local,e,w,hand,change
    for it in range(1050):
        local,e,w,hand,change=compute()
        projected=mv(J,torch.stack((e,w),1)-goal)
        photo=(projected[:,0]/13.).square().mean()+2.*(projected[:,1]/7.).square().mean()
        movement=(((w-goal[:,1])/.096).square().mean()+
                  ((hand-gr)/.47).square().mean()+.4*(change/.65).square().mean())
        arm=torch.cat((shoulder[:,None]+fraction*(e-shoulder)[:,None],e[:,None]+fraction*(w-e)[:,None]),1)
        coll=[]
        for a,b,r0,r1 in [(2,5,.108,.065),(5,8,.065,.045)]:
            direction=limb[:,b]-limb[:,a]
            d=arm-limb[:,a,None]
            along=((d*direction[:,None]).sum(-1)/direction.square().sum(-1)[:,None]).clamp(0,1)
            near=limb[:,a,None]+along[:,:,None]*direction[:,None]
            gap=(arm-near).norm(dim=-1)-(r0+(r1-r0)*along)-radius[None]
            coll.append(torch.relu(.011-gap)*gain[:,0,0,None])
        miss=torch.cat(coll,1)
        clearance=(miss/.005).square().mean()+.7*(torch.topk(miss.flatten(),24).values/.007).square().mean()
        fingers=w[:,None]+mv(hand[:,None],pads)
        seg=rail[:,1:]-rail[:,:-1]
        v=fingers[:,:,None]-rail[:,None,:-1]
        frac=((v*seg[:,None]).sum(-1)/seg.square().sum(-1)[:,None]).clamp(0,1)
        distance=(v-frac[:,:,:,None]*seg[:,None]).norm(dim=-1).amin((1,2))
        grasp=((torch.relu(distance-.018)/.021).square()*grip_weight).mean()
        step=local[:-1].transpose(-1,-2)@local[1:]
        dd=(step[1:]-step[:-1]).square().sum((-1,-2)).clamp_min(1.e-12).sqrt()
        smooth=(dd/.075).square().mean()+.75*(torch.topk(dd.flatten(),5).values/.13).square().mean()
        angle=(step-torch.eye(3,device='cuda')).square().sum((-1,-2)).clamp_min(1.e-12).sqrt()
        smooth+=((torch.relu(angle-.60)/.11)**2).mean()
        loss=clearance+photo+movement+smooth+.8*grasp
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (700,930):opt.param_groups[0]['lr']*=.4
    local=compute()[0].detach().cpu().numpy()
    qq=p['local_quaternion'].copy()
    edit=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(len(ids),3,4)
    before=qq[np.ix_(ids,selected)]
    qq[np.ix_(ids,selected)]=edit*np.where((before*edit).sum(2)<0,-1.,1.)[:,:,None]
    p['local_quaternion']=qq
    original=p['pelvis_world_m'].copy();tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p)
    outside=np.ones(len(model.times),bool);outside[ids]=False
    p['pelvis_world_m'][outside]=original[outside]
    p['pelvis_velocity_offset_m_s'][outside]=tangent[outside]
    p['continuous_elbow_source_sha256']=_sha256(guide)
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(phase))

