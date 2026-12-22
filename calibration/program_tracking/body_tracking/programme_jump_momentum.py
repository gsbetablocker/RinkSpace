"""Conserve the full rigid-segment angular momentum over photographed flight intervals."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease
from .programme_mass_height import synchronize_native_root
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_flight import angular_variation
from .programme_world_motion import ProgrammeMotion,quat_matrices
from .programme_world_player import equipment


def refine(reg,out,path,dest,iterations=420,*,flight_reads=None,jump_names=None,extra=None,skate_reads=None,arm_reads=None,leg_outline=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_quaternion,quaternion_to_matrix
    def T(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def I(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.long)
    def mv(a,b):
        return (a@b[...,None])[...,0]
    def cross(a,b):
        return torch.cross(a,b,dim=-1)
    m=ProgrammeMotion(path);p=dict(m.packet);q_new=p['local_quaternion'].copy()
    source,pts,_,camera=calibration(reg);assert str(p['source_sha256'])==source['source']['sha256']
    folded=None
    if arm_reads is not None:
        from .programme_jump_arms import readings,photographic_loss,anterior_clearance,seed_wrists,revolving_body,filmed_leg_outline,seed_airborne_legs
        folded=readings(arm_reads,p,camera)
        original_motion=m
        if 'jump_fold_reads_sha256' not in p:
            p=seed_wrists(p,folded[0]);m=ProgrammeMotion(p);q_new=p['local_quaternion'].copy()
    skate_marks=[]
    if skate_reads is not None:
        photo=json.loads(skate_reads.read_text(encoding='utf8'))
        if photo['source_sha256']!=source['source']['sha256']:
            raise ValueError('Skate observations belong to another film')
        np.testing.assert_array_equal(photo['time_base'],p['time_base'])
        for group in photo['regions']:
            for row in group['rows']:
                if row['role']!='fit':continue
                i=np.searchsorted(pts,row['pts'])
                if i==len(pts) or pts[i]!=row['pts'] or camera.shot_ids[i]!=group['shot']:
                    raise ValueError('Skate observation is outside its filmed shot')
                side,kind=row['material'].split('_',1)
                if side not in ('left','right') or kind not in ('boot','collar','rail'):
                    raise ValueError('Unknown filmed skate material')
                coords=np.array(row['uv'],float).reshape(-1,2)
                if len(coords)!=(2 if kind=='rail' else 1) or not np.isfinite(coords).all():
                    raise ValueError('Invalid filmed skate coordinates')
                skate_marks.append((i,int(side=='right'),kind,coords))
    scale=camera.info['metres_per_scene_unit'];shell=T(equipment(p));gear=T(p['mount_local_m'])
    mi=I(p['mass_ids']);mass=T(p['mass_fraction'])[None,:,None];offset=T(p['mass_offsets']);inertia=T(p['mass_inertia'])
    parent=p['parents'][:22];dep=np.zeros(22,int)
    for k in range(1,22):dep[k]=dep[parent[k]]+1
    levels=[np.flatnonzero(dep==n) for n in range(dep.max()+1)];inv=I(np.argsort(np.concatenate(levels)))
    blocks=[(I(ch),I(np.searchsorted(levels[n],parent[ch])),T(p['rest'][ch]-p['rest'][parent[ch]])) for n,ch in enumerate(levels[1:])]
    records=[];changed=np.zeros(len(pts),bool)
    if flight_reads is None:
        intervals=list(zip(p['filmed_jump_names'],p['filmed_jump_transitions_s'],strict=True))
    else:
        observations=json.loads(flight_reads.read_text(encoding='utf8'))
        if observations['source_sha256']!=source['source']['sha256']:
            raise ValueError('Momentum brackets belong to another film')
        np.testing.assert_array_equal(observations['time_base'],p['time_base'])
        from .programme_height_support import filmed_flights
        flights=filmed_flights(flight_reads,extra,p)
        intervals=[(event['name'],(event['off'][1],event['on'][0])) for event in flights]
        for event in flights:
            air=(m.times>=event['off'][1]-1e-8)&(m.times<=event['on'][0]+1e-8)
            if air.sum()<3 or not np.all(camera.shot_ids[air]==event['shot']):
                raise ValueError('Momentum bracket crosses a shot or lacks native exposures')
    if jump_names is not None:
        selected=set(jump_names)
        if not selected or selected-set(name for name,_ in intervals):
            raise ValueError('Unknown or empty selection of filmed jumps')
        intervals=[event for event in intervals if event[0] in selected]
    if folded is not None and folded[0]['jump'] not in [name for name,_ in intervals]:
        raise ValueError('The selected jumps do not include the photographed arm action')
    refined_boots=leg_outline is not None and 'outline_parent_file' in json.loads(leg_outline.read_text(encoding='utf8'))
    if refined_boots:
        if folded is None:raise ValueError('The jumping boot openings require torso and arm measurements')
        off,on=dict(intervals)[folded[0]['jump']]
        p=seed_airborne_legs(p,off,on);m=ProgrammeMotion(p);q_new=p['local_quaternion'].copy()
    for name,(off,on) in intervals:
        ids=np.flatnonzero((m.times>=off-.155)&(m.times<=on+.155));nt=m.times[ids]
        t=np.arange(round(nt[0]*200),round(nt[-1]*200)+1)/200
        ix=np.searchsorted(nt,t,side='right').clip(1,len(nt)-1)-1;left=I(ix);right=left+1
        u=T((t-nt[ix])/.02)[:,None,None];a=1-3*u*u+2*u**3;b=1-a
        c=.02*u*(1-u)**2;d=.02*u*u*(u-1)
        A=(6*u*u-6*u)/.02;B=-A;C=1-4*u+3*u*u;D=3*u*u-2*u
        q=T(p['local_quaternion'][ids,:22]);q=q/q.norm(dim=-1,keepdim=True)
        # Retain the actual filmed between-exposure path and the tangent from
        # adjacent native frames, including any separately fitted boot contact.
        grad0=(torch.cat((q[1:],q[-1:]))-torch.cat((q[:1],q[:-1])))/.04
        grad0-=q*(grad0*q).sum(-1,keepdim=True)
        sub=T(m.rot(t)[:,:22])-(a*q[left]+b*q[right]+c*grad0[left]+d*grad0[right])
        subrate=T(m.rot(t,1)[:,:22])-(A*q[left]+B*q[right]+C*grad0[left]+D*grad0[right])
        gain=T(ease((nt-nt[0]-.021)/.090)*ease((nt[-1]-.021-nt)/.090))[:,None,None]
        measured=m(t);world_z=T(measured['joints'][:,0,2])
        world_com=T(measured['com']-measured['joints'][:,0])
        view_ids=ids[np.clip(np.rint((t-nt[0])/.02).astype(int),0,len(nt)-1)]
        body=measured['joints'][:,:22];shoes=measured['skates'].reshape(-1,12,3)
        pixels,jac=camera.with_jacobian(np.concatenate((body,shoes),1)/scale,view_ids);J=T(jac/scale)
        observed={}
        for fi,side,kind,coords in skate_marks:
            if ids[0]<=fi<=ids[-1]:
                observed.setdefault((side,kind),[]).append(((fi-ids[0])*4,coords))
        observed={k:(I([v[0] for v in group]),T(np.stack([v[1] for v in group])))
                  for k,group in observed.items()}
        if observed:pixel_origin=T(pixels);along=T(np.linspace(0,1,7))[None,:,None]
        air=I(np.flatnonzero((t>=off-1e-8)&(t<=on+1e-8)))
        delta=torch.nn.Parameter(torch.zeros_like(q[...,:3]))
        arm_cost=None
        leg_cost=None
        plane=None
        variables=[delta]
        if folded is not None and str(name)==folded[0]['jump']:
            first_fraction=float(p.get('jump_cuff_fraction',.82))
            seam=torch.nn.Parameter(T(first_fraction))
            arm_cost=photographic_loss(m,camera,ids,folded,first_fraction,T,I)
            front_cost=anterior_clearance(reg,m,ids,folded[0],T,I)
            turn_cost=revolving_body(m,camera,ids,folded[0],T,I) if 'legs' in folded[0] else None
            if leg_outline is not None:leg_cost=filmed_leg_outline(m,camera,ids,arm_reads,leg_outline,T,I)
            variables.append(seam)
            if turn_cost is not None:
                from scipy.interpolate import BPoly
                # Each mode is exactly affine during flight. At the surrounding
                # support endpoints its position, speed and acceleration vanish.
                fade=.36;start=off-fade;end=on+fade
                knots=[start,off,on,end]
                if not np.all(camera.shot_ids[(m.times>=start)&(m.times<=end)]==folded[0]['shot']):
                    raise ValueError('Ballistic adjustment crosses a camera cut')
                curve=BPoly.from_derivatives(knots,[
                    [[0,0],[0,0],[0,0]],[[1,-.5],[0,1/(on-off)],[0,0]],
                    [[1,.5],[0,1/(on-off)],[0,0]],[[0,0],[0,0],[0,0]]])
                basis=T(curve(t))
                plane=torch.nn.Parameter(T(np.zeros((2,2))))
                variables.append(plane)
        optimizer=torch.optim.Adam(variables,lr=.0028)
        from .programme_interior_repair import skin_points
        with np.load(path.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Incorrect skin witnesses')
            rows=np.flatnonzero((z['frames']>=ids[0])&(z['frames']<=ids[-1])&(z['gap']<-.003))
            skin_fn=None
            if len(rows):
                armature=quat_matrices(p['local_quaternion'][ids])
                frame=z['frames'][rows]-ids[0];normal=T(z['normal'][rows]);owner=I(z['joint'][rows,1]);fi=I(frame)
                skin_fn=skin_points(p,armature,frame,z['material'][rows],z['barycentric'][rows],T,I)
                tip=[15]*3+[20]*15+[21]*15;sr=measured['rotations'][::4];sj=measured['joints'][::4]
                extra_pos=T(np.einsum('nbji,nbj->nbi',sr[:,tip],sj[:,22:]-sj[:,tip]))
                extra_rot=T(sr[:,tip].swapaxes(-1,-2)@sr[:,22:]);extra_local=T(armature[:,22:])
        def pose():
            qr=axis_angle_to_quaternion(delta*gain)
            n=torch.cat((q[...,3:]*qr[...,1:]+qr[...,:1]*q[...,:3]+cross(q[...,:3],qr[...,1:]),
                         q[...,3:]*qr[...,:1]-(q[...,:3]*qr[...,1:]).sum(-1,keepdim=True)),-1)
            grad=(torch.cat((n[1:],n[-1:]))-torch.cat((n[:1],n[:-1])))/.04
            grad=grad-n*(grad*n).sum(-1,keepdim=True)
            raw=a*n[left]+b*n[right]+c*grad[left]+d*grad[right]+sub
            rate=A*n[left]+B*n[right]+C*grad[left]+D*grad[right]+subrate
            H,cm,X,R,local=_rigid_momentum(raw,rate,blocks,inv,mi,offset,mass,inertia)
            X=X+(world_com-cm)[:,None]
            if plane is not None:
                correction=torch.nn.functional.pad(basis@plane,(0,1))
                X=X+correction[:,None]
            feet=X[:,[7,8],None]
            sk=feet+mv(R[:,[7,8],None],gear)
            low=(feet+mv(R[:,[7,8],None],shell))[:,:,14:,2].amin(2)+world_z[:,None]
            return H,torch.cat((X,sk.flatten(1,2)),1),low,R,local
        with torch.no_grad():h0,reference,zref,_,_=pose();mean=h0[air].mean(0);norm=mean.norm().clamp_min(.03)
        # Check the differentiable velocity implementation against the independent
        # CPU diagnostics. The endpoint knot velocities lie outside the flight.
        true=angular_variation(m,t[air.cpu().numpy()])
        np.testing.assert_allclose(mean.cpu().numpy(),true['mean_world_m2_s'],atol=8e-5)
        sigma=T([.031]*22+[.012]*12)[None,:,None]
        joint_prior=torch.ones_like(delta[:1,:,:1])/.09
        image_prior=T(np.ones(34))[None,:]
        if arm_cost is not None:
            sigma[:,18:22]=.14
            joint_prior[:,16:22]=1/.32
            image_prior[:,18:22]=.13
        if leg_cost is not None:
            image_prior[:,[4,5,7,8]]=.32
            joint_prior[:,1:3]=1/.22
            joint_prior[:,4:6]=1/.19
        if refined_boots and leg_cost is not None:
            image_prior[:,[4,5,7,8,10,11]]=.15
            image_prior[:,22:]=.37
            sigma[:,[4,5,7,8,10,11]]=.12
            sigma[:,22:]=.10
        load=T((zref.cpu().numpy()<.012)&((t<off+.01)|(t>on-.01))[:,None])
        for it in range(iterations):
            h,shape,z,r,local=pose();mid=h[air].mean(0);err=(h[air]-mid)/norm
            conservation=err.square().sum(-1).mean()+.45*torch.topk(err.norm(dim=-1),5).values.square().mean()
            conservation+=.12*((mid-mean)/norm).square().sum()
            shift=shape-reference;pixel=mv(J,shift)
            prior_pixel=pixel
            relative_shift=shift
            if plane is not None:
                relative_shift=shift-torch.nn.functional.pad(basis@plane,(0,1))[:,None]
                prior_pixel=mv(J,relative_shift)
            image_cost=(torch.sqrt(1+(prior_pixel/2.8).square().sum(-1)*image_prior.square())-1).mean()
            image_cost+=.55*(torch.sqrt(1+(prior_pixel[:,22:]/2.8).square().sum(-1)*image_prior[:,22:].square())-1).mean()
            worst=torch.topk((prior_pixel.norm(dim=-1)*image_prior).flatten(),16).values
            image_cost+=.2*(worst/7.).square().mean()
            foot=((z-zref)*load).abs()
            contact=(foot/.0011).square().mean()+.55*(torch.topk(foot.flatten(),8).values/.0015).square().mean()
            contact+=.5*(torch.relu(-.001-z)/.0017).square().mean()
            prior=(relative_shift/sigma).square().mean()+.35*(delta*joint_prior).square().mean()
            if plane is not None:prior+=.45*(plane/.075).square().sum()
            # Bound the common shoulder heading to the photographic parent;
            # this protects rotation phase while absorbing angular impulse.
            axis=shape[:,17]-shape[:,16];original=reference[:,17]-reference[:,16]
            arm=torch.nn.functional.normalize(axis[:,:2],dim=1)-torch.nn.functional.normalize(original[:,:2],dim=1)
            prior+=.22*(arm/.075).square().mean()
            smooth=((delta[2:]+delta[:-2]-2*delta[1:-1])/.024).square().mean()
            loss=110.*conservation+.86*image_cost+1.1*prior+.7*smooth+3.*contact
            if arm_cost is not None:
                # Both gloves share one physical garment station across all views.
                loss+=6.*arm_cost(shape,r,seam.clamp(.55,.98))+((seam-.82)/.14).square()
                loss+=300.*conservation
                loss+=4.5*front_cost(shape,r)
                if turn_cost is not None:loss+=turn_cost(shape,r)
                if leg_cost is not None:loss+=5.*leg_cost(shape,r,local)+750.*conservation
                limb=local[::4,16:22]
                loss+=1.5*(torch.diff(limb,dim=0)/.085).square().mean()
                loss+=2.8*(torch.diff(limb,n=2,dim=0)/.052).square().mean()
            if observed:
                uv=(pixel_origin+pixel)[:,22:].reshape(-1,2,6,2)
                for (side,kind),(frames,marks) in observed.items():
                    shoe=uv[frames,side]
                    if kind=='rail':
                        points=marks[:,:1]+along*(marks[:,1:]-marks[:,:1])
                        axis=shoe[:,4:6]-shoe[:,3:5]
                        v=points[:,:,None]-shoe[:,None,3:5]
                        uline=((v*axis[:,None]).sum(-1)/axis.square().sum(-1)[:,None].clamp_min(.01)).clamp(0,1)
                        err=(v-uline[...,None]*axis[:,None]).square().sum(-1).amin(2).mean(1)
                    else:
                        center=shoe[:,0] if kind=='collar' else shoe[:,:3].mean(1)
                        err=(center-marks[:,0]).square().sum(-1)
                    loss+=2.4*(torch.sqrt(1+err/16)-1).mean()
                # Adjacent unmarked exposures retain the filmed crossing direction.
                drift=pixel[:,22:].reshape(-1,2,6,2)[:,:,:3].mean(2)
                loss+=.5*(drift.square().sum(-1)/16).mean()
            if skin_fn is not None:
                pos=shape[::4,:22];R=r[::4];ext=R[:,tip];full=torch.cat((R,ext@extra_rot),1)
                points=skin_fn(torch.cat((pos,pos[:,tip]+mv(ext,extra_pos)),1),full,torch.cat((local[::4],extra_local),1))
                gap=((points[:,0]-points[:,1])*mv(full[fi,owner],normal)).sum(1)
                miss=torch.relu((.001 if arm_cost is not None else -.003)-gap)
                loss+=.9*(miss/.010).square().mean()+1.3*(torch.topk(miss,min(12,len(miss))).values/.009).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if it in (int(.64*iterations),int(.85*iterations)):optimizer.param_groups[0]['lr']*=.36
        with torch.no_grad():
            h,shape,z,r,_=pose();px=mv(J,shape-reference).norm(dim=-1)
            rv=(delta*gain).cpu().numpy()
        rows=gain.cpu().numpy().ravel()>1e-8
        updated=(Rotation.from_quat(p['local_quaternion'][ids[rows],:22].reshape(-1,4))*Rotation.from_rotvec(rv[rows].reshape(-1,3))).as_quat().reshape(-1,22,4)
        q_new[ids[rows],:22]=updated*np.where((q_new[ids[rows],:22]*updated).sum(-1,keepdims=True)<0,-1.,1.)
        changed[ids[rows]]=True
        if plane is not None:
            active=(m.times>start)&(m.times<end);delta_plane=plane.detach().cpu().numpy()
            for key,order in [('mass_plane_position_m',0),('mass_plane_velocity_m_s',1)]:
                p[key]=p[key].copy()
                p[key][active]+=curve(m.times[active],order)@delta_plane
            changed|=active
        if arm_cost is not None:
            p['jump_fold_reads_sha256']=_sha256(arm_reads)
            p['jump_fold_reads_name']=arm_reads.name
            p['jump_cuff_fraction']=float(seam.detach().clamp(.55,.98))
            if leg_cost is not None:
                p['jump_leg_outline_sha256']=_sha256(leg_outline)
                p['jump_leg_outline_name']=leg_outline.name
            true=angular_variation(original_motion,t[air.cpu().numpy()])
        records.append(dict(name=str(name),original_full_angular_rms=true['relative_vector_rms'],sampled_full_angular_rms=float(((h[air]-h[air].mean(0)).norm(dim=-1).square().mean().sqrt()/h[air].mean(0).norm()).cpu()),material_shift_px_p50_p95_max=np.percentile(px.cpu().numpy(),[50,95,100]).tolist()))
    p['local_quaternion']=q_new;original=p['pelvis_world_m'].copy();tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p);outside=~(changed|np.r_[False,changed[:-1]]|np.r_[changed[1:],False])
    p['pelvis_world_m'][outside]=original[outside];p['pelvis_velocity_offset_m_s'][outside]=tangent[outside]
    p['jump_momentum_parent_sha256']=_sha256(path)
    if skate_reads is not None:p['momentum_skate_observations_sha256']=_sha256(skate_reads)
    if flight_reads is not None:
        p['momentum_brackets_sha256']=_sha256(flight_reads)
        if extra is not None:p['momentum_extra_flight_sha256']=_sha256(extra)
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(phase))
    folder=dest.with_suffix('');folder.mkdir(exist_ok=True);(folder/'jump_angular_conservation.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    log(out,'continuous_jump_angular_momentum',version=dest.stem,records=records)
    return records


def _rigid_momentum(raw, rate, blocks, inv, mi, offset, mass, inertia):
    """Analytic COM and specific angular momentum. Quaternion order is xyzw."""
    import torch
    from pytorch3d.transforms import quaternion_to_matrix

    def mv(a,b):
        return (a@b[...,None])[...,0]

    def cross(a,b):
        return torch.cross(a,b,dim=-1)

    size = raw.norm(dim=-1,keepdim=True)
    rot = raw/size
    rate = (rate-rot*(rate*rot).sum(-1,keepdim=True))/size
    omega = 2*(rot[...,3:]*rate[...,:3]-rate[...,3:]*rot[...,:3]+cross(rot[...,:3],rate[...,:3]))
    local = quaternion_to_matrix(torch.cat((rot[...,3:],rot[...,:3]),-1))
    rr = [local[:,:1]]
    ww = [omega[:,:1]]
    xx = [torch.zeros_like(omega[:,:1])]
    vv = [torch.zeros_like(xx[0])]
    for ch,pa,bone in blocks:
        R=rr[-1][:,pa];w=ww[-1][:,pa];lever=mv(R,bone)
        vv.append(vv[-1][:,pa]+cross(w,lever))
        xx.append(xx[-1][:,pa]+lever);ww.append(w+mv(R,omega[:,ch]));rr.append(R@local[:,ch])
    R=torch.cat(rr,1)[:,inv];W=torch.cat(ww,1)[:,inv]
    X=torch.cat(xx,1)[:,inv];V=torch.cat(vv,1)[:,inv]
    rm=R[:,mi];shift=mv(rm,offset);centres=X[:,mi]+shift;cm=(centres*mass).sum(1)
    vel=V[:,mi]+cross(W[:,mi],shift);rel=centres-cm[:,None]
    H=(mass*(cross(rel,vel-(vel*mass).sum(1,keepdim=True))+mv(rm@inertia@rm.transpose(-1,-2),W[:,mi]))).sum(1)
    return H, cm, X, R, local


class ExposureFlight:
    """Use only interior flight stencils, including original motion knots and
    intermediate times. Each flight has independent momentum and affine COM.
    The first/last photographed contact are used for derivatives only.
    """
    def __init__(self, packet, times, groups, tensor, index, subdivision=4):
        parent = packet['parents'][:22]
        dep = np.zeros(22,int)
        for k in range(1,22):
            dep[k] = dep[parent[k]]+1
        levels = [np.flatnonzero(dep==n) for n in range(dep.max()+1)]
        inv = index(np.argsort(np.concatenate(levels)))
        blocks = [(index(ch),index(np.searchsorted(levels[n],parent[ch])),
                   tensor(packet['rest'][ch]-packet['rest'][parent[ch]]))
                  for n,ch in enumerate(levels[1:])]
        self.props = (blocks, inv, index(packet['mass_ids']), tensor(packet['mass_offsets']),
                      tensor(packet['mass_fraction'])[None,:,None], tensor(packet['mass_inertia']))
        self.samples = []
        samples, axes, seq, aggregate = [], [], [], []
        from scipy.linalg import block_diag
        for ids in groups:
            knots = np.arange(ids[0]-1,ids[-1]+2)
            if knots[0]<0 or knots[-1]>=len(times) or not np.all(np.diff(ids)==1):
                raise ValueError('Incomplete exposure stencil for a filmed flight')
            nt = times[knots]
            t = np.r_[np.linspace(nt[1:-2],nt[2:-1],subdivision,endpoint=False,axis=1).ravel(),nt[-2]]
            seq.append(knots)
            self.samples.append(t)
            samples.append((np.searchsorted(nt,t,side='right')-1).clip(1,len(nt)-3)+sum(len(s) for s in seq[:-1]))
            rel = t-t.mean()
            A = np.c_[np.ones(len(t)),rel]
            axes.append(np.eye(len(t))-A@np.linalg.pinv(A))
            aggregate.append(np.eye(len(t))-np.ones((len(t),len(t)))/len(t))
        ids = np.concatenate(seq)
        self.us = index(ids)
        left = np.concatenate(samples)
        right = left+1
        nt = times[ids]
        step = nt[right]-nt[left]
        u = (np.concatenate(self.samples)-nt[left])/step
        self.left, self.right = index(left), index(right)
        # Tangents on a generally non-uniform SI time axis. Neighbours outside
        # a flight have no influence across the boundary of the next group.
        i = np.r_[left,right]
        valid = np.unique(i)
        derivative = np.zeros((len(nt),len(nt)))
        before, after = nt[valid]-nt[valid-1], nt[valid+1]-nt[valid]
        derivative[valid,valid-1] = -after/(before*(before+after))
        derivative[valid,valid+1] = before/(after*(before+after))
        derivative[valid,valid] = 1./before - 1./after
        self.derivative = tensor(derivative)
        self.coeff = [tensor(v).view(-1,1,1) for v in
              ((1+2*u)*(1-u)**2,(3-2*u)*u*u,step*u*(1-u)**2,-step*u*u*(1-u),
               6*u*(u-1)/step,6*u*(1-u)/step,1-4*u+3*u*u,3*u*u-2*u)]
        self.constant = tensor(block_diag(*aggregate))
        self.affine = tensor(block_diag(*axes))
        self.gravity = tensor(np.concatenate([.5*9.80665*(t-t.mean())**2 for t in self.samples])[:,None]*
                              np.array([0.,0.,1.]))
        self.subdivision = subdivision

    def evaluate(self, P, U):
        import torch
        from pytorch3d.transforms import matrix_to_quaternion
        q = matrix_to_quaternion(U[self.us,:22])[...,[1,2,3,0]]
        sign = torch.where((q[:-1]*q[1:]).sum(-1,keepdim=True)<0.,-1.,1.)
        q = torch.cat([q[:1],q[1:]*sign.cumprod(dim=0)],0)
        grad = (self.derivative@q.flatten(1)).reshape_as(q)
        grad = grad-q*(grad*q).sum(-1,keepdim=True)
        a,b,c,d,A,B,C,D = self.coeff
        l,r = self.left,self.right
        raw = a*q[l]+b*q[r]+c*grad[l]+d*grad[r]
        rate = A*q[l]+B*q[r]+C*grad[l]+D*grad[r]
        H,cm,_,_,_ = _rigid_momentum(raw, rate, *self.props)
        root = P[self.us]
        tangent = self.derivative@root
        xyz = a[:,0]*root[l]+b[:,0]*root[r]+c[:,0]*tangent[l]+d[:,0]*tangent[r]
        return H, cm+xyz

    def loss(self,P,U,stage):
        H,com = self.evaluate(P,U)
        err = self.constant@H
        residual = self.affine@(com-com[:1]+self.gravity)
        # Remove unknown vectors analytically per flight. No prescribed axis
        # or rotation count is used, including on a flying spin entry.
        q = (err/[.088,.037,.016,.009][stage]).square().sum()
        q += (residual/[.012,.007,.004,.0022][stage]).square().sum()
        return q/self.subdivision

