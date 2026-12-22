"""Source-supported S09 palm/held-shoe proximity on the existing full state.

The material point is unobserved: minimize over the actual finite shoe surface.
This is a finite positional expectation, not a finger-contact or force model.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,vstack
from .programme_surface import ProgrammeSurfaceFactor,CollisionSurface
from .selected_surface_linearization import SelectedSurfaceLinearization
from .skate_physics import fk_state
from .sequence_skate_state import perturb_relative
from .skate_contact import trapezoid_time_weights
from .weighted_blocks import block,full_columns,signature


def closest_triangle(point,triangles):
    """Exact closest point on each finite triangle, including degenerate edges."""
    p=np.asarray(point,dtype=float);T=np.asarray(triangles,dtype=float);a,b,c=np.moveaxis(T,1,0)
    u=b-a;v=c-a;d=p-a;uu=np.einsum('ni,ni->n',u,u);uv=np.einsum('ni,ni->n',u,v);vv=np.einsum('ni,ni->n',v,v)
    du=np.einsum('ni,ni->n',d,u);dv=np.einsum('ni,ni->n',d,v);den=uu*vv-uv*uv
    good=den>np.maximum(uu*vv,1e-30)*1e-12
    beta=np.divide(vv*du-uv*dv,den,out=np.zeros_like(den),where=good);gamma=np.divide(uu*dv-uv*du,den,out=np.zeros_like(den),where=good)
    bary=np.c_[1-beta-gamma,beta,gamma];inside=good&np.all(bary>=0,axis=1)
    candidates=[np.einsum('ni,nij->nj',bary,T)];weights=[bary];scores=[np.where(inside,np.sum((candidates[0]-p)**2,axis=1),np.inf)]
    for i,j in ((0,1),(1,2),(2,0)):
        edge=T[:,j]-T[:,i];length=np.einsum('ni,ni->n',edge,edge)
        fraction=np.clip(np.divide(np.einsum('ni,ni->n',p-T[:,i],edge),length,out=np.zeros_like(length),where=length>0),0,1)
        q=T[:,i]+fraction[:,None]*edge;w=np.zeros((len(T),3));w[:,i]=1-fraction;w[:,j]=fraction
        candidates.append(q);weights.append(w);scores.append(np.sum((q-p)**2,axis=1))
    scores=np.stack(scores,axis=1);choice=np.argmin(scores,axis=1);ii=np.arange(len(T))
    return np.stack(candidates,axis=1)[ii,choice],np.stack(weights,axis=1)[ii,choice],scores[ii,choice]


class ProgrammeGraspFactors(ProgrammeSurfaceFactor):
    def __init__(self,problem,document):
        self.problem=problem;self.ref=problem.reference;self.state=problem.body.state
        cfg=json.loads(Path(document['programme_structure']['policy']).read_text(encoding='utf8'))
        self.episodes=cfg['source_grasp_review'];self.config=dict(self.ref.grasp_relations['factor_parameters']['grip'])
        self.reliability=float(document['programme_structure']['source_grasp_reliability'])
        if not np.isfinite(self.reliability) or self.reliability<=0:
            raise ValueError('Source grasp reliability must be finite and positive')
        if not self.episodes:
            raise ValueError('Source grasp factors require at least one source window')
        self.geometry=CollisionSurface(self.ref,document)
        self.rows=[];self.dt=[];native=self.ref.times+self.geometry.origin
        for k,e in enumerate(self.episodes):
            chosen=np.flatnonzero((native>=e['source_seconds'][0]-1e-9)&(native<=e['source_seconds'][1]+1e-9))[::2]
            if not len(chosen):
                raise ValueError(f"Source grasp window has no native exposures: {e['source_seconds']}")
            self.rows.extend((int(i),k) for i in chosen)
            self.dt.extend(trapezoid_time_weights(self.ref.times[chosen],singleton_duration_s=.04))
        self.rows=np.asarray(self.rows,int).reshape(-1,2);self.dt=np.asarray(self.dt)
        self.times=self.ref.times[self.rows[:,0]];self.association=signature(self.rows,self.episodes,self.config,self.reliability)
        self.palms=self.ref.grasp_geometry['palm_patches']
        self.gear_faces=[np.flatnonzero(np.all((self.geometry.faces>=self.geometry.skin_count+f*self.geometry.gear_count)&(self.geometry.faces<self.geometry.skin_count+(f+1)*self.geometry.gear_count),axis=1)) for f in (0,1)]

    def evaluate(self,x,jacobian=False):
        from .fullbody_fit import right_jacobian
        n=len(self.rows);residual=np.zeros(n);distance=np.zeros(n);target=np.zeros(n,int);jac=[]
        for first in range(0,n,24):
            rows=np.arange(first,min(first+24,n));ts=self.times[rows];base=self.ref.at(ts);d=self.state.increments(x,ts);posed=fk_state(self.ref,base,d)
            full=self.geometry.vertices(posed);palm_ids=[];palm_weights=[];faces=[];barys=[]
            for k,row in enumerate(rows):
                e=self.episodes[self.rows[row,1]];patch=self.palms[e['hand']]
                pi=np.asarray(patch['vertex_ids'],int);pw=np.asarray(patch['weights']);H=pw@full[k,pi]
                fi=self.gear_faces[e['foot']];C,B,S=closest_triangle(H,full[k,self.geometry.faces[fi]])
                chosen=int(np.argmin(S));face=int(fi[chosen]);palm_ids.append(pi);palm_weights.append(pw);faces.append(self.geometry.faces[face]);barys.append(B[chosen]);target[row]=face
            palm_ids=np.asarray(palm_ids);palm_weights=np.asarray(palm_weights);faces=np.asarray(faces);bary=np.asarray(barys)
            ids=np.unique(np.r_[palm_ids.ravel(),faces.ravel()]);pa=np.searchsorted(ids,palm_ids);pb=np.searchsorted(ids,faces)
            skin_mask=ids<self.geometry.skin_count;skin_ids=ids[skin_mask];linear=None
            if jacobian:linear=SelectedSurfaceLinearization(self.geometry.surface,posed['native'],posed['frames'],skin_ids,hand_local_R=posed.get('hand_local_R'))
            V=self._selected(posed,ids,None if linear is None else linear.samples);ii=np.arange(len(rows))[:,None]
            def vector(V):return np.einsum('ni,nij->nj',palm_weights,V[ii,pa])-np.einsum('ni,nij->nj',bary,V[ii,pb])
            delta=vector(V);length=np.linalg.norm(delta,axis=1);distance[rows]=length
            excess=np.maximum(length-self.config['contact_radius_m'],0)/self.config['residual_scale_m'];u=np.sqrt(1+(excess/self.config['robust_delta'])**2);robust=np.sqrt(2/(u+1))
            weight=np.sqrt(self.dt[rows]*self.config['objective_weight']*self.reliability);residual[rows]=weight*robust*excess
            if not jacobian:continue
            gain=weight*robust*(u+1)/(2*u)/self.config['residual_scale_m']*(excess>0)
            direction=np.divide(delta,length[:,None],out=np.zeros_like(delta),where=length[:,None]>1e-15)
            def contract(V):return gain*np.einsum('ni,ni->n',direction,vector(V))
            local=np.zeros((len(rows),1,69));shoe=np.zeros((len(rows),1,6))
            for joint in range(1,22):
                columns=6+3*(joint-1)+np.arange(3);axes=right_jacobian(np.asarray(d[:,columns]))
                skin_derivatives=linear.derivatives(joint,axes.swapaxes(1,2))*self.geometry.ratio
                for axis,column in enumerate(columns):
                    dv=np.zeros_like(V);dv[:,skin_mask]=skin_derivatives[:,axis]
                    if joint in self.geometry.gear_pose_joints:
                        plus,minus=d.copy(),d.copy();plus[:,column]+=1e-6;minus[:,column]-=1e-6
                        dv[:,~skin_mask]=(self._selected(fk_state(self.ref,base,plus),ids[~skin_mask])-self._selected(fk_state(self.ref,base,minus),ids[~skin_mask]))/(2e-6)
                    local[:,0,column]=contract(dv)
            for foot in (0,1):
                for axis in range(3):
                    dv=np.zeros_like(V);plus=perturb_relative(d,foot,axis,1e-6);minus=perturb_relative(d,foot,axis,-1e-6)
                    dv[:,~skin_mask]=(self._selected(fk_state(self.ref,base,plus),ids[~skin_mask])-self._selected(fk_state(self.ref,base,minus),ids[~skin_mask]))/(2e-6)
                    shoe[:,0,3*foot+axis]=contract(dv)
            J=d.chain(local)+d.owner.shoe_chain(shoe,d.parameters,d.sample_times);jac.append(J)
        J=vstack(jac,format='csr') if jacobian and jac else csr_matrix((n,self.state.size)) if jacobian else None
        b=full_columns(block('source_supported_grasp',residual,J,dict(source_pts=self.ref.p['pts'][self.rows[:,0]],episodes=self.episodes,
            config=self.config,reliability=self.reliability,geometry='source-selected palmar skin patch to nearest actual finite held-shoe triangle',
            material_point_observed=False,exact_nearest_point_recomputed=True,root_rigid_columns_cancel=True),self.association))
        report=[]
        for k,e in enumerate(self.episodes):
            take=self.rows[:,1]==k;report.append(dict(hand=e['hand'],foot=e['foot'],source_seconds=e['source_seconds'],samples=int(take.sum()),
                source_pts=self.ref.p['pts'][self.rows[take,0]].tolist(),distance_m=distance[take].tolist(),target_faces=target[take].tolist(),
                median_distance_m=float(np.median(distance[take])),p95_distance_m=float(np.percentile(distance[take],95)),max_distance_m=float(distance[take].max())))
        return dict(residual=residual,jac=b.jacobian,parts={b.name:float(residual@residual/2)},weighted_blocks=[b],
            metrics={b.name:dict(episodes=report,position_expectation_only=True,contact_or_force_not_certified=True)})

def boot_in_mount(packet, side):
    """Vertices in the same fixed frame used for the filmed installation."""
    return (packet['skate_mesh_local_m'][side] @ packet['shoe_mount_basis'][side]
            + packet['shoe_anchor_local_m'][side])


def boot_field(packet, side=0, step=.001, *, rigid_only=False):
    """Sample the union of closed parts by parity, then take an EDT.

    Work in the original boot frame.  A scan parallel to y retains both
    edges of the narrow web and the empty spaces between columns.  Faces
    belonging to different materials must not cancel each other.  The
    interpolated field is for optimisation, with triangle checks separately.
    """
    from scipy.ndimage import distance_transform_edt
    v = boot_in_mount(packet, side)
    tags = packet['skate_mesh_parts']
    tri = packet['skate_mesh_faces']
    base = v.min(0)-step*np.array([28.2781, 24.4859, 24.1741])
    dims = np.ceil((v.max(0)-base)/step).astype(int)+25
    occupied = np.zeros(tuple(dims), dtype=bool)
    for part in np.unique(tags):
        if rigid_only and part == 'upper':
            continue
        faces = tri[tags==part]
        bounds = (v[np.unique(faces)]-base)/step
        start = np.floor(bounds.min(0)).astype(int)-1
        top = np.ceil(bounds.max(0)).astype(int)+2
        cross = np.zeros(tuple(top-start), dtype=np.uint8)
        for points in (v[faces]-base)/step-start:
            a,b,c = points
            M = np.stack([b-a, c-a])[:,[0,2]]
            if abs(np.linalg.det(M))<1.e-7:
                continue
            lo = np.ceil(points.min(0)).astype(int)
            hi = np.floor(points.max(0)).astype(int)
            ix,iz = np.mgrid[lo[0]:hi[0]+1, lo[2]:hi[2]+1].reshape(2,-1)
            if not len(ix):
                continue
            coef = (np.c_[ix,iz]-a[[0,2]])@np.linalg.inv(M)
            keep = (coef.min(1)>=0)&(coef.sum(1)<1)
            iy = np.ceil(a[1]+coef[keep]@np.array([b[1]-a[1],c[1]-a[1]])).astype(int)
            cross[ix[keep],iy,iz[keep]] ^= 1
        region = np.cumsum(cross,axis=1,dtype=np.int16)&1
        if region[:,-1].any():
            raise ValueError('Open boot parity scan for '+str(part))
        occupied[tuple(slice(a,b) for a,b in zip(start,top))] |= region.astype(bool)
    outside = distance_transform_edt(~occupied).astype(np.float32)
    outside[occupied] = -distance_transform_edt(occupied)[occupied].astype(np.float32)
    field = (outside-.5*np.sign(outside))*step
    sampled = dict(origin=base, pitch=step, values=field)
    for key in ('assembly_sha256', 'binding_sha256'):
        if key in packet:
            sampled[key] = np.asarray(packet[key])
    return sampled


class BootDistance:
    def __init__(self, grid, device='cuda'):
        import torch
        def t(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)
        self.lo = t(grid['origin'])
        self.hi = self.lo + (t(grid['values'].shape)-1.)*float(grid['pitch'])
        self.field = t(np.ascontiguousarray(grid['values'].transpose(2,1,0)))[None,None]

    def __call__(self, points):
        import torch
        p = torch.maximum(self.lo,torch.minimum(points,self.hi))
        grid = 2.*(p-self.lo)/(self.hi-self.lo)-1.
        out = torch.nn.functional.grid_sample(self.field,grid.reshape(1,1,1,-1,3),
                                          align_corners=True, padding_mode='border')
        return out.reshape(points.shape[:-1])+(points-p).norm(dim=-1)


def hand_stations(joints, rotations, rest):
    """Twenty-one stations per hand in COCO order, in the input frame.

    A distal axis extension represents the end of each finger for image
    residuals. Use the full skin, not these proxies, for material contact.
    """
    if joints.shape[-2:] != (55,3) or rotations.shape != joints.shape+(3,):
        raise ValueError('Expected complete SMPL-X hands')
    ends = np.array([.014,.016,.012,.014,.015])
    order = np.array([4,0,1,3,2])
    leading = joints.shape[:-2]
    a = joints[...,25:,:].reshape(*leading,2,5,3,3)
    vr = rest[27::3]-rest[26::3]
    delta = vr/np.linalg.norm(vr,axis=-1,keepdims=True)*np.tile(ends,2)[:,None]
    axes = (rotations[...,27::3,:,:]@delta[...,None])[...,0]
    tip = a[...,-1,:]+axes.reshape(*leading,2,5,3)
    fingers = np.concatenate([a,tip[...,None,:]],axis=-2)
    obs = fingers[...,order,:,:].reshape(*leading,2,20,3)
    return np.concatenate([joints[...,20:22,None,:],obs],axis=-2)


def palm_skin(surface, rest, side, weights):
    """Use anatomical skin regions shared by fit and image/geometry review."""
    wrist = 20+side
    first = 25+15*side
    ix = np.flatnonzero(weights[:,[wrist]+list(range(first,first+15))].sum(1)>.60)
    labels = weights[ix].argmax(1)
    v = surface[ix]-rest[wrist]
    # In the neutral SMPL-X model finger extension is +/-x and the
    # palmar side is -y. Finger order is index, middle, little, ring, thumb.
    bases = rest[first+np.array([0,3,6,9])]-rest[wrist]
    normal = np.cross(bases[0],bases[-1])
    if normal[1]>0:
        normal = -normal
    normal = normal/np.linalg.norm(normal)
    centre = .58*bases.mean(0)
    central = np.flatnonzero(((v-centre)@normal>0)&(labels==wrist))
    targets = central[np.argsort(np.linalg.norm(v[central]-centre-.01*normal,axis=1))[:18]]
    return ix, labels, targets, normal


def hand_views(hand, readings, rows, frame, centre, ref):
    """Camera tangent over a hand patch, in one fixed bone or skate frame."""
    from .programme_filmed_boot_fit import optical_batch
    obs = []
    for typ in ('E','W','G'):
        use = readings['kind']==typ
        if not np.any(use):
            continue
        j = np.searchsorted(rows,readings['state'][use])
        if (j>=len(rows)).any() or not np.array_equal(rows[j],readings['state'][use]):
            raise ValueError('Hand observation outside source range')
        q = readings['camera'][use]
        x = (np.vstack((np.zeros(3),.001*np.eye(3)))+ref) @ frame[j].transpose(0,2,1)+centre[j,None]
        u = optical_batch(q,x)
        matrix = (u[:,1:]-u[:,:1])*1000.
        c = u[:,0]-readings['uv'][use]-np.einsum('i,nij->nj',ref,matrix)
        obs.append((typ,hand.i(j),hand.t(matrix),hand.t(c),hand.t(readings['sigma'][use]+2.)))
    if len(obs)<2:
        raise ValueError('Insufficient original hand and arm readings')
    return obs


def hand_errors(obs, P, Q, extension, E=None):
    """Per-type mean pseudo-Huber loss, independent of the number of reads."""
    import torch
    G = P+Q@extension
    sensor = P.new_zeros(len(P))
    for typ,idx,q,c,sd in obs:
        if typ=='E' and E is None:
            continue
        target = E[:,idx] if typ=='E' else (P if typ=='W' else G)[:,None]
        error = ((target[:,:,None,:]@q)[:,:,0]+c)/sd[None,:,None]
        sensor += (torch.sqrt(1.+error.square()).sum(2)-2.).mean(1)
    return sensor


class MountedHand:
    """Articulated SMPL-X hand in wrist space, including finger pose correctives."""
    def __init__(self, model, packet, hand, device='cuda'):
        import torch
        self.t = lambda x: torch.as_tensor(x,device=device,dtype=torch.float32)
        self.i = lambda x: torch.as_tensor(np.asarray(x),device=device,dtype=torch.long)
        self.hand = hand
        wrist, first = 20+hand, 25+15*hand
        rest = packet['rest']
        surface = model['v_template']+model['shapedirs'][:,:,:10]@packet['betas']
        weights = model['weights']
        ids, group, patch, normal = palm_skin(surface,rest,hand,weights)
        self.ids = ids
        self.patch = self.i(patch)
        self.normal = self.t(normal)
        self.shape = self.t(surface[ids]-rest[wrist])
        col = np.arange(9*(first-1),9*(first+14))
        self.direction = self.t(model['posedirs'][ids][:,:,col].reshape(-1,135).T)
        self.default = self.t(model['hands_mean'+('l','r')[hand]].reshape(-1,3))
        self.first = first
        self.wrist = wrist
        w = weights[ids,first:first+15]
        self.lbs = self.t(np.column_stack([1-w.sum(1),w]))
        self.rest = self.t(rest[first:first+15]-rest[wrist])
        self.group = group
        self.finger = self.i([np.where((group>=first+3*i)&(group<first+3*i+3))[0][
                     np.linspace(0,((group>=first+3*i)&(group<first+3*i+3)).sum()-1,90).astype(int)]
                     for i in range(5)])
        self.distal = self.i([np.where(group==first+3*i+2)[0][
            np.linspace(0,(group==first+3*i+2).sum()-1,45).astype(int)] for i in range(5)])
        self.eye = self.t(np.eye(3))
        # Build curl and opposition from the five anatomical finger chains.
        # The rotations are absolute local rotations, with a flat hand mean.
        curl = self.default.cpu().numpy().copy()
        fac = (1 if hand==0 else -1)
        curl[:12,:2] *= .63
        curl[:12,2] = -fac*np.radians([39,72,42,45,78,47,51,80,44,50,78,45])
        curl[12] = np.radians([57,24*fac,-23*fac])
        curl[13] = np.radians([-15,11*fac,-9*fac])
        curl[14] = np.radians([31,8*fac,-28*fac])
        self.curl = self.t(curl)
        self.stdev = self.t(np.radians([[6.,6.,22.],[5.,4.,26.],[5.,4.,21.]]*4+
                                    [[21.,18.,21.],[14.,15.,15.],[15.,18.,21.]]))
        self.thumb = self.i(np.flatnonzero(group>=first+12)[::3])
        self.near = self.i(np.flatnonzero((group>=first)&(group<first+12))[::4])

    def skin(self, local):
        import torch
        n = len(local)
        rest = self.rest.reshape(5,3,3)
        a,b,c = local.reshape(n,5,3,3,3).unbind(2)
        b = a@b
        c = b@c
        pos = rest[:,0].expand(n,-1,-1)
        second = pos+(a@(rest[:,1]-rest[:,0])[...,None]).squeeze(-1)
        last = second+(b@(rest[:,2]-rest[:,1])[...,None]).squeeze(-1)
        R = torch.stack([a,b,c],2).flatten(1,2)
        J = torch.stack([pos,second,last],2).flatten(1,2)
        T = torch.cat([R,(J-(R@self.rest[...,None]).squeeze(-1))[...,None]],3)
        T = torch.cat([torch.eye(3,4,device=pos.device).expand(n,1,-1,-1),T],1)
        blend = (self.lbs @ T.flatten(2)).reshape(n,-1,3,4)
        skin = self.shape+((local-self.eye).flatten(1)@self.direction).reshape(n,-1,3)
        return J,(blend[...,:3]@skin[...,None]).squeeze(-1)+blend[...,3]

    def select_grasp(self, field, packet, target, reference_T, reference_R, *,
                     other=None, seed=41, count=128, steps=300, chain=None, withdrawal=False,
                     views=(), image_weight=0., forearm_margin_m=0.):
        """Resolve a stable grasp using the same material throughout the hold.

        The image constrains a small region. Search palm side, finger curl
        and in-plane position jointly on the actual boot. Keep all candidate
        scores so an alternative orientation can be reviewed explicitly.
        """
        import torch
        from pytorch3d.transforms import axis_angle_to_matrix
        from scipy.spatial.transform import Rotation
        from .programme_filmed_boot_fit import filmed_parameters
        from .skate_template import profile_height
        p = filmed_parameters(json.loads(str(packet['assembly_registration_json'])))
        front = target=='toe_web'
        length = p.sole_length_m
        x0 = length*.89 if front else length*.103
        station = np.linspace(max(x0-.036,-p.runner_rear_extension_m),
                              min(x0+(.016 if front else .044),length-p.runner_front_inset_m),15)
        if target == 'middle_web':
            x0 = length*.56
            station = np.linspace(length*.32,length*.80,29)
        height = profile_height(station,p)+p.blade_web_height_m*.52
        if front and views:
            # Follow the pick to its outer end. Use only steel, not the white upper.
            x0 = length-p.runner_front_inset_m
            offset = np.linspace(.0,p.toe_head_length_m,11)
            station = np.r_[np.linspace(x0-.033,x0,13)[:-1],x0+offset]
            height = np.r_[profile_height(station[:12],p),profile_height(x0,p)+offset*.025/.024]
            height += p.blade_web_height_m*.50
        path = self.t(np.c_[station,np.zeros_like(station),height])
        centre = self.t([x0,0.,float(np.median(height))+.005])
        base = self.t(np.median(reference_T,0))
        relative = Rotation.from_matrix(reference_R)
        target_R = relative.mean().as_matrix()
        rng = np.random.default_rng(seed)
        axes = rng.normal(size=(count,3))
        axes /= np.linalg.norm(axes,axis=1,keepdims=True)
        shift = axes * rng.uniform(.0,1.9,(count,1))
        shift[::9] = np.c_[np.linspace(-3.,3.,len(shift[::9])),np.zeros((len(shift[::9]),2))]
        if chain is not None:
            shift[5::6] = Rotation.random(len(shift[5::6]),random_state=rng).as_rotvec()
        seed_R = self.t(target_R @ Rotation.from_rotvec(shift).as_matrix())
        seed_R[0] = self.t(target_R)
        f = 1-2*self.hand
        extension = self.t([.071*f,-.020,-.002])
        approx = self.t([.077*f,-.027,-.007])
        seed_T = centre - seed_R @ approx
        seed_T = seed_T+self.t(rng.normal(size=(count,3))*.009)
        seed_T[0] = base
        a = torch.nn.Parameter(self.t(np.zeros((count,17,3))))
        opt = torch.optim.Adam([a],lr=.09)
        parents = np.arange(15)
        parents[::3] = 0
        along = self.t(np.linspace(0,1,16))
        minimum = self.t(np.array([[.008,.0059,.0045]]*4+[[.009,.0075,.0064]]).ravel())
        last_shape = getattr(self, 'correction', 0.)
        axis = self.t(target_R)
        if chain is not None:
            # Shoulder and elbow observations from every held exposure,
            # in the same mounted frame as P, Q.  The feasible forearm
            # directions form a cone around shoulder -> target wrist.
            shoulder, elbow_hint = (self.t(x)[:,None] for x in chain)
            arm = packet['rest'][[16+self.hand,18+self.hand,20+self.hand]]
            first, second = np.diff(arm,axis=0)
            la,lb = np.linalg.norm(first),np.linalg.norm(second)
            forearm = self.t(second/lb)
            if forearm_margin_m:
                # Probe the wrist-to-elbow segment in the moving skate frame.
                # A collision-free palm alone can still be reached from the
                # wrong side of the heel. Concentrate samples near the wrist.
                along_arm = self.t(np.linspace(0.,1.,27)**1.34*lb)

        def chain_cost(P,Q):
            arm = P[None]-shoulder
            d = arm.norm(dim=-1).clamp_min(.001)
            n = arm/d[...,None]
            length = d.clamp(abs(la-lb)+.00001,la+lb-.00012)
            c = ((length.square()+lb*lb-la*la)/(2*length*lb)).clamp(-.99995,.99995)
            s = (1-c.square()).sqrt()
            hand_dir = Q@forearm
            g = (n*hand_dir).sum(-1).clamp(-.99995,.99995)
            # Best possible wrist alignment over the entire elbow circle.
            best = c*g+s*(1-g.square()).sqrt()
            v = shoulder-elbow_hint
            ortho = torch.nn.functional.normalize(v-n*(v*n).sum(-1,keepdim=True),dim=-1)
            hint = n*c[...,None]+ortho*s[...,None]
            ref = (hint*hand_dir).sum(-1)
            lateral = (hint*Q[:,:,2]).sum(-1)
            value = ((d-la-lb+.002).clamp_min(0)/.011).square()
            value += ((best-.5736).clamp_max(0)/.074).square()
            value += ((ref-.391).clamp_max(0)/.115).square()
            value += ((lateral.abs()-.56).clamp_min(0)/.16).square()
            value += 5.*(1-ref) + 2.*(1-best)
            if forearm_margin_m:
                points = P[None,:,None] - hint[:,:,None]*along_arm[None,None,:,None]
                gap = field(points).amin(-1)
                value += ((forearm_margin_m-gap).clamp_min(0)/.00185).square()
            return value.mean(0)+.15*value.amax(0)

        def state():
            Q = seed_R@axis_angle_to_matrix(a[:,1]*.53)
            P = seed_T+a[:,0]*.024
            rot = axis_angle_to_matrix(self.curl+self.stdev*a[:,2:])
            J,V = self.skin(rot)
            move = lambda x:P[:,None]+x@Q.transpose(-1,-2)
            return P,Q,rot,move(J),move(V+last_shape)
        for it in range(steps+1):
            fstep = it/max(1,steps)
            sigma = 1.2+.8*(1-min(1.,fstep*2))
            opt.zero_grad(set_to_none=True)
            P,Q,rot,J,hand = state()
            signed = field(hand)
            # Skin may compress by a small amount. Give hard material and
            # bone centres a larger margin than skin.
            soft = (signed-.00030).clamp_max(0)
            penetration = (soft/.0015).square().sum(1)*.22
            base_joint = torch.cat([P[:,None],J],1)[:,parents]
            depth = field(torch.lerp(base_joint[:,:,None],J[:,:,None],
                                     along[None,None,:,None])).amin(2)
            bone = ((depth-minimum).clamp_max(0)/.00145).square().sum(1)
            penetration += bone*1.6
            dist = torch.cdist(J,path).amin(-1)
            penetration += ((dist-.0055).clamp_max(0)/.002).square().sum(1)
            # The distal thumb and the first two fingers oppose each other.
            # Allow sliding along the web but discourage an empty fist.
            finger = hand[:,self.finger]
            closest = torch.cdist(finger.flatten(1,2),path).reshape(count,5,-1).amin(2)
            blade = (closest-.002).clamp_min(0)
            hold = (blade[:,[0,1,4]]/(sigma*.0028)).square().sum(1)
            hold += (blade[:,[2,3]]/.014).square().sum(1)
            part = signed[:,self.distal].amin(2).clamp_min(0.)
            touch = (part[:,[0,1,4]]/.0035).square().sum(1)+.27*(part[:,[2,3]]/.006).square().sum(1)
            # Thumb opposition to the index and middle fingers and minimum
            # separation between distal phalanges (self-contact).
            tips = hand[:,self.distal].mean(2)
            gaps = (tips[:,:4]-tips[:,4:5]).norm(dim=2)
            finger_gap = ((gaps-.016).clamp_max(0)/.002).square().sum(1)
            finger_gap += ((gaps[:,:2]-.054).clamp_min(0)/.012).square().sum(1)
            thumb = torch.cdist(hand[:,self.thumb],hand[:,self.near]).amin((1,2))
            finger_gap += ((thumb-.0028).clamp_max(0)/.001).square()
            gaps = torch.cdist(tips[:,:4],tips[:,:4])
            gaps = gaps+torch.eye(4,device=gaps.device)
            finger_gap += ((gaps-.014).clamp_max(0)/.003).square().sum((1,2))
            if other is not None:
                ref = self.t(other[::3])
                sep = torch.cdist(hand[:,::3],ref[None])
                finger_gap += .42*((sep.amin(2)-.006).clamp_max(0)/.002).square().sum(1)
            prior = ((P-base)/.028).square().sum(1)
            prior += ((Q-axis)/.76).square().sum((1,2))
            if views:
                prior *= .21
            sensor = hand_errors(views,P,Q,extension)
            prior += .23*a[:,2:].square().sum((1,2))
            palm = hand[:,self.patch].mean(1)
            normal = Q@self.normal
            side = (normal*(centre-palm)).sum(1)
            prior += ((side-.008).clamp_max(0)/.009).square()
            prior += ((palm-centre).norm(dim=1).sub(.064).clamp_min(0)/.012).square()
            posture = chain_cost(P,Q) if chain is not None else torch.zeros_like(prior)
            exit_cost = torch.zeros_like(prior)
            if withdrawal:
                # Independent small margins on opposing distal pads. Their
                # side is latent; a near blade vertex alone allows a flat
                # palm or all five fingertips on the same side.
                pY = tips[:,[0,1,4],1]*tips.new_tensor([1.,1.,-1.])
                out = lambda y: ((y-.0072).clamp_max(0)/.0028).square().sum(1)
                exit_cost += torch.minimum(out(pY),out(-pY))
                # Test clearance on opening away from the sole. If two
                # phalanges encircle a post they cannot withdraw even
                # when the static hand and every knuckle are clear.
                rays = torch.lerp(base_joint[:,:,None],J[:,:,None],along[None,None,:,None])
                def exit_clear(x):
                    u,v,z = x.unbind(-1)
                    outside = torch.maximum(-p.runner_rear_extension_m-u,
                                       u-(length-p.runner_front_inset_m+p.toe_head_length_m))
                    edge = torch.maximum(outside,v.abs()-.00195)
                    return torch.maximum(edge,-z)
                guide = exit_clear(rays).amin(2)
                risk = ((guide-minimum*.93).clamp_max(0)/.0017).square()
                exit_cost += risk.sum(1)*min(2.6,.43+3.*fstep)
                guard = (exit_clear(hand)+.00045).clamp_max(0)
                exit_cost += (.065*(guard/.0013).square().sum(1)+
                              .91*(guard.amin(1)/.0014).square())*min(1.,.13+1.4*fstep)
            total = (hold+touch+prior+finger_gap+posture+exit_cost+image_weight*sensor+
                     penetration*min(2.8,.1+4.3*fstep))
            if it==steps:
                break
            total.sum().backward()
            opt.param_groups[0]['lr'] = .090*(.023+.977*np.cos(.5*np.pi*fstep)**2)
            opt.step()
        order = total.detach().argsort()
        def values(x):
            return x.detach()[order].cpu().numpy()
        return dict(position=values(P),rotation=values(Q),fingers=values(rot),score=values(total),
                    gap=values(closest),skin=values(hand),normal=values(normal),
                    penetration=values(signed.amin(1)),opposition=values(thumb),
                    touch=values(part),bones=values(depth.amin(1)),prior=values(prior),posture=values(posture),withdrawal=values(exit_cost),sensor=values(sensor),
                    candidate_id=order.detach().cpu().numpy())


def point_to_triangle_minimum(points, triangles):
    """Unsigned distances over finite triangular faces, including edge cases."""
    import torch
    a,b,c = triangles.unbind(1)
    u,v = b-a,c-a
    dot = lambda x,y:(x*y).sum(-1)
    norm = torch.linalg.cross(u,v)
    norm_sq = dot(norm,norm)
    edge = ((a,b-a),(b,c-b),(c,a-c))
    scores = []
    for p in points.split(max(64, 500000//len(a))):
        x = p[:,None]
        r = x-a
        sign = dot(r,norm)
        proj = r-(sign/norm_sq.clamp_min(1.e-21))[...,None]*norm
        beta = dot(torch.linalg.cross(proj,v.expand_as(proj)),norm)
        gamma = dot(torch.linalg.cross(u.expand_as(proj),proj),norm)
        ok = (norm_sq>1.e-21)&(beta>=0)&(gamma>=0)&(beta+gamma<=norm_sq)
        sq = torch.where(ok,sign.square()/norm_sq.clamp_min(1.e-21),torch.inf)
        for q,w in edge:
            t = (dot(x-q,w)/dot(w,w).clamp_min(1.e-17)).clamp(0,1)
            sq = torch.minimum(sq,(x-q-t[...,None]*w).square().sum(-1))
        scores.append(sq.amin(-1).sqrt())
    return torch.cat(scores)


def segment_hits_mesh(a,b,faces):
    """Finite segment intersections with a static or a per-sample material mesh."""
    import torch
    if faces.ndim not in (3,4) or (faces.ndim==4 and len(faces)!=len(a)):
        raise ValueError('Material surfaces must be fixed or sampled at every pose')
    tri_lo,tri_hi = faces.amin(-2),faces.amax(-2)
    if faces.ndim==4:
        tri_lo,tri_hi = tri_lo[:,None],tri_hi[:,None]
    lo,hi = torch.minimum(a,b),torch.maximum(a,b)
    mask = ((hi[...,None,:]>=tri_lo)&(lo[...,None,:]<=tri_hi)).all(-1)
    idx,chain,f = torch.where(mask)
    r,x = b[idx,chain]-a[idx,chain],a[idx,chain]
    p,q,h = (faces[f] if faces.ndim==3 else faces[idx,f]).unbind(1)
    u,v = q-p,h-p
    dot = lambda s,t:(s*t).sum(-1)
    k = torch.linalg.cross(r,v)
    det = dot(u,k)
    inv = torch.where(det.abs()>1.e-13,1./det,0.)
    w = x-p
    beta = dot(w,k)*inv
    cross = torch.linalg.cross(w,u)
    gamma = dot(r,cross)*inv
    tau = dot(v,cross)*inv
    hit = (inv!=0)&(beta>=0)&(gamma>=0)&((beta+gamma)<=1.)&(tau>=0)&(tau<=1.)
    result = torch.zeros(a.shape[:2],device=x.device,dtype=torch.bool)
    result[idx[hit],chain[hit]] = True
    return result


def upper_sign_faces(faces, sections):
    """Close the occupancy volume only. Keep the real faces for distances.

    The six-node rings have a bottom seam at the sole and an open collar.
    A separate tongue overlaps the instep. An oblique ray through an open
    seam or that extra sheet can otherwise assign negative distance to
    points beyond the outside of the shoe. No virtual cap is used for
    segment tests or for the closest point.
    """
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or sections < 2:
        raise ValueError("Expected the triangles of a ring upper")
    shell = faces[(faces < 6*sections).all(1)]

    def edges(tri):
        a = np.concatenate([tri[:, [0,1]], tri[:, [1,2]], tri[:, [2,0]]])
        return np.unique(np.sort(a, axis=1), axis=0, return_counts=True)

    pairs, counts = edges(shell)
    boundary = set(map(tuple, pairs[counts == 1]))
    closing = []
    for i in range(sections-1):
        for side in (0, 3):
            a = 6*i+side
            if (a, a+6) in boundary and (a+1, a+7) in boundary:
                closing.extend([[a, a+1, a+7], [a, a+7, a+6]])
    if closing:
        shell = np.vstack([shell, np.asarray(closing, dtype=faces.dtype)])
    if not len(shell) or np.any(edges(shell)[1] != 2):
        raise ValueError("Bad upper topology for occupancy test")
    return shell


def flex_surface_distance(points, faces, limit=.012, *, sign_faces=None):
    """Signed distance to the moving closed upper, truncated away from contact.

    The fitted opening bends with the shin. A neutral occupancy grid cannot
    be used to accept a moving finger. Cull by a point-to-box lower bound,
    measure on finite triangles, and count crossings of a non-axial ray.
    Both inputs are B x N x [3 x] 3, in the same metric coordinate system.
    """
    import torch
    if points.ndim!=3 or faces.ndim!=4 or len(faces)!=len(points) or limit<=0:
        raise ValueError('Expected one moving upper per point set and a positive band')
    p = points[:,:,None]
    low,high = faces.amin(2)[:,None],faces.amax(2)[:,None]
    near = ((p+limit>=low)&(p-limit<=high)).all(-1)
    i,j,k = torch.where(near)
    a,b,c = faces[i,k].unbind(1)
    x = points[i,j]
    dot = lambda s,t:(s*t).sum(-1)
    u,v = b-a,c-a
    n = torch.linalg.cross(u,v)
    nn = dot(n,n)
    r = x-a
    d = dot(r,n)
    inside = ((nn>1.e-20)&(dot(torch.linalg.cross(r,v),n)>=0)&
              (dot(torch.linalg.cross(u,r),n)>=0)&
              (dot(torch.linalg.cross(c-b,x-b),n)>=0))
    dsq = torch.where(inside,d.square()/nn.clamp_min(1.e-20),torch.inf)
    for q,w in ((a,u),(b,c-b),(c,-v)):
        w0 = (dot(x-q,w)/dot(w,w).clamp_min(1.e-20)).clamp(0.,1.)
        dsq = torch.minimum(dsq,(x-q-w0[:,None]*w).square().sum(-1))
    idx = i*points.shape[1]+j
    mins = points.new_full(points.shape[:2],limit**2)
    mins.view(-1).scatter_reduce_(0,idx,dsq,reduce='amin')
    if sign_faces is not None:
        if (sign_faces.ndim != 4 or len(sign_faces) != len(points) or
                sign_faces.shape[-2:] != (3,3)):
            raise ValueError("Expected closed occupancy triangles at each time")
        faces = sign_faces
        high = faces.amax(2)[:,None]
    # Shear into ray coordinates. Moving along the ray now changes only
    # y. The asymmetric half-open edge rule counts a shared edge once.
    def shear(t):
        return torch.stack([t[...,0]-.173173*t[...,1],t[...,2]+.093271*t[...,1]],-1)
    proj,xy = shear(faces),shear(points)
    mask = ((xy[:,:,None]>=proj.amin(2)[:,None])&
            (xy[:,:,None]<=proj.amax(2)[:,None])).all(-1)
    i,j,k = torch.where(mask&(p[...,1]<high[...,1]))
    q = proj[i,k]-xy[i,j,None]
    r = q.roll(-1,1)
    side = q[...,0]*r[...,1]-q[...,1]*r[...,0]
    # Lexicographic infinitesimal perturbation of queries on triangle edges.
    edge = (r[...,1]<q[...,1])|((r[...,1]==q[...,1])&(r[...,0]>q[...,0]))
    pos = (side>0)|((side==0)&edge)
    den = side.sum(1)
    num = (side.roll(-1,1)*(faces[i,k,:,1]-points[i,j,1,None])).sum(1)
    cross = (pos.all(1)|(~pos).all(1))&(den*num>0)
    count = torch.zeros_like(mins,dtype=torch.int32)
    count.view(-1).scatter_add_(0,i*points.shape[1]+j,cross.to(torch.int32))
    return torch.where((count&1).bool(),-mins.sqrt(),mins.sqrt())


def check_source_grasps(track,z,cfg,grid,sub=5,device='cuda'):
    """Evaluate the skinned, time-interpolated fingers against the mounted solids."""
    import torch
    from .exposure_body_fit import primary
    from .exposure_action_refiner import support_frame
    from .exposure_body_review import surface_batches
    from .programme_world_motion import ProgrammeMotion
    from .body_prior import SMPLX_MODEL

    if sub<1:
        raise ValueError('Grasp sampling must include every exposure')
    if 'assembly_sha256' in z and str(grid['assembly_sha256'])!=str(z['assembly_sha256']):
        raise ValueError('Different equipment')
    motion = ProgrammeMotion.from_exposures(track,z)
    t = motion.times
    first = primary(track)
    hands = []
    with np.load(SMPLX_MODEL) as file:
        weights = file['weights']
        template = file['v_template']+file['shapedirs'][:,:,:10]@z['betas']
        for k in range(2):
            hands.append(palm_skin(template,z['rest'],k,weights))
    ix = np.concatenate([a[0] for a in hands])
    tensor = lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
    moving = 'skate_upper_coefficients' in z
    field = BootDistance(boot_field(z,step=float(grid['pitch']),rigid_only=True)
                         if moving else grid,device)
    mesh = tensor(boot_in_mount(z,0)[z['skate_mesh_faces']])
    labels = z['skate_mesh_parts']
    upper_ids = np.flatnonzero(labels=='upper')
    rigid = mesh[labels!='upper'] if moving else mesh
    # Keep an upper test for fingers and forearms even when only the
    # rigid web is relevant to the grip distance.
    upper = []
    if moving:
        ids = np.unique(z['skate_mesh_faces'][upper_ids])
        sign_idx = np.searchsorted(ids, upper_sign_faces(
            z['skate_mesh_faces'][upper_ids], int(z['skate_upper_rings'])))
        sign_tri = torch.as_tensor(sign_idx, device=device, dtype=torch.long)
        for k in (0,1):
            coeff = tensor(z['skate_upper_coefficients'][:,k])
            basis = tensor(z['skate_upper_basis_local_m'][k]@z['shoe_mount_basis'][k])
            neutral = tensor(boot_in_mount(z,k)[ids])
            idx = np.searchsorted(ids,z['skate_mesh_faces'][upper_ids])
            upper.append((coeff,basis,neutral,torch.as_tensor(idx,device=device)))
    finger_groups = []
    for h in (0,1):
        label = hands[h][1]-25-15*h
        group = np.where((label>=0)&(label<15),label//3,5)
        finger_groups.append(torch.as_tensor(group,device=device))
    web = {}
    x = mesh[:,:,0].mean(1)
    for end,parts,keep in [
        ('toe_web',['steel_runner','toe_pick_head','front_nose_post','front_post'],
            x>.60*float(z['skate_dimensions_m'][0])),
        ('middle_web',['steel_runner','front_post'],(x>.26*float(z['skate_dimensions_m'][0]))&
                                                     (x<.86*float(z['skate_dimensions_m'][0]))),
        ('rear_web',['steel_runner','rear_post'],x<.40*float(z['skate_dimensions_m'][0]))]:
        tri = mesh[tensor(np.isin(labels,parts)).bool()&keep]
        verts = torch.unique(tri.flatten(0,1),dim=0)
        web[end] = (tri,verts,(tri-tri.roll(1,1)).norm(dim=-1).amax())
    spans = []
    for n,spec in enumerate(cfg['grips']):
        if not spec['target'].endswith('web'):
            continue
        lo,hi = support_frame(track, spec)
        a,d = support_frame(track,dict(pts_range=spec['approach_pts']))
        h,k = 'LR'.index(spec['hand']),'LR'.index(spec['side'])
        spans.append((n,a,lo,hi,d,h,k,spec['target']))
    grid_i = np.unique(np.concatenate([np.arange(a*sub,d*sub+1) for _,a,_,_,d,*_ in spans]))
    times = np.interp(grid_i/sub, np.arange(len(t)),t)
    result = []
    with torch.no_grad():
        for i,skin,sample in surface_batches(motion,z,times,batch=32,selection=ix,device=device):
            r = grid_i[i:i+len(skin)]
            for n,a,l,u,d,h,k,tag in spans:
                take = (r>=a*sub)&(r<=d*sub)
                if not take.any():
                    continue
                J = sample['joints'][take]
                B = sample['rotations'][take,7+k] @ z['shoe_mount_basis'][k]
                def local(x):
                    return tensor((x-J[:,7+k,None])@B+z['shoe_anchor_local_m'][k])
                pose = local(J)
                V = local(skin[take])
                both = V.split([len(hands[0][0]),len(hands[1][0])],dim=1)
                V = both[h]
                # Actual contact distances to the steel region, distinct
                # from an incidental touch on the textile boot upper.
                faces,verts,max_edge = web[tag]
                # Separate upper bounds for all five digits and the palm.
                group = finger_groups[h][None].expand(len(V),-1)
                bound = torch.cdist(V,verts).amin(-1)
                limits = V.new_full((len(V),6),torch.inf)
                limits.scatter_reduce_(1,group,bound,reduce='amin')
                close = bound<=limits.gather(1,group)+max_edge+.00009
                dist = bound.clone()
                if close.any():
                    dist[close] = point_to_triangle_minimum(V[close],faces)
                limits.scatter_reduce_(1,group,dist,reduce='amin')
                gap = field(V)
                fingers = 25+15*h+np.arange(15)
                starts = pose[:,np.r_[z['parents'][fingers],18+h]]
                ends = pose[:,np.r_[fingers,20+h]]
                seg = segment_hits_mesh(starts,ends,rigid)
                if moving:
                    coeff,basis,neutral,tri = upper[k]
                    it = r[take]//sub
                    w = tensor((r[take]%sub)/sub)[:,None]
                    val = torch.lerp(coeff[it],coeff[np.minimum(it+1,len(coeff)-1)],w)
                    upper_vertices = neutral+torch.einsum('bk,kvc->bvc',val,basis)
                    upper_mesh = upper_vertices[:,tri]
                    seg |= segment_hits_mesh(starts,ends,upper_mesh)
                    # Truncation at 12 mm only applies outside the contact band.
                    shell = flex_surface_distance(V,upper_mesh,sign_faces=upper_vertices[:,sign_tri])
                    gap = torch.minimum(gap,torch.where(shell<.012,shell,torch.inf))
                signed = gap.amin(1)
                chain = seg[:,:15].any(1)
                forearm = seg[:,-1]
                opposing = torch.cdist(both[0],both[1]).amin((1,2))
                keys = ['steel_gap_mm','solid_clearance_mm','hand_vertex_distance_mm',
                        'finger_bone_hit','forearm_hit','vertices_beyond_3mm',
                        'index_mm','middle_mm','little_mm','ring_mm','thumb_mm','palm_mm']
                data = torch.cat([torch.stack([dist.amin(1)*1000,signed*1000,opposing*1000,
                                  chain.float(),forearm.float(),(gap<-.003).float().sum(1)],1),
                                  limits*1000],1).cpu().numpy()
                for pt,values in zip(r[take],data):
                    j0 = int(pt//sub)
                    result.append(dict(grip=n,hand='LR'[h],foot='LR'[k],target=tag,
                           phase='hold' if l*sub<=pt<=u*sub else ('approach' if pt<l*sub else 'release'),
                           state=j0,frame=int(track.frame[first[j0]]),pts=int(track.pts[first[j0]]),
                           numerator=int(pt%sub),denominator=sub,
                           **{key:round(float(value),5) for key,value in zip(keys,values)}))
    return result



def _transfer_arms(motion, packet, times, local, windows, field, *,
                   device='cuda', steps=(96,130,125), log=None, face_windows=()):
    """Free approach and release with continuous arm motion in a turning frame.

    For each event use the arm observed on the approach as the prior. Do
    not latch to a blade until the observed hold. Phase is increasing toward
    first/last contact on both sides. Rigid lengths, no moving the skate.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.interpolate import CubicSpline
    from .programme_world_motion import evaluate_fk
    from .exposure_body_review import surface_batches
    from .body_prior import SMPLX_MODEL
    def t(x):
        return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32)
    def ind(x):
        return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.long)
    if not windows:
        return
    n, ns = len(windows), len(windows[0][0])
    flat = np.concatenate([k[0] for k in windows])
    hand = np.repeat([k[1] for k in windows], ns)
    foot = np.repeat([k[2] for k in windows], ns)
    x = times[flat]
    duration = np.abs(np.diff(x.reshape(n,ns),axis=1))
    dt = t(duration)[:,:,None]
    speed = lambda a:torch.diff(a.reshape(n,ns,-1),dim=1)/dt
    accel = lambda a:2*torch.diff(speed(a),dim=1)/(dt[:,1:]+dt[:,:-1])
    J, R, _, _ = evaluate_fk(motion.xyz(x),local[flat],packet,packet["mount_local_m"])
    N = len(flat)
    ids = np.arange(N)
    arm = hand[:,None]+[16,18,20]
    upper = t(J[ids,16+hand])
    origin = t(J[ids,7+foot])
    bodyR = t(R[ids,13+hand])
    B = t(R[ids,7+foot]@packet['shoe_mount_basis'][foot])
    anchor = t(packet['shoe_anchor_local_m'][foot])
    rest = packet['rest'][arm]
    bone = t(np.diff(rest,axis=1))
    ref = t(R[ids[:,None],arm])
    u0 = t(local[flat[:,None],arm])
    pp = t(J[ids[:,None],arm[:,1:]])
    finger = 25+hand[:,None]*15+np.arange(15)
    other = 25+(1-hand[:,None])*15+np.arange(15)
    # Each actual hand is skinned with its own evolving finger pose.
    # Posture of the extended fingers is not copied from the closed grasp.
    with np.load(SMPLX_MODEL) as model:
        w = model['weights']
        v = model['v_template']+model['shapedirs'][:,:,:10]@packet['betas']
        groups = [palm_skin(v,packet['rest'],h,w)[0] for h in [0,1]]
    count = max(map(len,groups))
    keep = np.stack([np.resize(g,count) for g in groups])
    unique, back = np.unique(flat, return_inverse=True)
    probes, remap = np.unique(keep.ravel(),return_inverse=True)
    mesh = np.concatenate([v for _,v,_ in surface_batches(motion,packet,times[unique],
                                                          selection=probes)])
    mesh = mesh[back[:,None],remap.reshape(2,count)[hand]]
    relative = t((mesh-J[ids,20+hand,None])@R[ids,20+hand])
    bones = J[ids[:,None],finger]
    bases = J[ids[:,None],packet['parents'][finger]]
    interp = np.linspace(0,1,22)
    lines = bases[:,:,None]+(bones-bases)[:,:,None]*interp[None,None,:,None]
    line = t((lines.reshape(N,-1,3)-J[ids,20+hand,None])@R[ids,20+hand])
    ph = t((bones-J[ids,20+hand,None])@R[ids,20+hand])
    other_fingers = t(J[ids[:,None],other])
    head = t(J[:,15])
    # The cranial pivot is close to the jaw. A finger may be well away
    # from this joint yet pass through the upper part of the skull.
    # Evaluate the rotating head frame for every interstitial arm sample.
    if face_windows:
        if min(face_windows)<0 or max(face_windows)>=n:
            raise ValueError('Unknown head passage')
        face_id = ind(np.flatnonzero(np.isin(ids//ns,face_windows)))
        face_axes = t(R[:,15])[face_id]
        face_centre = head[face_id] + face_axes@t([-.005,.038,-.004])
        face_radii = t([.092,.112,.118])
        fore_samples = t(np.linspace(0.,1.,15))[None,:,None]
    palm_axis = t(J[ids,21-hand])
    side = t(np.array([.007,.0056,.0044]*4+[.008,.007,.0059]))
    side = side.repeat_interleave(len(interp))
    # Retain which side of the narrow steel each part of a finger is
    # wrapped around. It may cross the web only around the ends or below
    # the rocker. Unsigned closest-point penalties can jump straight
    # through a thin blade when withdrawing from a two-hand catch.
    line0 = t((lines.reshape(N,-1,3)-J[ids,7+foot,None])) @ B+anchor[:,None]
    reset = ind((np.arange(N)//ns)*ns+ns-1)
    polarity = torch.tanh(line0[reset,:,1]/.002)
    active = ((.115-t(np.abs(x-x.reshape(n,ns)[:,-1].repeat(ns))))/.050).clamp(0,1)
    steel = np.isin(packet['skate_mesh_parts'],['steel_runner','toe_pick_head'])
    runner = boot_in_mount(packet,0)[np.unique(packet['skate_mesh_faces'][steel])]
    x0,x1 = runner[:,0].min(),runner[:,0].max()
    half = float(np.median(np.abs(runner[:,1])))
    # Both hands may be withdrawing from one blade at the same instant.
    # Match at the same time, including between source exposures.
    lookup = {(int(k),int(h)):i for i,(k,h) in enumerate(zip(flat,hand))}
    other_id = ind([lookup.get((int(k),int(1-h)),-1) for k,h in zip(flat,hand)])
    both_move = other_id>=0
    # Local velocities include fast whole-body rotations only through the
    # measured clavicle. Controls vanish inside the hold.
    prior = np.zeros((n,ns,9))
    t0 = np.linspace(0,1,ns)
    for z,(grid,num) in enumerate(zip([13,25,49],steps)):
        if num<=0:
            continue
        knots = np.linspace(0,1,grid)
        coeff = t(CubicSpline(knots,np.eye(grid),axis=0,bc_type='clamped')(t0))
        curve = torch.nn.Parameter(t(CubicSpline(t0,prior,axis=1)(knots)))
        scales = t([.082,.102,.26])[None,:,None]
        def poses():
            par = coeff @ curve
            theta = par.reshape(N,3,3)*scales
            Q = axis_angle_to_matrix(theta) @ ref
            parent = torch.cat([bodyR[:,None],Q[:,:2]],1)
            U = parent.transpose(-1,-2)@Q
            delta = (Q[:,:2]@bone[...,None]).squeeze(-1)
            pos = upper[:,None]+delta.cumsum(1)
            return par,Q,U,pos
        def loss():
            par,Q,U,pos = poses()
            # For the final controls allow a wrist to come into actual skin
            # contact, but require a margin along every phalanx.
            wrist = pos[:,1]
            L = Q[:,2].transpose(1,2)@B
            O = ((wrist-origin)[:,None]@B)[:,0]+anchor
            p0 = O[:,None]+line@L
            p1 = O[:,None]+relative@L
            gap = field(torch.cat([p0,p1],1))
            ext = (gap[:,:line.size(1)]-side).clamp_max(0)
            skin = (gap[:,line.size(1):]+[.0006,.0007,.0008][z]).clamp_max(0)
            sigma = [.003,.0011,.00045][z]
            guard = ((ext.amin(1)/sigma).square()+.08*(ext/sigma).square().sum(1))
            guard += .39*(skin.amin(1)/sigma).square()+.015*(skin/sigma).square().sum(1)
            # On leaving a blade a hand goes around the post and upper,
            # including in the very short release. Keep a clearance round
            # the extended forefinger before closing the last few mm.
            separation = (p1[...,2]-.04).clamp_min(0).clamp_max(.06)
            width = .045+separation*.5
            hull = (p1[...,1].abs()-width)
            top = (.021-p1[...,2])
            left = -.010-p1[...,0]
            right = p1[...,0]-float(packet['skate_dimensions_m'][0])-.008
            bound = torch.maximum(torch.maximum(top,hull),torch.maximum(left,right))
            guard += [1.,.4,0.][z]*((bound.amin(1)+.004).clamp_max(0)/.008).square()
            axial = torch.maximum(x0-p0[...,0],p0[...,0]-x1)
            lateral = polarity*p0[...,1]-half
            safe = torch.maximum(torch.maximum(axial,-p0[...,2]),lateral)
            # Wait for an actual opening. Forcing the whole hand to
            # one side would invert the thumb of an opposing grasp.
            err = torch.minimum(safe-.65*side,safe.new_zeros(()))
            avoid = ((err.amin(1)/sigma).square()+.05*(err/sigma).square().sum(1))
            guard += [.65,1.,1.][z]*active*avoid
            # Barriers for the other hand, face and forearm.
            xyz = wrist[:,None]+ph@Q[:,2].transpose(1,2)
            peer = torch.where(both_move[:,None,None],xyz[other_id],other_fingers)
            peer_palm = torch.where(both_move[:,None],wrist[other_id],palm_axis)
            near = torch.cdist(xyz,peer).amin((1,2))
            guard += ((near-.017).clamp_max(0)/.0021).square()
            guard += (((wrist-peer_palm).norm(dim=1)-.052).clamp_max(0)/.006).square()
            pair = torch.where(both_move)[0]
            # Distances near zero must not use the squared norm identity
            # in world coordinates, which loses precision on a large rink.
            if pair.numel():
                a0 = p1[pair,::5]
                b0 = p1[other_id[pair],::5]
                sep = torch.cdist(a0,b0,compute_mode='donot_use_mm_for_euclid_dist').amin((1,2))
                guard[pair] += ((sep-.0042).clamp_max(0)/.00083).square()
            guard += (((xyz-head[:,None]).norm(dim=-1).amin(1)-.089).clamp_max(0)/.012).square()
            guard += (((pos[:,0]-head).norm(dim=-1)-.110).clamp_max(0)/.015).square()
            if face_windows:
                q = face_id
                glove = wrist[q,None] + relative[q]@Q[q,2].transpose(1,2)
                forearm = wrist[q,None] + (pos[q,0]-wrist[q])[:,None]*fore_samples
                def clear(samples,pad):
                    p = (samples-face_centre[:,None])@face_axes
                    d = (p/(face_radii+pad)).norm(dim=-1).amin(1)
                    return ((1.-d).clamp_min(0)*.1/[.009,.004,.0025][z]).square()
                guard[q] += clear(glove,.002)+clear(forearm,.034)
            # Preserve the visual fit. Smooth the *angle and speed* rather
            # than forcing nearly straight 3D Cartesian hand trajectories.
            diff = pos-pp
            stay = (diff/t([.025,.028])[None,:,None]).square().sum()
            stay += .27*((U-u0)/.23).square().sum()
            smooth = .035*(speed(U)/10.).square().sum()+.105*(accel(U)/235.).square().sum()
            rate = speed(Q).view(n,ns-1,3,9).norm(dim=-1)*.70710678
            smooth += .33*((rate-23.).clamp_min(0)/4.).square().sum()
            smooth += .20*(speed(diff)/1.6).square().sum()+.15*(accel(diff)/116.).square().sum()
            # Avoid imparting a large velocity just outside the hold.
            rel = speed(O)
            smooth += .32*((rel.norm(dim=-1)-6.).clamp_min(0)/1.35).square().sum()
            return (stay+smooth+guard.sum())/ns
        opt = torch.optim.LBFGS([curve],lr=1.,history_size=25,max_iter=num,tolerance_grad=1.e-7,
                                tolerance_change=1.e-10,line_search_fn="strong_wolfe")
        # Hard two-end conditions. Suppress a derivative discontinuity
        # without freezing the last few milliseconds before contact.
        coeff[:,[0,-1]] = 0.
        def closure():
            opt.zero_grad(set_to_none=True)
            y=loss()
            y.backward()
            return y
        before = float(opt.step(closure).detach())
        with torch.no_grad():
            after = float(loss())
            if not np.isfinite(after):
                raise ValueError('Invalid grasp motion')
            prior,new,U,pos = poses()
            prior = prior.cpu().numpy()
            stats = dict(stage=z,before=before,after=after,
                         max_wrist_shift_mm=float((pos-pp).norm(dim=2).amax()*1000))
            if log is not None:
                log.append(stats)
            print('transfer',stats,flush=True)
    local[flat[:,None],arm] = U.detach().cpu().numpy()



def contact_motion(track, packet, cfg, field, *, sub=8, padding=10,
                   steps=(96,130,125), device='cuda'):
    """Interpolate a closed material grip with the same angular FK at all times.

    The angular correction is recorded on the exact nonuniform motion
    timeline. Native poses own the sensor samples including hand approaches.
    All contact corrections are C1 at the window boundary and zero at
    exposures. Only the two upper arms, forearms and hands can change.
    """
    from .exposure_action_refiner import support_frame
    from .programme_world_motion import ProgrammeMotion, quat_matrices, align_quaternion_signs
    from .programme_held_pose import place_chain
    from scipy.spatial.transform import Rotation
    from scipy.interpolate import CubicSpline

    if sub<2 or padding<4 or not any(steps):
        raise ValueError('Need at least four states before a grasp and interstitial samples')
    if 'contact_curve_ns' in packet:
        raise ValueError('Use the original native contact solve as input')
    motion = ProgrammeMotion.from_exposures(track,packet)
    axis = packet['motion_state_ns']
    t = motion.times
    ranges = []
    active = np.zeros(len(axis)-1, dtype=bool)
    for k,g in enumerate(cfg['grips']):
        if not g['target'].endswith('web'):
            continue
        a,b = support_frame(track,g)
        start,end = a-padding,b+padding
        if start<2 or end>len(axis)-3:
            raise ValueError('Check the two motion boundaries of the grasp')
        active[start:end] = True
        ranges.append((a,b,'LR'.index(g['hand']),'LR'.index(g['side']),k))
    ids = np.flatnonzero(active)
    step = np.diff(axis)[ids]
    clock = np.unique(np.r_[axis[ids[0]-2:ids[-1]+4],
            (axis[ids,None]+((step[:,None]*np.arange(1,sub)+sub//2)//sub)).ravel()])
    time = clock/1.e9
    local = quat_matrices(motion.rot(time))
    centre = motion.xyz(time)
    windows = []
    info = []
    used = np.zeros((len(time),2),dtype=bool)
    for a,b,hand,foot,k in ranges:
        lo,hi = np.searchsorted(clock,axis[[a,b]])
        if used[lo-padding*sub:hi+padding*sub+1,hand].any():
            raise ValueError('Overlapping approaches on one hand')
        used[lo-padding*sub:hi+padding*sub+1,hand] = True
        c = np.arange(lo,hi+1)
        v=motion(time[c])
        J,R=v['joints'],v['rotations']
        parent = R[:,7+foot]
        B = parent@packet['shoe_mount_basis'][foot]
        W = J[:,20+hand]-J[:,7+foot]
        # The rigid template is solved first on all native exposures.
        # Recover the actually installed transform, retaining the sign of
        # the wrist frame through a turn.
        trans = np.median((W[::sub,None]@B[::sub])[:,0],axis=0)
        rot = Rotation.from_matrix(B[::sub].transpose(0,2,1)@R[::sub,20+hand]).mean().as_matrix()
        target = J[:,7+foot]+B@trans
        err = np.linalg.norm(J[:,20+hand]-target,axis=1)
        if np.max(err[::sub])>.0002:
            raise ValueError(f'Incomplete grip at native motion states ({k}, {err[::sub].max()})')
        y = local[c].copy()
        arm = (16+hand,18+hand,20+hand)
        place_chain(packet,centre[c],y,arm,target,B@rot,J[:,18+hand])
        ii = np.flatnonzero(np.arange(len(c))%sub!=0)
        local[c[ii,None],arm] = y[ii[:,None],arm]
        for edge,d in [(lo,1),(hi,-1)]:
            take = edge+np.arange(-padding*sub,1)*d
            windows.append((take,hand,foot))
        info.append(dict(grip=k,original_wrist_error_mm=(1000*np.percentile(err,[50,95,100])).tolist()))
    face_windows = [2*i+side for i,(*_,k) in enumerate(ranges)
                    for side,phase in enumerate(('approach','release'))
                    if phase in cfg['grips'][k].get('head_passage',())]
    _transfer_arms(motion,packet,time,local,windows,field,device=device,
                   steps=steps,log=info,face_windows=face_windows)
    data = dict(packet)
    joints=np.arange(16,22)
    q = Rotation.from_matrix(local[:,joints].reshape(-1,3,3)).as_quat().reshape(len(time),len(joints),4)
    ref = motion.rot(time)[:,joints]
    q *= np.where((q*ref).sum(-1,keepdims=True)<0,-1.,1.)
    native = np.searchsorted(clock,axis)
    take = (axis>=clock[0])&(axis<=clock[-1])
    old = data['local_quaternion'].copy()
    old[np.ix_(take,joints)] = q[native[take]]
    data['local_quaternion'] = align_quaternion_signs(old)
    base = ProgrammeMotion.from_exposures(track,data)
    reference = base.rot(time)[:,joints]
    # Keep the original interpolator unchanged on unrelated intervals.
    delta = q*np.linalg.norm(reference,axis=2,keepdims=True)-reference
    weight = np.tile(used,(1,3))
    delta[~weight] = 0.
    delta[native[take]] = 0.
    rate = np.zeros_like(delta)
    for h in [0,1]:
        for part in np.split(np.flatnonzero(used[:,h]), np.flatnonzero(
                np.diff(np.flatnonzero(used[:,h]))>1)+1):
            if not len(part):
                continue
            sel = np.arange(h,6,2)
            it = np.ix_(part,sel)
            rate[it] = CubicSpline(time[part],delta[it],axis=0,bc_type='clamped')(time[part],1)
    data.update(contact_curve_ns=clock,contact_curve_joints=joints,
                contact_curve_root_delta=np.zeros((len(clock),3)),
                contact_curve_root_rate=np.zeros((len(clock),3)),
                contact_curve_quat_delta=delta,contact_curve_quat_rate=rate,
                grasp_motion_json=np.asarray(json.dumps(info)))
    revised = ProgrammeMotion.from_exposures(track,data)
    np.testing.assert_allclose(base.rot(t),revised.rot(t),rtol=0,atol=1e-10)
    return data


def brace_field(packet, model, samples, surface, side, ids, *, pitch=.0015):
    """Reconstruct transverse support of the posed shank in its tibial frame.

    Intersect the median, posed mesh with planes orthogonal to the tibia.
    The envelope measures the same individual's skin. It is an optimisation
    proxy only, re-evaluate contact on the original articulated mesh.
    """
    from scipy.ndimage import gaussian_filter1d
    j = 4+side
    tibia = packet['rest'][7+side]-packet['rest'][j]
    length = np.linalg.norm(tibia)
    up = -tibia/length
    z = np.cross([1.,0.,0.],up)
    z /= np.linalg.norm(z)
    B = np.stack([np.cross(up,z),up,z],1)
    labels = model['weights'].argmax(1)
    tri = model['f']
    edges = np.unique(np.sort(tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    edges = edges[(labels[edges]==j).any(1)]
    vertices,idx = np.unique(edges,return_inverse=True)
    v = surface[ids[:,None],vertices]-samples['joints'][ids,j,None]
    pts = np.median(v@samples['rotations'][ids,j]@B,0)
    a,b = pts[idx.reshape(-1,2)].transpose(1,0,2)
    swap = a[:,1]>b[:,1]
    a[swap],b[swap] = b[swap].copy(),a[swap].copy()
    angle = np.arange(56)*np.pi/28
    normal = np.array([np.cos(angle),np.sin(angle)]).T
    low = np.array([-.135,-length-.013,-.135])
    top = np.array([.135,.042,.135])
    X,Y,Z = [np.arange(v,u,pitch) for v,u in zip(low,top)]
    samples = []
    for y in Y:
        take = (a[:,1]<=y)&(b[:,1]>y)
        u,v = a[take],b[take]
        if len(u)<5:
            samples.append(np.full(len(normal),np.nan))
            continue
        points = u+(v-u)*((y-u[:,1])/(v[:,1]-u[:,1]))[:,None]
        samples.append(np.max(points[:,[0,2]]@normal.T,0))
    heights = np.stack(samples)
    valid = np.isfinite(heights[:,0])
    if valid.sum() < .50*len(Y):
        raise ValueError('Insufficient shank sections')
    support = np.stack([np.interp(Y,Y[valid],d[valid]) for d in heights.T],1)
    support = gaussian_filter1d(support,.0025/pitch,axis=0)
    along = (np.stack(np.meshgrid(X,Z,indexing='ij'),-1)@normal.T).astype('f')
    values = np.stack([np.max(along-d.astype('f'),axis=-1) for d in support],1)
    return dict(origin=low,pitch=pitch,values=values,frame=B,stations=Y,heights=support,
                normals=normal,valid=valid,shank_length=length)


def fit_shank_hold(hand, grid, body, pose, rows, readings, *, steps=320, count=128, seed=37):
    """Select palm orientation and finger curls for a leg brace.

    Retain multiple branches. The same wrist and metacarpal positions have
    to explain the photographed hold in several directions. The approach
    and departure, and later wrist sliding, use the full motion solve.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    t = hand.t
    device = hand.eye.device
    rng = np.random.default_rng(seed)
    field = BootDistance(grid,device)
    B = grid['frame']
    length = grid['shank_length']
    h = hand.hand
    wrist = 20+h
    knee = 4+readings['side']
    centre = pose['joints'][rows,knee]
    arm = pose['joints'][rows,16+h]-centre
    forearm = pose['joints'][rows,18+h]-centre
    frame = pose['rotations'][rows,knee]@B
    shift = lambda x: (x[:,None]@frame)[:,0]
    shoulder,elbow = t(shift(arm)),t(shift(forearm))
    upper,lower = np.linalg.norm(np.diff(body['rest'][[16+h,18+h,wrist]],axis=0),axis=1)
    sign = 1-2*h
    # The initial seeds run around the complete cross section. Opposite
    # finger directions are tested before using any camera information.
    az = rng.uniform(-np.pi,np.pi,count)
    turn = rng.uniform(-np.pi,np.pi,count)
    radius = np.c_[np.cos(az),np.zeros(count),np.sin(az)]
    forward = np.cross(radius,[0.,1.,0.])*np.sin(turn)[:,None]
    forward[:,1] = -np.cos(turn)
    axes = np.stack([forward*sign,radius,np.cross(forward*sign,radius)],2)
    seed_R = t(axes)
    new = rng.uniform(-.09,.09,count)+readings['fraction']
    start = radius*.055
    start[:,1] = -new*length
    seed_P = t(start)-seed_R@t([.042*sign,-.016,0])
    ref = np.array([0.,-length*readings['fraction'],0.])
    obs = hand_views(hand, readings, rows, frame, centre, ref)
    optvar = torch.nn.Parameter(t(np.zeros((count,17,3))))
    orbit = readings.get('orbit')
    optvars = [optvar]
    if orbit:
        param_angle = torch.nn.Parameter(t(np.zeros(count)))
        optvars.append(param_angle)
        angle0 = t(rng.uniform(-1.04,1.04,count))
        down = t([0.,-1.,0.])
    optim = torch.optim.Adam(optvars,lr=.064)
    curl = hand.curl*.50
    curl[12:] = hand.curl[12:]*.73
    extension = t([.071*sign,-.020,-.002])
    parents = torch.tensor([0,1,2,0,4,5,0,7,8,0,10,11,0,13,14],device=device)
    width = t([[.008,.0059,.0045]]*4+[[.009,.0075,.0064]]).flatten()
    correction = getattr(hand,'correction',0.)
    eye = t(np.eye(5))
    for step in range(steps+1):
        phase = step/steps
        optim.zero_grad(set_to_none=True)
        P = seed_P+optvar[:,0]*.031
        Q = seed_R@axis_angle_to_matrix(optvar[:,1]*.74)
        rot = axis_angle_to_matrix(curl+hand.stdev*optvar[:,2:])
        j,v = hand.skin(rot)
        J = j@Q.transpose(1,2)+P[:,None]
        V = (v+correction)@Q.transpose(1,2)+P[:,None]
        palm = V[:,hand.patch].mean(1)
        direction = Q@hand.normal
        away = torch.nn.functional.normalize(palm*t([1.,0.,1.]),dim=-1)
        face = (direction*away).sum(1)
        signed = field(V)
        finger = signed[:,hand.finger].amin(2)
        distal = signed[:,hand.distal].amin(2)
        pad = signed[:,hand.patch]
        touch = (pad.mean(1)/.0038).square()+.4*(pad.amin(1)/.002).square()
        touch += (finger.clamp_min(0)/.0038).square().sum(1)
        touch += (distal.clamp_min(0)/.007).square().sum(1)
        touch += ((face+.94).clamp_min(0)/.085).square()
        parent = torch.cat([P[:,None],J],1)[:,parents]
        bone = field(torch.cat([J,.5*(J+parent)],1))
        barrier = .058*((signed+.0015).clamp_max(0)/.0016).square().sum(1)
        barrier += (((bone-width.repeat(2)).clamp_max(0)/.0016).square()).sum(1)
        tips = V[:,hand.distal].mean(2)
        space = torch.cdist(tips,tips)+eye
        barrier += ((space-.015).clamp_max(0)/.0025).square().sum((1,2))
        # Elbow is constrained by chain lengths but free to orbit the
        # shoulder-wrist line. Use the closest branch to the source pose.
        D = P[:,None]-shoulder
        d = D.norm(dim=-1).clamp_min(.01)
        u = D/d[:,:,None]
        centre0 = shoulder+u*((d*d+upper**2-lower**2)/(2.*d))[:,:,None]
        m = elbow-centre0
        bend = torch.nn.functional.normalize(m-u*(m*u).sum(-1,keepdim=True),dim=-1)
        r = (upper**2-(centre0-shoulder).square().sum(-1)).clamp_min(.0001).sqrt()
        E = centre0+bend*r[:,:,None]
        reach = ((d-upper-lower+.006).clamp_min(0)/.012).square().mean(1)
        forearm_dir = torch.nn.functional.normalize(P[:,None]-E,dim=-1)
        rdir = Q[:,:,0]*sign
        along = (forearm_dir*rdir[:,None]).sum(-1)
        reach += ((along-.45).clamp_max(0)/.225).square().mean(1)
        if orbit:
            # The visible elbow must orbit the real shoulder-to-wrist
            # line. Reusing the bend plane of an old fit biases the
            # selected grip when the elbow was behind the knee.
            side_axis = torch.linalg.cross(u,bend,dim=-1)
            beta = angle0+param_angle*.80
            target = (torch.cos(beta)[:,None,None]*bend+
                      torch.sin(beta)[:,None,None]*side_axis)
            E = centre0+target*r[:,:,None]
            f = torch.nn.functional.normalize(P[:,None]-E,dim=2)
            n = torch.nn.functional.normalize(torch.linalg.cross(
                down.expand_as(f),f,dim=-1),dim=2)
            gap = (-E*n).sum(-1)*orbit['sign']
            # The lower arm is free to rotate, with an opposite-side
            # constraint for the upper arm passing the raised thigh.
            upper_dir = E-shoulder
            proj = (upper_dir[...,[0,2]]*E[...,[0,2]]).sum(2).div(
                upper_dir[...,[0,2]].square().sum(2).clamp_min(1.e-7)).clamp(0.,1.)
            dist = (E-proj[:,:,None]*upper_dir)[...,[0,2]].norm(dim=-1)
            direction = (f*(Q[:,:,0]*sign)[:,None]).sum(2)
            lateral = (f*Q[:,:,2][:,None]).sum(2).abs()
            def guard(d,lo,sd):
                v = ((d-lo).clamp_max(0)/sd).square()
                return v.mean(1)+.08*v.amax(1)
            reach += guard(gap,.001*orbit['gap_mm'],.0036)
            reach += guard(dist,.071,.0076)
            reach += guard(direction,.49,.087)
            reach += .52*guard(-lateral,-.595,.117)
            reach += .65*(1.-direction).mean(1)+.26*(1.-torch.cos(beta))
        sensor = hand_errors(obs,P,Q,extension,E)
        shape = optvar[:,2:].square().sum((1,2))*.23
        prior = ((palm[:,1]+length*readings['fraction'])/.051).square()
        weight = orbit['weight'] if orbit else 2.4
        total = touch+barrier*(.08+min(phase*2.,1.75))+weight*sensor+prior+shape+reach
        if step==steps:
            break
        total.sum().backward()
        optim.param_groups[0]['lr'] = .078*(.015+.985*np.cos(.5*np.pi*phase)**2)
        optim.step()
    order = total.detach().argsort()
    def take(x):
        return x.detach()[order].cpu().numpy()
    return dict(position=take(P)@B.T,rotation=B@take(Q),fingers=take(rot),score=take(total),
                gap=take(finger),distal=take(distal),skin=take(V)@B.T,face=take(face),
                penetration=take(signed.amin(1)),bones=take(bone.amin(1)),sensor=take(sensor),
                reach=take(reach),palm=take(palm)@B.T,elbow=take(E)@B.T,
                candidate_id=order.cpu().numpy())


def brace_tracks(track, packet, cfg, library):
    """Per-phase wrist and finger references in the local leg frame."""
    from .exposure_action_refiner import support_frame
    from .programme_held_pose import blend_rotation, ease
    times = track.motion_axis().seconds
    tracks = {}
    for idx,entry in sorted(library.items()):
        h = cfg['braces'][idx]
        key = h['grip']
        spec = cfg['grips'][key]
        side = 'LR'.index(spec['side'])
        hand = 'LR'.index(spec['hand'])
        if int(entry['side'])!=side or int(entry['hand'])!=hand or int(entry['action'])!=key:
            raise ValueError('Mismatched brace')
        for k in ['assembly_sha256','binding_sha256']:
            if str(entry[k])!=str(packet[k]):
                raise ValueError('Different leg or boot fit')
        if not np.array_equal(h['pts_range'],entry['pts_range']):
            raise ValueError('Different brace phase')
        first,last = support_frame(track,spec)
        start,stop = support_frame(track,dict(pts_range=spec['approach_pts']))
        w = ease(np.interp(times,times[[start,first,last,stop]],[0.,1.,1.,0.]))
        lo,hi = support_frame(track,h)
        n = entry['choice']
        P = entry['position'][n]
        F = entry['fingers'][n]
        Q = entry['rotation'][n]
        axis = Q@np.array([0.,-1.,0.])
        P = P-.00165*axis
        if key not in tracks:
            repeat = lambda q:np.broadcast_to(q,(len(times),)+q.shape).copy()
            tracks[key] = dict(end=hi,hand=hand,side=side,ramp=w,T=repeat(P),R=repeat(Q),F=repeat(F))
        else:
            prev = tracks[key]
            if lo<=prev['end']:
                raise ValueError('Overlapping brace phases')
            a = ease(np.interp(times,times[[prev['end'],lo]],[0.,1.]))
            prev['T'] += (P-prev['T'])*a[:,None]
            prev['R'] = blend_rotation(prev['R'],Q,a[:,None])
            prev['F'] = blend_rotation(prev['F'],F,a[:,None,None])
            prev['end'] = hi
    return tracks


def place_braces(track,packet,cfg,library):
    """Initialise a filmed arm-tibia branch before the whole-motion solve.

    Changing the wrist alone can leave the elbow on the other side of a
    shin. Move the elbow on its two-link orbit, preserving both lengths.
    Keep all degrees of freedom in the subsequent coupled optimisation.
    """
    return _place_arms(track,packet,cfg,brace_tracks(track,packet,cfg,library))


def place_grasps(track,packet,cfg,library):
    """Initialise a full arm chain from a material grip, before joint fitting."""
    from .exposure_action_refiner import support_frame
    a = track.motion_axis().seconds
    tracks = {}
    for k,lib in library.items():
        g = cfg['grips'][k]
        i,j = support_frame(track,g)
        l,h = support_frame(track,dict(pts_range=g['approach_pts']))
        c = lib['choice']
        expand = lambda x:np.broadcast_to(x,(len(a),)+x.shape)
        side = int(lib['foot'])
        offset = lib['position'][c]-packet['shoe_anchor_local_m'][side]
        B = packet['shoe_mount_basis'][side]
        tracks[k] = dict(side=side,hand=int(lib['hand']),steel=True,
                         T=expand(B@offset),R=expand(B@lib['rotation'][c]),
                         F=expand(lib['fingers'][c]),
                         ramp=np.interp(a,a[[l,i,j,h]],[0.,1.,1.,0.]))
    return _place_arms(track,packet,cfg,tracks)


def grasp_orbit_scores(packet, joints, rotations, hand, side, candidates, *, samples=23, bins=40):
    """Rank a grasp across a complete hold before coupled fitting.

    At uniformly spaced states, enumerate possible elbow positions for
    each fixed grip. A short straight arm has essentially a single elbow
    position. Penalise wrist deviations, forearm torsion and the distance
    from the filmed branch. Retain original scores and all alternatives.
    """
    from .programme_held_pose import unit
    rest = packet["rest"]
    s, e, r = 16+hand, 18+hand, 20+hand
    la, lb = np.linalg.norm(np.diff(rest[[s, e, r]], axis=0), axis=-1)
    rows = np.unique(np.rint(np.linspace(0, len(joints)-1, samples)).astype(int))
    J, R = joints[rows], rotations[rows]
    B = R[:, 7+side] @ packet["shoe_mount_basis"][side]
    local = candidates["position"]-packet["shoe_anchor_local_m"][side]
    n = len(local)
    P = (J[:, 7+side, None]+local@B.transpose(0, 2, 1)).reshape(-1, 3)
    Q = (B[:, None] @ candidates["rotation"]).reshape(-1, 3, 3)
    A = np.repeat(J[:, s], n, axis=0)
    hint = np.repeat(J[:, e], n, axis=0)
    parent = np.repeat(R[:, packet['parents'][s]], n, axis=0)
    axis = unit(P-A)
    distance = np.linalg.norm(P-A, axis=-1)
    length = np.clip(distance, abs(la-lb)+1.e-6, la+lb-1.e-6)
    d = (la**2-lb**2+length**2)/(2*length)
    center = A+d[:, None]*axis
    radius = np.sqrt(np.maximum(la**2-d**2, 0.))
    x = np.eye(3)[np.argmin(np.abs(axis), axis=1)]
    right = unit(np.cross(axis, x))
    fwd = np.cross(right, axis)
    phi = np.arange(bins)*2*np.pi/bins
    orbit = fwd[:, None]*np.cos(phi)[None, :, None]+right[:, None]*np.sin(phi)[None, :, None]
    E = center[:, None]+orbit*radius[:, None, None]
    fore = unit(P[:, None]-E)@Q
    alignment = fore@unit(rest[r]-rest[e])
    cost = orbit_twist_cost(rest, hand, parent, A, E, P, Q)
    cost += ((E-hint[:, None])**2).sum(-1)/.131**2
    cost += 3.8*(1.-alignment)+(np.minimum(alignment-.51,0.)/.096)**2
    cost += (np.maximum(abs(fore[...,2])-.50,0.)/.097)**2
    best = cost.min(1) + (np.maximum(distance-la-lb, 0.)/.027)**2
    per_state = best.reshape(len(rows), n)
    return np.mean(per_state, axis=0)*.5 + np.percentile(per_state, 85, axis=0)*.5


def orbit_twist_cost(rest, hand, parent, shoulder, elbow, wrist, orientation):
    """Arm torsion at each point of the two-bone IK elbow orbit.

    The distal frame is fixed by the grasp. Evaluate both proximal roll and
    pronation, allowing the wrist to share some twist. Near a straight arm
    the bend plane is ill-conditioned and the previous branch has priority.
    """
    from .programme_world_ik import swing
    from .programme_held_pose import unit

    upper = elbow-shoulder[:, None]
    lower = wrist[:, None]-elbow
    normal = np.cross(upper, lower)
    strength = (np.linalg.norm(normal, axis=-1)/.020).clip(0., 1.)
    sign = 1-2*hand

    def basis(x, y):
        g = unit(x)*sign
        v = unit(y-(g*y).sum(-1, keepdims=True)*g)
        return np.stack([g, v, np.cross(g, v)], -1)

    a = rest[18+hand]-rest[16+hand]
    b = rest[20+hand]-rest[18+hand]
    upper_R = basis(upper, -normal*sign) @ basis(a, np.array([0., 1., 0.])).T
    q = np.broadcast_to((orientation@b)[:, None], lower.shape)
    lower_R = (swing(q.reshape(-1, 3), lower.reshape(-1, 3)).reshape(*upper_R.shape)
               @ orientation[:, None])

    def roll(m, limit, soft, relax=0.):
        x = m[..., 0, 0]
        angle = np.abs(np.arctan2(m[..., 2, 1]-m[..., 1, 2], m[..., 1, 1]+m[..., 2, 2]))
        bound = np.deg2rad(limit + relax*np.clip(.4-x, 0., 1.))
        return ((np.maximum(angle-bound, 0.)/np.deg2rad(soft))**2 + .25*angle**2) * np.clip((1.+x)*6.,0.,1.)

    return strength * (roll(parent[:, None].swapaxes(-1,-2) @ upper_R, 110., 12., 32.) +
                       roll(upper_R.swapaxes(-1,-2) @ lower_R, 103., 11., 12.))


def _place_arms(track,packet,cfg,tracks):
    from .programme_world_motion import ProgrammeMotion, quat_matrices, make_quat
    from .programme_held_pose import place_chain, blend_rotation, unit
    from .programme_world_ik import swing
    from scipy.ndimage import gaussian_filter1d
    a = ProgrammeMotion.from_exposures(track,packet)
    state = a(a.times)
    J,R = state['joints'],state['rotations']
    local = quat_matrices(packet['local_quaternion'])
    rest = packet['rest']
    for key,spec in tracks.items():
        k,h = spec['side'],spec['hand']
        i = np.flatnonzero(spec['ramp']>0)
        w = spec['ramp'][i]
        s,e,r = 16+h,18+h,20+h
        F = 25+15*h
        steel = spec.get('steel',False)
        ref = spec.get('reference',(7 if steel else 4)+k)
        B = R[i,ref]
        Q = B@spec['R'][i]
        A = J[i,s]
        K = J[i,ref]
        P = K+(B@spec['T'][i,:,None]).squeeze(2)
        # Preserve the side of the elbow observed over the full turn.
        target = ((J[i,e]-K)[:,None]@B)[:,0]
        hint = K+(B@gaussian_filter1d(target,3.,axis=0)[:,:,None])[:,:,0]
        if 'elbow' in spec:
            e0 = spec['elbow']
            hint = K+(B@e0[i,:,None]).squeeze(2) if e0.ndim==2 else K+B@e0
            required = None
        else:
            required = cfg['grips'][key].get('arm_shank_sign')
        if required or steel:
            # Follow the geometrically feasible side throughout the hold.
            # Rotating the forearm through the calf can otherwise be a local
            # minimum even if both neighbouring views have a good silhouette.
            axis = unit(P-A)
            la = np.linalg.norm(rest[e]-rest[s])
            lb = np.linalg.norm(rest[r]-rest[e])
            length = np.clip(np.linalg.norm(P-A,axis=-1),abs(la-lb)+1.e-7,la+lb-1.e-7)
            d = (la**2-lb**2+length**2)/(2*length)
            centre = A+d[:,None]*axis
            radius = np.sqrt(np.maximum(la**2-d**2,0.))
            right = unit(np.cross(axis,hint-A))
            fwd = np.cross(right,axis)
            phi = np.arange(96)*2*np.pi/96
            orbit = (fwd[:,None]*np.cos(phi)[None,:,None]+right[:,None]*np.sin(phi)[None,:,None])
            E = centre[:,None]+orbit*radius[:,None,None]
            rel = (E-K[:,None])@B
            costs = ((E-hint[:,None])**2).sum(-1)/.072**2
            if steel:
                fore = unit(P[:,None]-E)@Q
                alignment = fore@unit(rest[r]-rest[e])
                clip = np.minimum(alignment-.48,0.)
                dev = np.maximum(abs(fore[...,2])-.52,0.)
                costs += w[:,None]**2*(4.*(1.-alignment)+(clip/.105)**2+(dev/.115)**2)
                if cfg.get("arm_axis_guard"):
                    chain = orbit_twist_cost(rest, h, R[i,packet['parents'][s]], A, E, P, Q)
                    costs += chain*w[:,None]**2
            else:
                normal = np.cross((J[i,7+k]-K)[:,None],P[:,None]-E)
                normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-9)
                dist = ((K[:,None]-E)*normal).sum(-1)*required
                costs += w[:,None]**2*(np.minimum(dist-.061,0.)/.0025)**2
            # Dynamic programming in the co-rotating frame. No preferred
            # camera direction, constant arm length on every branch.
            trace = []
            for step in range(1,len(i)):
                delta = rel[step-1,:,None]-rel[step,None,:]
                value = costs[step-1,:,None]+(delta**2).sum(-1)/.041**2
                trace.append(value.argmin(0))
                costs[step] += value.min(0)
            best = [costs[-1].argmin()]
            for row in reversed(trace):
                best.append(row[best[-1]])
            hint = E[np.arange(len(i)),best[::-1]]
        x = local[i].copy()
        place_chain(packet,J[i,0],x,(s,e,r),P,Q,hint)
        U = R[i,packet['parents'][s]]@x[:,s]
        V = U@x[:,e]
        u = U@(rest[e]-rest[s])
        v = V@(rest[r]-rest[e])
        sign = 1-2*h
        def basis(a,b):
            g = unit(a)*sign
            y = unit(b-(b*g).sum(-1,keepdims=True)*g)
            return np.stack([g,y,np.cross(g,y)],-1)
        # Choose an elbow twist consistent with the bend plane. At full
        # extension the old twist has more information than that plane.
        bend = np.cross(u,v)
        off = basis(np.array([rest[e]-rest[s]]),np.array([[0.,1.,0.]]))[0]
        up = basis(u,-bend*sign) @ off.T
        mix = np.clip(np.linalg.norm(bend,axis=1)/.018,0.,1.)
        up = blend_rotation(U,up,mix[:,None])
        fore = swing(Q@(rest[r]-rest[e]),v)@Q
        x[:,s] = R[i,packet['parents'][s]].transpose(0,2,1)@up
        x[:,e] = up.transpose(0,2,1)@fore
        x[:,r] = fore.transpose(0,2,1)@Q
        x[:,F:F+15] = spec['F'][i]
        j = np.r_[s,e,r,np.arange(F,F+15)]
        local[i[:,None],j] = blend_rotation(local[i[:,None],j],x[:,j],w[:,None,None])
    return dict(packet,local_quaternion=make_quat(local))


def pose_fingers(side, style, rest):
    """A relaxed hand or an extended four-finger fan in the rest wrist basis."""
    from scipy.spatial.transform import Rotation
    sign = 1.-2.*side
    if style == 'spread':
        return np.tile(np.eye(3),(15,1,1))
    if style not in ('flat','rounded','closed','adducted','cupped'):
        raise ValueError('Unknown finger configuration')
    first = 25+side*15
    v = np.diff(rest[first:first+15].reshape(5,3,3),axis=1).sum(1)
    angle = np.arctan2(v[:4,2],sign*v[:4,0])
    # Remove the abduction of the neutral mesh when fingers are pressed
    # together. Retain a small fan, including the shorter little finger.
    joint = np.zeros((5,3,3))
    joint[:4,0,1] = sign*(angle+.135)*.82
    flex = dict(flat=[3.,4.,3.],rounded=[12.,19.,10.],closed=[33.,53.,29.],
                adducted=[3.,4.,3.],cupped=[51.,66.,34.])
    joint[:4,:,2] = -sign*np.deg2rad(flex[style])
    joint[-1,:,2] = -sign*np.deg2rad([4.,10.,8.] if style!='closed' else [14.,27.,22.])
    if style=='closed':
        joint[-1,:,1] = sign*np.deg2rad([16.,12.,6.])
    if style in ('adducted','cupped'):
        # Reduce gaps in the extended hand, without aligning the finger
        # centre lines. The thumb is abducted on the hip and opposed on a fist.
        joint[:4,0,1] += sign*np.deg2rad([4.3,-1.,-6.,-4.5])
        if style=='adducted':
            joint[-1,:,1] = sign*np.deg2rad([-24.,1.,2.])
            joint[-1,:,2] = -sign*np.deg2rad([2.,8.,7.])
        else:
            joint[-1,:,1] = sign*np.deg2rad([16.,16.,11.])
            joint[-1,:,2] = -sign*np.deg2rad([25.,21.,15.])
    return Rotation.from_rotvec(joint.reshape(-1,3)).as_matrix()


def gesture_tracks(track, packet, cfg):
    """Interpolate reviewed body-relative hand paths on the physical clock.

    Each knot has a source PTS, a wrist and an elbow in local millimetres,
    an extension direction and a dorsal normal. These guides select an IK
    branch during overlap and stay soft during the joint fit.
    """
    from .exposure_action_refiner import support_frame
    from .programme_held_pose import unit, ease
    from scipy.spatial.transform import Rotation, Slerp
    from scipy.interpolate import PchipInterpolator
    t = track.motion_axis().seconds
    out = {}
    for k,spec in enumerate(cfg.get('gesture_paths',[])):
        a,b = support_frame(track,spec)
        l,r = support_frame(track,dict(pts_range=spec['approach_pts']))
        h = 'LR'.index(spec['hand'])
        ref = int(spec['reference'])
        if not (l<=a<=b<=r and ref<16):
            raise ValueError('Bad hand landmark interval')
        at = spec['guides']
        def knot(u):
            entry = dict(pts_range=[u['pts']]*2)
            if 'frame' in u:
                entry['frame_range'] = [u['frame']]*2
            return support_frame(track,entry)[0]
        axis = np.array([knot(u) for u in at])
        if (np.diff(axis)<=0).any() or axis[0]<l or axis[-1]>r:
            raise ValueError('Non-monotone hand landmarks')
        val = lambda key:np.asarray([u[key] for u in at],float)
        x = unit(val('forward'))*(1.-2.*h)
        z = unit(np.cross(x,val('dorsal')))
        if np.any(np.linalg.norm(z,axis=1)<.99):
            raise ValueError('Degenerate hand frame')
        y = np.cross(z,x)
        frame = np.stack([x,y,z],axis=-1)
        if len(at)==1:
            vec = lambda key:np.broadcast_to(val(key)[0]*.001,(len(t),3))
            rot = np.broadcast_to(frame[0],(len(t),3,3))
        else:
            ts = t.clip(t[axis[0]],t[axis[-1]])
            vec = lambda key:PchipInterpolator(t[axis],val(key)*.001)(ts)
            rot = Slerp(t[axis],Rotation.from_matrix(frame))(ts).as_matrix()
        ramp = ease(np.interp(t,t[[l,a,b,r]],[0.,1.,1.,0.]))
        if a==l: ramp[:l] = 0.
        if r==b: ramp[r] = 1.
        fingers = pose_fingers(h,spec['fingers'],packet['rest'])
        out[k] = dict(hand=h,reference=ref,side=h,ramp=ramp,
                      T=vec('wrist_mm'),R=rot,elbow=vec('elbow_mm'),
                      F=np.broadcast_to(fingers,(len(t),15,3,3)))
    return out


def place_gestures(track,packet,cfg,*,digits_only=False):
    """Apply sources in the current body frame, optionally keeping solved wrists."""
    tracks = gesture_tracks(track,packet,cfg)
    if not digits_only:
        return _place_arms(track,packet,cfg,tracks)
    from .programme_world_motion import quat_matrices, make_quat
    from .programme_held_pose import blend_rotation
    local = quat_matrices(packet['local_quaternion'])
    for spec in tracks.values():
        i = np.flatnonzero(spec['ramp']>0)
        j = np.arange(15)+25+15*spec['hand']
        w = spec['ramp'][i,None,None]
        local[i[:,None],j] = blend_rotation(local[i[:,None],j],spec['F'][i],w)
    return dict(packet,local_quaternion=make_quat(local))


def waist_tracks(track, packet, cfg):
    """Pose references for palms resting on the sides of the waist.

    Give the elbow a lateral solution, including the arm hidden behind the
    body. The hand points towards the back, the thumb down. Targets are soft
    and the measured silhouettes and skin clearance refine them together.
    """
    from .exposure_action_refiner import support_frame
    from .programme_held_pose import unit, ease
    times = track.motion_axis().seconds
    rest = packet['rest']
    width = .5*np.linalg.norm(rest[16]-rest[17])
    height = np.linalg.norm(rest[3]-rest[0])
    tracks = {}
    for k,entry in enumerate(cfg.get('waist_holds',[])):
        a,b = support_frame(track,entry)
        l,r = support_frame(track,dict(pts_range=entry['approach_pts']))
        if not l<a<b<r:
            raise ValueError('Expected a waist hold with an approach and an exit')
        for side in entry.get('hands','LR'):
            hand = 'LR'.index(side)
            sign = 1.-2.*hand
            fore = unit(np.array([-.245*sign,-.18,-.96]))*sign
            out = np.array([sign,0.,0.])
            out = unit(out-fore.dot(out)*fore)
            rotation = np.stack((fore,out,np.cross(fore,out)),axis=1)
            wrist = np.array([sign*(width+.040),height*.91,.053])
            elbow = np.array([sign*(width+.233),height*1.58,.114])
            repeat = lambda x:np.broadcast_to(x,(len(times),)+x.shape)
            ramp = ease(np.interp(times,times[[l,a,b,r]],[0.,1.,1.,0.]))
            fade = entry.get('hidden',{}).get(side)
            hidden = np.zeros(len(times),bool)
            if fade is not None:
                q,h = support_frame(track,fade)
                hidden[q:h+1] = True
            tracks[k,hand] = dict(reference=0,side=hand,hand=hand,ramp=ramp,
                                   hidden=hidden,elbow=elbow,T=repeat(wrist),R=repeat(rotation),
                                   F=repeat(np.tile(np.eye(3),(15,1,1))))
    return tracks


def place_waist(track,packet,cfg):
    return _place_arms(track,packet,cfg,waist_tracks(track,packet,cfg))


def place_behind_waist(track,packet,cfg):
    """Seed interlocked hands behind the hips through the full torso turn.

    A chest-space seed alone allows the wrists to pass through the back
    when the spine bends. Locate the elbows and joined hands on the dorsal
    side of the pelvis first, then solve both with the observed images.
    """
    from .exposure_action_refiner import gathered_arm_pose, support_frame
    from .programme_held_pose import ease
    from .programme_world_motion import quat_matrices
    times = track.motion_axis().seconds
    tracks = {}
    pose,_ = gathered_arm_pose(packet['rest'],behind=True)
    hand_pose = pose[:2]@pose[2:4]@pose[4:6]@pose[6:]
    old = quat_matrices(packet['local_quaternion'])
    for idx,h in enumerate(cfg['grips']):
        if h['target']!='back_clasp':
            continue
        a,b = support_frame(track,h)
        l,r = support_frame(track,dict(pts_range=h['approach_pts']))
        w = ease(np.interp(times,times[[l,a,b,r]],[0.,1.,1.,0.]))
        side = 'LR'.index(h['side'])
        hand = 'LR'.index(h['hand'])
        sign = 1-2*hand
        toward = 1-2*side
        wrist = np.array([.041*toward+sign*.041,-.072,-.157-.013*sign])
        elbow = np.array([sign*.159+.016*toward,.117,-.151])
        f = 25+15*hand
        tracks[idx] = dict(reference=0,side=side,hand=hand,ramp=w,
                           elbow=elbow,T=np.tile(wrist,(len(w),1)),
                           R=np.tile(hand_pose[hand],(len(w),1,1)),F=old[:,f:f+15])
    return _place_arms(track,packet,cfg,tracks)

