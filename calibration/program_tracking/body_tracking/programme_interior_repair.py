"""Separate verified SMPL-X skin interiors while keeping the two rigid skates fixed."""
import numpy as np
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation
from .action_clip_input import _sha256
from .programme_seed import write_packet,log
from .programme_world_motion import ProgrammeMotion,evaluate_fk,quat_matrices,with_local_quaternions
from .programme_world_fit import calibration


def skin_points(packet,armature,rows,materials,bary,T,I,articulated_hands=False):
    """Evaluate the actual posed mesh vertices supporting each contact witness."""
    import torch
    from .body_prior import SMPLX_MODEL
    from .programme_world_player import equipment
    body=np.unique(np.column_stack((np.repeat(rows,4),materials.ravel())),axis=0,return_inverse=True)
    pairs,inverse=body;vf,vid=pairs.T
    with np.load(SMPLX_MODEL) as shape:
        points=shape['v_template']+np.einsum('vck,k->vc',shape['shapedirs'][:,:,:10],packet['betas'])
        weights=shape['weights'];directions=shape['posedirs']
    nb=len(points);shell=equipment(packet)
    points=np.vstack((points,(shell+packet['rest'][[7,8],None]).reshape(-1,3)))
    gear_w=np.zeros((2,len(shell[0]),55));gear_w[0,:,7]=1;gear_w[1,:,8]=1
    weights=np.vstack((weights,gear_w.reshape(-1,55)))[vid];rest=packet['rest']
    k=np.count_nonzero(weights>0,axis=1).max()
    top=np.argsort(-weights,axis=1)[:,:k];w=np.take_along_axis(weights,top,axis=1)
    moves=np.array([1,2,3,4,5,6,7,8,9,12,13,14,15,16,17,18,19,20,21])
    if articulated_hands:moves=np.r_[moves,np.arange(25,55)]
    columns=(9*(moves[:,None]-1)+np.arange(9)).ravel()
    ref=points[vid].copy();pose_blocks=np.zeros((len(vid),3,len(columns)),np.float32)
    for a in range(0,len(vid),256):
        ix=np.arange(a,min(a+256,len(vid)));ix=ix[vid[ix]<nb]
        if not len(ix):continue
        dirs=directions[vid[ix]];old=(armature[vf[ix],1:]-np.eye(3)).reshape(len(ix),-1)
        ref[ix]+=np.einsum('nck,nk->nc',dirs,old);pose_blocks[ix]=dirs[:,:,columns]
    offset=T(ref[:,None]-rest[top]);dirs=T(pose_blocks);joint=I(top);frame=I(vf);weight=T(w)
    initial=T(armature[vf[:,None],moves]);indices=I(inverse.reshape(-1,4));bc=T(bary);moves=I(moves)
    def evaluate(pos,mats,local):
        diff=(local[frame[:,None],moves]-initial).flatten(1)
        change=(dirs@diff[:,:,None]).squeeze(-1)
        points=(weight[:,:,None]*(pos[frame[:,None],joint]+
                (mats[frame[:,None],joint]@(offset+change[:,None])[:,:,:,None]).squeeze(-1))).sum(1)
        points=points[indices]
        return torch.stack((points[:,0],(bc[:,:,None]*points[:,1:]).sum(1)),1)
    return evaluate


def fit(reg,out,path,version,*,separate=False,flights=None,photo=False,depth=False,prioritize_depth=False,
        previous=(),lock_skates=False,clear_guide=None,route_limbs=False,refine_outline=False,
        contact_window=None,landing_knees=None,section_objective=None,ice_tolerance=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    if refine_outline and not photo:raise ValueError('Native outline refinement requires image observations')
    fn=ProgrammeMotion(path);packet=fn.packet;_,pts,shots,cam=calibration(reg)
    p=packet['pelvis_world_m'];rot=quat_matrices(packet['local_quaternion'])
    j,R,gear,_=evaluate_fk(p,rot,packet,packet['mount_local_m'])
    with np.load(path.with_suffix('')/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong skin review')
        fr,bones,offset,normal,gap=(z[k] for k in ('frames','joint','offset','normal','gap'))
        contact_frames=fr.copy();contact_parts=z['part'];contact_depth=-gap.copy()
        if depth:material,bary=z['material'],z['barycentric']
        boost=np.ones(len(fr))
        if separate:
            from .programme_surface_planes import separators
            planes=separators(reg,path,z,j,R,cam,materials=depth)
            if depth:material,bary=np.concatenate((material,planes[5])),np.concatenate((bary,planes[6]))
            fr,bones,offset,normal,gap=[np.concatenate((a,b)) for a,b in zip((fr,bones,offset,normal,gap),planes)]
            boost=np.r_[boost,np.full(len(planes[0]),7.)]
    severity=np.zeros(len(p));np.maximum.at(severity,fr,-gap)
    if previous and depth:
        # Keep material pairs that have just separated from passing through
        # one another again when the deepest active vertex changes.
        from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
        cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
        seq=CachedSequence.from_variant(cat,cat.variants[0])
        near_depth=maximum_filter1d(severity,9)
        for parent_path in previous:
            with np.load(parent_path.with_suffix('')/'surface_interior.npz') as old:
                if str(old['parameter_sha256'])!=_sha256(parent_path):raise ValueError('Unbound contact history')
                f=old['frames'];idx=np.flatnonzero((old['gap']<-.015)&(near_depth[f]>.012))
                if not len(idx):continue
                f=f[idx];m=old['material'][idx];b=old['barycentric'][idx];bone=old['joint'][idx];normal0=old['normal'][idx]
                nb=seq.vertices.shape[1];shell=seq.state['gear']
                xyz=seq.vertices[f[:,None],m.clip(max=nb-1)].copy()
                row,col=np.nonzero(m>=nb);part,vertex=np.divmod(m[row,col]-nb,shell.shape[2])
                xyz[row,col]=shell[f[row],part,vertex]
                diff=xyz[:,0]-(xyz[:,1:]*b[:,:,None]).sum(1)
                n=(R[f,bone[:,1]]@normal0[:,:,None]).squeeze(-1)
                separation=(diff*n).sum(1)
                keep=(separation<.012)&(separation>-.095)&(np.linalg.norm(diff-n*separation[:,None],axis=1)<.055)
                fr=np.r_[fr,f[keep]];bones=np.vstack((bones,bone[keep]));normal=np.vstack((normal,normal0[keep]))
                offset=np.concatenate((offset,old['offset'][idx][keep]));material=np.vstack((material,m[keep]));bary=np.vstack((bary,b[keep]))
                gap=np.r_[gap,np.minimum(separation[keep],-.006)];boost=np.r_[boost,np.full(keep.sum(),.65)]
    preventive=np.zeros(len(fr),bool)
    if clear_guide is not None and previous:
        # A limb can enter a neighbour on the exposure next to a repaired
        # contact. Follow the same two surface materials through that window.
        # Only close material pairs whose normal still points at the triangle
        # participate; a hand passing elsewhere around the body stays free.
        anchor=np.flatnonzero(gap<-.014)
        if len(anchor):
            keys=np.column_stack((fr[anchor],bones[anchor],material[anchor,0]))
            anchor=anchor[np.unique(keys,axis=0,return_index=True)[1]]
            records=[]
            for lag in (-5,-3,-2,-1,1,2,3,5):
                dest=fr[anchor]+lag;ok=(dest>=0)&(dest<len(p));source_rows=anchor[ok];ff=dest[ok]
                m=material[source_rows];bc=bary[source_rows]
                nb=seq.vertices.shape[1];shell=seq.state['gear']
                xyz=seq.vertices[ff[:,None],m.clip(max=nb-1)].copy()
                a,b=np.nonzero(m>=nb);part,vertex=np.divmod(m[a,b]-nb,shell.shape[2])
                xyz[a,b]=shell[ff[a],part,vertex]
                diff=xyz[:,0]-(xyz[:,1:]*bc[:,:,None]).sum(1)
                direction=np.einsum('nij,nj->ni',R[ff,bones[source_rows,1]],normal[source_rows])
                separation=(diff*direction).sum(1);tangent=np.linalg.norm(diff-separation[:,None]*direction,axis=1)
                keep=(separation>-.045)&(separation<.018)&(tangent<.025)
                if keep.any():records.append((source_rows[keep],ff[keep],separation[keep]))
            if records:
                original,extra,separation=map(np.concatenate,zip(*records))
                _,first=np.unique(np.column_stack((extra,material[original])),axis=0,return_index=True)
                original,extra,separation=original[first],extra[first],separation[first]
                fr=np.r_[fr,extra];bones=np.vstack((bones,bones[original]));normal=np.vstack((normal,normal[original]))
                offset=np.concatenate((offset,offset[original]));material=np.vstack((material,material[original]))
                bary=np.vstack((bary,bary[original]));gap=np.r_[gap,separation]
                boost=np.r_[boost,np.full(len(extra),.46)];preventive=np.r_[preventive,np.ones(len(extra),bool)]
    active=gaussian_filter1d(maximum_filter1d((severity>.009).astype(float),13),2.5,truncate=3)
    in_air=[]
    if flights is not None:
        import json
        from .programme_world_stability import momentum_cost
        for event in json.loads(flights.read_text(encoding='utf8'))['flights']:
            a,b=event['takeoff'][1],event['landing'][0]
            in_air.append(np.flatnonzero((fn.times>=a-.02)&(fn.times<=b+.02)))
            active=np.maximum(active,np.clip(np.minimum(fn.times-a+.15,b+.15-fn.times)/.10,0,1))
    if contact_window is not None:
        if flights is not None or photo:
            raise ValueError('A local contact pass requires the native mesh objective')
        intervals=np.atleast_2d(np.asarray(contact_window,float))
        if intervals.shape[1]!=2 or not np.isfinite(intervals).all() or np.any(intervals[:,0]>=intervals[:,1]):
            raise ValueError('Each source contact window must have ordered start and end times')
        from .programme_pivot_motion import ease
        active*=np.maximum.reduce([ease((fn.times-a)/.12)*ease((b-fn.times)/.12) for a,b in intervals])
    skin_frames=max(1,(active>.02).sum())
    if photo:active[:]=1
    ix=np.flatnonzero(active>0);use=(active[fr]>0)&((gap<-.005)|preventive)
    fid=np.searchsorted(ix,fr[use]);ids=bones[use]
    def T(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
    def indices(v):return torch.as_tensor(v,dtype=torch.long,device='cuda')
    frames=indices(fid);ids=indices(ids);offset,normal=T(offset[use]),T(normal[use])
    base=T(rot[ix]);rest=T(packet['rest']);parents=packet['parents']
    source=T(j[ix]-p[ix,None]);old_global=T(R[ix])
    mass_constrained='mass_plane_position_m' in packet
    if mass_constrained:
        body_ids=packet['mass_ids']
        mass_offset_local=T(packet['mass_offsets'])
        mass_fraction=T(packet['mass_fraction'])[None,:,None]
        target_mass=((source[:,body_ids]+(old_global[:,body_ids]@mass_offset_local[:,:,None]).squeeze(-1))*mass_fraction).sum(1)
        mass_axes=np.ones((len(ix),3))
        height_clock=packet.get('mass_height_pts')
        mass_axes[:,2]=False if height_clock is None else (pts[ix]>=height_clock[0])&(pts[ix]<=height_clock[-1])
        mass_axes=T(mass_axes)
    dist=cam.info['metres_per_scene_unit'];_,jac=cam.with_jacobian(j[ix]/dist,ix)
    J=T(jac/dist)
    knee_rows=[]
    if landing_knees is not None:
        import json
        reads=json.loads(landing_knees.read_text(encoding='utf8'))
        if (reads['source_sha256']!=str(packet['source_sha256'])
                or _sha256(landing_knees)!=str(packet['axel_exit_reads_sha256'])):
            raise ValueError('Landing knee observations do not belong to this motion')
        with np.load(path.with_suffix('')/(reads['shot']+'.npz')) as shot:
            for row in reads['rows']:
                if row['role']!='fit':continue
                n=int(np.searchsorted(pts[ix],row['pts']))
                if n==len(ix) or pts[ix[n]]!=row['pts']:continue
                frame=int(np.searchsorted(shot['pts'],row['pts']))
                if frame==len(shot['pts']) or shot['pts'][frame]!=row['pts']:
                    raise ValueError('Missing native landing exposure')
                for joint,name in ((4,'left_knee'),(5,'right_knee')):
                    if name in row:
                        knee_rows.append((n,joint,np.asarray(row[name])-shot['joint55_uv'][frame,joint]))
    if knee_rows:
        knee_frames=indices([n for n,_,_ in knee_rows]);knee_ids=indices([k for _,k,_ in knee_rows])
        knee_target=T(np.stack([delta_uv for _,_,delta_uv in knee_rows]))
    catches=[]
    if photo:
        from .programme_world_player import equipment
        from .programme_skin_outline import source_mask
        import json
        with np.load(path.with_suffix('')/'boundary_observations.npz') as surface:
            np.testing.assert_array_equal(surface['pts'],pts)
            if str(surface['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong source silhouette')
            xyz=surface['material_world'];direction=surface['normal']
            gradient=np.empty_like(xyz)
            for start in range(0,len(p),64):
                ids2=ix[start:start+64];_,dj=cam.with_jacobian(xyz[ids2]/dist,ids2)
                gradient[ids2]=np.einsum('nki,nkij->nkj',direction[ids2],dj/dist)
            boundary_grad=T(gradient);boundary_target=T((direction*surface['displacement']).sum(2))
            boundary_offset=T(surface['offset']);boundary_origin=T(xyz-p[:,None])
            boundary_joint=indices(surface['joint']);boundary_weight=T(surface['weight'])
        frame_index=indices(ix)[:,None]
        observations=[];scores=[];baseline=[]
        arm_bones=[18,19,20,21,25,28,31,40,43,46]
        for shot in shots:
            with np.load(out/'subject_review'/(shot+'_limbs.npz')) as source_data:
                whole=source_data['whole'];raw=source_data['raw'];clock=source_data['pts']
            with np.load(path.with_suffix('')/(shot+'.npz')) as z:
                np.testing.assert_array_equal(clock,z['pts']);base_uv=z['joint55_uv'][:,arm_bones]
            with np.load(source_mask(out,shot)) as z:
                np.testing.assert_array_equal(z['pts'],clock)
                roi,bits=z['roi'],z['mask_bits']
            obs=whole[:,[7,8,9,10,96,100,108,117,121,129]].copy()
            for f in (0,1):
                hand_root=whole[:,91+21*f];body_wrist=whole[:,9+f];elbow=whole[:,7+f]
                axis=raw[:,7+f,:2]-elbow[:,:2]
                confidence=np.clip((elbow[:,2]-1.9)/2.1,0,1)
                obs[:,f,2]=confidence*np.exp(-.5*(np.linalg.norm(axis,axis=1)/(roi[:,2]*.045+7))**2)
                agreement=np.linalg.norm(body_wrist[:,:2]-hand_root[:,:2],axis=1)
                confidence=np.clip((np.minimum(body_wrist[:,2],hand_root[:,2])-1.65)/2.4,0,1)
                confidence*=np.exp(-.5*(agreement/(roi[:,2]*.018+3))**2)
                obs[:,2+f,:2]=.72*body_wrist[:,:2]+.28*hand_root[:,:2]
                obs[:,2+f,2]=confidence
                for k in range(4+3*f,7+3*f):
                    obs[:,k,2]=.45*confidence*np.clip((obs[:,k,2]-2.1)/2.2,0,1)
            for k in range(len(obs)):
                mask0=np.unpackbits(bits[k],axis=1)
                sample=np.rint((np.nan_to_num(obs[k,:,:2])-roi[k,:2])*len(mask0)/roi[k,2]).astype(int)
                ok=((sample>=0)&(sample<len(mask0))).all(1);sample=sample.clip(0,len(mask0)-1)
                obs[k,:,2]*=.16+.84*ok*mask0[sample[:,1],sample[:,0]]
            observations.append(np.nan_to_num(obs[:,:,:2]));scores.append(np.nan_to_num(obs[:,:,2]));baseline.append(base_uv)
        arm_target=T(np.concatenate(observations)-np.concatenate(baseline));arm_score=T(np.concatenate(scores))
        arm_score*=torch.exp(-.5*(arm_target.norm(dim=2)/65.)**2)
        if refine_outline:
            # A well-observed wrist can move toward its own source mark,
            # including when the older pose has a sizeable absolute offset.
            # Reprojection of the rest of the body retains its usual weight.
            visible_arm_weight=torch.ones((len(p),55),device='cuda')
            visible_arm_weight[:,arm_bones]=1-.78*arm_score.clamp(0,1)
        mesh=equipment(packet)
        for event in json.loads(flights.read_text(encoding='utf8'))['spin_holds'] if flights else []:
            if 'grasp' not in event:continue
            a,b=event['range'];ff=np.flatnonzero((fn.times>=a-.08)&(fn.times<=b+.08))
            foot=1 if event['support']=='left' else 0
            shell=mesh[foot]
            rim=shell[:14].reshape(2,7,3)
            samples=np.vstack((shell,(rim+np.roll(rim,1,axis=1)).reshape(-1,3)/2,rim.mean(0)))
            surface_world=j[ff,7+foot,None]-p[ff,None]+np.einsum('nij,kj->nki',R[ff,7+foot],samples)
            ramp=np.clip(np.minimum(fn.times[ff]-a+.08,b+.08-fn.times[ff])/.12,0,1)
            catches.append((indices(ff),T(surface_world),T(ramp),event['grasp']=='both'))
        def grip_cost(pos):
            cost=pos.new_zeros(())
            for frames2,shell,ramp,both in catches:
                hands=[]
                for first in (25,40):
                    fingers=pos[frames2,first:first+15].reshape(-1,5,3,3)
                    tips=fingers[:,:,2]+.7*(fingers[:,:,2]-fingers[:,:,1])
                    skin_pts=torch.cat((fingers.flatten(1,2),tips),1)
                    hands.append(torch.cdist(skin_pts,shell).amin((1,2)))
                gap=torch.stack(hands,1)
                needed=gap if both else gap.amin(1,keepdim=True)
                cost+=(ramp[:,None]*torch.relu(needed-.019).square()/.036**2).mean()
            return cost
    weight=T(active[ix]);count=np.bincount(fid,minlength=len(ix)).clip(1)
    per_point=T(boost[use]/count[fid]**.65)
    levels=[[0]]
    while len(levels[-1]):
        levels.append([i for i in range(1,55) if parents[i] in levels[-1]])
    levels=levels[:-1];reorder=np.argsort(np.concatenate(levels))
    layers=[(indices(child),indices([parent.index(parents[i]) for i in child])) for parent,child in zip(levels,levels[1:])]
    delta=torch.nn.Parameter(T(np.zeros((len(ix),55,3))))
    swivel=torch.nn.Parameter(T(np.zeros((len(ix),2))))
    leg=torch.nn.Parameter(T(np.zeros((len(ix),2,4))))
    origin_flex=T(np.arctan2(rot[ix][:,[4,5],2,1],rot[ix][:,[4,5],1,1]))
    if depth:
        skin_at=skin_points(packet,rot[ix],fid,material[use],bary[use],T,indices,articulated_hands=bool(previous))
        low=np.maximum(gear[:,:,3:,2].min(2),0)
        support=T(np.exp(-.5*(low[ix]/.070)**2))
        if mass_constrained:
            from .programme_world_player import equipment
            hardware=equipment(packet)
            lowest=j[ix][:,[7,8],2]+np.einsum('nsj,svj->nsv',R[ix][:,[7,8],2],hardware).min(2)
            close_to_ice=T(lowest<.025)
    if clear_guide is not None:
        from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
        guide=ProgrammeMotion(clear_guide);np.testing.assert_array_equal(guide.packet['pts'],pts)
        cat=ResultCatalog(reg.parents[4],config=clear_guide.with_suffix('')/'player/viewer3d.json')
        if cat.variants[0]['parameter_sha256']!=_sha256(clear_guide):raise ValueError('Wrong clear pose cache')
        guide_surface=CachedSequence.from_variant(cat,cat.variants[0]);ff=fr[use];m=material[use]
        nb=guide_surface.vertices.shape[1];shell=guide_surface.state['gear'];xyz=guide_surface.vertices[ff[:,None],m.clip(max=nb-1)].copy()
        row,col=np.nonzero(m>=nb);part,vertex=np.divmod(m[row,col]-nb,shell.shape[2])
        xyz[row,col]=shell[ff[row],part,vertex]
        direction=xyz[:,0]-(xyz[:,1:]*bary[use,:,None]).sum(1)
        length=np.linalg.norm(direction,axis=1)
        unique,rev=np.unique(ff,return_inverse=True);gr=guide(guide.times[unique])['rotations'][rev,bones[use,1]]
        guide_axis=T(np.einsum('nji,nj->ni',gr,direction/length.clip(.0001)[:,None]))
        cap=np.where(gap[use]<-.018,.065,.026) if route_limbs else .026
        clearance=T(np.minimum(length.clip(.008),cap));guide_good=T((length>.006).astype(float))
        if route_limbs:
            guide_pose=guide(guide.times[ix]);gj=guide_pose['joints'];basis=guide_pose['rotations'][:,0]
            aligned=(R[ix,0]@basis.transpose(0,2,1))[:,None]@(gj-gj[:,:1])[:,:,:,None]
            desired=aligned.squeeze(-1)-(j[ix]-p[ix,None])
            # Preserve the observed image; most of the escape displacement
            # of two overlapping limbs is along their common camera ray.
            rays=j[ix]-cam.midpoint['centre'][ix,None]*dist;rays/=np.linalg.norm(rays,axis=2,keepdims=True).clip(.001)
            along=(desired*rays).sum(2,keepdims=True)*rays
            desired=along+.48*(desired-along)
            desired*=np.minimum(1.,.17/np.linalg.norm(desired,axis=2,keepdims=True).clip(.001))
            weight0=np.zeros((len(p),55))
            route_bones=[[3,6,9],[4,7],[5,8],[7],[8],[12,15],[16,18,20],[17,19,21],
                         [20,27,30,33,36,39],[21,42,45,48,51,54],[7],[8],[7],[8]]
            for part,chain in enumerate(route_bones):
                select=np.flatnonzero((contact_parts==part).any(1)&(contact_depth>.016))
                for k in chain:np.maximum.at(weight0[:,k],contact_frames[select],np.clip((contact_depth[select]-.014)/.024,0,2.))
            route_weight=T(gaussian_filter1d(weight0,1.2,axis=0)[ix]);route=T(desired)
            guide_deep=T((gap[use]<-.024)&(length<.26))
    # A swivel about hip-to-ankle rotates thigh and shin together. This leaves
    # knee flexion untouched. Counterrotate the ankle to keep its world pose.
    axis=source[:,[7,8]]-source[:,[1,2]]
    axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(.001)
    mask=np.zeros((55,1));mask[[3,6,9,12,13,14,15,16,17,18,19,20,21]]=1
    if previous:mask[25:]=1
    mask=T(mask)
    def kinematics():
        changes=delta*mask*weight[:,None,None]
        local=base@axis_angle_to_matrix(changes)
        turn=axis_angle_to_matrix(axis*(swivel*weight[:,None])[:,:,None])
        hip=(old_global[:,:1].transpose(-1,-2)@turn)@old_global[:,[1,2]]
        knee=base[:,[4,5]]
        if depth and not lock_skates:
            swing=leg[:,:,:3]*weight[:,None,None]
            bend=torch.clamp(leg[:,:,3]*weight[:,None],min=-origin_flex-.025,max=2.91-origin_flex)
            hip=hip@axis_angle_to_matrix(swing)
            knee=axis_angle_to_matrix(torch.stack((bend,0*bend,0*bend),dim=2))@knee
        ankle=(old_global[:,:1]@hip@knee).transpose(-1,-2)@old_global[:,[7,8]]
        local=torch.cat((local[:,:1],hip,local[:,3:7],ankle,local[:,9:]),1)
        if depth and not lock_skates:local=torch.cat((local[:,:4],knee,local[:,6:]),1)
        pos=[source[:,:1]];mats=[local[:,:1]]
        for child,idx in layers:
            parent=mats[-1][:,idx]
            pos.append(pos[-1][:,idx]+(parent@(rest[child]-rest[parents[child.cpu().numpy()]])[:,:,None]).squeeze(-1))
            mats.append(parent@local[:,child])
        joints,world=torch.cat(pos,1)[:,reorder],torch.cat(mats,1)[:,reorder]
        if mass_constrained:
            centres=joints[:,body_ids]+(world[:,body_ids]@mass_offset_local[:,:,None]).squeeze(-1)
            translate=(target_mass-(centres*mass_fraction).sum(1))*mass_axes
            joints=joints+translate[:,None]
        return joints,world,local
    sigma=np.full(55,4.5);sigma[[1,2,4,5,7,8]]=3.0;sigma[25:]=7.
    sections=None
    if section_objective is not None:
        if not depth or not previous:raise ValueError('Skin sections require the native surface and contact history')
        sections=section_objective(seq,packet,ix,j,R,contact_frames,contact_parts,contact_depth,T)
    sigma=T(sigma)
    anatomical=T(np.array([.14 if k in (3,6,9,12,13,14) else .12 if k>=25 else .30 for k in range(55)]))
    near=indices(np.flatnonzero(np.diff(ix)==1));triple=indices(np.flatnonzero((ix[2:]-ix[:-2])==2))
    opt=torch.optim.Adam([delta,swivel,leg] if depth and not lock_skates else [delta,swivel],lr=.012 if depth else .014)
    fourth=indices(np.flatnonzero(ix[3:]-ix[:-3]==3))
    intervals=[np.searchsorted(ix,ids) for ids in in_air]
    if intervals:
        mass_ids=packet['mass_ids'];mass=T(packet['mass_fraction']);inertia=T(packet['mass_inertia']);mass_offset=T(packet['mass_offsets'])
    for iteration in range(125 if intervals else 95):
        pos,mats,local=kinematics()
        at=skin_at(pos,mats,local) if depth else pos[frames[:,None],ids]+(mats[frames[:,None],ids]@offset[:,:,:,None]).squeeze(-1)
        direction=(mats[frames,ids[:,1]]@normal[:,:,None]).squeeze(-1)
        signed=((at[:,0]-at[:,1])*direction).sum(1)
        violation=torch.relu(.005-signed)
        skin=(per_point*(violation/.004).square()).sum()/skin_frames
        if prioritize_depth and len(violation):
            # Track the deepest real material witness on each exposure. Many
            # small nearby skin contacts should not outweigh a trapped limb.
            severity=violation.new_zeros(len(ix)).scatter_reduce(0,frames,violation,reduce='amax')
            worst=torch.topk(severity,min(len(ix),max(8,len(ix)//30))).values
            skin+=.72*(worst/.006).square().mean()
        shift=pos-source
        pixels=(J@shift[:,:,:,None]).squeeze(-1)/sigma[None,:,None]
        if refine_outline:pixels=pixels*visible_arm_weight[:,:,None]
        visual=(pixels.square().sum(-1).mean(1)+.3*(pixels.square().sum(-1).amax(1))).mean()
        parameters=torch.cat((delta.flatten(1),swivel),1)*weight[:,None]
        speed=parameters[near+1]-parameters[near];accel=parameters[triple+2]-2*parameters[triple+1]+parameters[triple]
        motion=(speed.square().sum(1).mean()/.12**2+accel.square().sum(1).mean()/.048**2)
        prior=(delta.square().sum(2)/anatomical.square()).sum(1).mean()+swivel.square().sum(1).mean()/.42**2
        loss=skin+visual+prior+motion
        if depth and mass_constrained:
            # The ankle orientation is retained, so every material point on
            # its rigid boot and blade has the same vertical displacement.
            dz=close_to_ice*shift[:,[7,8],2]
            if ice_tolerance is None:
                loss+=(dz/.0009).square().mean()+.30*(dz.abs().amax()/.0015).square()
            else:
                excess=torch.relu(dz.abs()-ice_tolerance)
                loss+=(excess/ice_tolerance).square().mean()+.30*(excess.amax()/ice_tolerance).square()
            # A few uncertain depths cannot justify a large shift of a
            # visible joint in an otherwise unchanged filmed pose.
            projected=(J[:,:22]@shift[:,:22,:,None]).squeeze(-1).norm(dim=-1)
            excess=torch.relu(projected.amax(1)-5.)
            loss+=.6*(excess/3.).square().mean()+.24*(excess.amax()/3.).square()
        if knee_rows:
            du=(J[knee_frames,knee_ids]@shift[knee_frames,knee_ids,:,None]).squeeze(-1)
            error=(du-knee_target).norm(dim=1)
            loss+=4.0*(torch.sqrt(1+(error/3.0).square())-1).mean()+.6*(error.max()/9.0).square()
        if clear_guide is not None:
            gu=(mats[frames,ids[:,1]]@guide_axis[:,:,None]).squeeze(-1)
            distance=((at[:,0]-at[:,1])*gu).sum(1)
            skin_to_guide=torch.relu(clearance-distance)
            loss+=.85*(per_point*guide_good*(skin_to_guide/.0045).square()).sum()/skin_frames
            if route_limbs:
                gap3=at[:,0]-at[:,1]-clearance[:,None]*gu
                loss+=.62*(per_point*guide_deep*gap3.square().sum(1)/.012**2).sum()/skin_frames
                loss+=2.1*(route_weight*(shift-route).square().sum(2)/.024**2).sum()/route_weight.sum().clamp_min(1.)
        if lock_skates or clear_guide is not None:
            body=shift[:,[4,5,15,16,17,18,19,20,21,27,42]]
            relative=(old_global[:,:1].transpose(-1,-2)@body[:,:,:,None]).squeeze(-1)
            first=relative[near+1]-relative[near]
            second=relative[triple+2]-2*relative[triple+1]+relative[triple]
            third=relative[fourth+3]-3*relative[fourth+2]+3*relative[fourth+1]-relative[fourth]
            for change,scale in [(first,.016),(second,.006),(third,.0035)]:
                magnitude=change.norm(dim=-1)
                loss+=1.4*(magnitude/scale).square().mean()+.38*(torch.relu(magnitude.amax(1)-scale)/scale).square().mean()
            loss+=.32*(torch.relu(pixels.norm(dim=-1)-1.4).amax(1)).square().mean()
        if depth and not lock_skates:
            ds=shift[:,[7,8]]
            uv=(J[:,[7,8]]@ds[:,:,:,None]).squeeze(-1)
            lv=leg*weight[:,None,None];speed2=lv[near+1]-lv[near]
            acc2=lv[triple+2]-2*lv[triple+1]+lv[triple]
            loss+=uv.square().sum(-1).mean()/1.7**2+ds.square().sum(-1).mean()/.10**2
            loss+=(support*ds[:,:,2].square()).mean()/.012**2
            loss+=speed2.square().sum((1,2)).mean()/.10**2+acc2.square().sum((1,2)).mean()/.035**2
            loss+=lv.square().sum((1,2)).mean()/.35**2
            # A correction to a few colliding frames must not pull the held
            # skate away from its visible mark or introduce a depth pulse.
            # Use the skater's axes for this comparison during fast rotation.
            body_ds=(old_global[:,:1].transpose(-1,-2)@ds[:,:,:,None]).squeeze(-1)
            dv=body_ds[near+1]-body_ds[near]
            dd=body_ds[triple+2]-2*body_ds[triple+1]+body_ds[triple]
            loss+=dv.square().sum(-1).mean()/.012**2+dd.square().sum(-1).mean()/.005**2
            for excess,unit in [(torch.relu(uv.norm(dim=-1)-3.),2.5),
                                (torch.relu(ds.norm(dim=-1)-.065),.026),
                                (torch.relu(dd.norm(dim=-1)-.012),.010)]:
                loss+=.6*(excess/unit).square().mean()+.24*(excess.amax()/unit).square()
        if photo:
            sample=slice(iteration%3,None,3);bone=boundary_joint[:,sample]
            xyz=pos[frame_index,bone]+(mats[frame_index,bone]@boundary_offset[:,sample,:,None]).squeeze(-1)
            residual=((xyz-boundary_origin[:,sample])*boundary_grad[:,sample]).sum(2)-boundary_target[:,sample]
            bw=boundary_weight[:,sample]
            loss+=(35 if refine_outline else 16)*(bw*(torch.sqrt(1+(residual/3.0).square())-1)).sum()/bw.sum().clamp_min(1)
            loss+=1.8*grip_cost(pos)
            du=(J[:,arm_bones]@shift[:,arm_bones,:,None]).squeeze(-1)-arm_target
            loss+=(7.2 if refine_outline else 3.6)*(arm_score*(torch.sqrt(1+du.square().sum(2)/4.**2)-1)).sum()/arm_score.sum().clamp_min(1)
        if intervals:
            loss+=(.9 if depth else .42)*momentum_cost(pos,mats,mass_ids,mass_offset,mass,inertia,intervals)
        if sections is not None:
            loss+=sections(pos,mats)
        opt.zero_grad();loss.backward();opt.step()
        if iteration in (45,75):
            for group in opt.param_groups:group['lr']*=.5
    with torch.no_grad():
        pos,mats,local=kinematics()
        result=rot.copy()
        # Compute the final rotation products in float64 to retain the original
        # skate transforms exactly, even when the pelvis is far from the rink origin.
        change=delta.detach().cpu().numpy()*mask.cpu().numpy()*active[ix,None,None]
        result[ix]=rot[ix]@Rotation.from_rotvec(change.reshape(-1,3)).as_matrix().reshape(change.shape[:2]+(3,3))
        angle=swivel.detach().cpu().numpy()*active[ix,None]
        v=j[ix][:,[7,8]]-j[ix][:,[1,2]];v/=np.linalg.norm(v,axis=2,keepdims=True)
        turn=Rotation.from_rotvec((v*angle[:,:,None]).reshape(-1,3)).as_matrix().reshape(len(ix),2,3,3)
        result[np.ix_(ix,[1,2])]=R[ix,:1].transpose(0,1,3,2)@turn@R[ix][:,[1,2]]
        result[np.ix_(ix,[7,8])]=(turn@R[ix][:,[4,5]]).transpose(0,1,3,2)@R[ix][:,[7,8]]
        if depth and not lock_skates:
            for k in (1,2,4,5,7,8):result[ix,k]=local[:,k].detach().cpu().numpy()
    result_path=path.parent/(version+'.npz')
    saved=packet['local_quaternion'].copy();edited=Rotation.from_matrix(result[ix].reshape(-1,3,3)).as_quat().reshape(len(ix),55,4)
    edited*=np.where((edited*saved[ix]).sum(2)<0,-1.,1.)[:,:,None];saved[ix]=edited
    data=with_local_quaternions(packet,saved)
    if mass_constrained:
        from .programme_mass_height import synchronize_native_root
        synchronize_native_root(data)
        changed=np.zeros(len(p),bool);changed[ix]=True
        unchanged=~np.convolve(changed.astype(int),np.ones(3,dtype=int),'same').astype(bool)
        for field in ('pelvis_world_m','pelvis_velocity_offset_m_s'):
            if field in packet:data[field][unchanged]=packet[field][unchanged]
    check=evaluate_fk(data['pelvis_world_m'],result,data,packet['mount_local_m'])[2]
    error=float(np.abs(check-gear).max())
    if (not depth or lock_skates) and error>1e-8:raise ValueError('Contact repair moved a rigid skate')
    write_packet(result_path,**data)
    with np.load(path.parent/(path.stem+'_phase.npz')) as data:
        write_packet(path.parent/(version+'_phase.npz'),**dict(data))
    log(out,'verified_interior_repair',frames=len(ix),measured_frames=len(np.unique(fr[use])),
        native_gear_max_difference_m=error,path=str(result_path),sha256=_sha256(result_path))
    return result_path
