"""Choose smooth local limb adjustments using the actual skin and source projection."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_seed import log,write_packet
from .programme_skin_interior import closed_faces,inner_points
from .programme_world_fit import calibration
from .programme_world_ik import unit,swing,planted_leg
from .programme_world_motion import ProgrammeMotion,evaluate_fk,make_quat,quat_matrices,with_local_quaternions
from .programme_world_player import equipment
from rinkspace.viewer3d.data import shell_triangles,ribbon_triangles


def _filmed_leg_constraints(observations, out, shot, clock, packet, rows, camera,
                            scale, mesh, marks, tensor,*,shafts=None,leg_joints=None):
    """Bind measured knees and boots and the filmed silhouette to these poses."""
    import json
    import cv2
    import torch
    from .programme_skin_outline import source_mask

    data=json.loads(observations.read_text(encoding='utf8'))
    if data['source_sha256']!=str(packet['source_sha256']):
        raise ValueError('Leg readings belong to a different film')
    np.testing.assert_array_equal(data['time_base'],packet['time_base'])
    tick=clock[rows]
    material=['left_knee','right_knee','left_boot','right_boot']
    reads=[row for section in data['regions'] if section['shot']==shot for row in section['rows']
           if row['role']=='fit' and row['material'] in material and tick[0]<=row['pts']<=tick[-1]]
    if not reads:raise ValueError('Missing source readings for the crossing')
    frames=np.searchsorted(tick,[r['pts'] for r in reads])
    np.testing.assert_array_equal(tick[frames],[r['pts'] for r in reads])
    parts=[material.index(r['material']) for r in reads]
    observed=tensor([r['uv'] for r in reads])
    uv,jac=camera.with_jacobian(marks/scale,rows)
    mark_uv,mark_jac=tensor(uv),tensor(jac/scale)
    shape=mesh.shape
    samples=mesh.detach().cpu().numpy().reshape(len(rows),-1,3)
    uv,jac=camera.with_jacobian(samples/scale,rows)
    skin_uv,skin_jac=tensor(uv),tensor(jac/scale)
    with np.load(source_mask(out,shot)) as z:
        idx=np.searchsorted(z['pts'],tick)
        np.testing.assert_array_equal(z['pts'][idx],tick)
        roi=z['roi'][idx];bits=z['mask_bits'][idx];quality=z['quality'][idx]
    distances=[]
    for packed,box in zip(bits,roi):
        mask=np.unpackbits(packed,axis=1)
        outside=cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
        distances.append(outside*(box[2]/len(mask)))
    field=tensor(np.stack(distances))[:,None]
    origin=tensor(roi[:,:2]);width=tensor(roi[:,2])
    confidence=tensor(np.clip((quality-.50)/.27,0,1))
    if shafts is not None:
        doc=json.loads(shafts.read_text(encoding='utf8'))
        if doc['source_sha256']!=data['source_sha256'] or doc['shot']!=shot:raise ValueError('Wrong shot for shin segments')
        np.testing.assert_array_equal(doc['time_base'],packet['time_base'])
        lines=[r for r in doc['rows'] if r['role']=='fit' and tick[0]<=r['pts']<=tick[-1]]
        if not lines:raise ValueError('No visible shin in the selected interval')
        fi=np.searchsorted(tick,[r['pts'] for r in lines])
        np.testing.assert_array_equal(tick[fi],[r['pts'] for r in lines])
        sides=np.array([int(r['foot']=='right') for r in lines])
        shafts_uv=tensor([r['visible_centreline'] for r in lines])
        uv,jac=camera.with_jacobian(leg_joints/scale,rows)
        pivots,derivative=tensor(uv),tensor(jac/scale)
    def loss(pose,shift):
        projected=mark_uv+(mark_jac@shift[...,None]).squeeze(-1)
        error=(projected[frames,parts]-observed).norm(dim=1)
        change=(pose-mesh).reshape(shape[0],-1,3)
        projected_skin=skin_uv+(skin_jac@change[...,None]).squeeze(-1)
        grid=2*(projected_skin-origin[:,None])/width[:,None,None]-1
        outside=torch.nn.functional.grid_sample(field,grid[:,:,None],padding_mode='border',
                                               align_corners=False)[:,0,:,0]
        visible=torch.relu(outside-3.)
        total=(9*(torch.sqrt(1+(error/5.)**2)-1).mean()
               +2*(confidence*(visible.topk(12,dim=1).values/6.).square().mean(1)).mean())
        if shafts is not None:
            joint_uv=pivots+(derivative@shift[...,None]).squeeze(-1)
            start=joint_uv[fi,sides];vec=joint_uv[fi,2+sides]-start
            ray=shafts_uv-start[:,None]
            station=((ray*vec[:,None]).sum(2)/vec.square().sum(1)[:,None].clamp_min(1.)).clamp(0,1)
            distance=(ray-station[:,:,None]*vec[:,None]).norm(dim=2)
            total+=12*(torch.sqrt(1+(distance/4.)**2)-1).mean()
        return total
    return loss


def route_crossed_legs(reg,out,path,version,windows,*,observations=None,shafts=None,plants=None,witness_reference=None):
    """Separate the subject's posed leg cross sections along a continuous observed motion."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from .programme_ice_brush import material_transport
    from .programme_held_pose import ease

    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    def normalized(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(.0001)
    fn=ProgrammeMotion(path);p=fn.packet;_,pts,_,cam=calibration(reg)
    np.testing.assert_array_equal(pts,p['pts'])
    rest=p['rest'];bones=[1,2,4,5,7,8];q=p['local_quaternion'].copy();root=p['pelvis_world_m'].copy()
    if plants is not None:
        import json
        source=json.loads(plants.read_text(encoding='utf8'))
        if source['source_sha256']!=str(p['source_sha256']):raise ValueError('Different film for the loaded leg')
        np.testing.assert_array_equal(source['time_base'],p['time_base'])
    if witness_reference is not None:
        reference=ProgrammeMotion(witness_reference).packet
        for key in ('pts','rest','betas','source_sha256','camera_sha256','mount_local_m'):
            np.testing.assert_array_equal(reference[key],p[key])
        with np.load(witness_reference.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(witness_reference):raise ValueError('Wrong leg skin material')
            witness=dict(z)
    with np.load(SMPLX_MODEL) as model:
        sh=model['v_template']+model['shapedirs'][:,:,:10]@p['betas']
        weights=model['weights'];rings=[]
        for side in (0,1):
            leg_weights=weights[:,[1+side,4+side,7+side]].sum(1)
            ring_ids=[]
            for a,b in [(1+side,4+side),(4+side,7+side)]:
                vec=rest[b]-rest[a];axis=unit(vec)
                u=unit(np.cross(axis,[0,0,1]));v=unit(np.cross(axis,u))
                d=sh-rest[a];frac=d@vec/(vec@vec)
                radial=d-frac[:,None]*vec
                for level in np.linspace(.14,.92,8):
                    band=(abs(frac-level)<.055)&(leg_weights>.60)&(np.linalg.norm(radial,axis=1)<.19)
                    ids=np.flatnonzero(band)
                    if len(ids)<4:raise ValueError('Missing shaped leg cross section')
                    directions=np.cos(np.pi*np.arange(8)/4)[:,None]*u+np.sin(np.pi*np.arange(8)/4)[:,None]*v
                    ring_ids.append(ids[np.argmax(radial[ids]@directions.T,axis=0)])
            rings.append(np.asarray(ring_ids))
        all_ids=np.unique(rings)
        if witness_reference is not None:
            material_time=fn.times[witness['frames']]
            within=np.logical_or.reduce([(material_time>=a-.24)&(material_time<=b+.24) for a,b in windows])
            solid_pair=np.isin(witness['part'],[1,2]).all(1)
            active=within & solid_pair & (witness['gap']<-.008)
            all_ids=np.union1d(all_ids,witness['material'][active].ravel())
        order=np.searchsorted(all_ids,np.asarray(rings))
        mat=(sh[all_ids],weights[all_ids],model['posedirs'][all_ids].reshape(-1,486).T.copy())
    scale=cam.info['metres_per_scene_unit'];tr=T(rest);material_ids=torch.as_tensor(order,device='cuda')
    results=[]
    for a,b in windows:
        rows=np.flatnonzero((fn.times>=a-.23)&(fn.times<=b+.23))
        if not len(rows) or len(set(cam.shot_ids[rows]))!=1:raise ValueError('Leg clearance spans a cut')
        t=fn.times[rows];f=T(ease((t-t[0])/.14)*ease((t[-1]-t)/.14))
        local=quat_matrices(q[rows]);j,R,mount,_=evaluate_fk(root[rows],local,p,p['mount_local_m'])
        j0=T(j);r0=T(R);base=T(local);n=len(t)
        skin=material_transport(p,mat,bones,local,base,j0,r0,tr,T)
        old_marks=np.concatenate((j[:,[4,5]],mount.mean(2)),axis=1)
        _,jac=cam.with_jacobian(old_marks/scale,rows);J=T(jac/scale)
        # A supporting skate can rotate its knee around the hip-ankle line.
        # Only a leg with measured clearance can move its ankle in depth.
        free=T(ease((mount[:,:,3:,2].min(2)-.018)/.065))
        if plants is not None:
            marked=np.full(n,np.nan)
            for event in source['spins']:
                if event['shot']!=cam.shot_ids[rows[0]]:continue
                for ground in event['ground']:
                    lo,hi=ground['range'];marked[(t>=lo)&(t<=hi)]=int(ground['side']=='right')
            visible=np.flatnonzero(np.isfinite(marked))
            if not len(visible):raise ValueError('No photographed stance in this interval')
            right=np.interp(t,t[visible],marked[visible])
            pinned=T(np.column_stack((1-right,right)));free=torch.ones_like(free)
            _,body_jac=cam.with_jacobian(j[:,[0,9,15]]/scale,rows)
            body_jac=T(body_jac/scale)
        contacts=None;skin_contacts=None
        if witness_reference is not None:
            take=(np.isin(witness['frames'],rows)&np.isin(witness['joint'],bones).all(1)&(witness['gap']<-.010))
            if np.any(take):
                contacts=(witness['frames'][take]-rows[0],
                          np.vectorize(bones.index)(witness['joint'][take]),T(witness['offset'][take]),T(witness['normal'][take]))
            take=active & np.isin(witness['frames'],rows)
            if take.any():
                wi=witness['frames'][take]-rows[0]
                vertex=np.searchsorted(all_ids,witness['material'][take])
                carrier=witness['joint'][take,1]
                direction=(R[wi,carrier]@witness['normal'][take,:,None]).squeeze(-1)
                skin_contacts=(wi,vertex,T(witness['barycentric'][take]),T(direction))
        x=torch.nn.Parameter(T(np.zeros((n,2,5))));opt=torch.optim.Adam([x],lr=.028)
        femur=tr[[4,5]]-tr[[1,2]];shin=tr[[7,8]]-tr[[4,5]]
        def pose():
            ctrl=x*f[:,None,None]
            h=r0[:,[1,2]]@axis_angle_to_matrix(ctrl[:,:,:3]*free[:,:,None])
            knee=base[:,[4,5]]@axis_angle_to_matrix(ctrl[:,:,3,None]*free[:,:,None]*T([1,0,0]))
            lower=h@knee;upper_offset=(h@femur[...,None]).squeeze(-1)
            offset=upper_offset+(lower@shin[...,None]).squeeze(-1)
            swivel=axis_angle_to_matrix(normalized(offset)*ctrl[:,:,4,None])
            h=swivel@h;lower=h@knee
            K=j0[:,[1,2]]+(swivel@upper_offset[...,None]).squeeze(-1)
            A=j0[:,[1,2]]+offset
            loc=torch.cat((r0[:,:1].transpose(-1,-2)@h,knee,lower.transpose(-1,-2)@r0[:,[7,8]]),1)
            position=torch.cat((j0[:,[1,2]],K,A),1);orientation=torch.cat((h,lower,r0[:,[7,8]]),1)
            xyz=skin(dict(zip(bones,position.unbind(1))),dict(zip(bones,orientation.unbind(1))),dict(zip(bones,loc.unbind(1))))
            common=(pinned[:,:,None]*(j0[:,[7,8]]-A)).sum(1) if plants is not None else torch.zeros_like(A[:,0])
            return loc,position+common[:,None],xyz[:,material_ids]+common[:,None,None,None],ctrl,orientation,common,xyz
        filmed=None
        if observations is not None:
            _,_,baseline_skin,_,_,_,_=pose()
            marks=np.concatenate((j[:,[4,5]],mount[:,:,:3].mean(2)),axis=1)
            filmed=_filmed_leg_constraints(observations,out,cam.shot_ids[rows[0]],pts,p,rows,cam,
                                           scale,baseline_skin.detach(),marks,T,shafts=shafts,leg_joints=j[:,[4,5,7,8]])
        last=480 if filmed is not None else 250
        for step in range(last+1):
            loc,P,geometry,ctrl,orientation,common,skin_vertices=pose()
            centres=geometry.mean(3);radial=geometry-centres[:,:,:,None]
            delta=centres[:,1,None]-centres[:,0,:,None]
            direction=normalized(delta)
            reach0=(radial[:,0,:,None]*direction[:,:,:,None]).sum(-1).amax(3)
            reach1=-(radial[:,1,None]*direction[:,:,:,None]).sum(-1).amin(3)
            tangent=normalized(torch.cat((P[:,2:4]-P[:,:2],P[:,4:6]-P[:,2:4]),1))
            axis0=tangent[:,[0]*8+[2]*8,None];axis1=tangent[:,None,[1]*8+[3]*8]
            # Adjacent narrow disks represent a continuous limb. Cap their
            # support along the limb axis using their measured station spacing.
            axial=.025*((direction*axis0).sum(-1).abs()+(direction*axis1).sum(-1).abs())
            depth=torch.relu(reach0+reach1+axial-delta.norm(dim=-1)-.005)
            severe=depth.flatten(1).topk(5,dim=1).values
            loss=3*(severe/.012).square().mean()+.26*(severe.amax()/.012).square()
            if plants is not None:
                body_change=(body_jac@common[:,None,:,None]).squeeze(-1).norm(dim=2)
                loss+=.9*(body_change/8).square().mean()+.28*(common/.055).square().mean()
                loss+=1.2*(torch.diff(common,n=2,dim=0)/.004).square().mean()
            if contacts is not None:
                wi,bi,offset,normals=contacts
                M=orientation[wi[:,None],bi]
                witness_points=P[wi[:,None],bi]+(M@offset[...,None]).squeeze(-1)
                direction=(M[:,1]@normals[...,None]).squeeze(-1)
                gap=((witness_points[:,0]-witness_points[:,1])*direction).sum(1)
                depth=torch.relu(.001-gap)/.009
                loss+=2*depth.square().mean()+.8*depth.amax().square()
            if skin_contacts is not None:
                wi,vertex,bary,direction=skin_contacts
                samples=skin_vertices[wi[:,None],vertex]
                inner=samples[:,0];face=samples[:,1:]
                boundary=(face*bary[:,:,None]).sum(1)
                # Skin weights across the knee and pose-dependent blend shapes move
                # both the penetrating vertex and the triangle it crossed.
                face_normal=normalized(torch.cross(face[:,1]-face[:,0],face[:,2]-face[:,0],dim=1))
                if step==0:
                    normal_sign=torch.sign((face_normal.detach()*direction).sum(1,keepdim=True))
                gap=((inner-boundary)*face_normal*normal_sign).sum(1)
                miss=torch.relu(.003-gap)/.007
                loss+=5*miss.square().mean()+2.5*miss.amax().square()
            shifts=P[:,2:]-j0[:,[4,5,7,8]]
            px=(J@shifts[...,None]).squeeze(-1).norm(dim=-1)
            if filmed is None:
                loss+=(px/T([5.,5.,3.,3.])).square().mean()+.22*(px.amax()/8).square()
            else:
                loss+=filmed(geometry,shifts)+.24*(px/T([14.,14.,7.,7.])).square().mean()
                # Observe the continuous path in the rotating pelvis frame.
                # Regularising changes alone would preserve a bad input kink.
                relative_pose=(r0[:,:1].transpose(-1,-2)@(P[:,2:]-j0[:,0,None])[...,None]).squeeze(-1)
                acc=torch.diff(relative_pose,n=2,dim=0).norm(dim=2)
                loss+=1.8*(acc/.009).square().mean()+.35*(acc.amax()/.025).square()
                loss+=3*(severe/.009).square().mean()
                if shafts is not None:
                    # The photographed shins pass across each other; the thighs
                    # still emerge on their anatomical sides of the pelvis.
                    lateral=normalized(P[:,1]-P[:,0])
                    for section in (3,5,7):
                        separation=((centres[:,1,section]-centres[:,0,section])*lateral).sum(1)
                        loss+=((torch.relu(.090-separation)/.018).square()*f).mean()
            loss+=.32*(shifts/.066).square().mean()+.50*(ctrl/.42).square().mean()
            loss+=.6*(torch.diff(ctrl,dim=0)/.065).square().mean()+1.4*(torch.diff(ctrl,n=2,dim=0)/.026).square().mean()
            relative=(r0[:,:1].transpose(-1,-2)@shifts[...,None]).squeeze(-1)
            loss+=1.5*(torch.diff(relative,n=2,dim=0)/.0038).square().mean()
            rise=mount[:,:,3:,2].min(2)+shifts[:,2:,2].detach().cpu().numpy() if step==last else None
            loss+=3*(torch.relu(-T(mount[:,:,3:,2].min(2))-shifts[:,2:,2])/.003).square().mean()
            if step==last:break
            opt.zero_grad();loss.backward();opt.step()
            if step in (round(last*.52),round(last*.79),round(last*.91)):opt.param_groups[0]['lr']*=.42
        fitted=make_quat(loc.detach().cpu().numpy());old=q[np.ix_(rows,bones)]
        q[np.ix_(rows,bones)]=np.where((fitted*old).sum(2,keepdims=True)<0,-fitted,fitted)
        root[rows]+=common.detach().cpu().numpy()
        results.append(dict(source_s=[a,b],max_pixel_change=float(px.max().detach()),
                            minimum_rail_m=float(rise.min())))
    update=with_local_quaternions(p,q,pelvis_world_m=root,leg_volume_parent_sha256=_sha256(path))
    if observations is not None:update['leg_volume_source_sha256']=_sha256(observations)
    if shafts is not None:update['leg_shaft_source_sha256']=_sha256(shafts)
    if plants is not None:update['leg_stance_source_sha256']=_sha256(plants)
    if witness_reference is not None:update['leg_skin_reference_sha256']=_sha256(witness_reference)
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'posed_leg_sections',parameter_sha256=_sha256(dest),windows=results)
    return dest


def arm_skin_depth(reg,out,path,version,*,source_reads=None,source_windows=None):
    """Move a photographed arm in depth around the current body surface."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from rinkspace.viewer3d.data import ResultCatalog,CachedSequence
    def T(v):return torch.as_tensor(np.asarray(v),dtype=torch.float32,device='cuda')
    fn=ProgrammeMotion(path);p=fn.packet;_,pts,_,cam=calibration(reg)
    photo_rows=[]
    if source_reads is not None:
        import json
        readings=json.loads(source_reads.read_text(encoding='utf8'))
        if readings['source_sha256']!=str(p['source_sha256']):raise ValueError('Different film for the arm trajectory')
        np.testing.assert_array_equal(readings['time_base'],p['time_base'])
        photo_rows=[dict(row,shot=section['shot']) for section in readings['regions'] for row in section['rows']
                    if row['role']=='fit' and row['material'].endswith(('wrist','palm'))]
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    if cat.variants[0]['parameter_sha256']!=_sha256(path):raise ValueError('Unmatched posed mesh for arm clearance')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    with np.load(path.with_suffix('')/'surface_interior.npz') as f:
        if str(f['parameter_sha256'])!=_sha256(path):raise ValueError('Unmatched penetration witnesses')
        z=dict(f)
    with np.load(SMPLX_MODEL) as smpl:
        weights=smpl['weights'];faces=smpl['f'].astype(int);joints=skin_assignment(SimpleNamespace(weights=weights))
        if source_reads is not None or 'mass_plane_position_m' in p:
            shape=smpl['v_template']+smpl['shapedirs'][:,:,:10]@p['betas']
            directions=smpl['posedirs']
    labels=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[joints]
    parts=np.eye(10,dtype=int)[labels[faces]].sum(1).argmax(1);result=p['local_quaternion'].copy();runs=[]
    for s in (0,1):
        limb=[16+s,18+s,20+s];arm_parts=[6+s,8+s]
        other=[0,1,2,3,4,5]
        both=z['part'];relevant=((np.isin(both[:,0],arm_parts)&np.isin(both[:,1],other))|
                                (np.isin(both[:,1],arm_parts)&np.isin(both[:,0],other)))
        deep=relevant&(z['gap']<-.030)
        if source_windows is not None:
            in_scope=np.zeros(len(pts),bool)
            for a,b in source_windows:
                if not fn.times[0]<=a<b<=fn.times[-1]:raise ValueError('Invalid source window for arm clearance')
                in_scope|=(fn.times>=a)&(fn.times<=b)
            deep&=in_scope[z['frames']]
        core=np.unique(z['frames'][deep])
        for group in np.split(core,np.where(np.diff(core)>15)[0]+1):
            if not len(group):continue
            rows=np.arange(max(0,group.min()-8),min(len(pts),group.max()+9));n=len(rows);t=fn.times[rows]
            relevant_group=relevant&np.isin(z['frames'],group)&(z['gap']<-.015)
            pairs=set()
            for a,b in both[relevant_group]:pairs.add((a,b) if a in arm_parts else (b,a))
            weight=np.clip(np.minimum(rows-rows[0],rows[-1]-rows)/6,0,1);weight=weight**3*(10-15*weight+6*weight**2)
            gain=T(weight)[:,None,None];state=fn(t);j=state['joints'];r=state['rotations'];base=quat_matrices(result[rows][:,limb])
            pool={};orig=np.asarray(seq.vertices[rows],np.float64)
            marked=[row for row in photo_rows if row['shot']==cam.shot_ids[rows[0]]
                    and row['material'].startswith(('left','right')[s]) and pts[rows[0]]<=row['pts']<=pts[rows[-1]]]
            if marked:
                pairs.update((arm_part,body_part) for arm_part in arm_parts for body_part in (0,1,2))
            for a,b in pairs:
                # Use the changed surface and a neighbourhood on the opposing
                # segment. Recompute correspondences as the hand moves around it.
                cand=np.where(labels==a)[0][::4];tri=faces[parts==b]
                tri_xyz=orig[:,tri];centres=tri_xyz.mean(2)
                normals=unit(np.cross(tri_xyz[:,:,1]-tri_xyz[:,:,0],tri_xyz[:,:,2]-tri_xyz[:,:,0]))
                trees=[cKDTree(v) for v in centres]
                near=np.any([tree.query(orig[k,cand])[0]<.15 for k,tree in enumerate(trees)],axis=0)
                ids=cand[near]
                if not len(ids):continue
                membership=np.full(len(p['parents']),-1,int)
                for k,par in enumerate(p['parents']):
                    if k in limb:membership[k]=limb.index(k)
                    elif par>=0:membership[k]=membership[par]
                W=np.stack([weights[ids][:,membership==k].sum(1) for k in range(3)],1)
                offset=(r[:,None,limb].swapaxes(-1,-2)@(orig[:,ids,None]-j[:,None,limb])[:,:,:,:,None]).squeeze(-1)
                pool[a,b]=dict(trees=trees,centres=centres,normals=normals,old=T(orig[:,ids]),offset=T(offset),weights=T(W))
            if not pool:continue
            parent=T(r[:,p['parents'][limb[0]]]);origin=T(j[:,limb[0]])
            offsets=T(np.diff(p['rest'][limb],axis=0));old=T(base);j0=T(j[:,limb])
            constrained='mass_plane_position_m' in p
            if constrained:
                which=np.flatnonzero(np.isin(p['mass_ids'],limb))
                arm_ids=[limb.index(k) for k in p['mass_ids'][which]]
                local_mass=T(p['mass_offsets'][which]);mass=T(p['mass_fraction'][which])[None,:,None]
                previous_mass=j0[:,arm_ids]+(T(r[:,p['mass_ids'][which]])@local_mass[:,:,None]).squeeze(-1)
            scale=cam.info['metres_per_scene_unit'];_,jac=cam.with_jacobian(j[:,limb]/scale,rows);J=T(jac/scale)
            witness_loss=None
            if marked or constrained:
                from .programme_ice_brush import material_transport
                selected=relevant & np.isin(z['frames'],rows) & (z['gap']<-.006)
                wi=z['frames'][selected]-rows[0];vertex=z['material'][selected];ids=np.unique(vertex)
                mat=(shape[ids],weights[ids],directions[ids].reshape(-1,486).T)
                original=quat_matrices(p['local_quaternion'][rows])
                move=material_transport(p,mat,limb,original,T(original),T(j),T(r),T(p['rest']),T)
                index=np.searchsorted(ids,vertex)
                carrier=z['joint'][selected,1]
                outward=T((r[wi,carrier]@z['normal'][selected,:,None]).squeeze(-1))
                bary=T(z['barycentric'][selected])
                def witness_loss(local,R,P):
                    skin=move(dict(zip(limb,P.unbind(1))),dict(zip(limb,R.unbind(1))),dict(zip(limb,local.unbind(1))))
                    actual=skin[wi[:,None],index];triangle=actual[:,1:]
                    normal=torch.nn.functional.normalize(torch.cross(triangle[:,1]-triangle[:,0],
                                                                      triangle[:,2]-triangle[:,0],dim=1),dim=1)
                    normal=normal*torch.sign((normal.detach()*outward).sum(1,keepdim=True))
                    gap=((actual[:,0]-(triangle*bary[:,:,None]).sum(1))*normal).sum(1)
                    miss=torch.relu(.003-gap)/.007
                    return 3.*miss.square().mean()+1.5*miss.amax().square()
            if marked:
                hand=p['rest'][np.array([25,28,31,34])+15*s].mean(0)-p['rest'][20+s]
                hand_offset=T(hand)
                material=np.stack((j[:,20+s],j[:,20+s]+r[:,20+s]@hand),1)
                original_mark,Jm=cam.with_jacobian(material/scale,rows)
                row_ids=np.searchsorted(pts[rows],[v['pts'] for v in marked]);mark_ids=[int(v['material'].endswith('palm')) for v in marked]
                measured=T(np.array([v['uv'] for v in marked])-original_mark[row_ids,mark_ids])
                original_material=T(material);photo_jac=T(Jm[row_ids,mark_ids]/scale)
            ctrl=torch.nn.Parameter(torch.zeros((n,3,3),device='cuda'));opt=torch.optim.Adam([ctrl],lr=.022)
            def pose():
                local=old@axis_angle_to_matrix(gain*ctrl)
                radius=parent@local[:,0];fore=radius@local[:,1];hand=fore@local[:,2]
                elbow=origin+radius@offsets[0];wrist=elbow+fore@offsets[1]
                return local,torch.stack((radius,fore,hand),1),torch.stack((origin,elbow,wrist),1)
            for epoch in range(170):
                local,R,P=pose();root_shift=0.
                if constrained:
                    changed_mass=P[:,arm_ids]+(R[:,arm_ids]@local_mass[:,:,None]).squeeze(-1)
                    root_shift=((previous_mass-changed_mass)*mass).sum(1,keepdim=True)
                image=(J@(P+root_shift-j0)[:,:,:,None]).squeeze(-1)
                loss=.72*(image/5).square().mean()+.10*(image.norm(dim=2).amax()/6).square()
                if constrained:loss+=(root_shift[:,:,2]/.0009).square().mean()
                loss+=.24*(gain*ctrl/.32).square().mean()
                loss+=.50*(torch.diff(gain*ctrl,n=2,dim=0)/.040).square().mean()
                if witness_loss is not None:
                    loss+=witness_loss(local,R,P)
                if marked:
                    current=torch.stack((P[:,2],P[:,2]+R[:,2]@hand_offset),1)+root_shift
                    delta=(current-original_material)[row_ids,mark_ids]
                    error=(photo_jac@delta[:,:,None]).squeeze(-1)-measured
                    loss+=1.8*(torch.sqrt(1.+error.square().sum(1)/36.)-1.).mean()
                for surface in pool.values():
                    shift=P[:,None]+(R[:,None]@surface['offset'][:,:,:,:,None]).squeeze(-1)
                    xyz=surface['old']+((shift-surface['old'][:,:,None])*surface['weights'][None,:,:,None]).sum(2)
                    if epoch%5==0:
                        xx=xyz.detach().cpu().numpy()
                        idx=np.stack([tree.query(points)[1] for tree,points in zip(surface['trees'],xx)])
                        ii=np.arange(n)[:,None]
                        surface['at']=T(surface['centres'][ii,idx]);surface['normal']=T(surface['normals'][ii,idx])
                        surface['near']=T(np.linalg.norm(surface['centres'][ii,idx]-xx,axis=2)<.12)
                    gap=((xyz-surface['at'])*surface['normal']).sum(2)
                    depth=torch.relu(-.008-gap)*surface['near']/.014
                    loss+=7*depth.square().mean()+.7*depth.amax().square()
                opt.zero_grad();loss.backward();opt.step()
                if epoch in (90,130,153):opt.param_groups[0]['lr']*=.45
            fitted=make_quat(pose()[0].detach().cpu().numpy());old_q=result[np.ix_(rows,limb)]
            result[np.ix_(rows,limb)]=np.where((old_q*fitted).sum(2,keepdims=True)<0,-fitted,fitted)
            runs.append([s,float(t[0]),float(t[-1])])
    update=with_local_quaternions(p,result)
    if source_reads is not None:update['arm_depth_photo_sha256']=_sha256(source_reads)
    if 'mass_plane_position_m' in p:
        from .programme_mass_height import synchronize_native_root
        synchronize_native_root(update)
        changed=np.any(p['local_quaternion']!=result,axis=(1,2))
        outside=~np.convolve(changed.astype(int),np.ones(3,dtype=int),'same').astype(bool)
        for key in ('pelvis_world_m','pelvis_velocity_offset_m_s'):
            if key in p:update[key][outside]=p[key][outside]
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'arm_skin_depth',input=_sha256(path),parameter_sha256=_sha256(dest),runs=runs)
    return dest


def restore_near_crossings(out,path,reference,version,*,depth=.03,inner=.045,outer=.17,increased_by=None):
    """Taper a local correction back to the preceding pose around new deep crossings."""
    fn=ProgrammeMotion(path);base=fn.packet;ref=ProgrammeMotion(reference).packet
    for key in ('source_sha256','camera_sha256','pts','time_base','rest','betas','mount_local_m'):
        np.testing.assert_array_equal(base[key],ref[key])
    def maximum_depth(par):
        with np.load(par.with_suffix('')/'surface_interior.npz') as witness:
            if str(witness['parameter_sha256'])!=_sha256(par):raise ValueError('Wrong mesh witness')
            peak=np.zeros(len(fn.times));np.maximum.at(peak,witness['frames'],-witness['gap'])
            return peak
    current,earlier=maximum_depth(path),maximum_depth(reference)
    worse=earlier<=depth
    if increased_by is not None:
        if increased_by<=0:raise ValueError('Expected a positive change in signed depth')
        worse|=current-earlier>increased_by
    bad=np.flatnonzero((current>depth)&worse)
    if not len(bad) or not 0<=inner<outer:raise ValueError('Missing new intersections or invalid taper')
    dt=np.min(abs(fn.times[:,None]-fn.times[bad]),axis=1)
    u=np.clip((outer-dt)/(outer-inner),0,1);u=u**3*(10-15*u+6*u**2)
    ix=u>0
    root=base['pelvis_world_m'].copy();q=base['local_quaternion'].copy()
    root[ix]+=u[ix,None]*(ref['pelvis_world_m'][ix]-root[ix])
    old=Rotation.from_quat(q[ix].reshape(-1,4))
    other=Rotation.from_quat(ref['local_quaternion'][ix].reshape(-1,4))
    factors=np.repeat(u[ix],q.shape[1])[:,None]
    moved=(old*Rotation.from_rotvec((old.inv()*other).as_rotvec()*factors)).as_quat().reshape(q[ix].shape)
    q[ix]=np.where((q[ix]*moved).sum(2,keepdims=True)<0,-moved,moved)
    dest=path.with_name(version+'.npz')
    updated=with_local_quaternions(base,q,pelvis_world_m=root)
    if 'mass_plane_position_m' in base:
        from .programme_mass_height import synchronize_native_root
        for key in ('mass_plane_position_m','mass_plane_velocity_m_s','mass_height_pts','mass_height_position_m',
                    'mass_height_velocity_m_s','mass_height_acceleration_m_s2'):
            if key in base or key in ref:np.testing.assert_array_equal(base[key],ref[key])
        synchronize_native_root(updated)
        outside=~np.convolve(ix.astype(int),np.ones(3,dtype=int),'same').astype(bool)
        for field in ('pelvis_world_m','pelvis_velocity_offset_m_s'):
            if field in base:updated[field][outside]=base[field][outside]
    write_packet(dest,**updated)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'restore_new_mesh_crossings',reference=_sha256(reference),input=_sha256(path),
        native_pts=base['pts'][bad].tolist(),inner_s=inner,outer_s=outer,path=str(dest),sha256=_sha256(dest))
    return dest


def fit(reg,out,path,previous,version,threshold=.029,*,preserve_skates=False,lower_only=False,preserve_ice=False,whole_skin=False,
        source_windows=None,blend_reference=None,contact_files=(),material_pair=None,pose_reads=()):
    import torch
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    _,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    mount=p['mount_local_m'];root=p['pelvis_world_m'];rest=p['rest'];sh=equipment(p)
    if blend_reference is None:
        with np.load(path.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(path):raise ValueError('Wrong skin witnesses')
            f,part,gap,mat_id=z['frames'],z['part'],-z['gap'],z['material']
            witness_bones,witness_offset,witness_normal=z['joint'],z['offset'],z['normal']
    with np.load(SMPLX_MODEL) as model:
        weights=T(model['weights']);shape=T(model['v_template']+np.einsum('vck,k->vc',model['shapedirs'][:,:,:10],p['betas']))
        dirs=T(model['posedirs'].transpose(2,0,1).reshape(486,-1).copy());tri=model['f'].astype(int)
        segment=skin_assignment(SimpleNamespace(weights=model['weights']))
    label=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[segment]
    pinned=[]
    for file in contact_files:
        import json
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Wrong film for pinned ice contacts')
        for row in doc.get('knee_contacts',[]):
            s=('left','right').index(row['side'])
            pinned.append((*row['range'],np.flatnonzero(np.isin(label,[1+s,3+s]) &
                          (np.linalg.norm(shape.cpu().numpy()-rest[4+s],axis=1)<.14))))
        if 'hand_on_ice_s' in doc:
            s=('left','right').index(doc['hand'])
            pinned.append((*doc['hand_on_ice_s'],np.flatnonzero(label==8+s)))
    parts=np.eye(14,dtype=int)[label[tri]].sum(1).argmax(1)
    nb=len(label);shell=shell_triangles(sh[0,:14]);rail=14+ribbon_triangles((len(sh[0])-14)//2)
    faces=[tri[parts==k] for k in range(10)]+[nb+k*len(sh[0])+shell for k in (0,1)]+[nb+k*len(sh[0])+rail for k in (0,1)]
    nv=nb+2*len(sh[0]);closed=[closed_faces(v,nv) for v in faces[:10]]
    if whole_skin:
        from .programme_world_surface_review import mesh_scanner,crossing_faces
        combined=np.concatenate(faces)
        region=np.repeat(np.arange(len(faces)),[len(v) for v in faces])
        scanner=mesh_scanner(combined,nv)
    def whole_depth(points,baseline_ids):
        pairs=crossing_faces(points,combined,region,scanner)
        worst=0.
        for a,b in np.unique(np.sort(region[pairs],axis=1),axis=0):
            selected=pairs[np.all(np.sort(region[pairs],axis=1)==[a,b],axis=1)]
            for src,dst in ((a,b),(b,a)):
                if dst>=10:continue
                hit=selected[region[selected]==src]
                region_points=np.unique(faces[src])
                boundary=points[faces[dst]].reshape(-1,3)
                in_box=np.all((points[region_points]>=boundary.min(0))&(points[region_points]<=boundary.max(0)),axis=1)
                ids=np.unique(np.r_[combined[hit].ravel(),region_points[in_box],baseline_ids.get((src,dst),[])].astype(int))
                tri,loops=closed[dst]
                verts=np.vstack((points,*[points[loop].mean(0) for loop in loops]))
                hits=inner_points(T(points[ids]),T(verts[tri]),len(faces[dst]))
                worst=max(worst,max((h[2] for h in hits),default=0.))
        return worst
    identity=torch.eye(3,device='cuda');rest_t=T(rest)
    mass_target=None
    if 'mass_plane_position_m' in p:
        mass_target=np.concatenate([fn(fn.times[i:i+256])['com'] for i in range(0,len(pts),256)])
    def posed(rows,local):
        j,R,g,mass=evaluate_fk(root[rows],local,p,mount)
        if mass_target is not None:
            shift=mass_target[rows]-mass
            j+=shift[:,None]
            g+=shift[:,None,None]
        rt=T(R);body=shape+((T(local[:,1:])-identity).flatten(1)@dirs).reshape(len(rows),nb,3)
        transforms=torch.cat((rt,(T(j)-(rt@rest_t[:,:,None]).squeeze(-1))[:,:,:,None]),3)
        lbs=(weights@transforms.flatten(2)).reshape(len(rows),nb,3,4)
        vertices=((lbs[:,:,:,:3]@body[:,:,:,None]).squeeze(-1)+lbs[:,:,:,3]).cpu().numpy()
        boots=j[:,[7,8],None]+np.einsum('nsij,skj->nski',R[:,[7,8]],sh)
        return np.concatenate((vertices,boots.reshape(len(rows),-1,3)),1),j,g
    if blend_reference is not None:
        import json
        from .programme_world_review import segment_error
        from .programme_source_knees import _match_mass_height
        if not whole_skin or not source_windows:raise ValueError('Pose blending needs a closed surface and source-clock interval')
        guide=ProgrammeMotion(blend_reference)
        for key in ('source_sha256','camera_sha256','pts','time_base','rest','mount_local_m','betas'):
            np.testing.assert_array_equal(guide.packet[key],p[key])
        old=guide.packet['local_quaternion'];final=p['local_quaternion'].copy()
        moved_root=p['pelvis_world_m'].copy();changed=np.zeros(len(pts),bool)
        levels=np.linspace(0,1,7);reports=[]
        observed=[];stances=[];anchored=np.zeros(len(pts),bool)
        for file in pose_reads:
            doc=json.loads(file.read_text(encoding='utf8'))
            if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Different filmed pose for surface clearance')
            np.testing.assert_array_equal(doc['time_base'],p['time_base'])
            observed.extend((e['shot'],r) for e in doc['regions'] for r in e['rows'] if r['role']=='fit')
            stances.extend((e['shot'],e['range'],e['pinned_runner']) for e in doc['regions'] if e.get('pinned_runner'))
        for a,b in source_windows:
            rows=np.flatnonzero((fn.times>=a)&(fn.times<=b))
            src=Rotation.from_quat(old[rows].reshape(-1,4))
            cur=Rotation.from_quat(final[rows].reshape(-1,4))
            delta=(src.inv()*cur).as_rotvec()
            scores=[];poses=[]
            film_cost=np.zeros((len(rows),len(levels)));read_count=np.zeros(len(rows))
            for level,amount in enumerate(levels):
                state=(src*Rotation.from_rotvec(amount*delta)).as_matrix().reshape(len(rows),55,3,3)
                xyz,joints,gear=posed(rows,state)
                scores.append([whole_depth(P,{}) for P in xyz]);poses.append(state)
                if pose_reads:
                    root_offset=(1-amount)*(guide.packet['pelvis_world_m'][rows]-root[rows])
                    marks=np.concatenate((joints,gear.reshape(len(rows),12,3)),1)+root_offset[:,None]
                    screen=cam.project(marks/cam.info['metres_per_scene_unit'],rows)
                    for shot,row in observed:
                        if not pts[rows[0]]<=row['pts']<=pts[rows[-1]]:continue
                        i=int(np.searchsorted(pts[rows],row['pts']))
                        if cam.shot_ids[rows[i]]!=shot or pts[rows[i]]!=row['pts']:raise ValueError('Missing filmed exposure')
                        side=int(row['material'].startswith('right'));m=row['material'].split('_')[-1]
                        joint=screen[i,:55];skate=screen[i,55:].reshape(2,6,2)[side]
                        if m in ('forearm','shin','rail'):
                            segment={'forearm':joint[[18+side,20+side]],'shin':joint[[4+side,7+side]],'rail':skate[3:]}[m]
                            error=segment_error(segment,np.linspace(*np.reshape(row['uv'],(2,2)),7))
                        else:
                            pixel={'palm':joint[np.array([25,28,31,34])+15*side].mean(0),'knee':joint[4+side],
                                   'wrist':joint[20+side],'collar':skate[0]}[m]
                            error=np.linalg.norm(pixel-row['uv'])
                        film_cost[i,level]+=np.hypot(1.,error/5.)-1
                        if level==0:read_count[i]+=1
            measured=np.array(scores).T
            # Each sampled pose is checked against the actual closed skin,
            # including parts outside the initial pair. Prefer the new filmed
            # pose whenever it preserves clearance in the original registration.
            cap=np.maximum(.0280,measured[:,:1]+.0003)
            excess=np.maximum(0,measured-cap)
            cost=(excess/.0004)**2+(.34*(np.maximum(measured-.024,0)/.005)**2)+(1-levels[None])**2
            if pose_reads:cost+=12*film_cost/np.maximum(1,read_count)[:,None]
            steps=(levels[:,None]-levels[None,:])**2*18
            prev=cost[0].copy();parents=np.zeros(cost.shape,int)
            for i in range(1,len(rows)):
                options=prev[:,None]+steps;parents[i]=options.argmin(0);prev=cost[i]+options.min(0)
            pick=np.empty(len(rows),int);pick[-1]=prev.argmin()
            for i in range(len(rows)-1,0,-1):pick[i-1]=parents[i,pick[i]]
            q=make_quat(np.asarray(poses)[pick,np.arange(len(rows))])
            final[rows]=np.where((q*final[rows]).sum(2,keepdims=True)<0,-q,q)
            fraction=levels[pick]
            moved_root[rows]=guide.packet['pelvis_world_m'][rows]+fraction[:,None]*(root[rows]-guide.packet['pelvis_world_m'][rows])
            support={side for shot,(lo,hi),side in stances if shot==cam.shot_ids[rows[0]] and a<=hi and lo<=b}
            if len(support)==1:
                s=int(support.pop()=='right');t=fn.times[rows]
                source,candidate=guide(t),fn(t)
                joints,_,skates,_=evaluate_fk(moved_root[rows],quat_matrices(q),p,mount)
                target=(1-fraction[:,None])*source['joints'][:,7+s]+fraction[:,None]*candidate['joints'][:,7+s]
                moved_root[rows,:2]+=target[:,:2]-joints[:,7+s,:2]
                z=(1-fraction)*source['skates'][:,s,3:,2].min(1)+fraction*candidate['skates'][:,s,3:,2].min(1)
                moved_root[rows,2]+=z-skates[:,s,3:,2].min(1)
                anchored[rows]=True
            changed[rows]=True
            reports.append(dict(source_s=[a,b],pts=pts[rows].tolist(),weight=fraction.tolist(),
                                baseline_max_m=measured[:,0].max(),input_max_m=measured[:,-1].max(),
                                selected_max_m=measured[np.arange(len(rows)),pick].max()))
        update=with_local_quaternions(p,final,pelvis_world_m=moved_root,knee_clearance_guide_sha256=_sha256(blend_reference))
        if pose_reads:update['clearance_film_reads_sha256']=np.asarray([_sha256(f) for f in pose_reads])
        if np.any(changed&~anchored):_match_mass_height(guide,update,changed&~anchored)
        dest=path.with_name(version+'.npz');write_packet(dest,**update)
        with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
        log(out,'source_pose_clearance_path',parameter_sha256=_sha256(dest),reference=_sha256(blend_reference),sections=reports)
        return dest
    full=p['local_quaternion'];result=full.copy();saved=[]
    guides=[]
    for v in previous:
        with np.load(v) as z:
            np.testing.assert_array_equal(z['pts'],pts);guides.append(z['local_quaternion'])
    lower={1,2,3,4,10,11,12,13}
    eligible=np.isin(part,list(lower)).all(1) if lower_only else np.ones(len(f),bool)
    if material_pair is not None:
        eligible &= (np.sort(part,axis=1)==np.sort(material_pair)).all(1)
    if source_windows is not None:
        eligible &= np.logical_or.reduce([(fn.times[f]>=a)&(fn.times[f]<=b) for a,b in source_windows])
    bad=np.unique(f[(gap>threshold)&eligible])
    for core in np.split(bad,np.flatnonzero(np.diff(bad)>15)+1):
        if not len(core):continue
        low,high=core[[0,-1]];rows=np.arange(max(0,low-12),min(len(pts),high+13))
        selected=np.isin(f,core)&(gap>threshold-.009)&eligible
        pairs=np.unique(np.sort(part[selected],axis=1),axis=0);kinds=set(pairs.ravel())
        alpha=np.clip(np.minimum(rows-low+12,high+12-rows)/9,0,1);alpha=alpha**3*(10-15*alpha+6*alpha**2)
        probe=np.unique(np.clip(np.r_[core,core-1,core+1,core-3,core+3,core-5,core+5],rows[0],rows[-1]))
        si=probe-rows[0];base=quat_matrices(full[rows]);xyz0,j0,g0=posed(probe,base[si])
        pos0,R0,_,_=evaluate_fk(root[rows],base,p,mount)
        k0=len(core)//2;anchor=core[k0];ii=anchor-rows[0]
        near_ids=np.unique(mat_id[selected].ravel())
        # Search around the real neighbourhood of the crossing while retaining
        # the complete opposing closed surface for accurate interior tests.
        surface={};orig=xyz0[np.searchsorted(probe,anchor)]
        for a,b in pairs:
            for u,v in [(a,b),(b,a)]:
                if v>=10:continue
                ids=np.unique(faces[u]);dist=cKDTree(orig[near_ids]).query(orig[ids])[0];surface[u,v]=ids[dist<.18]
        anatomical=[4,5,7,8,15,16,17,18,19,20,21]
        nodes0=np.concatenate((j0[:,anatomical],g0.reshape(len(probe),12,3)),1)
        scale=cam.info['metres_per_scene_unit'];uv0=cam.project(nodes0/scale,probe)
        def assess(xyz,exact):
            worst=0.
            for (u,v),ids in surface.items():
                if not len(ids):continue
                triangles,loops=closed[v]
                for points in xyz:
                    vs=points[ids];ft=points[faces[v]]
                    use=((vs>=ft.min((0,1))-.001)&(vs<=ft.max((0,1))+.001)).all(1)
                    if not use.any():continue
                    if exact:
                        arr=np.vstack((points,*[points[loop].mean(0) for loop in loops]))
                        hits=inner_points(T(vs[use]),T(arr[triangles]),len(ft))
                        worst=max(worst,max((h[2] for h in hits),default=0.))
                    else:
                        centres=ft.mean(1);distance,idx=cKDTree(centres).query(vs[use]);ds=vs[use]-centres[idx]
                        ns=unit(np.cross(ft[idx,1]-ft[idx,0],ft[idx,2]-ft[idx,0]))
                        signed=(ds*ns).sum(1);valid=distance<.079
                        worst=max(worst,(-signed[valid]).max(initial=0))
            return worst
        candidates=[]
        def consider(loc,name):
            if preserve_skates:
                _,_,candidate,_=evaluate_fk(root[probe],loc[si],p,mount)
                if np.max(np.linalg.norm(candidate-g0,axis=-1))>2e-6:return
            xyz,j,g=posed(probe,loc[si])
            for a,b,ids in pinned:
                on=(fn.times[probe]>=a)&(fn.times[probe]<=b)
                if on.any():
                    before=xyz0[on][:,ids,2].min(1);after=xyz[on][:,ids,2].min(1)
                    if np.any(abs(after)>np.maximum(abs(before)+.0009,.0028)):return
            if preserve_ice:
                contact=g0[:,:,3:,2].min(2)<.025
                if mass_target is not None and np.any(contact):
                    steel=g[:,:,3:,2].min(2);old_steel=g0[:,:,3:,2].min(2)
                    if np.max(abs(steel[contact]-old_steel[contact]))>.0015:return
                if np.any(g[:,:,:,2].min(2)<np.minimum(-.003,g0[:,:,:,2].min(2))-.00025):
                    return
                if np.any(contact) and np.max(np.abs(g[contact]-g0[contact]))>(.055 if whole_skin else .008):
                    return
            nodes=np.concatenate((j[:,anatomical],g.reshape(len(probe),12,3)),1)
            pix=np.linalg.norm(cam.project(nodes/scale,probe)-uv0,axis=2)
            if whole_skin and preserve_ice and np.any(contact) and np.max(pix[:,-12:].reshape(len(probe),2,6)[contact])>6:
                return
            change=np.linalg.norm(nodes-nodes0,axis=2)
            cost=.1*np.mean((pix/3)**2)+.23*(pix.max()/8)**2+.14*(change.max()/.06)**2
            score=cost+130*(max(0,assess(xyz,False)-.018)/.014)**2
            candidates.append((score,cost,name,loc))
        consider(base,'input')
        if whole_skin:
            # Use the camera ray to explore the missing depth component. For
            # legs solve the exact link lengths with the existing knee hinge.
            # For arms retain the elbow bend plane and wrist orientation.
            for s in (0,1):
                for leg in (False,True):
                    if leg and not kinds&{1+s,3+s,10+s,12+s}:continue
                    if not leg and not kinds&{6+s,8+s}:continue
                    first,middle,last=(1+s,4+s,7+s) if leg else (16+s,18+s,20+s)
                    A=pos0[:,first];B=pos0[:,middle];C=pos0[:,last]
                    ray=unit(C-cam.midpoint['centre'][rows]*scale)
                    if leg:
                        ray[:,2]=0;ray=unit(ray)
                    u=rest[middle]-rest[first];v=rest[last]-rest[middle]
                    l1,l2=np.linalg.norm(u),np.linalg.norm(v)
                    for shift in (-.18,-.12,-.075,-.040,.040,.075,.12,.18):
                        direction=unit(C-A+ray*(shift*alpha[:,None]))
                        reach=np.clip(np.linalg.norm(C-A+ray*(shift*alpha[:,None]),axis=1),abs(l1-l2)+1e-6,l1+l2-1e-6)
                        local=base.copy()
                        if leg:
                            local[:,first],local[:,middle],local[:,last]=planted_leg(
                                base,R0,pos0,rest,s,-ray*(shift*alpha[:,None]))
                        else:
                            length=(l1*l1-l2*l2+reach**2)/(2*reach)
                            height=np.sqrt(np.maximum(0,l1*l1-length**2))
                            elbow=A+length[:,None]*direction+height[:,None]*unit((B-A)-direction*((B-A)*direction).sum(1)[:,None])
                            arm=swing(B-A,elbow-A)@R0[:,first]
                            fore=swing(C-B,A+reach[:,None]*direction-elbow)@R0[:,middle]
                            local[:,first]=R0[:,p['parents'][first]].swapaxes(-1,-2)@arm
                            local[:,middle]=arm.swapaxes(-1,-2)@fore
                            local[:,last]=fore.swapaxes(-1,-2)@R0[:,last]
                        # A straight native limb leaves its bend plane
                        # underdetermined. Keep the exact source endpoints.
                        local[alpha==0]=base[alpha==0]
                        consider(local,f'camera depth IK {first} {shift}')
        if preserve_ice and kinds&lower:
            # Swing the limb around a vertical axis through its hip. This
            # retains every boot height and leaves its global attitude fixed.
            for s in (0,1):
                if not kinds&{1+s,3+s,10+s,12+s}:continue
                hip,knee,ankle=1+s,4+s,7+s
                for angle in (-.5,-.32,-.18,-.085,.085,.18,.32,.5):
                    turn=Rotation.from_rotvec(alpha[:,None]*[0.,0.,angle]).as_matrix()
                    local=base.copy()
                    local[:,hip]=R0[:,0].swapaxes(-1,-2)@turn@R0[:,hip]
                    local[:,ankle]=(turn@R0[:,knee]).swapaxes(-1,-2)@R0[:,ankle]
                    consider(local,f'horizontal hip swing {s} {angle}')
            if material_pair is not None and kinds=={1,2}:
                for left in (-.48,-.28,-.15,.15,.28,.48):
                    for right in (-.48,-.28,-.15,.15,.28,.48):
                        local=base.copy()
                        for s,angle in enumerate((left,right)):
                            turn=Rotation.from_rotvec(alpha[:,None]*[0.,0.,angle]).as_matrix()
                            local[:,1+s]=R0[:,0].swapaxes(-1,-2)@turn@R0[:,1+s]
                        consider(local,f'bilateral kneeling hip yaw {left},{right}')
        # In a catch-foot spin the hand and skate may be well located while
        # the upper arm crosses the knee. Route the elbow and knee around the
        # endpoint axes without displacing either the hand or the skate.
        for side in (0,1):
            if not kinds&{6+side,8+side}:continue
            shoulder,elbow,wrist=16+side,18+side,20+side
            arm_axis=unit(pos0[:,wrist]-pos0[:,shoulder])
            for leg in (0,1):
                if not kinds&{1+leg,3+leg,10+leg,12+leg}:continue
                hip,knee,ankle=1+leg,4+leg,7+leg
                leg_axis=unit(pos0[:,ankle]-pos0[:,hip])
                for arm_angle in (-1.1,-.72,-.40,0.,.40,.72,1.1):
                    for leg_angle in (-.95,-.50,0.,.50,.95):
                        if not (arm_angle or leg_angle):continue
                        local=base.copy()
                        for first,last,axis,angle in [(shoulder,wrist,arm_axis,arm_angle),(hip,ankle,leg_axis,leg_angle)]:
                            turn=Rotation.from_rotvec(axis*(alpha*angle)[:,None]).as_matrix()
                            parent=p['parents'][first];middle=p['parents'][last]
                            local[:,first]=R0[:,parent].transpose(0,2,1)@turn@R0[:,first]
                            local[:,last]=(turn@R0[:,middle]).transpose(0,2,1)@R0[:,last]
                        consider(local,f'elbow and knee route {arm_angle},{leg_angle}')
        # Separate the actual crossing surfaces in depth. Carry the correction
        # in the athlete's rotating frame, preserving each skate orientation.
        hit=np.argmax(np.where(selected,gap,-1));hi=f[hit]-rows[0]
        link={1:1,2:2,3:1,4:2,6:16,7:17,8:16,9:17,10:1,11:2,12:1,13:2}
        joint_pair=witness_bones[hit]
        normal_world=R0[hi,joint_pair[1]]@witness_normal[hit]
        cam_ray=unit(pos0[hi,0]-cam.midpoint['centre'][rows[hi]]*scale)
        for direction in [normal_world,cam_ray,-cam_ray]:
            axes={}
            for k,body_part in enumerate(part[hit]):
                if body_part not in link:continue
                bone=link[body_part];parent=p['parents'][bone]
                point=pos0[hi,joint_pair[k]]+R0[hi,joint_pair[k]]@witness_offset[hit,k]
                lever=point-pos0[hi,bone];axis=unit(np.cross(lever,direction*(1-2*k)))
                axes[k]=(bone,R0[hi,parent].T@axis,np.linalg.norm(lever))
            for sharing in [(1.,0.),(0.,1.),(.5,.5)]:
                if not any(sharing[k] for k in axes):continue
                for separation in (.035,.065,.095,.13):
                    local=base.copy()
                    for k,(bone,axis,length) in axes.items():
                        angle=min(.55,separation*sharing[k]/max(.10,length))
                        if angle==0:continue
                        turn=Rotation.from_rotvec(alpha[:,None]*axis*angle).as_matrix()
                        local[:,bone]=turn@base[:,bone]
                        if bone in (1,2):
                            ankle=bone+6
                            shank=R0[:,0]@local[:,bone]@base[:,bone+3]
                            local[:,ankle]=shank.transpose(0,2,1)@R0[:,ankle]
                    consider(local,f'witness depth {direction.round(2)} {sharing} {separation}')
        if kinds<=lower:
            for left in (0,-.24,.24,-.52,.52,-.82,.82):
                for right in (0,-.27,.27,-.60,.60):
                    if not(left or right):continue
                    local=base.copy()
                    for s,angle in enumerate((left,right)):
                        if not angle:continue
                        hip,knee,ankle=1+s,4+s,7+s
                        axis=unit((R0[:,hip]@(rest[knee]-rest[hip]))+(R0[:,knee]@(rest[ankle]-rest[knee])))
                        turn=Rotation.from_rotvec(axis*(angle*alpha[:,None])).as_matrix()
                        local[:,hip]=R0[:,0].transpose(0,2,1)@turn@R0[:,hip]
                        local[:,ankle]=(turn@R0[:,knee]).transpose(0,2,1)@R0[:,ankle]
                    consider(local,f'knee swivel {left},{right}')
        segments=[]
        if 5 in kinds:segments.extend([[12],[15],[12,15]])
        if kinds&{6,8}:segments.extend([[13],[16],[18],[20],[16,18,20]])
        if kinds&{7,9}:segments.extend([[14],[17],[19],[21],[17,19,21]])
        for bones in segments:
            for axis in np.eye(3):
                for angle in (-.32,-.16,.16,.32):
                    local=base.copy();r=Rotation.from_rotvec(alpha[:,None]*axis*angle/np.sqrt(len(bones))).as_matrix()
                    local[:,bones]=base[:,bones]@r[:,None];consider(local,f'local {bones} {axis} {angle}')
        if kinds<=lower:segments.extend([[1,4,7],[2,5,8],[1,2,4,5,7,8]])
        for bones in segments:
            for guide in guides:
                delta=Rotation.from_matrix(base[ii,bones].transpose(0,2,1)@quat_matrices(guide[anchor,bones])).as_rotvec()
                if np.max(abs(delta))<.02:continue
                local=base.copy();blend=Rotation.from_rotvec((alpha[:,None,None]*delta).reshape(-1,3)).as_matrix()
                local[:,bones]=base[:,bones]@blend.reshape(len(rows),len(bones),3,3);consider(local,f'observed {bones}')
                if whole_skin:
                    moving=quat_matrices(guide[rows][:,bones])
                    diff=Rotation.from_matrix((base[:,bones].swapaxes(-1,-2)@moving).reshape(-1,3,3)).as_rotvec()
                    for amount in (.5,1.):
                        step=(diff.reshape(len(rows),len(bones),3)*(amount*alpha)[:,None,None]).reshape(-1,3)
                        local=base.copy()
                        local[:,bones]=base[:,bones]@Rotation.from_rotvec(step).as_matrix().reshape(moving.shape)
                        consider(local,f'moving observed {bones} {amount}')
        best=None;tested=0;shortlist=[]
        for _,cost,name,local in sorted(candidates,key=lambda c:c[0]):
            # Include every altered exposure. In a catch-foot spin the knee
            # can clear the arm at the original witness and enter it several
            # frames earlier as the correction fades in.
            xyz,_,_=posed(rows,local);depth=assess(xyz,True)
            score=cost+2200*(max(0,depth-.022)/.014)**2;tested+=1
            if best is None or score<best[0]:best=(score,name,depth,local)
            if whole_skin:shortlist.append((score,cost,name,local))
            if depth<.024 and tested>=(10 if whole_skin else 3):break
            if tested>=48:break
        if best is None:continue
        if whole_skin:
            # A wrist can clear the leg and enter the torso. Test all segment
            # pairs on all changed native exposures before accepting a route.
            best=None
            known=[]
            for frame in rows:
                by_pair={}
                for pair,material in zip(part[f==frame],mat_id[f==frame]):
                    by_pair.setdefault(tuple(pair),[]).append(material[0])
                known.append(by_pair)
            choices=[(0.,0.,'input',base)]+sorted(shortlist,key=lambda a:a[0])[:8]
            baseline_depth=None
            for _,cost,name,local in choices:
                xyz,_,_=posed(rows,local)
                measured=np.asarray([whole_depth(P,kv) for P,kv in zip(xyz,known,strict=True)])
                depth=measured.max()
                excess=np.maximum(0.,measured-.022)/.014
                score=cost+1700*excess.max()**2+450*excess.dot(excess)
                if material_pair is not None:
                    if baseline_depth is None:baseline_depth=measured
                    growth=np.maximum(0.,measured-np.maximum(.022,baseline_depth))/.005
                    depth=assess(xyz,True)
                    score=cost+2100*(max(0.,depth-.018)/.014)**2+1600*growth.dot(growth)
                if best is None or score<best[0]:best=(score,name,depth,local)
        _,name,depth,local=best
        saved.append([int(pts[low]),int(pts[high]),name,float(depth)])
        q=make_quat(local);result[rows]=np.where((q*full[rows]).sum(2,keepdims=True)<0,-q,q)
    edit=with_local_quaternions(p,result)
    if mass_target is not None:
        from .programme_mass_height import synchronize_native_root
        changed=np.any(abs(result-full)>1.e-12,axis=(1,2))
        outside=~(changed|np.r_[False,changed[:-1]]|np.r_[changed[1:],False])
        synchronize_native_root(edit)
        edit['pelvis_world_m'][outside]=p['pelvis_world_m'][outside]
        edit['pelvis_velocity_offset_m_s'][outside]=p['pelvis_velocity_offset_m_s'][outside]
    dest=path.parent/(version+'.npz');write_packet(dest,**edit)
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'local_surface_motion',path=str(dest),source=_sha256(path),sha256=_sha256(dest),sections=saved)
    return dest
