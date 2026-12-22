"""Native skin/boot crossing witnesses for the continuous image-conditioned pose fit."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from rinkspace.viewer3d.data import CachedSequence,ResultCatalog,ribbon_triangles,shell_triangles
from .programme_anatomy import skin_assignment
from .programme_world_motion import ProgrammeMotion
from .programme_seed import write_packet
from .body_prior import SMPLX_MODEL


def witnesses(reg,path):
    detail=path.with_suffix('');cat=ResultCatalog(reg.parents[4],config=detail/'player'/'viewer3d.json')
    s=CachedSequence.from_variant(cat,cat.variants[0]);fn=ProgrammeMotion(path)
    report=np.load(detail/'surface_crossings_1.npz')
    np.testing.assert_array_equal(cat.pts,report['pts'])
    if str(report['parameter_sha256'])!=cat.variants[0]['parameter_sha256']:raise ValueError('Surface scan mismatch')
    active=report['counts'];gear=s.state['gear'];nbody=s.vertices.shape[1];feet=gear.shape[2]
    with np.load(SMPLX_MODEL) as z:
        faces=z['f'];weights=z['weights'];raw=skin_assignment(SimpleNamespace(weights=weights))
    labels=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[raw]
    dominant=weights.argmax(1)
    for k in (0,1):
        base=nbody+k*feet
        faces=np.vstack((faces,base+shell_triangles(gear[0,k,:14]),base+14+ribbon_triangles((feet-14)//2)))
        labels=np.r_[labels,np.full(14,10+k),np.full(feet-14,12+k)]
        dominant=np.r_[dominant,np.full(feet,7+k)]
    parts=[np.flatnonzero(labels==k) for k in range(14)];nvert=len(dominant)
    stamps=[];js=[];local=[];directions=[];gap_list=[];witness_parts=[];witness_vertices=[]
    for start in range(0,len(active),100):
        ids=np.arange(start,min(start+100,len(active)));fy=fn(fn.times[ids])
        for k,i in enumerate(ids):
            if not active[i].any():continue
            vertices=np.vstack((s.vertices[i],gear[i].reshape(-1,3)))
            tri=vertices[faces];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            normal=np.stack([np.bincount(faces.ravel(),np.repeat(normals[:,d],3),minlength=nvert) for d in range(3)],1)
            normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1e-9)
            trees={}
            for a,b in zip(*np.nonzero(active[i])):
                for source,target in [(a,b),(b,a)]:
                    if target>=10:continue # open shell and steel do not define interior
                    if target not in trees:trees[target]=cKDTree(vertices[parts[target]])
                    src=parts[source];target_points=vertices[parts[target]];xyz=vertices[src]
                    inside=np.all((xyz>=target_points.min(0)-.018)&(xyz<=target_points.max(0)+.018),1)
                    src=src[inside]
                    if not len(src):continue
                    dist,id2=trees[target].query(vertices[src],k=3);dst=parts[target][id2]
                    closest=dst[:,0];nn=normal[dst].mean(axis=1);nn/=np.linalg.norm(nn,axis=1,keepdims=True).clip(1e-7)
                    delta=vertices[src]-vertices[closest];signed=(delta*nn).sum(1)
                    ok=(signed<-.004)&(dist[:,0]<.12)&(signed<-.55*dist[:,0])
                    if not ok.any():continue
                    ordered=np.flatnonzero(ok)[np.argsort(signed[ok])];chosen=[]
                    for index in ordered:
                        if chosen and np.min(np.linalg.norm(vertices[src[chosen]]-vertices[src[index]],axis=1))<.028:continue
                        chosen.append(index)
                        if len(chosen)>=4:break
                    for c in chosen:
                        v=np.array([src[c],closest[c]]);bone=dominant[v]
                        rotation=fy['rotations'][k,bone].transpose(0,2,1)
                        js.append(bone);local.append((rotation@(vertices[v]-fy['joints'][k,bone])[:,:,None]).squeeze(-1))
                        directions.append(rotation[1]@nn[c]);gap_list.append(signed[c]);stamps.append(i)
                        witness_parts.append((source,target));witness_vertices.append(v)
    write_packet(detail/'surface_witnesses.npz',frames=np.asarray(stamps,int),joint=np.asarray(js,int).reshape(-1,2),
                 offset=np.asarray(local).reshape(-1,2,3),normal=np.asarray(directions).reshape(-1,3),
                 gap=np.asarray(gap_list),part=np.asarray(witness_parts,int).reshape(-1,2),
                 vertex=np.asarray(witness_vertices,int).reshape(-1,2),parameter_sha256=cat.variants[0]['parameter_sha256'])
    print('actual surface witnesses',len(stamps),'affected exposures',len(set(stamps)),flush=True)


def factor(data,start,stop,T):
    import torch
    chosen=(data['frames']>=start)&(data['frames']<stop)
    ids=torch.as_tensor(data['frames'][chosen]-start,device='cuda',dtype=torch.long)
    bones=torch.as_tensor(data['joint'][chosen],device='cuda',dtype=torch.long)
    local=T(data['offset'][chosen]);normal=T(data['normal'][chosen])
    if not len(ids):return lambda j,r:j.new_zeros(())
    def cost(j,r):
        mat=r[ids[:,None],bones]
        points=j[ids[:,None],bones]+(mat@local[:,:,:,None]).squeeze(-1)
        n=(mat[:,1]@normal[:,:,None]).squeeze(-1)
        gap=((points[:,0]-points[:,1])*n).sum(1)
        error=torch.relu(.008-gap)
        cost=error.square().mean()+.4*error.square().topk(max(1,len(ids)//12)).values.mean()
        return 6800*cost
    return cost


def solid_parts(shape,mount):
    """Directional support planes fitted to this skater's shaped skin and rigid boots."""
    from .programme_world_player import equipment
    with np.load(SMPLX_MODEL) as z:
        vertices=z['v_template']+np.einsum('vck,k->vc',z['shapedirs'][:,:,:10],shape['betas'])
        weights=z['weights'];labels=skin_assignment(SimpleNamespace(weights=weights))
    bones=[0,3,6,9,15,1,2,4,5,16,17,18,19,20,21,7,8]
    # Each row uses the actual shaped limb's rest axes. Fingers remain separately
    # articulated for display and signed-witness correction.
    clouds=[vertices[(labels==j)&(weights[:,j]>.32)]-shape['rest'][j] for j in bones]
    clouds[-2:]=list(equipment(mount))
    groups=['torso']*4+['head','legL','legR','legL','legR','armL','armR','armL','armR','handL','handR','bootL','bootR']
    n=80;k=np.arange(n)+.5
    z=1-2*k/n;s=np.sqrt(1-z*z);theta=np.pi*(3-np.sqrt(5))*k
    axes=np.stack((s*np.cos(theta),s*np.sin(theta),z),axis=1)
    samples=[];bounds=[];centres=[];radii=[]
    for c in clouds:
        centre=c.mean(0);centres.append(centre);radii.append(np.linalg.norm(c-centre,axis=1).max())
        v=[int(np.argmax(np.linalg.norm(c-centre,axis=1)))];dist=np.full(len(c),np.inf)
        for _ in range(20):
            dist=np.minimum(dist,np.sum((c-c[v[-1]])**2,axis=1));v.append(int(np.argmax(dist)))
        samples.append(c[v]);bounds.append((c@axes.T).max(0))
    pairs=[]
    for a,x in enumerate(groups):
        for b,y in enumerate(groups):
            if a==b or x==y:continue
            if x=='torso' and y=='head' or y=='torso' and x=='head':continue
            if 'torso' in (x,y) and ((x if y=='torso' else y) in ('legL','legR','armL','armR')):
                other=bones[a if y=='torso' else b]
                if other in (1,2,16,17):continue
            if x[-1] in 'LR' and x[-1]==y[-1] and ({x[:-1],y[:-1]} in ({'arm','hand'},{'leg','boot'})):continue
            pairs.append([a,b])
    return dict(bones=np.asarray(bones),samples=np.asarray(samples),bounds=np.asarray(bounds),axes=axes,
                centres=np.asarray(centres),radii=np.asarray(radii),pairs=np.asarray(pairs))


def solid_factor(data,joints,rotations,T):
    """Re-evaluate posed surface samples against nearby moving convex segment volumes."""
    import torch
    bones=data['bones'];pairs=data['pairs'];a,b=pairs.T
    with torch.no_grad():
        ctr=joints[:,bones]+(rotations[:,bones]@T(data['centres'])[:,:,None]).squeeze(-1)
        distance=(ctr[:,a]-ctr[:,b]).norm(dim=2)
        near=distance<T(data['radii'][a]+data['radii'][b]+.13)[None]
        i,pair=torch.where(near)
    if not len(i):return lambda j,r:j.new_zeros(())
    pair=pair.cpu().numpy();a=a[pair];b=b[pair]
    src=bones[a];dst=bones[b]
    sample=T(data['samples'][a]);eq=T(data['bounds'][b]);axes=T(data['axes'].T.copy())
    def cost(j,r):
        relative=r[i,dst].transpose(1,2)
        root=(relative@(j[i,src]-j[i,dst])[:,:,None]).squeeze(-1)
        mapping=relative@r[i,src]
        x=sample@mapping.transpose(1,2)+root[:,None]
        distance=(x@axes-eq[:,None]).amax(dim=2)
        deepest=torch.relu(-.012-distance).amax(dim=1)
        # Surface contact has a broad allowance for soft tissue; the tail
        # resolves an isolated penetrating arm even in a mostly clear window.
        severe=deepest.square()
        return 9500*(severe.mean()+.9*severe.topk(max(1,len(i)//18)).values.mean())
    return cost

def _sample_shell_depth(samples, triangles, limit=.115):
    """Closest point on nearby finite triangles. Return normal-cone estimates.

    Only apply inside previously detected intersections. Requiring a largely
    normal offset rejects tangential projections at a labelled patch boundary.
    Do not interpret this as a volume or a contact force.
    """
    if not len(triangles) or not len(samples):
        return None
    ids = np.flatnonzero(((samples >= triangles.min((0,1))-.003) &
                          (samples <= triangles.max((0,1))+.003)).all(1))
    if not len(ids):
        return None
    x = samples[ids]
    k = min(12,len(triangles))
    tree = cKDTree(triangles.mean(1))
    near = tree.query(x,k=list(range(1,k+1)))[1]
    dot = lambda a,b: np.einsum('...i,...i->...',a,b)
    a,b,c = triangles[near].transpose(2,0,1,3)
    u,v,d = b-a,c-a,x[:,None]-a
    n = np.cross(u,v)
    s = dot(n,n)
    signed = dot(d,n)
    ortho = d-n*(signed/np.maximum(s,1.e-22))[:,:,None]
    q = dot(np.cross(ortho,v),n)
    r = dot(np.cross(u,ortho),n)
    inside = (q>=0)&(r>=0)&(q+r<=s)&(s>1.e-21)
    closest = a+ortho
    best = np.where(inside,signed**2/np.maximum(s,1.e-22),np.inf)
    for origin,edge in [(a,b-a),(b,c-b),(c,a-c)]:
        t = np.clip(dot(x[:,None]-origin,edge)/dot(edge,edge).clip(1.e-18),0,1)
        pt = origin+edge*t[:,:,None]
        delta = x[:,None]-pt
        dist = dot(delta,delta)
        better = dist<best
        closest[better] = pt[better]
        best[better] = dist[better]
    ii = np.arange(len(x)),np.argmin(best,1)
    dist = np.sqrt(best[ii])
    y = closest[ii]
    norm = n[ii]/np.maximum(np.sqrt(s[ii])[:,None],1.e-12)
    take = (dist<limit)&(dot(norm,x-y)<-.68*dist)
    if not np.any(take):
        return None
    return ids[take],near[ii][take],y[take],dist[take]


def _enclosed_by_patch(x, triangles):
    """Fraction of the sphere occupied by an oriented patch at each point.

    Body labels are open along seams. A point behind a patch normal but
    outside the limb can return a false depth near the hips, cuffs or jaw.
    Include every target triangle in this solid angle test. The threshold
    is used only to classify witnesses. All crossing face pairs are kept.
    """
    if not len(x):
        return np.empty(0)
    dot = lambda a,b:np.einsum('...i,...i->...',a,b)
    out = []
    for i in range(0,len(x),32):
        v = triangles[:,None]-x[None,i:i+32,None]
        v /= np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-13)
        a,b,c = v.transpose(2,0,1,3)
        volume = dot(a, np.cross(b,c))
        solid = 2*np.arctan2(volume,1+dot(a,b)+dot(b,c)+dot(c,a))
        out.append(solid.sum(0)/(4*np.pi))
    return np.concatenate(out)


def _crossing_seeds(faces, parts, review):
    result = {}
    for i,pair in zip(review['hit_frame'],review['hit_faces']):
        a,b = parts[pair]
        result.setdefault((i,a,b),set()).add(int(pair[0]))
        result.setdefault((i,b,a),set()).add(int(pair[1]))
    return {k: np.unique(faces[list(v)]) for k,v in result.items()}


def layered_witnesses(track,packet,skin,review,*,maximum=6):
    """Locate, quantify and bind skin overlap samples on the actual viewer mesh.

    Use finite foot solids as *sources*, not as a closed signed skin. Contacts
    with the fingers are additionally checked against the assembly distance
    field by check_source_grasps. Keep the identities of both driving segments.
    """
    from .programme_world_surface_review import exposure_topology, distal_arm_faces
    from .exposure_body_fit import primary
    faces,parts,labels,names = exposure_topology(packet)
    with np.load(SMPLX_MODEL) as model:
        bones = skin_assignment(SimpleNamespace(weights=model['weights']))
    n = packet['skate_mesh_local_m'].shape[1]
    bones = np.r_[bones,np.repeat([7,8],n)]
    groups = [faces[parts==i] for i in range(len(names))]
    free = distal_arm_faces(packet,faces)
    distal = [free[parts==k] for k in range(len(names))]
    distal_vertex = np.zeros(faces.max()+1,bool)
    distal_vertex[faces[free]] = True
    verts = [np.flatnonzero(labels==i) if i<10 else np.unique(fs)
             for i,fs in enumerate(groups)]
    motion = ProgrammeMotion.from_exposures(track,packet)
    ids = np.asarray(review['state'],int)
    from .programme_world_surface_review import interval_ticks
    fraction = float(review.get('interval_fraction',0.))
    np.testing.assert_array_equal(review['motion_ns'],interval_ticks(packet,ids,fraction))
    np.testing.assert_array_equal(track.pts[primary(track)[ids]],review['pts'])
    state = motion(review['motion_ns']/1.e9)
    J,R = state['joints'],state['rotations']
    from .programme_skate_assembly import exposed_boot_vertices
    boots = J[:,7:9,None]+exposed_boot_vertices(packet,ids+fraction if fraction else ids) @ R[:,7:9].transpose(0,1,3,2)
    seeds = _crossing_seeds(faces,parts,review)
    hits, uncertain = [], []
    for i,active in enumerate(review['counts']):
        if not active.any():
            continue
        x = np.vstack([skin[ids[i]],boots[i].reshape(-1,3)])
        for src,dst in zip(*np.nonzero(active)):
            for a,b in [(src,dst),(dst,src)]:
                if b>=10:
                    continue
                v = verts[a]
                out = _sample_shell_depth(x[v],x[groups[b]])
                if out is None:
                    continue
                u,tri,y,depth = out
                crossed = seeds[(int(ids[i]),a,b)]
                # Work outwards from the triangles which actually intersected
                # this other body part. Never pair with a remote patch just
                # because some different point in the group intersected.
                proximity = cKDTree(x[crossed]).query(x[v[u]])[0]
                close = proximity < .035+depth
                if a in (6,7) and b==0:
                    close &= distal_vertex[v[u]]
                if b in (6,7) and a==0:
                    close &= distal[b][tri]
                winding = np.zeros(len(u))
                winding[close] = _enclosed_by_patch(x[v[u[close]]],x[groups[b]])
                ok = close & (winding>.54)
                if (~ok).any():
                    worst = np.argmax(depth*(~ok))
                    uncertain.append((ids[i],a,b,(~ok).sum(),v[u[worst]],depth[worst],
                                      proximity[worst],winding[worst]))
                chosen = []
                for h in np.argsort(-depth):
                    if not ok[h]:
                        continue
                    if chosen and np.min(np.linalg.norm(y[chosen]-y[h],axis=1)) < .021:
                        continue
                    chosen.append(h)
                    aa = v[u[h]]
                    bb = groups[b][tri[h]]
                    bb = bb[np.linalg.norm(x[bb]-y[h],axis=1).argmin()]
                    bone = bones[[aa,bb]]
                    if bone[0]==bone[1]:
                        chosen.pop()
                        continue
                    pos = np.stack([x[aa],y[h]])
                    local = np.einsum('nji,nj->ni',R[i,bone],pos-J[i,bone])
                    normal = (y[h]-pos[0])/max(depth[h],1.e-12) @ R[i,bone[1]]
                    hits.append((ids[i],bone,local,normal,depth[h],(a,b),aa,winding[h],proximity[h]))
                    if len(chosen)>=maximum:
                        break
    schema = [('state',(),int),('bones',(2,),int),('local',(2,3),float),
              ('normal',(3,),float),('depth',(),float),('groups',(2,),int),
              ('vertex',(),int),('winding',(),float),('seed_distance',(),float)]
    out = {k:np.array([x[l] for x in hits],dtype=dtype).reshape((-1,*shape))
           for l,(k,shape,dtype) in enumerate(schema)}
    out['open_patch_flags'] = np.asarray(uncertain,dtype=float).reshape(-1,8)
    out['flag_fields'] = np.array(['state','source','target','count','vertex','normal_estimate_m',
                                  'seed_distance_m','winding_when_close'])
    return dict(out, **{k:review[k] for k in ('parameter_sha256','camera_sha256','topology_sha256')},
                parts=np.array(names),motion_ns=interval_ticks(packet,out['state'],fraction),
                interval_fraction=np.asarray(fraction),
                frame=track.frame[primary(track)[out['state']]],pts=track.pts[primary(track)[out['state']]])


class LayeredContact:
    """Broad phase and rotating support planes on a posed, skinned packet.

    The local support samples come from the actual previous LBS evaluation,
    so bent knees and the changing finger silhouette are not rest-pose boxes.
    Only nearby pairs participate. During a step each patch follows its bone.
    Rebuild from the fitted mesh between passes and verify on full triangles.
    """
    def __init__(self, owner, skin, n_samples=80):
        import torch
        from .programme_clearance import _directions
        T, index = owner.tensor, owner.index
        from .programme_world_motion import ProgrammeMotion
        z = owner.z
        # The incoming mesh is from the packet, not the solver's possibly
        # re-seeded FK after branch changes or local interpolation.
        motion = ProgrammeMotion.from_exposures(owner.track,z)
        sample = motion(motion.times)
        J,R = T(sample['joints'][owner.ids]),T(sample['rotations'][owner.ids])
        with np.load(SMPLX_MODEL) as model:
            labels = skin_assignment(SimpleNamespace(weights=model['weights']))
            template = model['v_template']+model['shapedirs'][:,:,:10]@z['betas']
        if skin.shape != (owner.N,len(labels),3):
            raise ValueError('Mismatched native surface cache')
        if getattr(owner, 'cfg', {}).get('interior_arms'):
            self._bind_arm_interior(owner, template, labels, J, R, skin)
            if owner.cfg.get('arm_leg_clearance'):
                self._bind_leg_interior(owner, template, labels)
        # The hip patch includes the continuous seam between legs. Use its
        # outside surface for arm/torso contact but never separate the seam.
        parts = []
        distal = set()
        def patch(bone, group, take, shell=None):
            v = np.flatnonzero(take)
            if not len(v):
                raise ValueError('Empty surface patch')
            parts.append((bone,group,v,shell))
        for k in range(2):
            j = 1+k
            h = (template-z['rest'][j])@(z['rest'][j+3]-z['rest'][j])
            high = h < np.linalg.norm(z['rest'][j+3]-z['rest'][j])*.071
            patch(j,0,(labels==j)&high)
            patch(j,j,(labels==j)&~high)
            patch(4+k,j,labels==4+k)
            # The shoulder shares vertices with the chest. The distal
            # humerus does not, and can pass through the far hip in the
            # absence of the separation plane.
            direction = z['rest'][18+k]-z['rest'][16+k]
            free = (template-z['rest'][16+k])@direction > .42*(direction@direction)
            patch(16+k,6+k,(labels==16+k)&~free)
            distal.add(len(parts))
            patch(16+k,6+k,(labels==16+k)&free)
            patch(18+k,6+k,labels==18+k)
            patch(20+k,8+k,labels==20+k)
            local = z['skate_mesh_local_m'][k]
            b = local @ z['shoe_mount_basis'][k]+z['shoe_anchor_local_m'][k]
            metal = np.isin(z['skate_mesh_parts'],['steel_runner','toe_pick_head'])
            steel = np.zeros(len(b),bool)
            steel[z['skate_mesh_faces'][metal]] = True
            for upper in (True,False):
                patch(7+k,10+k,(~steel)&((b[:,0]<z['skate_dimensions_m'][0]*.48)==upper),local)
            patch(7+k,12+k,steel,local)
        for j,ix in [(0,[0,3]),(9,[6,9,12,13,14]),(15,[15])]:
            patch(j,5 if j==15 else 0,np.isin(labels,ix))
        groups = np.array([p[1] for p in parts])
        bones = np.array([p[0] for p in parts])
        pairs = []
        for a,i in enumerate(groups):
            for b in range(a+1,len(parts)):
                j = groups[b]
                if i==j: continue
                low,high = sorted((i,j))
                if high>=10:
                    # Boot/boot and grasping hand/boot already have dedicated
                    # solid barriers. Protect the opposite leg, even if high.
                    if low not in (1,2,5,6,7) or low==high%2+1: continue
                if low==0 and high not in (8,9):
                    # Forearms travelling behind the hips can intersect
                    # the top of a thigh, above the ordinary leg patches.
                    if not (high in (6,7) and (a in distal or b in distal or
                                              bones[a] in (18,19) or bones[b] in (18,19))):
                        continue
                if (low,high) in [(6,8),(7,9)]: continue
                pairs.append((a,b))
        support = T(_directions(n_samples)).T.contiguous()
        self.search = T(_directions(135))
        self.step = T(np.stack([np.cos(np.arange(11)*2*np.pi/11),
                                np.sin(np.arange(11)*2*np.pi/11)],1))
        patches = []
        with torch.no_grad():
            for bone,g,ix,shell in parts:
                active = []
                if shell is None:
                    for k in range(0,owner.n,240):
                        h = slice(k,k+240)
                        v = T(skin[owner.ids[h,None],ix])
                        q = (v-J[h,bone,None]) @ R[h,bone]
                        active.append(q.gather(1,(q@support).argmax(1)[:,:,None].expand(-1,-1,3)))
                    local = torch.cat(active)
                else:
                    q = T(shell[ix])
                    if getattr(owner,'flex',False) and g in (10,11):
                        upper = ix < owner.up.shape[1]
                        q = q[None].expand(owner.n,-1,-1).clone()
                        flex = owner.flexible_upper(J,R)
                        q[:,upper] = flex[:,g-10,ix[upper]]
                        local = q.gather(1,(q@support).argmax(1)[:,:,None].expand(-1,-1,3))
                    else:
                        local = q[(q@support).argmax(0)][None].expand(owner.n,-1,-1)
                patches.append(local)
            local = torch.stack(patches,1)
            pos = local @ R[:,bones].transpose(-1,-2)+J[:,bones,None]
            lo,hi = pos.amin(2),pos.amax(2)
            bound = (lo+hi)*.5
            r = (pos-bound[:,:,None]).norm(dim=-1).amax(2)
            a,b = np.array(pairs).T
            sep = torch.maximum(lo[:,a]-hi[:,b],lo[:,b]-hi[:,a]).amax(-1)
            centre = (bound[:,a]-bound[:,b]).norm(dim=-1)
            i,p = torch.where((sep<.066)&(centre<r[:,a]+r[:,b]+.070))
            which = index(pairs)[p]
            local_pair = local[i[:,None],which]
            boneset = index(bones)[which]
            positions = pos[i[:,None],which]
            d = bound[i,which[:,0]]-bound[i,which[:,1]]
            n,gap = self._maximize(positions,d)
            use = gap<.066
            self.i = i[use]
            self.patch = local_pair[use]
            self.bone = boneset[use]
            self.group = index(groups)[which[use]]
            self.mount = self.bone[:,0]
            self.initial = (n[use,None]@R[self.i,self.mount]).squeeze(1)
            self.axis = self.initial
            gear = self.group.amax(1)>=10
            legs = self.group.amax(1)<=2
            self.margin = torch.where(gear,.0052,torch.where(legs,-.004,-.001))
            self.strength = torch.where(gear,2.6,torch.where(legs,.84,1.))
            self.trunk = (self.group.amin(1)==0) & (self.group.amax(1)<10)
            # The convex hull of an arched back includes empty space. It
            # steers the first pass, while triangulated contacts on the
            # posed skin take over on subsequent fits.
            self.strength[self.trunk] *= .43
            # During this contact a convex envelope of the curled hand
            # spans the empty space between the thumb and the fingers.
            # Compare their *individual* sampled surfaces to the shank.
            # The opposite hand/limb, thigh and wrist are tested normally.
            if owner.cfg.get('braces'):
                self.bind_brace_surfaces(owner,skin,labels,sample,J,R)
            u,k = torch.where((lo[:,:,2]<.070)&(index(groups)[None]<10))
            self.ice = u,index(bones)[k],local[u,k]
            self.hands = []
            self.boot_field = owner.boot_field
            self.anchor = owner.view.anchor
            self.mount_basis = owner.view.shoe
            for hand in range(2):
                for foot in range(2):
                    wrist,ankle = 20+hand,7+foot
                    cloth = np.flatnonzero(labels==wrist)
                    idx = torch.where((J[:,wrist]-J[:,ankle]).norm(dim=-1)<.415)[0]
                    if not len(idx):
                        continue
                    tau = torch.ones_like(J[:,0,0])
                    # Interpolated prehension is solved by a separate model.
                    for target,h,s,q,w in owner.contacts:
                        if h==hand and s==foot and target.endswith('_web'):
                            tau[q] = (1.-w)**2
                    idx = idx[tau[idx]>.05]
                    if not len(idx):
                        continue
                    hand_xyz = T(skin[owner.ids[idx.cpu().numpy(),None],cloth])
                    hand_v = (hand_xyz-J[idx,wrist,None])@R[idx,wrist]
                    self.hands.append((wrist,ankle,idx,hand_v,tau[idx]))
            if owner.cfg.get('intermediate_skin') and owner.n>=3:
                self.bind_intervals(owner,local,pos,lo,bones,groups,pairs,p[use],gap[use])
            print('skin planes', len(self.i),int((gap<-.01).sum()),'floor',len(u),flush=True)

    def bind_intervals(self,owner,local,pos,lo,bones,groups,pairs,p,gap):
        """Find limb crossings that are clear at the camera samples.

        Search neighbouring *material* patches at the two boundaries. Use
        the full normalized Hermite FK for the solve. A separate triangle
        pass on the final skinned geometry checks these local witnesses.
        """
        import torch
        index,T = owner.index,owner.tensor
        self.parents = owner.z['parents']
        self.sub_clock = owner.dt
        self.sub_rest = owner.view.rest_t
        # Include both inward and outward crossings, not just negative
        # endpoint gaps. Keep joined palms and distal forearms in the scan.
        m = len(pairs)
        i = self.i
        route = torch.cat([i,i-1])
        key = torch.cat([p,p])
        active = (route>=0)&(route<owner.n-1)&(torch.cat([gap,gap])<.055)
        key = torch.unique((m*route+key)[active])
        i,p = key//m,key%m
        ix = owner.successive[i].bool() & (torch.maximum(owner.act[i],owner.act[i+1])>0)
        i,p = i[ix],p[ix]
        left,right = index(pairs)[p].unbind(1)
        valid = (index(groups)[left]>=6)|(index(groups)[right]>=6)
        # The inner thighs can cross between frames in a jump too.
        valid |= ((index(groups)[left]+index(groups)[right])==3)
        i,p = i[valid],p[valid]
        which = index(pairs)[p]
        group = index(groups)[which]
        bone = index(bones)[which]
        tau = torch.ones_like(i,dtype=pos.dtype)
        for target,h,side,rows,curve in owner.contacts:
            if target not in ('calf','below_knee'):
                continue
            hit = (bone==20+h).any(1)&(bone==4+side).any(1)
            strength = pos.new_zeros(owner.n)
            strength[rows] = curve
            tau[hit] *= (1.-.5*(strength[i[hit]]+strength[i[hit]+1]))**3
        # Evaluate the midpoint once for the search. Far-from-contact
        # patches do not participate in repeated gradient evaluations.
        from .programme_world_motion import ProgrammeMotion
        motion = ProgrammeMotion.from_exposures(owner.track,owner.z)
        sample = motion(.5*(owner.times[1:]+owner.times[:-1]))
        J,R = T(sample['joints']),T(sample['rotations'])
        patch = .5*(local[i[:,None],which]+local[i[:,None]+1,which])
        centers = J[i[:,None],bone]
        positions = centers[:,:,None]+patch @ R[i[:,None],bone].transpose(-1,-2)
        delta = positions.mean(2)
        n,dist = self._maximize(positions,delta[:,0]-delta[:,1])
        keep = (dist<.027)&(tau>.01)
        i,which = i[keep],which[keep]
        self.interval_bone = b = bone[keep]
        self.interval_patch = local[i[:,None],which],local[i[:,None]+1,which]
        g = group[keep]
        gear = g.amax(1)>=10
        trunk = (g.amin(1)==0)&~gear
        pair = g.amax(1)<3
        self.interval_margin = torch.where(gear,.003,torch.where(pair,-.004,-.0018))
        self.interval_weight = tau[keep]*torch.where(gear,1.75,torch.where(trunk,.58,1.))
        self.interval_initial = (n[keep,None]@R[i,b[:,0]]).squeeze(1)
        # The hand floor is sampled independently, including unconstrained
        # skating gestures where neither knee is touching the ice.
        u,k = torch.where((torch.minimum(lo[1:,:,2],lo[:-1,:,2])<.077)&
                    (index(groups)[None]<10)&owner.successive[:,None].bool())
        self.interval_floor = (index(bones)[k],local[u,k],local[u+1,k])
        self.interval_ids,where = torch.unique(torch.cat([i,u]),return_inverse=True)
        self.interval_pair,self.interval_ice = where[:len(i)],where[len(i):]
        self.interval_fraction = {}
        self.interval_witness = {}
        print('interval planes',len(i),'negative',int((dist[keep]<-.01).sum()),
              'skin floor',len(u),flush=True)

    def interval_loss(self,J,U,stage,refresh,*,leg_rate=None):
        import torch
        from .exposure_body_fit import subframe_skeleton
        pieces = (.5,) if stage<2 else tuple(sorted({.25, .5, .75, *self.interval_witness}))
        ids = self.interval_ids
        at = ids.repeat(len(pieces))
        phi = J.new_tensor(pieces).repeat_interleave(len(ids))
        p,r = subframe_skeleton(J[:,0],U,self.sub_clock,at,phi,self.parents,self.sub_rest,leg_rate=leg_rate)
        b = self.interval_bone
        i = self.interval_pair
        k = self.interval_ice
        strength = self.interval_weight
        t0,t1 = self.interval_patch
        j0,s0,s1 = self.interval_floor
        cost = J.new_zeros(())
        for a,xyz,rot in zip(pieces,p.chunk(len(pieces)),r.chunk(len(pieces))):
            # Local support follows both the driving bone and the flexion
            # of the patch between its two fitted shapes.
            patch = torch.lerp(t0,t1,a)
            base = rot[i,b[:,0]]
            if refresh or a not in self.interval_fraction:
                with torch.no_grad():
                    v = xyz[i[:,None],b,None]+patch @ rot[i[:,None],b].transpose(-1,-2)
                    bias = (base@self.interval_initial[:,:,None]).squeeze(-1)
                    old = self.interval_fraction.get(a,self.interval_initial)
                    seed = (base@old[:,:,None]).squeeze(-1)
                    n,_ = self._maximize(v,seed,bias)
                    self.interval_fraction[a] = (n[:,None]@base).squeeze(1)
            n = (base@self.interval_fraction[a][:,:,None]).squeeze(-1)
            sep = ((xyz[i,b[:,0]]-xyz[i,b[:,1]])*n).sum(1)
            support = ((n[:,None,None]@rot[i[:,None],b])@patch.transpose(2,3)).squeeze(2)
            gap = sep+support[:,0].amin(1)-support[:,1].amax(1)
            overlap = (gap-self.interval_margin).clamp_max(0.)
            floor = xyz[k,j0,2]+(torch.lerp(s0,s1,a)*rot[k,j0,2,None]).sum(2).amin(1)
            cost += (strength*(overlap/[.022,.011,.005,.0033][stage]).square()).sum()
            cost += ((floor+.00048).clamp_max(0)/[.012,.004,.0019,.00096][stage]).square().sum()
            if a in self.interval_witness:
                cost += self.witness_loss(xyz,rot,stage,self.interval_witness[a])
        return cost/len(pieces)


    def bind_witnesses(self,owner,evidence,source_digest):
        """Use measured local surface pairs to resolve residual skin overlaps.

        The signed normal belongs to the hit triangle. It follows the target
        bone, not the camera. Give tangential motion room to leave that
        triangle. Rebuild the witnesses on new geometry after fitting.
        """
        if (str(evidence['parameter_sha256'])!=source_digest or
                str(evidence['camera_sha256'])!=str(owner.z['camera_sha256'])):
            raise ValueError('Stale surface evidence')
        state,group,bone = (evidence[k] for k in ('state','groups','bones'))
        from .programme_world_surface_review import interval_ticks
        frac = float(evidence.get('interval_fraction',0.))
        if not np.array_equal(evidence['motion_ns'],interval_ticks(owner.z,state,frac)):
            raise ValueError('Mismatched motion clock for skin witnesses')
        r = np.full(owner.N,-1,dtype=np.int64)
        r[owner.ids] = np.arange(owner.n)
        # Closed hands relative to their own steel use the 1 mm solid
        # field. Convex distances across the finger gap are not meaningful.
        boot_hand = (group.max(1)>=10)&np.isin(group.min(1),[8,9])
        # A deep entry whose nearest surface is on the far side has an
        # unreliable exit normal. Resolve that trajectory with pose guides
        # and a fresh plane search before using local depth witnesses.
        local = evidence['depth']<.029
        use = (local&(r[state]>=0)&(evidence['winding']>.54)&~boot_hand&
               (bone.max(1)<22)&(bone[:,0]!=bone[:,1]))
        if frac:
            if not hasattr(self,'interval_witness'):
                raise ValueError('Subframe witnesses require interval collision checking')
            use &= r[state+1] == r[state]+1
        if not use.any():
            return
        groups = group[use]
        leg_leg = (groups.min(1)==1)&(groups.max(1)==2)
        margin = np.where(groups.max(1)>=10,.001,
                          np.where(leg_leg,-.0026,-.00165))
        ids = owner.index(r[state[use]])
        details = (owner.index(bone[use]),owner.tensor(evidence['local'][use]),
                   owner.tensor(evidence['normal'][use]),owner.tensor(margin))
        if not frac:
            self.witness = (ids,*details)
            return

        # A fast hand can pass through the other arm even when the two
        # endpoint broad-phase tests both found positive clearance. Include
        # its interval explicitly in the Hermite FK. The planes and earlier
        # witnesses index the compact interval array, not the motion axis.
        import torch
        old = self.interval_ids
        self.interval_ids,rev = torch.unique(torch.cat([old,ids]),return_inverse=True)
        self.interval_pair = rev[self.interval_pair]
        self.interval_ice = rev[self.interval_ice]
        for t,(i,*tail) in self.interval_witness.items():
            self.interval_witness[t] = (rev[i],*tail)
        self.interval_witness[frac] = (rev[len(old):],*details)

    def witness_loss(self,J,R,stage,witness=None):
        i,bone,local,n,margin = self.witness if witness is None else witness
        rot = R[i[:,None],bone]
        point = J[i[:,None],bone]+(rot@local[...,None]).squeeze(-1)
        d = point[:,0]-point[:,1]
        normal = (rot[:,1]@n[...,None]).squeeze(-1)
        gap = (d*normal).sum(1)
        tangential = (d-normal*gap[:,None]).detach().square().sum(1)
        weight = 1./(1.+(tangential/.027**2).square())
        sigma = [.014,.005,.0021,.00113][stage]
        return (weight*((gap-margin).clamp_max(0)/sigma).square()).sum()

    def bind_brace_surfaces(self,owner,skin,labels,sample,J,R):
        import torch
        from .programme_grasp import brace_field, BootDistance, palm_skin
        z = owner.z
        self.brace_shapes = []
        with np.load(SMPLX_MODEL) as m:
            model = {k:m[k] for k in ['weights','f','v_template','shapedirs']}
        surface = model['v_template']+model['shapedirs'][:,:,:10]@z['betas']
        for target,h,f,ids,curve in owner.contacts:
            if target not in ('calf','below_knee'):
                continue
            w,s = 20+h,4+f
            j = (self.bone==w).any(1)&(self.bone==s).any(1)
            weight = torch.zeros_like(owner.spin)
            weight[ids] = curve
            self.strength[j] *= (1-weight[self.i[j]])**3
            glove,group,pad,normal = palm_skin(surface,z['rest'],h,model['weights'])
            first = 25+15*h
            fingers = [np.flatnonzero((group>=first+3*a)&(group<first+3*a+3)) for a in range(5)]
            reduced = np.concatenate([pad]+[a[np.linspace(0,len(a)-1,44,dtype=int)] for a in fingers])
            idx = owner.ids[ids.cpu().numpy()]
            P = owner.tensor(skin[idx[:,None],glove[reduced]])
            wrist = (P-J[ids,w,None])@R[ids,w]
            stable = idx[curve.cpu().numpy()>.99]
            if not len(stable):
                continue
            grid = brace_field(z,model,sample,skin,f,stable)
            sdf = BootDistance(grid,owner.J0.device)
            self.brace_shapes.append((ids,s,w,curve,wrist,owner.tensor(grid['frame']),sdf,len(pad)))

    def brace_distance(self,J,R,stage):
        import torch
        e = J.new_zeros(())
        for i,k,h,w,local,B,sdf,l in self.brace_shapes:
            x = J[i,h,None]-J[i,k,None]+local@R[i,h].transpose(1,2)
            depth = sdf(x@(R[i,k]@B))
            # Keep each pad close, while allowing soft skin deformation.
            palm = depth[:,:l].mean(1)
            tips = depth[:,l:].view(len(i),5,-1).amin(2)
            pen = ((depth+.0018).clamp_max(0)/.0025).square()
            loss = (palm/.004).square()+.36*(tips.clamp_min(0)/.0045).square().sum(1)
            loss += pen.amax(1)+.018*pen.sum(1)
            e += (w**3*loss).sum()*[.028,.12,.37,.85][stage]
        return e

    def _maximize(self, positions, seed, bias=None):
        import torch
        norm = lambda x: torch.nn.functional.normalize(x,dim=-1)
        selected = []
        scoring = []
        for k in range(0,len(seed),1024):
            s = slice(k,k+1024)
            a,b = positions[s].unbind(1)
            a,b = a-a[:,:1],b-a[:,:1]
            first = norm(seed[s])[:,None]
            q = torch.cat([first, self.search[None].expand(len(a),-1,-1)],1)
            if bias is not None:
                q = torch.cat([q,bias[s,None]],1)
            for step in (0.,.126,.049,.018):
                if step:
                    t = torch.zeros_like(n).scatter_(1,n.abs().argmin(1)[:,None],1.)
                    u = norm(torch.linalg.cross(t,n))
                    v = torch.linalg.cross(n,u)
                    q = torch.cat([n[:,None],norm(n[:,None]+step*(
                        u[:,None]*self.step[:,0,None]+v[:,None]*self.step[:,1,None]))],1)
                directions = q.transpose(1,2)
                rate = (a@directions).amin(1)-(b@directions).amax(1)
                score = rate
                if bias is not None:
                    score = score-.006*(1-(q*bias[s,None]).sum(2))
                best = score.argmax(1,keepdim=True)
                n = q.gather(1,best[:,:,None].expand(-1,1,3)).squeeze(1)
            scoring.append(rate.gather(1,best)[:,0])
            selected.append(n)
        if not len(seed):
            return seed,seed[:,0]
        return torch.cat(selected),torch.cat(scoring)

    def _bind_arm_interior(self, owner, template, labels, joints, rotations, skin):
        """A capture range for deep arm intersections, before local surface planes apply.

        Fit six overlapping ellipsoids to the subject's neutral
        trunk. Keep the head separate. The hand probes move with the posed
        finger samples. No assumption of a flat palm or arm side is needed.
        """
        import torch
        T, z = owner.tensor, owner.z
        rest = z['rest']
        h = float(rest[12, 1]-rest[0, 1])
        bands = [(0, -.058, .30), (3, .157, .27), (3, .365, .235),
                 (6, .568, .26), (9, .748, .288), (9, .916, .227)]
        torso = template[np.isin(labels, [0,1,2,3,6,9,12,13,14])]
        centers, radii, bones = [], [], []
        for bone, level, height in bands:
            y = rest[0, 1] + level*h
            local = torso[np.abs(torso[:, 1]-y) < .078*h]
            if len(local) < 8:
                raise ValueError("Insufficient vertices at the requested torso section")
            a, b = np.percentile(local, [2, 98], axis=0)
            center = .5*(a+b)
            center[1] = y
            radius = .46*(b-a)
            radius[1] = height*h
            bones.append(bone)
            centers.append(center-rest[bone])
            radii.append(radius)
        head = template[labels == 15]
        lo, hi = np.percentile(head, [1, 99], axis=0)
        bones.append(15)
        centers.append(.5*(lo+hi)-rest[15])
        radii.append(.45*(hi-lo))
        if np.min(radii) <= 0:
            raise ValueError('Degenerate interior section')
        palms = []
        for side in range(2):
            hand = 20+side
            unit = np.flatnonzero(labels == hand)
            reach = np.linalg.norm(template[unit]-rest[hand], axis=1)
            points = []
            for group in np.array_split(unit[np.argsort(reach)], 3):
                # Gather only a small sample of the actual posed surface.
                ix = group[::max(1,len(group)//24)]
                X = T(skin[owner.ids[:,None],ix[None]]).mean(1)-joints[:,hand]
                points.append((X[:,None] @ rotations[:,hand]).squeeze(1))
            palms.append(torch.stack(points, 1))
        self.arm_volume = (owner.index(bones), T(np.array(centers)), T(np.array(radii)),
                           torch.stack(palms, 1), T(np.linspace(0., 1., 5)),
                           T([.027,.027,.025,.022,.018,.015,.014,.011]))


    def _bind_leg_interior(self, owner, template, labels):
        """Estimate conservative limb sections in the subject's rest shape.

        A closest-plane query can silently put the hand on the far side of
        the shin. Use the bone axis for a capture range, in addition to the
        skinned surface. Stop short of the hip seam and of the rigid boot.
        """
        start, stop, span, radii = [], [], [], []
        rest = owner.z['rest']
        for first in (1,2,4,5):
            last = first+3
            d = rest[last]-rest[first]
            v = template[labels==first]-rest[first]
            s = (v@d)/(d@d)
            gap = np.linalg.norm(v-s[:,None]*d,axis=-1)
            low, high = (.18,.88) if first<3 else (.10,.82)
            section = []
            for mid in np.linspace(low,high,4):
                ids = np.argsort(np.abs(s-mid))[:max(10,len(v)//6)]
                section.append(np.percentile(gap[ids],38))
            radii.append(section)
            start.append(first)
            stop.append(last)
            span.append((low,high))
        if not np.isfinite(radii).all() or np.min(radii)<=0:
            raise ValueError("Empty or degenerate limb section")
        self.leg_volume = (owner.index(start), owner.index(stop),
                           owner.tensor(span), owner.tensor(radii))

    def leg_interior_loss(self, J, probes, pad, stage):
        import torch
        start, stop, span, widths = self.leg_volume
        a = J[:,start]
        d = J[:,stop]-a
        x = probes[:,None] - a[:,:,None]
        s = (x*d[:,:,None]).sum(-1)/d.square().sum(-1).clamp_min(1.e-8)[:,:,None]
        v = s.clamp(span[:,0,None],span[:,1,None])
        u = 3.*(v-span[:,0,None])/(span[:,1,None]-span[:,0,None])
        pos = u[:,:,None]-torch.arange(4,device=u.device)[None,None,:,None]
        radius = ((1.-pos.abs()).clamp_min(0.)*widths[:,:,None]).sum(2)
        clearance = (x-d[:,:,None]*v[...,None]).norm(dim=-1)-radius
        depth = (pad.repeat(2)-clearance.amin(1)).clamp_min(0.)
        energy = (depth/[.016,.009,.0052,.0034][stage]).square()
        return (.38*energy.sum(1)+.70*energy.amax(1)).sum()

    def arm_interior_loss(self, J, R, stage):
        """One-sided, soft penalty for probes inside the trunk or head."""
        import torch
        bone, offset, radii, palm, s, pad = self.arm_volume
        elbow, wrist = J[:,18:20], J[:,20:22]
        arms = torch.lerp(elbow[:,:,None], wrist[:,:,None], s[:,None])
        hands = palm @ R[:,20:22].transpose(-1,-2) + wrist[:,:,None]
        probes = torch.cat([arms,hands], dim=2).flatten(1,2)
        basis = R[:,bone]
        target = J[:,bone] + (basis @ offset[:,:,None]).squeeze(-1)
        local = (probes[:,None] - target[:,:,None]) @ basis
        scale = radii[:,None] + pad.repeat(2)[:,None]
        dist = (local/scale).norm(dim=-1)
        depth = ((1.-dist)*scale.amin(-1)).amax(1).clamp_min(0.)
        energy = (depth/[.017,.010,.006,.0037][stage]).square()
        value = (.45*energy.sum(1) + .78*energy.amax(1)).sum()
        if hasattr(self, 'leg_volume'):
            value += self.leg_interior_loss(J, probes, pad, stage)
        return value

    def __call__(self,J,R,stage,refresh=False):
        import torch
        i,k,patch = self.ice
        floor = J[i,k,2]+(patch*R[i,k,2,None]).sum(2).amin(1)
        i,j = self.i[:,None],self.bone
        at = R[self.i,self.mount]
        if refresh:
            with torch.no_grad():
                v = J[i,j,None]+self.patch@R[i,j].transpose(-1,-2)
                n,gap = self._maximize(v,(at@self.axis[:,:,None]).squeeze(2),
                                         (at@self.initial[:,:,None]).squeeze(2))
                self.axis = (n[:,None]@at).squeeze(1)
        n = (at@self.axis[:,:,None]).squeeze(-1)
        along = ((n[:,None,None]@R[i,j]) @ self.patch.transpose(-1,-2)).squeeze(2)
        sep = ((J[self.i,j[:,0]]-J[self.i,j[:,1]])*n).sum(1)
        gap = sep+along[:,0].amin(1)-along[:,1].amax(1)
        sigma = [.025,.011,.006,.0038][stage]
        ice = [.01,.004,.002,.0012][stage]
        overlap = (self.margin-gap).clamp_min(0.)
        band = torch.where(self.trunk,.018,.2)
        cost = (self.strength*(overlap.square()-(overlap-band).clamp_min(0).square())/sigma**2).sum()+(
                (floor+.001).clamp_max(0)/ice).square().sum()
        if hasattr(self,'witness'):
            cost += self.witness_loss(J,R,stage)
        if hasattr(self, 'arm_volume'):
            cost += self.arm_interior_loss(J, R, stage)
        if getattr(self,'brace_shapes',None):
            cost += self.brace_distance(J,R,stage)
        for wrist,ankle,i,mesh,w in self.hands:
            points = (J[i,wrist]-J[i,ankle])[:,None]+mesh@R[i,wrist].transpose(1,2)
            local = points@(R[i,ankle]@self.mount_basis[ankle-7])+self.anchor[ankle-7]
            depth = (self.boot_field(local)-.003).clamp_max(0)
            distance = depth/(sigma*.55)
            cost += (w*(distance.amin(1).square()+.020*distance.square().sum(1))).sum()
        return cost

