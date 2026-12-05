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
