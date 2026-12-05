"""Verify intersecting skin volumes by winding and exact point-to-triangle distance."""
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from rinkspace.viewer3d.data import ResultCatalog,CachedSequence,shell_triangles,ribbon_triangles
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_world_motion import ProgrammeMotion
from .programme_seed import write_packet,log


def closed_faces(tri,nv):
    edges=np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
    _,first,count=np.unique(np.sort(edges,axis=1),return_index=True,return_counts=True,axis=0)
    boundary=edges[first[count==1]]
    if not len(boundary):return tri,[]
    used,inv=np.unique(boundary,return_inverse=True);inv=inv.reshape(-1,2)
    graph=coo_matrix((np.ones(len(inv)),inv.T),shape=(len(used),len(used)))
    n,part=connected_components(graph,directed=False)
    loops=[used[part==k] for k in range(n)]
    cap=np.column_stack((boundary[:,1],boundary[:,0],nv+part[inv[:,0]]))
    return np.vstack((tri,cap)),loops


def inner_points(points,tri,skin_faces):
    import torch
    # The closing fans only define the inside of an anatomical segment.
    # Retain a witness only when the closest physical boundary is a real face.
    out=[]
    a,b,c=tri.unbind(1);ab=b-a;bc=c-b;ca=a-c
    norm=torch.cross(ab,c-a,dim=1);norm/=norm.norm(dim=1,keepdim=True).clamp_min(1.e-12)
    for start in range(0,len(points),48):
        x=points[start:start+48,None];ra=a-x;rb=b-x;rc=c-x
        la,lb,lc=(v.norm(dim=2) for v in (ra,rb,rc))
        det=(ra*torch.cross(rb,rc,dim=2)).sum(2)
        denominator=la*lb*lc+(ra*rb).sum(2)*lc+(rb*rc).sum(2)*la+(rc*ra).sum(2)*lb
        wind=torch.atan2(det,denominator).sum(1)/(2*np.pi)
        selected=torch.where(wind.abs()>.75)[0]
        if not len(selected):continue
        x=x[selected];normal_dist=((x-a)*norm).sum(2);projected=x-normal_dist[:,:,None]*norm
        cp=projected.clone();inside=torch.ones_like(normal_dist,dtype=torch.bool)
        mind=torch.full_like(normal_dist,torch.inf);edge_point=cp.clone()
        for o,v in ((a,ab),(b,bc),(c,ca)):
            ray=x-o;u=(ray*v).sum(2)/v.square().sum(1).clamp_min(1e-12)
            nearest=o+u.clamp(0,1)[:,:,None]*v
            d=(x-nearest).square().sum(2)
            update=d<mind;edge_point=torch.where(update[:,:,None],nearest,edge_point);mind=torch.minimum(d,mind)
            side=(torch.cross(v.expand_as(projected),projected-o,dim=2)*norm).sum(2)
            inside&=side>=0
        cp=torch.where(inside[:,:,None],cp,edge_point)
        delta=cp-x;d=delta.square().sum(2);best=d.argmin(1)
        ii=torch.arange(len(best),device=best.device);depth=d[ii,best].sqrt()
        keep=(best<skin_faces)&(depth>.005)
        if keep.any():
            out.extend(zip((start+selected[keep]).tolist(),best[keep].tolist(),depth[keep].tolist(),
                           cp[ii,best][keep].cpu().numpy(),(delta[ii,best]/depth[:,None].clamp_min(1e-8))[keep].cpu().numpy()))
    return out


def verify(reg,out,path,*,reference=None):
    import torch
    detail=path.with_suffix('');cat=ResultCatalog(reg.parents[4],config=detail/'player'/'viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0]);fn=ProgrammeMotion(path)
    with np.load(detail/'surface_crossings_1.npz') as s:
        stamp=s['hit_frame'];pairs=s['hit_faces'];binding=str(s['parameter_sha256'])
        reuse=np.zeros(len(fn.times),bool)
        if reference is not None:
            from .action_clip_input import _sha256
            if str(s['reference_sha256'])!=_sha256(reference):raise ValueError('Different reference scan')
            reuse=s['identical_frames']
    with np.load(detail/'surface_witnesses.npz') as s:
        if str(s['parameter_sha256'])!=binding:raise ValueError('Surface parameter mismatch')
        old_frame,old_part,old_vertex=s['frames'],s['part'],s['vertex']
    if cat.variants[0]['parameter_sha256']!=binding:raise ValueError('Wrong 3D replay for interiors')
    boots=seq.state['gear'];nb=seq.vertices.shape[1];nv=nb+2*boots.shape[2]
    with np.load(SMPLX_MODEL) as z:
        tri=z['f'].astype(int);weights=z['weights'];segment=skin_assignment(SimpleNamespace(weights=weights))
    labels=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[segment]
    body_faces=np.argmax(np.eye(14,dtype=np.int16)[labels[tri]].sum(1),axis=1)
    dominant=weights.argmax(1);parts=list(body_faces);all_tri=[tri]
    for f in (0,1):
        base=nb+f*boots.shape[2]
        shell=shell_triangles(boots[0,f,:14]);steel=ribbon_triangles((boots.shape[2]-14)//2)
        all_tri.extend((base+shell,base+14+steel));parts.extend([10+f]*len(shell)+[12+f]*len(steel))
        dominant=np.r_[dominant,np.full(boots.shape[2],7+f)]
    faces=np.concatenate(all_tri);parts=np.asarray(parts)
    surfaces=[faces[parts==k] for k in range(10)]
    closed=[closed_faces(ts,nv) for ts in surfaces]
    frames=[];bones=[];offset=[];norms=[];gaps=[];body_part=[];material=[];barycentric=[]
    if reference is not None:
        with np.load(reference.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(reference):raise ValueError('Different reference interiors')
            same=reuse[z['frames']]
            for into,key in [(frames,'frames'),(bones,'joint'),(offset,'offset'),(norms,'normal'),(gaps,'gap'),
                             (body_part,'part'),(material,'material'),(barycentric,'barycentric')]:
                into.extend(z[key][same])
    def T(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    for i in np.unique(stamp):
        if reuse[i]:continue
        sl=slice(np.searchsorted(stamp,i),np.searchsorted(stamp,i,side='right'))
        both=pairs[sl];kinds=parts[both]
        old=slice(np.searchsorted(old_frame,i),np.searchsorted(old_frame,i,side='right'))
        previous_group=old_part[old];previous=old_vertex[old]
        xyz=np.vstack((seq.vertices[i],boots[i].reshape(-1,3)));kin=fn([fn.times[i]])
        origin=kin['joints'][0,0];xyz=xyz-origin
        for a,b in np.unique(np.sort(kinds,axis=1),axis=0):
            use=((kinds==a).any(1)&(kinds==b).any(1))
            for src,dst in [(a,b),(b,a)]:
                if dst>=10:continue
                hit=both[use][kinds[use]==src]
                prev=previous[(previous_group[:,0]==src)&(previous_group[:,1]==dst),0]
                ids=np.unique(np.r_[faces[hit].ravel(),prev])
                triangles,loops=closed[dst]
                v=np.vstack((xyz,*[xyz[loop].mean(0) for loop in loops]))
                hits=inner_points(T(xyz[ids]),T(v[triangles]),len(surfaces[dst]))
                chosen=[]
                for k,face,depth,pt,normal in sorted(hits,key=lambda r:-r[2]):
                    if chosen and np.min(np.linalg.norm(np.asarray(chosen)-xyz[ids[k]],axis=1))<.024:continue
                    chosen.append(xyz[ids[k]])
                    d=surfaces[dst][face];dst_vertex=d[np.linalg.norm(xyz[d]-pt,axis=1).argmin()]
                    joint=np.asarray([dominant[ids[k]],dominant[dst_vertex]])
                    uv=np.linalg.lstsq((xyz[d[1:]]-xyz[d[0]]).T,pt-xyz[d[0]],rcond=None)[0]
                    barycentric.append([1-uv.sum(),*uv]);material.append([ids[k],*d])
                    R=kin['rotations'][0,joint].transpose(0,2,1)
                    point=np.stack((xyz[ids[k]],pt))+origin
                    frames.append(i);bones.append(joint);body_part.append((src,dst))
                    offset.append((R@(point-kin['joints'][0,joint])[:,:,None]).squeeze(-1))
                    norms.append(R[1]@normal);gaps.append(-depth)
                    if len(chosen)>=5:break
    order=np.argsort(frames,kind='stable')
    gap=np.asarray(gaps)[order];frames=np.asarray(frames,int)[order]
    bones,body_part,offset,norms,material,barycentric=[np.asarray(v)[order] for v in (bones,body_part,offset,norms,material,barycentric)]
    write_packet(detail/'surface_interior.npz',frames=frames,joint=np.asarray(bones,int).reshape(-1,2),
                 part=np.asarray(body_part,int).reshape(-1,2),offset=np.asarray(offset).reshape(-1,2,3),
                 normal=np.asarray(norms).reshape(-1,3),gap=gap,parameter_sha256=binding,
                 material=np.asarray(material,int).reshape(-1,4),barycentric=np.asarray(barycentric).reshape(-1,3))
    log(out,'solid_skin_interior',frames=len(set(frames)),deep_source_frames=len(set(frames[gap<-.03])),
        maximum_surface_depth_m=float(-gap.min(initial=0)),parameter_sha256=binding)
