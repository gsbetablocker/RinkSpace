"""Find a common escape direction for a locally interlocked pair of real skin surfaces."""
from types import SimpleNamespace
import numpy as np
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_world_ik import unit
from rinkspace.viewer3d.data import ResultCatalog,CachedSequence


def separators(reg,path,z,j,R,cam,*,materials=False):
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    with np.load(SMPLX_MODEL) as shape:
        weights=shape['weights'];dominant=weights.argmax(1);labels=skin_assignment(SimpleNamespace(weights=weights))
    body_count=len(labels);gear=seq.state['gear'];per_boot=gear.shape[2]
    dominant=np.r_[dominant,np.repeat([7,8],per_boot)]
    old=z['frames'];bone=z['joint'];parts=z['part'];offset=z['offset'];depth=z['gap']
    radius=.115;axes_z=1-2*(np.arange(144)+.5)/144
    theta=np.arange(144)*(np.pi*(3-np.sqrt(5)));l=np.sqrt(1-axes_z**2)
    axes=np.stack((l*np.cos(theta),l*np.sin(theta),axes_z),1)
    frame=[];joints=[];offsets=[];normal=[];gap=[];vertices_used=[]
    previous={};scale=cam.info['metres_per_scene_unit']
    for i in np.unique(old[depth<-.016]):
        sl=np.flatnonzero((old==i)&(depth<-.010))
        used=set();vertices=np.vstack((seq.vertices[i],gear[i].reshape(-1,3)))-j[i,0]
        for k in sl[np.argsort(depth[sl])]:
            a,b=bone[k]
            if a==b or (min(a,b),max(a,b)) in used:continue
            if a in (0,3,6,9,12) and b in (0,3,6,9,12):continue
            used.add((min(a,b),max(a,b)))
            lookup=[]
            for bone_id,material,part in zip((a,b),offset[k],parts[k]):
                d=bone_id
                if d in (22,23,24):d=15
                if d>=25:d=20 if d<40 else 21
                if part>=10:
                    start=body_count+int(part%2)*per_boot
                    ids=np.arange(start,start+14) if part<12 else np.arange(start+14,start+per_boot)
                else:
                    ids=np.flatnonzero(labels==d)
                centre=j[i,bone_id]+R[i,bone_id]@material-j[i,0]
                idx=ids[np.linalg.norm(vertices[ids]-centre,axis=1)<(radius if d!=15 else .20)]
                if len(idx)<(3 if part>=10 else 6) or np.ptp(vertices[idx],axis=0).max()<.02:break
                lookup.append(idx)
            if len(lookup)<2:continue
            A,B=(vertices[t] for t in lookup)
            # Each tested direction is in the pelvis frame so it follows the
            # athlete across a spin. Prefer an escape behind/in front in depth
            # where alternatives separate equally well in the native pixels.
            dirs=axes@R[i,0].T
            score=(A@dirs.T).min(0)-(B@dirs.T).max(0)
            ray=unit(j[i,0]-cam.midpoint['centre'][i]*scale)
            order=score+.009*np.abs(dirs@ray)
            key=(int(a),int(b))
            if key in previous and i-previous[key][0]<6:
                order+=.015*(axes@previous[key][1])
            best=order.argmax();n=dirs[best]
            previous[key]=(i,axes[best])
            if score[best]>-.002:continue
            aa=lookup[0][(A@n).argmin()];bb=lookup[1][(B@n).argmax()]
            pair=np.array([dominant[aa],dominant[bb]])
            if pair[0]==pair[1]:continue
            P=j[i,0]+vertices[[aa,bb]]
            local=R[i,pair].transpose(0,2,1)
            frame.append(i);joints.append(pair);offsets.append((local@(P-j[i,pair])[:,:,None]).squeeze(-1))
            normal.append(local[1]@n);gap.append(score[best])
            vertices_used.append([aa,bb,bb,bb])
    output=[np.asarray(x).reshape(sh) for x,sh in zip((frame,joints,offsets,normal,gap),((-1,),(-1,2),(-1,2,3),(-1,3),(-1,)))]
    if materials:output.extend((np.asarray(vertices_used,int).reshape(-1,4),np.tile([1.,0.,0.],(len(frame),1))))
    return output
