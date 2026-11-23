"""Match visible source boundary arcs to the projected exterior of one or both skates."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from compare import bind
from source_review import digest
from world_motion_refit import project


def prepare(parent,warm,prepared,material,shoes,tracks,out):
    ref,cam,*_=bind(prepared,parent/'source.json',parent/'candidate.npz')
    with np.load(parent/'joint_source_measurements.npz') as z:prior=z['shoe'][:,:,7:]
    with np.load(warm/'joint_source_measurements.npz') as z:current=z['shoe'][:,:,7:]
    with np.load(material) as z:local=z['material'][7:]*ref.binding.ratio
    with np.load(shoes) as z:
        valid=z['boundary_valid'];region=z['region'];vis=z['visible']&(z['role']==1)
        partial=z['partial_boundary'];pts=z['source_pts'];source=str(z['source_video_sha256'])
    with np.load(tracks) as z:
        ambiguous=z['ambiguous'];direct=z['direct']
        np.testing.assert_array_equal(z['pts'],pts)
    rows=[]
    for i in np.flatnonzero(vis.any(1)):
        pair=current[i].astype(np.float32)
        hull=[cv2.convexHull(v,returnPoints=False).ravel() for v in pair]
        indices=[np.stack((q,np.roll(q,-1)),axis=1) for q in hull]
        for source_foot in np.where(vis[i])[0]:
            obs=region[i,source_foot,::8][valid[i,source_foot,::8]]
            obs=obs[np.isfinite(obs).all(1)]
            if not len(obs):continue
            choices=(0,1) if ambiguous[i] or (not direct[i,source_foot] and partial[i,source_foot]) else (source_foot,)
            branches=[]
            for foot in choices:
                edge=indices[foot];A,B=pair[foot,edge[:,0]],pair[foot,edge[:,1]]
                ab=B-A;unit=ab/np.maximum(1.e-6,np.linalg.norm(ab,axis=1,keepdims=True))
                frac=np.clip(np.sum((obs[:,None]-A)*ab,axis=2)/np.maximum(1.e-8,np.sum(ab*ab,axis=1)),0.,1.)
                projected=A+frac[:,:,None]*ab;dist=np.linalg.norm(projected-obs[:,None],axis=2)
                if len(choices)==2:
                    other=pair[1-foot,hull[1-foot]]
                    for j in range(len(obs)):
                        # Only the exterior of the two projected boots can explain an external RGB contour.
                        for k in np.flatnonzero(dist[j]<22):
                            if cv2.pointPolygonTest(other,tuple(map(float,projected[j,k])),True)>1.5:
                                dist[j,k]=np.inf
                which=dist.argmin(1);jj=np.arange(len(obs));u=frac[jj,which]
                normal=np.stack((-unit[which,1],unit[which,0]),1)
                branches.append((dist[jj,which],edge[which],u,normal))
            for j,q in enumerate(obs):
                b=min(range(len(branches)),key=lambda k:branches[k][0][j])
                error,edge,u,normal=branches[b];distance=error[j]
                if distance>22:continue
                foot=choices[b];a,e=edge[j];alpha=u[j]
                loc=(1-alpha)*local[a]+alpha*local[e]
                old_uv=(1-alpha)*prior[i,foot,a]+alpha*prior[i,foot,e]
                quality=1./max(1.,distance/8.)
                rows.append((i,foot,loc,old_uv,normal[j],q,quality))
    ids,feet,loc,prior_uv,normals,target,weight=map(np.asarray,zip(*rows))
    with np.load(parent/'result.npz') as z:O=z['skate_origin_world_mid'];R=z['skate_R_world_mid']
    nominal=project(cam.midpoint['values'][ids],(O[ids,feet]+np.einsum('nij,nj->ni',R[ids,feet],loc))[:,None],cam.scale*ref.binding.ratio)[:,0]
    np.savez_compressed(out,frame=ids,foot=feet,local=loc,offset=prior_uv-nominal,normal=normals,
        target=target,weight=weight,source=source,parent=digest(parent/'candidate.npz'),warm=digest(warm/'candidate.npz'))
    print('Source contour samples',len(ids),'overlap samples',int(ambiguous[ids].sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','warm','prepared','material','shoes','tracks','out'):p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
