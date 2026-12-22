"""Associate visible source contour arcs with the current depth-tested native mesh.
Targets are raw tracked pixel boundaries. No distance-to-seed cutoff is used.
"""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from scipy.spatial import cKDTree
from joint_evidence import WORK,PREVIOUS,OBS,digest
sys.path.insert(0,str(PREVIOUS))
from render_review import Model
from motion_overlay import mesh_nodes
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.skate_physics import fk_state

def initialize(mode):
    global model,region,eligible,dirn,outer_edges,folder,stamp
    cv2.setNumThreads(1)
    seed=WORK/(mode+'_seed');model=Model(seed)
    z=np.load(OBS/'shoe_occlusion_source.npz');region=z['region'];eligible=z['boundary_valid']&z['visible'][:,:,None]&(z['role']==1)[:,:,None]
    tan=np.roll(region,-1,axis=2)-np.roll(region,1,axis=2);dirn=tan[...,::-1]*[-1,1];dirn/=np.maximum(1e-6,np.linalg.norm(dirn,axis=-1,keepdims=True))
    bp=model.ref.binding.packet();nv=len(bp['template']['vertices']);tri=np.concatenate([bp['template']['faces'],model.ref.binding.faces+nv])
    outer_edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]]),axis=1),axis=0)
    stamp=digest(seed/'candidate.npz');folder=WORK/('arcs_'+stamp[:12])

def block(span):
    a,b=span;path=folder/f'{a:05d}.npz'
    if path.is_file():return
    shape=(b-a,2,20);local=np.zeros((*shape,3),'f4');ok=np.zeros(shape,bool);offset=np.zeros((*shape,2),'f4')
    for k in range(a,b,5):
        ii=np.arange(k,min(k+5,b));masks=model.masks(ii)
        _,_,shoe,_,_=mesh_nodes(model.ref,model.cam,ii,include_body=False)
        fk=fk_state(model.ref,model.ref.at(model.ref.times[ii]),np.zeros((len(ii),69)))
        for j,(i,m) in enumerate(zip(ii,masks)):
            if not eligible[i].any():continue
            for f in range(2):
                valid=eligible[i,f,::4]&np.isfinite(region[i,f,::4]).all(1)
                if not valid.any():continue
                curves,_=cv2.findContours(np.uint8((m==2+f)|(m==4+f)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                if not len(curves):continue
                outline=np.concatenate(curves)[:,0,:];tree=cKDTree(outline)
                screen,_=row_project(model.cam,int(i),shoe[j,:,f]);uv=screen[:,:2]
                e=outer_edges;dists=tree.query(uv)[0];near=np.maximum(dists[e[:,0]],dists[e[:,1]])<4
                if not near.any():continue
                e=e[near];v=uv[e[:,0]];w=uv[e[:,1]]-v
                lens=np.maximum(.001,(w*w).sum(-1));targets=region[i,f,::4][valid]
                close=outline[tree.query(targets)[1]]
                d=close[:,None]-v;u=np.clip((w*d).sum(-1)/lens,0,1);res=((d-u[...,None]*w)**2).sum(-1)
                jj=res.argmin(1);ids=np.arange(len(jj));mix=u[ids,jj,None];world=shoe[j,2,f];point=(1-mix)*world[e[jj,0]]+mix*world[e[jj,1]]
                q=(point-fk['O'][j,f])@fk['R'][j,f];xy=v[jj]+mix*w[jj]
                # Numerical surface lookup quality only; independent of the distance to the source measurement.
                good=res[ids,jj]<9;slots=np.where(valid)[0][good];local[i-a,f,slots]=q[good];offset[i-a,f,slots]=xy[good];ok[i-a,f,slots]=True
    np.savez_compressed(path,local=local,visible=ok,uv=offset,source=region[a:b,:,::4],normal=dirn[a:b,:,::4])
    return [a,b,int(ok.sum())]

def run(mode):
    stamp=digest(WORK/(mode+'_seed')/'candidate.npz');out=WORK/('arcs_'+stamp[:12]);out.mkdir(exist_ok=True)
    spans=[(a,min(8329,a+192)) for a in range(0,8329,192)]
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(mode,)) as pool:
        for v in pool.map(block,spans):
            if v:print(v,flush=True)
    files=[np.load(out/f'{a:05d}.npz') for a,b in spans]
    values={k:np.concatenate([f[k] for f in files]) for k in files[0].files}
    np.savez_compressed(WORK/('source_mesh_arcs_'+mode+'.npz'),**values,seed_sha256=stamp)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['blind','delivery']);run(p.parse_args().mode)
