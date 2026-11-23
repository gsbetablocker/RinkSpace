"""Compare both depth directions of a foreshortened runner through an observed crossing."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from compare import bind
from joint_source_objective import material_points
from source_review import digest
from world_motion_refit import project


def path_costs(cost,step_degrees):
    """Second-order cyclic-angle dynamic program, retaining each path's signed velocity."""
    n,angles=cost.shape
    velocity=np.arange(-20,21);grid=np.arange(angles)
    prior=cost[0,:,None]+(.50*step_degrees*velocity[None,:])**2
    back=np.zeros((n,angles,len(velocity)),np.int8)
    for i in range(1,n):
        new=np.empty_like(prior)
        for k,v in enumerate(velocity):
            previous=prior[(grid-v)%angles]
            value=previous+(.85*step_degrees*(velocity-v))**2
            index=value.argmin(1);back[i,:,k]=index
            new[:,k]=cost[i]+(.42*step_degrees*v)**2+value[grid,index]
        prior=new
    j,k=np.unravel_index(prior.argmin(),prior.shape);path=[]
    for i in reversed(range(n)):
        path.append(j);prior_k=back[i,j,k]
        j=(j-velocity[k])%angles;k=prior_k
    return np.array(path[::-1])


def run(prepared,parent,review,output):
    doc=json.loads(review.read_text('utf8'))
    ref,cam,_,_,_=bind(prepared,parent/'source.json',parent/'candidate.npz')
    pts=ref.p['pts'];idx=np.flatnonzero((pts>=round(75.10*12800))&(pts<=round(77.26*12800)))
    time=pts[idx]/12800.;n=len(idx);f=1
    state=fk_state(ref,ref.at(ref.times[idx]),np.zeros((n,69)));ratio=ref.binding.ratio
    mat=material_points(ref.binding)[[3,4]];shoe=(state['O'][:,f,None]+np.einsum('nij,kj->nki',state['R'][:,f],mat))*ratio
    ankle=state['native_world'][:,8]*ratio
    v=shoe[:,1]-shoe[:,0];yaw=np.arctan2(v[:,1],v[:,0]);grid=np.arange(0,360,2)*np.pi/180
    theta=grid[None,:]-yaw[:,None];R=Rotation.from_euler('z',theta.ravel()).as_matrix().reshape(n,-1,3,3)
    world=ankle[:,None,None]+np.einsum('nmij,nkj->nmki',R,shoe-ankle[:,None])
    camvals=cam.midpoint['values'][idx];scale=cam.scale*ratio
    points=project(camvals,world.reshape(n,-1,3),scale).reshape(n,len(grid),2,2)
    with np.load(parent/'joint_source_measurements.npz') as z:old=z['shoe'][idx,f][:,[3,4]]
    offset=old-project(camvals,shoe,scale);points+=offset[:,None]
    diff=points[:,:,1]-points[:,:,0]
    wrapped=np.arctan2(np.sin(theta),np.cos(theta))
    outside=(time<75.32)|(time>77.04)
    prior=np.where(outside,60.,2.5)[:,None]*wrapped
    costs=prior**2
    obs=[q for q in doc['rows'] if q['role']=='fit' and q['foot']==f and time[0]<=q['pts']/12800<=time[-1]]
    obs=sorted(obs,key=lambda q:q['pts']);st=np.array([q['pts']/12800 for q in obs])
    spans=[];signed=[];sigtime=[]
    for q in obs:
        if q['kind']=='both_ends_in_region':
            box=np.asarray(q['box']);spans.append(box[1]-box[0])
        else:
            a,b=np.asarray(q['uv']);vec=b-a;spans.append(abs(vec)+2*q['radius_px'])
            signed.append(vec);sigtime.append(q['pts']/12800)
    upper=np.column_stack([np.interp(time,st,axis) for axis in np.asarray(spans).T])
    distance=np.min(abs(time[:,None]-st),axis=1);strength=1./(1.+(distance/.10)**2)
    costs+=np.sum(np.maximum(0.,abs(diff)-upper[:,None])**2,axis=2)*strength[:,None]
    # Direct signed material evidence is local to its visible views. The width
    # envelope can bridge the adjacent exposures without inventing an endpoint order.
    for at,vec in zip(sigtime,signed):
        weight=np.exp(-.5*((time-at)/.055)**2)
        costs+=np.sum(np.maximum(abs(diff-vec)-6.,0.)**2,axis=2)*weight[:,None]
    selected=path_costs(costs,2)
    chosen=grid[selected]
    np.savez_compressed(output,pts=pts[idx],foot=f,bearing_rad=chosen,parent_bearing_rad=yaw,
        parent_sha=digest(parent/'candidate.npz'),source_sha=doc['source_sha256'],review_sha=digest(review),
        model_assumptions='same instantaneous ankle and blade pitch, camera fixed; trajectory is inferred')
    for s in (75.80,76.18,76.28,76.38,76.42,76.52,76.68,76.84):
        i=abs(time-s).argmin();print(time[i],round(yaw[i]*180/np.pi),round(chosen[i]*180/np.pi),np.round(diff[i,selected[i]],1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('prepared','parent','review','output'):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
