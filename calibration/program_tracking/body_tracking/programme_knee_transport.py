"""Correct knee bending planes while preserving both rigid skates in world space."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation

from .programme_world_ik import unit,swing,basis
from .programme_world_motion import evaluate_fk


def twist_blend(base,goal,axis,fraction):
    q=Rotation.from_matrix(base.transpose(0,2,1)@goal).as_quat()
    angle=(2*np.arctan2(q[:,:3]@axis,q[:,3])+np.pi)%(2*np.pi)-np.pi
    return base@Rotation.from_rotvec((angle*fraction)[:,None]*axis).as_matrix()


def pole_path(current,lever,grid,source_cost):
    # The signed angle becomes indeterminate at a straight leg. Keep the
    # bending plane on a continuous branch as the leg closes and opens.
    weight=np.clip((lever/.10)**2,.035,4.)
    cost=weight[:,None]*(1-np.cos(grid[None]-current[:,None]))+source_cost
    cost+=.012*(grid[None]/1.45)**4+1.7*np.maximum(abs(grid[None])-1.68,0)**2
    delta=np.angle(np.exp(1j*(grid[:,None]-grid[None,:])))
    transition=2.4*delta**2
    best=cost[0];back=np.empty((len(cost),len(grid)),np.int16)
    for i in range(1,len(cost)):
        table=best[:,None]+transition;back[i]=table.argmin(0)
        best=table.min(0)+cost[i]
    choice=np.empty(len(cost),int);choice[-1]=best.argmin()
    for i in range(len(cost)-1,0,-1):choice[i-1]=back[i,choice[i]]
    return gaussian_filter1d(np.unwrap(grid[choice]),.85,mode='nearest')


def adjust(p,local,shape,mount,cam=None,source=None):
    j,R,gear,_=evaluate_fk(p,local,shape,mount);result=local.copy()
    for f in (0,1):
        hip,knee,ankle=1+f,4+f,7+f
        start=j[:,hip];end=j[:,ankle];middle=j[:,knee]
        first=shape['rest'][knee]-shape['rest'][hip];second=shape['rest'][ankle]-shape['rest'][knee]
        fvec,svec=unit(first),unit(second)
        direction=unit(end-start)
        base=swing(R[:,0]@fvec,direction)@R[:,0]
        ref=unit(np.cross(direction,base[:,:,0]));side=unit(np.cross(direction,ref))
        height=((middle-start)*direction).sum(1)
        oldpole=middle-start-height[:,None]*direction
        arm=np.linalg.norm(oldpole,axis=1)
        angle=np.arctan2((oldpole*side).sum(1),(oldpole*ref).sum(1))
        knee_R=local[:,knee]
        flex=np.arctan2(knee_R[:,2,1],knee_R[:,1,1])
        departure=np.arccos(np.clip(knee_R[:,0,0],-1,1))
        bad=(departure>.46)|(flex<-.075)|(flex>2.90)
        influence=gaussian_filter1d(maximum_filter1d(bad.astype(float),9),2.,mode='nearest',truncate=3.)
        if not bad.any():continue
        grid=np.linspace(-np.pi,np.pi,109,endpoint=False)
        positions=start[:,None]+height[:,None,None]*direction[:,None]+arm[:,None,None]*(
                    np.cos(grid)[None,:,None]*ref[:,None]+np.sin(grid)[None,:,None]*side[:,None])
        source_cost=np.zeros((len(p),len(grid)))
        if cam is not None:
            scale=cam.info['metres_per_scene_unit'];frames=np.arange(len(p))
            uv,J=cam.with_jacobian(middle[:,None]/scale,frames)
            predicted=uv+np.einsum('nij,nkj->nki',J[:,0]/scale,positions-middle[:,None])
            limit=np.maximum(6.,.022*(source['boxes'][:,2:]-source['boxes'][:,:2]).max(1))
            # Native apparent position is protected even where a confident
            # detector placed the knee on the other leg.
            origin=np.linalg.norm(predicted-uv,axis=2)/limit[:,None]
            source_cost=.85*(np.sqrt(1+origin**2)-1)
            obs=source['whole'][:,13+f];dist=np.linalg.norm(np.nan_to_num(obs[:,:2])-uv[:,0],axis=1)
            weight=np.clip(obs[:,2],0,1)*np.exp(-.5*(dist/(3*limit))**2)
            to_obs=np.linalg.norm(predicted-np.nan_to_num(obs[:,None,:2]),axis=2)/limit[:,None]
            source_cost+=.85*weight[:,None]*(np.sqrt(1+to_obs**2)-1)
        target=pole_path(angle,arm,grid,source_cost)
        change=np.arctan2(np.sin(target-angle),np.cos(target-angle))
        new_angle=angle+influence*change
        new_middle=start+height[:,None]*direction+arm[:,None]*(np.cos(new_angle)[:,None]*ref+np.sin(new_angle)[:,None]*side)
        thigh=new_middle-start;shin=end-new_middle
        # Solve the hinge angle for these two bone directions. A short residual
        # swing accounts for the shaped rest skeleton's nonzero lateral offset.
        d=(unit(thigh)*unit(shin)).sum(1)
        c=fvec[1]*svec[1]+fvec[2]*svec[2];s=-fvec[1]*svec[2]+fvec[2]*svec[1]
        theta=np.arctan2(s,c)+np.arccos(np.clip((d-fvec[0]*svec[0])/np.hypot(c,s),-1,1))
        theta=np.clip(theta,.003,2.91)
        hinge=Rotation.from_rotvec(np.stack((theta,0*theta,0*theta),1)).as_matrix()
        goal=basis(thigh,shin)@basis(np.broadcast_to(first,thigh.shape),hinge@second).transpose(0,2,1)
        projected=swing(R[:,hip]@first,thigh)@R[:,hip]
        zero=arm<.003
        if zero.any():goal[zero]=(swing(base@first,thigh)@base)[zero]
        femur=twist_blend(projected,goal,fvec,influence)
        old_shin=swing(R[:,knee]@second,shin)@R[:,knee]
        goal_shin=goal@hinge
        goal_shin=swing(goal_shin@second,shin)@goal_shin
        residual=Rotation.from_matrix(goal_shin.transpose(0,2,1)@old_shin).as_quat()
        twist=(2*np.arctan2(residual[:,:3]@svec,residual[:,3])+np.pi)%(2*np.pi)-np.pi
        room=.12+.17*np.sin(theta)
        goal_shin=goal_shin@Rotation.from_rotvec(np.clip(twist,-room,room)[:,None]*svec).as_matrix()
        tibia=twist_blend(old_shin,goal_shin,svec,influence)
        active=influence>0
        result[active,hip]=(R[:,0].transpose(0,2,1)@femur)[active]
        result[active,knee]=(femur.transpose(0,2,1)@tibia)[active]
        result[active,ankle]=(tibia.transpose(0,2,1)@R[:,ankle])[active]
    check=evaluate_fk(p,result,shape,mount)[2]
    if np.max(abs(check-gear))>2.e-6:raise ValueError('Knee repair changed a rigid skate')
    return result
