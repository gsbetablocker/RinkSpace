"""Initialise large articulated pose corrections from native source rays and fixed bone lengths."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation
from .programme_world_motion import evaluate_fk,make_quat,quat_matrices


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def swing(a,b):
    a,b=unit(a),unit(b)
    axis=np.cross(a,b)
    size=np.linalg.norm(axis,axis=-1)
    dot=(a*b).sum(-1)
    bad=(size<1e-7)&(dot<0)
    if np.any(bad):
        ref=np.eye(3)[np.argmin(abs(a[bad]),axis=-1)]
        axis[bad]=unit(np.cross(a[bad],ref))
    return Rotation.from_rotvec(unit(axis)*np.arctan2(size,dot)[:,None]).as_matrix()


def planted_leg(local, rotations, joints, rest, side, pelvis_shift, *, keep_knee_branch=False, preserve_target_height=False):
    """Bend a leg about its knee hinge and retain the original global ankle pose."""
    hip,knee,ankle=1+side,4+side,7+side
    femur,tibia=rest[knee]-rest[hip],rest[ankle]-rest[knee]
    l1,l2=np.linalg.norm(femur),np.linalg.norm(tibia)
    k0=local[:,knee]
    target=joints[:,ankle]-joints[:,hip]-pelvis_shift
    offset=k0.swapaxes(-1,-2)@(femur/l1)
    shin=tibia/l2
    c=offset[:,1]*shin[1]+offset[:,2]*shin[2]
    s=offset[:,2]*shin[1]-offset[:,1]*shin[2]
    if preserve_target_height:
        # An extended stance cannot always reach the original point after
        # a horizontal mass adjustment. Keep the ankle on the ice plane
        # and yield only the excess horizontal reach.
        radius2=l1*l1+l2*l2+2*l1*l2*(offset[:,0]*shin[0]+np.hypot(c,s))
        available=np.sqrt(np.maximum(0,radius2-target[:,2]**2))
        horizontal=np.linalg.norm(target[:,:2],axis=1)
        target[:,:2]*=np.minimum(1.,available/np.maximum(horizontal,1.e-12))[:,None]
    desired=(np.sum(target*target,axis=1)-l1*l1-l2*l2)/(2*l1*l2)-offset[:,0]*shin[0]
    cosine=desired/np.maximum(np.hypot(c,s),1.e-10)
    a=np.arccos(np.clip(cosine,-1,1))
    options=np.angle(np.exp(1j*(np.arctan2(s,c)[:,None]+a[:,None]*[-1,1])))
    angle=np.arctan2(k0[:,2,1],k0[:,1,1])
    invalid=(options+angle[:,None]<-.045)|(options+angle[:,None]>2.95)
    preserve=np.broadcast_to(np.asarray(keep_knee_branch,bool),(len(local),))
    cost=np.abs(options)+10.*(invalid & ~preserve[:,None])
    delta=options[np.arange(len(local)),np.argmin(cost,axis=1)]
    kr=k0@Rotation.from_rotvec(delta[:,None]*[1.,0.,0.]).as_matrix()
    current=(rotations[:,hip]@(femur+kr@tibia)[...,None])[...,0]
    thigh=swing(current,target)@rotations[:,hip]
    shank=thigh@kr
    return (rotations[:,0].swapaxes(-1,-2)@thigh,kr,shank.swapaxes(-1,-2)@rotations[:,ankle])


def basis(a,b):
    x=unit(a);z=unit(np.cross(x,b));y=np.cross(z,x)
    return np.stack((x,y,z),-1)


def lift(cam,source,world,scale):
    n=len(world);result=world.copy()
    for a in range(0,n,128):
        ix=np.arange(a,min(n,a+128));uv,J=cam.with_jacobian(world[ix]/scale,ix)
        J=J/scale
        delta=np.nan_to_num(source[ix,:,:2]-uv)
        w=source[ix,:,2]
        known=np.isfinite(w)&(w>.26)&(source[ix,:,0]>3)&(source[ix,:,0]<1917)&(source[ix,:,1]>3)&(source[ix,:,1]<1077)
        alpha=np.where(known,((np.nan_to_num(w)-.18)/.43).clip(0,1),0)
        shift=(np.linalg.pinv(J)@delta[:,:,:,None]).squeeze(-1)
        result[ix]+=shift*alpha[:,:,None]
    return result


def soften(rot,sigma):
    q=make_quat(rot);q=gaussian_filter1d(q,sigma,axis=0,mode='nearest')
    return quat_matrices(q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-6))


def initialize(p,loc,src,cam,shape,*,times=None,events=None,holds=None):
    scale=cam.info['metres_per_scene_unit'];n=len(p)
    joints,global_r,gear,_=evaluate_fk(p,loc,shape,src['mount'])
    M=shape['rest'];par=shape['parents'];raw=src['whole'][:,:17].copy();yolo=src['raw']
    prefer=(raw[:,:,2]<.35)&(yolo[:,:,2]>raw[:,:,2]+.1)
    raw[prefer]=yolo[prefer]
    kp=[16,17,18,19,20,21,1,2,4,5,7,8]
    obs=raw[:,5:17].copy()
    cropped=(src['boxes'][:,3]>1065)[:,None]&(obs[:,:,1]>1025)
    obs[:,:,2]=np.where(cropped,0,obs[:,:,2])
    target=lift(cam,obs,joints[:,kp],scale)
    phase_mask=np.zeros(n);phase_value=np.full(n,np.nan)
    if events:
        from .programme_rotation_fit import rotating_targets
        reference=np.concatenate([joints[:,kp],gear[:,:,1:3].reshape(n,4,3)],axis=1)
        rotated,phase_mask,phase_value=rotating_targets(times,p,reference,src['whole'],cam,scale,events,
                                                       fixed_sides=src.get('extended_source',False),holds=holds)
        active=phase_mask>0
        target[active]=target[active]*(1-phase_mask[active,None,None])+rotated[active,:12]*phase_mask[active,None,None]
    # The pelvis is the common centre of the two hips; move the whole chain along the image plane first.
    drift=target[:,6:8].mean(1)-joints[:,[1,2]].mean(1)
    drift=gaussian_filter1d(median_filter(drift,(3,1),mode='nearest'),1.45,axis=0,mode='nearest')
    p=p+drift
    live=loc.copy()
    oldj,oldg,_,_=evaluate_fk(p,live,shape,src['mount'])
    # Reorient the trunk as one frame before inverse kinematics. Use the best observed shoulder/hip baseline.
    base_sp=oldj[:,[16,17]].mean(1)-oldj[:,[1,2]].mean(1)
    new_sp=target[:,:2].mean(1)-target[:,6:8].mean(1)
    old_across=oldj[:,16]-oldj[:,17]+oldj[:,1]-oldj[:,2]
    new_across=target[:,0]-target[:,1]+target[:,6]-target[:,7]
    trunk=basis(new_sp,new_across)@basis(base_sp,old_across).transpose(0,2,1)
    trunk_ok=(np.min(obs[:,[0,1,6,7],2],axis=1)>.40)&(np.linalg.norm(np.cross(new_sp,new_across),axis=1)>.012)
    live[trunk_ok,0]=trunk[trunk_ok]@live[trunk_ok,0]
    basej,baseg,_,_=evaluate_fk(p,live,shape,src['mount'])
    # Each inverse chain accepts the rays of both its endpoint and intermediate joint.
    for a,k,b,mid,tip,is_leg in [(1,4,7,8,10,True),(2,5,8,9,11,True),
                                  (16,18,20,2,4,False),(17,19,21,3,5,False)]:
        pivot=basej[:,a];end=target[:,tip];intermediate=target[:,mid]
        first=M[k]-M[a];second=M[b]-M[k];l1,l2=np.linalg.norm(first),np.linalg.norm(second)
        direct=end-pivot;axis=unit(direct)
        reach=np.clip(np.linalg.norm(direct,axis=1),abs(l1-l2)+.002,l1+l2-.0002)
        x=(l1*l1-l2*l2+reach**2)/(2*reach);h=np.sqrt(np.maximum(0,l1*l1-x*x))
        bend=(intermediate-pivot)-axis*((intermediate-pivot)*axis).sum(1)[:,None]
        weak=np.linalg.norm(bend,axis=1)<.018
        prior=basej[:,k]-pivot
        bend[weak]=(prior-axis*(prior*axis).sum(1)[:,None])[weak]
        knee=pivot+axis*x[:,None]+unit(bend)*h[:,None]
        shank=pivot+axis*reach[:,None]-knee
        thigh=knee-pivot
        if is_leg:
            # True positive knee flexion around the model's local anatomical hinge.
            angles=np.linspace(.012,2.94,235)
            candidates=Rotation.from_rotvec(np.stack((angles,np.zeros_like(angles),np.zeros_like(angles)),1)).as_matrix()
            hint=(unit(first)*(candidates@unit(second))).sum(-1)
            desired=(unit(thigh)*unit(shank)).sum(-1)
            knee_rot=candidates[np.argmin(abs(desired[:,None]-hint[None]),axis=1)]
            rest_axis=knee_rot@second
            rot=basis(thigh,shank)@basis(np.broadcast_to(first,(n,3)),rest_axis).transpose(0,2,1)
            # Nearly straight legs do not constrain femoral twist. Preserve the previous twist here.
            reach_straight=h<.033
            rot[reach_straight]=(swing(baseg[:,a]@first,thigh)@baseg[:,a])[reach_straight]
            live[:,a]=baseg[:,par[a]].transpose(0,2,1)@rot
            live[:,k]=knee_rot
            parent=rot@knee_rot
        else:
            rot=swing(baseg[:,a]@first,thigh)@baseg[:,a]
            live[:,a]=baseg[:,par[a]].transpose(0,2,1)@rot
            fore=swing(baseg[:,k]@second,shank)@baseg[:,k]
            live[:,k]=rot.transpose(0,2,1)@fore
            parent=fore
        # Preserve original ankle/wrist world orientation after replacing upstream pose.
        live[:,b]=parent.transpose(0,2,1)@global_r[:,b]
    # The two shoe observations set projected fore-aft attitude, with continuously free ankle axes.
    jj,gr,gear,_=evaluate_fk(p,live,shape,src['mount'])
    foot=src['whole'][:,17:23].reshape(n,2,3,3)
    footobs=np.stack((foot[:,:,:2].mean(2),foot[:,:,2]),axis=2).reshape(n,4,3)
    actual=gear[:,:,1:3].reshape(n,4,3)
    shoe=lift(cam,footobs,actual,scale).reshape(n,2,2,3)
    if events:
        blend=phase_mask[:,None,None,None]
        shoe=(1-blend)*shoe+blend*rotated[:,12:].reshape(n,2,2,3)
    for f,b in enumerate((7,8)):
        direction=gear[:,f,1]-gear[:,f,2]
        rot=swing(direction,shoe[:,f,0]-shoe[:,f,1])@gr[:,b]
        live[:,b]=gr[:,par[b]].transpose(0,2,1)@rot
    return p,soften(live,1.12),phase_mask,phase_value
