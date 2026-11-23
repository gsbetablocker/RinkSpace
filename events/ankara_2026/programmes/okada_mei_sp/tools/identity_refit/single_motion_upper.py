"""Joint body and attached equipment objective on one continuous SO(3) spline."""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from joint_source_objective import LANDMARK, Objective, tensor as T, index as I, basis, quat, qexp, qlog, qmul, conj, matrix
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve, absolute_reference
from calibration.program_tracking.body_tracking.absolute_motion_curve import _exp
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.programme_joint_limits import JOINTS, NAMES, authored_bases


def mv(r,v):
    return (r@v[...,None]).squeeze(-1)


def robust(x,scale):
    return 2*scale**2*(torch.sqrt(1+(x/scale).square())-1)


def fit_joint(ref,cam,curve,parent,progress):
    ref=absolute_reference(ref,curve)
    time=ref.times
    n=len(time)
    joints=np.arange(22)
    ix,weights=basis(curve,time)
    beta=weights.flip(-1).cumsum(-1).flip(-1)[:,1:]
    baseq=T(quat(curve.rotation_controls[:,joints]))
    chart=T(curve.edge_reference_quaternion[:,joints])
    native_edges=qmul(conj(baseq[:-1]),baseq[1:])
    edge_lift=torch.where((native_edges*chart).sum(-1,keepdim=True)>=0,1.,-1.)
    delta=torch.nn.Parameter(torch.zeros((*baseq.shape[:-1],3),device='cuda'))
    position_delta=torch.nn.Parameter(torch.zeros((len(baseq),3),device='cuda'))
    stature_log=torch.nn.Parameter(torch.zeros((),device='cuda'))
    free=np.ones(len(baseq));free[np.unique(curve.basis_sparse(time[time<=23.98]).indices)]=0
    free=T(free[:,None])
    free_rot=torch.ones((len(baseq),22,1),device='cuda')
    source=np.load(parent/'result.npz')
    with np.load(parent/'modes.npz') as modes:
        mode=dict(modes)
        airborne=T(mode['decision']==0)
    # Exact fixed left and right factors for the existing axial limb coordinates.
    local=np.concatenate([evaluate_curve(curve,t)['rotations'] for t in np.array_split(time,32)])
    left=np.broadcast_to(np.eye(3),(n,22,3,3)).copy()
    right=left.copy()
    axial=curve.axial_rotation
    if axial is not None:
        angles=(curve.basis_sparse(time)@axial.controls.reshape(len(axial.controls),-1)).reshape(n,-1,2)
        turn=_exp(angles[...,None]*axial.axes)
        for k,(top,mid,end) in enumerate(axial.chains):
            right[:,top]=turn[:,k,0]
            left[:,mid]=turn[:,k,0].swapaxes(-1,-2)
            right[:,mid]=turn[:,k,1]
            left[:,end]=turn[:,k,1].swapaxes(-1,-2)
    if curve.detail is not None:
        extra=_exp(curve.detail._spline(time))
        right[:,curve.detail.joints]=extra@right[:,curve.detail.joints]
    lq=T(quat(left[:,joints]))
    rq=T(quat(right[:,joints]))
    initial=T(quat(local))
    mass=ContinuousMassGeometry(ref)
    frac=T(mass.mass)
    offset=T(mass.offsets)
    mapping=I(LANDMARK)
    original_J=source['native22_world_mid'];original_R=source['native_body_FK_world_R_mid']
    att=T(np.einsum('nkji,nkj->nki',original_R[:,LANDMARK],source['COCO_world_mid']-original_J[:,LANDMARK]))
    wrist=T(np.einsum('nji,nj->ni',original_R[:,20],source['grasp_palm_world_mid']-original_J[:,20]))
    oldR=source['skate_R_world_mid'][:,0];oldO=source['skate_origin_world_mid'][:,0]
    segment_local=np.einsum('nji,nkj->nki',oldR,source['grasp_segment_world_mid']-oldO[:,None])
    fk=fk_state(ref,ref.at(time),np.zeros((n,69)))
    segment=T(segment_local)
    grip=json.loads(str(source['grasp_relations_json']))['grip_interval']
    stamp=source['source_pts']
    holding=T((stamp>=grip['start_pts'])&(stamp<=grip['end_pts']))
    inertia=T(mass.inertia)
    pos=T(fk['P']*ref.binding.ratio)
    parent_ids=ref.body.parents[:22]
    bones=T((ref.body.J[:22]-ref.body.J[parent_ids])*ref.body.scale*ref.binding.ratio)
    depth=np.zeros(22,int)
    for j in range(1,22):
        depth[j]=depth[parent_ids[j]]+1
    seq=np.argsort(depth,kind='stable')
    levels=[]
    for lev in range(1,depth.max()+1):
        ch=seq[depth[seq]==lev]
        pp=seq[depth[seq]==lev-1]
        levels.append((I(ch),I([np.flatnonzero(pp==parent_ids[j])[0] for j in ch])))
    restore=I(np.argsort(seq))
    class Model:
        proj=Objective.proj
        structure_loss=Objective.structure_loss
    model=Model()
    model.cam=cam
    model.camera=T(cam.midpoint['values'])
    model.structure=(I(JOINTS),T(quat(authored_bases(ref.body.J))))
    envelopes=json.loads(open(ref.source_document['programme_structure']['policy'],encoding='utf8').read())['envelopes']
    model.ranges=[tuple(T(np.deg2rad(envelopes[nm.split('_')[-1]][k])) for k in
                        ['flex_degrees','flex_grid_degrees','swing_axes_degrees','scale_degrees']) for nm in NAMES]
    old_uv=T(source['COCO_uv'])
    from single_motion_feet import foot_objective
    foot_loss=foot_objective(ref,cam,curve,parent,mode,model)
    with torch.no_grad():
        rs=old_uv-model.proj(T(source['COCO_world_mid']/ref.binding.ratio),slice(None))
    order=np.argsort(source['source_body_model_joint_ids'],axis=1)
    xy=np.take_along_axis(source['source_uv_native'],order[:,:,None],1)
    ok=np.take_along_axis(source['source_observation_objective_use'],order,1)&np.isfinite(xy).all(2)
    source.close()
    swap=mode['source_leg_identity'][:,1]>.5
    xy[swap,13:15]=xy[swap,13:15][:,::-1]
    ok[swap,13:15]=ok[swap,13:15][:,::-1]
    from single_motion_hands import hand_factor
    hand_delta,hand_loss,hand_result=hand_factor(ref,model,xy,np.where(ok[:,9:11,None],xy[:,9:11],np.nan),
                                                    rs[:,9:11],ix,weights)
    target=T(np.nan_to_num(xy))
    use=T(ok)*T([.15]*5+[1,1,1,1,1,1,.8,.8,1,1,0,0])
    selected=I(joints)
    from runner_image_review import OBS
    import cv2
    with np.load(OBS/'person_foreground.npz') as foreground:
        bounds=foreground['bounds'];enabled=foreground['active']
        boxes=T(bounds);active=T(enabled)
        field=T(foreground['distance'].astype('f4'))[:,None]
        pixels=np.zeros((n,32,2));visible=np.zeros((n,32))
        for i,mask in enumerate(foreground['distance']<1.e-4):
            if not enabled[i]:
                continue
            lines=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
            if lines:
                path=max(lines,key=cv2.contourArea)[:,0]
                xy=path[np.arange(32)*len(path)//32]
                box=bounds[i]
                pixels[i]=box[:2]+(xy+.5)*(box[2:]-box[:2])/mask.shape[::-1]
                visible[i]=(xy[:,1]<.86*mask.shape[0])&(xy>1).all(-1)&(xy<np.array(mask.shape[::-1])-2).all(-1)
    contour=T(pixels);qual=T(visible)
    surface=ref.binding.surface
    verts=surface.compact_vertex_ids
    labels=surface.weights[verts].argmax(1)
    keep=labels<22
    ids=I(labels[keep])
    skin=T((surface.shaped[verts[keep]]-ref.body.J[labels[keep]])*ref.body.scale*ref.binding.ratio)
    def silhouette(j,r,sl,scale):
        world=j[:,ids]+mv(r[:,ids],skin)*scale
        uv=model.proj(world/ref.binding.ratio,sl)
        box=boxes[sl];size=(box[:,2:]-box[:,:2]).clamp_min(1)
        grid=2*(uv-box[:,None,:2]+.5)/size[:,None]-1
        dist=torch.nn.functional.grid_sample(field[sl],grid[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]
        use=active[sl,None]*(grid.abs()<=1).all(-1)
        outside=(robust(dist,6)*use).sum()/use.sum().clamp_min(1)
        near=torch.cdist(contour[sl],uv).amin(-1)
        slack=(.025*size[:,1]).clamp_min(4)
        cover=(robust((near-slack[:,None]).clamp_min(0),6)*qual[sl]).sum()/qual[sl].sum().clamp_min(1)
        return outside+.25*cover
    def state(a,b):
        sl=slice(a,b)
        ii=ix[sl]
        q=qmul(baseq[ii],qexp(delta[ii]*free_rot[ii]))
        edge=qmul(conj(q[:,:-1]),q[:,1:])
        edge=edge*edge_lift[ii[:,:3]]
        e=qexp(qlog(edge)*beta[sl,:,None,None])
        q=qmul(qmul(qmul(q[:,0],e[:,0]),e[:,1]),e[:,2])
        localq=initial[sl].index_copy(1,selected,qmul(lq[sl],qmul(q,rq[sl])))
        rr=matrix(localq)
        P=pos[sl]+((position_delta[ii]*free[ii])*weights[sl,:,None]).sum(1)*.08
        scale=stature_log.exp()
        R=[rr[:,:1]];J=[P[:,None]]
        for children,parents in levels:
            g=R[-1][:,parents]
            J.append(J[-1][:,parents]+mv(g,bones[children])*scale)
            R.append(g@rr[:,children])
        r=torch.cat(R,1)[:,restore];j=torch.cat(J,1)[:,restore]
        xyz=j[:,mapping]+mv(r[:,mapping],att[sl])*scale
        uv=model.proj(xyz/ref.binding.ratio,sl)+rs[sl]
        feet,O,skate_R=foot_loss(j,r,uv,sl)
        feet['hand']=hand_loss(sl,j,r,scale)
        feet['foreground']=silhouette(j,r,sl,scale)
        centers=torch.cat([j+mv(r,offset[:22])*scale,O+mv(skate_R,offset[22:])],1)
        rotations=torch.cat([r,skate_R],1)
        com=(centers*frac[None,:,None]).sum(1)
        palm=j[:,20]+mv(r[:,20],wrist[sl])*scale
        segment_world=O[:,0,None]+mv(skate_R[:,0,None],segment[sl])
        return uv,com,palm,localq,feet,segment_world,centers,rotations
    optimizer=torch.optim.Adam([{'params':[delta,position_delta,hand_delta]},{'params':[stature_log],'lr':.00025}],lr=.005)
    initial_error=None
    history=[]
    observed_ankle=np.ones((22,1))
    observed_ankle[[7,8]]=.30
    rotation_prior=T(observed_ankle)
    for step in range(101):
        optimizer.zero_grad()
        error=0.
        totals={}
        for start in range(0,n,256):
            end=min(n,start+256)
            begin=max(0,start-2)
            sl=slice(begin,end)
            uv,com,palm,localq,feet,seg_world,centers,rotations=state(begin,end)
            fit=(robust(uv-target[sl],4).sum(-1)*use[sl]).sum()/use[sl].sum().clamp_min(1)
            acc=com.diff(n=2,dim=0)/.02**2
            air=airborne[begin:end-2]*airborne[begin+1:end-1]*airborne[begin+2:end]
            gravity=(robust(acc-T([0,0,-9.80665]),4).sum(-1)*air).mean()
            seg=seg_world[:,1]-seg_world[:,0]
            v=palm-seg_world[:,0]
            proj=(v*seg).sum(-1)/seg.square().sum(-1).clamp_min(1e-12)
            distance=(v-proj.clamp(0,1)[:,None]*seg).norm(dim=-1)
            grasp=(robust((distance*100-2).clamp_min(0),2)*holding[sl]).mean()
            anatomy=model.structure_loss(localq)/(end-begin)
            rel=rotations[2:]@rotations[:-2].transpose(-2,-1)
            skew=(rel-rel.transpose(-2,-1))*.5
            spin=skew[..., [2,0,1],[1,2,0]]
            sine=spin.norm(dim=-1).clamp_min(1e-7)
            cosine=((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
            omega=spin*(torch.atan2(sine,cosine)/sine/.04)[...,None]
            C=centers[1:-1]-com[1:-1,None]
            velocity=(centers[2:]-centers[:-2])/.04
            scaled_inertia=torch.cat([inertia[:22]*stature_log.mul(2).exp(),inertia[22:]])
            ang=((torch.linalg.cross(C,velocity)+mv(rotations[1:-1]@scaled_inertia@rotations[1:-1].transpose(-2,-1),omega))*frac[None,:,None]).sum(1)
            torque=(robust(ang.diff(dim=0)/.02,1).sum(-1)*air[1:]*air[:-1]).mean()
            accel=(robust((acc.norm(dim=-1)-18).clamp_min(0),3)).mean()
            terms=dict(body=fit,hand=.65*feet['hand'],foreground=.4*feet['foreground'],gravity=6*gravity,torque=2*torque,grasp=2*grasp,anatomy=3*anatomy,accel=.3*accel,
                       shell=1.5*feet['shell'],outline=1.5*feet['outline'],steel=3*feet['steel'],
                       cuff=.5*feet['cuff'],ankle=.7*feet['ankle'],ground=3*feet['ground'],slip=6*feet['slip'])
            loss=sum(terms.values())*(end-start)/n
            for k,vv in terms.items():
                totals[k]=totals.get(k,0)+float(vv.detach())*(end-start)/n
            if step<100:
                loss.backward()
            error+=float(fit.detach())*(end-start)/n
        if initial_error is None:
            initial_error=error
        progress(step,totals,optimizer.param_groups[0]['lr'])
        if step<100:
            prior=delta*rotation_prior
            regular=140*prior.square().mean()+1200*prior.diff(dim=0).square().mean()+3500*prior.diff(n=2,dim=0).square().mean()
            regular+=30*position_delta.square().mean()+1000*position_delta.diff(n=2,dim=0).square().mean()
            regular+=45*hand_delta.square().mean()+450*hand_delta.diff(dim=0).square().mean()+900*hand_delta.diff(n=2,dim=0).square().mean()
            regular.backward()
            optimizer.step()
            if step in (52,83):
                for group in optimizer.param_groups:
                    group['lr']*=.4
        if step%10==0:
            history.append(dict(step=step,**totals)); print('joint',step,{k:round(v,2) for k,v in totals.items()},flush=True)
    rot=curve.rotation_controls.copy()
    inc=(delta*free_rot).detach().cpu().numpy()
    rot[:,joints]=rot[:,joints]@_exp(inc)
    position=curve.position_controls+(position_delta*free).detach().cpu().numpy()*.08/ref.binding.ratio
    with torch.no_grad():
        adjusted=qmul(baseq,qexp(delta*free_rot))
        lifted=(qmul(conj(adjusted[:-1]),adjusted[1:])*edge_lift).cpu().numpy().astype(float)
    lifted/=np.linalg.norm(lifted,axis=-1,keepdims=True)
    return position,rot,lifted,hand_result(),dict(stature_ratio=float(stature_log.exp().detach()),history=history,image_objective_start=initial_error,image_objective_end=error,
                    optimized_joint_ids=joints.tolist(),maximum_control_change_deg=float(np.rad2deg(np.linalg.norm(inc,axis=2).max())))
