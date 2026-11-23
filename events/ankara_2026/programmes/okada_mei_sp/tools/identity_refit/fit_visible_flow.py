"""Fit the articulated state to original-image positions and inter-exposure transport."""
import argparse
import json
import shutil
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from visible_motion_pixels import PARENT, OUT
from runner_image_review import WORK, digest, write
from query_single_motion import ProgrammeMotion
from joint_source_objective import LANDMARK, qexp, matrix, quat, index
from visual_body_controls import Projection, rotate, T
from blade_motion_refit import native_material_observations, unit
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from joint_validation import JUMPS
from blade_transport_controls import BladeControls, airborne_momentum

OBS = WORK/'visible_programme'
UPPER = np.array([3,6,9,12,13,14,15,16,17,18,19,20,21])


def log(event, **detail):
    row=dict(event=event,**detail)
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    print(row,flush=True)


def lift(q):
    q=q.copy()
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.),axis=0)[...,None]
    return q


def seed_frames(frames, sigma):
    # A chordal SO(3) mean is invariant to quaternion sign and isolated flips.
    m=gaussian_filter1d(frames,sigma,axis=0,mode='nearest')
    u,_,vh=np.linalg.svd(m)
    u[...,:,-1]*=np.linalg.det(u@vh)[...,None]
    return u@vh


def hub(a,s):
    return 2*s*s*(torch.sqrt(1+(a/s).square())-1)


def wm(a,w):
    return (a*w).sum()/w.sum().clamp_min(1.)


def fit(steps,refine=None):
    start=time.monotonic()
    source=OUT/'source_motion.npz'
    parent_hash=digest(PARENT/'candidate.npz')
    log('start',parent=parent_hash,source=str(source))
    with np.load(source) as z:
        assert str(z['parent_sha256'])==parent_hash
        olduv=z['uv'];raw=z['observations'];flow=z['flow'][:,:,0];votes=z['votes'][:,:,0]
        shot=z['shot'];allj=z['world'];pts=z['pts']
    with np.load(PARENT/'trajectory.npz') as z: compact=dict(z)
    with np.load(PARENT/'candidate.npz') as z:packet=dict(z)
    m=ProgrammeMotion(PARENT);b=BladeTrajectory(PARENT/'trajectory.npz')
    t=pts/12800.;x=t-t[0];n=len(t);ratio=b.ratio
    project=Projection(m)
    with np.load(PARENT/'result.npz') as z:
        J=z['native22_world_mid'];R=z['native_body_FK_world_R_mid'];coco=z['COCO_world_mid']
        grip=json.loads(str(z['grasp_relations_json']))['grip_interval']
        palm=T(np.einsum('nji,nj->ni',R[:,20],z['grasp_palm_world_mid']-J[:,20]))
        segment=T(np.array(json.loads(str(z['grasp_geometry_json']))['segment_local_solver'])*ratio)
    par=m.ref.body.parents
    bone=T((m.ref.body.J-m.ref.body.J[par])*m.ref.body.scale*ratio)
    attach=T(np.einsum('nkji,nkj->nki',R[:,LANDMARK],coco-J[:,LANDMARK]))
    local_hand=packet['fitted_hand_pose_rotvec']
    handR=seed_frames(Rotation.from_rotvec(local_hand.reshape(-1,3)).as_matrix().reshape(n,30,3,3),1.15)
    handworld={20:np.broadcast_to(np.eye(3),(n,3,3)),21:np.broadcast_to(np.eye(3),(n,3,3))}
    handpos={20:np.zeros((n,3)),21:np.zeros((n,3))}
    for j in range(25,55):
        p=par[j]
        handpos[j]=handpos[p]+np.einsum('nij,j->ni',handworld[p],bone[j].cpu().numpy())
        handworld[j]=handworld[p]@handR[:,j-25]
    fingers=T(np.stack([handpos[i] for i in range(25,55)],1))
    wrist=np.repeat([20,21],15)
    gear=m.ref.binding.packet();line=gear['edges'].mean(0)
    collar=m.ref.binding.deform(gear['upper'][m.collar],m.ref.binding.rigid_upper_shape[None])[0].mean(1)
    local=T(np.stack([np.vstack((collar[f],m.ends,line[0],line[len(line)//2],m.tip)) for f in range(2)])*ratio)
    rail=T(line[::4]*ratio)
    # Native controls have four evaluations per exposure in the previous delivery.
    origin0=T(compact['csk_origin'][::4]);boot0=T(compact['csk_rotation'][::4])
    np.testing.assert_allclose(compact['csk_sample_times'][::4,0],x,atol=1.e-9)
    root=T(J[:,0]);hips=T(J[:,1:3]);world0=T(R)
    # Filter articulation relative to the anatomical parent. In a jump the
    # athlete can turn a substantial fraction of a revolution in this window.
    # Filtering world orientations independently loses turns of the shoulders.
    prior_local = R[:,par[UPPER]].swapaxes(-1,-2) @ R[:,UPPER]
    init = T(seed_frames(prior_local,1.05))
    anatomical_seed = init
    pose=torch.nn.Parameter(torch.zeros((n,len(UPPER),3),device='cuda'))
    bend=torch.nn.Parameter(torch.zeros((n,2,1),device='cuda'))
    pole=T(gaussian_filter1d(compact['csk_pole'],1.2,axis=0,mode='nearest'))
    axis=unit(T(J[:,7:9]-J[:,1:3]))
    tangent=torch.linalg.cross(axis,unit(pole))
    anchor=T(compact['csk_anchor']);thigh,shin=[T(np.linalg.norm(s*ratio,axis=-1)) for s in b.bones[1:]]
    with np.load(OUT/'limb_tracks.npz') as tracks:
        np.testing.assert_array_equal(tracks['pts'],pts)
        raw=np.dstack([tracks['xy'],tracks['confidence']])
        flow[:,:47]=tracks['flow'];votes[:,:47]=tracks['votes']
        accepted=tracks['accepted']
        footwear=tracks['shoe_xy'];shoeconf=tracks['shoe_conf']*tracks['shoe_ok']
    measured=T(np.nan_to_num(raw[:,:,:2]));quality=np.clip((raw[:,:,2]-.7)/2,0,1)**2
    reliable=np.linalg.norm(np.diff(raw[:,:,:2],axis=0)-flow[:,:47],axis=-1)<8
    same=shot[1:]==shot[:-1]
    agree=reliable&(votes[:,:47]>=3)&same[:,None]
    supported=np.maximum(np.pad(agree,((1,0),(0,0))),np.pad(agree,((0,1),(0,0))))
    quality*=.52+.48*supported
    reconstructed=(~accepted)&(np.linalg.norm(raw[:,:,:2]-olduv[:,:47],axis=-1)<450)
    quality=np.maximum(quality,.62*reconstructed)
    quality*=np.r_[np.full(5,.35),[2.,2.,3.,3.,4.,4.,1.,1.,1.5,1.5,1.,1.],np.full(30,.22)]
    with np.load(OBS/'body_fit.npz') as z:
        special=(t>=138.819)&(t<=139.021)
        ids=np.r_[np.arange(11),np.arange(17,47)]
        original=z['source_uv'];weight=z['weight']
        measured[np.ix_(special,ids)]=T(original[special])
        quality[np.ix_(special,ids)]=weight[special]*1.5
        i=np.argmin(abs(t-47.24));measured[i,9]=T([1153,412]);quality[i,9]=14
    # Wrist crossing reviewed on source. Retain the independently associated arm here.
    cross=(t>=160.80)&(t<=161.48)
    measured[np.ix_(cross,[9,10])]=T(olduv[cross,9:11]);quality[np.ix_(cross,[9,10])]=3.
    q=T(quality)
    fw=((votes>=3)&same[:,None]).astype('f4')
    fw[:,:47]*=np.where(agree,1.,.10)*np.minimum(1,np.minimum(raw[1:,:,2],raw[:-1,:,2]).clip(0)/2.)**2
    fw[:,:47]*=accepted[:-1]*accepted[1:]
    with np.load(PARENT/'pixel_errors.npz') as z:
        present=np.isfinite(z['boot'])|np.isfinite(z['steel'])
    with np.load(OBS/'visible_observations.npz') as z:
        overlap=z['affected'].astype(bool)
    feet_seen=present&~overlap
    fw[:,47:]*=np.repeat(feet_seen[1:]&feet_seen[:-1],6,axis=1)
    fw*=np.r_[np.full(5,.3),[1,1,1.5,1.5,2,2,1,1,1.3,1.3,1,1],np.full(30,.12),np.full(12,1.3)]
    fw=T(fw);fl=T(flow)
    # Toe and heel detector locations sit inside the leather. Transfer only
    # the persistent offset for this view, never an individual frame's error.
    prev_boot=olduv[:,47:].reshape(n,2,6,2)
    toes=np.stack([footwear[:,:,:2].mean(2),footwear[:,:,2]],axis=2)
    from scipy.ndimage import median_filter
    offset=median_filter(prev_boot[:,:,[1,2]]-toes,(13,1,1,1),mode='nearest')
    toe_target=T(toes+np.clip(offset,-12,12))
    toe_weight=T((np.stack([shoeconf[:,:,:2].min(2),shoeconf[:,:,2]],2)>1.9)
                 &feet_seen[:,:,None]&(np.linalg.norm(prev_boot[:,:,[1,2]]-toes,axis=-1)<50))
    with np.load(OBS/'programme_marks.npz') as z:
        marks=T(np.nan_to_num(z['uv']));markw=T(z['weight'])
    with np.load(PARENT/'modes.npz') as z:support=z['conditional_foot'].copy()
    support[t<=23.96]=True
    stance=T(support[1:-1]&support[2:]&support[:-2])
    blades=BladeControls(x,compact['knots'],origin0.cpu().numpy(),boot0.cpu().numpy(),local[:,4].cpu().numpy(),J,support)
    with np.load(OUT/'patch_tracks.npz') as z:
        np.testing.assert_array_equal(z['pts'],pts)
        assert str(z['association_sha256'])==digest(OUT/'limb_tracks.npz')
        pixel=z['xy'];score=z['weight']
        valid=np.isfinite(pixel).all(-1)&np.isfinite(score)
        patch=T(np.nan_to_num(pixel));patchw=T(np.where(valid,score,0))*T(np.r_[np.full(5,.25),np.ones(12),np.full(30,.15),np.ones(12)])
    # Image readback already contains the rolling camera and body at each marked row.
    # The extra centreline vertices also get their own readout times.
    # Camera-only row correction; old mesh readout motion must not enter the new estimate.
    oldshoe=origin0[:,:,None]+rotate(boot0[:,:,None],local)
    oldrail=origin0[:,:,None]+rotate(boot0[:,:,None],rail)
    xyz0=np.concatenate([coco,allj[:,25:],oldshoe.flatten(1,2).cpu().numpy(),oldrail.flatten(1,2).cpu().numpy()],axis=1)
    static=np.concatenate([m.camera.project(xyz0[ii]/ratio,ii) for ii in np.array_split(np.arange(n),75)])
    bias=T(static)-project(T(xyz0))
    tau=T(m.camera.readout_times(np.arange(n))/.02).reshape(n,1,1)
    material,target,matmask=native_material_observations(m,b,t,origin0,boot0,project,OUT/'source_raster.npz')
    from tracked_steel_pixels import transport_loss
    trace_motion,high=transport_loss(m,project,material,origin0,boot0)
    blades.observed_correction=T(gaussian_filter1d(high.astype(float),2.,axis=0).clip(0,1)[...,None])
    np.savez_compressed(OUT/'tracked_material_map.npz',local_m=material.cpu().numpy(),source_raster_sha256=digest(OUT/'source_raster.npz'))
    matw=T(matmask.reshape(n,2,-1))
    raster_base=(project(origin0[:,:,None]+rotate(boot0[:,:,None],material))-target).norm(dim=-1).reshape(n,2,2,-1)
    second=None
    if refine is not None:
        from scipy.interpolate import BSpline
        m2=ProgrammeMotion(refine);b2=BladeTrajectory(refine/'trajectory.npz')
        with np.load(refine/'trajectory.npz') as z:
            oo=z['csk_origin'];rr=z['csk_rotation'];root_delta=BSpline(compact['knots'],z['position']-compact['position'],3)(x)*ratio
            assert len(oo)==n
            joint_order=z['csk_pose_ids'];local2=Rotation.from_quat(z['csk_pose_quat'].reshape(-1,4)).as_matrix().reshape(n,-1,3,3)
            pole=T(z['csk_pole']);tangent=torch.linalg.cross(axis,unit(pole))
        blades.initialize_from(x,oo,rr,root_delta)
        np.testing.assert_array_equal(joint_order,UPPER)
        init=T(local2)
        loc2,target2,mask2=native_material_observations(m2,b2,t,T(oo),T(rr),project,refine/'raster.npz')
        # A fresh depth-tested contour is especially valuable where the new
        # outline moved away from a well registered shoe in the preceding pass.
        with np.load(refine/'pixel_errors.npz') as zz,np.load(PARENT/'pixel_errors.npz') as prior:
            boost=np.nan_to_num(zz['boot']-prior['boot'],nan=0).clip(0,12)
        guard=T(np.minimum(boost/3.,2.)*np.isfinite(boost))
        second=(loc2,target2,T(mask2)*(1+T(boost[:,:,None,None])*.45))
    hold=T((pts>=grip['start_pts'])&(pts<=grip['end_pts']))
    flights=[]
    for _,a,c in JUMPS:
        ix=np.flatnonzero((t>=a-1.e-8)&(t<=c+1.e-8));clock=t[ix]-t[ix].mean()
        design=np.stack([np.ones(len(ix)),clock],1)
        flights.append((ix,T(np.eye(len(ix))-design@np.linalg.pinv(design)),T(.5*9.80665*clock**2)))
    momentum=airborne_momentum(m,b,x,flights,J,R)
    mass_ids=m.mass.ids
    mass=T(m.mass.mass);massofs=T(m.mass.offsets)
    ids={int(j):k for k,j in enumerate(UPPER)}
    def forward():
        upper=init@matrix(qexp(pose))
        o,r,root_delta=blades()
        hpos=hips+root_delta[:,None]
        v=o+rotate(r,anchor)-hpos;unitv=unit(v)
        length=v.norm(dim=-1);reach=thigh+shin
        d=torch.minimum(length,reach-1.e-7).clamp_min(.01)
        leg=d[...,None]*unitv;ankle=hpos+leg
        o=ankle-rotate(r,anchor)
        pp=pole*torch.cos(bend)+tangent*torch.sin(bend)
        perp=unit(pp-(pp*unitv).sum(-1,keepdim=True)*unitv)
        h=(thigh**2-shin**2+d*d)/(2*d)
        knee=hpos+h[...,None]*unitv+(thigh**2-h*h).clamp_min(1.e-8).sqrt()[...,None]*perp
        frames=[];joints=[]
        for j in range(22):
            p=par[j]
            frames.append(frames[p]@upper[:,ids[j]] if j in ids else world0[:,j])
            if j==0:point=root+root_delta
            elif j in (4,5):point=knee[:,j-4]
            elif j in (7,8):point=ankle[:,j-7]
            else:point=joints[p]+rotate(frames[p],bone[j])
            joints.append(point)
        rot=torch.stack(frames,1);jnt=torch.stack(joints,1)
        body=jnt[:,LANDMARK]+rotate(rot[:,LANDMARK],attach)
        hand=jnt[:,wrist]+rotate(rot[:,wrist],fingers)
        shoe=o[:,:,None]+rotate(r[:,:,None],local)
        track=o[:,:,None]+rotate(r[:,:,None],rail)
        world=torch.cat((body,hand,shoe.flatten(1,2),track.flatten(1,2)),1)
        mid=project(world)+bias
        alpha=tau*(mid[...,1:2].detach().clamp(0,1079)/1079.-.5)
        dx=world[1:]-world[:-1];zero=torch.zeros_like(dx[:1])
        row=world+alpha*torch.where(alpha>0,torch.cat([dx,zero]),torch.cat([zero,dx]))
        uv=project(row)+bias
        return uv[:,:59],jnt,rot,shoe,r,o,pp,length,reach,uv[:,59:].reshape(n,2,-1,2),root_delta
    def terms(state):
        uv,jnt,rot,shoe,r,o,pp,length,reach,blade,root_delta=state
        pos=wm(hub((uv[:,:47]-measured).norm(dim=-1),15.),q)
        du=uv[1:]-uv[:-1]
        motion=wm(hub((du-fl).norm(dim=-1),5),fw)
        observed_du=measured[1:]-measured[:-1]
        tracking=torch.minimum(q[1:],q[:-1])*within
        tracked=wm(hub((du[:,:47]-observed_du).norm(dim=-1),5.),tracking)
        for gap,weight in ((3,.50),(6,.25)):
            ws=fw.unfold(0,gap,1).amin(-1)
            error=uv[gap:]-uv[:-gap]-fl.unfold(0,gap,1).sum(-1)
            motion+=weight*wm(hub(error.norm(dim=-1),7),ws)
        bootuv=uv[:,47:].reshape(n,2,6,2)
        toe_error=(bootuv[:,:,[1,2]]-toe_target).norm(dim=-1)
        shoe_nodes=wm(hub((toe_error-2).clamp_min(0),5),toe_weight)
        # Mark order in the original programme packet: collar, toe, tooth, tail, two points on runner.
        mark=wm(hub((bootuv[:,:,[0,1,5,3]]-marks[:,:,:4]).norm(dim=-1),3),markw[:,:,:4]*T([.55,.55,2.,2.]))
        linev=blade[:,:,1:]-blade[:,:,:-1]
        v=marks[:,:,4:,None]-blade[:,:,None,:-1]
        frac=((v*linev[:,:,None]).sum(-1)/linev.square().sum(-1)[:,:,None].clamp_min(1.e-5)).clamp(0,1)
        mark+=wm(hub((v-frac[...,None]*linev[:,:,None]).norm(dim=-1).amin(-1),3),markw[:,:,4:])
        manual_line=blade[manual_i,manual_f]
        mv=manual_line[:,1:]-manual_line[:,:-1]
        md=manual_xy[:,:,None]-manual_line[:,None,:-1]
        mu=((md*mv[:,None]).sum(-1)/mv.square().sum(-1)[:,None].clamp_min(1.e-6)).clamp(0,1)
        read_error=(md-mu[...,None]*mv[:,None]).norm(dim=-1).amin(-1)
        read=hub((read_error-manual_band).clamp_min(0),3.).mean()
        delta=steel[:,:, :,None]-blade[:,:,None,:-1]
        u=((delta*linev[:,:,None]).sum(-1)/linev.square().sum(-1)[:,:,None].clamp_min(1.e-5)).clamp(0,1)
        errvec=delta-u[...,None]*linev[:,:,None]
        distances=errvec.norm(dim=-1)
        sd,nearest=distances.min(-1)
        signed=errvec.gather(3,nearest[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
        steel_fit=wm(hub((sd-1.).clamp_min(0),3.),steelw)
        steel_reg=wm((sd-base_steel-1.0).clamp_min(0).square(),steelw)
        normal_offset=((signed*steel_normal[:,:,None]).sum(-1)*steelw).sum(-1)/steelw.sum(-1).clamp_min(1)
        pixel_change=wm(hub(normal_offset[1:]*normal_sign-normal_offset[:-1],3.),connected)
        projected=steel-signed
        strand=projected[frame,side_id,farthest]-projected[frame,side_id,closest]
        slope=(strand*steel_normal).sum(-1)/strand.norm(dim=-1).clamp_min(5.)
        tilt=wm(hub(slope*visible_width*.5,3.),strandw)
        tilt_motion=wm(hub((slope[1:]-slope[:-1])*common_width*.5,3.),connected)
        preserved=wm(hub((bootuv-Told).norm(dim=-1),2.),markw.amax(2,keepdim=True).expand_as(bootuv[...,0]))
        fitted=project(o[:,:,None]+rotate(r[:,:,None],material))
        er=(fitted-target).norm(dim=-1).reshape(n,2,2,-1)
        rw=matw.reshape_as(er)*(1+.7*(er.detach()>5))
        rim=sum(wm(hub(er[:,:,k],3.),rw[:,:,k]) for k in (0,1))*.5
        rim_reg=wm((er-raster_base-1.).clamp_min(0).square(),rw)
        fresh=o.new_zeros(())
        if second is not None:
            l2,y2,w2=second
            cur=project(o[:,:,None]+rotate(r[:,:,None],l2))
            residual=(cur-y2).norm(dim=-1).reshape_as(w2)
            quality=w2*(1+1.5*(residual.detach()>6))
            fresh=26*wm(hub(residual[:,:,0],3.),quality[:,:,0])+4*wm(hub(residual[:,:,1],3.),quality[:,:,1])
            # Impose the previous shoe's accuracy on the outer fraction of each
            # observed contour, including small and partly visible shoes.
            oldmask=matw.reshape(n,2,2,-1)[:,:,0]
            tail=(er[:,:,0]*oldmask).topk(3,dim=-1).values.mean(-1)
            prior_tail=(raster_base[:,:,0]*oldmask).topk(3,dim=-1).values.mean(-1)
            fresh+=12*wm((tail-prior_tail-.85).clamp_min(0).square(),guard*(oldmask.sum(-1)>5))
        shoe_ref=hub((bootuv-Told).norm(dim=-1),4.).mean()
        points=rotate(rot[:,:1].transpose(-1,-2),jnt[:,[3,6,9,12,15,16,17,18,19,20,21,4,5]]-jnt[:,:1])
        accel=points.diff(n=2,dim=0)
        physical=(accel/.008).square().mean()+.7*(accel.diff(dim=0)/.007).square().mean()
        local=rot[:,par[UPPER]].transpose(-1,-2)@rot[:,UPPER]
        vel=local[1:]@local[:-1].transpose(-1,-2)
        physical+=1.7*(vel.diff(dim=0)/.055).square().mean()
        # Penalize actual three-point material motion (including transverse movement on support).
        ice_motion,angular,body_root=blades.regularity(shoe,r,root_delta,stance)
        # Blade-edge glides allow forward speed along the runner. Weight lateral
        # velocity only away from stated turns, support changes and short pivots.
        idx=(o[:,:,None]+rotate(r[:,:,None],rail))[1:-1,:,:,2].argmin(-1)
        contact_material=rail[idx]
        velocity=((o[2:]-o[:-2])+rotate(r[2:]-r[:-2],contact_material))/.04
        heading=r[1:-1,:,:2,0]
        side=(velocity[...,:2]*heading.flip(-1)*T([-1,1])).sum(-1)/heading.norm(dim=-1).clamp_min(.3)
        slip=wm(hub(side,.60),stance*(1-blades.fast[1:-1])*(heading.norm(dim=-1)>.55))
        actual_patch=wm(hub((uv-patch).norm(dim=-1),7.),patchw)
        patch_vel=wm(hub((du-patch.diff(dim=0)).norm(dim=-1),4.),torch.minimum(patchw[1:],patchw[:-1])*within)
        physical+=4*((accel.norm(dim=-1)-.070).clamp_min(0)/.025).square().mean()
        palmpt=jnt[:,20]+rotate(rot[:,20],palm)
        sg=o[:,0,None]+rotate(r[:,0,None],segment);v=sg[:,1]-sg[:,0];z=palmpt-sg[:,0]
        frac=((z*v).sum(1)/v.square().sum(1).clamp_min(1.e-8)).clamp(0,1)
        grasp=wm(((z-frac[:,None]*v).norm(dim=-1).sub(.012).clamp_min(0)/.012).square(),hold)
        centres=torch.cat([jnt[:,mass_ids],o],1)+rotate(torch.cat([rot[:,mass_ids],r],1),massofs)
        com=(centres*mass[None,:,None]).sum(1)
        gravity=sum(((p@(com[ix]-com[ix[0]]+g[:,None]*vertical))/.008).square().mean() for ix,p,g in flights)/len(flights)
        # Use a soft change from previously fitted steel height, retaining that shot's uncertainty.
        height=shoe[:,:,[3,4,5],2].amin(2)
        ice_px=height*vertical_sensitivity
        contact=(stance_all*(ice_px.abs()-ice_band).clamp_min(0)+(1-stance_all)*(-ice_px-ice_band).clamp_min(0)).square().mean()
        return dict(image=1.65*pos,source_motion=3.*motion,tracked=1.4*tracked,patch_pixels=2.*actual_patch,patch_motion=3.*patch_vel,
                    steel=13*steel_fit+6*steel_reg+8*pixel_change+6*tilt+6*tilt_motion,blade_pixel_motion=14*trace_motion(o,r),
                    shoe_nodes=.9*shoe_nodes,material_pixels=9*rim+8*rim_reg+fresh,boot_image=1.25*shoe_ref,
                    marked=5.5*mark+6.*preserved+4*read,body_motion=4.5*physical,blade_motion=24.*ice_motion,
                    rotation=11*angular,root_motion=3*body_root,sliding=32*slip,
                    length=((length-reach+.003).clamp_min(0)/.004).square().mean(),grip=6*grasp,
                    gravity=4*gravity,momentum=75*momentum(jnt,rot,o,r),contact=.65*contact,
                    prior=240*(local-anatomical_seed).square().mean()+3*pose.square().mean()+2*bend.square().mean()+9*blades.root.square().mean())
    Told=T(olduv[:,47:].reshape(n,2,6,2));vertical=T([0,0,1])
    from review_blade_transport import source_distances
    from blade_motion_refit import motions
    u0,_,_=motions(m,b,t,np.tile(line[None,::4],(2,1,1))*ratio)
    with np.load(WORK/'source_steel.npz') as z:steel_src=z['uv']
    d0=source_distances(u0,steel_src)
    steelw=T(np.isfinite(d0)&(d0<25)&~overlap[:,:,None]&(markw.amax(2).cpu().numpy()[:,:,None]==0))
    steel=T(np.nan_to_num(steel_src));base_steel=T(np.nan_to_num(d0))
    # Diagonal free blades are visible above the horizontal ice markings.
    # Two visible points on the running surface, original (x,y) pixels.
    reads=[(81.40,0,[(850,735),(865,715)],4.),(81.44,0,[(925,655),(950,634)],4.),
           (81.48,0,[(1040,587),(1060,576)],4.),(103.44,1,[(464,795),(475,835)],3.),
           (103.48,1,[(468,815),(487,850)],3.),(103.52,1,[(479,838),(508,869)],3.),
           (101.90,0,[(890,910),(917,913)],4.)]
    manual_i=index([int(np.argmin(abs(t-sec))) for sec,_,_,_ in reads])
    manual_f=index([f for _,f,_,_ in reads]);manual_xy=T([xy for _,_,xy,_ in reads])
    manual_band=T([[s] for _,_,_,s in reads])
    for sec,f,xy,_ in reads:
        ix=np.flatnonzero(abs(t-sec)<.051)
        target_axis=np.diff(xy,axis=0)[0];target_axis=target_axis/np.linalg.norm(target_axis)
        for idx in ix:
            points=steel_src[idx,f];points=points[np.isfinite(points).all(-1)]
            if len(points)<2:continue
            axis=points[-1]-points[0]
            if abs(axis@target_axis)<.80*np.linalg.norm(axis):steelw[idx,f]=0
    u=steelw.cpu().numpy().astype(bool);sz=u.sum(-1)
    means=(np.nan_to_num(steel_src)*u[...,None]).sum(2)/np.maximum(sz,1)[...,None]
    centred=(np.nan_to_num(steel_src)-means[:,:,None])*u[...,None]
    eigen,axes=np.linalg.eigh(centred.swapaxes(-1,-2)@centred)
    along=axes[...,-1];normal=along[...,::-1]*[-1.,1.]
    dist=(centred*along[:,:,None]).sum(-1);span=np.ptp(dist,axis=2)
    farthest=index(np.where(u,dist,-np.inf).argmax(-1));closest=index(np.where(u,dist,np.inf).argmin(-1))
    frame=index(np.arange(n)[:,None]);side_id=index(np.arange(2)[None])
    strong=(sz>=3)&(span>=14)&(eigen[:,:,1]>20*np.maximum(eigen[:,:,0],.01))
    orient=(normal[1:]*normal[:-1]).sum(-1)
    steel_normal=T(normal);normal_sign=T(np.where(orient>=0,1,-1));strandw=T(strong);visible_width=T(span)
    common_width=torch.minimum(visible_width[1:],visible_width[:-1])
    connected=T(strong[1:]&strong[:-1]&same[:,None]&(abs(orient)>np.cos(np.deg2rad(25))))
    with np.load(OBS/'feet_fit.npz') as z:ice_band=T(z['band_px'][:,None])
    middle=oldshoe[:,:,4].cpu().numpy()/ratio
    jac=np.concatenate([m.camera.with_jacobian(middle[ii],ii)[1] for ii in np.array_split(np.arange(n),65)])
    vertical_sensitivity=T(np.linalg.norm(jac[...,2],axis=-1)/ratio)
    stance_all=T(support)
    within=T(same[:,None]);opt=torch.optim.Adam([pose,bend,*blades.parameters()],lr=.028)
    for it in range(steps):
        if it in (int(steps*.56),int(steps*.80),int(steps*.92)):opt.param_groups[0]['lr']*=.46
        opt.zero_grad()
        losses=terms(forward());loss=sum(losses.values())
        if not torch.isfinite(loss):raise ValueError(f'Nonfinite at {it}: {losses}')
        loss.backward();opt.step()
        if it%40==0 or it+1==steps:log('fit',step=it,parts={k:round(float(v.detach()),3) for k,v in losses.items()},elapsed=round(time.monotonic()-start,2))
    with torch.no_grad():uv,jnt,rot,shoe,r,o,pp,*_=forward()
    rot=rot.cpu().numpy()
    nativeq=lift(quat(rot[:,par[UPPER]].swapaxes(-1,-2)@rot[:,UPPER]))
    fields=dict(csk_pose_ids=UPPER,csk_pose_quat=nativeq,csk_sample_times=np.tile(x[:,None],(1,2)),
                csk_origin=o.cpu().numpy().astype('f8'),csk_rotation=r.cpu().numpy().astype('f8'),csk_pole=pp.cpu().numpy().astype('f8'))
    info=dict(stage='single_programme_joint_trajectory',parent=str(PARENT),parent_sha256=parent_hash,
              source_motion_sha256=digest(source),raster_sha256=digest(OUT/'source_raster.npz'),source_association_sha256=digest(OUT/'limb_tracks.npz'),
              patch_tracks_sha256=digest(OUT/'patch_tracks.npz'),steel_sha256=digest(WORK/'source_steel.npz'),
              original_material_motion_sha256=digest(OUT/'tracked_steel.npz'),extra_steel_readings=reads,
              exposure_count=n,source_seconds=t[[0,-1]].tolist(),iterations=steps,objective=float(loss.detach()))
    if refine is not None:info.update(refinement_sha256=digest(refine/'candidate.npz'),refinement_raster=digest(refine/'raster.npz'))
    note=json.loads((PARENT/'fit_summary.json').read_text('utf8'));note['visible_source_motion_refit']=info
    doc=json.loads((PARENT/'source.json').read_text('utf8'));doc['single_programme_joint_trajectory']=note
    write(OUT/'source.json',doc);write(OUT/'fit_summary.json',note)
    hand=Rotation.from_matrix(handR.reshape(-1,3,3)).as_rotvec().reshape(local_hand.shape)
    packet.update(fields,source_evidence_sha256=digest(OUT/'source.json'),joint_source_fit_json=json.dumps(info),
                  fitted_hand_pose_rotvec=hand)
    root_controls=compact['position']+blades.save_root()/ratio
    packet.update(absolute_position_controls=root_controls,absolute_seed_position_controls=root_controls)
    compact['position']=root_controls
    compact.update(fields)
    for name,data in [('candidate',packet),('trajectory',compact)]:
        for k in ('csk_upper_ids','csk_upper_times','csk_upper_delta'):data.pop(k,None)
        if name=='trajectory':data['candidate_sha256']=digest(OUT/'candidate.npz')
        dst=OUT/(name+'.pending.npz');np.savez_compressed(dst,**data);dst.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(PARENT/name,OUT/name)
    log('saved',candidate=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--steps',type=int,default=330)
    from pathlib import Path
    cli.add_argument('--refine',type=Path)
    cfg=cli.parse_args();fit(cfg.steps,cfg.refine)
