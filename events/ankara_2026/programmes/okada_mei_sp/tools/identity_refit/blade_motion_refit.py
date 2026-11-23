"""Fit a continuous pelvis and two rigid skates against material paths in rink coordinates."""
import json
import shutil
import time

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.rebuild_exposure_body import MovingBodyProjectionDomainError
from fit_visible_programme import trace_error, exposed_line
from motion_overlay import moving_projection
from whole_camera_overlay import row_project
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write
from pathlib import Path
from visual_body_controls import Projection, T, matrix, rotate

PARENT=WORK/'visible_programme'
OUT=WORK/'blade_motion'


def log(event, **fields):
    record=dict(event=event,**fields)
    with (OUT/'fit.jsonl').open('a',encoding='utf8') as handle:
        handle.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(record,flush=True)


def four(knots,t):
    a=BSpline.design_matrix(np.asarray(t).clip(knots[3],knots[-4]),knots,3)
    return torch.as_tensor(a.indices.reshape(-1,4).copy(),device='cuda',dtype=torch.long),T(a.data.reshape(-1,4))


def evaluate(control,basis):
    i,w=basis
    return torch.einsum('nk,nk...->n...',w,control[i])


def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1.e-8)


def huber(x,scale):
    return 2*(torch.sqrt(1+(x/scale).square())-1)


def motions(m,b,t,local):
    n=len(t);all_uv=[];origin=[];rotation=[]
    for ii in np.array_split(np.arange(n),100):
        tau=m.camera.readout_times(ii)
        times=np.clip(t[ii,None]+tau[:,None]*np.linspace(-.5,.5,5),t[0],t[-1])
        q=b(times.ravel());r=q['boot_rotation'];o=q['origin_m']
        xyz=o[:,:,None]+np.einsum('nfij,fvj->nfvi',r,local)
        series=xyz.reshape(len(ii),5,-1,3)/b.ratio
        try:uv=moving_projection(m.camera,series,ii)['uv']
        except MovingBodyProjectionDomainError:
            uv=np.stack([row_project(m.camera,i,v)[0][:,:2] for i,v in zip(ii,series)])
        all_uv.append(uv.reshape(len(ii),2,-1,2));origin.append(o[2::5]);rotation.append(r[2::5])
    return np.concatenate(all_uv),np.concatenate(origin),np.concatenate(rotation)


def leather_observations(m, b):
    """Transport the original depth-tested silhouette correspondences with this rigid boot."""
    from runner_shell_bounds import shell_vertices
    from visual_body_controls import BASE
    gear=m.ref.binding.packet()
    upper,_=shell_vertices(gear)
    upper=m.ref.binding.deform(upper,m.ref.binding.rigid_upper_shape[None])[0]
    collar=m.ref.binding.deform(gear['upper'][m.collar],m.ref.binding.rigid_upper_shape[None])[0].mean(1)
    line=gear['edges'].mean(0)[::4]
    body=np.stack([np.vstack((collar[f],m.ends[0],m.tip,line[0],m.ends[1],line,upper[f])) for f in range(2)])*b.ratio
    with np.load(PARENT/'native_outline_factors.npz') as obs:
        if str(obs['parent'])!=digest(BASE/'candidate.npz'):raise ValueError('Raster correspondence parent changed')
        source=obs['source_uv'];edge=obs['edge_uv'];normal=obs['normal'];weight=obs['weight'].copy()
    with np.load(PARENT/'feet_fit.npz') as file:before=file['native_before']
    with np.load(PARENT/'visible_observations.npz') as obs:overlap=obs['affected'].astype(bool)
    weight[overlap]=0
    ref=np.empty((*weight.shape,3),'f4')
    offset=np.empty((*weight.shape,2),'f4')
    for ii in np.array_split(np.arange(len(source)),90):
        dist=np.linalg.norm(before[ii,:,None]-edge[ii,:,:,None],axis=-1)
        ids=np.argpartition(dist,2,axis=-1)[...,:3]
        w=1/(1+np.take_along_axis(dist,ids,axis=-1))**2
        w/=w.sum(-1,keepdims=True)
        fi=np.arange(2)[None,:,None,None]
        ref[ii]=(body[fi,ids]*w[...,None]).sum(-2)
        offset[ii]=edge[ii]-(before[ii[:,None,None,None],fi,ids]*w[...,None]).sum(-2)
    return T(ref),T(source-offset),T(normal),T(weight),T(upper*b.ratio)


def native_material_observations(m,b,t,reference_o,reference_r,camera,raster_path):
    with np.load(raster_path) as packet:
        assert str(packet['reference'])==digest(m.folder/'candidate.npz')
        np.testing.assert_array_equal(packet['pts'],m.pts)
        source,edge,use=[packet[k] for k in ('source','edge','use')]
    with np.load(PARENT/'programme_marks.npz') as packet:manual=packet['weight'].max(2)>0
    with np.load(PARENT/'visible_observations.npz') as packet:occluded=packet['affected'].astype(bool)
    use[manual|occluded]=False
    pack=m.ref.binding.packet()
    upper=m.ref.binding.deform(pack['upper'],m.ref.binding.rigid_upper_shape[None])[0]
    steel=np.vstack((pack['edges'].mean(0)[::4],m.tip))
    geometry=np.concatenate((np.broadcast_to(steel,(2,*steel.shape)),upper),axis=1)*b.ratio
    reference,_,_=motions(m,b,t,geometry)
    foot=np.arange(2)[None,:,None,None]
    local=np.zeros((*use.shape,3),'f4')
    for ii in np.array_split(np.arange(len(t)),100):
        for k,pool in enumerate((geometry,geometry[:,:len(steel)])):
            uv=reference[ii,:,:pool.shape[1]]
            dist=np.linalg.norm(uv[:,:,None]-edge[ii,:,k,:,None],axis=-1)
            ids=np.argpartition(dist,2,axis=-1)[...,:3]
            w=1/(1+np.take_along_axis(dist,ids,axis=-1))**2
            local[ii,:,k]=(pool[foot,ids]*(w/w.sum(-1,keepdims=True))[...,None]).sum(-2)
    ref=T(local.reshape(len(t),2,-1,3))
    uv0=camera(reference_o[:,:,None]+rotate(reference_r[:,:,None],ref))
    target=uv0+T((source-edge).reshape(len(t),2,-1,2))
    return ref,target,use


def flight_factors(m,b,t,compact):
    """Evaluate the same mass/inertia proxy on the four airborne sequences during the fit."""
    from joint_validation import JUMPS
    from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve
    groups=[np.flatnonzero((t>=a-1.e-8)&(t<=c+1.e-8)) for _,a,c in JUMPS]
    ix=np.concatenate(groups)
    base=evaluate_curve(b.curve,t[ix]-t[0])['rotations']
    hip0=T(base[:,:1]@base[:,1:3]);shank0=hip0@T(base[:,3:5])
    thigh0=rotate(hip0,T(b.bones[1]*b.ratio));shin0=rotate(shank0,T(b.bones[2]*b.ratio))
    with np.load(PARENT/'result.npz') as z:
        refj=T(z['native22_world_mid'][ix]);refr=T(z['native_body_FK_world_R_mid'][ix])
    toes=rotate(refr[:,7:9].transpose(-1,-2),refj[:,10:12]-refj[:,7:9])
    toe_local=refr[:,7:9].transpose(-1,-2)@refr[:,10:12]
    mount=T(compact['csk_mount']).transpose(-1,-2)
    ids=m.mass.ids;offset=T(m.mass.offsets);mass=T(m.mass.mass)
    inertia=T(m.mass.inertia);eye=torch.eye(3,device='cuda')
    clips=[];a=0
    for group in groups:
        tt=t[group]-np.mean(t[group]);design=np.stack([np.ones(len(tt)),tt],1)
        clips.append((slice(a,a+len(tt)),T(np.eye(len(tt))-design@np.linalg.pinv(design)),T(.5*9.80665*tt**2)))
        a+=len(tt)
    def swing(x,y):
        x,y=unit(x),unit(y)
        v=torch.linalg.cross(x,y);i,j,k=v.unbind(-1);zero=torch.zeros_like(i)
        skew=torch.stack([zero,-k,j,k,zero,-i,-j,i,zero],-1).reshape(*v.shape[:-1],3,3)
        return eye+skew+skew@skew/(1+(x*y).sum(-1))[...,None,None].clamp_min(1.e-5)
    def measure(delta,h,k,a,o,r):
        top=swing(thigh0,k[ix]-h[ix]);gh=top@hip0
        gs=swing(rotate(top,shin0),a[ix]-k[ix])@top@shank0
        ga=r[ix]@mount
        joints=refj+delta[ix,None];rot=refr.clone()
        joints[:,1:3]=h[ix];joints[:,4:6]=k[ix];joints[:,7:9]=a[ix];joints[:,10:12]=a[ix]+rotate(ga,toes)
        rot[:,1:3]=gh;rot[:,4:6]=gs;rot[:,7:9]=ga;rot[:,10:12]=ga@toe_local
        frames=torch.cat([rot[:,ids],r[ix]],axis=1)
        c=torch.cat([joints[:,ids],o[ix]],axis=1)+rotate(frames,offset)
        com=(c*mass[None,:,None]).sum(1)
        ballistic=0;momentum=0
        for cut,project,gravity in clips:
            com1=com[cut];points=c[cut];rr=frames[cut]
            res=project@(com1-com1[0]+gravity[:,None]*T([0,0,1]))
            ballistic+=huber(res,.006).mean()
            v=(points[2:]-points[:-2])/.04
            turn=rr[2:]@rr[:-2].transpose(-1,-2)
            vrot=.5*torch.stack([turn[...,2,1]-turn[...,1,2],turn[...,0,2]-turn[...,2,0],turn[...,1,0]-turn[...,0,1]],-1)
            sn=vrot.norm(dim=-1);cs=(turn.diagonal(dim1=-1,dim2=-2).sum(-1)-1)*.5
            om=vrot*(torch.atan2(sn,cs)/sn.clamp_min(1.e-8)/.04)[...,None]
            spin=rotate(rr[1:-1]@inertia@rr[1:-1].transpose(-1,-2),om)
            angular=((torch.linalg.cross(points[1:-1]-com1[1:-1,None],v)+spin)*mass[None,:,None]).sum(1)
            level=angular.mean(0)
            momentum+=((angular-level)/(level.detach().norm().clamp_min(.06)*.22)).square().mean()
        return ballistic/4,momentum/4
    return measure


def fit(refinement=None):
    OUT.mkdir(exist_ok=True)
    start=time.monotonic()
    log('start',parent=digest(PARENT/'candidate.npz'))
    m=ProgrammeMotion(PARENT);b=BladeTrajectory(PARENT/'trajectory.npz')
    camera=Projection(m);t=m.pts/12800.;x=t-t[0];n=len(t);fidx=np.arange(2)
    with np.load(PARENT/'trajectory.npz') as file:compact=dict(file)
    with np.load(PARENT/'result.npz') as file:
        joints=file['native22_world_mid'];trunk=joints[:,[12,16,17]];grasp=file['grasp_palm_world_mid']
        old_knee=joints[:,4:6];old_ankle=joints[:,7:9];old_hip=joints[:,1:3]
        coco_knee=file['COCO_uv'][:,13:15]
        grip=json.loads(str(file['grasp_relations_json']))['grip_interval']
        grab_local=np.array(json.loads(str(file['grasp_geometry_json']))['segment_local_solver'])*b.ratio
    with np.load(PARENT/'feet_fit.npz') as file:band=T(file['band_px'][:,None])
    with np.load(PARENT/'modes.npz') as file:support=file['conditional_foot'].copy()
    support[t<=23.96]=True
    with np.load(PARENT/'programme_marks.npz') as file:marks=T(file['uv']);mw=T(file['weight'])
    with np.load(WORK/'source_steel.npz') as file:steel=file['uv']
    gear=m.ref.binding.packet();center=gear['edges'].mean(0)
    shell=m.ref.binding.deform(gear['upper'][m.collar],m.ref.binding.rigid_upper_shape[None])[0].mean(1)
    # Five visible boot features plus a single longitudinal runner.
    local=np.stack([np.vstack((shell[f],m.ends[0],m.tip,center[0],m.ends[1],center[::8])) for f in fidx])*b.ratio
    loc=T(local)
    uv,O,R=motions(m,b,t,local)
    usable=((uv[:,:,:5]>=0)&(uv[:,:,:5]<=[1919,1079])).all(-1)
    tau=m.camera.readout_times(np.arange(n))
    rowtimes=t[:,None]+tau[:,None]*(np.clip(uv[:,:,5:,1].mean(2),0,1079)/1079.-.5)
    rowtimes=rowtimes.clip(t[0],t[-1])-t[0]
    measured=uv[:,:,5:]
    diff=steel[:,:,:,None]-measured[:,:,None]
    sw=np.isfinite(steel).all(-1)&(np.nan_to_num(np.linalg.norm(diff,axis=-1),nan=9999).min(-1)<22)
    sw&=~(mw.max(2).values.cpu().numpy()>0)[:,:,None]
    sw=T(sw);steel=T(np.nan_to_num(steel));vis=T(usable)
    actual=T(uv);stance=T(support)
    def root_and_hips(clock):
        z=m.ref.absolute_curve
        from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve
        s=evaluate_curve(z,clock)
        return s['P']*b.ratio,np.einsum('nij,fj->nfi',s['Q'],b.bones[0])*b.ratio
    oldroot,hipoff=root_and_hips(x)
    rowhip=np.stack([root_and_hips(rowtimes[:,f])[1][:,f] for f in fidx],axis=1)
    oo=[];rr=[]
    for f in fidx:
        result=[b(tt) for tt in np.array_split(np.clip(rowtimes[:,f]+t[0],*b.domain),65)]
        oo.append(np.concatenate([s['origin_m'][:,f] for s in result]))
        rr.append(np.concatenate([s['boot_rotation'][:,f] for s in result]))
    reference_o=T(np.stack(oo,1));reference_r=T(np.stack(rr,1))
    exact=reference_o[:,:,None]+rotate(reference_r[:,:,None],loc)
    rolling=actual-camera(exact)
    leather,leather_uv,leather_normal,leather_w,upper_local=leather_observations(m,b)
    initial_raster=WORK/'blade_motion'/'source_raster.npz'
    material,material_uv,material_mask=native_material_observations(m,b,t,reference_o,reference_r,camera,initial_raster)
    material_w=T(material_mask)
    refined_observation=None
    if refinement is not None:
        second=ProgrammeMotion(refinement);second_blade=BladeTrajectory(refinement/'trajectory.npz')
        oo=[];rr=[]
        for f in fidx:
            times=np.clip(rowtimes[:,f]+t[0],*second_blade.domain)
            values=[second_blade(clock) for clock in np.array_split(times,100)]
            oo.append(np.concatenate([v['origin_m'][:,f] for v in values]));rr.append(np.concatenate([v['boot_rotation'][:,f] for v in values]))
        second_raster=refinement/'source_raster_second.npz'
        mat,uv2,mask=native_material_observations(second,second_blade,t,T(np.stack(oo,1)),T(np.stack(rr,1)),camera,second_raster)
        refined_observation=(mat,uv2,T(mask))
    flight_measure=flight_factors(m,b,t,compact)
    # Control knots are a subset of the original root spline. Its fitted
    # translation can be transferred exactly to every existing consumer.
    full=compact['knots']
    native=np.unique(full[4:-4]);regular=x[1:]
    internal=native[np.searchsorted(native,regular-1.e-7).clip(0,len(native)-1)]
    internal=np.unique(internal[(internal>full[0]+.035)&(internal<full[-1]-.035)])
    knots=np.r_[[full[0]]*4,internal,[full[-1]]*4]
    g=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    def seed(data,sigma):
        sm=gaussian_filter1d(data,sigma,axis=0,mode='nearest')
        return np.stack([np.interp(g,x,y) for y in sm.reshape(n,-1).T],1).reshape(len(g),*data.shape[1:])
    q=Rotation.from_matrix(R.reshape(-1,3,3)).as_quat().reshape(n,2,4)
    signs=np.sign(np.sum(q[1:]*q[:-1],axis=-1));q[1:]*=np.cumprod(np.where(signs==0,1,signs),axis=0)[:,:,None]
    root0=T(seed(oldroot,1.7));center0=T(seed(O,2.0));quat0=unit(T(seed(q,1.15)))
    if refinement is not None:
        with np.load(refinement/'trajectory.npz') as z:
            ts=z['csk_sample_times'][:,0]
            os=z['csk_origin']
            rotation=z['csk_rotation']
            select_pole=z['csk_pole']
        qs=Rotation.from_matrix(rotation.reshape(-1,3,3)).as_quat().reshape(len(ts),2,4)
        flip=np.sum(qs[1:]*qs[:-1],axis=-1)<0
        qs[1:]*=np.cumprod(np.where(flip,-1,1),axis=0)[:,:,None]
        basis=BSpline.design_matrix(g,knots,3).tocsc()
        def reproduce(data):
            target=np.stack([np.interp(g,ts,v) for v in data.reshape(len(ts),-1).T],axis=1)
            return T(spsolve(basis,target).reshape(len(g),*data.shape[1:]))
        center0=reproduce(os);quat0=reproduce(qs)
        old_curve=second_blade.curve
        root0=T(spsolve(basis,(old_curve.basis_sparse(g)@old_curve.position_controls)*b.ratio))
    dp=torch.nn.Parameter(torch.zeros_like(root0));do=torch.nn.Parameter(torch.zeros_like(center0));dq=torch.nn.Parameter(torch.zeros_like(quat0))
    native_basis=four(knots,x);row_basis=[four(knots,rowtimes[:,f]) for f in fidx]
    # Derive the knee plane from the realized FK, including all prior leg corrections.
    def npunit(v):
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)
    prior_dir=npunit(old_ankle-old_hip);v=old_knee-old_hip
    perpendicular=v-(v*prior_dir).sum(-1,keepdims=True)*prior_dir
    strength=np.clip(np.linalg.norm(perpendicular,axis=-1,keepdims=True)/.028,0,1)
    initial_pole=npunit(gaussian_filter1d(strength*npunit(perpendicular)+(1-strength)*compact['csk_pole'],.70,axis=0))
    if refinement is not None:initial_pole=npunit(select_pole)
    pole=T(initial_pole);tangent=T(np.cross(prior_dir,initial_pole))
    angle=torch.nn.Parameter(torch.zeros((len(g),2,1),device='cuda'))
    def knee_pole():
        phi=evaluate(angle,native_basis)
        return pole*torch.cos(phi)+tangent*torch.sin(phi)
    thigh,shank=[T(np.linalg.norm(bone*b.ratio,axis=-1)) for bone in b.bones[1:]]
    with np.load(PARENT/'wholebody133.npz') as file:raw_body=file['raw'];meas=raw_body[:,13:15].copy()
    valid=(meas[...,2]>2)&(np.linalg.norm(meas[...,:2]-coco_knee,axis=-1)<28)
    knee_uv=camera(T(old_knee))
    target_knee=knee_uv+T(np.where(valid[...,None],meas[...,:2]-coco_knee,0.))
    with np.load(PARENT/'result.npz') as file:
        upper_native=T(file['COCO_world_mid'][:,:11])
        upper_error=raw_body[:,:11,:2]-file['COCO_uv'][:,:11]
    torso_w=T((raw_body[:,:11,2]>=2)&(np.linalg.norm(upper_error,axis=-1)<22))
    upper_uv=camera(upper_native)+T(np.nan_to_num(upper_error))
    # Penalize actual movement of material across adjacent exposures including
    # cuts. The same line can glide, pivot on the rocker and travel in flight.
    old=T(O);oldP=T(oldroot);body=T(trunk);body_uv=camera(body);hip=T(hipoff);hip_row=T(rowhip)
    anchor=T(compact['csk_anchor']);reach=T(np.linalg.norm(b.bones[1:]*b.ratio,axis=-1).sum(0))
    jc=T(grasp);holding=T((m.pts>=grip['start_pts'])&(m.pts<=grip['end_pts']))
    grab_segment=T(grab_local)
    sample3=[3,5+(len(center[::8])//2),2]
    sensitivity=(camera(T(O)+T([0,0,.01]))-camera(T(O))).norm(dim=-1)/.01
    stable=stance[:-2]*stance[1:-1]*stance[2:]
    def controls():
        return root0+.16*dp,center0+.20*do,quat0+.65*dq
    def reach_pose(root,o,r,offset):
        ankle=o+rotate(r,anchor);v=ankle-(root+offset)
        length=v.norm(dim=-1,keepdim=True).clamp_min(.0001)
        return o+v*((reach[:,None]/length).clamp(max=1)-1),length.squeeze(-1)
    def terms():
        rc,oc,qc=controls()
        root=evaluate(rc,native_basis);raw=evaluate(oc,native_basis)
        quat=evaluate(qc,native_basis);r=matrix(unit(quat));o,length=reach_pose(root[:,None],raw,r,hip)
        ro=torch.stack([evaluate(rc,row_basis[f]) for f in fidx],1)
        so=torch.stack([evaluate(oc[:,f],row_basis[f]) for f in fidx],1)
        sr=torch.stack([matrix(unit(evaluate(qc[:,f],row_basis[f]))) for f in fidx],1)
        so,_=reach_pose(ro,so,sr,hip_row)
        pix=camera(so[:,:,None]+rotate(sr[:,:,None],loc))+rolling
        xyz=o[:,:,None]+rotate(r[:,:,None],loc)
        h=root[:,None]+hip
        leg=o+rotate(r,anchor)-h;direction=unit(leg);distance=leg.norm(dim=-1).clamp_min(.01)
        axial=(thigh.square()-shank.square()+distance.square())/(2*distance)
        radial=(thigh.square()-axial.square()).clamp_min(1.e-7).sqrt()
        bend=knee_pole()
        knee=h+axial[...,None]*direction+radial[...,None]*unit(bend-(bend*direction).sum(-1,keepdim=True)*direction)
        knee_image=huber((camera(knee)-target_knee).norm(dim=-1),3.).mean()
        knee_image+=.45*huber((camera(knee)-knee_uv).norm(dim=-1),3.).mean()
        contour=camera(so[:,:,None]+rotate(sr[:,:,None],leather))+rolling[:,:,:5].mean(2)[:,:,None]
        contour_delta=contour-leather_uv
        contour_dist=(contour_delta*leather_normal).sum(-1)
        magnitude=contour_delta.norm(dim=-1)
        rim=huber(contour_dist,3.)+.32*huber(magnitude,3.)
        tail=1+.8*(magnitude.detach()>6)
        outline=(rim*tail*leather_w).sum()/(leather_w*tail).sum().clamp_min(1)
        shell=camera(so[:,:,None]+rotate(sr[:,:,None],upper_local))+rolling[:,:,:5].mean(2)[:,:,None]
        visible_metal=exposed_line(shell,pix[:,:,0],pix[:,:,5:],steel,sw).mean()
        transported=camera(so[:,:,None]+rotate(sr[:,:,None],material))
        distance=(transported-material_uv).norm(dim=-1).reshape(material_w.shape)
        tail_weights=material_w*(1+.8*(distance.detach()>5))
        native_error=(huber(distance,2.8)*tail_weights).sum(-1)/tail_weights.sum(-1).clamp_min(1)
        second_error=0
        if refined_observation is not None:
            mat,target,mask=refined_observation
            uv2=camera(so[:,:,None]+rotate(sr[:,:,None],mat))
            err=(uv2-target).norm(dim=-1).reshape(mask.shape)
            # Directly weight the poorly fitted fraction of each visible outline.
            weight=mask*(1+.9*(err.detach()>5)+.8*(err.detach()>10))
            second_error=(huber(err,2.8)*weight).sum(-1)/weight.sum(-1).clamp_min(1)
            second_error=44*second_error[:,:,0].mean()+29*second_error[:,:,1].mean()
        path=xyz[:,:,sample3];delta=path.diff(dim=0);acc=delta.diff(dim=0);jerk=acc.diff(dim=0)
        # All point differences are on the actual rigid body in world metres.
        mid=path[:,:,1]
        a=acc[:,:,1];sigma=(.0055-.0036*stable)[...,None]
        smooth=(a/sigma).square().sum(-1).mean()+.8*(jerk/(.00165-.0010*stable[1:])[:,:,None,None]).square().mean()
        angular=(r[1:]@r[:-1].transpose(-1,-2)).diff(dim=0)
        smooth+=1.8*(angular/.055).square().mean()
        # Use actual instantaneous velocity of the lowest steel material. An
        # elongated support track may slide longitudinally while yaw evolves.
        line=xyz[:,:,5:];low=line[...,2].argmin(2)
        ri=torch.arange(n-2,device='cuda')[:,None];fi=torch.arange(2,device='cuda')[None]
        at=low[1:-1];vel=(line[ri+2,fi,at]-line[ri,fi,at])/.04
        axis=r[1:-1,:,:2,0];across=(vel[...,:2]*axis.flip(-1)*T([-1,1])).sum(-1)/axis.norm(dim=-1).clamp_min(.3)
        slip=(huber(across,.35)*stable*(axis.norm(dim=-1)>.5)).mean()
        residual=(pix[:,:,:5]-actual[:,:,:5]).norm(dim=-1)
        photo=(huber((residual-1.5).clamp_min(0),3.6)*vis).sum()/vis.sum().clamp_min(1)
        manual=(huber((pix[:,:,:4]-marks[:,:,:4]).norm(dim=-1),2.)*mw[:,:,:4]*T([1.,1.,2.,2.])).sum(2)
        manual+=(huber(trace_error(pix[:,:,5:],marks[:,:,4:]),2.)*mw[:,:,4:]*2).sum(2)
        auto=(huber(trace_error(pix[:,:,5:],steel),3)*sw).sum(2)/sw.sum(2).clamp_min(1)
        lowpix=torch.minimum(xyz[:,:,2,2],line[...,2].amin(2))*sensitivity
        ice=(stance*(lowpix.abs()-band).clamp_min(0)+(1-stance)*(-lowpix-band).clamp_min(0))
        extension=(length-reach+.006).clamp_min(0)
        up=camera(body+(root-oldP)[:,None])
        body_image=huber((up-body_uv).norm(dim=-1),2.5).mean()
        upper_project=camera(upper_native+(root-oldP)[:,None])
        upper_pixel=(huber((upper_project-upper_uv).norm(dim=-1),2.5)*torso_w).sum()/torso_w.sum()
        pv=root.diff(n=2,dim=0);pj=pv.diff(dim=0)
        root_motion=(pv/.0038).square().mean()+(pj/.0008).square().mean()
        ballistic,momentum=flight_measure(root-oldP,h,knee,o+rotate(r,anchor),o,r)
        palm=jc+(root-oldP);seg=o[:,0,None]+rotate(r[:,0,None],grab_segment)
        ab=seg[:,1]-seg[:,0];vv=palm-seg[:,0]
        frac=((vv*ab).sum(-1)/ab.square().sum(-1).clamp_min(1e-9)).clamp(0,1)
        gap=(vv-ab*frac[:,None]).norm(dim=-1)
        return dict(material_motion=smooth*(1.35 if refinement is not None else 1),root_motion=root_motion,body_image=7*body_image,
            body_landmarks=(4*upper_pixel if refinement is not None else upper_pixel*0),
            updated_visible_pixels=(second_error if refined_observation is not None else smooth*0),
            visible_image=4*photo,direct_pixels=18*manual.mean(),visible_steel=8*auto.mean(),
            exposed_steel=.08*visible_metal,
            visible_leather=4*outline,native_leather=(18 if refinement is not None else 42)*native_error[:,:,0].mean(),
            native_steel=(15 if refinement is not None else 31)*native_error[:,:,1].mean(),knee_pixels=3.4*knee_image,
            knee_direction=.6*angle.square().mean()+.4*angle.diff(n=2,dim=0).square().mean(),
            soft_ice=.8*(ice/5).square().mean(),limb_reach=(extension/.006).square().mean(),
            stance_slip=.8*slip,world_prior=.18*huber(o-old,.14).mean()+.3*huber(root-oldP,.10).mean(),
            grip=3*(holding*((gap-.014).clamp_min(0)/.009).square()).sum()/holding.sum(),
            flight=3*ballistic,flight_momentum=.95*momentum,
            quaternion_length=25*(quat.norm(dim=-1)-1).square().mean()
                +20*((.75-quat.norm(dim=-1)).clamp_min(0)**2).sum()
                +2*(qc.norm(dim=-1)-1).square().mean())
    optimizer=torch.optim.Adam([dp,do,dq,angle],lr=.013 if refinement is not None else .032)
    best=float('inf');saved=None
    for iteration in range(341):
        optimizer.zero_grad();v=terms();loss=sum(v.values());loss.backward()
        if not torch.isfinite(loss):raise ValueError('Nonfinite trajectory objective')
        value=float(loss.detach())
        if value<best:
            best=value;saved=[a.detach().cpu().numpy().copy() for a in (*controls(),knee_pole())]
        if iteration%40==0:log('fit',iteration=iteration,objective=value,best=best,elapsed_s=round(time.monotonic()-start,1),parts={k:round(float(vv.detach()),4) for k,vv in v.items()})
        optimizer.step()
        if iteration in (160,255,305):optimizer.param_groups[0]['lr']*=.42
    rootc,oc,qc,fitted_pole=saved
    dense=np.linspace(x[0],x[-1],4*(n-1)+1)
    roots=BSpline(knots,rootc,3);origin=BSpline(knots,oc,3)(dense);qs=BSpline(knots,qc,3)(dense)
    minimum_norm=float(np.linalg.norm(qs,axis=-1).min())
    if minimum_norm<.40:raise ValueError(f'Ill-conditioned interpolated orientation: {minimum_norm}')
    rotation=Rotation.from_quat(qs.reshape(-1,4)).as_matrix().reshape(len(dense),2,3,3)
    greville=(full[1:-3]+full[2:-2]+full[3:-1])/3
    root_ctrl=spsolve(BSpline.design_matrix(greville,full,3).tocsc(),roots(greville)/b.ratio)
    np.testing.assert_allclose(BSpline(full,root_ctrl,3)(dense)*b.ratio,roots(dense),atol=1e-7,rtol=0)
    fields=dict(csk_sample_times=np.broadcast_to(dense[:,None],(len(dense),2)),csk_origin=origin,
                csk_rotation=rotation,csk_affected=np.ones((n,2)),csk_pole=fitted_pole)
    note=json.loads((PARENT/'fit_summary.json').read_text('utf8'))
    info=dict(stage='single_programme_joint_trajectory',parent=str(PARENT),parent_sha256=digest(PARENT/'candidate.npz'),
              time_basis='cubic world position and lifted quaternion; 20 ms controls, 5 ms equipment evaluation',
              source_raster=digest(initial_raster),source_marks=digest(PARENT/'programme_marks.npz'),
              source_body=digest(PARENT/'wholebody133.npz'),source_steel=digest(WORK/'source_steel.npz'),
              objective=best,source_seconds=[float(t[0]),float(t[-1])])
    note['world_blade_refit']=info
    if refinement is not None:
        info.update(refinement_reference=digest(refinement/'candidate.npz'),second_source_raster=digest(second_raster))
    doc=json.loads((PARENT/'source.json').read_text('utf8'));doc['single_programme_joint_trajectory']=note
    write(OUT/'source.json',doc);write(OUT/'fit_summary.json',note)
    with np.load(PARENT/'candidate.npz') as z:packet=dict(z)
    packet.update(fields,absolute_position_controls=root_ctrl,absolute_seed_position_controls=root_ctrl,
                  source_evidence_sha256=digest(OUT/'source.json'),joint_source_fit_json=json.dumps(info))
    dest=OUT/'candidate.pending.npz';np.savez_compressed(dest,**packet);dest.replace(OUT/'candidate.npz')
    compact.update(fields,position=root_ctrl,candidate_sha256=digest(OUT/'candidate.npz'))
    dest=OUT/'trajectory.pending.npz';np.savez_compressed(dest,**compact);dest.replace(OUT/'trajectory.npz')
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(PARENT/name,OUT/name)
    log('parameters',sha256=digest(OUT/'candidate.npz'),elapsed_s=round(time.monotonic()-start,1))


if __name__=='__main__':
    import argparse
    from blade_motion_materials import build
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=OUT)
    cli.add_argument('--refine',type=Path)
    cfg=cli.parse_args();OUT=cfg.output
    OUT.mkdir(exist_ok=True)
    input_path=WORK/'blade_motion'/'source_raster.npz'
    ready=False
    if input_path.exists():
        with np.load(input_path) as z:ready=str(z['reference'])==digest(PARENT/'candidate.npz')
    if not ready:build(PARENT,input_path,4)
    if cfg.refine is not None:
        if cfg.refine.resolve()==OUT.resolve():raise ValueError('Keep the refinement input as a separate model')
        second=cfg.refine/'source_raster_second.npz'
        if not second.exists():build(cfg.refine,second,4)
    fit(cfg.refine)
