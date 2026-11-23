"""Fit native upper-body rotations to source-clock body and hand pixels."""
import json
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from joint_source_objective import Objective, LANDMARK, tensor as T, matrix, qexp
from single_motion_hands import HAND
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, OBS
from fit_transitions import prepared
from motion_overlay import moving_projection
from whole_camera_overlay import row_project
from calibration.program_tracking.body_tracking.rebuild_exposure_body import MovingBodyProjectionDomainError

BASE = WORK/'tracked_motion'
OUT = WORK/'visible_programme'


class Projection:
    proj = Objective.proj

    def __init__(self, motion):
        self.cam = motion.camera
        self.camera = T(self.cam.midpoint['values'])
        self.ratio = motion.ref.binding.ratio

    def __call__(self, metres):
        return self.proj(metres.flatten(1,-2)/self.ratio, slice(None)).reshape(*metres.shape[:-1],2)


def robust(diff, radius=10.):
    return 2*radius**2*(torch.sqrt(1+(diff/radius).square())-1)


def rotate(r,v):
    return (r@v[...,None]).squeeze(-1)


def source_projection(model,clock,controls,ids,indices):
    """Remeasure the working rotation curves at the actual rolling-shutter rows."""
    spline=CubicSpline(clock-clock[0],controls,bc_type='natural')
    class Upper:
        def apply(self,t,state,legs):
            rotations=state['rotations'].copy()
            adjust=Rotation.from_rotvec(spline(t).reshape(-1,3)).as_matrix().reshape(len(t),len(ids),3,3)
            rotations[:,ids]=rotations[:,ids]@adjust
            return dict(state,rotations=rotations,Q=rotations[:,0],local_R=rotations[:,1:])
    original=getattr(model.ref,'continuous_skate_mount',None)
    model.ref.continuous_skate_mount=Upper()
    try:
        values=[]
        for ii in np.array_split(indices,(len(indices)+63)//64):
            tt=clock[ii,None]+model.camera.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
            state=model.ref.at(tt.ravel()-clock[0])
            body=model.ref.world(state)['coco'][:,:11].copy()
            joints=model.nodes(tt.ravel())[0]
            body[:,9:11]=joints[:,20:22]
            xyz=np.concatenate([body,joints[:,25:55]],axis=1).reshape(len(ii),5,-1,3)
            try:values.append(moving_projection(model.camera,xyz,ii)['uv'])
            except MovingBodyProjectionDomainError:
                values.append(np.stack([row_project(model.camera,i,x)[0][:,:2] for i,x in zip(ii,xyz)]))
        return np.concatenate(values)
    finally:
        model.ref.continuous_skate_mount=original


def body():
    model = ProgrammeMotion(BASE)
    project = Projection(model)
    with np.load(OUT/'wholebody133.npz') as z:
        np.testing.assert_array_equal(z['pts'],model.pts)
        raw=z['raw']
    clock=model.pts/12800.
    n=len(clock)
    with np.load(BASE/'result.npz') as z:
        J=z['native22_world_mid'];R=z['native_body_FK_world_R_mid']
        local=np.concatenate((R[:,:1],z['local_R_mid']),axis=1)
        attach=np.einsum('nkji,nkj->nki',R[:,LANDMARK],z['COCO_world_mid']-J[:,LANDMARK])
        rolling=z['COCO_uv']-project(T(z['COCO_world_mid'])).cpu().numpy()
        grip=json.loads(str(z['grasp_relations_json']))['grip_interval']
        segment=T(z['grasp_segment_world_mid'])
        segment_local=np.array(json.loads(str(z['grasp_geometry_json']))['segment_local_solver'])*project.ratio
        palm=T(np.einsum('nji,nj->ni',R[:,20],z['grasp_palm_world_mid']-J[:,20]))
    finger_xyz=np.concatenate([model.nodes(tt)[0][:,25:55] for tt in np.array_split(clock,80)])*project.ratio
    wrist=np.repeat([20,21],15)
    finger=np.einsum('nkji,nkj->nki',R[:,wrist],finger_xyz-J[:,wrist])
    finger_rs=np.repeat(rolling[:,9:11],15,axis=1)
    associate=np.r_[LANDMARK[:11],wrist]
    loc=T(np.concatenate((attach[:,:11],finger),axis=1))
    rs=T(np.concatenate((rolling[:,:11],finger_rs),axis=1))
    ids=np.r_[np.arange(11),91+HAND,112+HAND]
    xy=raw[:,ids,:2].copy()
    conf=np.clip((raw[:,ids,2]-.7)/2.5,0,1)**2
    with np.load(OBS/'person_foreground.npz') as z:
        bounds=z['bounds'];active=z['active'];dist=z['distance'].astype('f4')
        size=np.maximum(bounds[:,2:]-bounds[:,:2],1)
        sample=np.rint((xy-bounds[:,None,:2])/size[:,None]*95).astype(int).clip(0,95)
        outside=dist[np.arange(n)[:,None],sample[:,:,1],sample[:,:,0]]
        # The foreground extractor frequently drops extended sleeves and hands.
        # Agreement between the two wrist heads remains evidence there.
        conf*=np.where(active[:,None],.38+.62/(1+(outside/3.)**2),1)
    conf*=np.r_[np.full(5,.32),[.9,.9,1.5,1.5,2.4,2.4],np.full(30,.13)]
    # Protect the independently registered crossed wrists in the backbend.
    special=(clock>=160.80)&(clock<=161.48)
    disagree=np.linalg.norm(raw[:,[9,10],:2]-raw[:,[91,112],:2],axis=-1)>np.maximum(30.,.28*np.linalg.norm(xy[:,5]-xy[:,6],axis=-1))[:,None]
    for f in range(2):
        conf[disagree[:,f],9+f]=0
        conf[disagree[:,f],11+15*f:26+15*f]=0
    use=np.array([3,6,9,12,13,14,15,16,17,18,19,20,21])
    parents=model.ref.body.parents[:22]
    ancestor=sorted(set(associate)|set(use)|{0})
    bones=T((model.ref.body.J[:22]-model.ref.body.J[parents])*model.ref.body.scale*project.ratio)
    hold=T((model.pts>=grip['start_pts'])&(model.pts<=grip['end_pts']))
    if (OUT/'feet_fit.npz').exists():
        with np.load(OUT/'feet_fit.npz') as z:
            foot_clock=z['csk_sample_times'][:,0]
            held_o=CubicSpline(foot_clock,z['csk_origin'][:,0],bc_type='natural')(clock-clock[0])
            held_r=RotationSpline(foot_clock,Rotation.from_matrix(z['csk_rotation'][:,0]))(clock-clock[0]).as_matrix()
        segment=T(held_o[:,None]+np.einsum('nij,kj->nki',held_r,segment_local))
    gr=segment[:,1]-segment[:,0]
    with np.load(prepared/'input.npz') as z: shot=z['shot_ids']
    same=T(shot[:-1]==shot[1:])
    base=T(local); root=T(J[:,0])
    delta=torch.nn.Parameter(T(np.zeros((n,len(use),3))))
    opt=torch.optim.Adam([delta],lr=.024)
    def forward():
        change=matrix(qexp(delta))
        j={0:root};r={0:base[:,0]}
        for k in ancestor[1:]:
            p=parents[k]
            j[k]=j[p]+rotate(r[p],bones[k])
            ix=np.flatnonzero(use==k)
            r[k]=r[p]@(base[:,k]@change[:,ix[0]] if len(ix) else base[:,k])
        positions=torch.stack([j[k] for k in associate],1)
        frames=torch.stack([r[k] for k in associate],1)
        pix=project(positions+rotate(frames,loc))+rs
        hand=j[20]+rotate(r[20],palm)
        frac=((hand-segment[:,0])*gr).sum(-1)/gr.square().sum(-1).clamp_min(1e-8)
        gap=(hand-segment[:,0]-frac.clamp(0,1)[:,None]*gr).norm(dim=-1)
        return pix,gap
    old=forward()[0].detach().cpu().numpy()
    for f in range(2):
        bad=disagree[:,f]
        xy[bad,9+f]=old[bad,9+f];conf[bad,9+f]=1.0
        hand=slice(11+15*f,26+15*f)
        xy[bad,hand]=old[bad,hand];conf[bad,hand]=.09
    xy[special,7:]=old[special,7:];conf[special,7:]=np.r_[[1.,1.,4.,4.],np.full(30,.22)]
    # Two separately predicted wrists agree on the visible arm of 47.24.
    # The centre of its black cuff can also be read on the original.
    i=np.searchsorted(model.pts,round(47.24*12800))
    xy[i,9]=[1153,412];conf[i,9]=5.
    overhead=(clock>=125.58)&(clock<=125.74)
    conf[overhead,10]=6;xy[overhead,10]=raw[overhead,10,:2]
    # Positions on the moving sleeve were read from the unpainted 50 Hz
    # sequence. Its passage across the stationary spectators confuses RTMW.
    # Right wrist and approximate direction of the exposed hand in native px.
    arc={138.82:((1093,340),(1,-.35)),138.84:((1080,346),(1,-.18)),
         138.86:((994,348),(1,-.25)),138.88:((932,357),(-.2,-.85)),
         138.90:((868,351),(-1,.10)),138.92:((817,360),(-1,.10)),
         138.94:((764,380),(-1,.16)),138.96:((729,391),(-1,.20)),
         138.98:((719,404),(-1,.20)),139.00:((738,418),(-1,.16)),
         139.02:((782,426),(-1,.15))}
    near_face={138.88:(964,341),138.90:(990,328),138.92:(1013,327),138.94:(1027,317),138.96:(1037,315)}
    for sec,(wrist_px,heading) in arc.items():
        i=np.searchsorted(model.pts,round(sec*12800))
        xy[i,10]=wrist_px;conf[i,10]=12
        u=np.array(heading)/np.linalg.norm(heading)
        along=np.linalg.norm(xy[i,26:]-xy[i,26:27],axis=1).clip(0,24)+13
        xy[i,26:]=wrist_px+along[:,None]*u
        conf[i,26:]=.18
        # The two blurred endpoints carry the arm. Free the erroneous elbow
        # detection when it remains on a spectator above the sweep.
        shoulder=raw[i,6,:2];elbow_target=(shoulder+np.array(wrist_px))*.5
        xy[i,8]=elbow_target;conf[i,8]=1.2
    for sec,point in near_face.items():
        i=np.searchsorted(model.pts,round(sec*12800))
        xy[i,9]=point;conf[i,9]=8
    yy=T(xy); quality=T(conf)
    preserve=np.ones((n,11),dtype='f4')*np.r_[np.full(5,.14),[1.8,1.8,1.2,1.2,1.2,1.2]]
    # Two wrist heads and a large old error justify a larger image correction.
    for f in (0,1):
        precise=(raw[:,9+f,2]>2.6)&(~disagree[:,f])&(np.linalg.norm(raw[:,9+f,:2]-old[:,9+f],axis=1)>32)
        preserve[precise,7+f]*=.26;preserve[precise,9+f]*=.11
    commanded=((clock>=138.80)&(clock<=139.05))|((model.pts>=grip['start_pts'])&(model.pts<=grip['end_pts']))|((clock>=47.15)&(clock<=47.35))|overhead
    preserve[commanded,7:]=.08
    keep=T(preserve);base_uv=T(old[:,:11])
    for step in range(202):
        opt.zero_grad()
        if step in (98,161):
            with torch.no_grad():
                approx=forward()[0].cpu().numpy()
                active=np.arange(n) if step==98 else np.flatnonzero(commanded|(np.linalg.norm(approx-old,axis=-1).max(1)>45))
                exact=source_projection(model,clock,delta.detach().cpu().numpy(),use,active)
                rs[active]+=.85*T(exact-approx[active])
        uv,gap=forward()
        vel=delta.diff(dim=0)
        data=(robust(uv-yy).sum(-1)*quality).sum(1).mean()
        prior=(delta.square().sum(-1)*T([360,330,260,150,120,120,90,50,50,40,40,20,20])).sum(1).mean()
        temporal=(vel.square().sum((1,2))*same).mean()*480+(vel.diff(dim=0).square().sum((1,2))*same[1:]*same[:-1]).mean()*850
        reference=(robust(uv[:,:11]-base_uv,6).sum(-1)*keep).sum(1).mean()
        loss=data+reference+prior+temporal+((gap-.012).clamp_min(0).square()*hold).mean()*1800000
        loss.backward();opt.step()
        if step==140:opt.param_groups[0]['lr']=.010
        if step%50==0:print('upper',step,float(loss.detach()),flush=True)
    new=forward()[0].detach().cpu().numpy()
    np.savez_compressed(OUT/'body_fit.npz',csk_upper_ids=use,csk_upper_times=np.broadcast_to((clock-clock[0])[:,None],(n,len(use))),
                        csk_upper_delta=delta.detach().cpu().numpy(),old_uv=old,new_uv=new,source_uv=xy,weight=conf)


if __name__=='__main__':body()
