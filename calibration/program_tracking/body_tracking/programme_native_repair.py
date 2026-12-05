"""Find source-supported local corrections on an already fitted programme."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation


def neighbourhood(bad):
    # Four native exposures of flat support and a continuous guard on each side.
    return gaussian_filter1d(maximum_filter1d(bad.astype(float),9),2.4,mode='nearest',truncate=3.5)


def active_regions(path,names,pts,witness,affine,quality,local,phase,phase_weight):
    detail=path.with_suffix('')
    severity=np.zeros(len(pts))
    np.maximum.at(severity,witness['frames'],-witness['gap'])
    global_head=Rotation.from_matrix(local[:,0]).as_matrix()
    headings=np.unwrap(np.arctan2(global_head[:,1,0],global_head[:,0,0]))
    headings=np.where((phase_weight>.25)&np.isfinite(phase),phase,headings)
    inverse=Rotation.from_rotvec(np.stack((0*headings,0*headings,-headings),1)).as_matrix()
    with np.load(detail/'errors.npz') as z:
        np.testing.assert_array_equal(pts,z['pts'])
        relative=z['gear'][:,:,3:]-z['joints'][:,0,None,None]
    co=np.einsum('nij,nfkj->nfki',inverse,relative)
    # Large curvature in a co-rotating foot can be a kick or a true opening.
    # Compare its acceleration to the image motion of the same shoe to identify
    # an unsupported flick. Preserve an observed change of direction.
    bend=np.zeros((len(pts),2));bend[1:-1]=np.linalg.norm(np.diff(co,n=2,axis=0),axis=-1).max(2)
    marks=[]
    for name in names:
        with np.load(detail/(name+'.npz')) as z:marks.append(z['skate6_uv'])
    marks=np.concatenate(marks)
    expected=np.einsum('nfij,nfkj->nfki',affine[:-1,:,:,:2],marks[:-1])+affine[:-1,:,:,2][:,:,None]
    delta=marks[1:]-expected
    transport=np.zeros_like(bend);transport[:-1]=np.median(np.linalg.norm(delta,axis=-1),axis=2)
    confident=(quality>.60)
    jitter=((bend>.032)&((transport>2.5)|~confident)) | ((transport>6.5)&confident)
    return neighbourhood((severity>.018)|jitter.any(1)),dict(deep=int((severity>.018).sum()),
               unsupported_boot_excursions=int(jitter.any(1).sum()))


def flight_interiors(path,events):
    # A solved transition extends the interior only while both the original
    # exposure bracket and its signed blade slope support the extension.
    audit=json.loads((path.with_suffix('')/'audit.json').read_text(encoding='utf8'))
    by_name={r['name']:r['transition_fit'] for r in audit['flights']}
    refined=[]
    for e in events:
        model=by_name[e['name']]
        a=list(e['takeoff']);b=list(e['landing'])
        for key,interval,side in [('takeoff',a,1),('landing',b,-1)]:
            v=model[key]
            if v['emerging_speed_m_s']<.55:continue
            # Greater uncertainty in a surface slope gives a wider soft transition.
            width=np.clip(v['model_rms_m']/v['emerging_speed_m_s'],.014,.045)
            candidate=np.clip(v['estimated_source_s']+side*width,interval[0],interval[1])
            interval[1 if side==1 else 0]=float(candidate)
        refined.append(dict(e,takeoff=a,landing=b))
    return refined


def rotating_boot(cam,t,p,joints,gear,phase,whole,observations,episodes):
    """Estimate the free boot in a rotating pelvis frame from the original pixels."""
    scale=cam.info['metres_per_scene_unit']
    truth,conf,radius=observations
    target=gear[:,:,:3].mean(2).copy()
    weights=np.zeros(target.shape[:2])
    for event in episodes:
        a,b=event['range'];side=1 if event['support']=='left' else 0
        ix=np.flatnonzero((t>=a-.09)&(t<=b+.09)&np.isfinite(phase))
        if len(ix)<6 or not np.any(conf[ix,side]>.1):continue
        R=Rotation.from_rotvec(np.stack((np.zeros(len(ix)),np.zeros(len(ix)),phase[ix]),1)).as_matrix()
        xyz=gear[ix,side,:3].mean(1);uv,J=cam.with_jacobian(xyz[:,None]/scale,ix)
        uv=uv[:,0];J=J[:,0]/scale
        A=J@R;old=(R.transpose(0,2,1)@(xyz-p[ix])[:,:,None]).squeeze(-1)
        base=(A@old[:,:,None]).squeeze(-1)-uv
        foot=whole[ix,17+3*side:20+3*side]
        obs=np.stack((truth[ix,side],np.nan_to_num(foot[:,:,:2].mean(1))),1)
        y=base[:,None]+obs
        w=np.stack((conf[ix,side]*9.,np.nan_to_num(foot[:,:,2].min(1)).clip(0,1)),1)
        w[:,1]*=((obs[:,1]>[3,3])&(obs[:,1]<[1917,1077])).all(1)
        drift=np.clip((np.linalg.norm(obs[:,1]-whole[ix,16-side,:2],axis=1)-20)/45,0,1)
        w[:,1]*=np.nan_to_num(drift)
        smooth=11. if event['form']=='catch' else 15.
        prior=.001*(A*A).sum((1,2))
        robust=np.ones_like(w);robust[:,1]=.12
        for _ in range(7):
            use=w*robust
            h=np.einsum('nji,njk,n->nik',A,A,use.sum(1))
            rhs=np.einsum('nji,ncj,nc->ni',A,y,use)
            h=gaussian_filter1d(h,smooth,axis=0,mode='nearest')+prior[:,None,None]*np.eye(3)
            rhs=gaussian_filter1d(rhs,smooth,axis=0,mode='nearest')+prior[:,None]*gaussian_filter1d(old,smooth,axis=0)
            prediction=np.linalg.solve(h,rhs[:,:,None]).squeeze(-1)
            err=np.linalg.norm((A@prediction[:,:,None]).squeeze(-1)[:,None]-y,axis=2)
            robust=1/np.maximum(1.,err/np.array([24.,17.]))**1.5
        dest=p[ix]+(R@prediction[:,:,None]).squeeze(-1)
        # Preserve directly observed foreshortened positions even while the
        # 3D viewing-ray depth comes from the surrounding turns.
        exact=((np.linalg.pinv(J)@(truth[ix,side]-uv)[:,:,None]).squeeze(-1)+xyz)
        normal=np.linalg.pinv(J)@J
        dest+=np.einsum('nij,nj->ni',normal,exact-dest)*conf[ix,side,None]**.55
        # When triangulation is weak the source ray can intersect the reachable
        # hip sphere at two depths. Keep the nearest feasible depth to the
        # multiview estimate before shortening a leg in the source image.
        camera=cam.midpoint['centre'][ix]*scale
        direction=dest-camera;length=np.linalg.norm(direction,axis=1)
        ray=direction/length[:,None].clip(.01)
        ankle=7+side;knee=4+side;hip=1+side
        origin=joints[ix,hip]+xyz-joints[ix,ankle]
        reach=np.linalg.norm(joints[ix,knee]-joints[ix,hip],axis=1)+np.linalg.norm(joints[ix,ankle]-joints[ix,knee],axis=1)
        centre=((origin-camera)*ray).sum(1)
        radial=origin-camera-centre[:,None]*ray
        half=np.sqrt(np.maximum((reach-.002)**2-(radial**2).sum(1),0))
        dest=camera+ray*np.clip(length,centre-half,centre+half)[:,None]
        blend=np.clip(np.minimum(t[ix]-a+.09,b+.09-t[ix])/.15,0,1)
        target[ix,side]=dest;weights[ix,side]=blend
    return target,weights


def leg_start(local,p,shape,mount,target,weight):
    """Reach a source-supported boot with a positive-knee two-link solution."""
    from .programme_world_ik import unit,basis,swing
    from .programme_world_motion import evaluate_fk
    joints,R,gear,_=evaluate_fk(p,local,shape,mount)
    angles=np.linspace(.012,2.89,260)
    hinge=Rotation.from_rotvec(np.stack((angles,0*angles,0*angles),1)).as_matrix()
    for side in (0,1):
        ids=np.flatnonzero(weight[:,side]>.001)
        if not len(ids):continue
        hip,knee,ankle=1+side,4+side,7+side
        pivot=joints[ids,hip];end=target[ids,side]-(gear[ids,side,:3].mean(1)-joints[ids,ankle])
        first=shape['rest'][knee]-shape['rest'][hip];second=shape['rest'][ankle]-shape['rest'][knee]
        l1,l2=np.linalg.norm(first),np.linalg.norm(second)
        axis=unit(end-pivot);dist=np.linalg.norm(end-pivot,axis=1).clip(abs(l1-l2)+.002,l1+l2-.001)
        x=(l1*l1-l2*l2+dist**2)/(2*dist);h=np.sqrt(np.maximum(0,l1*l1-x*x))
        old=joints[ids,knee]-pivot
        pole=old-axis*(old*axis).sum(1)[:,None]
        weak=np.linalg.norm(pole,axis=1)<.035
        if weak.any():
            forward=R[ids,hip,:,2];hint=forward-axis*(forward*axis).sum(1)[:,None]
            pole[weak]=hint[weak]
        thigh=x[:,None]*axis+h[:,None]*unit(pole)
        shank=dist[:,None]*axis-thigh
        cosine=(unit(first)*(hinge@unit(second))).sum(-1)
        desired=(unit(thigh)*unit(shank)).sum(-1)
        bend=hinge[np.argmin(abs(desired[:,None]-cosine),axis=1)]
        thighR=basis(thigh,shank)@basis(np.broadcast_to(first,thigh.shape),bend@second).transpose(0,2,1)
        straight=h<.04
        thighR[straight]=(swing(R[ids,hip]@first,thigh)@R[ids,hip])[straight]
        desired=(R[ids,0].transpose(0,2,1)@thighR,bend,(thighR@bend).transpose(0,2,1)@R[ids,ankle])
        # Keep the positional init continuously blended at both episode edges.
        amt=.88*weight[ids,side]*np.clip((np.linalg.norm(end-joints[ids,ankle],axis=1)-.035)/.12,0,1)
        for bone,matrix in zip((hip,knee,ankle),desired):
            old=local[ids,bone]
            delta=Rotation.from_matrix(old.transpose(0,2,1)@matrix).as_rotvec()
            local[ids,bone]=old@Rotation.from_rotvec(amt[:,None]*delta).as_matrix()
    return local


def stable_turns(p,local,shape,mount,t,phase,episodes):
    """Remove short pelvis flips in the observed turn frame about the support skate."""
    from .programme_world_motion import evaluate_fk,make_quat,quat_matrices
    from .programme_world_ik import unit
    initial=p.copy();rot=local.copy();j,R,boots,_=evaluate_fk(p,local,shape,mount)
    n=len(p);support=np.zeros((n,2));pivot=np.zeros((n,2,3))
    root_goal=local[:,0].copy()
    for e in episodes:
        a,b=e['range'];f=0 if e['support']=='left' else 1
        idx=np.flatnonzero((t>=a-.09)&(t<=b+.09)&np.isfinite(phase))
        if len(idx)<10:continue
        angle=phase[idx]
        axes=Rotation.from_rotvec(np.stack((0*angle,0*angle,angle),1)).as_matrix()
        body=axes.transpose(0,2,1)@local[idx,0]
        quats=make_quat(body)
        ref=axes@quat_matrices(unit(gaussian_filter1d(quats,4.0,axis=0,mode='nearest')))
        alpha=np.clip(np.minimum(t[idx]-a+.09,b+.09-t[idx])/.17,0,1)
        delta=Rotation.from_matrix(ref@local[idx,0].transpose(0,2,1)).as_rotvec()
        step=Rotation.from_rotvec(alpha[:,None]*delta).as_matrix()
        rot[idx,0]=step@local[idx,0];root_goal[idx]=rot[idx,0]
        sk=boots[idx,f,3:];low=sk[:,:,2].min(1,keepdims=True)
        stations=np.exp(-(sk[:,:,2]-low)/.025);stations/=stations.sum(1,keepdims=True)
        support_point=(stations[:,:,None]*sk).sum(1)
        theta=np.stack((np.ones(len(idx)),np.cos(angle),np.sin(angle)),1)
        # A spin can travel and the material point can circle under the boot.
        # Fit this observed slow drift and its fundamental orbit separately.
        h=gaussian_filter1d(theta[:,:,None]*theta[:,None,:],13,axis=0,mode='nearest')+.0002*np.eye(3)
        rhs=gaussian_filter1d(theta[:,:,None]*(support_point-support_point[:1])[:,None,:],13,axis=0,mode='nearest')
        coefficients=np.linalg.solve(h,rhs)
        bias=coefficients[:,0]+support_point[:1]
        orbit=(theta[:,1:,None]*coefficients[:,1:]).sum(1)
        orbit[:,:2]*=np.minimum(1.,.16/np.linalg.norm(orbit[:,:2],axis=1).clip(.001))[:,None]
        guide=bias+orbit
        guide[:,2]=np.clip(guide[:,2],-.048,.048)
        pivot[idx,f]=guide;support[idx,f]=alpha
        initial[idx]=support_point+np.einsum('nij,nj->ni',step,p[idx]-support_point)
    return initial,rot,root_goal,pivot,support


def flight_target(t,com,cam,events):
    """Fit one ballistic system COM to all camera rays in each constrained flight."""
    target=com.copy();weight=np.zeros(len(t));scale=cam.info['metres_per_scene_unit']
    for e in events:
        start=e['takeoff'][1];end=e['landing'][0]
        ix=np.flatnonzero((t>=start-.020)&(t<=end+.020))
        if len(ix)<5:continue
        x=t[ix]-(start+end)*.5
        gravity=np.stack((0*x,0*x,-.5*9.80665*x*x),1)
        view=cam.midpoint['centre'][ix]*scale
        ray=com[ix]-view;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        depth=ray[:,:,None]*ray[:,None,:]
        W=np.eye(3)-.90*depth
        X=np.concatenate((W,x[:,None,None]*W),axis=2)
        y=(W@(com[ix]-gravity)[:,:,None]).squeeze(-1)
        robust=np.ones(len(ix))
        for _ in range(4):
            q=np.linalg.lstsq((X*robust[:,None,None]).reshape(-1,6),(y*robust[:,None]).ravel(),rcond=None)[0]
            fitted=q[:3]+x[:,None]*q[3:]+gravity
            residual=np.linalg.norm((W@(fitted-com[ix])[:,:,None]).squeeze(-1),axis=1)
            robust=1/np.sqrt(np.maximum(1.,residual/.030))
        target[ix]=fitted;weight[ix]=np.clip(np.minimum(t[ix]-start+.03,end+.03-t[ix])/.035,0,1)
    return target,weight
