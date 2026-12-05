"""Fit a moving skater through a filmed camera change on the original clock."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_crossed_stance import _filmed_sections
from .programme_film_articulation import facial_material,face_points
from .programme_held_pose import blend_rotation,ease,place_leg
from .programme_ice_brush import material_transport
from .programme_mass_height import synchronize_native_root
from .programme_motion_overlay import optical
from .programme_seed import log,write_packet
from .programme_source_knees import _leg_sections
from .programme_world_motion import evaluate_fk,make_quat,quat_matrices,with_local_quaternions
from .programme_world_player import equipment


def moving_landmark(cam,pts,clock,rows,key,old,cut):
    """Fit position, velocity and acceleration using both cameras and fitting exposures only."""
    use=[r for r in rows if key in r and r['role']=='fit' and abs(r['pts']*clock-cut)<=.102]
    ii=np.searchsorted(pts,[r['pts'] for r in use])
    np.testing.assert_array_equal(pts[ii],[r['pts'] for r in use])
    np.testing.assert_array_equal(cam.shot_ids[ii],[r['shot'] for r in use])
    names,counts=np.unique(cam.shot_ids[ii],return_counts=True)
    if len(names)!=2 or counts.min()<2:raise ValueError('Two observed views are required for '+key)
    dt=(pts[ii]*clock-cut)[:,None];pixel=np.array([r[key] for r in use])
    v0,x0=np.polyfit(dt[:,0],old[ii],1);scale=cam.info['metres_per_scene_unit']
    def residual(params):
        x,v,a=params.reshape(3,3);xyz=x+dt*v+.5*dt**2*a
        error=optical(xyz[:,None],cam.midpoint,ii,scale)[:,0]-pixel
        return np.r_[(error/5.).ravel(),(v-v0)/1.,a/12.]
    fitted=least_squares(residual,np.r_[x0,v0,[0.,0.,0.]])
    if not fitted.success:raise ValueError('Unresolved moving material '+key)
    return fitted.x.reshape(3,3)


def inputs(reg,path,reads):
    m,cam,doc,ix,edges,materials=_filmed_sections(reg,path,reads)
    p=m.packet;clock=float(p['time_base'][0])/p['time_base'][1]
    cuts=np.flatnonzero(cam.shot_ids[1:]!=cam.shot_ids[:-1])+1
    at=cuts[(cuts>=ix[0])&(cuts<=ix[-1])]
    if len(at)!=1:raise ValueError('Expected exactly one measured camera change')
    a,b=doc['range']
    rows=np.flatnonzero((m.times>=a-.19)&(m.times<=b+.20)&np.isin(cam.shot_ids,cam.shot_ids[ix]))
    t=m.times[rows];cut=m.times[at[0]]
    if np.any(np.diff(rows)!=1):raise ValueError('The skater must be followed continuously across the cut')
    state=m(t);face=face_points(state,p,facial_material(p))[:,0]
    values=dict(nose=face,left_shoulder=state['joints'][:,16],right_shoulder=state['joints'][:,17],
                left_collar=state['skates'][:,0,0],right_collar=state['skates'][:,1,0])
    fit3={}
    for name,old in values.items():
        source=doc['torso_landmarks'] if name in ('nose','left_shoulder','right_shoulder') else doc['collars']
        # The camera indexes the complete broadcast. Keep its native indices
        # even though the fitted segment is much shorter than the programme.
        full=np.zeros((len(m.times),3));full[rows]=old
        fit3[name]=moving_landmark(cam,p['pts'],clock,source,name,full,cut)
    return m,cam,doc,rows,t,cut,state,values,fit3,materials


def _skate_readings(file,reads,doc,p,cam):
    if file is None:return []
    extra=json.loads(file.read_text(encoding='utf8'))
    if (extra['source_sha256']!=doc['source_sha256'] or extra['previous_source_sha256']!=_sha256(reads)
            or extra['previous_source_file']!=reads.name):raise ValueError('Unbound steel and toe readings')
    np.testing.assert_array_equal(extra['time_base'],p['time_base'])
    rows=extra['rows'];ticks=[r['pts'] for r in rows];ii=np.searchsorted(p['pts'],ticks)
    np.testing.assert_array_equal(p['pts'][ii],ticks);np.testing.assert_array_equal(cam.shot_ids[ii],[r['shot'] for r in rows])
    return rows


def fit(reg,out,path,reads,version,*,witness_pose=None,skate_reads=None,fit_glide=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')
    m,cam,doc,rows,t,cut,state,before,fit3,materials=inputs(reg,path,reads)
    p=m.packet;scale=cam.info['metres_per_scene_unit'];n=len(t);dt=(t-cut)[:,None]
    shoe_rows=_skate_readings(skate_reads,reads,doc,p,cam)
    native=quat_matrices(m.rot(t));base=native.copy()
    j0,R0=state['joints'],state['rotations'];root=j0[:,0].copy()
    aim={k:x+dt*v+.5*dt**2*a for k,(x,v,a) in fit3.items()}
    fade=ease((t-t[0])/.20)*ease((t[-1]-t)/.22)
    cut_gain=np.exp(-.5*(dt[:,0]/.132)**2)*fade
    # Rear-foot roll is weakly observed while the two white boots overlap.
    # Smooth its world orientation before fitting the filmed cuff and toe.
    ankle_ori=R0[:,[7,8]].copy()
    q=Rotation.from_matrix(ankle_ori[:,0]).as_quat()
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
    smooth=gaussian_filter1d(q,2.6,axis=0,mode='nearest')
    ankle_ori[:,0]=blend_rotation(ankle_ori[:,0],Rotation.from_quat(smooth).as_matrix(),fade[:,None])
    ankle=j0[:,[7,8]].copy()
    for s,name in enumerate(('left_collar','right_collar')):
        target=aim[name]-ankle_ori[:,s]@p['mount_local_m'][s,0]
        ankle[:,s]+=cut_gain[:,None]*(target-ankle[:,s])
    hardware=equipment(p)
    from .programme_world_ik import basis,planted_leg
    old_floor=j0[:,[7,8],2]+np.einsum('nsj,svj->nsv',R0[:,[7,8],2],hardware[:,14:]).min(2)
    enter,leave=doc['occlusion_s']
    support=ease((t-enter+.02)/.04)*ease((leave+.04-t)/.06)
    right_floor=old_floor[:,1]+support*(.0006-old_floor[:,1])
    ankle[:,1,2]=right_floor-(ankle_ori[:,1,2]@hardware[1,14:].T).min(1)
    for s in (0,1):
        hip,knee,foot=1+s,4+s,7+s
        # The observed knee contour selects the direction of the thigh. The
        # anatomical hinge selects which way the knee folds around that pole.
        place_leg(p,root,base,s,ankle[:,s],ankle_ori[:,s],j0[:,knee])
        seed=evaluate_fk(root,base,p,p['mount_local_m'])[0]
        thigh,hinge,_=planted_leg(native,R0,j0,p['rest'],s,j0[:,foot]-ankle[:,s],preserve_target_height=True)
        first=p['rest'][knee]-p['rest'][hip];second=p['rest'][foot]-p['rest'][knee]
        leg=basis(seed[:,knee]-seed[:,hip],seed[:,foot]-seed[:,knee])
        neutral=basis(np.broadcast_to(first,(n,3)),hinge@second)
        upper=leg@neutral.transpose(0,2,1)
        straight=np.linalg.norm(np.cross(seed[:,knee]-seed[:,hip],seed[:,foot]-seed[:,knee]),axis=1)<.015
        upper[straight]=R0[straight,0]@thigh[straight]
        if shoe_rows and s==1:upper=R0[:,0]@thigh
        base[:,hip]=R0[:,0].transpose(0,2,1)@upper;base[:,knee]=hinge
        base[:,foot]=(upper@hinge).transpose(0,2,1)@ankle_ori[:,s]
        for k in (hip,knee,foot):base[:,k]=blend_rotation(native[:,k],base[:,k],fade[:,None])
    bones=[0,1,2,3,4,5,6,7,8,9,12,13,14,15]
    body_rest=T(p['rest']);parents=p['parents'];layers=[[0]]
    while sum(map(len,layers))<22:layers.append([k for k in range(1,22) if parents[k] in layers[-1]])
    links=[(child,[prev.index(parents[k]) for k in child],T(p['rest'][child]-p['rest'][parents[child]]))
           for prev,child in zip(layers,layers[1:])]
    order=np.argsort(sum(layers,[])).tolist();original=T(native);orientation=T(base[:,:22])
    position=T(root);initial=T(j0);world0=T(R0);target_mass=T(state['com'])
    mass=p['mass_ids'];fraction=T(p['mass_fraction'])[None,:,None];off=T(p['mass_offsets'])
    nose=T(np.einsum('nji,nj->ni',R0[:,15],before['nose']-j0[:,15]))
    eq=T(hardware);mount=T(p['mount_local_m']);body_camera=cam.midpoint
    sensor=T(body_camera['rotation'][rows]);eye=T(body_camera['centre'][rows]*scale)
    lens=T(np.stack([body_camera[k][rows] for k in ('fx','fy','cx','cy','k1','k2','p1','p2')],1))
    def project(xyz):
        v=(sensor[:,None]@(xyz-eye[:,None])[...,None]).squeeze(-1);x,y=(v[:,:,:2]/v[:,:,2:]).unbind(2)
        fx,fy,cx,cy,k1,k2,p1,p2=lens[:,None].unbind(2);r=x*x+y*y;rad=1+r*(k1+r*k2)
        return torch.stack((fx*(x*rad+2*p1*x*y+p2*(r+2*x*x))+cx,fy*(y*rad+p1*(r+2*y*y)+2*p2*x*y)+cy),2)
    materials_fn=[]
    for xyz,weight,dirs,_,_ in materials:
        keep=np.arange(0,len(xyz),3)
        sampled=(xyz[keep],weight[keep],dirs.reshape(486,-1,3)[:,keep].reshape(486,-1))
        drivers=[k for k in bones if k]
        materials_fn.append(material_transport(p,sampled,drivers,native,original,initial,world0,body_rest,T))
    contact=None
    if witness_pose is not None:
        from .body_prior import SMPLX_MODEL
        from .programme_world_motion import ProgrammeMotion
        witness=ProgrammeMotion(witness_pose)
        for key in ('pts','rest','betas','source_sha256','camera_sha256','mount_local_m'):
            np.testing.assert_array_equal(p[key],witness.packet[key])
        with np.load(witness_pose.with_suffix('')/'surface_interior.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(witness_pose):raise ValueError('Unbound cut-contact witnesses')
            keep=np.isin(z['frames'],rows)&(z['gap']<-.003)
            wi=z['frames'][keep]-rows[0];material=z['material'][keep]
            bary=T(z['barycentric'][keep]);normals=z['normal'][keep];joints=z['joint'][keep,1]
        if len(wi):
            with np.load(SMPLX_MODEL) as model:
                nv=len(model['weights']);ids=np.unique(material[material<nv])
                xyz=model['v_template'][ids]+model['shapedirs'][ids,:,:10]@p['betas']
                selected=(xyz,model['weights'][ids],model['posedirs'][ids].reshape(-1,486).T.copy())
            vi=np.where(material<nv,np.searchsorted(ids,material),len(ids)+material-nv)
            contact=material_transport(p,selected,drivers,native,original,initial,world0,body_rest,T)
            outward=T((witness(t[wi])['rotations'][np.arange(len(wi)),joints]@normals[...,None]).squeeze(-1))
    sections=[(T(c),T(b)) for c,b in _leg_sections(p)]
    marks={}
    for name,group in [('nose','torso_landmarks'),('left_shoulder','torso_landmarks'),('right_shoulder','torso_landmarks'),
                       ('left_collar','collars'),('right_collar','collars'),('left_toe','collars'),('right_toe','collars')]:
        rr=[r for r in [*doc[group],*shoe_rows] if r['role']=='fit' and name in r]
        if not rr:continue
        idx=np.searchsorted(p['pts'][rows],[r['pts'] for r in rr])
        np.testing.assert_array_equal(p['pts'][rows][idx],[r['pts'] for r in rr])
        marks[name]=(idx,T([r[name] for r in rr]))
    rails={}
    for side,name in enumerate(('left_rail','right_rail')):
        rr=[r for r in shoe_rows if r['role']=='fit' and name in r]
        if rr:
            ix=np.searchsorted(p['pts'][rows],[r['pts'] for r in rr])
            ab=T(np.asarray([r[name] for r in rr]).reshape(-1,2,2))
            rails[side]=(ix,ab[:,:1]+T(np.linspace(0.,1.,7))[None,:,None]*(ab[:,1:]-ab[:,:1]))
    bands=[r for r in doc['rows'] if r['role']=='fit'];bi=np.searchsorted(p['pts'][rows],[r['pts'] for r in bands])
    measured=T([r['sections'] for r in bands]);basis=np.exp(-.5*((np.arange(n)[:,None]-np.arange(-3,n+3)[None,:])/1.25)**2)
    basis=T(basis/basis.sum(1,keepdims=True));control=torch.nn.Parameter(T(np.zeros((basis.shape[1],len(bones),3))))
    mask=np.ones((len(bones),3));mask[[bones.index(4),bones.index(5)],1:]=.09
    mask[[bones.index(k) for k in (12,13,14,15)]]*=.65
    mask=T(mask);gain=T(fade);near=T(np.exp(-.5*(dt[:,0]/.085)**2))
    physical=T((t>=doc['occlusion_s'][0])&(t<=doc['occlusion_s'][1]))
    floor=T(right_floor);native_gear=T(state['skates']);id_b=torch.tensor(bones,device='cuda')
    left_loaded=T((1-ease((t-enter+.19)/.08))*ease((.018-old_floor[:,0])/.014))
    left_floor=T(old_floor[:,0])
    parameters=[control];best=float('inf');guide={k:T(v) for k,v in aim.items()}
    if fit_glide:
        if not shoe_rows:raise ValueError('A gliding mass fit needs measured steel or boot direction')
        # A compact world-space correction joins the existing physical mass
        # trajectory with zero displacement and velocity at both bounds.
        from scipy.interpolate import BPoly
        coeff=np.zeros((9,1,3));coeff[[3,4,5],0]=np.eye(3)
        curve=BPoly(coeff,[t[0],t[-1]])
        drift=T(curve(t));drift_acc=T(curve(t,2))
        plane=torch.nn.Parameter(T(np.zeros((3,2))));parameters.append(plane)
        old_acc=T(m.com_acceleration(t)[:,:2]);stance=T(support)
    optimizer=torch.optim.Adam(parameters,lr=.022)
    for it in range(360):
        edit=(basis@control.flatten(1)).reshape(n,len(bones),3)*mask*gain[:,None,None]
        loc=orientation.index_copy(1,id_b,orientation[:,bones]@axis_angle_to_matrix(edit))
        coord=[position[:,None]];world=[loc[:,:1]]
        for child,pr,delta in links:
            prev=world[-1][:,pr];coord.append(coord[-1][:,pr]+(prev@delta[...,None]).squeeze(-1));world.append(prev@loc[:,child])
        j=torch.cat(coord,1)[:,order];g=torch.cat(world,1)[:,order]
        com=((j[:,mass]+(g[:,mass]@off[...,None]).squeeze(-1))*fraction).sum(1)
        move=target_mass-com
        if fit_glide:
            xy=drift@plane
            move=move+torch.cat((xy,torch.zeros_like(xy[:,:1])),1)
        j=j+move[:,None]
        gear=j[:,[7,8],None]+(g[:,[7,8],None]@mount[...,None]).squeeze(-1)
        shell=j[:,[7,8],None]+(g[:,[7,8],None]@eq[...,None]).squeeze(-1)
        points=dict(nose=j[:,15]+(g[:,15]@nose[...,None]).squeeze(-1),left_shoulder=j[:,16],right_shoulder=j[:,17],
                    left_collar=gear[:,0,0],right_collar=gear[:,1,0],left_toe=gear[:,0,1],right_toe=gear[:,1,1])
        loss=edit.sum()*0
        for name,(idx,xy) in marks.items():
            pix=project(points[name][:,None])[:,0]
            err=(pix[idx]-xy).square().sum(1);sigma=7. if 'shoulder' in name or name=='left_toe' else 4.5
            loss+=2.1*(torch.sqrt(1+err/sigma**2)-1).mean()
            if name in guide:
                distance=(points[name]-guide[name]).square().sum(1)
                loss+=.85*(near*(torch.sqrt(1+distance/.042**2)-1)).sum()/near.sum()
        for side,(idx,observed) in rails.items():
            line=project(gear[:,side,3:])[idx];segments=line[:,1:]-line[:,:-1]
            diff=observed[:,:,None]-line[:,None,:-1]
            u=((diff*segments[:,None]).sum(3)/segments.square().sum(2)[:,None].clamp_min(.05)).clamp(0,1)
            error=(diff-u[...,None]*segments[:,None]).square().sum(3).amin(2)
            loss+=2.4*(torch.sqrt(1+error/4.**2)-1).mean()
        if shoe_rows:
            # Axial rotation of the thigh cannot be hidden by twisting the
            # lower leg back inside a stiff skate. The side view observes yaw.
            turn=loc[:,[7,8]];ankle_trace=turn.diagonal(dim1=2,dim2=3).sum(2)
            excursion=torch.acos(((ankle_trace-1)*.5).clamp(-.99999,.99999))
            loss+=2.8*(torch.relu(excursion-1.)/.20).square().mean()
        jp={k:j[:,k] for k in bones};rg={k:g[:,k] for k in bones};lr={k:loc[:,k] for k in bones if k}
        if contact is not None:
            solids=torch.cat((contact(jp,rg,lr),shell.flatten(1,2)),1)[wi[:,None],vi]
            point,face=solids[:,0],solids[:,1:]
            normal=torch.nn.functional.normalize(torch.cross(face[:,1]-face[:,0],face[:,2]-face[:,0],dim=1),dim=1)
            normal=normal*torch.sign((normal.detach()*outward).sum(1,keepdim=True))
            gap=((point-(bary[...,None]*face).sum(1))*normal).sum(1)
            miss=torch.relu(.003-gap)/.006
            loss+=4.*miss.square().mean()+.9*miss.amax().square()
        skin=torch.cat([f(jp,rg,lr) for f in materials_fn],1);screen=project(skin)[bi]
        dy=abs(screen[:,None,:,1]-measured[:,:,None,0])
        low=(screen[:,None,:,0]+1.9*dy).amin(2);high=(screen[:,None,:,0]-1.9*dy).amax(2)
        edge=torch.stack((low-measured[:,:,1],high-measured[:,:,2]),2)
        loss+=4.*(torch.sqrt(1+(edge/4.)**2)-1).mean()
        centres=[];ellipses=[]
        for (centre,shape),ids in zip(sections,([1,2],[4,5])):
            rot=g[:,ids,None];centres.append(j[:,ids,None]+(rot@centre[...,None]).squeeze(-1));ellipses.append(rot@shape)
        centres=torch.cat(centres,2);ellipses=torch.cat(ellipses,2)
        separation=centres[:,0,:,None]-centres[:,1,None];dist=separation.norm(dim=3).clamp_min(.001)
        direction=separation/dist[:,:,:,None]
        radial=[(shape.transpose(-1,-2)@direction[...,None]).squeeze(-1).norm(dim=3)
                for shape in (ellipses[:,0,:,None],ellipses[:,1,None])]
        intrusion=torch.relu(radial[0]+radial[1]+.003-dist)
        loss+=1.8*(intrusion/.009).square().mean()+.9*(intrusion.amax((1,2))/.011).square().mean()
        for side in (0,1):
            vec=shell[:,side,:,None]-centres[:,1-side,None]
            den=vec.norm(dim=3).clamp_min(.001);unit=vec/den[...,None]
            radius=(ellipses[:,1-side,None].transpose(-1,-2)@unit[...,None]).squeeze(-1).norm(dim=3)
            intersect=torch.relu(radius+.003-den)
            loss+=.8*(intersect.amax((1,2))/.008).square().mean()
        # Where the boot vanishes behind the front shin, enforce the filmed depth order.
        pix=project(torch.cat((shell[:,0,:14],j[:,[2,5,8]]),1))
        xyz=torch.cat((shell[:,0,:14],j[:,[2,5,8]]),1);depth=((xyz-eye[:,None])*sensor[:,None,2]).sum(2)
        for k,radius in ((14,.086),(15,.061)):
            axis=pix[:,k+1]-pix[:,k];d=pix[:,:14]-pix[:,k,None]
            u=((d*axis[:,None]).sum(2)/axis.square().sum(1)[:,None].clamp_min(1)).clamp(0,1)
            side_px=(d-axis[:,None]*u[...,None]).norm(dim=2)
            mid=depth[:,k,None]+u*(depth[:,k+1,None]-depth[:,k,None])
            overlay=torch.exp(-.5*(side_px.detach()/(lens[:,0,None]*radius/mid.detach().clamp_min(1)))**2)*physical[:,None]
            loss+=2.*(overlay*(torch.relu(mid+radius-depth[:,:14])/.022).square()).sum()/overlay.sum().clamp_min(1.)
        blade=shell[:,:,14:,2].amin(2)
        target_weight=.02+.98*stance if fit_glide else 1.
        loss+=2.5*(target_weight*((blade[:,1]-floor)/.0018).square()).mean()
        loss+=2.*(left_loaded*((blade[:,0]-left_floor)/.0024).square()).mean()
        loss+=1.8*(torch.relu(.0004-blade)/.0018).square().mean()
        if fit_glide:
            loss+=1.5*((blade.min(1).values-.0006)/.0025).square().mean()
            rail=shell[:,:,14:];weight=torch.softmax(-(rail[:,:,:,2]-blade[:,:,None])/.002,2)
            v=(weight[...,None]*torch.gradient(rail[:,:,:,:2],spacing=float(t[1]-t[0]),dim=0)[0]).sum(2)
            tangent=torch.nn.functional.normalize(gear[:,:,5,:2]-gear[:,:,3,:2],dim=2)
            slip=v[:,:,0]*tangent[:,:,1]-v[:,:,1]*tangent[:,:,0]
            grounded=torch.stack((left_loaded,stance),1)
            loss+=4.*(grounded*(torch.sqrt(1+(slip/.23)**2)-1)).sum()/grounded.sum().clamp_min(1)
            acc=drift_acc@plane
            loss+=.4*(acc/4.).square().mean()+.35*((old_acc+acc)/8.).square().mean()
            loss+=.45*(xy/.10).square().mean()
        knee_flex=torch.atan2(loc[:,[4,5],2,1],loc[:,[4,5],1,1])
        loss+=3.*(torch.relu(-knee_flex-.01)/.06).square().mean()
        change=gear-native_gear;loss+=.25*((1-gain[:,None,None,None])*change/.035).square().mean()
        smooth=torch.cat((j[:,[0,4,5,7,8,12,15]],gear[:,:,0],gear[:,:,1]),1)
        loss+=.9*(torch.diff(smooth,n=2,dim=0)/.008).square().mean()+.65*(torch.diff(smooth,n=3,dim=0)/.005).square().mean()
        relative=g[:-1,[7,8]].transpose(-1,-2)@g[1:,[7,8]]
        loss+=.6*((relative-torch.eye(3,device='cuda'))/.14).square().mean()+.8*(torch.diff(relative,dim=0)/.055).square().mean()
        if witness_pose is not None:
            thigh=g[:-1,[0,1,2,4,5]].transpose(-1,-2)@g[1:,[0,1,2,4,5]]
            loss+=1.1*(torch.diff(thigh,dim=0)/.035).square().mean()
            loss+=1.2*(torch.relu(thigh.sub(torch.eye(3,device='cuda')).square().sum((2,3)).clamp_min(1.e-9).sqrt()-.34)/.12).square().mean()
        loss+=.32*(edit/.47).square().mean()+.62*(torch.diff(edit,n=2,dim=0)/.05).square().mean()
        value=float(loss.detach())
        if value<best:
            best=value;save=loc.detach().cpu().numpy().copy()
            if fit_glide:mass_parameters=plane.detach().cpu().numpy().copy()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if it in (170,275,325):optimizer.param_groups[0]['lr']*=.46
    q=p['local_quaternion'].copy();q[np.ix_(rows[1:-1],bones)]=make_quat(save[1:-1,bones])
    update=with_local_quaternions(p,q,cut_pose_reads_sha256=_sha256(reads),cut_pose_parent_sha256=_sha256(path))
    if witness_pose is not None:update['cut_pose_witness_sha256']=_sha256(witness_pose)
    if skate_reads is not None:
        update['cut_skate_reads_sha256']=_sha256(skate_reads)
        update['cut_skate_reads_name']=skate_reads.name
    if fit_glide:
        for key,derivative in [('mass_plane_position_m',0),('mass_plane_velocity_m_s',1)]:
            update[key]=p[key].copy()
            update[key][rows]+=curve(t,derivative)@mass_parameters
    from .programme_horizontal_mass import _remove_subframe_controls
    update=_remove_subframe_controls(update,[(t[0],t[-1],[0,1,2,4,5,7,8])])
    synchronize_native_root(update);outside=(m.times<t[0]-.021)|(m.times>t[-1]+.021)
    for key in ('pelvis_world_m','pelvis_velocity_offset_m_s'):update[key][outside]=p[key][outside]
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_cut_pose',path=str(dest),parent_sha256=_sha256(path),reads_sha256=_sha256(reads),objective=best)
    return dest


def review(reg,path,reads,*,skate_reads=None):
    from .programme_crossed_stance import review_sections
    from .programme_motion_overlay import camera_nodes
    from .programme_world_player import dump
    m,cam,doc,rows,t,cut,_,_,_,_=inputs(reg,path,reads)
    p=m.packet;scale=cam.info['metres_per_scene_unit'];groups=camera_nodes(cam)
    auxiliary=skate_reads
    if 'cut_skate_reads_sha256' in p:
        auxiliary=reads.with_name(str(p['cut_skate_reads_name']))
        if _sha256(auxiliary)!=str(p['cut_skate_reads_sha256']):raise ValueError('Changed cut skate readings')
    if auxiliary is not None:doc['cut_skates']=_skate_readings(auxiliary,reads,doc,p,cam)
    sources={'collars':['left_collar','right_collar','left_toe'],
             'torso_landmarks':['nose','left_shoulder','right_shoulder']}
    measurements=[];face=facial_material(p)
    if auxiliary is not None:sources['cut_skates']=['right_toe','right_collar','left_rail','right_rail']
    for group,names in sources.items():
        for name in names:
            obs=[r for r in doc[group] if name in r];ix=np.searchsorted(p['pts'],[r['pts'] for r in obs])
            np.testing.assert_array_equal(p['pts'][ix],[r['pts'] for r in obs])
            np.testing.assert_array_equal(cam.shot_ids[ix],[r['shot'] for r in obs])
            samples=[];shutter=cam.readout_times(ix)
            for phase,c in zip((-.5,0,.5),groups):
                state=m(m.times[ix]+phase*shutter)
                if name=='nose':
                    pt=face_points(state,p,face)[:,:1]
                elif name.endswith('shoulder'):
                    pt=state['joints'][:,[16+int(name.startswith('right'))]]
                elif name.endswith('rail'):
                    pt=state['skates'][:,int(name.startswith('right')),3:]
                else:
                    pt=state['skates'][:,int(name.startswith('right')),[int(name.endswith('toe'))]]
                samples.append(optical(pt,c,ix,scale))
            a,mid,b=samples;uv=mid
            for _ in range(3):
                y=(2*uv[:,:,1:2]/1079-1).clip(-1,1)
                uv=mid+.5*y*(b-a)+.5*y*y*(a+b-2*mid)
            for actual,line in zip(uv,obs):
                if name.endswith('rail'):
                    a,b=np.asarray(line[name]).reshape(2,2);points=a+np.linspace(0,1,7)[:,None]*(b-a)
                    d=np.diff(actual,axis=0);diff=points[:,None]-actual[None,:-1]
                    u=((diff*d).sum(2)/np.maximum((d*d).sum(1),.05)).clip(0,1)
                    error=np.sqrt(((diff-u[:,:,None]*d)**2).sum(2).min(1).mean())
                else:error=np.linalg.norm(actual[0]-line[name])
                measurements.append(dict(pts=line['pts'],shot=line['shot'],role=line['role'],material=name,
                                         error_px=float(error)))
    region=(doc['range'][0],doc['range'][1]);clock=np.arange(round(region[0]*400),round(region[1]*400)+1)/400
    pose,velocity,omega,_=m.velocities(clock)
    ankle=pose['joints'][:,[7,8]]
    arm=np.einsum('nsij,svj->nsvi',pose['rotations'][:,[7,8]],equipment(p)[:,14:])
    height=ankle[:,:,2,None]+arm[:,:,:,2]
    spin={}
    for s,side in enumerate(('left','right')):
        foot=Rotation.from_matrix(pose['rotations'][:,7+s])
        speed=(foot[:-1].inv()*foot[1:]).magnitude()/np.diff(clock)
        spin[side]=dict(p95_rad_s=float(np.percentile(speed,95)),max_rad_s=float(speed.max()),
                        peak_source_s=float(clock[speed.argmax()]),minimum_runner_m=float(height[:,s].min()))
    shape=review_sections(reg,path,reads,filename=None)
    summary={}
    for name in {v['material'] for v in measurements}:
        err=[v['error_px'] for v in measurements if v['material']==name and v['role']=='check']
        if err:summary[name]=dict(n=len(err),median_px=float(np.median(err)),max_px=float(max(err)))
    report=dict(parameter_sha256=_sha256(path),source_sha256=doc['source_sha256'],camera_sha256=str(p['camera_sha256']),
                source_readings=reads.name,reads_sha256=_sha256(reads),previous_readings_sha256=doc['previous_source_sha256'],
                cut_source_s=float(cut),measurements=measurements,heldout=summary,shaft_sections=shape['rows'],boot_motion=spin)
    support=('left','right').index(doc['near_leg']);a,b=doc['occlusion_s'];use=(clock>=a)&(clock<=b)
    rail=height[use,support];contact=rail.argmin(1)
    velocity=velocity[use,7+support]+np.cross(omega[use,7+support],arm[use,support][np.arange(len(contact)),contact])
    axis=pose['skates'][use,support,5,:2]-pose['skates'][use,support,3,:2]
    axis/=np.linalg.norm(axis,axis=1,keepdims=True).clip(.001)
    slip=np.abs(velocity[:,0]*axis[:,1]-velocity[:,1]*axis[:,0])
    report['observed_support']=dict(side=doc['near_leg'],range_s=[a,b],samples=len(contact),sample_hz=400,
        min_max_steel_m=[float(rail.min()),float(rail.min(1).max())],
        lateral_speed_m_s={k:float(v) for k,v in zip(('median','p95','max'),np.percentile(slip,[50,95,100]))})
    if auxiliary is not None:report['skate_readings_sha256']=_sha256(auxiliary)
    folder=path.with_suffix('');folder.mkdir(exist_ok=True);dump(folder/'cut_pose_review.json',report)
    return report
