"""Refine airborne mass-centre and angular momentum while retaining source landmarks."""
import json

import numpy as np

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def fit(reg,out,path,events,names,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_quaternion,quaternion_to_matrix
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    notes=json.loads(events.read_text(encoding='utf8'))
    if notes['source_sha256']!=doc['source']['sha256'] or str(p['source_sha256'])!=doc['source']['sha256']:
        raise ValueError('Different source for flight dynamics')
    np.testing.assert_array_equal(pts,p['pts'])
    audit=json.loads((path.with_suffix('')/'audit.json').read_text(encoding='utf8'))
    if audit['parameter_sha256']!=_sha256(path):raise ValueError('Wrong transition estimates')
    report=[];quat=p['local_quaternion'].copy();root=p['pelvis_world_m'].copy()
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def cross(x,y):return torch.linalg.cross(x,y,dim=-1)
    def apply(rot,v):return (rot@v.unsqueeze(-1)).squeeze(-1)
    mass=T(p['mass_fraction'])[None,:,None];mass_ids=p['mass_ids']
    inertia=T(p['mass_inertia']);offset=T(p['mass_offsets'])
    controls=[3,6,9,12,13,14,16,17,18,19];parents=p['parents']
    levels=[[1,2,3],[4,5,6],[7,8,9],[10,11,12,13,14],[15,16,17],[18,19],[20,21]]
    for h in audit['flights']:
        if h['name'] not in names:continue
        transition=h['transition_fit'];brackets=transition['observed_source_brackets_s']
        off,on=[transition[k]['estimated_source_s'] for k in ('takeoff','landing')]
        ii=np.flatnonzero((fn.times>=brackets[0][0]-.13)&(fn.times<=brackets[1][1]+.13))
        if len(np.unique(cam.shot_ids[ii]))!=1:raise ValueError('Flight crosses camera cut')
        times=fn.times[ii];n=len(ii);dt=float(np.median(np.diff(times)))
        dense=(np.arange(2*n-1)*dt/2)+times[0];mid=np.arange(1,len(dense),2)
        clock=T(dense-dense.mean());mask=T(ease((dense-off)/.035)*ease((on-dense)/.035))
        air=(dense>=brackets[0][1])&(dense<=brackets[1][0])
        state=fn(times);base=fn(dense);j=state['joints'];r=state['rotations']
        origin=p['pelvis_world_m'][ii]
        rest=T(p['rest'][:22]);q0=T(p['local_quaternion'][ii,:22])
        qmap=np.zeros((len(controls),22));qmap[np.arange(len(controls)),controls]=1
        influence=T(qmap)
        source_scale=cam.info['metres_per_scene_unit']
        ray=state['com']-source_scale*cam.midpoint['centre'][ii];ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        ray=T(ray)
        nodes=np.concatenate((j,state['skates'].reshape(n,12,3)),1)
        uv,J=cam.with_jacobian(nodes/source_scale,ii);jac=T(J/source_scale)
        rowtime=T((np.clip(uv[:,:,1]/1079.-.5,-.5,.5)*cam.readout_times(ii)[:,None])[:,:,None])
        attach=np.array([15 if b<25 else 20 if b<40 else 21 for b in range(22,55)])
        ends=T((r[:,attach].transpose(0,1,3,2)@(j[:,22:]-j[:,attach])[...,None])[...,0])
        scale=T(ease(np.minimum(times-times[0],times[-1]-times)/.10))[:,None]
        coeff=torch.nn.Parameter(T(np.zeros((n,len(controls),3))))
        translation=torch.nn.Parameter(T(np.zeros((n,2))))
        opt=torch.optim.Adam([coeff,translation],lr=.032)
        # Evaluate the same normalized Hermite quaternion and its analytic
        # derivative at the exposure and halfway between consecutive exposures.
        rest_shift=T(base['joints'][:,0]-base['joints'][0,0]);jref=T(j-j[:,0,None])
        z=T([0.,0.,1.])
        def evaluate():
            rotvec=torch.einsum('nci,cb->nbi',.20*torch.tanh(coeff)*scale[:,None],influence)
            qd=axis_angle_to_quaternion(rotvec);v=q0[:,:,:3];w=q0[:,:,3:]
            q=torch.cat((w*qd[:,:,1:]+qd[:,:,:1]*v+cross(v,qd[:,:,1:]),
                         w*qd[:,:,:1]-(v*qd[:,:,1:]).sum(2,keepdim=True)),2)
            dq=torch.gradient(q,spacing=(dt,),dim=(0,))[0]
            dq=dq-q*(q*dq).sum(2,keepdim=True)
            qm=.5*(q[:-1]+q[1:])+dt*.125*(dq[:-1]-dq[1:])
            vm=1.5*(q[1:]-q[:-1])/dt-.25*(dq[:-1]+dq[1:])
            def expand(v,m):
                return torch.cat((torch.stack((v[:-1],m),1).flatten(0,1),v[-1:]))
            full=expand(q,qm);norm=full.norm(dim=2,keepdim=True);full=full/norm
            der=expand(dq,vm);der=(der-full*(full*der).sum(2,keepdim=True))/norm
            omega=2*(full[:,:,3:]*der[:,:,:3]-der[:,:,3:]*full[:,:,:3]+cross(full[:,:,:3],der[:,:,:3]))
            rot=quaternion_to_matrix(full[:,:,[3,0,1,2]])
            loc=[None]*22;ori=loc.copy();vel=loc.copy();spin=loc.copy()
            loc[0]=torch.zeros_like(omega[:,0]);vel[0]=loc[0];ori[0]=rot[:,0];spin[0]=omega[:,0]
            for level in levels:
                parent=parents[level]
                pr=torch.stack([ori[b] for b in parent],1);pw=torch.stack([spin[b] for b in parent],1)
                lever=apply(pr,rest[level]-rest[parent])
                positions=torch.stack([loc[b] for b in parent],1)+lever
                velocities=torch.stack([vel[b] for b in parent],1)+cross(pw,lever)
                rotations=pr@rot[:,level];spins=pw+apply(pr,omega[:,level])
                for k,b in enumerate(level):
                    loc[b]=positions[:,k];ori[b]=rotations[:,k];vel[b]=velocities[:,k];spin[b]=spins[:,k]
            points=torch.stack(loc,1);rotations=torch.stack(ori,1)
            orient=rotations[:,mass_ids];angular=torch.stack(spin,1)[:,mass_ids]
            arm=apply(orient,offset);centre=points[:,mass_ids]+arm
            speed=torch.stack(vel,1)[:,mass_ids]+cross(angular,arm)
            cm=(mass*centre).sum(1)
            intrinsic=apply(orient@inertia@orient.transpose(-1,-2),angular)
            moment=(mass*(cross(centre-cm[:,None],speed-(mass*speed).sum(1,keepdim=True))+intrinsic)).sum(1)
            tr=torch.tanh(translation)*scale;delta=.075*tr[:,:1]*ray+.003*tr[:,1:]*z
            dvel=torch.gradient(delta,spacing=(dt,),dim=(0,))[0]
            ctr=cm+rest_shift+expand(delta,.5*(delta[1:]+delta[:-1])+dt*.125*(dvel[:-1]-dvel[1:]))
            extra=points[::2,attach]+apply(rotations[::2,attach],ends)
            move=torch.cat((points[::2],extra),1)-jref
            move=torch.cat((move,torch.zeros_like(move[:,:12])),1)+delta[:,None]
            pix=apply(jac,move+torch.gradient(move,spacing=(dt,),dim=(0,))[0]*rowtime)
            return q,delta,ctr,moment,pix,rotvec
        for epoch in range(220):
            q,delta,com,H,pix,angles=evaluate()
            momentum=H[air];mean=momentum.mean(0)
            loss=((momentum-mean).square().sum(1)).mean()/.015**2
            if epoch==0:initial=mean.detach()
            loss+=.7*(mean-initial).square().sum()/.035**2
            # Fixed gravity, freely estimated intercept and horizontal/vertical
            # speed. Include both native and inter-exposure times in the flight.
            parabola=com+.5*9.80665*clock[:,None].square()*z
            X=torch.stack((torch.ones_like(clock),clock),1)
            coeffs=torch.linalg.solve(X.T@(X*mask[:,None]),X.T@(parabola*mask[:,None]))
            loss+=((parabola-X@coeffs).square().sum(1)*mask).sum()/mask.sum()/.013**2
            # The departure and arrival velocities change during contact. Tie
            # the flight chord to the sub-exposure transition estimates as well.
            def at(time):
                i=np.searchsorted(dense,time)-1;u=(time-dense[i])/(dense[i+1]-dense[i])
                return (1-u)*parabola[i]+u*parabola[i+1]
            u=T((dense-off)/(on-off))[:,None]
            chord=(1-u)*at(off)+u*at(on)
            loss+=((parabola-chord).square().sum(1)*mask).sum()/mask.sum()/.014**2
            mag=pix.norm(dim=2)
            loss+=2*(mag.square().mean()/1.7**2+torch.relu(mag.amax(1)-3.).square().mean())
            loss+=3*torch.relu(mag[:,55:].amax(1)-.95).square().mean()
            loss+=.17*(angles/.10).square().mean()+.45*(torch.diff(angles,n=2,dim=0)/.024).square().mean()
            loss+=.28*(torch.diff(delta,n=2,dim=0)/.0018).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if epoch in (105,158,192):opt.param_groups[0]['lr']*=.48
        q,delta,_,H,pix,_=evaluate()
        quat[np.ix_(ii,controls)]=q[:,controls].detach().cpu().numpy()
        root[ii]+=delta.detach().cpu().numpy()
        report.append(dict(jump=h['name'],range=[float(times[0]),float(times[-1])],
                           maximum_native_linearized_px=float(pix.norm(dim=2).max().detach().cpu())))
    if len(report)!=len(names):raise ValueError('Missing requested jump')
    quat[1:]*=np.cumprod(np.where((quat[1:]*quat[:-1]).sum(2)<0,-1.,1.),axis=0)[...,None]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=quat,pelvis_world_m=root,air_mass_reference_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_flight_mass_dynamics',reference=_sha256(path),events=_sha256(events),
        windows=report,path=str(dest),sha256=_sha256(dest))
    return dest
