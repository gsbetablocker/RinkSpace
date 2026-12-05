"""Conditional gliding and free-flight momentum factors in world metres and source seconds."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.spatial.transform import Rotation

from .programme_world_player import equipment
from .segment_mass_proxy import tetraVolumeProperties


def system_mass(shape,mount,relative=.02):
    gear=[tetraVolumeProperties(v) for v in equipment(mount)]
    shape['mass_ids']=np.r_[shape['mass_ids'],7,8]
    shape['mass_offsets']=np.vstack([shape['mass_offsets'],*[g[1] for g in gear]])
    shape['mass_inertia']=np.concatenate((shape['mass_inertia'],np.stack([g[2] for g in gear])))
    shape['mass_fraction']=np.r_[shape['mass_fraction'],relative,relative]/(1+2*relative)
    shape['relative_mass_per_skate']=np.array([relative,relative])


def glide(gear,p,times,events):
    blade=gear[:,:,3:]
    h=blade[:,:,:,2].min(2)
    tangent=blade[:,:,2]-blade[:,:,0];tangent/=np.linalg.norm(tangent,axis=2,keepdims=True).clip(1e-7)
    z=blade[:,:,:,2];at=np.exp(-(z-z.min(2,keepdims=True))/.016);at/=at.sum(2,keepdims=True)
    pos=(blade*at[:,:,:,None]).sum(2)
    v=gaussian_filter1d(pos,3.3,axis=0,order=1,mode='nearest')/.02
    root=gaussian_filter1d(p,3.,axis=0,order=1,mode='nearest')/.02
    speed=np.linalg.norm(v[:,:,:2],axis=2);root_speed=np.linalg.norm(root[:,:2],axis=1)
    yaw=np.unwrap(np.arctan2(tangent[:,:,1],tangent[:,:,0]),axis=0)
    yaw_rate=gaussian_filter1d(yaw,2.6,axis=0,order=1)/.02
    # Slow toe pivots, explicit rotations, flight, and the non-weightbearing foot
    # are excluded. The range left for lean and genuine sideways pushes is continuous.
    w=np.exp(-.5*(h/.079)**2)*np.clip((h[:,::-1]-h+.07)/.11,0,1)
    w*=np.exp(-.5*(v[:,:,2]/.52)**2-.5*(yaw_rate/2.8)**2-.5*(tangent[:,:,2]/.40)**2)
    w*=np.clip((speed-.7)/1.,0,1)*np.clip((root_speed-.9)/1.,0,1)[:,None]
    for e in events.get('rotations',[]):
        a,b=e['range'];w[(times>=a-.14)&(times<=b+.17)]=0
    for e in events.get('lower_body_crop',[]):
        a,b=e['range'];w[(times>=a)&(times<=b)]=0
    w=gaussian_filter1d(minimum_filter1d(w,size=5,axis=0),1.6,axis=0)
    return w,at,v


def orient_for_gliding(local,global_r,gear,w,vel):
    tangent=gear[:,:,5,:2]-gear[:,:,3,:2]
    yaw=np.arctan2(tangent[:,:,1],tangent[:,:,0]);target=np.arctan2(vel[:,:,1],vel[:,:,0])
    # A skater can glide backward. Choose the smallest change in blade axis
    # and preserve toe-to-heel identity throughout the source observation.
    turn=.5*np.arctan2(np.sin(2*(target-yaw)),np.cos(2*(target-yaw)))
    step=gaussian_filter1d(.64*w*turn,2.2,axis=0)
    r=Rotation.from_rotvec(np.stack((0*step,0*step,step),-1).reshape(-1,3)).as_matrix().reshape(*w.shape,3,3)
    local[:,[7,8]]=global_r[:,[4,5]].transpose(0,1,3,2)@r@global_r[:,[7,8]]
    return local


def glide_cost(blade,w,at,dt):
    import torch
    rail=blade[:,:,3:];point=(rail*at[:,:,:,None]).sum(2)
    v=(point[2:]-point[:-2])/(2*dt)
    direction=rail[1:-1,:,2,:2]-rail[1:-1,:,0,:2]
    direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(.01)
    lateral=direction[:,:,0]*v[:,:,1]-direction[:,:,1]*v[:,:,0]
    excess=torch.relu(lateral.abs()-.25)
    return 23*((excess.square()+.12).sqrt()-.12**.5).mul(w[1:-1]).sum()/w[1:-1].sum().clamp_min(1)


def momentum_cost(joints,R,ids,offsets,mass,inertia,intervals):
    from pytorch3d.transforms import matrix_to_axis_angle
    import torch
    total=joints.new_zeros(())
    for ix in intervals:
        rot=R[ix][:,ids];pos=joints[ix][:,ids]+(rot@offsets[:,:,None]).squeeze(-1)
        com=(pos*mass[None,:,None]).sum(1)
        pos=pos-com[:,None]
        vel=(pos[2:]-pos[:-2])/.04
        step=matrix_to_axis_angle(rot[1:]@rot[:-1].transpose(-1,-2))/.02
        omega=.5*(step[1:]+step[:-1]);middle=rot[1:-1]
        angular=((middle@inertia@middle.transpose(-1,-2))@omega[:,:,:,None]).squeeze(-1)
        H=((torch.cross(pos[1:-1],vel,dim=-1)+angular)*mass[None,:,None]).sum(1)
        centre=H.mean(0);amplitude=centre.detach().norm().clamp_min(.20)
        total+=315*((H-centre)/amplitude).square().sum(1).mean()
    return total


def spin_reference(cam,src,pose,phase,times,episodes):
    """Triangulate the free leg across adjacent views of a sustained rotating posture."""
    root=pose['joints'][:,0];n=len(root)
    goals=np.zeros((n,2,3,3));weights=np.zeros((n,2));grips=np.zeros((n,2))
    forms=np.zeros((n,2),int)
    scale=cam.info['metres_per_scene_unit'];points=src['whole'];feet=pose['skates']
    for e in episodes:
        a,b=e['range'];ix=np.flatnonzero((times>=a)&(times<=b)&np.isfinite(phase))
        if len(ix)<5:continue
        side=1 if e['support']=='left' else 0
        an=7+side;kn=4+side
        xyz=np.stack((pose['joints'][ix,kn],pose['joints'][ix,an],feet[ix,side,1]),1)
        obs=np.stack((points[ix,13+side],points[ix,15+side],points[ix,17+3*side:19+3*side].mean(1)),1)
        uv,J=cam.with_jacobian(xyz/scale,ix);J/=scale
        rotor=Rotation.from_rotvec(np.stack((np.zeros(len(ix)),np.zeros(len(ix)),phase[ix]),1)).as_matrix()
        design=J@rotor[:,None];relative=(rotor[:,None].transpose(0,1,3,2)@(xyz-root[ix,None])[:,:,:,None]).squeeze(-1)
        y=np.nan_to_num(obs[:,:,:2]-uv)+(design@relative[:,:,:,None]).squeeze(-1)
        rel=obs[:,:,:2]-points[ix,16-side,None,:2]
        span=np.linalg.norm(np.nan_to_num(rel),axis=2)/np.maximum(src['boxes'][ix,3:4]-src['boxes'][ix,1:2],70)
        w=np.nan_to_num(obs[:,:,2]).clip(0,1)*np.clip((span-.11)/.29,0,1)
        w*=((obs[:,:,0]>2)&(obs[:,:,0]<1917)&(obs[:,:,1]>2)&(obs[:,:,1]<1077))
        sigma=10. if e['form'] in ('catch','layback') else 13.
        prior=.002*(design**2).sum((2,3));robust=np.ones_like(w)
        for _ in range(4):
            h=np.einsum('nkij,nkil,nk->nkjl',design,design,w*robust)
            rhs=np.einsum('nkij,nki,nk->nkj',design,y,w*robust)
            h=gaussian_filter1d(h,sigma,axis=0,mode='nearest')+prior[:,:,None,None]*np.eye(3)
            rhs=gaussian_filter1d(rhs,sigma,axis=0,mode='nearest')+prior[:,:,None]*gaussian_filter1d(relative,sigma,axis=0,mode='nearest')
            fitted=np.linalg.solve(h,rhs[:,:,:,None]).squeeze(-1)
            err=np.linalg.norm((design@fitted[:,:,:,None]).squeeze(-1)-y,axis=2)
            robust=1/np.maximum(1.,err/13.)
        targets=(rotor[:,None]@fitted[:,:,:,None]).squeeze(-1)
        goals[ix,side]=targets
        blend=np.clip(np.minimum(times[ix]-a,b-times[ix])/.12,0,1)
        weights[ix,side]=blend;forms[ix,side]=1 if e['form']=='extended_camel' else 0
        if 'grasp' in e:grips[ix,side]=2 if e['grasp']=='both' else 1
    return goals,weights,grips,forms


def spin_cost(joints,gear,goals,weight,grasp,straight):
    import torch
    total=joints.new_zeros(())
    for side in (0,1):
        w=weight[:,side]
        if not w.any():continue
        limb=torch.stack([joints[:,4+side],joints[:,7+side],gear[:,side,1]],1)-joints[:,0,None]
        err=(limb-goals[:,side]).norm(dim=-1)
        total+=420*((err.square()+.017**2).sqrt()-.017).mean(1).mul(w).sum()/w.sum().clamp_min(1)
        s=straight[:,side]*w
        extended=(joints[:,7+side]-joints[:,1+side]).norm(dim=-1)
        lim=(joints[:,4+side]-joints[:,1+side]).norm(dim=-1)+(joints[:,7+side]-joints[:,4+side]).norm(dim=-1)
        total+=420*(torch.relu(.975*lim-extended)+torch.relu(limb[:,1,2].abs()-.16)).mul(s).sum()/s.sum().clamp_min(1)
        held=grasp[:,side]>0
        if held.any():
            # Contact may occur with the boot or the forward part of the steel.
            palms=joints[:,[20,21]]+.55*(joints[:,[25,40]]-joints[:,[20,21]])
            contact=torch.cdist(palms,gear[:,side]).amin(2)
            hand=torch.where(grasp[:,side]>1,contact.mean(1),contact.amin(1))
            total+=540*(torch.relu(hand-.045)*held*w).sum()/(held*w).sum().clamp_min(1)
    return total
