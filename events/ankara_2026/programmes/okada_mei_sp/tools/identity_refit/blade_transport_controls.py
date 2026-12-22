"""Multi-rate rigid blade controls in the rink and the skater's turning frame."""
import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from visual_body_controls import T, rotate, matrix
from joint_source_objective import qexp
from blade_motion_refit import four, evaluate


def orthogonal(a):
    u,_,v=np.linalg.svd(a)
    u[...,:,-1]*=np.linalg.det(u@v)[...,None]
    return u@v


class BladeControls(torch.nn.Module):
    def __init__(self,clock,full,origin,rot,mid,joints,support):
        super().__init__()
        hip=joints[:,2]-joints[:,1]
        yaw=savgol_filter(np.unwrap(np.arctan2(hip[:,1],hip[:,0])),23,2)
        phase=Rotation.from_rotvec(yaw[:,None]*[0,0,1.]).as_matrix()
        rate=np.abs(np.gradient(yaw,clock))
        fast=gaussian_filter1d(np.clip((rate-3.)/6.,0,1),1.7)
        lift=gaussian_filter1d((~support).astype(float),2.5,axis=0)*fast[:,None]
        self.fast=T(fast[:,None]);self.lift=T(lift);self.phase=T(phase[:,None])
        pivot=gaussian_filter1d(joints[:,0],5.,axis=0,mode='nearest')
        self.pivot=T(pivot[:,None]);self.material=T(mid)
        centre=origin+np.einsum('nfij,fj->nfi',rot,mid)
        # Quadratic local motion retains velocity and curvature. Free rotating
        # feet are expressed about the moving pelvis before temporal averaging.
        relative=np.einsum('nji,nfj->nfi',phase,centre-pivot[:,None])
        slow=savgol_filter(centre,25,2,axis=0)
        rapid=pivot[:,None]+np.einsum('nij,nfj->nfi',phase,savgol_filter(relative,19,2,axis=0))
        self.centre=T((1-lift[...,None])*slow+lift[...,None]*rapid)
        local=phase[:,None].swapaxes(-1,-2)@rot
        fixed=orthogonal(gaussian_filter1d(rot,2.6,axis=0,mode='nearest'))
        spinning=phase[:,None]@orthogonal(gaussian_filter1d(local,2.8,axis=0,mode='nearest'))
        self.r=T(orthogonal(fixed*(1-fast[:,None,None,None])+spinning*fast[:,None,None,None]))
        self.base=T(joints[:,0])
        self.bases=[];self.knots=[]
        native=np.unique(full[4:-4])
        for step in (6,3,2):
            grid=clock[step:-step:step]
            knots=np.r_[[full[0]]*4,native[np.searchsorted(native,grid-1.e-7)],[full[-1]]*4]
            self.knots.append(knots);self.bases.append(four(knots,clock))
        self.centre_params=torch.nn.ParameterList();self.rot_params=torch.nn.ParameterList()
        for k in self.knots:
            self.centre_params.append(torch.nn.Parameter(T(np.zeros((len(k)-4,2,3)))))
            self.rot_params.append(torch.nn.Parameter(T(np.zeros((len(k)-4,2,3)))))
        self.root=torch.nn.Parameter(T(np.zeros((len(self.knots[0])-4,3))))
        self.position_scales=(.18,.06,.045);self.rotation_scales=(.8,.28,.18)
        self.observed_correction=0.
        self.full=full

    def forward(self):
        p=self.centre;r=self.r
        for j,(o,q,b,ps,rs) in enumerate(zip(self.centre_params,self.rot_params,self.bases,self.position_scales,self.rotation_scales)):
            weight=self.observed_correction if j==2 else 1.
            p=p+weight*ps*evaluate(o,b)
            r=r@matrix(qexp(weight*rs*evaluate(q,b)))
        return p-rotate(r,self.material),r,.16*evaluate(self.root,self.bases[0])

    def initialize_from(self,clock,origin,rotation,root_delta):
        def load(param,knots,data,scale):
            basis=BSpline.design_matrix(clock,knots,3)
            solution=spsolve((basis.T@basis).tocsc(),basis.T@data.reshape(len(clock),-1))
            with torch.no_grad():param.copy_(T(solution.reshape(tuple(param.shape))/scale))
        centre=origin+np.einsum('nfij,fj->nfi',rotation,self.material.cpu().numpy())
        relative=self.r.cpu().numpy().swapaxes(-1,-2)@rotation
        angles=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*origin.shape)
        load(self.centre_params[1],self.knots[1],centre-self.centre.cpu().numpy(),self.position_scales[1])
        load(self.rot_params[1],self.knots[1],angles,self.rotation_scales[1])
        load(self.root,self.knots[0],root_delta,.16)

    def regularity(self,shoe,r,root_delta,support):
        p=shoe[:,:,[3,4,5]]
        local=rotate(self.phase.transpose(-1,-2)[:,:,None],p-self.pivot[:,:,None])
        w=self.lift[2:-2,:,None,None]
        support=support[1:-1,:,None,None]
        # Acceleration can be sustained through the arc of a turn. A rapid
        # repeated change in that acceleration is much more costly.
        def rough(q,acc_band,jerk_band):
            a=q.diff(n=2,dim=0);j=a.diff(dim=0)
            return (a[1:-1]/acc_band).square()+.95*(j[1:]/jerk_band).square()
        world=rough(p,.0048-.0023*support,.0010-.0005*support)
        rotating=rough(local,.0060,.0011)
        # Retain a world-frame cost through every fast turn; a pelvis angle
        # fluctuation cannot exempt either end of the free blade from continuity.
        shape=((1-.80*w)*world+.75*w*rotating).mean()
        fourth=p.diff(n=4,dim=0)
        shape+=.42*(fourth/(.00065+.0012*w)).square().mean()
        for gap,scale in ((3,.016),(5,.045)):
            def at_stride(v):
                return v[3*gap:]-3*v[2*gap:-gap]+3*v[gap:-2*gap]-v[:-3*gap]
            spin=self.lift[gap:-2*gap,:,None,None]
            shape+=.5*((1-.8*spin)*(at_stride(p)/scale).square()+.75*spin*(at_stride(local)/scale).square()).mean()
        # All orientations remain full SO(3), including support-foot pivots.
        turn=r[1:]@r[:-1].transpose(-1,-2)
        angular=(turn.diff(dim=0)/.035).square().mean()+.9*(turn.diff(n=2,dim=0)/.010).square().mean()
        root=self.base+root_delta
        aim=(root.diff(n=2,dim=0)/.004).square().mean()+(root.diff(n=3,dim=0)/.0012).square().mean()
        return shape,angular,aim

    def save_root(self):
        k=self.full;g=(k[1:-3]+k[2:-2]+k[3:-1])/3
        delta=BSpline(self.knots[0],self.root.detach().cpu().numpy()*.16,3)
        return spsolve(BSpline.design_matrix(g,k,3).tocsc(),delta(g))


def airborne_momentum(model,trajectory,clock,windows,rest_j,reference_frames):
    """Centroidal momentum of the realized two-link IK, torso, arms and both skates."""
    from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve
    from blade_motion_refit import unit
    groups=[np.r_[ix[0]-1,ix,ix[-1]+1] for ix,_,_ in windows]
    native=np.concatenate(groups)
    base=evaluate_curve(trajectory.curve,clock[native])['rotations']
    ghip=T(base[:,:1]@base[:,1:3]);gknee=ghip@T(base[:,3:5])
    th=rotate(ghip,T(trajectory.bones[1]*trajectory.ratio));sh=rotate(gknee,T(trajectory.bones[2]*trajectory.ratio))
    attachment=T(model.ref.continuous_skate_mount.mount).transpose(-1,-2)
    proxy=model.mass;offset=T(proxy.offsets);mass=T(proxy.mass);inertia=T(proxy.inertia)
    toe=T(np.einsum('nfji,nfj->nfi',reference_frames[native,7:9],rest_j[native,10:12]-rest_j[native,7:9]))
    toe_frame=T(reference_frames[native,7:9].swapaxes(-1,-2)@reference_frames[native,10:12])
    eye=torch.eye(3,device='cuda')
    def swing(a,b):
        a,b=unit(a),unit(b);u,v,w=torch.linalg.cross(a,b).unbind(-1);z=torch.zeros_like(u)
        k=torch.stack([z,-w,v,w,z,-u,-v,u,z],-1).reshape(*a.shape[:-1],3,3)
        return eye+k+k@k/(1+(a*b).sum(-1))[...,None,None].clamp_min(1.e-6)
    def compute(joint,rot,o,r):
        j=joint[native].clone();rr=rot[native].clone()
        hip_turn=swing(th,j[:,4:6]-j[:,1:3])
        ankle=r[native]@attachment
        rr[:,1:3]=hip_turn@ghip
        rr[:,4:6]=swing(rotate(hip_turn,sh),j[:,7:9]-j[:,4:6])@hip_turn@gknee
        rr[:,7:9]=ankle;rr[:,10:12]=ankle@toe_frame
        j[:,10:12]=j[:,7:9]+rotate(ankle,toe)
        frames=torch.cat([rr[:,proxy.ids],r[native]],1)
        centres=torch.cat([j[:,proxy.ids],o[native]],1)+rotate(frames,offset)
        com=(centres*mass[None,:,None]).sum(1)
        total=0;start=0
        for ix in groups:
            sl=slice(start,start+len(ix));start+=len(ix)
            pos=centres[sl];rotations=frames[sl];v=(pos[2:]-pos[:-2])/.04
            relative=rotations[2:]@rotations[:-2].transpose(-1,-2)
            vector=.5*torch.stack([relative[...,2,1]-relative[...,1,2],relative[...,0,2]-relative[...,2,0],
                                  relative[...,1,0]-relative[...,0,1]],-1)
            sine=vector.norm(dim=-1);cosine=(relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
            omega=vector*(torch.atan2(sine,cosine)/sine.clamp_min(1.e-7)/.04)[...,None]
            spin=rotate(rotations[1:-1]@inertia@rotations[1:-1].transpose(-1,-2),omega)
            momentum=((torch.linalg.cross(pos[1:-1]-com[sl][1:-1,None],v)+spin)*mass[None,:,None]).sum(1)
            mean=momentum.mean(0)
            total+=((momentum-mean)/mean.detach().norm().clamp_min(.08)).square().sum(1).mean()
        return total/len(groups)
    return compute
