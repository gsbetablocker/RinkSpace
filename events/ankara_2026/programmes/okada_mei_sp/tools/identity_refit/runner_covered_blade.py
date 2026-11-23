"""Predict withheld blades in original continuous clips using the visible body and upper boot."""
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_dilation
from runner_direction_fit import DirectionFit
from runner_cold_test import reserve
from runner_assembly_fit import T,array,quat,absolute_reference,curve_from_packet,export_geometry,mean_where,robust,mv
from runner_image_review import WORK,ROOT,OBS,PROGRAM,write,read_json,digest
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve,greville_times,_exp
from calibration.program_tracking.body_tracking.absolute_motion_state import evaluate_curve

def exterior_curve(base,origin,ranges,whole_root=True):
    knots=base.knots;clock=greville_times(knots)+origin
    P=base.position_controls.copy();R=base.rotation_controls.copy();chart=base.edge_reference_quaternion.copy()
    for a,b in ranges:
        ids=np.flatnonzero((knots[:-4]+origin<=b+.12)&(knots[4:]+origin>=a-.12))
        lo,hi=ids[0]-1,ids[-1]+1
        # Evaluate physical poses whose ENTIRE basis excludes the reserved controls.
        l=knots[lo]+origin-.002;r=knots[hi+4]+origin+.002
        tt=np.r_[l+np.arange(-4,1)*.02,r+np.arange(5)*.02]
        s=evaluate_curve(base,tt-origin);p=s['P'];rot=s['rotations']
        dt=r-l;u=np.clip((clock[ids]-l)/dt,0,1);w=u[:,None]
        v0=(p[4]-p[0])/.08;v1=(p[-1]-p[5])/.08
        P[ids]=(2*w**3-3*w*w+1)*p[4]+(-2*w**3+3*w*w)*p[5]+dt*((w**3-2*w*w+w)*v0+(w**3-w*w)*v1)
        z0=rot[4];z1=rot[5];relative=z0.transpose(0,2,1)@z1
        log=Rotation.from_matrix(relative).as_rotvec()
        rate=Rotation.from_matrix((rot[:4].transpose(0,1,3,2)@rot[1:5]).reshape(-1,3,3)).as_rotvec().reshape(4,-1,3).mean(0)/.02
        endrate=Rotation.from_matrix((rot[5:9].transpose(0,1,3,2)@rot[6:]).reshape(-1,3,3)).as_rotvec().reshape(4,-1,3).mean(0)/.02
        angle=np.linalg.norm(log[0]);axis=log[0]/max(angle,.0001)
        if whole_root and angle>.02:
            speed=.5*(rate[0]+relative[0]@endrate[0])@axis
            log[0]+=2*np.pi*round((speed*dt-angle)/(2*np.pi))*axis
        # Cubic interpolation of bounded exterior angular rates. Only whole-body rotation can
        # make extra full turns during this short interval.
        v=np.clip(rate*dt-log,-.65,.65);v1=np.clip(np.einsum('nij,nj->ni',relative,endrate)*dt-log,-.65,.65)
        spin=u[:,None,None]*log+(u*(1-u)**2)[:,None,None]*v+(u*u*(u-1))[:,None,None]*v1
        R[ids]=z0@_exp(spin)
        q=quat(R[lo:hi].transpose(0,1,3,2)@R[lo+1:hi+1]);chart[lo:hi]=q*np.where(q[...,-1:]<0,-1,1)
    return AbsoluteMotionCurve(knots,P,R,chart)

class Covered(DirectionFit):
    def __init__(self):
        super().__init__('cold');pts,ranges,held,guard=reserve()
        self.mode='covered_steel';self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        with np.load(WORK/'material_delivery/candidate.npz') as z:full=curve_from_packet(z)
        self.curve=exterior_curve(full,self.t[0],ranges);self.ref=absolute_reference(self.ref,self.curve)
        self.ref.binding.reference=self.ref;self.p=T(self.curve.position_controls);self.q=T(quat(self.curve.rotation_controls));self.chart=T(self.curve.edge_reference_quaternion)
        with torch.no_grad():self.delta.zero_()
        variable=np.zeros(len(self.p),bool);variable[np.unique(array(self.idx)[binary_dilation(guard,iterations=9)])]=True
        self.mask=self.mask*T(variable[:,None,None])
        self.exact_refresh()
        with np.load(OBS/'body_track_source.npz') as z:
            ix=z['model_joint_ids'].argsort(1);body=np.take_along_axis(z['uv'],ix[:,:,None],1);ok=np.take_along_axis(z['use'],ix,1)&np.isfinite(body).all(-1)
        self.target=T(np.nan_to_num(body));self.use=T(ok)
        with np.load(PROGRAM/'flip_feet_1121/rgb_cuffs.npz') as z:
            ankle=z['uv'];cuff=(z['score']>14)&np.isfinite(ankle).all(-1)
        self.cw=T(cuff);self.cuff=T(np.nan_to_num(ankle))
        with np.load(OBS/'shoe_occlusion_source.npz') as sh:
            contour=sh['region'];valid=sh['boundary_valid']&np.isfinite(contour).all(-1)&(sh['visible']&(sh['role']==1)&(sh['source_pair_overlap'][:,None]<.1))[:,:,None]
        # Limit any input shoe pixels to the immediate cuff zone. No lower outsole, post or runner
        # matching, blade phase label, or foreground silhouette is restored inside the guard.
        pts2=np.zeros((self.n,2,8,2));use=np.zeros((self.n,2,8));foot=np.arange(2)
        for i,f in zip(*np.where(guard[:,None]&cuff)):
            uv=contour[i,f,valid[i,f]]
            if len(uv)<8:continue
            dist=np.linalg.norm(uv-ankle[i,f],axis=-1)
            near=uv[dist<min(np.percentile(dist,24),.25*np.linalg.norm(np.ptp(uv,axis=0)))]
            if not len(near):continue
            near=near[np.linspace(0,len(near)-1,min(8,len(near))).astype(int)]
            pts2[i,f,:len(near)]=near;use[i,f,:len(near)]=1
        self.collar_pts=T(pts2);self.collar_use=T(use)
        packet=self.ref.binding.packet();upper=packet['upper'];rim=upper[np.unique(packet['collar'])]
        self.collar_local=T(rim[::max(1,len(rim)//32)])
        self.doc['withheld_blade_prediction']=dict(method=digest(__file__),windows=ranges,guard_exposures=int(guard.sum()),retained_cuff_points=int(use.sum()),
            retained_body_keypoints=int(ok[guard].sum()),common='calibrated camera, shared body/boot size, exterior pose controls',initialization='smooth exterior motions only, no steel/material/stance labels in the withheld buffer')
    def loss(self,a,b):
        parts=super().loss(a,b);sl=slice(a,b);s=self.state(sl)
        # Weight the small observable gaps by their own denominator within each source-time batch.
        use=self.use[sl]*T(self.hidden[sl,None]);diff=s['uv']-self.target[sl]
        parts['visible_body_in_steel_gap']=mean_where(robust(diff,5).sum(-1),use)*3.2
        mat=s['org'][:,:,None]+mv(s['rr'][:,:,None],self.collar_local)
        uv=self.proj(mat.flatten(1,2),sl).reshape(*mat.shape[:-1],2)
        d=(uv[:,:,:,None]-self.collar_pts[sl,:,None]).square().sum(-1).amin(2)
        parts['visible_collar_in_steel_gap']=mean_where(18*(torch.sqrt(1+d/9)-1),self.collar_use[sl])*1.5
        return parts
if __name__=='__main__':
    fit=Covered();fit.run(180);export_geometry(fit)
