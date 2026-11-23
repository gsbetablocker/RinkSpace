"""Evaluate a fitted rigid skate and its articulated leg at the requested source time."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline


def _turn(R,v):
    return (R@v[...,None])[...,0]


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-14)


def _swing(a,b):
    a,b=_unit(a),_unit(b)
    n=np.cross(a,b);angle=np.arctan2(np.linalg.norm(n,axis=-1),(a*b).sum(-1))
    return Rotation.from_rotvec((_unit(n)*angle[...,None]).reshape(-1,3)).as_matrix().reshape(*a.shape[:-1],3,3)


def _ease(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


class ContinuousSkateMount:
    def __init__(self,packet):
        p={key[4:]:packet[key] for key in packet if key.startswith('csk_')}
        self.bones=p['bones'];self.mount=p['mount'];self.anchor=p['anchor']
        self.ratio=float(p['ratio'])
        self.sec=p['seconds'];self.affected=p['affected']
        self.pole=CubicSpline(self.sec,p['pole'],bc_type='natural')
        self.xyz=[];self.rot=[]
        self.upper=[]
        self.pose=None
        self.leg_frames=None
        self.leg_weight=None
        self.axial_weight=None
        self.jump_curves=[]
        self.jump_absolute=[]
        self.exit_leg=[]
        self.anatomy=None
        self.arm_motion=None
        if 'arm_seconds' in p:
            self.set_arm_motion(p['arm_seconds'],p['arm_quaternion'],p['arm_quaternion_d1'])
        self.pelvis_offset=None
        if 'pelvis_seconds' in p:
            self.set_pelvis_offset(p['pelvis_seconds'],p['pelvis_offset_m'])
        if 'anatomy_controls' in p:
            self.set_anatomy(p['anatomy_controls'],p['anatomy_bones'])
        self.exit_joints=np.asarray(p.get('exit_joints',[1,4,7]),dtype=int)
        if 'exit_offsets' in p:
            for i,(a,b) in enumerate(zip(p['exit_offsets'][:-1],p['exit_offsets'][1:])):
                t=p['exit_seconds'][a:b]
                dq=p['exit_quat_d1'][i]
                self.exit_leg.append(CubicSpline(t,p['exit_quat'][a:b],bc_type=((1,dq[0]),(1,dq[1]))))
        if 'jump_offsets' in p:
            for window,(a,b) in enumerate(zip(p['jump_offsets'][:-1],p['jump_offsets'][1:])):
                times=p['jump_seconds'][a:b]
                self.jump_curves.append((
                    times[0],times[-1],
                    CubicSpline(times,p['jump_position_m'][a:b]/self.ratio,bc_type='clamped'),
                    CubicSpline(times,p['jump_delta_quat'][a:b],bc_type='clamped')))
                if 'jump_absolute_quat' in p:
                    v=p['jump_absolute_quat_d1'][window]
                    self.jump_absolute.append(CubicSpline(times,p['jump_absolute_quat'][a:b],
                                                          bc_type=((1,v[0]),(1,v[1]))))
        if 'leg_frame_quat' in p:
            self.leg_frames=CubicSpline(self.sec,p['leg_frame_quat'],bc_type='natural')
        if 'leg_fit_weight' in p:
            self.leg_weight=CubicSpline(self.sec,p['leg_fit_weight'],bc_type='natural')
            self.previous_pole=CubicSpline(self.sec,p['previous_pole'],bc_type='natural')
        if 'axial_weight' in p:
            self.axial_weight=CubicSpline(self.sec,p['axial_weight'],bc_type='natural')
        if 'pose_quat' in p:
            self.pose_ids=p['pose_ids']
            self.pose=CubicSpline(self.sec,p['pose_quat'],bc_type='natural')
        if 'upper_delta' in p:
            for j,k in enumerate(p['upper_ids']):
                self.upper.append((int(k),CubicSpline(p['upper_times'][:,j],p['upper_delta'][:,j],bc_type='natural')))
        for f in range(2):
            t=p['sample_times'][:,f]
            self.xyz.append(CubicSpline(t,p['origin'][:,f],bc_type='natural'))
            self.rot.append(RotationSpline(t,Rotation.from_matrix(p['rotation'][:,f])))

    def apply(self,t,state,legs):
        """Realize the image-fitted pose in the leg's reachable volume."""
        if len(t)>384:
            out=[]
            for start in range(0,len(t),384):
                sl=slice(start,start+384)
                out.append(self.apply(t[sl],{k:state[k][sl] for k in ('P','rotations')},legs))
            r=np.concatenate([s['rotations'] for s in out]);p=np.concatenate([s['P'] for s in out])
            return dict(P=p,Q=r[:,0],local_R=r[:,1:],rotations=r)
        t=np.asarray(t);R=state['rotations'].copy();P=state['P'].copy()
        if R.shape[1]>7:
            for joint,curve in self.upper:R[:,joint]=R[:,joint]@Rotation.from_rotvec(curve(t)).as_matrix()
            if self.pose is not None:
                q=self.pose(np.clip(t,self.sec[0],self.sec[-1]))
                R[:,self.pose_ids]=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(len(t),-1,3,3)
        root=R[:,:1];hip=P[:,None]*self.ratio+_turn(root,self.bones[0]*self.ratio)
        ghip=root@R[:,legs[:2]]
        knee=hip+_turn(ghip,self.bones[1]*self.ratio)
        gknee=ghip@R[:,legs[2:4]]
        ankle=knee+_turn(gknee,self.bones[2]*self.ratio)
        boot=gknee@R[:,legs[4:]]@self.mount
        origin=ankle-_turn(boot,self.anchor)
        weight=np.stack([np.interp(t,self.sec,self.affected[:,f]) for f in range(2)],axis=1)
        for f in (0,1):
            ii=np.flatnonzero(weight[:,f]>0)
            if not len(ii):continue
            w=weight[ii,f,None]
            origin[ii,f]+=w*(self.xyz[f](t[ii])-origin[ii,f])
            change=Rotation.from_matrix(boot[ii,f].swapaxes(-1,-2)@self.rot[f](t[ii]).as_matrix()).as_rotvec()
            boot[ii,f]=boot[ii,f]@Rotation.from_rotvec(w*change).as_matrix()
        target=origin+_turn(boot,self.anchor)
        thigh=np.linalg.norm(self.bones[1]*self.ratio,axis=-1)
        shank=np.linalg.norm(self.bones[2]*self.ratio,axis=-1)
        reach=thigh+shank
        leg=target-hip
        length=np.linalg.norm(leg,axis=-1)
        direction=np.where((length>1.e-10)[...,None],_unit(leg),_unit(ankle-hip))
        d=np.clip(length,abs(thigh-shank)+1.e-10,reach)
        leg=d[...,None]*direction
        oldthigh=_turn(ghip,self.bones[1]*self.ratio);oldshank=_turn(gknee,self.bones[2]*self.ratio)
        normal=_unit(oldthigh+oldshank);perp=oldthigh-normal*(oldthigh*normal).sum(-1,keepdims=True)
        observed=self.pole(np.clip(t,self.sec[0],self.sec[-1]))
        blend=None
        if self.leg_weight is not None:
            tau=np.clip(t,self.sec[0],self.sec[-1])
            blend=np.clip(self.leg_weight(tau),0,1)[...,None]
            observed=self.previous_pole(tau)*(1-blend)+observed*blend
        trustworthy=_ease(np.linalg.norm(perp,axis=-1)/.035)*(1-weight)
        pole=_unit(perp)*trustworthy[...,None]+observed*(1-trustworthy[...,None])
        pole=_unit(pole-direction*(pole*direction).sum(-1,keepdims=True))
        split=(thigh**2-shank**2+d*d)/(2*np.maximum(d,1.e-14))
        radius=np.sqrt(np.maximum(0,thigh**2-split**2))
        upper=split[...,None]*direction+radius[...,None]*pole
        top=_swing(oldthigh,upper)
        gh=top@ghip;gk=_swing(_turn(top,oldshank),leg-upper)@top@gknee
        if self.leg_frames is not None:
            # Axial orientation comes from the fitted pelvis-relative frames.
            # Swing onto the exact reachable knee and ankle at the query time.
            sample=self.leg_frames(np.clip(t,self.sec[0],self.sec[-1]))
            guide=root[:,None]@Rotation.from_quat(sample.reshape(-1,4)).as_matrix().reshape(len(t),2,2,3,3)
            fitted_h=_swing(_turn(guide[:,0],self.bones[1]*self.ratio),upper)@guide[:,0]
            fitted_k=_swing(_turn(guide[:,1],self.bones[2]*self.ratio),leg-upper)@guide[:,1]
            if blend is None:
                gh,gk=fitted_h,fitted_k
            else:
                def axial_blend(old,new,amount):
                    arc=Rotation.from_matrix((old.swapaxes(-1,-2)@new).reshape(-1,3,3)).as_rotvec()
                    correction=Rotation.from_rotvec((arc.reshape(len(t),2,3)*amount).reshape(-1,3)).as_matrix()
                    return old@correction.reshape(old.shape)
                axial=np.clip(self.axial_weight(tau),0,1)[...,None] if self.axial_weight is not None else None
                gh=axial_blend(gh,fitted_h,blend if axial is None else axial[:,0])
                gk=axial_blend(gk,fitted_k,blend if axial is None else axial[:,1])
        active=(weight>0)[...,None,None]
        R[:,legs[:2]]=np.where(active,root.swapaxes(-1,-2)@gh,R[:,legs[:2]])
        R[:,legs[2:4]]=np.where(active,gh.swapaxes(-1,-2)@gk,R[:,legs[2:4]])
        R[:,legs[4:]]=np.where(active,gk.swapaxes(-1,-2)@boot@self.mount.swapaxes(-1,-2),R[:,legs[4:]])
        for window,(start,end,position,orientation) in enumerate(self.jump_curves):
            use=(t>start)&(t<end)
            if np.any(use):
                absolute=bool(self.jump_absolute)
                q=(self.jump_absolute[window] if absolute else orientation)(t[use])
                if R.shape[1]==7:
                    q=q[:,[0,1,2,4,5,7,8]]
                change=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(R[use].shape)
                R[use]=change if absolute else R[use]@change
                P[use]+=position(t[use])
        for curve in self.exit_leg:
            use=np.flatnonzero((t>curve.x[0])&(t<curve.x[-1]))
            if len(use):
                # The compact FK contains pelvis, paired hips, knees and ankles.
                ids=np.searchsorted([0,1,2,4,5,7,8],self.exit_joints) if R.shape[1]==7 else self.exit_joints
                q=curve(t[use])
                R[use[:,None],ids]=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(len(use),len(ids),3,3)
        if self.anatomy is not None:
            self.apply_anatomy(t,R)
        if self.pelvis_offset is not None:
            self.apply_pelvis_offset(t,P,R,legs)
        if self.arm_motion is not None and R.shape[1]>7:
            curve=self.arm_motion
            use=np.flatnonzero((t>curve.x[0])&(t<curve.x[-1]))
            if len(use):
                ids=[13,14,16,17,18,19,20,21]
                R[use[:,None],ids]=Rotation.from_quat(curve(t[use]).reshape(-1,4)).as_matrix().reshape(len(use),len(ids),3,3)
        return dict(P=P,Q=R[:,0],local_R=R[:,1:],rotations=R)

    def set_arm_motion(self,seconds,quaternion,derivatives):
        self.arm_motion=CubicSpline(seconds,quaternion,bc_type=((1,derivatives[0]),(1,derivatives[1])))

    def set_pelvis_offset(self,seconds,offset_m):
        seconds=np.asarray(seconds);offset_m=np.asarray(offset_m)
        if offset_m.shape!=(len(seconds),3) or not np.all(offset_m[[0,-1]]==0.):
            raise ValueError('Pelvis displacement must begin and end at the unmodified pose')
        self.pelvis_offset=CubicSpline(seconds,offset_m,bc_type='clamped')

    def apply_pelvis_offset(self,t,P,R,legs):
        curve=self.pelvis_offset
        i=np.flatnonzero((t>curve.x[0])&(t<curve.x[-1]))
        if not len(i):return
        shift=curve(t[i])
        active=np.any(shift!=0.,axis=1);i=i[active];shift=shift[active]
        if not len(i):return
        root=R[i,0,None]
        top,knee,ankle=(R[i[:,None],j] for j in (legs[:2],legs[2:4],legs[4:]))
        thigh=root@top;shin=thigh@knee;foot=shin@ankle
        a=_turn(thigh,self.bones[1]*self.ratio);b=_turn(shin,self.bones[2]*self.ratio)
        direction=_unit(a+b-shift[:,None])
        l1=np.linalg.norm(a,axis=-1);l2=np.linalg.norm(b,axis=-1)
        d=np.clip(np.linalg.norm(a+b-shift[:,None],axis=-1),abs(l1-l2)+1.e-9,l1+l2-1.e-9)
        along=(d*d+l1*l1-l2*l2)/(2*d)
        # Parallel-transport the bend plane. The lower chain follows the old
        # ankle world position and the skate keeps its previous world attitude.
        old_dir=_unit(a+b);pole=a-old_dir*(old_dir*a).sum(-1,keepdims=True)
        if hasattr(self,'anatomy_bones'):
            hinge=_turn(thigh,self.anatomy_bones[:2,2])
            pole=np.where(np.linalg.norm(pole,axis=-1,keepdims=True)>1.e-9,pole,np.cross(hinge,old_dir))
        pole=_turn(_swing(old_dir,direction),_unit(pole))
        upper=direction*along[...,None]+pole*np.sqrt(np.maximum(l1*l1-along*along,0.))[...,None]
        thigh2=_swing(a,upper)@thigh;shin2=_swing(b,direction*d[...,None]-upper)@shin
        for j,rotation in zip((legs[:2],legs[2:4],legs[4:]),(root.swapaxes(-1,-2)@thigh2,
                     thigh2.swapaxes(-1,-2)@shin2,shin2.swapaxes(-1,-2)@foot)):
            R[i[:,None],j]=rotation
        P[i]+=shift/self.ratio

    def set_anatomy(self,values,bones):
        values=np.asarray(values);bones=np.asarray(bones)
        if values.shape!=(len(self.sec),49) or bones.shape!=(4,3,3) or not np.isfinite(bones).all():
            raise ValueError('Expected four fitted limb chains and seven trunk rotations on the source clock')
        slopes=np.gradient(values,self.sec,axis=0)
        # Unchanged intervals remain constant at rolling-shutter times.
        still=(values[1:]==values[:-1])
        slopes[:-1]=np.where(still,0.,slopes[:-1])
        slopes[1:]=np.where(still,0.,slopes[1:])
        self.anatomy=CubicHermiteSpline(self.sec,values,slopes)
        self.anatomy_bones=bones

    def apply_anatomy(self,t,R):
        controls=self.anatomy(np.clip(t,self.sec[0],self.sec[-1]))
        full=R.shape[1]>7
        def exp(v):
            return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
        core=[3,6,9,12,13,14,15]
        if full:
            R[:,core]=R[:,core]@exp(controls[:,28:].reshape(-1,len(core),3))
        chains=[(1,4,7),(2,5,8),(16,18,20),(17,19,21)] if full else [(1,3,5),(2,4,6)]
        for i,(top,mid,end) in enumerate(chains):
            u=controls[:,i*7:(i+1)*7]
            use=np.flatnonzero(u.any(1))
            if not len(use):continue
            u=u[use];h=R[use,top];k=R[use,mid];e=R[use,end];g=h@k
            b1,b2,hinge=self.anatomy_bones[i]
            axis=_unit(_turn(h,b1)+_turn(g,b2))
            swing=exp(u[:,:1]*axis+u[:,3:6])
            thigh=swing@h@exp(u[:,1:2]*_unit(b1))
            shin=swing@g@exp(u[:,6:7]*hinge)@exp(u[:,2:3]*_unit(b2))
            R[use,top]=thigh
            R[use,mid]=thigh.swapaxes(-1,-2)@shin
            R[use,end]=shin.swapaxes(-1,-2)@g@e

    def jump_position_derivative(self,t,order):
        t=np.atleast_1d(t)
        output=np.zeros((len(t),3))
        for start,end,position,_ in self.jump_curves:
            use=(t>start)&(t<end)
            output[use]=position(t[use],nu=order)
        if self.pelvis_offset is not None:
            curve=self.pelvis_offset
            use=(t>curve.x[0])&(t<curve.x[-1])
            output[use]+=curve(t[use],nu=order)/self.ratio
        return output
