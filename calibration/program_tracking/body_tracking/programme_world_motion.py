"""Source-time rigid SMPL-X and skate kinematics in the frozen rink frame."""
import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BPoly,CubicHermiteSpline,PPoly
from scipy.sparse import diags, eye, kron, coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from rinkspace.exposure_camera import MotionAxis

from .body_prior import SMPLX_MODEL
from .segment_mass_proxy import prepare_segment_mass_proxy
from .subframe_translation import SubframeTranslation


def quarter_translation_basis():
    """Cardinal source-quarter offsets with zero endpoint velocity and zero midpoint displacement."""
    from numpy.polynomial import Polynomial
    u=Polynomial([0.,1.])
    common=u**2*(1-u)**2*(u-.5)
    return tuple(common*(u-other)/(common(at)*(at-other)) for at,other in ((.25,.75),(.75,.25)))


def shaped_body(betas):
    with np.load(SMPLX_MODEL, allow_pickle=False) as data:
        vertices = data['v_template'] + np.einsum('vck,k->vc',data['shapedirs'][:,:,:10],betas)
        rest = data['J_regressor'] @ vertices
        parents = data['kintree_table'][0].astype(int)
        parents[0] = -1
        surface = SimpleNamespace(shaped=vertices,weights=data['weights'],body=SimpleNamespace(parents=parents))
        mass = prepare_segment_mass_proxy(surface)
    return dict(rest=rest, parents=parents, mass_ids=mass['native_joint_ids'],
                mass_offsets=mass['centres_rest']-rest[mass['native_joint_ids']],
                mass_fraction=mass['mass_fractions'], mass_inertia=mass['unit_mass_inertia_rest'])


def quat_matrices(q):
    return Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)


def align_quaternion_signs(q):
    """Use the nearest quaternion representative on each successive exposure."""
    q = q.copy()
    sign=np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.)
    q[1:]*=np.cumprod(sign,axis=0)[...,None]
    return q


def make_quat(rot):
    q=Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*rot.shape[:-2],4)
    return align_quaternion_signs(q)


def local_correction_spline(times, values, active):
    """Fit a twice differentiable correction with zero derivatives at fixed knots."""
    rate = np.gradient(values, times, axis=0, edge_order=2)
    rate[~active] = 0.
    acceleration = np.gradient(rate, times, axis=0, edge_order=2)
    acceleration[~active] = 0.
    dt = np.diff(times).reshape((-1,) + (1,)*(values.ndim-1))
    left, right = values[:-1], values[1:]
    vl, vr = rate[:-1], rate[1:]
    al, ar = acceleration[:-1], acceleration[1:]
    controls = np.stack((left, left+dt*vl/5, left+2*dt*vl/5+dt**2*al/20,
                         right-2*dt*vr/5+dt**2*ar/20, right-dt*vr/5, right))
    return BPoly(controls, times, extrapolate=False)


def transport_contact_signs(packet, previous_quaternion):
    """Transport additive fractional-exposure rotations to the edited quaternion sheet."""
    if 'contact_curve_pts' not in packet:
        return
    native = packet['pts']
    sample = packet['contact_curve_pts']
    index = np.searchsorted(native, sample).clip(1, len(native)-1)
    index -= sample-native[index-1] < native[index]-sample
    bones = packet['contact_curve_joints']
    dots = (packet['local_quaternion'][index[:, None], bones]*previous_quaternion[index[:, None], bones]).sum(2)
    sign = np.where(dots<0, -1., 1.)[:, :, None]
    for key in ('contact_curve_quat_delta','contact_curve_quat_rate'):
        packet[key] = packet[key]*sign


def with_local_quaternions(packet, rotations, **changes):
    edited = dict(packet, local_quaternion=align_quaternion_signs(rotations), **changes)
    transport_contact_signs(edited, packet['local_quaternion'])
    return edited


def evaluate_fk(pelvis, local, body, mount):
    rest,parents=body['rest'],body['parents']
    pos=np.empty((len(pelvis),len(rest),3)); matrices=np.empty_like(local)
    pos[:,0]=pelvis;matrices[:,0]=local[:,0]
    for i in range(1,len(rest)):
        parent=parents[i]
        pos[:,i]=pos[:,parent]+matrices[:,parent]@(rest[i]-rest[parent])
        matrices[:,i]=matrices[:,parent]@local[:,i]
    gear=pos[:,[7,8],None]+np.einsum('nfij,fkj->nfki',matrices[:,[7,8]],mount)
    idx=body['mass_ids']
    segments=pos[:,idx]+np.einsum('nsij,sj->nsi',matrices[:,idx],body['mass_offsets'])
    com=np.einsum('nsi,s->ni',segments,body['mass_fraction'])
    return pos,matrices,gear,com


class _ContactCurve:
    """A compact source-clock Hermite correction with unchanged end position and velocity."""
    def __init__(self,base,t,delta,rate,joints=None,acceleration=None,midpoint=None):
        if delta.shape!=rate.shape or delta.shape[0]!=len(t) or not np.isfinite(delta).all() or not np.isfinite(rate).all():
            raise ValueError('Invalid between-exposure contact controls')
        if np.max(abs(delta[[0,-1]]))>1e-8 or np.max(abs(rate[[0,-1]]))>1.e-8:
            raise ValueError('A local contact curve must join at zero displacement and velocity')
        self.base=base;self.joints=joints
        if acceleration is None:
            self.spline=CubicHermiteSpline(t,delta,rate)
        else:
            if acceleration.shape!=(len(t)-1,2,*delta.shape[1:]) or not np.isfinite(acceleration).all():
                raise ValueError('Invalid one-sided accelerations in local root correction')
            dt=np.diff(t).reshape((-1,)+(1,)*(delta.ndim-1))
            a,b=delta[:-1],delta[1:];v,w=rate[:-1],rate[1:]
            controls=np.stack((a,a+dt*v/5,a+2*dt*v/5+dt**2*acceleration[:,0]/20,
                               b-2*dt*w/5+dt**2*acceleration[:,1]/20,b-dt*w/5,b))
            if midpoint is not None:
                if midpoint.shape!=a.shape or not np.isfinite(midpoint).all():
                    raise ValueError('Invalid contact midpoint offsets')
                # Elevate the quintic exactly. The central sextic basis is
                # proportional to u³(1-u)³ and preserves both endpoint accelerations.
                weight=np.arange(1,6).reshape((5,)+(1,)*(controls.ndim-1))/6
                controls=np.concatenate((controls[:1],weight*controls[:-1]+(1-weight)*controls[1:],controls[-1:]))
                controls[3]+=(64/20)*midpoint
            self.spline=BPoly(controls,t)

    def __call__(self,seconds,nu=0):
        t=np.asarray(seconds);flat=t.reshape(-1)
        result=self.base(flat,nu)
        on=np.flatnonzero((flat>=self.spline.x[0])&(flat<=self.spline.x[-1]))
        if len(on):
            change=self.spline(flat[on],nu)
            if self.joints is None:result[on]+=change
            else:result[np.ix_(on,self.joints)]+=change
        return result.reshape(t.shape+result.shape[1:])


class _MassPlaneTranslation:
    """Translate the rigid chain so its horizontal mass follows the fitted ice-plane curve."""
    def __init__(self,reference,position,velocity):
        self.reference=reference
        self.plane=CubicHermiteSpline(reference.times,position,velocity)
        self.height=None
        p=reference.packet
        if 'mass_height_pts' in p:
            clock=p['mass_height_pts']
            if (clock.ndim!=1 or len(clock)<2 or not np.issubdtype(clock.dtype,np.integer)
                    or np.any(np.diff(clock)<=0) or clock[0]<p['pts'][0] or clock[-1]>p['pts'][-1]):
                raise ValueError('Invalid vertical mass clock')
            t=clock*float(p['time_base'][0])/p['time_base'][1]
            z=p['mass_height_position_m'];v=p['mass_height_velocity_m_s'];a=p['mass_height_acceleration_m_s2']
            if z.shape!=t.shape or v.shape!=t.shape or a.shape!=(len(t)-1,2) or not all(np.isfinite(x).all() for x in (z,v,a)):
                raise ValueError('Invalid vertical mass trajectory')
            dt=np.diff(t)
            control=np.stack((z[:-1],z[:-1]+dt*v[:-1]/5,z[:-1]+2*dt*v[:-1]/5+dt**2*a[:,0]/20,
                              z[1:]-2*dt*v[1:]/5+dt**2*a[:,1]/20,z[1:]-dt*v[1:]/5,z[1:]))
            self.height=BPoly(control,t,extrapolate=False)

    def __call__(self,seconds,nu=0):
        times=np.asarray(seconds,dtype=float)
        t=times.reshape(-1)
        value=self.reference.xyz(t,nu)
        if nu==0:
            measured=self.reference(t)['com']
        elif nu==1:
            measured=self.reference.com_position_velocity(t)[1]
        elif nu==2:
            measured=self.reference.com_acceleration(t)
        else:
            raise ValueError('The mass-constrained root supports position, velocity and acceleration')
        value[:,:2]+=self.plane(t,nu)-measured[:,:2]
        if self.height is not None:
            on=(t>=self.height.x[0])&(t<=self.height.x[-1])
            value[on,2]+=self.height(t[on],nu)-measured[on,2]
        return value.reshape(times.shape+(3,))


class _RootWithSubframes:
    def __init__(self, base, times, shifts):
        self.base = base
        self.height = getattr(base, "height", None)
        self.plane = getattr(base, "plane", None)
        self.correction = SubframeTranslation(times, shifts)

    def __call__(self, seconds, nu=0):
        return self.base(seconds, nu) + self.correction(seconds, nu)


def stance_quaternion_rate(q, adjustment):
    """An additive local angular velocity in body axes, radians per second.

    Use the occupied quaternion sheet, so a change of sign of the rotation
    lift changes the sign of its derivative too. Input is scalar-last.
    """
    omega=np.asarray(adjustment)
    if (omega.shape!=(len(q),6,3) or q.shape[1]<9 or not np.isfinite(omega).all()
            or np.any(omega[[0,-1]]!=0)):
        raise ValueError('Invalid lower-body tangent adjustment')
    bones=[1,2,4,5,7,8]
    xyz=q[:,bones,:3]
    w=q[:,bones,3:]
    dq=np.zeros_like(q)
    dq[:,bones,:3]=.5*(w*omega+np.cross(xyz,omega))
    dq[:,bones,3]=-.5*np.sum(xyz*omega,axis=-1)
    return dq


class ProgrammeMotion:
    """One continuously differentiable root and rotation per joint in physical seconds."""

    @classmethod
    def from_exposures(cls, camera, states):
        """Bind state-ordered body parameters to a layered camera registration.

        Supply motion_state_ns from camera.motion_axis().time_ns with the
        parameters. The source PTS stay on the camera. Each distinct action
        time has one state, even where multiple views coincide.
        """
        return cls(states, exposure_camera=camera)

    def __init__(self, packet, *, exposure_camera=None):
        if isinstance(packet,(str,Path)):
            with np.load(packet,allow_pickle=False) as archive:
                packet=dict(archive)
        self.packet=packet
        self.exposure_camera=exposure_camera
        if exposure_camera is None:
            if any(k in packet for k in ('motion_tick','delay_ms','motion_rate','motion_state_ns')):
                raise ValueError('Bind motion states with ProgrammeMotion.from_exposures')
            self.times=packet['pts']*float(packet['time_base'][0])/packet['time_base'][1]
        else:
            self.motion_axis=exposure_camera.motion_axis()
            ns=np.asarray(packet.get('motion_state_ns'))
            if ns.dtype!=np.int64 or not np.array_equal(ns,self.motion_axis.time_ns):
                raise ValueError('Expected motion_state_ns in unique motion order')
            if any(k=='pts' or k.endswith('_pts') for k in packet):
                raise ValueError('Source PTS belong on the camera, not on motion states')
            self.times=self.motion_axis.seconds
            if any(len(packet[k])!=len(ns) for k in ('local_quaternion','pelvis_world_m')):
                raise ValueError('Expected one body pose per motion state')
        if len(self.times)<3 or np.any(np.diff(self.times)<=0):
            raise ValueError('Invalid source times')
        q=packet['local_quaternion']
        q=q/np.linalg.norm(q,axis=-1,keepdims=True)
        if np.any((q[1:]*q[:-1]).sum(-1)<-1.e-6):
            raise ValueError('Unresolved quaternion sign flip')
        dq=np.gradient(q,self.times,axis=0,edge_order=2)
        dq-=q*(q*dq).sum(-1,keepdims=True)
        if 'stance_local_rate_rad_s' in packet:
            dq+=stance_quaternion_rate(q,packet['stance_local_rate_rad_s'])
        if 'quality_face_cut_pts' in packet:
            from .face_state import explicit_face
            cuts=np.asarray(packet['quality_face_cut_pts']); native=np.asarray(packet['pts'])
            ii=np.searchsorted(native,cuts)
            if (not explicit_face(packet) or cuts.ndim!=1 or cuts.dtype.kind not in 'iu' or np.any(np.diff(cuts)<=0)
                    or np.any(ii<1) or np.any(ii>=len(native)) or not np.array_equal(cuts,native[ii])):
                raise ValueError('Invalid native cut PTS for the explicit jaw')
            # Do not pull the adjacent same-shot Hermite intervals toward a different view.
            # The unobserved cut interval itself continuously bridges the two exposed poses.
            dq[np.r_[ii-1,ii],22]=0.
        p=packet['pelvis_world_m']
        v=np.gradient(p,self.times,axis=0,edge_order=2)
        if 'pelvis_velocity_offset_m_s' in packet:
            offset=packet['pelvis_velocity_offset_m_s']
            if offset.shape!=p.shape or not np.isfinite(offset).all():raise ValueError('Invalid root tangent corrections')
            v=v+offset
        if 'fixed_pose_from_pts' in packet:
            start=int(packet['fixed_pose_from_pts']);idx=np.searchsorted(packet['pts'],start)
            if (idx>=len(p) or packet['pts'][idx]!=start or
                    not np.allclose(p[idx:],p[idx],rtol=0,atol=1e-9) or
                    not np.allclose(q[idx:],q[idx],rtol=0,atol=1e-9)):
                raise ValueError('A filmed finishing hold must have one shared root and joint pose')
            dq[idx:]=0.;v[idx:]=0.
            if any(np.any(np.abs(packet[key][idx:])>1e-9) for key in
                   ('pelvis_midpoint_offset_m','pelvis_quarter_offset_m','mass_plane_velocity_m_s') if key in packet):
                raise ValueError('Between-exposure controls move the finishing hold')
            if 'mass_plane_position_m' in packet and not np.allclose(
                    packet['mass_plane_position_m'][idx:],packet['mass_plane_position_m'][idx],rtol=0,atol=1e-9):
                raise ValueError('The horizontal mass curve moves during the finishing hold')
            if any(key in packet and packet[key][-1]>start for key in ('contact_curve_pts','mass_height_pts')):
                raise ValueError('A local correction extends into the finishing hold')
        self.xyz=CubicHermiteSpline(self.times,p,v)
        if 'pelvis_midpoint_offset_m' in packet:
            mid=packet['pelvis_midpoint_offset_m'];dt=np.diff(self.times)[:,None]
            if mid.shape!=p[1:].shape or not np.isfinite(mid).all():raise ValueError('Invalid between-exposure translation')
            # 16 u² (1-u)² is one at mid-exposure and joins at zero position
            # and velocity. Store its coefficients on the same SI-time spline.
            c=np.concatenate(((16*mid/dt**4)[None],self.xyz.c.copy()))
            c[1]-=32*mid/dt**3;c[2]+=16*mid/dt**2
            self.xyz=PPoly(c,self.times)
        if 'pelvis_quarter_offset_m' in packet:
            quarters=np.asarray(packet['pelvis_quarter_offset_m'])
            if quarters.shape!=(len(p)-1,2,3) or not np.isfinite(quarters).all():
                raise ValueError('Invalid source-quarter root translations')
            dt=np.diff(self.times)
            c=np.pad(self.xyz.c,((7-len(self.xyz.c),0),(0,0),(0,0)))
            powers=np.arange(6,-1,-1)
            for side,poly in enumerate(quarter_translation_basis()):
                weights=poly.coef[::-1,None]/dt[None]**powers[:,None]
                c+=weights[:,:,None]*quarters[None,:,side]
            self.xyz=PPoly(c,self.times)
        self.rot=CubicHermiteSpline(self.times,q,dq)
        if 'contact_curve_pts' in packet or 'contact_curve_ns' in packet:
            layered = exposure_camera is not None
            if layered != ('contact_curve_ns' in packet) or layered and 'contact_curve_pts' in packet:
                raise ValueError('Contact interpolation requires the matching motion clock')
            native=np.asarray(packet['motion_state_ns' if layered else 'pts'])
            clock=np.asarray(packet['contact_curve_ns' if layered else 'contact_curve_pts'])
            bones=np.asarray(packet['contact_curve_joints'])
            if (clock.ndim!=1 or not np.issubdtype(clock.dtype,np.integer) or len(clock)<3 or
                    np.any(clock[1:]<=clock[:-1]) or
                    clock[0]<native[0] or clock[-1]>native[-1] or
                    bones.ndim!=1 or not np.issubdtype(bones.dtype,np.integer) or len(bones)==0 or
                    len(np.unique(bones))!=len(bones) or np.any((bones<0)|(bones>=q.shape[1]))):
                raise ValueError('Invalid contact curve clock or joint indices')
            native=native[(native>=clock[0])&(native<=clock[-1])]
            ix=np.searchsorted(clock,native)
            if np.any(ix>=len(clock)) or not np.array_equal(clock[ix],native):
                raise ValueError('Contact curve must retain every native exposure')
            sub=clock/1_000_000_000 if layered else clock*float(packet['time_base'][0])/packet['time_base'][1]
            for attr,prefix,shape,selected in [('rot','quat',(len(clock),len(bones),4),bones),('xyz','root',(len(clock),3),None)]:
                delta=packet['contact_curve_'+prefix+'_delta'];rate=packet['contact_curve_'+prefix+'_rate']
                if delta.shape!=shape or (len(ix) and np.max(abs(delta[ix]))>1.e-8):
                    raise ValueError('Native parameters must own every original exposure')
                accel=packet.get('contact_curve_root_acceleration') if attr=='xyz' else None
                mid=packet.get('contact_curve_root_midpoint') if attr=='xyz' else None
                if mid is not None and accel is None:raise ValueError('Contact midpoint requires endpoint accelerations')
                setattr(self,attr,_ContactCurve(getattr(self,attr),sub,delta,rate,selected,accel,mid))
        if 'stance_ik_curve_pts' in packet or 'stance_ik_curve_ns' in packet:
            layered=exposure_camera is not None
            if layered != ('stance_ik_curve_ns' in packet):
                raise ValueError('Stance interpolation requires the matching motion clock')
            native=np.asarray(packet['motion_state_ns' if layered else 'pts'])
            clock=np.asarray(packet['stance_ik_curve_ns' if layered else 'stance_ik_curve_pts'])
            bones=np.asarray(packet.get('stance_ik_curve_joints',[1,2,4,5,7,8]))
            if not any(np.array_equal(bones,expected) for expected in ([1,2,4,5,7,8],[0,1,2,4,5,7,8])):
                raise ValueError('Invalid stance interpolation joints')
            if (clock.ndim!=1 or not np.issubdtype(clock.dtype,np.integer) or len(clock)<3
                    or not np.all(np.diff(clock)>0) or clock[0]<native[0] or clock[-1]>native[-1]):
                raise ValueError('Invalid supported leg clock')
            native=native[(native>=clock[0])&(native<=clock[-1])]
            ii=np.searchsorted(clock,native)
            if np.any(ii>=len(clock)) or not np.array_equal(clock[ii],native):
                raise ValueError('Supported leg corrections must preserve the native clock')
            delta=packet['stance_ik_curve_delta'];rate=packet['stance_ik_curve_rate']
            if (delta.shape!=(len(clock),len(bones),4) or rate.shape!=delta.shape
                    or len(ii)==0 or np.max(abs(delta[ii]))>1.e-8 or not np.isfinite(delta).all() or not np.isfinite(rate).all()):
                raise ValueError('Invalid supported leg interpolation')
            if 'fixed_pose_from_pts' in packet:
                held=clock>=packet['fixed_pose_from_pts']
                if np.any(abs(delta[held])>1.e-9) or np.any(abs(rate[held])>1.e-9):
                    raise ValueError('The supported pose moves during a filmed finishing hold')
            times=clock/1_000_000_000 if layered else clock*float(packet['time_base'][0])/packet['time_base'][1]
            self.rot=_ContactCurve(self.rot,times,delta,rate,bones)
        if 'mass_plane_position_m' in packet or 'mass_plane_velocity_m_s' in packet:
            position=np.asarray(packet.get('mass_plane_position_m'))
            velocity=np.asarray(packet.get('mass_plane_velocity_m_s'))
            if (position.shape!=(len(self.times),2) or velocity.shape!=position.shape
                    or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                    or not np.isclose(np.sum(packet['mass_fraction']),1.,rtol=0,atol=1e-10)):
                raise ValueError('Invalid source-clock horizontal mass curve')
            self.xyz=_MassPlaneTranslation(copy(self),position,velocity)
        if "body_subframe_shift_m" in packet:
            shifts = packet["body_subframe_shift_m"]
            if "fixed_pose_from_pts" in packet:
                held = np.searchsorted(packet["pts"], packet["fixed_pose_from_pts"])
                if np.any(shifts[4*held:] != 0.):
                    raise ValueError("Subframe translation moves the filmed finishing hold")
            self.xyz = _RootWithSubframes(self.xyz, self.times, shifts)

    def at_source_pts(self, pts):
        """Evaluate one pose per visible layer of an exact playback timestamp."""
        if self.exposure_camera is None:
            raise ValueError('Expected a layered exposure camera')
        rows=self.exposure_camera.rows_at(pts)
        return self(self.times[self.motion_axis.row_to_state[rows]])

    def __call__(self, seconds):
        times=np.atleast_1d(np.asarray(seconds,float))
        if not np.isfinite(times).all() or np.any(times<self.times[0]-1e-9) or np.any(times>self.times[-1]+1e-9):
            raise ValueError('Time outside the fitted original programme')
        q=self.rot(times); norm=np.linalg.norm(q,axis=-1,keepdims=True)
        if np.any(norm<.4):
            raise ValueError('Singular rotation interval')
        j,r,skate,com=evaluate_fk(self.xyz(times),quat_matrices(q/norm),self.packet,self.packet['mount_local_m'])
        return dict(joints=j,rotations=r,skates=skate,com=com)

    def velocities(self,seconds):
        """Analytic SI velocities on the same normalized Hermite curves and rigid chains."""
        times=np.atleast_1d(np.asarray(seconds,float))
        state=self(times);j,R=state['joints'],state['rotations']
        q=self.rot(times);norm=np.linalg.norm(q,axis=-1,keepdims=True);q=q/norm
        dq=self.rot(times,1);dq=(dq-q*(q*dq).sum(-1,keepdims=True))/norm
        omega=2*(q[:,:,-1:]*dq[:,:,:3]-dq[:,:,-1:]*q[:,:,:3]+np.cross(q[:,:,:3],dq[:,:,:3]))
        velocity=np.empty_like(j);velocity[:,0]=self.xyz(times,1)
        for child,parent in enumerate(self.packet['parents'][1:],1):
            velocity[:,child]=velocity[:,parent]+np.cross(omega[:,parent],j[:,child]-j[:,parent])
            omega[:,child]=omega[:,parent]+(R[:,parent]@omega[:,child,:,None]).squeeze(-1)
        gear=state['skates'];delta=gear-j[:,[7,8],None]
        return state,velocity,omega,velocity[:,[7,8],None]+np.cross(omega[:,[7,8],None],delta)

    def com_acceleration(self,seconds):
        """World acceleration of the packet's mass model, with right limits at knots."""
        t=np.atleast_1d(np.asarray(seconds,float));state=self(t);r=state['rotations'];j=state['joints']
        raw=self.rot(t);v=self.rot(t,1);a=self.rot(t,2);norm=np.linalg.norm(raw,axis=-1,keepdims=True)
        q=raw/norm;dn=(q*v).sum(-1,keepdims=True);dq=(v-q*dn)/norm
        ddq=(a-q*((dq*v+q*a).sum(-1,keepdims=True))-2*dq*dn)/norm
        def angular(d):
            return 2*(q[:,:,-1:]*d[:,:,:3]-d[:,:,-1:]*q[:,:,:3]+np.cross(q[:,:,:3],d[:,:,:3]))
        omega=angular(dq);alpha=angular(ddq);acc=np.empty_like(j);acc[:,0]=self.xyz(t,2)
        for child,parent in enumerate(self.packet['parents'][1:],1):
            arm=j[:,child]-j[:,parent];w=omega[:,parent]
            acc[:,child]=acc[:,parent]+np.cross(alpha[:,parent],arm)+np.cross(w,np.cross(w,arm))
            spin=(r[:,parent]@omega[:,child,:,None]).squeeze(-1)
            alpha[:,child]=alpha[:,parent]+np.cross(w,spin)+(r[:,parent]@alpha[:,child,:,None]).squeeze(-1)
            omega[:,child]=w+spin
        ids=self.packet['mass_ids'];lever=(r[:,ids]@self.packet['mass_offsets'][:,:,None]).squeeze(-1)
        mass_acc=acc[:,ids]+np.cross(alpha[:,ids],lever)+np.cross(omega[:,ids],np.cross(omega[:,ids],lever))
        return np.einsum('nsi,s->ni',mass_acc,self.packet['mass_fraction'])

    def com_position_velocity(self,seconds):
        state,vel,omega,_=self.velocities(seconds)
        ids=self.packet['mass_ids'];lever=state['rotations'][:,ids]@self.packet['mass_offsets'][:,:,None]
        speed=np.einsum('nsi,s->ni',vel[:,ids]+np.cross(omega[:,ids],lever[:,:,:,0]),self.packet['mass_fraction'])
        return state['com'],speed

    def com_height_velocity(self,seconds):
        position,velocity=self.com_position_velocity(seconds)
        return position[:,2],velocity[:,2]


def world_root(p, rays, transverse_sigma, gear, com, times, events, foot_visible, *,
               floor_band=.045, baseline_depth=None, support=None,glide_state=None, knee_support=None,
               blades_off=None):
    """IRLS on the full native clock. Correct a single physical root across every cut.

    Image-plane motion and unobserved ray depth have separate residual scales.
    Ice/ballistics are added to the same least-squares system as image evidence.
    """
    # A layered camera can overlap the previous shot or leave a gap. The body
    # unknowns and constraints are already in unique motion-state order here.
    n=len(p)
    if isinstance(times,MotionAxis):
        times=times.seconds
        if len(times)!=n or n<3:
            raise ValueError('Expected one world root per distinct motion state')
        step=np.diff(times)
        left,right=step[:-1],step[1:]
        acceleration=diags([2/(left*(left+right)), -2/(left*right),
                            2/(right*(left+right))], [0,1,2],shape=(n-2,n),format='csr')
        motion_scale=5.
        glide_dt=step[:,None]
    else:
        dt=float(np.median(np.diff(times)))
        if dt<=0 or not np.allclose(np.diff(times),dt):
            raise ValueError('World translation fit requires uniform native exposures or a MotionAxis')
        acceleration=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
        motion_scale=dt*dt*5.
        glide_dt=dt
    u=rays/np.linalg.norm(rays,axis=1,keepdims=True)
    along=u[:,:,None]*u[:,None,:]
    sigma=np.maximum(np.asarray(transverse_sigma),.004)
    # Only a broad depth prior remains after pixel registration.
    blocks=(np.eye(3)-along)/sigma[:,None,None]+along/1.8
    row=3*np.arange(n)[:,None,None]+np.arange(3)[None,:,None]
    col=3*np.arange(n)[:,None,None]+np.arange(3)[None,None,:]
    ix=np.broadcast_to(row,blocks.shape);jx=np.broadcast_to(col,blocks.shape)
    design=coo_matrix((blocks.ravel(),(ix.ravel(),jx.ravel())),shape=(3*n,3*n)).tocsr()
    rhs=(blocks@p[:,:,None]).ravel()
    normal=design.T@design
    target=design.T@rhs
    # Penalise frame-to-frame acceleration, while allowing real jump/turn dynamics.
    motion=kron(acceleration,eye(3),format='csr')/motion_scale
    normal+=motion.T@motion
    if glide_state is not None:
        strength,at=glide_state
        station=(gear[:,:,3:]*at[:,:,:,None]).sum(2)-p[:,None]
        tangent=gear[:,:,5,:2]-gear[:,:,3,:2]
        tangent=tangent/np.linalg.norm(tangent,axis=2,keepdims=True).clip(.01)
        side=np.stack((-tangent[:,:,1],tangent[:,:,0],np.zeros_like(tangent[:,:,0])),2)
        unit=side[1:]+side[:-1]
        unit/=np.linalg.norm(unit,axis=2,keepdims=True).clip(.001)
        ww=np.minimum(strength[1:],strength[:-1])/(glide_dt*.42)
        frame,foot=np.where(ww>.1)
        row=np.broadcast_to(np.arange(len(frame))[:,None,None],(len(frame),2,3))
        col=3*np.stack([frame,frame+1],1)[:,:,None]+np.arange(3)
        vec=unit[frame,foot]*ww[frame,foot,None]
        slip=coo_matrix((np.stack([-vec,vec],1).ravel(),(row.ravel(),col.ravel())),shape=(len(frame),3*n)).tocsr()
        desired=-(vec*(station[frame+1,foot]-station[frame,foot])).sum(1)
        normal+=slip.T@slip;target+=slip.T@desired
    flight=np.zeros(n,bool)
    rows=[];cols=[];vals=[];targets=[]
    relative_com=com-p
    for event in events:
        a,b=event['takeoff'],event['landing']
        flight|=(times>=a[0]-.04)&(times<=b[1]+.04)
        start,end=np.searchsorted(times,[a[1],b[0]])
        if end-start<4:continue
        for i in range(start+1,end):
            t=(times[i]-times[start])/(times[end]-times[start])
            height=.5*9.80665*(times[i]-times[start])*(times[end]-times[i])
            correction=np.array([0,0,height])-relative_com[i]+(1-t)*relative_com[start]+t*relative_com[end]
            for axis in range(3):
                r=len(targets)
                rows.extend([r]*3);cols.extend([3*i+axis,3*start+axis,3*end+axis])
                vals.extend([1/.022,-(1-t)/.022,-t/.022]);targets.append(correction[axis]/.022)
    if targets:
        ballistic=coo_matrix((vals,(rows,cols)),shape=(len(targets),3*n)).tocsr()
        normal+=ballistic.T@ballistic;target+=ballistic.T@np.array(targets)
    bottom=gear[:,:,-3:,2].min((1,2))-p[:,2]
    if blades_off is not None:
        # A hand-supported inversion permits positive steel clearance without
        # applying the ballistic COM constraint of a free-flight interval.
        flight |= blades_off
    # Evidence for support is weaker on crops and on newly emerging feet.
    # Large positive heights are allowed between grounded anchors (e.g. lesser hops).
    strength=np.where(foot_visible,1.,.18)
    guess=p.copy()
    if baseline_depth is not None:guess[:,2]=baseline_depth
    z_idx=3*np.arange(n)+2
    for _ in range(6):
        gap=guess[:,2]+bottom
        weight=np.where(gap<0,1/.032,1/.075)*strength
        weight[flight & (gap>=-floor_band)]=0
        weight[flight & (gap< -floor_band)]=1/.055
        weight[(gap>floor_band)&~flight]*=np.minimum(1,.13/np.maximum(gap[(gap>floor_band)&~flight],1e-3))
        if support is not None:
            weight=np.maximum(weight,np.asarray(support)/.025)
        h=np.clip(gap,-floor_band,floor_band)-bottom
        diagonal=np.zeros(3*n);diagonal[z_idx]=weight**2
        y=target.copy();y[z_idx]+=weight**2*h
        if knee_support is not None:
            heights, confidence = knee_support
            relative = heights - p[:, 2, None]
            gap = guess[:, 2, None] + relative
            knee_target = np.clip(gap, -.02, .02) - relative
            precision = (confidence / .027) ** 2
            diagonal[z_idx] += precision.sum(axis=1)
            y[z_idx] += (precision * knee_target).sum(axis=1)
        guess=spsolve(normal+diags(diagonal,format='csr'),y).reshape(n,3)
    return guess


def read_events(path, source_sha256):
    events=json.loads(Path(path).read_text(encoding='utf8'))
    if events['source_sha256']!=source_sha256:
        raise ValueError('Flight brackets belong to a different source')
    return events['flights']
