"""Evaluate a fitted rigid skate and its articulated leg at the requested source time."""
from hashlib import sha256
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.interpolate import CubicHermiteSpline
from scipy.interpolate import PPoly
from scipy.spatial.transform import Rotation, RotationSpline, Slerp
from .subframe_translation import SubframeTranslation


def bridge_relative_ankles(times, shots, relative, hidden, *, max_gap=None):
    """Transport anatomical ankle orientation between same-foot clear exposures."""
    guide = relative.copy()
    filled = np.zeros_like(hidden, dtype=bool)
    for shot in dict.fromkeys(shots):
        in_shot = shots == shot
        for foot in range(2):
            anchors = np.flatnonzero(in_shot & ~hidden[:, foot])
            if len(anchors) < 2:
                continue
            rows = np.flatnonzero(in_shot & hidden[:, foot])
            if max_gap is not None:
                right = np.searchsorted(anchors, rows)
                bracketed = (right > 0) & (right < len(anchors))
                rows, right = rows[bracketed], right[bracketed]
                span = times[anchors[right]] - times[anchors[right-1]]
                rows = rows[span <= max_gap]
            if len(rows):
                interpolation = Slerp(times[anchors], Rotation.from_matrix(relative[anchors, foot]))
                guide[rows, foot] = interpolation(np.clip(times[rows], times[anchors[0]], times[anchors[-1]])).as_matrix()
                filled[rows, foot] = True
    return guide, filled


def _turn(R,v):
    return (R@v[...,None])[...,0]


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-14)


def _swing(a,b):
    a,b=_unit(a),_unit(b)
    n=np.cross(a,b);length=np.linalg.norm(n,axis=-1);dot=(a*b).sum(-1)
    angle=np.arctan2(length,dot);axis=_unit(n)
    opposite=(length<1.e-14)&(dot<0.)
    if np.any(opposite):
        # Antiparallel vectors have no cross-product axis. Choose a stable
        # perpendicular half-turn; a zero axis would incorrectly return I.
        helper=np.eye(3)[np.argmin(abs(a),axis=-1)]
        axis=np.where(opposite[...,None],_unit(np.cross(a,helper)),axis)
    return Rotation.from_rotvec((axis*angle[...,None]).reshape(-1,3)).as_matrix().reshape(*a.shape[:-1],3,3)


def move_ankle_endpoints(R,legs,i,offset,bones_m,knee_hinges=None):
    """Original two-link solution with parallel transport of the anatomical knee plane."""
    root=R[i,0,None]
    top,knee,ankle=(R[i[:,None],j] for j in (legs[:2],legs[2:4],legs[4:]))
    thigh=root@top;shin=thigh@knee;foot=shin@ankle
    a=_turn(thigh,bones_m[1]);b=_turn(shin,bones_m[2])
    target = a+b+offset
    direction=_unit(target)
    l1=np.linalg.norm(a,axis=-1);l2=np.linalg.norm(b,axis=-1)
    d=np.clip(np.linalg.norm(target,axis=-1),abs(l1-l2)+1.e-9,l1+l2-1.e-9)
    along=(d*d+l1*l1-l2*l2)/(2*d)
    # Parallel-transport the bend plane. The lower chain follows the old
    # ankle world position and the skate keeps its previous world attitude.
    old_dir=_unit(a+b);pole=a-old_dir*(old_dir*a).sum(-1,keepdims=True)
    if knee_hinges is not None:
        hinge=_turn(thigh,knee_hinges)
        pole=np.where(np.linalg.norm(pole,axis=-1,keepdims=True)>1.e-9,pole,np.cross(hinge,old_dir))
    pole=_turn(_swing(old_dir,direction),_unit(pole))
    upper=direction*along[...,None]+pole*np.sqrt(np.maximum(l1*l1-along*along,0.))[...,None]
    thigh2=_swing(a,upper)@thigh;shin2=_swing(b,direction*d[...,None]-upper)@shin
    active = np.broadcast_to(np.any(offset != 0., axis=-1), d.shape)
    for j,rotation in zip((legs[:2],legs[2:4],legs[4:]),(root.swapaxes(-1,-2)@thigh2,
                 thigh2.swapaxes(-1,-2)@shin2,shin2.swapaxes(-1,-2)@foot)):
        R[i[:,None],j]=np.where(active[...,None,None], rotation, R[i[:,None],j])


def _ease(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def whole_body_sample_digest(times,angles,shift):
    h=sha256()
    for value in (times,angles,shift):h.update(np.ascontiguousarray(value,dtype=np.float64).tobytes())
    return h.hexdigest()


def whole_body_splines(times,angles,shift,coefficients=None,digest=None):
    if coefficients is not None and str(digest)==whole_body_sample_digest(times,angles,shift):
        c=np.asarray(coefficients)
        if c.shape!=(4,len(times)-1,23,3) or not np.isfinite(c).all():
            raise ValueError('Invalid natural whole-body spline coefficients')
        # The two native curves share one time partition. Keeping their actual
        # pieces avoids a global tridiagonal re-solve after a compact change.
        return PPoly(c[:,:,1:],times),PPoly(c[:,:,0],times)
    return CubicSpline(times,angles,bc_type='natural'),CubicSpline(times,shift,bc_type='natural')


def body_fit_rotation_branches(angles):
    """Mark joints whose adjacent corrections cross the rotation-vector branch."""
    return np.any(np.linalg.norm(np.diff(angles, axis=-3), axis=-1) > np.pi, axis=-2)


class _BranchContinuousBodyFit:
    def __init__(self, times, angles, selected, active=None):
        from .programme_world_motion import align_quaternion_signs

        self.x = times
        self.selected = selected
        selected_angles = angles[:, selected]
        quaternions = Rotation.from_rotvec(selected_angles.reshape(-1, 3)).as_quat().reshape(*selected_angles.shape[:-1], 4)
        quaternions = align_quaternion_signs(quaternions)
        if active is None:
            self.angles = CubicSpline(times, angles, bc_type="natural")
            self.quaternions = CubicSpline(times, quaternions, bc_type="natural")
        else:
            from .programme_world_motion import local_correction_spline

            self.angles = local_correction_spline(times, angles, active)
            self.quaternions = local_correction_spline(times, quaternions, active)

    def __call__(self, times):
        angles = self.angles(times)
        quaternion = self.quaternions(times)
        continuous = Rotation.from_quat(quaternion.reshape(-1, 4)).as_rotvec().reshape(*quaternion.shape[:-1], 3)
        angles[..., self.selected, :] = continuous
        return angles


class ContinuousSkateMount:
    def __init__(self,packet):
        self.controls={key:packet[key] for key in packet if key.startswith('csk_')}
        p={key[4:]:value for key,value in self.controls.items()}
        self.bones=p['bones'];self.mount=p['mount'];self.anchor=p['anchor']
        self.guide_mount=p.get('guide_mount');self.guide_anchor=p.get('guide_anchor')
        if (self.guide_mount is None)!=(self.guide_anchor is None):
            raise ValueError('A native ankle guide needs both its original coordinate transforms')
        self.ratio=float(p['ratio'])
        self.sec=p['seconds'];self.affected=p['affected']
        self.absolute_position=None
        if 'solved_root_m' in p or 'solved_local_quaternion' in p:
            root=np.asarray(p['solved_root_m'],float)
            quat=np.asarray(p['solved_local_quaternion'],float)
            if (root.shape!=(len(self.sec),3) or quat.shape!=(len(self.sec),22,4)
                    or not np.isfinite(root).all() or not np.isfinite(quat).all()
                    or np.max(abs(np.linalg.norm(quat,axis=-1)-1.))>1.e-5
                    or np.min((quat[1:]*quat[:-1]).sum(-1)) < -1.e-8):
                raise ValueError('Invalid native solved root or joint quaternion sequence')
            self.absolute_position=CubicSpline(self.sec,root/self.ratio,bc_type='natural')
            self.solved_joint_curve=CubicSpline(self.sec,quat,bc_type='natural')
        pole_seconds=np.asarray(p.get('pole_seconds',self.sec))
        if ('pole_seconds' in p and (pole_seconds.ndim!=1 or len(pole_seconds)<2
                or np.any(np.diff(pole_seconds)<=0) or not np.isfinite(pole_seconds).all()
                or not np.array_equal(pole_seconds[[0,-1]],np.asarray(self.sec)[[0,-1]])
                or np.shape(p['pole'])!=(len(pole_seconds),2,3))):
            raise ValueError('Invalid continuous knee-plane source clock')
        self.pole=CubicSpline(pole_seconds,p['pole'],bc_type='natural')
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
        self.whole_body=None
        self.whole_body_angle_intervals=None
        self.endpoint_twist=None
        self.endpoint_shift=None
        if 'whole_body_seconds' in p:
            times=np.asarray(p['whole_body_seconds'])
            angles=np.asarray(p['whole_body_angles'])
            shift=np.asarray(p['whole_body_shift_m'])
            if (times.ndim!=1 or len(times)<3 or np.any(np.diff(times)<=0) or
                    angles.shape!=(len(times),22,3) or shift.shape!=(len(times),3)
                    or not all(np.isfinite(v).all() for v in (times,angles,shift))):
                raise ValueError('Invalid whole-programme body corrections')
            self.whole_body=whole_body_splines(times,angles,shift,p.get('whole_body_polynomial'),
                                               p.get('whole_body_sample_sha256'))
            if 'whole_body_angle_intervals' in p:
                intervals=np.asarray(p['whole_body_angle_intervals'],float)
                if (intervals.ndim!=2 or intervals.shape[1]!=2 or not len(intervals) or
                        not np.isfinite(intervals).all() or np.any(intervals[:,0]>=intervals[:,1]) or
                        np.any(intervals[1:,0]<intervals[:-1,1]) or
                        intervals[0,0]<times[0] or intervals[-1,1]>times[-1] or np.any(shift!=0.)):
                    raise ValueError('Invalid source intervals for angular-only body corrections')
                self.whole_body_angle_intervals=intervals
        self.body_fit_angles = ()
        self.body_fit_position = None
        self.body_fit_local_positions = ()
        self.body_subframe = None
        if "body_subframe_shift_m" in p:
            self.body_subframe = SubframeTranslation(self.sec, p["body_subframe_shift_m"])
        if 'body_fit_seconds' in p:
            times = np.asarray(p['body_fit_seconds'])
            angles = np.asarray(p['body_fit_angles'])
            shifts = np.asarray(p['body_fit_shifts_m'])
            if (times.ndim != 1 or len(times) < 3 or np.any(np.diff(times) <= 0)
                    or angles.ndim != 4 or not len(angles) or angles.shape[1:] != (len(times), 22, 3)
                    or shifts.shape != (len(angles), len(times), 3)
                    or not all(np.isfinite(v).all() for v in (times, angles, shifts))):
                raise ValueError('Invalid composed body-fit controls')
            branches = np.asarray(p.get('body_fit_rotation_branches', np.zeros((len(angles), 22), bool)))
            if branches.dtype.kind != 'b' or branches.shape != (len(angles), 22):
                raise ValueError('Invalid body-fit rotation branch mask')
            local = np.asarray(p.get('body_fit_local_layers', np.zeros(len(angles), bool)))
            if local.dtype.kind != 'b' or local.shape != (len(angles),):
                raise ValueError('Invalid local body-fit layers')
            angle_curves, local_positions = [], []
            for layer, shift, selected, is_local in zip(angles, shifts, branches, local, strict=True):
                if is_local:
                    from .programme_world_motion import local_correction_spline

                    moving = layer.any(axis=(1, 2)) | shift.any(axis=1)
                    if moving[0] or moving[-1]:
                        raise ValueError('Local body-fit layers must begin and end at the parent pose')
                    local_positions.append(local_correction_spline(times, shift, moving))
                    angle_curve = (_BranchContinuousBodyFit(times, layer, selected, moving) if selected.any()
                                   else local_correction_spline(times, layer, moving))
                else:
                    angle_curve = (_BranchContinuousBodyFit(times, layer, selected) if selected.any()
                                   else CubicSpline(times, layer, bc_type='natural'))
                angle_curves.append(angle_curve)
            self.body_fit_angles = tuple(angle_curves)
            self.body_fit_local_positions = tuple(local_positions)
            if (~local).any():
                self.body_fit_position = CubicSpline(times, shifts[~local].sum(axis=0), bc_type='natural')
        if 'arm_seconds' in p:
            self.set_arm_motion(p['arm_seconds'],p['arm_quaternion'],p['arm_quaternion_d1'])
        self.pelvis_offset=None
        if 'pelvis_seconds' in p:
            self.set_pelvis_offset(p['pelvis_seconds'],p['pelvis_offset_m'])
        if 'anatomy_controls' in p:
            self.set_anatomy(p['anatomy_controls'],p['anatomy_bones'])
        if 'endpoint_twist' in p:
            self.set_endpoint_twist(p['endpoint_twist'])
        if 'endpoint_lift_m' in p or 'endpoint_planar_m' in p:
            lift = np.asarray(p.get('endpoint_lift_m', np.zeros((len(self.sec), 2))), float)
            planar = np.asarray(p.get('endpoint_planar_m', np.zeros((len(self.sec), 2, 2))), float)
            if (lift.shape != (len(self.sec), 2) or planar.shape != (len(self.sec), 2, 2)
                    or not np.isfinite(lift).all() or not np.isfinite(planar).all()):
                raise ValueError('Expected a finite ankle displacement per skate and native exposure')
            self.endpoint_shift = self._edge_preserving_controls(np.dstack((planar, lift)))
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
            frames_clock=np.asarray(p.get('leg_frame_seconds',self.sec))
            if ('leg_frame_seconds' in p and (frames_clock.ndim!=1 or len(frames_clock)<2
                    or np.any(np.diff(frames_clock)<=0) or not np.isfinite(frames_clock).all()
                    or not np.array_equal(frames_clock[[0,-1]],self.sec[[0,-1]])
                    or np.shape(p['leg_frame_quat'])!=(len(frames_clock),2,2,4))):
                raise ValueError('Invalid source clock for the anatomical leg-frame guides')
            self.leg_frames=CubicSpline(frames_clock,p['leg_frame_quat'],bc_type='natural')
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
            self.rot.append(RotationSpline(t,Rotation.from_matrix(p['rotation'][:,f].copy())))

    def apply(self,t,state,legs,*,skate_relative_R=None):
        """Realize the image-fitted pose in the leg's reachable volume."""
        if getattr(self,'absolute_position',None) is not None:
            return self.solved_state(t,compact=state['rotations'].shape[1]==7)
        if len(t)>384:
            out=[]
            for start in range(0,len(t),384):
                sl=slice(start,start+384)
                relative = None if skate_relative_R is None else skate_relative_R[sl]
                out.append(self.apply(t[sl],{k:state[k][sl] for k in ('P','rotations')},legs,
                                      skate_relative_R=relative))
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
        if skate_relative_R is not None:
            boot=boot@skate_relative_R
        origin=ankle-_turn(boot,self.anchor)
        weight=np.stack([np.interp(t,self.sec,self.affected[:,f]) for f in range(2)],axis=1)
        for f in (0,1):
            ii=np.flatnonzero(weight[:,f]>0)
            if not len(ii):continue
            w=weight[ii,f,None]
            position=self.xyz[f](t[ii]);orientation=self.rot[f](t[ii]).as_matrix()
            if getattr(self,'guide_mount',None) is not None and (not np.array_equal(self.guide_mount[f],self.mount[f]) or
                    not np.array_equal(self.guide_anchor[f],self.anchor[f])):
                # The archived target describes an anatomical ankle in the guide's
                # original shoe coordinates. Re-express that same target in the
                # live calibration before applying IK, at the actual query time.
                before,after=self.guide_mount[f],self.mount[f]
                if skate_relative_R is not None:
                    relative=skate_relative_R[ii,f];before=before@relative;after=after@relative
                anatomical=orientation@before.swapaxes(-1,-2)
                position=position+_turn(orientation,self.guide_anchor[f])
                orientation=anatomical@after
                position=position-_turn(orientation,self.anchor[f])
            origin[ii,f]+=w*(position-origin[ii,f])
            change=Rotation.from_matrix(boot[ii,f].swapaxes(-1,-2)@orientation).as_rotvec()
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
        nominal=boot if skate_relative_R is None else boot@skate_relative_R.swapaxes(-1,-2)
        R[:,legs[4:]]=np.where(active,gk.swapaxes(-1,-2)@nominal@self.mount.swapaxes(-1,-2),R[:,legs[4:]])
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
        return self.finish_pose(t,R,P,legs)

    def finish_pose(self,t,R,P,legs):
        whole_body=getattr(self,'whole_body',None)
        if whole_body is not None:
            angle,position=whole_body
            intervals=self.whole_body_angle_intervals
            active=slice(None) if intervals is None else np.any(
                (t[:,None]>=intervals[None,:,0]) & (t[:,None]<=intervals[None,:,1]),axis=1)
            clock=np.clip(t[active],angle.x[0],angle.x[-1])
            if len(clock):
                axes=angle(clock)
                if R.shape[1]==7:
                    axes=axes[:,[0,1,2,4,5,7,8]]
                old=R[active]
                R[active]=old@Rotation.from_rotvec(axes.reshape(-1,3)).as_matrix().reshape(old.shape)
                if intervals is None:
                    P+=position(clock)/self.ratio
        if getattr(self,'endpoint_twist',None) is not None:
            self.apply_endpoint_twist(t,R,legs)
        if getattr(self,'endpoint_shift',None) is not None:
            shift = self.endpoint_shift(np.clip(t,self.sec[0],self.sec[-1]))
            i = np.flatnonzero(shift.any((1, 2)))
            if len(i):
                self._move_ankle_endpoints(R, legs, i, shift[i])
        # This correction was solved against the completed pose, including
        # the existing mount, contact and endpoint adjustments.
        for angle in getattr(self, 'body_fit_angles', ()):
            axes = angle(np.clip(t, angle.x[0], angle.x[-1]))
            if R.shape[1] == 7:
                axes = axes[:, [0, 1, 2, 4, 5, 7, 8]]
            R = R @ Rotation.from_rotvec(axes.reshape(-1, 3)).as_matrix().reshape(R.shape)
        P += self.body_fit_displacement(t, 0)
        return dict(P=P,Q=R[:,0],local_R=R[:,1:],rotations=R)

    def body_fit_displacement(self, t, order):
        curve = getattr(self, 'body_fit_position', None)
        displacement = np.zeros((len(t), 3))
        if curve is not None:
            clamped = np.clip(t, curve.x[0], curve.x[-1])
            displacement = curve(clamped, nu=order)
            if order:
                displacement[t != clamped] = 0.
        for curve in getattr(self, 'body_fit_local_positions', ()):
            clamped = np.clip(t, curve.x[0], curve.x[-1])
            local_displacement = curve(clamped, nu=order)
            if order:
                local_displacement[t != clamped] = 0.
            displacement += local_displacement
        subframe = getattr(self, "body_subframe", None)
        if subframe is not None:
            displacement += subframe(t, order)
        return displacement / self.ratio

    def solved_state(self,t,*,compact=False):
        clock=np.clip(np.atleast_1d(t),self.sec[0],self.sec[-1])
        q=self.solved_joint_curve(clock)
        if compact:
            q=q[:,[0,1,2,4,5,7,8]]
        r=Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:2],3,3)
        legs=list(range(1,7)) if compact else [1,2,4,5,7,8]
        return self.finish_pose(clock,r,self.absolute_position(clock),legs)

    def solved_root_derivative(self,t,order):
        t=np.atleast_1d(t)
        velocity=self.absolute_position(np.clip(t,self.sec[0],self.sec[-1]),nu=order)
        if self.whole_body is not None:
            shift=self.whole_body[1]
            velocity+=shift(np.clip(t,shift.x[0],shift.x[-1]),nu=order)/self.ratio
        velocity += self.body_fit_displacement(t, order)
        if order>0:
            velocity[(t<self.sec[0])|(t>self.sec[-1])]=0.
        return velocity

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
        self._move_ankle_endpoints(R, legs, i, -shift[:,None])
        P[i]+=shift/self.ratio

    def _move_ankle_endpoints(self,R,legs,i,offset):
        hinges=self.anatomy_bones[:2,2] if hasattr(self,'anatomy_bones') else None
        move_ankle_endpoints(R,legs,i,offset,self.bones*self.ratio,hinges)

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

    def set_endpoint_twist(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.sec), 2, 2) or not np.isfinite(values).all():
            raise ValueError('Expected finite thigh and shank twists for both feet on the native clock')
        self.endpoint_twist = self._edge_preserving_controls(values)

    def _edge_preserving_controls(self, values):
        slopes = np.gradient(values, self.sec, axis=0)
        still = values[1:] == values[:-1]
        slopes[:-1] = np.where(still, 0., slopes[:-1])
        slopes[1:] = np.where(still, 0., slopes[1:])
        return CubicHermiteSpline(self.sec, values, slopes)

    def apply_endpoint_twist(self, t, R, legs):
        """Change the shaped knee axis while preserving world bone endpoints and ankle frames."""
        x = self.endpoint_twist(np.clip(t, self.sec[0], self.sec[-1]))
        use = np.flatnonzero(x.any((1, 2)))
        if not len(use):
            return
        h, k, a = [np.asarray(legs[i:i+2]) for i in (0, 2, 4)]
        axes = _unit(self.bones[1:3]).transpose(1, 0, 2)
        twist = Rotation.from_rotvec((x[use, ..., None]*axes).reshape(-1,3)).as_matrix().reshape(-1,2,2,3,3)
        thigh, shank = twist[:,:,0], twist[:,:,1]
        R[use[:, None], h] = R[use[:, None], h] @ thigh
        R[use[:, None], k] = thigh.swapaxes(-1,-2) @ R[use[:, None], k] @ shank
        R[use[:, None], a] = shank.swapaxes(-1,-2) @ R[use[:, None], a]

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
        whole_body=getattr(self,'whole_body',None)
        if whole_body is not None:
            curve=whole_body[1]
            use=(t>=curve.x[0])&(t<=curve.x[-1])
            output[use]+=curve(t[use],nu=order)/self.ratio
        output += self.body_fit_displacement(t, order)
        return output
