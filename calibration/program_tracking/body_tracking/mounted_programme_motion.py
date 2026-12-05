"""Continuous absolute body motion with its calibrated, articulated footwear binding."""
from pathlib import Path

import numpy as np

from .body_clock import source_seconds, time_base
from .continuous_physics import ContinuousMassGeometry
from .footwear_binding import transform
from .skate_physics import batch_features, fk_state


def verify_rebuilt_geometry(saved, value, name):
    """Validate a derived rigid transform across BLAS kernels at floating-point precision."""
    saved,value=np.asarray(saved),np.asarray(value)
    if saved.shape!=value.shape or saved.dtype!=value.dtype:
        raise ValueError(f'Invalid registered geometry layout: {name}')
    if saved.dtype.kind=='f':
        tol=8*np.finfo(saved.dtype).eps
        np.testing.assert_allclose(saved,value,atol=tol,rtol=tol,equal_nan=False,err_msg=name)
    else:
        np.testing.assert_array_equal(saved,value,err_msg=name)


class MountedProgrammeMotion:
    """Evaluate the saved body, mass and footwear on the original source clock."""

    def __init__(self, prepared, evidence, parameter, modes):
        from experiments.skate_video_v1.programme_motion_followup import bind

        ref, camera, camera_info, _, saved = bind(prepared, evidence, parameter)
        with np.load(modes, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['pts'], ref.p['pts'])
            self._initialize(ref, camera, camera_info, Path(evidence).parent, z['decision'],
                             z['jump_source_events'] if 'jump_source_events' in z else ())
        # The native dispatcher already consumes the original solver scale.
        self.projection_scale = self.ref.binding.ratio
        self.independent_photo_poses={k:v for k,v in saved.items() if k.startswith('fitted_independent_photo_')}
        if self.independent_photo_poses:
            np.testing.assert_array_equal(self.independent_photo_poses['fitted_independent_photo_shape_logs'],self.ref.binding.x[12:],
                                          err_msg='Independent photo poses must be profiled on this actual fitted shoe shape')
        if "fitted_skate_T_FB_m" in saved:
            for key, actual in self.skate_calibration().items():
                verify_rebuilt_geometry(saved[key],actual,key)
        if "native_csk_action_schema" in saved:
            transform_fb=saved["fitted_skate_T_FB_m"]
            rotation,translation=transform_fb[:,:3,:3],transform_fb[:,:3,3]
            verify_rebuilt_geometry(saved['csk_mount'],rotation,'csk_mount')
            expected=-np.einsum("fji,fj->fi",rotation,translation)
            np.testing.assert_allclose(saved["csk_anchor"],expected,rtol=0.,
                                       atol=4*np.finfo(float).eps*max(1.,float(abs(expected).max())))
            np.testing.assert_array_equal(saved["csk_ratio"],self.ref.binding.ratio)

    @classmethod
    def from_world_seed(cls, seed, *, compact_root, camera, contact, source_folder, rig=None, jump_contacts=()):
        """Initialize the mounted model with the athlete's existing continuous trajectory."""
        from .mounted_seed import mounted_reference

        model = cls.__new__(cls)
        reference = mounted_reference(seed, compact_root, rig or {})
        model._initialize(reference, camera, camera.info, Path(source_folder), contact, jump_contacts)
        model.projection_scale = float(camera.info['metres_per_scene_unit'])
        return model

    def _initialize(self, ref, camera, camera_info, folder, contact, jump_contacts):
        self.ref, self.camera, self.camera_info, self.folder = ref, camera, camera_info, folder
        self.pts = self.ref.p['pts']
        self.time_base = time_base(self.ref.p)
        self.start, self.end = source_seconds(self.ref.p, self.pts[[0, -1]])
        self.contact = np.asarray(contact).copy()
        if self.contact.shape != self.pts.shape:
            raise ValueError('One source contact decision is required per exposure')
        self.jump_contacts = jump_contacts
        self.refresh_skate_geometry()

    def refresh_skate_geometry(self):
        """Refresh all derived material and mass points after a joint template update."""
        self.mass = ContinuousMassGeometry(self.ref)
        gear = self.ref.binding.packet()
        self.collar = np.unique(gear['collar'])
        sole_ring = gear['upper'][:len(gear['xs']) * 6].reshape(-1, 6, 3)
        self.ends = sole_ring[[-1, 0], :2].mean(1)
        tips = np.asarray(next(group['points'] for group in gear['template']['contact_point_groups']
                               if group['id'] == 'tooth_tips'))
        self.tip = tips[np.argmax(tips[:, 0])]

    def skate_calibration(self):
        from .skate_binding import SHAPE_NAMES

        binding = self.ref.binding
        rotation, offset, _ = binding.parameters()
        transform_fb = np.tile(np.eye(4), (2, 1, 1))
        transform_fb[:, :3, :3] = rotation
        transform_fb[:, :3, 3] = offset*binding.ratio
        shape = binding.packet()["parameters"]
        return dict(fitted_skate_T_FB_m=transform_fb, fitted_skate_shape_names=np.array(SHAPE_NAMES),
                    fitted_skate_shape_m=np.array([getattr(shape, name)*binding.ratio for name in SHAPE_NAMES]))

    def _landmarks(self, fk):
        ref = self.ref
        n = len(fk['P'])
        pos = np.empty((n, 55, 3))
        frames = np.empty((n, 55, 3, 3))
        pos[:, :22] = fk['native']
        frames[:, :22] = fk['frames']
        extra = np.broadcast_to(ref.body.default, (n, 33, 3, 3)).copy()
        if 'face_local_R' in fk:
            extra[:, :3] = fk['face_local_R']
        if 'hand_local_R' in fk:
            extra[:, 3:] = fk['hand_local_R'].reshape(n, 30, 3, 3)
        for joint in range(22, 55):
            parent = ref.body.parents[joint]
            offset = (ref.body.J[joint] - ref.body.J[parent]) * ref.body.scale
            pos[:, joint] = pos[:, parent] + np.einsum('nij,j->ni', frames[:, parent], offset)
            frames[:, joint] = frames[:, parent] @ extra[:, joint - 22]
        gear = ref.binding.packet()
        form = ref.binding.deformation(fk['native'], fk['frames'], skate_relative_R=fk['skate_relative_R'])
        shell = ref.binding.deform(gear['upper'], form)
        center = gear['edges'].mean(0)
        fixed = np.stack([center[0], center[len(center) // 2], self.tip])
        material = np.concatenate((shell[:, :, self.collar].mean(2, keepdims=True),
                                   np.broadcast_to(self.ends, (n, 2, 2, 3)),
                                   np.broadcast_to(fixed, (n, 2, 3, 3))), axis=2)
        return (transform(fk['Q'], fk['P'], pos), transform(fk['R'], fk['O'], material),
                transform(fk['R'], fk['O'], center), fk['Q'][:, None] @ frames)

    def _fk(self, t):
        return fk_state(self.ref, self.ref.at(t - self.start), np.zeros((len(t), 69)))

    @property
    def source_sha256(self):
        if "source_sha256" in self.ref.p:
            return str(self.ref.p["source_sha256"])
        return self.ref.source_document["source_sha256"]

    def nodes(self, t):
        """Return joints, shoe nodes and runner lines in the legacy solver units."""
        return self._landmarks(self._fk(np.asarray(t)))[:3]

    def pose(self, times):
        fk = self._fk(times)
        return fk['native_world'] * self.ref.binding.ratio, fk['Q'][:, None] @ fk['frames']

    def registered_pose_fields(self, fk):
        """Body and mounted footwear at one batch of exposures, in the rink frame."""
        ratio = self.ref.binding.ratio
        detail = {key: fk[key] for key in ('hand_local_R', 'face_local_R') if key in fk}
        coco, _, _ = self.ref.body.forward_rotations(fk['local_R'], **detail)
        return dict(P_world_mid=fk['P'] * ratio, Q_world_mid=fk['Q'],
                    local_R_mid=fk['local_R'], native22_world_mid=fk['native_world'] * ratio,
                    COCO_world_mid=transform(fk['Q'], fk['P'], coco) * ratio,
                    skate_ankle_origin=fk['O'] * ratio, skate_ankle_rotation=fk['R'])

    def pose_and_blade_edges(self, times):
        fk = self._fk(times)
        ratio = self.ref.binding.ratio
        edges = self.ref.binding.packet()['edges']
        world = transform(fk['R'], fk['O'], edges.reshape(-1, 3)) * ratio
        return (fk['native_world'] * ratio, fk['Q'][:, None] @ fk['frames'],
                world.reshape(len(times), 2, *edges.shape))

    def kinematics(self, times):
        fk = self._fk(times)
        joints, skates, line, rotations = self._landmarks(fk)
        ratio = self.ref.binding.ratio
        return dict(joints=joints * ratio, rotations=rotations, skates=skates * ratio,
                    com=self.mass.com(self.mass.from_pose(fk)[0]), blade_centerline=line * ratio)

    def __call__(self, seconds, *, surface=True):
        t=np.atleast_1d(np.asarray(seconds,dtype=float))
        if t.ndim!=1 or not len(t) or not np.isfinite(t).all() or (t<self.start).any() or (t>self.end).any():
            raise ValueError(f'Use source seconds in [{self.start}, {self.end}]')
        if len(t)>12 and surface:
            chunks=[self(part,surface=True) for part in np.array_split(t,(len(t)+11)//12)]
            static={'body_faces','shoe_lower_faces','shoe_upper_faces','shoe_lower_face_parts','length_ratio','shared_betas','body_scale'}
            return {key:(chunks[0][key] if key in static else np.concatenate([c[key] for c in chunks])) for key in chunks[0]}
        r=self.ref
        state=r.at(t-self.start)
        fk=fk_state(r,state,np.zeros((len(t),69)))
        boot_R,boot_O=fk['R'],fk['O']
        gear=r.binding.packet()
        ratio=r.binding.ratio
        deform=r.binding.deformation(fk['native'],fk['frames'],skate_relative_R=fk['skate_relative_R'])
        upper=r.binding.deform(gear['upper'],deform)
        center=transform(boot_R,boot_O,gear['edges'].mean(axis=0))*ratio
        tip=transform(boot_R,boot_O,self.tip[None])[:,:,0]*ratio
        features=batch_features(r.binding,boot_R,boot_O)
        steel=np.flatnonzero(np.isin(features['semantics'],['runner','toe_pick']))
        idx=steel[np.argmin(features['height'][:,:,steel],axis=2)]
        low=features['local_point'][np.arange(len(t))[:,None],np.arange(2)[None],idx]
        num, den = self.time_base
        pts_index=np.searchsorted(self.pts,t*den/num+1e-7,side='right')-1
        contact=self.contact[pts_index].copy()
        for begin,takeoff,landing,end,last,first in self.jump_contacts:
            contact[(t>=begin)&(t<takeoff)]=int(last)
            contact[(t>=takeoff)&(t<landing)]=0
            contact[(t>=landing)&(t<end)]=int(first)
        out=dict(source_seconds=t,root_m=fk['P']*ratio,root_rotation=fk['Q'],body_local_rotation=fk['local_R'],
                 native22_m=fk['native_world']*ratio,system_com_m=self.mass.com(self.mass.from_pose(fk)[0]),
                 boot_origin_m=boot_O*ratio,boot_rotation=boot_R,blade_centerline_m=center,pick_tip_m=tip,
                 lowest_steel_m=(boot_O+np.einsum('nfij,nfj->nfi',boot_R,low))*ratio,
                 collar_m=transform(boot_R,boot_O,upper[:,:,self.collar].mean(2,keepdims=True))[:,:,0]*ratio,
                 toe_and_heel_m=transform(boot_R,boot_O,self.ends)*ratio,
                 contact_mode=contact,length_ratio=np.asarray(ratio),
                 shared_betas=np.asarray(r.p['shared_betas']),body_scale=np.asarray(r.body.scale))
        if 'hand_local_R' in fk:
            out['hand_local_rotation']=fk['hand_local_R']
        native,gear_nodes,_,_=self._landmarks(fk)
        out['native55_m']=native*ratio
        out['shoe_nodes_m']=gear_nodes*ratio
        if surface:
            mesh=r.binding.surface
            detail={key:fk[key] for key in ('hand_local_R','face_local_R') if key in fk}
            v=mesh.sample_vertices(fk['native'],fk['frames'],double_precision=True,**detail)
            out.update(body_vertices_m=transform(fk['Q'],fk['P'],v)*ratio,body_faces=mesh.faces,
                       shoe_lower_m=transform(boot_R,boot_O,gear['template']['vertices'])*ratio,
                       shoe_upper_m=transform(boot_R,boot_O,upper)*ratio,
                       shoe_lower_faces=gear['template']['faces'],shoe_lower_face_parts=gear['template']['face_parts'],
                       shoe_upper_faces=r.binding.faces)
        return out

