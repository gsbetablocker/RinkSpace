"""Continuous rigid skate geometry evaluated on the original broadcast clock."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .absolute_motion_curve import AbsoluteMotionCurve
from .absolute_motion_state import evaluate_curve
from .skate_physics import batch_features


class BladeTrajectory:
    """Return both physical feet in left, right order at arbitrary source seconds."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != 'native_lower_body_blade_trajectory_v1':
                raise ValueError('Unsupported blade trajectory schema')
            from .joint_rotation_detail import JointRotationDetail
            detail = JointRotationDetail.from_packet(data) if 'detail_vectors' in data else None
            axial=None
            if 'axial_bone_chains' in data:
                from .bone_axial_rotation import BoneAxialRotation
                axial=BoneAxialRotation(data['axial_bone_chains'],data['axial_bone_axes'],data['axial_bone_angle_controls'])
            self.curve = AbsoluteMotionCurve(data['knots'], data['position'], data['rotations'], data['chart'],
                                            axial_rotation=axial,detail=detail)
            self.continuous_mount=None
            if 'csk_seconds' in data:
                from .continuous_skate_mount import ContinuousSkateMount
                self.continuous_mount=ContinuousSkateMount(data)
            self.relative = AbsoluteMotionCurve(data['relative_knots'], np.zeros((len(data['relative_rotations']), 3)),
                                               data['relative_rotations'], data['relative_chart'] if 'relative_chart' in data else None)
            self.domain = data['domain_s']
            self.source_origin = float(data['origin_s'])
            self.source_hash = str(data['source_sha256'])
            self.native_hash = str(data['candidate_sha256'])
            self.revised_windows = data['review_windows_s']
            self.bones = data['bones']
            self.attachment = data['attachment_R']
            self.ankle_in_shoe = data['ankle_in_shoe']
            self.local_ends = data['ends_local']
            self.local_edges = data['edges_local']
            self.ratio = float(data['ratio'])
            template = json.loads(str(data['contact_geometry_json']))
        # Legacy endpoint markers describe the entire steel mesh. Articulated
        # programme replays mark the rear running surface and the foremost tooth.
        self.material_ends = self.local_ends
        if self.continuous_mount is not None:
            teeth = next((g['points'] for g in template.get('contact_point_groups', ()) if g.get('id') == 'tooth_tips'), [])
            if len(teeth):
                teeth = np.asarray(teeth)
                self.material_ends = np.stack([self.local_edges[:,0].mean(0), teeth[np.argmax(teeth[:,0])]])
        self.contact_binding = SimpleNamespace(ratio=self.ratio, packet=lambda: {'template': template})

    def __call__(self, seconds):
        """Output arrays have shape (times, feet, ...), including for a scalar input."""
        t = np.atleast_1d(np.asarray(seconds, dtype=float))
        if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any((t < self.domain[0]) | (t > self.domain[1])):
            raise ValueError(f'Expected finite original video seconds in {self.domain.tolist()}')
        clock = t - self.source_origin
        state = evaluate_curve(self.curve, clock)
        if self.continuous_mount is not None:state=self.continuous_mount.apply(clock,state,[1,2,3,4,5,6])
        relative = evaluate_curve(self.relative, clock)['rotations']
        rotations = state['rotations']
        r = rotations[:, :1]
        p = state['P'][:, None]
        for level, start in enumerate((1, 3, 5)):
            p = p + np.einsum('nfij,fj->nfi', np.broadcast_to(r, (len(t),2,3,3)), self.bones[level])
            r = r @ rotations[:, start:start+2]
        r = r @ self.attachment @ relative
        origin = p - np.einsum('nfij,fj->nfi', r, self.ankle_in_shoe)
        ends = (origin[:, :, None] + np.einsum('nfij,vj->nfvi', r, self.material_ends)) * self.ratio
        edges = (origin[:, :, None, None] + np.einsum('nfij,evj->nfevi', r, self.local_edges)) * self.ratio
        contact = batch_features(self.contact_binding, r, origin)
        which = np.nonzero(np.isin(contact['semantics'], ['runner', 'toe_pick']))[0]
        nearest = which[contact['height'][:, :, which].argmin(-1)]
        local = contact['local_point'][np.arange(len(t))[:, None], np.arange(2)[None], nearest]
        low = (origin + np.einsum('nfij,nfj->nfi', r, local)) * self.ratio
        return dict(source_seconds=t, origin_m=origin*self.ratio, boot_rotation=r, heel_to_toe_unit=r[...,0],
                    rear_m=ends[:,:,0], toe_pick_m=ends[:,:,1], running_edges_m=edges, lowest_steel_m=low,
                    in_jump_review=np.any((t[:,None] >= self.revised_windows[:,0]) & (t[:,None] <= self.revised_windows[:,1]), axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('seconds', nargs='*', type=float)
    parser.add_argument('--interactive', action='store_true', help='Prompt for original video time in seconds')
    parser.add_argument('--edges', action='store_true', help='Include the full two running edges')
    args = parser.parse_args()
    if not args.seconds and not args.interactive:
        parser.error('Supply one or more original video times in seconds')
    trajectory = BladeTrajectory(args.model)

    def print_sample(seconds):
        sample = trajectory(seconds)
        if not args.edges:
            sample.pop('running_edges_m')
        print(json.dumps(dict(foot_order=['left','right'], **{k:v.tolist() for k,v in sample.items()}), indent=2))

    if args.seconds:
        print_sample(args.seconds)
    while args.interactive:
        try:
            line = input('输入原片秒数（例如 48.435，可输入多个；直接回车退出）> ').strip()
        except EOFError:
            break
        if not line:
            break
        try:
            seconds = [float(token) for token in line.replace(',', ' ').replace('，', ' ').split()]
            if args.edges:
                print_sample(seconds)
                continue
            values = trajectory(seconds)
            for i, timestamp in enumerate(values['source_seconds']):
                print(f'原片 {timestamp} 秒  场地坐标 (x, y, z)，单位为米')
                for foot, side in enumerate(('左刀', '右刀')):
                    points = []
                    for label, key in [('刀跟', 'rear_m'), ('前刀齿', 'toe_pick_m'), ('最低钢点', 'lowest_steel_m')]:
                        xyz = ', '.join(f'{v:.5f}' for v in values[key][i, foot])
                        points.append(f'{label} ({xyz})')
                    print(side, '  '.join(points))
        except ValueError as error:
            print(error)


if __name__ == '__main__':
    main()

