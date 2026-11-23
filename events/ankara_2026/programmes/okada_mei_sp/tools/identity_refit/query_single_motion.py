"""Query one source-clock SMPL-X, skate, blade and system COM trajectory."""
import argparse
import json
from pathlib import Path
import numpy as np

from joint_evidence import PROGRAM, WORK
from compare import bind
from calibration.program_tracking.body_tracking.footwear_binding import transform
from calibration.program_tracking.body_tracking.skate_physics import fk_state, batch_features
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry


class ProgrammeMotion:
    """F(t) uses seconds on the original broadcast clock. Left/right are anatomical."""
    def __init__(self, model=None):
        if model is None:
            programme=Path(__file__).resolve().parents[2]/'fit_v11'
            record=programme/'whole_pose_1122.json'
            if not record.is_file():
                record=programme/'visible_parts_1121.json'
            model=Path(json.loads(record.read_text('utf8'))['runtime']) if record.exists() else WORK/'visible_parts'
        self.folder=Path(model)
        prepared = PROGRAM / 'source_work' / 'body_prepared'
        self.ref,self.camera,*_=bind(prepared,self.folder/'source.json',self.folder/'candidate.npz')
        self.mass=ContinuousMassGeometry(self.ref)
        self.pts=self.ref.p['pts']
        self.start,self.end=self.pts[[0,-1]]/12800.
        with np.load(self.folder/'modes.npz') as z:
            np.testing.assert_array_equal(z['pts'],self.pts)
            self.contact=z['decision']
            self.jump_contacts=z['jump_source_events'] if 'jump_source_events' in z else ()
        gear=self.ref.binding.packet()
        self.collar=np.unique(gear['collar'])
        upper=gear['upper']
        sole_ring=upper[:len(gear['xs'])*6].reshape(-1,6,3)
        self.ends=sole_ring[[-1,0],:2].mean(1)
        tips=next(g['points'] for g in gear['template']['contact_point_groups'] if g['id']=='tooth_tips')
        self.tip=np.asarray(tips)[np.argmax(np.asarray(tips)[:,0])]
    def nodes(self, t):
        """Evaluate the 55 native SMPL-X joints and six material nodes on each boot."""
        ref=self.ref
        s=ref.at(np.asarray(t)-self.start)
        fk=fk_state(ref,s,np.zeros((len(t),69)))
        n=len(t)
        pos=np.empty((n,55,3))
        frames=np.empty((n,55,3,3))
        pos[:,:22]=fk['native'];frames[:,:22]=fk['frames']
        extra=np.broadcast_to(ref.body.default,(n,33,3,3)).copy()
        if 'hand_local_R' in fk:
            extra[:,3:]=fk['hand_local_R'].reshape(n,30,3,3)
        for j in range(22,55):
            p=ref.body.parents[j]
            pos[:,j]=pos[:,p]+np.einsum('nij,j->ni',frames[:,p],(ref.body.J[j]-ref.body.J[p])*ref.body.scale)
            frames[:,j]=frames[:,p]@extra[:,j-22]
        gear=ref.binding.packet()
        shell=ref.binding.deform(gear['upper'],ref.binding.deformation(fk['native'],fk['frames'],skate_relative_R=fk['skate_relative_R']))
        center=gear['edges'].mean(0)
        fixed=np.stack([center[0],center[len(center)//2],self.tip])
        material=np.concatenate([shell[:,:,self.collar].mean(2,keepdims=True),np.broadcast_to(self.ends,(n,2,2,3)),
                                 np.broadcast_to(fixed,(n,2,3,3))],axis=2)
        return (transform(fk['Q'],fk['P'],pos),transform(fk['R'],fk['O'],material),
                transform(fk['R'],fk['O'],center))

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
        pts_index=np.searchsorted(self.pts,t*12800+1e-7,side='right')-1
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
        native,gear_nodes,_=self.nodes(t)
        out['native55_m']=native*ratio
        out['shoe_nodes_m']=gear_nodes*ratio
        if surface:
            mesh=r.binding.surface
            hand={} if 'hand_local_R' not in fk else {'hand_local_R':fk['hand_local_R']}
            v=mesh.sample_vertices(fk['native'],fk['frames'],double_precision=True,**hand)
            out.update(body_vertices_m=transform(fk['Q'],fk['P'],v)*ratio,body_faces=mesh.faces,
                       shoe_lower_m=transform(boot_R,boot_O,gear['template']['vertices'])*ratio,
                       shoe_upper_m=transform(boot_R,boot_O,upper)*ratio,
                       shoe_lower_faces=gear['template']['faces'],shoe_lower_face_parts=gear['template']['face_parts'],
                       shoe_upper_faces=r.binding.faces)
        return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('seconds',nargs='*',type=float)
    cli.add_argument('--interactive',action='store_true',help='Prompt for one or more original video times')
    cli.add_argument('--model',type=Path)
    cli.add_argument('--out',type=Path,help='Save full model samples as NPZ')
    args=cli.parse_args()
    if not args.seconds and not args.interactive:
        cli.error('Supply original video seconds or use --interactive')
    model=ProgrammeMotion(args.model)
    def sample(seconds):
        result=model(seconds,surface=bool(args.out))
        if args.out:
            np.savez_compressed(args.out,**result)
        for t,c,low in zip(result['source_seconds'],result['system_com_m'],result['lowest_steel_m']):
            print(f'{t:.6f} s  COM {c.round(5)} m  steel L/R {low.round(5).tolist()} m')
    if args.seconds:
        sample(args.seconds)
    while args.interactive:
        try:
            line=input('原片秒数 22.120–188.680，回车退出 > ').strip()
            if not line:break
            sample([float(x) for x in line.split()])
        except ValueError as error:
            print(error)
        except EOFError:
            break
