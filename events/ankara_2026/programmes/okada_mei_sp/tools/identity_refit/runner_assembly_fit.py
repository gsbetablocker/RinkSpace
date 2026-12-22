"""Shared mounted-blade shape and continuous contact constrained by visible material and whole-body motion."""
import sys,json
import numpy as np, torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from runner_contact_fit import RunnerFit
from runner_image_review import ROOT,OLD,WORK,OBS,read_json,write,digest
from runner_mount_image import local_geometry
from joint_programme import T,I,mv,array,mean_where,robust,AbsoluteMotionCurve,_exp,log,quat
from joint_source_objective import material_points
from joint_named_refit import native_projection
from joint_hypotheses import initialise_grip
from calibration.program_tracking.body_tracking.skate_template import SkateParameters
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference,curve_from_packet
from motion_overlay import moving_projection

def export_geometry(fit):
    packet=fit.ref.binding.packet();tpl=packet['template']
    verts=tpl['vertices'];parts=tpl['face_parts'];faces=tpl['faces']
    rear=verts[np.unique(faces[parts=='steel_runner'])];toe=verts[np.unique(faces[parts=='toe_pick_head'])]
    with np.load(fit.out/'trajectory.npz') as z:saved=dict(z)
    saved.update(ends_local=np.stack([rear[rear[:,0].argmin()],toe[toe[:,0].argmax()]]),
        edges_local=packet['edges'],contact_geometry_json=json.dumps({k:tpl[k] for k in ('contact_arcs','contact_point_groups')},default=lambda v:v.tolist()))
    slot=fit.out/'trajectory.pending.npz';np.savez_compressed(slot,**saved);slot.replace(fit.out/'trajectory.npz')

class AssemblyFit(RunnerFit):
    def __init__(self,mode):
        super().__init__(mode)
        self.mode='assembly_'+mode+getattr(self,'audit_suffix','');self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        seed=WORK/'runner_delivery' if mode=='delivery' else WORK/'named_blind'
        self._source_mode=mode
        with np.load(seed/'candidate.npz') as z:start=curve_from_packet(z)
        d=np.concatenate([((start.position_controls-self.curve.position_controls)/.15)[:,None],Rotation.from_matrix(
            (self.curve.rotation_controls.transpose(0,1,3,2)@start.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(self.p),22,3)],1)
        with torch.no_grad():self.delta.copy_(T(d))
        geo=read_json(ROOT/'shared_geometry.json')
        binding=self.ref.binding;binding.base_parameters=SkateParameters(**geo['base'])
        binding._parameter_key=None;binding._packet=None
        self.packet['base_skate_parameters_json']=np.array(json.dumps(geo['base']))
        self.ref=absolute_reference(self.ref,start);self.ref.binding.reference=self.ref
        # The original opening controls were locked for the shorter runner.
        # Re-establish the same physical double support on the new metal before
        # locking them. All other pose controls keep their own normal optimization.
        from opening_support import enforce
        from source_joint_refit import POLICY
        self.curve=enforce(self.ref,self.curve,POLICY,log)
        self.p=T(self.curve.position_controls);self.q=T(quat(self.curve.rotation_controls))
        self.chart=T(self.curve.edge_reference_quaternion)
        g=binding.packet();rigid=local_geometry(binding);self.rigid=T(rigid[:,::2]);self.rigid_corr=0.
        self.mat=T(material_points(binding))
        mat=array(self.material).copy();mat[self.edge]=g['edges'].mean(0)[::5];self.material=T(mat)
        cloud=np.vstack([x['points'] for x in g['template']['contact_point_groups'] if x['semantic'] in ('runner','toe_pick')])
        self.floor=T(cloud[ConvexHull(cloud).vertices])
        with np.load(ROOT/'mount_observations.npz') as z:
            self.mapped=T(np.nan_to_num(z['runner']));self.sole_map=T(np.nan_to_num(z['sole']))
            stop=z['hold']|self.hidden
            self.visible_mapped=T(z['use']&~stop[:,None])
        # Keep the boot and both posts in the observation model. Retain a source line
        # only where it agrees with the complete mounted assembly or a direct reading.
        with np.load(WORK/('runner_'+mode+getattr(self,'audit_suffix',''))/'material_choice.npz') as z:chosen=z['chosen'];used=z['used']
        direct=array(self.line_use).sum(-1)>=3
        with np.load(ROOT/'raw_lines.npz') as z:
            pts=z['segments'][np.arange(self.n)[:,None],np.arange(2),chosen].mean(2)
        dist=np.linalg.norm(pts[:,:,None]-array(self.mapped),axis=-1).min(2)
        self.band_use=T(used & ((dist<3.5)|direct))
        self.prepare_readings(stop)
        self.doc['runner_contact_refit'].update(assembly_method=digest(__file__),shared_geometry=geo,
            mounted_original_readings=digest(ROOT/'mount_observations.npz'),source_flow_sha256=digest(ROOT/'source_flow.npz'),
            known_flaws='Single-view scale, inter-exposure contact, conditional branch and source qualification uncertainty.')
        self.obs_count['mounted_apparatus_visible_foot_exposures']=int(array(self.visible_mapped).sum())
        self.obs_count['direct_and_tracked_material_points']=int((array(self.explicit_w)>0).sum())
        self.exact_refresh()
    def prepare_readings(self,blocked):
        # Keep the original independently selected blocks out of all new visual materials.
        with np.load(ROOT/'source_flow.npz') as z:
            ids=z['ids'];feet=z['foot'];anc=z['anchor'];uv=z['uv'];w=z['weight']
        ok=~(blocked[ids]|blocked[anc]);rows=[(i,f,u,float(weight)) for i,f,u,weight in zip(ids[ok],feet[ok],uv[ok],w[ok])]
        # Source-only measurements of the user's examples are development material
        # from this revision onwards; the designated test cards are never fitted.
        for q in read_json(ROOT/'source_marks.json'):
            i=np.searchsorted(self.pts,q['pts'])
            if (getattr(self,'all_readings',False) or not q['test']) and not blocked[i]:
                rows.append((i,q['foot'],np.asarray(q['source_uv']),1.))
        measure=np.zeros((self.n,2,30,2),'f4');ww=np.zeros(measure.shape[:-1],'f4')
        for i,f,u,wgt in sorted(rows,key=lambda r:-r[3]):
            pts=u[np.isfinite(u).all(1)];j=np.count_nonzero(ww[i,f])
            k=min(len(pts),30-j);measure[i,f,j:j+k]=pts[:k];ww[i,f,j:j+k]=wgt
        self.explicit=T(measure);self.explicit_w=T(ww)
        ids=[];uv=[];fs=[]
        for r in read_json(ROOT/'shoe_tail_readings.json'):
            i=np.searchsorted(self.pts,r['pts'])
            if not blocked[i]:ids.append(i);fs.append(r['foot']);uv.append(r['uv'][2])
        self.tails=np.zeros((self.n,2,2));self.tail_use=np.zeros((self.n,2))
        self.tails[ids,fs]=uv;self.tail_use[ids,fs]=1.;self.tails=T(self.tails);self.tail_use=T(self.tail_use)
    def mounted(self,sl,s):
        point=s['org'][:,:,None,None]+mv(s['rr'][:,:,None,None],self.rigid)
        return self.proj(point.flatten(1,3),sl).reshape(*point.shape[:-1],2)+(self.rigid_corr[sl] if torch.is_tensor(self.rigid_corr) else 0.)
    def exact_refresh(self):
        # Refresh rolling-shutter corrections at the actual current full pose; otherwise
        # a large pre-existing ankle rotation biases the derivative target even at a perfect fit.
        self.rigid_corr=0.
        ref=self.ref;local=array(self.rigid).reshape(-1,3);mat=array(self.material)
        C=[];M=[];G=[];A=[]
        with torch.no_grad():
            for a in range(0,self.n,48):
                ii=np.arange(a,min(a+48,self.n));sl=slice(a,ii[-1]+1)
                tt=ref.times[ii,None]+self.cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)
                pose=ref.at(tt.ravel());fk=fk_state(ref,pose,np.zeros((tt.size,69)));body=ref.world(pose)['coco']
                both=np.vstack([mat,local]);v=fk['O'][:,:,None]+np.einsum('nfij,vj->nfvi',fk['R'],both)
                arcs=np.repeat(array(self.arc_local[sl]),5,axis=0)
                arc=fk['O'][:,:,None]+np.einsum('nfij,nfvj->nfvi',fk['R'],arcs)
                # Include the source-side deforming collar only in the separate named material projection.
                combined=np.concatenate([body,v.reshape(tt.size,-1,3),arc.reshape(tt.size,-1,3)],axis=1)
                uv=moving_projection(self.cam,combined.reshape(len(ii),5,-1,3),ii)['uv']
                s=super().state(sl);C.append(uv[:,:17]-array(s['uv']-self.image_correction[sl]))
                n=len(both)*2;foot=uv[:,17:17+n].reshape(len(ii),2,-1,2)
                M.append(foot[:,:,:len(mat)]-array(s['shoe']-self.shoe_corr[sl]))
                G.append(foot[:,:,len(mat):].reshape(len(ii),2,*self.rigid.shape[:2],2)-array(self.mounted(sl,s)))
                av=s['org'][:,:,None]+mv(s['rr'][:,:,None],self.arc_local[sl])
                A.append(uv[:,17+n:].reshape(len(ii),2,-1,2)-array(self.proj(av.flatten(1,2),sl).reshape(*av.shape[:-1],2)))
        self.image_correction=T(np.concatenate(C));self.shoe_corr=T(np.concatenate(M));self.rigid_corr=T(np.concatenate(G));self.arc_corr=T(np.concatenate(A))
        self.cor=0.;exact=native_projection(self,array(self.mat));uv=[]
        with torch.no_grad():
            for a in range(0,self.n,512):uv.extend(array(self.material_uv(slice(a,min(self.n,a+512)))))
        self.cor=T(exact-np.asarray(uv))
    def loss(self,a,b):
        parts=super().loss(a,b);sl=slice(a,b);s=self.state(sl);gear=self.mounted(sl,s)
        rail=gear[:,:,0];sole=gear[:,:,2:4];axis=rail.mean(2)-sole.mean((2,3))
        near=((sole[:,:,1]-sole[:,:,0])*axis[:,:,None]).sum((-1,-2))>0
        boot=torch.where(near[:,:,None,None],sole[:,:,1],sole[:,:,0])
        # Matched mounting observations are arc samples, not individual immutable
        # longitudinal material positions when the seed length has changed.
        def rail_dist(points):
            v=rail[:,:,1:]-rail[:,:,:-1];off=points[:,:,:,None]-rail[:,:,None,:-1]
            u=((off*v[:,:,None]).sum(-1)/v.square().sum(-1)[:,:,None].clamp_min(.001)).clamp(0,1)
            return (off-u[...,None]*v[:,:,None]).square().sum(-1).amin(-1)
        ew=self.explicit_w[sl];rr=rail_dist(self.explicit[sl])
        parts['direct_material_arc']=mean_where(torch.sqrt(1+rr/4)*8-8,ew)*6.0
        tail=self.tail_use[sl];r0=rail[:,:,0]-self.tails[sl]
        parts['measured_blade_tail']=mean_where(robust(r0,3).sum(-1),tail)*2.0
        mw=self.visible_mapped[sl,:,None]
        d=rail_dist(self.mapped[sl])
        parts['mounted_runner']=mean_where((torch.sqrt(1+d/9)-1)*18,mw)*3.
        parts['mounted_outsole']=mean_where(robust(boot-self.sole_map[sl],4).sum(-1),mw)*1.2
        # A checked supporting blade can roll through different material points, but
        # the velocity of the current contact point normal to its blade stays small.
        on=self.floor_fixed[sl];same=T(self.shots[a:b-2]==self.shots[a+2:b])
        local=self.floor[s['low_id'][1:-1]];rot=s['rr']
        vel=(s['org'][2:]-s['org'][:-2]+mv(rot[2:]-rot[:-2],local))*self.ratio/.04
        heading=rot[1:-1,:,:2,0];norm=heading.norm(dim=-1)
        lateral=(vel[:,:,:2]*heading.flip(-1)*T([-1,1])).sum(-1)/norm.clamp_min(.1)
        gate=on[1:-1]*on[:-2]*on[2:]*same[:,None]*(norm>.40)
        parts['fixed_contact_lateral']=mean_where(robust(lateral,.35),gate)*60.
        parts['continuous_stance']*=2.2
        return parts

if __name__=='__main__':
    md=sys.argv[1] if len(sys.argv)>1 else 'delivery'
    fit=AssemblyFit(md);fit.run(155)
    export_geometry(fit)
