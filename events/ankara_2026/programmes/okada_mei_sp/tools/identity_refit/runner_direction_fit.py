"""Fit resolved blade direction, visible boot and the contact-point velocity on the same pose spline."""
import sys,torch,numpy as np
from runner_assembly_fit import AssemblyFit,export_geometry,curve_from_packet,absolute_reference,quat,T,array,read_json,WORK,ROOT,digest,mean_where,robust
from runner_cold_test import reserve
from joint_programme import strip

class DirectionFit(AssemblyFit):
    all_readings=True
    def source_data(self):
        if self.cold:
            _,_,self.held,self.hidden=reserve();self.train=~self.hidden
            self.attach=T(strip(array(self.attach),self.hidden));self.palm=T(strip(array(self.palm),self.hidden))
        super().source_data()
    def __init__(self,role):
        self.cold=role=='cold';self.audit_suffix='_orient_'+role
        super().__init__('delivery')
        self.mode='material_'+role;self.out=WORK/self.mode;self.out.mkdir(exist_ok=True)
        parent=WORK/('mounted_'+role)
        with np.load(parent/'candidate.npz') as z:self.curve=curve_from_packet(z)
        self.ref=absolute_reference(self.ref,self.curve);self.ref.binding.reference=self.ref
        self.q=T(quat(self.curve.rotation_controls));self.p=T(self.curve.position_controls)
        self.chart=T(self.curve.edge_reference_quaternion)
        with torch.no_grad():self.delta.zero_()
        self.exact_refresh();self.prepare_readings(self.hidden)
        with np.load(ROOT/'wide_fit.npz') as z:
            self.visible_mapped=T(z['use']&self.train[:,None])
            self.mapped=T(np.nan_to_num(z['rail']));self.sole_map=T(np.nan_to_num(z['sole']))
        with np.load(parent/'modes.npz') as z:
            self.floor_fixed=T(z['conditional_foot']&~self.hidden[:,None])
        # Independently read source segments. A direction from one physical segment may not be
        # computed between different annotations stitched together at the same exposure.
        dr=np.zeros((self.n,2,2,2),'f4');chosen=np.zeros((self.n,2),'f4')
        def add(i,f,data,w):
            a=data[np.isfinite(data).all(-1)]
            if len(a)<3 or self.hidden[i]:return
            v=a[-1]-a[0];length=np.linalg.norm(v)
            if length<7:return
            score=w*min(1.,length/20.)
            if score>chosen[i,f]:dr[i,f]=a[[0,-1]];chosen[i,f]=score
        with np.load(ROOT/'source_flow.npz') as z:
            for i,f,anc,data,w in zip(z['ids'],z['foot'],z['anchor'],z['uv'],z['weight']):
                if not self.hidden[anc]:add(i,f,data,w)
        for rec in read_json(ROOT/'source_marks.json'):
            add(np.searchsorted(self.pts,rec['pts']),rec['foot'],np.array(rec['source_uv']),1.)
        self.ori_target=T(dr);self.ori_use=T(chosen)
        self.doc['directed_assembly']=dict(parent=digest(parent/'candidate.npz'),wide_image_sha=digest(ROOT/'wide_fit.npz'),readings_role='All source-only material cards now development. Fresh ten-window experiment kept separate.',calibration='Conditional on fixed single-view camera, body shape and global equipment.',blocked=int(self.hidden.sum()))
        if self.cold:
            for term in (self.use,self.ouse,self.line_use,self.cw,self.arc_ok,self.fgactive,self.grip,self.positive,self.visible_mapped,self.explicit_w,self.ori_use):
                assert not array(term)[self.hidden].any()
    def loss(self,a,b):
        parts=super().loss(a,b);sl=slice(a,b);s=self.state(sl)
        rail=self.mounted(sl,s)[:,:,0]
        # Penalise orientation as well as distance for separately observed material strips,
        # allowing a partially obscured runner to project beyond the ends of the source strip.
        ends=self.ori_target[sl];dist=(ends[:,:,:,None]-rail[:,:,None]).square().sum(-1)
        u=(-dist/24.).softmax(-1)
        # Use the chord of the local native material, avoiding an unstable point index at the rocker.
        centers=(u*torch.arange(rail.shape[2],device=rail.device)).sum(-1).detach()
        lo=centers.amin(-1).round().long().clamp(0,rail.shape[2]-3)
        hi=torch.maximum(lo+2,centers.amax(-1).round().long()).clamp(max=rail.shape[2]-1)
        def select(k):return rail.gather(2,k[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        pred=select(hi)-select(lo);obs=ends[:,:,1]-ends[:,:,0]
        def norm(v):return v/v.norm(dim=-1,keepdim=True).clamp_min(.01)
        n=norm(obs).flip(-1)*T([-1,1]);signed=(norm(pred)*n).sum(-1)
        parts['read_steel_direction']=mean_where(robust(signed*obs.norm(dim=-1).clamp(max=45),3),self.ori_use[sl])*4.
        # Longitudinal order and endpoint position in a rigid image match already assume a particular
        # visible face; downweight that correspondence relative to the independent steel readings.
        mapv=self.mapped[sl,:,-2]-self.mapped[sl,:,1];axis=rail[:,:,-2]-rail[:,:,1]
        wide=(norm(axis)*(norm(mapv).flip(-1)*T([-1,1]))).sum(-1)*mapv.norm(dim=-1).clamp(max=50)
        parts['rigid_image_direction']=mean_where(robust(wide,3),self.visible_mapped[sl])*.95
        parts['direct_material_arc']*=1.8;parts['fixed_contact_lateral']*=2.5
        return parts

if __name__=='__main__':
    fit=DirectionFit(sys.argv[1]);fit.run(125);export_geometry(fit)
